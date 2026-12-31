"""Deterministic active curriculum selection for WISE semantic tasks.

Gold labels must never influence query selection. Predicted sense identities are
carried in TrainingSignal and may be used for predicted-class diversity; the
example target and labelled payload are deliberately not read by the sampler.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from typing import Callable, Iterable, Mapping

from ..word_sense_v16 import SensePrediction, WordSenseExample
from ..wordnet_semantics_v15 import WordNetLexicalGraph
from .objectives import SemanticTrainingExample


@dataclass(frozen=True)
class TrainingSignal:
    """Normalised heuristic signals used to prioritise an unlabelled query.

    WSD uncertainty is relative ranking ambiguity, not a calibrated probability
    of error. predicted_sense is a model hypothesis, never a gold annotation.
    """

    uncertainty: float = 0.0
    disagreement: float = 0.0
    error: float = 0.0
    novelty: float = 0.0
    predicted_sense: str | None = None

    def __post_init__(self) -> None:
        for name in ("uncertainty", "disagreement", "error", "novelty"):
            value = float(getattr(self, name))
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")
        if self.predicted_sense is not None and not self.predicted_sense.strip():
            raise ValueError("predicted_sense must be a non-empty string or None")


SensePredictor = Callable[[WordSenseExample, WordNetLexicalGraph], SensePrediction]


def _ranking_ambiguity(
    prediction: SensePrediction,
    candidate_count: int,
) -> float | None:
    """Measure ambiguity only when a predictor actually returned a ranking.

    An empty ranking means the model lacks evidence for this lemma/POS pair;
    it is not evidence that the available senses are ambiguous. That absence
    is tracked separately by the evidence-aware acquisition scorer.
    """
    ranked = prediction.ranked_synsets
    if not ranked:
        return None
    if len(ranked) < 2:
        return 0.0
    top_score = float(ranked[0][1])
    second_score = float(ranked[1][1])
    separation = max(0.0, top_score - second_score)
    relative_separation = separation / max(1.0, abs(top_score))
    return max(0.0, min(1.0, 1.0 - relative_separation))


def sense_model_signals(
    examples: Iterable[SemanticTrainingExample],
    graph: WordNetLexicalGraph,
    predictors: Iterable[SensePredictor],
) -> dict[str, TrainingSignal]:
    """Score queries using model predictions after removing gold labels.

    Predictors receive a copied WordSenseExample whose gold_synset_id is an
    empty string. This makes it impossible for a predictor using this contract
    to inspect the target annotation accidentally.
    """
    predictor_list = tuple(predictors)
    if not predictor_list:
        raise ValueError("at least one predictor is required")
    output: dict[str, TrainingSignal] = {}
    for item in examples:
        payload = item.payload
        if item.objective != "sense_discrimination" or not isinstance(payload, WordSenseExample):
            continue
        query = replace(payload, gold_synset_id="")
        predictions = [predictor(query, graph) for predictor in predictor_list]
        top_labels = [prediction.top_synset_id for prediction in predictions]
        available_labels = [label for label in top_labels if label is not None]
        disagreement = 0.0
        predicted_sense = None
        if len(top_labels) > 1:
            vote_counts = Counter(top_labels)
            disagreement = 1.0 - max(vote_counts.values()) / len(top_labels)
        if available_labels:
            counts = Counter(available_labels)
            predicted_sense = sorted(
                label for label, count in counts.items()
                if count == max(counts.values())
            )[0]
        ambiguities = [
            value for prediction in predictions
            if (value := _ranking_ambiguity(prediction, item.candidate_count)) is not None
        ]
        # Absence of a ranking is not treated as maximum ambiguity. It is an
        # evidence deficit, scored separately from genuine ranking uncertainty.
        uncertainty = sum(ambiguities) / len(ambiguities) if ambiguities else 0.0
        output[item.example_id] = TrainingSignal(
            uncertainty=uncertainty,
            disagreement=disagreement,
            predicted_sense=predicted_sense,
        )
    return output


class CurriculumSampler:
    """Select informative and underrepresented training queries without label use.

    The sampler balances model uncertainty, predictor disagreement, externally
    supplied pre-selection error indicators, lexical novelty, objective coverage,
    lemma diversity and predicted-sense diversity. It never reads target labels
    or payload annotations when scoring or breaking ties.
    """

    def __init__(
        self,
        *,
        uncertainty_weight: float = 0.36,
        disagreement_weight: float = 0.30,
        error_weight: float = 0.18,
        novelty_weight: float = 0.10,
        objective_balance_weight: float = 0.06,
        lemma_diversity_weight: float = 0.10,
        target_diversity_weight: float = 0.18,
    ) -> None:
        weights = (
            uncertainty_weight,
            disagreement_weight,
            error_weight,
            novelty_weight,
            objective_balance_weight,
            lemma_diversity_weight,
            target_diversity_weight,
        )
        if any(value < 0.0 for value in weights) or sum(weights) <= 0.0:
            raise ValueError("curriculum weights must be non-negative and not all zero")
        self.weights = tuple(float(value) for value in weights)

    @staticmethod
    def _default_signal(item: SemanticTrainingExample) -> TrainingSignal:
        ambiguity = min(1.0, max(0, item.candidate_count - 1) / 4.0)
        novelty = 1.0 - item.confidence
        return TrainingSignal(uncertainty=ambiguity, novelty=novelty)

    def select(
        self,
        examples: Iterable[SemanticTrainingExample],
        *,
        budget: int | None = None,
        signals: Mapping[str, TrainingSignal] | None = None,
    ) -> tuple[SemanticTrainingExample, ...]:
        pool = tuple(examples)
        if any(item.split != "train" for item in pool):
            raise ValueError("curriculum selection accepts training examples only")
        ids = [item.example_id for item in pool]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate example_id values are not allowed")
        if budget is None:
            limit = len(pool)
        else:
            if not isinstance(budget, int) or budget < 1:
                raise ValueError("budget must be a positive integer")
            limit = min(budget, len(pool))
        if not pool or limit == 0:
            return ()

        provided = signals or {}
        objective_totals = Counter(item.objective for item in pool)
        max_objective_size = max(objective_totals.values(), default=1)

        # Diversity uses only predicted_sense supplied by a predictor. Never use
        # item.target here: it is the gold annotation in this data model.
        predicted_targets = {
            item.example_id: provided.get(
                item.example_id, self._default_signal(item)
            ).predicted_sense
            for item in pool
        }
        target_totals = Counter(
            (item.objective, item.lemma_key, predicted_targets[item.example_id])
            for item in pool
            if predicted_targets[item.example_id] is not None
        )
        target_group_max: dict[tuple[str, str], int] = {}
        for (objective, lemma_key, _predicted), count in target_totals.items():
            group = (objective, lemma_key)
            target_group_max[group] = max(target_group_max.get(group, 0), count)

        selected_objectives: Counter[str] = Counter()
        selected_lemmas: Counter[str] = Counter()
        selected_targets: Counter[tuple[str, str, str]] = Counter()
        remaining = {item.example_id: item for item in pool}
        selected: list[SemanticTrainingExample] = []
        uw, dw, ew, nw, ow, lw, tw = self.weights

        while remaining and len(selected) < limit:
            remaining_slots = limit - len(selected)
            unseen_objectives = {
                item.objective
                for item in remaining.values()
                if selected_objectives[item.objective] == 0
            }
            if unseen_objectives and remaining_slots >= len(unseen_objectives):
                eligible = {
                    example_id: item for example_id, item in remaining.items()
                    if item.objective in unseen_objectives
                }
            else:
                eligible = remaining

            ranked: list[tuple[float, str, SemanticTrainingExample]] = []
            for example_id, item in eligible.items():
                signal = provided.get(example_id, self._default_signal(item))
                objective_scarcity = 1.0 / (1.0 + selected_objectives[item.objective])
                if max_objective_size > 1:
                    objective_scarcity *= (
                        0.5 + 0.5 * (
                            1.0 - objective_totals[item.objective] / max_objective_size
                        )
                    )
                lemma_key = item.lemma_key
                lemma_diversity = (
                    1.0 / (1.0 + selected_lemmas[lemma_key])
                    if lemma_key != "/" else 1.0
                )
                predicted = predicted_targets[example_id]
                target_diversity = 0.0
                if predicted is not None:
                    target_key = (item.objective, lemma_key, predicted)
                    target_max = target_group_max.get((item.objective, lemma_key), 1)
                    target_rarity = 1.0 - target_totals[target_key] / target_max
                    target_coverage = 1.0 / (1.0 + selected_targets[target_key])
                    target_diversity = 0.5 * target_rarity + 0.5 * target_coverage
                score = (
                    uw * signal.uncertainty
                    + dw * signal.disagreement
                    + ew * signal.error
                    + nw * signal.novelty
                    + ow * objective_scarcity
                    + lw * lemma_diversity
                    + tw * target_diversity
                )
                ranked.append((score, example_id, item))
            ranked.sort(key=lambda row: (-row[0], row[1]))
            _, chosen_id, chosen = ranked[0]
            selected.append(chosen)
            del remaining[chosen_id]
            selected_objectives[chosen.objective] += 1
            predicted = predicted_targets[chosen_id]
            if predicted is not None:
                selected_targets[(chosen.objective, chosen.lemma_key, predicted)] += 1
            if chosen.lemma_key != "/":
                selected_lemmas[chosen.lemma_key] += 1
        return tuple(selected)
