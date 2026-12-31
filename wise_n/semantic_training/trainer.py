"""Train and evaluate existing WISE learners through the semantic curriculum."""
from __future__ import annotations

from collections import Counter
import heapq
from hashlib import sha256
from math import exp, log, sqrt
from time import perf_counter
from typing import Iterable, Mapping, Sequence

from ..linguistic_analysis_v15 import ConlluSentence, MorphemeRuleLearner
from ..linguistic_transfer_v17 import EnglishLinguisticTransfer
from ..word_sense_v16 import (
    SparseSenseDisambiguator,
    WordSenseExample,
    candidate_synset_ids,
    document_split,
)
from ..wordnet_semantics_v15 import WordNetLexicalGraph, normalize_lemma
from .curriculum import CurriculumSampler, TrainingSignal, sense_model_signals
from .objectives import SemanticTrainingExample


def _sense_payloads(
    examples: Iterable[SemanticTrainingExample],
    *,
    required_split: str,
) -> tuple[tuple[SemanticTrainingExample, WordSenseExample], ...]:
    rows = []
    for item in examples:
        if item.objective != "sense_discrimination":
            continue
        if item.split != required_split:
            raise ValueError(
                f"expected {required_split!r} examples, received {item.split!r}"
            )
        if not isinstance(item.payload, WordSenseExample):
            raise TypeError("sense-discrimination items must retain WordSenseExample payloads")
        actual_split = document_split(item.payload.document_id, item.payload.genre)
        if actual_split != required_split:
            raise ValueError(
                f"document-level split leakage: expected {required_split}, "
                f"got {actual_split}"
            )
        rows.append((item, item.payload))
    return tuple(rows)


def fit_word_sense_disambiguator(
    model: SparseSenseDisambiguator,
    examples: Iterable[SemanticTrainingExample],
    graph: WordNetLexicalGraph,
    *,
    budget: int | None = None,
    signals: Mapping[str, TrainingSignal] | None = None,
    sampler: CurriculumSampler | None = None,
) -> dict:
    """Fit WSD on a curriculum-selected subset of SemCor training documents only."""
    pool = tuple(examples)
    rows = _sense_payloads(pool, required_split="train")
    if not rows:
        raise ValueError("no eligible training sense-discrimination examples")
    candidates = tuple(item for item, _ in rows)
    selector = sampler or CurriculumSampler()
    selected = selector.select(candidates, budget=budget, signals=signals)
    by_id = {item.example_id: payload for item, payload in rows}
    payloads = [by_id[item.example_id] for item in selected]
    started = perf_counter()
    fit_stats = model.fit(payloads, graph)
    elapsed = perf_counter() - started
    return {
        "schema": "WISE.SemanticTrainingRun.v1",
        "learner": "SparseSenseDisambiguator",
        "objective": "sense_discrimination",
        "selection_policy": "uncertainty_disagreement_error_novelty_diversity",
        "available_examples": len(candidates),
        "selected_examples": len(selected),
        "selected_example_ids": [item.example_id for item in selected],
        "selected_by_objective": dict(Counter(item.objective for item in selected)),
        "training_annotations_seen": fit_stats.get("training_annotations_seen", 0),
        "training_annotations_used": fit_stats.get("training_annotations_used", 0),
        "training_labels_not_in_wordnet_candidates": fit_stats.get(
            "training_labels_not_in_wordnet_candidates", 0
        ),
        "fit_seconds": round(elapsed, 6),
        "source_corpora": sorted({item.source for item in selected}),
        "heldout_documents_used_for_fit": False,
    }


def fit_morphology_learner(
    learner: MorphemeRuleLearner,
    examples: Iterable[SemanticTrainingExample],
    *,
    budget: int | None = None,
    signals: Mapping[str, TrainingSignal] | None = None,
    sampler: CurriculumSampler | None = None,
) -> dict:
    """Fit suffixal morphology rules from selected UD FORM/LEMMA/FEATS labels."""
    pool = tuple(item for item in examples if item.objective == "morphological_analysis")
    if any(item.split != "train" for item in pool):
        raise ValueError("morphology training accepts training examples only")
    if any(
        not isinstance(item.payload, tuple) or len(item.payload) != 3
        for item in pool
    ):
        raise TypeError("morphology items must retain (form, lemma, features) payloads")
    if not pool:
        raise ValueError("no morphology training examples")
    selector = sampler or CurriculumSampler()
    selected = selector.select(pool, budget=budget, signals=signals)
    observations = [item.payload for item in selected]
    started = perf_counter()
    learner.fit(observations)
    elapsed = perf_counter() - started
    return {
        "schema": "WISE.SemanticTrainingRun.v1",
        "learner": "MorphemeRuleLearner",
        "objective": "morphological_analysis",
        "available_examples": len(pool),
        "selected_examples": len(selected),
        "selected_example_ids": [item.example_id for item in selected],
        "fit_seconds": round(elapsed, 6),
        "learner_summary": learner.summary(),
        "source_corpora": sorted({item.source for item in selected}),
    }


def fit_linguistic_transfer(
    learner: EnglishLinguisticTransfer,
    examples: Iterable[SemanticTrainingExample],
    *,
    budget: int | None = None,
    signals: Mapping[str, TrainingSignal] | None = None,
    sampler: CurriculumSampler | None = None,
) -> dict:
    """Fit the v1.7 linguistic learner from selected UD training sentences."""
    pool = tuple(item for item in examples if item.objective == "linguistic_structure")
    if any(item.split != "train" for item in pool):
        raise ValueError("linguistic-transfer training accepts training examples only")
    if any(not isinstance(item.payload, ConlluSentence) for item in pool):
        raise TypeError("linguistic-structure items must retain ConlluSentence payloads")
    if not pool:
        raise ValueError("no linguistic-structure training examples")
    selector = sampler or CurriculumSampler()
    selected = selector.select(pool, budget=budget, signals=signals)
    # A sentence may have multiple objective annotations in future datasets;
    # source_ref deduplication prevents accidentally weighting it more than once.
    unique: dict[str, ConlluSentence] = {}
    for item in selected:
        unique.setdefault(item.source_ref, item.payload)
    started = perf_counter()
    learner.fit(tuple(unique.values()))
    elapsed = perf_counter() - started
    return {
        "schema": "WISE.SemanticTrainingRun.v1",
        "learner": "EnglishLinguisticTransfer",
        "objective": "linguistic_structure",
        "available_examples": len(pool),
        "selected_examples": len(selected),
        "unique_sentences_fitted": len(unique),
        "selected_example_ids": [item.example_id for item in selected],
        "fit_seconds": round(elapsed, 6),
        "learner_summary": learner.summary(),
        "source_corpora": sorted({item.source for item in selected}),
    }


def evaluate_word_sense_model(
    model: SparseSenseDisambiguator,
    examples: Iterable[SemanticTrainingExample],
    graph: WordNetLexicalGraph,
    *,
    expected_split: str = "dev",
    methods: Sequence[str] = ("mfs", "gloss_overlap", "contextual_nb"),
) -> dict:
    """Evaluate frozen WSD rankings; this function never tunes thresholds or fits."""
    if expected_split not in {"dev", "test"}:
        raise ValueError("evaluation split must be dev or test")
    rows = _sense_payloads(tuple(examples), required_split=expected_split)
    if not rows:
        raise ValueError(f"no eligible {expected_split} sense-discrimination examples")

    pos_totals: Counter[str] = Counter()
    candidate_covered = 0
    for _, example in rows:
        pos_totals[example.part_of_speech] += 1
        if example.gold_synset_id in candidate_synset_ids(
            graph, example.lemma, example.part_of_speech
        ):
            candidate_covered += 1

    method_reports: dict[str, dict] = {}
    for method in methods:
        total = len(rows)
        answered = 0
        correct = 0
        per_pos: dict[str, Counter[str]] = {}
        per_pair: dict[str, Counter[str]] = {}
        for _, example in rows:
            prediction = model.predict(example, graph, method=method)
            bucket = per_pos.setdefault(example.part_of_speech, Counter())
            pair_key = (normalize_lemma(example.lemma), example.part_of_speech)
            pair_bucket = per_pair.setdefault(f"{pair_key[0]}/{pair_key[1]}", Counter())
            bucket["total"] += 1
            pair_bucket["total"] += 1
            if prediction.top_synset_id is not None:
                answered += 1
                bucket["answered"] += 1
                pair_bucket["answered"] += 1
                if prediction.top_synset_id == example.gold_synset_id:
                    correct += 1
                    bucket["correct"] += 1
                    pair_bucket["correct"] += 1
        pair_reports = {}
        support_buckets: dict[str, Counter[str]] = {}
        for pair_name, counts in sorted(per_pair.items()):
            lemma, pos = pair_name.rsplit("/", 1)
            support = sum(model.sense_counts.get((lemma, pos), Counter()).values())
            bucket_name = "unseen" if support == 0 else "1-2" if support <= 2 else "3-5" if support <= 5 else "6+"
            grouped = support_buckets.setdefault(bucket_name, Counter())
            grouped.update(counts)
            pair_reports[pair_name] = {
                "training_support": support,
                "support_bucket": bucket_name,
                "total": counts["total"],
                "answered": counts["answered"],
                "correct": counts["correct"],
                "top1_accuracy": counts["correct"] / counts["total"],
                "coverage": counts["answered"] / counts["total"],
                "selective_accuracy": counts["correct"] / counts["answered"] if counts["answered"] else None,
            }
        method_reports[method] = {
            "top1_accuracy": correct / total if total else 0.0,
            "coverage": answered / total if total else 0.0,
            "selective_accuracy": correct / answered if answered else None,
            "correct": correct,
            "answered": answered,
            "total": total,
            "by_training_support": {
                name: {
                    "pairs": sum(1 for pair in pair_reports.values() if pair["support_bucket"] == name),
                    "examples": counts["total"],
                    "top1_accuracy": counts["correct"] / counts["total"] if counts["total"] else 0.0,
                    "coverage": counts["answered"] / counts["total"] if counts["total"] else 0.0,
                    "selective_accuracy": counts["correct"] / counts["answered"] if counts["answered"] else None,
                }
                for name, counts in sorted(support_buckets.items())
            },
            "by_lemma_pos": pair_reports,
            "by_pos": {
                pos: {
                    "top1_accuracy": counts["correct"] / counts["total"],
                    "coverage": counts["answered"] / counts["total"],
                    "total": counts["total"],
                }
                for pos, counts in sorted(per_pos.items())
            },
        }

    return {
        "schema": "WISE.SemanticTrainingEvaluation.v1",
        "split": expected_split,
        "examples": len(rows),
        "candidate_coverage": candidate_covered / len(rows),
        "methods": method_reports,
        "threshold_calibration_performed": False,
        "model_fitted_during_evaluation": False,
    }


def run_sample_efficiency_curve(
    train_examples: Iterable[SemanticTrainingExample],
    development_examples: Iterable[SemanticTrainingExample],
    graph: WordNetLexicalGraph,
    *,
    budgets: Sequence[int],
    alpha: float = 0.25,
    signals: Mapping[str, TrainingSignal] | None = None,
    selection_policy: str = "curriculum",
    seed: int = 0,
) -> dict:
    """Compare WSD learning curves without touching the held-out test split.

    The random policy uses a stable SHA-256 ordering rather than process-global
    RNG state. Each budget for one policy/seed is a prefix of the same ordering,
    so learning subsets are nested and reproducible.
    """
    train_rows = _sense_payloads(tuple(train_examples), required_split="train")
    dev_items = tuple(development_examples)
    dev_rows = _sense_payloads(dev_items, required_split="dev")
    if not train_rows or not dev_rows:
        raise ValueError("both training and development examples are required")
    budget_values = tuple(budgets)
    if not budget_values or any(not isinstance(value, int) or value < 1 for value in budget_values):
        raise ValueError("budgets must contain positive integers")
    if len(set(budget_values)) != len(budget_values):
        raise ValueError("budgets must be unique")
    if selection_policy not in {"curriculum", "random"}:
        raise ValueError("selection_policy must be 'curriculum' or 'random'")
    if not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")

    sampler = CurriculumSampler()
    train_items = tuple(item for item, _ in train_rows)
    if len({item.example_id for item in train_items}) != len(train_items):
        raise ValueError("training example IDs must be unique")
    payload_by_id = {item.example_id: payload for item, payload in train_rows}
    if selection_policy == "curriculum":
        ordered_items = sampler.select(train_items, signals=signals)
    else:
        ordered_items = tuple(sorted(
            train_items,
            key=lambda item: (
                sha256(
                    f"WISE-semantic-random-v1:{seed}:{item.example_id}".encode("utf-8")
                ).digest(),
                item.example_id,
            ),
        ))

    results = []
    for budget in sorted(budget_values):
        selected = ordered_items[:budget]
        payloads = [payload_by_id[item.example_id] for item in selected]
        model = SparseSenseDisambiguator(alpha=alpha)
        fit_started = perf_counter()
        fit_stats = model.fit(payloads, graph)
        fit_seconds = perf_counter() - fit_started
        eval_started = perf_counter()
        metrics = evaluate_word_sense_model(
            model, dev_items, graph, expected_split="dev",
            methods=("mfs", "gloss_overlap", "contextual_nb"),
        )
        evaluation_seconds = perf_counter() - eval_started
        methods = metrics["methods"]
        results.append({
            "requested_budget": budget,
            "selected_examples": len(selected),
            "selected_example_ids": [item.example_id for item in selected],
            "distinct_lemmas": len({item.lemma_key for item in selected}),
            "training_annotations_used": fit_stats.get("training_annotations_used", 0),
            "fit_seconds": round(fit_seconds, 6),
            "evaluation_seconds": round(evaluation_seconds, 6),
            "metrics": methods,
            "contextual_nb_delta_vs_mfs": (
                methods["contextual_nb"]["top1_accuracy"]
                - methods["mfs"]["top1_accuracy"]
            ),
        })
    return {
        "schema": "WISE.SemanticTrainingLearningCurve.v1",
        "selection_policy": selection_policy,
        "seed": seed if selection_policy == "random" else None,
        "training_examples": len(train_items),
        "development_examples": len(dev_rows),
        "budgets": results,
        "test_split_used": False,
        "semcor_reloaded_per_budget": False,
        "wordnet_reloaded_per_budget": False,
    }


def compare_sample_efficiency(
    train_examples: Iterable[SemanticTrainingExample],
    development_examples: Iterable[SemanticTrainingExample],
    graph: WordNetLexicalGraph,
    *,
    budgets: Sequence[int],
    random_seeds: Sequence[int] = (0, 1, 2),
    alpha: float = 0.25,
    signals: Mapping[str, TrainingSignal] | None = None,
) -> dict:
    """Compare adaptive curriculum selection with multiple random-sampling seeds."""
    train_items = tuple(train_examples)
    development_items = tuple(development_examples)
    seeds = tuple(random_seeds)
    if not seeds or any(not isinstance(seed, int) or seed < 0 for seed in seeds):
        raise ValueError("random_seeds must contain non-negative integers")
    if len(set(seeds)) != len(seeds):
        raise ValueError("random_seeds must be unique")

    adaptive = run_sample_efficiency_curve(
        train_items, development_items, graph,
        budgets=budgets, alpha=alpha, signals=signals,
        selection_policy="curriculum",
    )
    random_reports = {
        str(seed): run_sample_efficiency_curve(
            train_items, development_items, graph,
            budgets=budgets, alpha=alpha, selection_policy="random", seed=seed,
        )
        for seed in seeds
    }
    return {
        "schema": "WISE.SemanticTrainingSampleEfficiencyComparison.v1",
        "adaptive_curriculum": adaptive,
        "random_baselines": random_reports,
        "random_seeds": list(seeds),
        "same_training_and_development_splits": True,
        "same_requested_budgets": True,
        "heldout_test_split_used": False,
    }


def _stable_random_order(
    items: Sequence[SemanticTrainingExample],
    *,
    seed: int,
) -> tuple[SemanticTrainingExample, ...]:
    return tuple(sorted(
        items,
        key=lambda item: (
            sha256(
                f"WISE-SemCor-active-random-v1:{seed}:{item.example_id}".encode("utf-8")
            ).digest(),
            item.example_id,
        ),
    ))


def _fit_sparse_wsd(
    selected: Sequence[SemanticTrainingExample],
    payload_by_id: Mapping[str, WordSenseExample],
    graph: WordNetLexicalGraph,
    *,
    alpha: float,
) -> tuple[SparseSenseDisambiguator, dict]:
    model = SparseSenseDisambiguator(alpha=alpha)
    payloads = [payload_by_id[item.example_id] for item in selected]
    fit_stats = model.fit(payloads, graph)
    # Candidate misses are retained as queried annotations and counted below;
    # the learner itself correctly declines to fit labels it cannot represent.
    return model, fit_stats


def _with_label_free_novelty(
    items: Sequence[SemanticTrainingExample],
    signals: Mapping[str, TrainingSignal],
    model: SparseSenseDisambiguator,
) -> dict[str, TrainingSignal]:
    """Add lemma novelty based on the current fitted model, not gold labels."""
    result: dict[str, TrainingSignal] = {}
    for item in items:
        signal = signals.get(item.example_id, TrainingSignal())
        metadata = item.metadata_map
        learner_key = (
            normalize_lemma(metadata.get("lemma", "")),
            metadata.get("pos", ""),
        )
        result[item.example_id] = TrainingSignal(
            uncertainty=signal.uncertainty,
            disagreement=signal.disagreement,
            error=signal.error,
            novelty=(
                1.0 if learner_key not in model.training_keys else signal.novelty
            ),
            predicted_sense=signal.predicted_sense,
        )
    return result


def _active_evidence_profile(
    item: SemanticTrainingExample,
    signal: TrainingSignal,
    model: SparseSenseDisambiguator,
    *,
    planned_pair_counts: Mapping[tuple[str, str], int],
    planned_sense_counts: Mapping[tuple[tuple[str, str], str], int],
    planned_feature_counts: Mapping[tuple[tuple[str, str], str], int],
    planned_sense_feature_counts: Mapping[tuple[tuple[str, str], str, str], int],
) -> dict[str, float | int]:
    """Estimate what one more annotation could add, without reading its label.

    Existing counts come only from already-labelled training examples. Planned
    counts are provisional, label-free estimates for examples selected earlier
    in the same batch; their predicted sense is used only to avoid redundant
    acquisitions, never added to the fitted learner.
    """
    payload = item.payload
    if not isinstance(payload, WordSenseExample):
        raise TypeError("evidence-aware selection requires WordSenseExample payloads")
    key = (normalize_lemma(payload.lemma), payload.part_of_speech)
    sense_counts = model.sense_counts.get(key, Counter())
    pair_support = sum(sense_counts.values()) + planned_pair_counts.get(key, 0)

    candidate_senses = tuple(item.candidates)
    planned_supported = {
        sense for sense in candidate_senses
        if planned_sense_counts.get((key, sense), 0) > 0
    }
    observed_supported = {
        sense for sense in candidate_senses if sense_counts.get(sense, 0) > 0
    }
    supported_senses = len(observed_supported | planned_supported)
    sense_coverage = (
        supported_senses / len(candidate_senses) if candidate_senses else 0.0
    )
    predicted = signal.predicted_sense
    predicted_support = (
        sense_counts.get(predicted, 0)
        + planned_sense_counts.get((key, predicted), 0)
        if predicted in candidate_senses else 0
    )
    if predicted in candidate_senses:
        predicted_sense_deficit = 1.0 / sqrt(1.0 + predicted_support)
        sense_deficit = 0.5 * (1.0 - sense_coverage) + 0.5 * predicted_sense_deficit
    else:
        sense_deficit = 1.0 - sense_coverage

    context_features = set(payload.context_features)
    global_feature_counts = model.global_document_feature_counts.get(key, Counter())
    if context_features:
        global_feature_deficits = [
            1.0 / sqrt(
                1.0
                + global_feature_counts.get(feature, 0)
                + planned_feature_counts.get((key, feature), 0)
            )
            for feature in context_features
        ]
        global_context_deficit = sum(global_feature_deficits) / len(global_feature_deficits)
    else:
        global_context_deficit = 0.0

    if predicted in candidate_senses and context_features:
        sense_feature_counts = model.document_feature_counts.get(
            (*key, predicted), Counter()
        )
        sense_feature_deficits = [
            1.0 / sqrt(
                1.0
                + sense_feature_counts.get(feature, 0)
                + planned_sense_feature_counts.get((key, predicted, feature), 0)
            )
            for feature in context_features
        ]
        sense_context_deficit = sum(sense_feature_deficits) / len(sense_feature_deficits)
    else:
        sense_context_deficit = global_context_deficit
    context_deficit = 0.5 * global_context_deficit + 0.5 * sense_context_deficit

    return {
        "pair_support_before": pair_support,
        "pair_evidence_deficit": 1.0 / sqrt(1.0 + pair_support),
        "candidate_sense_support_coverage": sense_coverage,
        "predicted_sense_support_before": predicted_support,
        "sense_evidence_deficit": sense_deficit,
        "context_feature_coverage": 1.0 - global_context_deficit,
        "context_evidence_deficit": context_deficit,
    }



def _expected_information_gain(
    item: SemanticTrainingExample,
    model: SparseSenseDisambiguator,
    *,
    provisional_pair_support: int = 0,
) -> float:
    """Estimate normalized expected entropy reduction from one label-free query.

    The current posterior is computed over the complete candidate inventory,
    including candidate senses with no fitted examples. For every possible
    observed sense, one additional annotation is simulated using this query's
    context features, and the resulting posterior entropy is averaged under
    the current posterior. This is a local, model-based value-of-information
    proxy, not a calibrated prediction of future test accuracy.
    """
    payload = item.payload
    if not isinstance(payload, WordSenseExample):
        return 0.0
    candidates = tuple(item.candidates)
    if len(candidates) < 2:
        return 0.0

    key = payload.lemma_key
    class_counts = model.sense_counts.get(key, Counter())
    vocabulary = model.vocabularies.get(key, set())
    features = tuple(
        feature for feature in payload.context_features
        if feature in vocabulary
    )
    alpha = float(model.alpha)
    vocabulary_size = max(1, len(vocabulary))
    current_total = sum(class_counts.get(sense, 0) for sense in candidates)

    def posterior_after(observed_sense: str | None) -> tuple[tuple[str, float], ...]:
        updated_total = current_total + int(observed_sense is not None)
        scores: list[tuple[str, float]] = []
        for sense in candidates:
            increment = int(sense == observed_sense)
            count = class_counts.get(sense, 0) + increment
            score = log(
                (count + alpha)
                / (updated_total + alpha * len(candidates))
            )
            feature_key = (payload.lemma, payload.part_of_speech, sense)
            feature_counts = model.feature_counts.get(feature_key, Counter())
            feature_total = model.feature_totals.get(feature_key, 0)
            if increment:
                feature_total += len(features)
            denominator = feature_total + alpha * vocabulary_size
            for feature in features:
                score += log(
                    (feature_counts.get(feature, 0) + increment + alpha)
                    / denominator
                )
            scores.append((sense, score))
        peak = max(score for _, score in scores)
        exp_scores = [
            (sense, exp(max(-700.0, min(0.0, score - peak))))
            for sense, score in scores
        ]
        normalizer = sum(value for _, value in exp_scores)
        return tuple(
            (sense, value / normalizer)
            for sense, value in exp_scores
        )

    def entropy(distribution: Sequence[tuple[str, float]]) -> float:
        return -sum(p * log(p) for _, p in distribution if p > 0.0)

    current = posterior_after(None)
    current_entropy = entropy(current)
    expected_entropy = sum(
        probability * entropy(posterior_after(sense))
        for sense, probability in current
    )
    information_gain = max(
        0.0,
        (current_entropy - expected_entropy) / max(1e-12, log(len(candidates))),
    )
    # Greedy within-batch selections have not been fitted yet. This discount
    # estimates diminishing marginal value for another query on the same pair.
    return max(0.0, min(1.0, information_gain / sqrt(1.0 + provisional_pair_support)))


def _select_active_batch(
    candidates: Sequence[SemanticTrainingExample],
    signals: Mapping[str, TrainingSignal],
    *,
    budget: int,
    novelty_weight: float = 0.18,
    target_diversity_weight: float = 0.02,
    known_lemma_support_weight: float = 0.0,
    lemma_rarity_weight: float = 0.01,
    known_lemma_keys: Iterable[tuple[str, str]] = (),
    uncertainty_weight: float = 0.42,
    disagreement_weight: float = 0.32,
    error_weight: float = 0.05,
    pair_evidence_weight: float = 0.0,
    sense_evidence_weight: float = 0.0,
    context_evidence_weight: float = 0.0,
    expected_value_weight: float = 0.0,
    graph: WordNetLexicalGraph | None = None,
    repeat_fraction: float = 0.0,
    model: SparseSenseDisambiguator | None = None,
    selection_trace: list[dict] | None = None,
) -> tuple[SemanticTrainingExample, ...]:
    """Greedily acquire high-value observations using label-free evidence.

    Scores are calculated once for all candidates. A selected example changes
    the provisional evidence state only for its lemma/POS group, so only the
    remaining members of that group are rescored. This retains greedy
    diminishing returns without repeatedly rescanning the full query pool.
    """
    weights = (
        uncertainty_weight,
        disagreement_weight,
        error_weight,
        novelty_weight,
        target_diversity_weight,
        known_lemma_support_weight,
        lemma_rarity_weight,
        pair_evidence_weight,
        sense_evidence_weight,
        context_evidence_weight,
        expected_value_weight,
    )
    if any(not 0.0 <= float(weight) <= 1.0 for weight in weights):
        raise ValueError("active-selection weights must be between 0 and 1")
    if not 0.0 <= float(repeat_fraction) <= 1.0:
        raise ValueError("repeat_fraction must be between 0 and 1")
    pool = tuple(candidates)
    if any(item.split != "train" for item in pool):
        raise ValueError("active selection accepts training examples only")
    if not isinstance(budget, int) or budget < 1:
        raise ValueError("budget must be a positive integer")
    if len({item.example_id for item in pool}) != len(pool):
        raise ValueError("active selection requires unique example IDs")
    if not pool:
        return ()

    known_keys = {
        (normalize_lemma(lemma), pos) for lemma, pos in known_lemma_keys
    }
    predicted_groups = Counter(
        (item.lemma_key, signals[item.example_id].predicted_sense)
        for item in pool
        if item.example_id in signals
        and signals[item.example_id].predicted_sense is not None
    )
    lemma_totals = Counter(item.lemma_key for item in pool)
    group_max: dict[str, int] = {}
    for (lemma_key, _predicted), count in predicted_groups.items():
        group_max[lemma_key] = max(group_max.get(lemma_key, 0), count)

    planned_pair_counts: Counter[tuple[str, str]] = Counter()
    planned_sense_counts: Counter[tuple[tuple[str, str], str]] = Counter()
    planned_feature_counts: Counter[tuple[tuple[str, str], str]] = Counter()
    planned_sense_feature_counts: Counter[tuple[tuple[str, str], str, str]] = Counter()
    remaining = {item.example_id: item for item in pool}
    pair_groups: dict[tuple[str, str], list[str]] = {}
    if model is not None:
        for item in pool:
            if not isinstance(item.payload, WordSenseExample):
                raise TypeError("evidence-aware selection requires WordSenseExample payloads")
            key = (
                normalize_lemma(item.payload.lemma),
                item.payload.part_of_speech,
            )
            pair_groups.setdefault(key, []).append(item.example_id)

    expected_gain_cache: dict[str, float] = {}

    def score_candidate(item: SemanticTrainingExample) -> tuple[float, dict]:
        signal = signals.get(item.example_id, TrainingSignal())
        evidence = (
            _active_evidence_profile(
                item,
                signal,
                model,
                planned_pair_counts=planned_pair_counts,
                planned_sense_counts=planned_sense_counts,
                planned_feature_counts=planned_feature_counts,
                planned_sense_feature_counts=planned_sense_feature_counts,
            )
            if model is not None else {
                "pair_support_before": 0,
                "pair_evidence_deficit": 0.0,
                "candidate_sense_support_coverage": 0.0,
                "predicted_sense_support_before": 0,
                "sense_evidence_deficit": 0.0,
                "context_feature_coverage": 0.0,
                "context_evidence_deficit": 0.0,
            }
        )
        expected_learning_value = 0.0
        if expected_value_weight > 0.0 and model is not None and isinstance(item.payload, WordSenseExample):
            base_gain = expected_gain_cache.get(item.example_id)
            if base_gain is None:
                base_gain = _expected_information_gain(item, model)
                expected_gain_cache[item.example_id] = base_gain
            pair_key = (
                normalize_lemma(item.payload.lemma),
                item.payload.part_of_speech,
            )
            expected_learning_value = base_gain / sqrt(
                1.0 + planned_pair_counts.get(pair_key, 0)
            )
        predicted = signal.predicted_sense
        target_rarity = 0.0
        if predicted is not None:
            group_count = predicted_groups[(item.lemma_key, predicted)]
            target_rarity = 1.0 - (
                group_count / max(1, group_max.get(item.lemma_key, group_count))
            )
        lemma_rarity = 1.0 / max(1.0, lemma_totals[item.lemma_key] ** 0.5)
        metadata = item.metadata_map
        learner_key = (
            normalize_lemma(metadata.get("lemma", "")),
            metadata.get("pos", ""),
        )
        known_lemma_support = 1.0 if learner_key in known_keys else 0.0
        components = {
            "uncertainty": uncertainty_weight * signal.uncertainty,
            "disagreement": disagreement_weight * signal.disagreement,
            "error": error_weight * signal.error,
            "novelty": novelty_weight * signal.novelty,
            "predicted_sense_diversity": target_diversity_weight * target_rarity,
            "known_lemma_support": known_lemma_support_weight * known_lemma_support,
            "lemma_rarity": lemma_rarity_weight * lemma_rarity,
            "pair_evidence": pair_evidence_weight * evidence["pair_evidence_deficit"],
            "sense_evidence": sense_evidence_weight * evidence["sense_evidence_deficit"],
            "context_evidence": context_evidence_weight * evidence["context_evidence_deficit"],
            "expected_learning_value": expected_value_weight * expected_learning_value,
        }
        score = sum(components.values())
        return score, {
            **evidence,
            "components": components,
            "total_score": score,
            "predicted_sense": predicted,
        }

    heap: list[tuple[float, str, int, dict]] = []
    versions = {example_id: 0 for example_id in remaining}
    for example_id, item in remaining.items():
        score, detail = score_candidate(item)
        heapq.heappush(heap, (-score, example_id, 0, detail))

    selected: list[SemanticTrainingExample] = []
    target_count = min(budget, len(pool))
    known_pair_keys = set(model.training_keys) if model is not None else known_keys
    required_repeats = min(
        target_count,
        int(round(target_count * repeat_fraction)),
        sum(
            1 for item in pool
            if isinstance(item.payload, WordSenseExample)
            and item.payload.lemma_key in known_pair_keys
        ),
    )
    selected_repeats = 0
    while heap and len(selected) < target_count:
        eligible_repeat_ids = (
            {
                example_id for example_id, candidate in remaining.items()
                if isinstance(candidate.payload, WordSenseExample)
                and candidate.payload.lemma_key in known_pair_keys
            }
            if selected_repeats < required_repeats else set()
        )
        deferred = []
        chosen_entry = None
        while heap:
            entry = heapq.heappop(heap)
            _, candidate_id, candidate_version, _ = entry
            if candidate_id not in remaining or candidate_version != versions[candidate_id]:
                continue
            if eligible_repeat_ids and candidate_id not in eligible_repeat_ids:
                deferred.append(entry)
                continue
            chosen_entry = entry
            break
        for entry in deferred:
            heapq.heappush(heap, entry)
        if chosen_entry is None:
            break
        negative_score, chosen_id, version, detail = chosen_entry
        if chosen_id not in remaining or version != versions[chosen_id]:
            continue
        chosen = remaining.pop(chosen_id)
        selected.append(chosen)
        if isinstance(chosen.payload, WordSenseExample) and chosen.payload.lemma_key in known_pair_keys:
            selected_repeats += 1
        if selection_trace is not None:
            selection_trace.append(detail)

        if model is not None:
            payload = chosen.payload
            key = (normalize_lemma(payload.lemma), payload.part_of_speech)
            planned_pair_counts[key] += 1
            unique_features = set(payload.context_features)
            for feature in unique_features:
                planned_feature_counts[(key, feature)] += 1
            predicted = signals.get(chosen_id, TrainingSignal()).predicted_sense
            if predicted in chosen.candidates:
                planned_sense_counts[(key, predicted)] += 1
                for feature in unique_features:
                    planned_sense_feature_counts[(key, predicted, feature)] += 1

            # Only this pair's evidence profile changed. Push fresh heap entries
            # for its remaining queries; stale versions are skipped on pop.
            for sibling_id in pair_groups.get(key, ()):
                sibling = remaining.get(sibling_id)
                if sibling is None:
                    continue
                versions[sibling_id] += 1
                sibling_score, sibling_detail = score_candidate(sibling)
                heapq.heappush(
                    heap,
                    (-sibling_score, sibling_id, versions[sibling_id], sibling_detail),
                )

    return tuple(selected)



def _summarise_acquisition_trace(trace: Sequence[dict]) -> dict:
    """Compactly summarize evidence states and score components for a batch."""
    if not trace:
        return {"selected_examples": 0}
    component_names = (
        "uncertainty", "disagreement", "error", "novelty",
        "predicted_sense_diversity", "known_lemma_support", "lemma_rarity",
        "pair_evidence", "sense_evidence", "context_evidence",
        "expected_learning_value",
    )
    result = {
        "selected_examples": len(trace),
        "mean_total_score": sum(row["total_score"] for row in trace) / len(trace),
        "mean_pair_support_before": sum(row["pair_support_before"] for row in trace) / len(trace),
        "share_queries_for_previously_seen_pairs": (
            sum(row["pair_support_before"] > 0 for row in trace) / len(trace)
        ),
        "mean_candidate_sense_support_coverage_before": sum(
            row["candidate_sense_support_coverage"] for row in trace
        ) / len(trace),
        "mean_predicted_sense_support_before": sum(
            row["predicted_sense_support_before"] for row in trace
        ) / len(trace),
        "mean_context_feature_coverage_before": sum(
            row["context_feature_coverage"] for row in trace
        ) / len(trace),
        "mean_pair_evidence_deficit": sum(
            row["pair_evidence_deficit"] for row in trace
        ) / len(trace),
        "mean_sense_evidence_deficit": sum(
            row["sense_evidence_deficit"] for row in trace
        ) / len(trace),
        "mean_context_evidence_deficit": sum(
            row["context_evidence_deficit"] for row in trace
        ) / len(trace),
    }
    for name in component_names:
        result[f"mean_score_component_{name}"] = sum(
            row["components"][name] for row in trace
        ) / len(trace)
    return result


def compare_adaptive_to_random_on_semcor(
    train_examples: Iterable[SemanticTrainingExample],
    development_examples: Iterable[SemanticTrainingExample],
    test_examples: Iterable[SemanticTrainingExample],
    graph: WordNetLexicalGraph,
    *,
    budgets: Sequence[int],
    random_seeds: Sequence[int] = (11, 29, 47),
    primary_budget: int,
    test_budgets: Sequence[int] | None = None,
    alpha: float = 0.25,
    novelty_weight: float = 0.18,
    target_diversity_weight: float = 0.02,
    known_lemma_support_weight: float = 0.0,
    lemma_rarity_weight: float = 0.01,
    uncertainty_weight: float = 0.42,
    disagreement_weight: float = 0.32,
    error_weight: float = 0.05,
    pair_evidence_weight: float = 0.0,
    sense_evidence_weight: float = 0.0,
    context_evidence_weight: float = 0.0,
    expected_value_weight: float = 0.0,
    repeat_fraction: float = 0.0,
    policy_name: str = "adaptive_baseline",
    capture_selection_trace: bool = False,
) -> dict:
    """Run iterative label-free active selection against matched random subsets.

    Each seed defines one random bootstrap shared by the adaptive and random
    arms. At each budget the adaptive arm fits on its currently selected labels,
    predicts the still-unlabelled pool (gold fields are blanked before every
    predictor call), and requests the next batch. The random arm adds the same
    number of items from that seed's precomputed random order.

    The train documents alone supply selectable labels. Development metrics are
    reported at every budget. The frozen test split is evaluated only at the
    predeclared primary and full-query-pool checkpoints; the query pool may be
    a deterministic cap of the complete SemCor training split. Test documents
    are never used to select examples, tune thresholds or choose the budget.
    """
    all_train_rows = _sense_payloads(tuple(train_examples), required_split="train")
    dev_items = tuple(development_examples)
    test_items = tuple(test_examples)
    dev_rows = _sense_payloads(dev_items, required_split="dev")
    test_rows = _sense_payloads(test_items, required_split="test")
    if not all_train_rows or not dev_rows or not test_rows:
        raise ValueError("train, development and test splits must all be non-empty")

    # This filter uses only the known lemma/POS candidate inventory, not the
    # gold synset. A gold target absent from a non-empty candidate set remains
    # selectable and is counted as a learner candidate miss after annotation.
    train_rows = tuple(
        row for row in all_train_rows if row[0].candidate_count > 0
    )
    if not train_rows:
        raise ValueError("SemCor training split has no lemma/POS WordNet candidates")
    all_train_items = tuple(item for item, _ in all_train_rows)
    train_items = tuple(item for item, _ in train_rows)
    train_target_covered = sum(
        int(payload.gold_synset_id in item.candidates)
        for item, payload in train_rows
    )
    train_all_target_covered = sum(
        int(payload.gold_synset_id in item.candidates)
        for item, payload in all_train_rows
    )
    if len({item.example_id for item in train_items}) != len(train_items):
        raise ValueError("training example IDs must be unique")
    payload_by_id = {item.example_id: payload for item, payload in train_rows}
    document_sets = {
        name: {f"{payload.genre}/{payload.document_id}" for _, payload in rows}
        for name, rows in (
            ("train", all_train_rows),
            ("dev", dev_rows),
            ("test", test_rows),
        )
    }
    if document_sets["train"] & document_sets["dev"]:
        raise ValueError("training and development documents overlap")
    if document_sets["train"] & document_sets["test"]:
        raise ValueError("training and test documents overlap")
    if document_sets["dev"] & document_sets["test"]:
        raise ValueError("development and test documents overlap")

    budget_values = tuple(sorted(set(budgets)))
    if not budget_values or any(not isinstance(value, int) or value < 1 for value in budget_values):
        raise ValueError("budgets must contain positive integers")
    if len(budget_values) != len(tuple(budgets)):
        raise ValueError("budgets must be unique")
    if budget_values[-1] > len(train_items):
        raise ValueError("budget exceeds the available SemCor training examples")
    if primary_budget not in budget_values:
        raise ValueError("primary_budget must be one of the requested budgets")
    test_budget_values = tuple(sorted(set(
        test_budgets if test_budgets is not None else (primary_budget, budget_values[-1])
    )))
    if any(value not in budget_values for value in test_budget_values):
        raise ValueError("test_budgets must be requested learning-curve budgets")
    if budget_values[0] > primary_budget:
        raise ValueError("primary_budget must not be smaller than the bootstrap budget")

    seeds = tuple(random_seeds)
    if not seeds or any(not isinstance(seed, int) or seed < 0 for seed in seeds):
        raise ValueError("random_seeds must contain non-negative integers")
    if len(set(seeds)) != len(seeds):
        raise ValueError("random_seeds must be unique")

    sampler = CurriculumSampler()
    per_seed: dict[str, dict] = {}
    paired_deltas: list[dict] = []
    test_methods = ("mfs", "gloss_overlap", "contextual_nb")

    for seed in seeds:
        random_order = _stable_random_order(train_items, seed=seed)
        bootstrap = list(random_order[:budget_values[0]])
        selected_ids = {item.example_id for item in bootstrap}
        adaptive_selected = list(bootstrap)
        random_selected = list(bootstrap)
        adaptive_remaining = [
            item for item in train_items if item.example_id not in selected_ids
        ]
        random_remaining = [
            item for item in random_order if item.example_id not in selected_ids
        ]

        adaptive_model, adaptive_fit = _fit_sparse_wsd(
            adaptive_selected, payload_by_id, graph, alpha=alpha
        )
        random_model, random_fit = _fit_sparse_wsd(
            random_selected, payload_by_id, graph, alpha=alpha
        )
        adaptive_curve: list[dict] = []
        random_curve: list[dict] = []

        for budget in budget_values:
            additional = budget - len(adaptive_selected)
            if additional < 0:
                raise ValueError("learning-curve budgets must be increasing")

            acquisition_diagnostics = None
            if additional:
                predictors = (
                    lambda query, lexical_graph, model=adaptive_model: model.predict(
                        query, lexical_graph, method="contextual_nb"
                    ),
                    lambda query, lexical_graph, model=adaptive_model: model.predict(
                        query, lexical_graph, method="gloss_overlap"
                    ),
                )
                raw_signals = sense_model_signals(
                    adaptive_remaining, graph, predictors
                )
                selection_signals = _with_label_free_novelty(
                    adaptive_remaining, raw_signals, adaptive_model
                )
                selection_trace: list[dict] | None = [] if capture_selection_trace else None
                chosen = _select_active_batch(
                    adaptive_remaining,
                    selection_signals,
                    budget=additional,
                    novelty_weight=novelty_weight,
                    target_diversity_weight=target_diversity_weight,
                    known_lemma_support_weight=known_lemma_support_weight,
                    lemma_rarity_weight=lemma_rarity_weight,
                    uncertainty_weight=uncertainty_weight,
                    disagreement_weight=disagreement_weight,
                    error_weight=error_weight,
                    pair_evidence_weight=pair_evidence_weight,
                    sense_evidence_weight=sense_evidence_weight,
                    context_evidence_weight=context_evidence_weight,
                    expected_value_weight=expected_value_weight,
                    graph=graph,
                    repeat_fraction=repeat_fraction,
                    known_lemma_keys=adaptive_model.training_keys,
                    model=adaptive_model,
                    selection_trace=selection_trace,
                )
                if selection_trace is not None:
                    acquisition_diagnostics = _summarise_acquisition_trace(selection_trace)
                if len(chosen) != additional:
                    raise ValueError("adaptive sampler returned an incomplete batch")
                chosen_ids = {item.example_id for item in chosen}
                adaptive_selected.extend(chosen)
                adaptive_remaining = [
                    item for item in adaptive_remaining
                    if item.example_id not in chosen_ids
                ]
                adaptive_model, adaptive_fit = _fit_sparse_wsd(
                    adaptive_selected, payload_by_id, graph, alpha=alpha
                )

                random_batch = random_remaining[:additional]
                if len(random_batch) != additional:
                    raise ValueError("random sampler returned an incomplete batch")
                random_selected.extend(random_batch)
                random_remaining = random_remaining[additional:]
                random_model, random_fit = _fit_sparse_wsd(
                    random_selected, payload_by_id, graph, alpha=alpha
                )

            adaptive_dev = evaluate_word_sense_model(
                adaptive_model, dev_items, graph, expected_split="dev",
                methods=test_methods,
            )
            random_dev = evaluate_word_sense_model(
                random_model, dev_items, graph, expected_split="dev",
                methods=test_methods,
            )
            adaptive_row = {
                "budget": budget,
                "budget_fraction": budget / len(train_items),
                "selected_examples": len(adaptive_selected),
                "selected_lemmas": len({item.lemma_key for item in adaptive_selected}),
                "training_annotations_used": adaptive_fit.get("training_annotations_used", 0),
                "training_candidate_misses": adaptive_fit.get(
                    "training_labels_not_in_wordnet_candidates", 0
                ),
                "development_candidate_coverage": adaptive_dev["candidate_coverage"],
                "development": adaptive_dev["methods"],
            }
            if acquisition_diagnostics is not None:
                adaptive_row["acquisition_diagnostics"] = acquisition_diagnostics
            random_row = {
                "budget": budget,
                "budget_fraction": budget / len(train_items),
                "selected_examples": len(random_selected),
                "selected_lemmas": len({item.lemma_key for item in random_selected}),
                "training_annotations_used": random_fit.get("training_annotations_used", 0),
                "training_candidate_misses": random_fit.get(
                    "training_labels_not_in_wordnet_candidates", 0
                ),
                "development_candidate_coverage": random_dev["candidate_coverage"],
                "development": random_dev["methods"],
            }
            if budget in test_budget_values:
                adaptive_test = evaluate_word_sense_model(
                    adaptive_model, test_items, graph, expected_split="test",
                    methods=test_methods,
                )
                random_test = evaluate_word_sense_model(
                    random_model, test_items, graph, expected_split="test",
                    methods=test_methods,
                )
                adaptive_row["frozen_test_candidate_coverage"] = adaptive_test["candidate_coverage"]
                random_row["frozen_test_candidate_coverage"] = random_test["candidate_coverage"]
                adaptive_row["frozen_test"] = adaptive_test["methods"]
                random_row["frozen_test"] = random_test["methods"]
                for method in test_methods:
                    adaptive_accuracy = adaptive_test["methods"][method]["top1_accuracy"]
                    random_accuracy = random_test["methods"][method]["top1_accuracy"]
                    paired_deltas.append({
                        "seed": seed,
                        "budget": budget,
                        "budget_fraction": budget / len(train_items),
                        "method": method,
                        "adaptive_accuracy": adaptive_accuracy,
                        "random_accuracy": random_accuracy,
                        "paired_delta": adaptive_accuracy - random_accuracy,
                    })
            adaptive_curve.append(adaptive_row)
            random_curve.append(random_row)

        per_seed[str(seed)] = {
            "bootstrap_examples": len(bootstrap),
            "bootstrap_example_ids": [item.example_id for item in bootstrap],
            "adaptive": adaptive_curve,
            "random": random_curve,
        }

    summaries: list[dict] = []
    for budget in test_budget_values:
        for method in test_methods:
            rows = [
                row for row in paired_deltas
                if row["budget"] == budget and row["method"] == method
            ]
            deltas = [row["paired_delta"] for row in rows]
            mean_delta = sum(deltas) / len(deltas)
            variance = (
                sum((value - mean_delta) ** 2 for value in deltas) / (len(deltas) - 1)
                if len(deltas) > 1 else 0.0
            )
            summaries.append({
                "budget": budget,
                "budget_fraction": budget / len(train_items),
                "method": method,
                "seeds": len(deltas),
                "mean_paired_delta": mean_delta,
                "sample_standard_deviation": variance ** 0.5,
                "positive_seed_count": sum(value > 0 for value in deltas),
                "negative_seed_count": sum(value < 0 for value in deltas),
                "tie_seed_count": sum(value == 0 for value in deltas),
            })

    return {
        "schema": "WISE.SemCorAdaptiveSamplingReport.v1",
        "selection_policy": {
            "adaptive": "greedy_label_free_evidence_aware_batch_uncertainty_disagreement_pair_sense_context_support",
            "adaptive_policy_name": policy_name,
            "adaptive_score_weights": {
                "uncertainty": uncertainty_weight,
                "disagreement": disagreement_weight,
                "preselection_error": error_weight,
                "unseen_lemma_pos_novelty": novelty_weight,
                "predicted_sense_rarity_within_lemma": target_diversity_weight,
                "known_lemma_pos_revisit": known_lemma_support_weight,
                "lemma_rarity": lemma_rarity_weight,
                "pair_evidence_deficit": pair_evidence_weight,
                "candidate_sense_evidence_deficit": sense_evidence_weight,
                "context_feature_evidence_deficit": context_evidence_weight,
                "expected_information_gain": expected_value_weight,
                "controlled_repeat_fraction": repeat_fraction,
            },
            "expected_learning_value": {
                "method": "posterior expected entropy reduction after simulating each possible annotation label",
                "uses_gold_labels": False,
                "calibrated_learning_curve_estimate": False,
            },
            "evidence_tracking": {
                "pair_support": "usable labelled annotations already fitted for the lemma/POS pair",
                "sense_support": "labelled support for candidate synsets plus label-free predicted-sense exposure within the current batch",
                "context_support": "per-pair feature document frequencies and predicted-sense feature frequencies",
                "batch_updates": "provisional pair, predicted-sense and context counts reduce redundant selections within the same batch",
                "gold_labels_used_for_acquisition": False,
                "preselection_error_signal_available": False,
                "missing_prediction_is_maximum_uncertainty": False,
            },
            "adaptive_batch_complexity": "initial O(N log N), then rescoring only same-pair candidates after each selection",
            "random": "seeded_random_order",
            "shared_bootstrap_per_seed": True,
            "query_predictions_have_gold_labels_removed": True,
            "gold_labels_used_in_selection": False,
            "selection_uses_development_or_test_documents": False,
        },
        "dataset": {
            "training_annotations_total": len(all_train_rows),
            "training_examples_queryable_from_lemma_pos_inventory": len(train_items),
            "training_examples_without_any_wordnet_candidate": (
                len(all_train_rows) - len(train_items)
            ),
            "training_gold_in_candidate_coverage_for_queryable_examples": (
                train_target_covered / len(train_items)
            ),
            "training_gold_in_candidate_coverage_all_annotations": (
                train_all_target_covered / len(all_train_rows)
            ),
            "development_examples": len(dev_rows),
            "development_gold_in_candidate_coverage": (
                sum(int(item.target in item.candidates) for item, _ in dev_rows)
                / len(dev_rows)
            ),
            "test_examples": len(test_rows),
            "test_gold_in_candidate_coverage": (
                sum(int(item.target in item.candidates) for item, _ in test_rows)
                / len(test_rows)
                if test_budget_values else None
            ),
            "training_documents": len(document_sets["train"]),
            "development_documents": len(document_sets["dev"]),
            "test_documents": len(document_sets["test"]),
            "no_document_overlap": True,
        },
        "protocol": {
            "budgets": list(budget_values),
            "primary_budget": primary_budget,
            "test_evaluated_budgets": list(test_budget_values),
            "random_seeds": list(seeds),
            "alpha": alpha,
            "test_used_for_selection_or_tuning": False,
            "threshold_calibration_performed": False,
            "semcor_or_wordnet_reloaded_per_budget": False,
        },
        "per_seed": per_seed,
        "paired_test_deltas": paired_deltas,
        "paired_test_summary": summaries,
    }


def compare_semcor_sampling_ablations(
    train_examples: Iterable[SemanticTrainingExample],
    development_examples: Iterable[SemanticTrainingExample],
    test_examples: Iterable[SemanticTrainingExample],
    graph: WordNetLexicalGraph,
    *,
    budgets: Sequence[int],
    random_seeds: Sequence[int] = (11, 29, 47),
    primary_budget: int,
    alpha: float = 0.25,
    policy_names: Sequence[str] | None = None,
    evaluate_all_policies_on_test: bool = False,
) -> dict:
    """Screen predeclared active-sampling policies on dev, then test one policy.

    All corpus examples and the WordNet graph are supplied by the caller and
    reused in memory. Candidate policies are screened without evaluating the
    test split. The policy with the highest mean development contextual-NB
    top-1 accuracy at the primary budget is then evaluated once on frozen test.
    """
    policy_configs: dict[str, dict[str, float]] = {
        "baseline_novelty": {
            "novelty_weight": 0.18,
            "target_diversity_weight": 0.02,
            "known_lemma_support_weight": 0.00,
            "lemma_rarity_weight": 0.01,
        },
        "reduced_novelty": {
            "novelty_weight": 0.06,
            "target_diversity_weight": 0.11,
            "known_lemma_support_weight": 0.03,
            "lemma_rarity_weight": 0.01,
        },
        "balanced_revisit": {
            "novelty_weight": 0.02,
            "target_diversity_weight": 0.12,
            "known_lemma_support_weight": 0.06,
            "lemma_rarity_weight": 0.01,
        },
        "novelty_off": {
            "novelty_weight": 0.00,
            "target_diversity_weight": 0.14,
            "known_lemma_support_weight": 0.06,
            "lemma_rarity_weight": 0.01,
        },
        "evidence_aware_hybrid": {
            "uncertainty_weight": 0.30,
            "disagreement_weight": 0.25,
            "error_weight": 0.00,
            "novelty_weight": 0.05,
            "target_diversity_weight": 0.05,
            "known_lemma_support_weight": 0.00,
            "lemma_rarity_weight": 0.00,
            "pair_evidence_weight": 0.10,
            "sense_evidence_weight": 0.15,
            "context_evidence_weight": 0.10,
        },
        "evidence_aware_uncertainty": {
            "uncertainty_weight": 0.40,
            "disagreement_weight": 0.30,
            "error_weight": 0.00,
            "novelty_weight": 0.02,
            "target_diversity_weight": 0.03,
            "known_lemma_support_weight": 0.00,
            "lemma_rarity_weight": 0.00,
            "pair_evidence_weight": 0.08,
            "sense_evidence_weight": 0.10,
            "context_evidence_weight": 0.07,
        },
        "expected_information_gain": {
            "uncertainty_weight": 0.20,
            "disagreement_weight": 0.15,
            "error_weight": 0.00,
            "novelty_weight": 0.02,
            "target_diversity_weight": 0.03,
            "known_lemma_support_weight": 0.00,
            "lemma_rarity_weight": 0.00,
            "pair_evidence_weight": 0.00,
            "sense_evidence_weight": 0.00,
            "context_evidence_weight": 0.00,
            "expected_value_weight": 0.45,
        },
        "controlled_repeat_information_gain": {
            "uncertainty_weight": 0.20,
            "disagreement_weight": 0.15,
            "error_weight": 0.00,
            "novelty_weight": 0.00,
            "target_diversity_weight": 0.03,
            "known_lemma_support_weight": 0.00,
            "lemma_rarity_weight": 0.00,
            "pair_evidence_weight": 0.00,
            "sense_evidence_weight": 0.00,
            "context_evidence_weight": 0.00,
            "expected_value_weight": 0.45,
            "repeat_fraction": 0.30,
        },
        "evidence_aware_context": {
            "uncertainty_weight": 0.25,
            "disagreement_weight": 0.20,
            "error_weight": 0.00,
            "novelty_weight": 0.03,
            "target_diversity_weight": 0.04,
            "known_lemma_support_weight": 0.00,
            "lemma_rarity_weight": 0.00,
            "pair_evidence_weight": 0.12,
            "sense_evidence_weight": 0.18,
            "context_evidence_weight": 0.18,
        },
    }
    selected_names = tuple(policy_names) if policy_names is not None else tuple(policy_configs)
    if not selected_names or len(set(selected_names)) != len(selected_names):
        raise ValueError("policy_names must contain unique known policy names")
    unknown = set(selected_names) - set(policy_configs)
    if unknown:
        raise ValueError(f"unknown policy names: {sorted(unknown)}")
    train_examples = tuple(train_examples)
    development_examples = tuple(development_examples)
    test_examples = tuple(test_examples)
    selected_configs = {name: policy_configs[name] for name in selected_names}
    screened: list[dict] = []
    policy_reports: dict[str, dict] = {}
    for name, config in selected_configs.items():
        dev_only = compare_adaptive_to_random_on_semcor(
            train_examples,
            development_examples,
            test_examples,
            graph,
            budgets=budgets,
            random_seeds=random_seeds,
            primary_budget=primary_budget,
            test_budgets=(primary_budget,) if evaluate_all_policies_on_test else (),
            alpha=alpha,
            policy_name=name,
            capture_selection_trace=True,
            **config,
        )
        policy_reports[name] = dev_only
        seed_rows: list[dict] = []
        for seed, seed_report in sorted(dev_only["per_seed"].items()):
            primary_row = next(
                row for row in seed_report["adaptive"]
                if row["budget"] == primary_budget
            )
            contextual = primary_row["development"]["contextual_nb"]
            seed_rows.append({
                "seed": int(seed),
                "contextual_nb_top1_accuracy": contextual["top1_accuracy"],
                "contextual_nb_coverage": contextual["coverage"],
                "contextual_nb_selective_accuracy": contextual["selective_accuracy"],
                "selected_distinct_lemmas": primary_row["selected_lemmas"],
            })
        mean_accuracy = sum(
            row["contextual_nb_top1_accuracy"] for row in seed_rows
        ) / len(seed_rows)
        mean_coverage = sum(
            row["contextual_nb_coverage"] for row in seed_rows
        ) / len(seed_rows)
        mean_selective = sum(
            row["contextual_nb_selective_accuracy"] or 0.0 for row in seed_rows
        ) / len(seed_rows)
        mean_lemmas = sum(
            row["selected_distinct_lemmas"] for row in seed_rows
        ) / len(seed_rows)
        test_seed_results = []
        if evaluate_all_policies_on_test:
            for seed, seed_report in sorted(dev_only["per_seed"].items()):
                adaptive_test = next(row for row in seed_report["adaptive"] if row["budget"] == primary_budget)["frozen_test"]["contextual_nb"]
                random_test = next(row for row in seed_report["random"] if row["budget"] == primary_budget)["frozen_test"]["contextual_nb"]
                test_seed_results.append({
                    "seed": int(seed),
                    "adaptive": {
                        **{key: adaptive_test[key] for key in ("top1_accuracy", "coverage", "selective_accuracy")},
                        "by_training_support": adaptive_test.get("by_training_support", {}),
                    },
                    "random": {
                        **{key: random_test[key] for key in ("top1_accuracy", "coverage", "selective_accuracy")},
                        "by_training_support": random_test.get("by_training_support", {}),
                    },
                    "acquisition_batches": [
                        {
                            "budget": row["budget"],
                            "diagnostics": row.get("acquisition_diagnostics"),
                        }
                        for row in seed_report["adaptive"]
                        if row.get("acquisition_diagnostics") is not None
                    ],
                })
        screened.append({
            "policy": name,
            "weights": config,
            "mean_dev_contextual_nb_top1_accuracy": mean_accuracy,
            "mean_dev_contextual_nb_coverage": mean_coverage,
            "mean_dev_contextual_nb_selective_accuracy": mean_selective,
            "mean_selected_distinct_lemmas": mean_lemmas,
            "seed_results": seed_rows,
            "frozen_test_seed_results": test_seed_results,
            "frozen_test_evaluated": evaluate_all_policies_on_test,
            "test_used_for_selection_or_tuning": False,
        })

    # The development-set decision is fully specified before the frozen test
    # evaluation. Alphabetical policy name is the deterministic tie-break.
    selected_screen = sorted(
        screened,
        key=lambda row: (
            -row["mean_dev_contextual_nb_top1_accuracy"],
            row["policy"],
        ),
    )[0]
    selected_name = selected_screen["policy"]
    selected_config = selected_configs[selected_name]
    if evaluate_all_policies_on_test:
        final_report = policy_reports[selected_name]
    else:
        final_report = compare_adaptive_to_random_on_semcor(
            train_examples,
            development_examples,
            test_examples,
            graph,
            budgets=budgets,
            random_seeds=random_seeds,
            primary_budget=primary_budget,
            test_budgets=(primary_budget,),
            alpha=alpha,
            policy_name=selected_name,
            capture_selection_trace=True,
            **selected_config,
        )
    final_report["schema"] = "WISE.SemCorSamplingAblationReport.v1"
    final_report["policy_screening"] = screened
    final_report["candidate_policy_configs"] = selected_configs
    final_report["selected_policy_name"] = selected_name
    final_report["selection_rule"] = (
        "Highest mean development contextual-NB top-1 accuracy at the "
        "predeclared primary budget across the fixed seeds; alphabetical "
        "policy-name tie-break. Test data is not used for screening."
    )
    final_report["protocol"]["screening_policy_count"] = len(selected_configs)
    final_report["protocol"]["policy_screening_test_evaluations"] = (
        len(selected_configs) * len(tuple(random_seeds)) if evaluate_all_policies_on_test else 0
    )
    final_report["protocol"]["selected_policy_test_evaluations"] = (
        len(tuple(random_seeds)) if not evaluate_all_policies_on_test else 0
    )
    final_report["protocol"]["selected_policy_test_checkpoints"] = 1
    final_report["protocol"]["all_predeclared_policies_evaluated_on_frozen_test"] = evaluate_all_policies_on_test
    if evaluate_all_policies_on_test:
        final_report["policy_test_results"] = [
            {
                "policy": row["policy"],
                "seed_results": row["frozen_test_seed_results"],
                "mean_adaptive_top1": sum(item["adaptive"]["top1_accuracy"] for item in row["frozen_test_seed_results"]) / len(row["frozen_test_seed_results"]),
                "mean_adaptive_coverage": sum(item["adaptive"]["coverage"] for item in row["frozen_test_seed_results"]) / len(row["frozen_test_seed_results"]),
                "mean_adaptive_selective_accuracy": sum((item["adaptive"]["selective_accuracy"] or 0.0) for item in row["frozen_test_seed_results"]) / len(row["frozen_test_seed_results"]),
                "mean_random_top1": sum(item["random"]["top1_accuracy"] for item in row["frozen_test_seed_results"]) / len(row["frozen_test_seed_results"]),
                "mean_random_coverage": sum(item["random"]["coverage"] for item in row["frozen_test_seed_results"]) / len(row["frozen_test_seed_results"]),
                "mean_random_selective_accuracy": sum((item["random"]["selective_accuracy"] or 0.0) for item in row["frozen_test_seed_results"]) / len(row["frozen_test_seed_results"]),
            }
            for row in screened
        ]
    final_report["protocol"]["test_used_for_selection_or_tuning"] = False
    return final_report

