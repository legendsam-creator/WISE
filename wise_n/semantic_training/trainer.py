"""Train and evaluate existing WISE learners through the semantic curriculum."""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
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
        for _, example in rows:
            prediction = model.predict(example, graph, method=method)
            bucket = per_pos.setdefault(example.part_of_speech, Counter())
            bucket["total"] += 1
            if prediction.top_synset_id is not None:
                answered += 1
                bucket["answered"] += 1
                if prediction.top_synset_id == example.gold_synset_id:
                    correct += 1
                    bucket["correct"] += 1
        method_reports[method] = {
            "top1_accuracy": correct / total if total else 0.0,
            "coverage": answered / total if total else 0.0,
            "selective_accuracy": correct / answered if answered else None,
            "correct": correct,
            "answered": answered,
            "total": total,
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
        learner_key = (metadata.get("lemma", ""), metadata.get("pos", ""))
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
) -> tuple[SemanticTrainingExample, ...]:
    """Rank one label-free acquisition batch with explicit novelty/revisit weights.

    The four adjustable components trade off unseen lemma/POS discovery,
    predicted-sense coverage within a lemma, and additional evidence for
    lemma/POS pairs already represented in the fitted learner.
    """
    weights = (
        novelty_weight,
        target_diversity_weight,
        known_lemma_support_weight,
        lemma_rarity_weight,
    )
    if any(not 0.0 <= float(weight) <= 1.0 for weight in weights):
        raise ValueError("active-selection weights must be between 0 and 1")
    pool = tuple(candidates)
    if any(item.split != "train" for item in pool):
        raise ValueError("active selection accepts training examples only")
    if not isinstance(budget, int) or budget < 1:
        raise ValueError("budget must be a positive integer")
    if len({item.example_id for item in pool}) != len(pool):
        raise ValueError("active selection requires unique example IDs")
    if not pool:
        return ()

    known_keys = set(known_lemma_keys)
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

    ranked: list[tuple[float, str, SemanticTrainingExample]] = []
    for item in pool:
        signal = signals.get(item.example_id, TrainingSignal())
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
        score = (
            0.42 * signal.uncertainty
            + 0.32 * signal.disagreement
            + novelty_weight * signal.novelty
            + 0.05 * signal.error
            + target_diversity_weight * target_rarity
            + known_lemma_support_weight * known_lemma_support
            + lemma_rarity_weight * lemma_rarity
        )
        ranked.append((score, item.example_id, item))
    ranked.sort(key=lambda row: (-row[0], row[1]))
    return tuple(row[2] for row in ranked[: min(budget, len(ranked))])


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
    policy_name: str = "adaptive_baseline",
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
                chosen = _select_active_batch(
                    adaptive_remaining,
                    selection_signals,
                    budget=additional,
                    novelty_weight=novelty_weight,
                    target_diversity_weight=target_diversity_weight,
                    known_lemma_support_weight=known_lemma_support_weight,
                    lemma_rarity_weight=lemma_rarity_weight,
                    known_lemma_keys=adaptive_model.training_keys,
                )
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
            "adaptive": "iterative_one_pass_ranked_batch_model_uncertainty_disagreement_novelty_predicted_sense_diversity_known_lemma_revisit",
            "adaptive_policy_name": policy_name,
            "adaptive_score_weights": {
                "uncertainty": 0.42,
                "disagreement": 0.32,
                "error": 0.05,
                "unseen_lemma_pos_novelty": novelty_weight,
                "predicted_sense_rarity_within_lemma": target_diversity_weight,
                "known_lemma_pos_revisit": known_lemma_support_weight,
                "lemma_rarity": lemma_rarity_weight,
            },
            "adaptive_batch_complexity": "O(N log N) per acquisition batch",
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
    }
    screened: list[dict] = []
    for name, config in policy_configs.items():
        dev_only = compare_adaptive_to_random_on_semcor(
            train_examples,
            development_examples,
            test_examples,
            graph,
            budgets=budgets,
            random_seeds=random_seeds,
            primary_budget=primary_budget,
            test_budgets=(),
            alpha=alpha,
            policy_name=name,
            **config,
        )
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
        screened.append({
            "policy": name,
            "weights": config,
            "mean_dev_contextual_nb_top1_accuracy": mean_accuracy,
            "mean_dev_contextual_nb_coverage": mean_coverage,
            "mean_dev_contextual_nb_selective_accuracy": mean_selective,
            "mean_selected_distinct_lemmas": mean_lemmas,
            "seed_results": seed_rows,
            "test_evaluated_during_screening": False,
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
    selected_config = policy_configs[selected_name]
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
        **selected_config,
    )
    final_report["schema"] = "WISE.SemCorSamplingAblationReport.v1"
    final_report["policy_screening"] = screened
    final_report["candidate_policy_configs"] = policy_configs
    final_report["selected_policy_name"] = selected_name
    final_report["selection_rule"] = (
        "Highest mean development contextual-NB top-1 accuracy at the "
        "predeclared primary budget across the fixed seeds; alphabetical "
        "policy-name tie-break. Test data is not used for screening."
    )
    final_report["protocol"]["screening_policy_count"] = len(policy_configs)
    final_report["protocol"]["policy_screening_test_evaluations"] = 0
    final_report["protocol"]["selected_policy_test_evaluations"] = len(tuple(random_seeds))
    final_report["protocol"]["selected_policy_test_checkpoints"] = 1
    final_report["protocol"]["test_used_for_selection_or_tuning"] = False
    return final_report

