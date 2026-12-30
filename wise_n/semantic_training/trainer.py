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
from ..wordnet_semantics_v15 import WordNetLexicalGraph
from .curriculum import CurriculumSampler, TrainingSignal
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
        "training_annotations_used": fit_stats.get("training_annotations_used", 0),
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
