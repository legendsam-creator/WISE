"""Paired SemCor experiment isolating repeated lemma/POS evidence.

Only the forced repeat quota differs between arms. Both arms share the same
seed-specific bootstrap, acquisition score weights, query pool, budgets and
frozen evaluation documents.
"""
from __future__ import annotations

from dataclasses import replace
from math import sqrt
from statistics import mean, stdev
from typing import Iterable, Sequence

from ..word_sense_v16 import WordSenseExample
from .curriculum import sense_model_signals
from .objectives import SemanticTrainingExample
from .trainer import (
    _fit_sparse_wsd,
    _sense_payloads,
    _stable_random_order,
    _summarise_acquisition_trace,
    _select_active_batch,
    _with_label_free_novelty,
    evaluate_word_sense_model,
)
from ..wordnet_semantics_v15 import WordNetLexicalGraph


# Fixed for both arms. The repeat quota is intentionally not included here.
REPEAT_ABLATION_SCORE_WEIGHTS = {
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
}
_COVERAGE_FRACTIONS = (0.25, 0.50, 0.75, 1.00)
_METHODS = ("contextual_nb",)


def _rank_contextual_test_predictions(
    model,
    test_examples: Sequence[SemanticTrainingExample],
    graph: WordNetLexicalGraph,
) -> tuple[int, list[tuple[str, float, bool]]]:
    """Rank predictions by confidence; gold labels are used only after ranking."""
    rows = _sense_payloads(tuple(test_examples), required_split="test")
    ranked: list[tuple[str, float, bool]] = []
    seen_ids: set[str] = set()
    for item, example in rows:
        if item.example_id in seen_ids:
            raise ValueError("test example IDs must be unique")
        seen_ids.add(item.example_id)
        prediction = model.predict(
            replace(example, gold_synset_id=""),
            graph,
            method="contextual_nb",
        )
        if prediction.top_synset_id is None or prediction.confidence is None:
            continue
        ranked.append((
            item.example_id,
            float(prediction.confidence),
            prediction.top_synset_id == example.gold_synset_id,
        ))
    ranked.sort(key=lambda row: (-row[1], row[0]))
    return len(rows), ranked


def _matched_coverage_curve(
    no_repeat: Sequence[tuple[str, float, bool]],
    repeat: Sequence[tuple[str, float, bool]],
    *,
    total_examples: int,
    scope: str,
) -> list[dict]:
    """Compare confidence-ranked selective accuracy at identical accepted counts."""
    if total_examples < 1:
        raise ValueError("total_examples must be positive")
    no_repeat_rows = sorted(no_repeat, key=lambda row: (-row[1], row[0]))
    repeat_rows = sorted(repeat, key=lambda row: (-row[1], row[0]))
    capacity = min(len(no_repeat_rows), len(repeat_rows))
    if capacity == 0:
        return []

    points = []
    for fraction in _COVERAGE_FRACTIONS:
        accepted = max(1, min(capacity, int(round(capacity * fraction))))

        def metrics(rows: Sequence[tuple[str, float, bool]]) -> dict:
            chosen = rows[:accepted]
            correct = sum(int(row[2]) for row in chosen)
            return {
                "accepted": accepted,
                "correct": correct,
                "selective_accuracy": correct / accepted,
                "coverage": accepted / total_examples,
                "mean_confidence": mean(row[1] for row in chosen),
            }

        points.append({
            "scope": scope,
            "capacity_fraction": fraction,
            "matched_predictions": accepted,
            "available_capacity": capacity,
            "test_coverage": accepted / total_examples,
            "no_forced_repeats": metrics(no_repeat_rows),
            "repeat_quota": metrics(repeat_rows),
            "repeat_minus_control_selective_accuracy": (
                metrics(repeat_rows)["selective_accuracy"]
                - metrics(no_repeat_rows)["selective_accuracy"]
            ),
            "ranking_rule": "confidence descending, example ID ascending for ties",
        })
    return points


def _matched_coverage_report(
    no_repeat: Sequence[tuple[str, float, bool]],
    repeat: Sequence[tuple[str, float, bool]],
    *,
    total_examples: int,
) -> dict:
    """Return ordinary and same-test-case matched-coverage comparisons."""
    no_ids = {row[0] for row in no_repeat}
    repeat_ids = {row[0] for row in repeat}
    shared_ids = no_ids & repeat_ids
    no_shared = [row for row in no_repeat if row[0] in shared_ids]
    repeat_shared = [row for row in repeat if row[0] in shared_ids]
    return {
        "no_forced_repeat_answered": len(no_repeat),
        "repeat_quota_answered": len(repeat),
        "shared_answerable_test_examples": len(shared_ids),
        "different_answerable_examples_matched": _matched_coverage_curve(
            no_repeat, repeat,
            total_examples=total_examples,
            scope="each_arm_ranks_its_own_answerable_examples",
        ),
        "same_answerable_examples_matched": _matched_coverage_curve(
            no_shared, repeat_shared,
            total_examples=total_examples,
            scope="both_arms_rank_the_same_shared_answerable_examples",
        ),
    }


def _summarise_matched_coverage(per_seed: dict) -> list[dict]:
    summaries = []
    for budget in sorted({
        row["budget"]
        for seed_report in per_seed.values()
        for row in seed_report["checkpoints"]
        if "matched_coverage" in row
    }):
        for curve_name in (
            "different_answerable_examples_matched",
            "same_answerable_examples_matched",
        ):
            for fraction in _COVERAGE_FRACTIONS:
                deltas = []
                coverages = []
                for seed_report in per_seed.values():
                    checkpoint = next(
                        item for item in seed_report["checkpoints"]
                        if item["budget"] == budget
                    )
                    points = checkpoint["matched_coverage"][curve_name]
                    point = next(
                        (item for item in points
                         if item["capacity_fraction"] == fraction),
                        None,
                    )
                    if point is None:
                        continue
                    deltas.append(point["repeat_minus_control_selective_accuracy"])
                    coverages.append(point["test_coverage"])
                if not deltas:
                    continue
                summaries.append({
                    "budget": budget,
                    "curve": curve_name,
                    "capacity_fraction": fraction,
                    "seeds": len(deltas),
                    "mean_test_coverage": mean(coverages),
                    "mean_repeat_minus_control_selective_accuracy": mean(deltas),
                    "sample_standard_deviation": stdev(deltas) if len(deltas) > 1 else 0.0,
                    "positive_seed_count": sum(value > 0 for value in deltas),
                    "negative_seed_count": sum(value < 0 for value in deltas),
                    "tie_seed_count": sum(value == 0 for value in deltas),
                })
    return summaries


def compare_repeat_allocation_on_semcor(
    train_examples: Iterable[SemanticTrainingExample],
    development_examples: Iterable[SemanticTrainingExample],
    test_examples: Iterable[SemanticTrainingExample],
    graph: WordNetLexicalGraph,
    *,
    budgets: Sequence[int],
    random_seeds: Sequence[int] = (11, 29, 47),
    primary_budget: int,
    repeat_fraction: float = 0.30,
    test_budgets: Sequence[int] | None = None,
    alpha: float = 0.25,
) -> dict:
    """Compare 0% and controlled-repeat acquisition with all other weights fixed.

    The control arm may still select repeated lemma/POS pairs naturally. The
    treatment arm adds a quota for pairs already represented before the batch.
    Thus the estimand is the effect of *forcing additional revisits*, not the
    effect of all repetition versus no repetition.
    """
    if not 0.0 <= float(repeat_fraction) <= 1.0:
        raise ValueError("repeat_fraction must be between 0 and 1")
    train_rows = _sense_payloads(tuple(train_examples), required_split="train")
    dev_items = tuple(development_examples)
    test_items = tuple(test_examples)
    dev_rows = _sense_payloads(dev_items, required_split="dev")
    test_rows = _sense_payloads(test_items, required_split="test")
    if not train_rows or not dev_rows or not test_rows:
        raise ValueError("train, development and test splits must all be non-empty")

    train_rows = tuple(
        (item, payload) for item, payload in train_rows
        if item.candidate_count > 0
    )
    if not train_rows:
        raise ValueError("SemCor training split has no lemma/POS WordNet candidates")
    train_items = tuple(item for item, _ in train_rows)
    payload_by_id = {item.example_id: payload for item, payload in train_rows}
    document_sets = {
        "train": {f"{payload.genre}/{payload.document_id}" for _, payload in train_rows},
        "dev": {f"{payload.genre}/{payload.document_id}" for _, payload in dev_rows},
        "test": {f"{payload.genre}/{payload.document_id}" for _, payload in test_rows},
    }
    if document_sets["train"] & document_sets["dev"]:
        raise ValueError("training and development documents overlap")
    if document_sets["train"] & document_sets["test"]:
        raise ValueError("training and test documents overlap")
    if document_sets["dev"] & document_sets["test"]:
        raise ValueError("development and test documents overlap")

    budget_values = tuple(sorted(set(budgets)))
    if not budget_values or any(
        not isinstance(value, int) or value < 1 for value in budget_values
    ):
        raise ValueError("budgets must contain positive integers")
    if len(budget_values) != len(tuple(budgets)):
        raise ValueError("budgets must be unique")
    if budget_values[-1] > len(train_items):
        raise ValueError("budget exceeds available queryable SemCor training examples")
    if primary_budget not in budget_values:
        raise ValueError("primary_budget must be one of the requested budgets")
    if budget_values[0] > primary_budget:
        raise ValueError("primary_budget must not be smaller than the bootstrap budget")

    seeds = tuple(random_seeds)
    if not seeds or any(not isinstance(seed, int) or seed < 0 for seed in seeds):
        raise ValueError("random_seeds must contain non-negative integers")
    if len(set(seeds)) != len(seeds):
        raise ValueError("random_seeds must be unique")
    checkpoints = tuple(sorted(set(
        test_budgets if test_budgets is not None
        else (primary_budget, budget_values[-1])
    )))
    if any(value not in budget_values for value in checkpoints):
        raise ValueError("test_budgets must be requested learning-curve budgets")

    arms = (
        ("no_forced_repeats", 0.0),
        ("repeat_quota", float(repeat_fraction)),
    )
    per_seed: dict[str, dict] = {}

    for seed in seeds:
        random_order = _stable_random_order(train_items, seed=seed)
        bootstrap = list(random_order[:budget_values[0]])
        bootstrap_ids = {item.example_id for item in bootstrap}
        arm_states = {}
        for arm_name, quota in arms:
            model, fit_stats = _fit_sparse_wsd(
                bootstrap, payload_by_id, graph, alpha=alpha
            )
            arm_states[arm_name] = {
                "repeat_fraction": quota,
                "selected": list(bootstrap),
                "remaining": [
                    item for item in train_items if item.example_id not in bootstrap_ids
                ],
                "model": model,
                "fit_stats": fit_stats,
            }

        seed_checkpoints = []
        for budget in budget_values:
            rows_by_arm = {}
            for arm_name, _quota in arms:
                state = arm_states[arm_name]
                additional = budget - len(state["selected"])
                if additional < 0:
                    raise ValueError("learning-curve budgets must be increasing")
                acquisition = None
                if additional:
                    model = state["model"]
                    predictors = (
                        lambda query, lexical_graph, model=model: model.predict(
                            query, lexical_graph, method="contextual_nb"
                        ),
                        lambda query, lexical_graph, model=model: model.predict(
                            query, lexical_graph, method="gloss_overlap"
                        ),
                    )
                    raw_signals = sense_model_signals(
                        state["remaining"], graph, predictors
                    )
                    selection_signals = _with_label_free_novelty(
                        state["remaining"], raw_signals, model
                    )
                    # Snapshot fitted pair keys before selecting this batch.
                    # Provisional within-batch repeats are not counted as
                    # evidence that was already known at batch start.
                    known_pairs_at_batch_start = set(model.training_keys)
                    eligible_repeat_candidates = sum(
                        isinstance(item.payload, WordSenseExample)
                        and item.payload.lemma_key in known_pairs_at_batch_start
                        for item in state["remaining"]
                    )
                    required_repeat_slots = min(
                        additional,
                        int(round(additional * state["repeat_fraction"])),
                        eligible_repeat_candidates,
                    )
                    trace: list[dict] = []
                    chosen = _select_active_batch(
                        state["remaining"],
                        selection_signals,
                        budget=additional,
                        graph=graph,
                        repeat_fraction=state["repeat_fraction"],
                        known_lemma_keys=model.training_keys,
                        model=model,
                        selection_trace=trace,
                        **REPEAT_ABLATION_SCORE_WEIGHTS,
                    )
                    if len(chosen) != additional:
                        raise ValueError("active sampler returned an incomplete batch")
                    selected_preexisting_pair_repeats = sum(
                        isinstance(item.payload, WordSenseExample)
                        and item.payload.lemma_key in known_pairs_at_batch_start
                        for item in chosen
                    )
                    if selected_preexisting_pair_repeats < required_repeat_slots:
                        raise ValueError("repeat quota was not satisfied")
                    chosen_ids = {item.example_id for item in chosen}
                    state["selected"].extend(chosen)
                    state["remaining"] = [
                        item for item in state["remaining"]
                        if item.example_id not in chosen_ids
                    ]
                    state["model"], state["fit_stats"] = _fit_sparse_wsd(
                        state["selected"], payload_by_id, graph, alpha=alpha
                    )
                    trace_summary = _summarise_acquisition_trace(trace)
                    # This legacy trace field includes provisional within-batch
                    # support; keep it out of the pre-batch repeat accounting.
                    trace_summary.pop("share_queries_for_previously_seen_pairs", None)
                    acquisition = {
                        "selected_examples": len(chosen),
                        "repeat_quota": state["repeat_fraction"],
                        "eligible_repeat_candidates_at_batch_start": eligible_repeat_candidates,
                        "required_repeat_slots": required_repeat_slots,
                        "selected_from_pairs_seen_before_batch": selected_preexisting_pair_repeats,
                        "share_from_pairs_seen_before_batch": (
                            selected_preexisting_pair_repeats / len(chosen)
                        ),
                        "diagnostics": trace_summary,
                    }

                dev_report = evaluate_word_sense_model(
                    state["model"], dev_items, graph,
                    expected_split="dev", methods=_METHODS,
                )["methods"]["contextual_nb"]
                rows_by_arm[arm_name] = {
                    "selected_examples": len(state["selected"]),
                    "selected_distinct_lemma_pos_pairs": len({
                        item.lemma_key for item in state["selected"]
                    }),
                    "training_annotations_used": state["fit_stats"].get(
                        "training_annotations_used", 0
                    ),
                    "development": {
                        key: dev_report[key]
                        for key in ("top1_accuracy", "coverage", "selective_accuracy")
                    },
                    "acquisition": acquisition,
                }

            checkpoint_row = {
                "budget": budget,
                "arms": rows_by_arm,
            }
            if budget in checkpoints:
                ranked_by_arm = {}
                for arm_name, _quota in arms:
                    state = arm_states[arm_name]
                    test_report = evaluate_word_sense_model(
                        state["model"], test_items, graph,
                        expected_split="test", methods=_METHODS,
                    )["methods"]["contextual_nb"]
                    total, ranked = _rank_contextual_test_predictions(
                        state["model"], test_items, graph
                    )
                    if total != test_report["total"] or len(ranked) != test_report["answered"]:
                        raise ValueError(
                            "confidence-ranked predictions do not match native test coverage"
                        )
                    rows_by_arm[arm_name]["frozen_test"] = {
                        key: test_report[key]
                        for key in ("top1_accuracy", "coverage", "selective_accuracy", "answered", "total")
                    }
                    ranked_by_arm[arm_name] = ranked
                checkpoint_row["matched_coverage"] = _matched_coverage_report(
                    ranked_by_arm["no_forced_repeats"],
                    ranked_by_arm["repeat_quota"],
                    total_examples=len(test_rows),
                )
            seed_checkpoints.append(checkpoint_row)

        per_seed[str(seed)] = {
            "bootstrap_examples": len(bootstrap),
            "bootstrap_example_ids": [item.example_id for item in bootstrap],
            "same_bootstrap_for_both_arms": True,
            "checkpoints": seed_checkpoints,
        }

    return {
        "schema": "WISE.SemCorRepeatAllocationIsolation.v1",
        "dataset": {
            "queryable_train_examples": len(train_items),
            "development_examples": len(dev_rows),
            "test_examples": len(test_rows),
            "training_documents": len(document_sets["train"]),
            "development_documents": len(document_sets["dev"]),
            "test_documents": len(document_sets["test"]),
            "no_document_overlap": True,
        },
        "treatment": {
            "control_arm": "no_forced_repeats",
            "repeat_arm": "repeat_quota",
            "repeat_fraction": repeat_fraction,
            "interpretation": (
                "The control arm can select revisits naturally. The treatment "
                "arm additionally reserves the configured share for lemma/POS "
                "pairs already present before the acquisition batch."
            ),
            "only_between_arm_selection_parameter_changed": "repeat_fraction",
            "score_weights_shared_exactly": dict(REPEAT_ABLATION_SCORE_WEIGHTS),
            "same_seeded_bootstrap": True,
            "same_query_pool_and_budgets": True,
        },
        "protocol": {
            "budgets": list(budget_values),
            "primary_budget": primary_budget,
            "test_evaluated_budgets": list(checkpoints),
            "random_seeds": list(seeds),
            "alpha": alpha,
            "test_labels_used_for_confidence_ranking": False,
            "test_labels_used_only_for_metrics": True,
            "matched_coverage_cutoffs": list(_COVERAGE_FRACTIONS),
            "confidence_tie_break": "example ID ascending",
            "threshold_calibration_performed": False,
            "test_used_for_selection_or_tuning": False,
            "semcor_or_wordnet_reloaded_per_budget": False,
        },
        "per_seed": per_seed,
        "matched_coverage_summary": _summarise_matched_coverage(per_seed),
    }
