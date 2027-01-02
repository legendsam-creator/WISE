"""Document-disjoint SemCor evaluation for WISE-HI lexical feedback.

Only training documents fit the contextual model and relation index. Development
documents select the feedback weight and temperature. Frozen test documents are
used once for final metrics. Reports contain aggregate metrics only.
"""
from __future__ import annotations

import argparse
import json
import random
import time
try:
    import resource
except ImportError:  # pragma: no cover - Windows development environments
    resource = None
from math import ceil, log
from pathlib import Path
from typing import Sequence

from benchmarks.semcor_wsd_v16 import load_semcor
from wise_n.lexical_feedback_v1 import (
    ContextRelationIndex,
    LexicalSenseCandidate,
    LexicalSenseFeedbackEngine,
)
from wise_n.word_sense_v16 import (
    SparseSenseDisambiguator,
    WordSenseExample,
    candidate_synset_ids,
)
from wise_n.wordnet_semantics_v15 import WORDNET_RELEASE, WordNetLexicalGraph


def _base_predictions(
    model: SparseSenseDisambiguator,
    examples: Sequence[WordSenseExample],
    graph: WordNetLexicalGraph,
) -> list[tuple[tuple[str, float], ...]]:
    output = []
    for example in examples:
        prediction = model.predict(example, graph, method="contextual_nb")
        output.append(tuple(prediction.ranked_synsets))
    return output


def _randomized_relations(relations, candidates, rng):
    if len(candidates) < 2:
        return tuple(relations)
    # Use a random non-zero cyclic offset (a derangement), so every relation
    # is reassigned and the control preserves the exact adjustment count.
    offset = rng.randrange(1, len(candidates))
    destinations = tuple(candidates[offset:]) + tuple(candidates[:offset])
    mapping = {
        source.candidate_id: destination
        for source, destination in zip(candidates, destinations)
    }
    output = []
    for relation in relations:
        destination = mapping[relation.candidate_id]
        output.append(type(relation)(
            relation_id=relation.relation_id + "-random",
            candidate_id=destination.candidate_id,
            synset_id=destination.synset_id,
            feature=relation.feature,
            relation=relation.relation,
            document_count=relation.document_count,
            evidence_ids=relation.evidence_ids,
            source="randomized-control",
        ))
    return tuple(output)


def _hybrid_predictions(
    examples: Sequence[WordSenseExample],
    baseline: Sequence[tuple[tuple[str, float], ...]],
    index: ContextRelationIndex,
    *,
    weight: float,
    randomized: bool = False,
) -> list[tuple[tuple[str, float], ...]]:
    engine = LexicalSenseFeedbackEngine()
    rng = random.Random(20270102)
    output = []
    for example, ranked in zip(examples, baseline):
        if not ranked:
            output.append(())
            continue
        candidates = tuple(
            LexicalSenseCandidate(
                candidate_id=f"{example.lemma}|{example.part_of_speech}|{synset_id}",
                synset_id=synset_id,
            )
            for synset_id, _ in ranked
        )
        base_scores = {
            candidate.candidate_id: score
            for candidate, (_, score) in zip(candidates, ranked)
        }
        relations = index.relations_for(example, candidates, min_documents=2)
        if randomized:
            relations = _randomized_relations(relations, candidates, rng)
        result = engine.rerank(
            f"{example.genre}/{example.document_id}/{example.sentence_id}/{example.token_index}",
            candidates,
            base_scores,
            relations,
            weight=weight,
        )
        output.append(tuple(
            (synset_id, score)
            for _, synset_id, score in result.ranked_candidates
        ))
    return output


def _temperature_scale(ranked, temperature: float):
    if not ranked:
        return ()
    values = [
        (synset_id, max(1e-300, float(score)) ** (1.0 / temperature))
        for synset_id, score in ranked
    ]
    total = sum(score for _, score in values) or 1.0
    return tuple((synset_id, score / total) for synset_id, score in values)


def _fit_temperature(examples, rankings) -> float:
    if len(examples) != len(rankings):
        raise ValueError("calibration examples and rankings must align")
    candidates = (0.5, 0.67, 0.8, 1.0, 1.25, 1.5, 2.0, 3.0)
    best_temperature = 1.0
    best_loss = float("inf")
    for temperature in candidates:
        loss = 0.0
        count = 0
        for example, ranked in zip(examples, rankings):
            if not ranked or example.gold_synset_id not in dict(ranked):
                continue
            probabilities = dict(_temperature_scale(ranked, temperature))
            loss -= log(max(1e-12, probabilities[example.gold_synset_id]))
            count += 1
        if count and loss / count < best_loss:
            best_loss = loss / count
            best_temperature = temperature
    return best_temperature


def _candidate_coverage(examples, graph) -> float | None:
    if not examples:
        return None
    covered = sum(
        example.gold_synset_id in candidate_synset_ids(
            graph, example.lemma, example.part_of_speech
        )
        for example in examples
    )
    return covered / len(examples)


def _metrics(examples, rankings, graph, temperature: float) -> dict:
    total = len(examples)
    if total != len(rankings):
        raise ValueError("evaluation examples and rankings must align")
    answered = []
    reciprocal_rank = 0.0
    correct_total = 0
    for example, raw_ranking in zip(examples, rankings):
        ranked = _temperature_scale(raw_ranking, temperature)
        if not ranked:
            continue
        top_synset, confidence = ranked[0]
        correct = top_synset == example.gold_synset_id
        correct_total += int(correct)
        for rank, (synset_id, _) in enumerate(ranked, start=1):
            if synset_id == example.gold_synset_id:
                reciprocal_rank += 1.0 / rank
                break
        answered.append((confidence, correct, example.gold_synset_id, ranked))

    answered_count = len(answered)
    answered_accuracy = (
        correct_total / answered_count if answered_count else None
    )
    top1_accuracy = correct_total / total if total else None
    mrr = reciprocal_rank / total if total else None

    bins = 10
    bin_counts = [0] * bins
    bin_confidence = [0.0] * bins
    bin_correct = [0] * bins
    brier_total = 0.0
    nll_total = 0.0
    for confidence, correct, gold, ranked in answered:
        index = min(bins - 1, int(confidence * bins))
        bin_counts[index] += 1
        bin_confidence[index] += confidence
        bin_correct[index] += int(correct)
        brier_total += (confidence - float(correct)) ** 2
        probabilities = dict(ranked)
        nll_total -= log(max(1e-12, probabilities.get(gold, 1e-12)))
    ece = None
    if answered_count:
        ece = sum(
            count / answered_count * abs(
                bin_confidence[index] / count - bin_correct[index] / count
            )
            for index, count in enumerate(bin_counts) if count
        )

    accepted_at_half = min(answered_count, ceil(total * 0.5)) if total else 0
    ordered = sorted(answered, key=lambda row: (-row[0], row[2]))
    risk_at_half = None
    achieved_half_coverage = 0.0
    if accepted_at_half:
        errors = sum(not row[1] for row in ordered[:accepted_at_half])
        risk_at_half = errors / accepted_at_half
        achieved_half_coverage = accepted_at_half / total if total else 0.0

    accepted_at_ten_risk = 0
    errors = 0
    for index, row in enumerate(ordered, start=1):
        errors += int(not row[1])
        if errors / index <= 0.10:
            accepted_at_ten_risk = index

    return {
        "examples": total,
        "answered": answered_count,
        "prediction_coverage": answered_count / total if total else None,
        "wordnet_candidate_coverage": _candidate_coverage(examples, graph),
        "top1_accuracy_all_examples": top1_accuracy,
        "top1_accuracy_answered": answered_accuracy,
        "mean_reciprocal_rank_all_examples": mrr,
        "expected_calibration_error_answered": ece,
        "top1_brier_answered": brier_total / answered_count if answered_count else None,
        "negative_log_likelihood_answered": nll_total / answered_count if answered_count else None,
        "selective_risk_at_50pct_target_coverage": risk_at_half,
        "selective_achieved_coverage_at_50pct_target": achieved_half_coverage,
        "coverage_at_max_10pct_selective_risk": (
            accepted_at_ten_risk / total if total else None
        ),
        "calibration_temperature": temperature,
    }


def _grouped_metrics(examples, rankings, temperature, key_fn):
    groups = {}
    for index, example in enumerate(examples):
        groups.setdefault(str(key_fn(example)), []).append(index)
    output = {}
    for key, indices in sorted(groups.items()):
        total = len(indices)
        answered = 0
        correct = 0
        reciprocal = 0.0
        bins = 10
        counts = [0] * bins
        confidence_totals = [0.0] * bins
        correct_totals = [0] * bins
        for index in indices:
            example = examples[index]
            ranked = _temperature_scale(rankings[index], temperature)
            if not ranked:
                continue
            answered += 1
            top_synset, confidence = ranked[0]
            is_correct = top_synset == example.gold_synset_id
            correct += int(is_correct)
            for rank, (synset_id, _) in enumerate(ranked, start=1):
                if synset_id == example.gold_synset_id:
                    reciprocal += 1.0 / rank
                    break
            bucket = min(bins - 1, int(confidence * bins))
            counts[bucket] += 1
            confidence_totals[bucket] += confidence
            correct_totals[bucket] += int(is_correct)
        ece = None
        if answered:
            ece = sum(
                count / answered * abs(
                    confidence_totals[bucket] / count - correct_totals[bucket] / count
                )
                for bucket, count in enumerate(counts) if count
            )
        output[key] = {
            "examples": total,
            "prediction_coverage": answered / total,
            "top1_accuracy_all_examples": correct / total,
            "top1_accuracy_answered": correct / answered if answered else None,
            "mean_reciprocal_rank_all_examples": reciprocal / total,
            "expected_calibration_error_answered": ece,
        }
    return output


def _feedback_disposition_metrics(examples, baseline, index):
    rows = []
    engine = LexicalSenseFeedbackEngine()
    for example, ranked in zip(examples, baseline):
        if not ranked:
            continue
        candidates = tuple(
            LexicalSenseCandidate(
                candidate_id=f"{example.lemma}|{example.part_of_speech}|{synset_id}",
                synset_id=synset_id,
            )
            for synset_id, _ in ranked
        )
        scores = {
            candidate.candidate_id: score
            for candidate, (_, score) in zip(candidates, ranked)
        }
        relations = index.relations_for(example, candidates, min_documents=2)
        result = engine.rerank(
            f"{example.genre}/{example.document_id}/{example.sentence_id}/{example.token_index}",
            candidates, scores, relations, weight=0.1,
        )
        rows.extend(
            (item.disposition, item.synset_id == example.gold_synset_id)
            for item in result.feedback
        )

    support = [correct for disposition, correct in rows if disposition == "corroborated"]
    contradiction = [correct for disposition, correct in rows if disposition == "contradicted"]
    gold_total = sum(correct for _, correct in rows)
    wrong_total = len(rows) - gold_total
    return {
        "candidate_decisions": len(rows),
        "corroborated": len(support),
        "support_precision": sum(support) / len(support) if support else None,
        "support_recall": sum(support) / gold_total if gold_total else None,
        "contradicted": len(contradiction),
        "contradiction_precision": (
            sum(not correct for correct in contradiction) / len(contradiction)
            if contradiction else None
        ),
        "contradiction_recall": (
            sum(not correct for correct in contradiction) / wrong_total
            if wrong_total else None
        ),
        "conflicted": sum(disposition == "conflicted" for disposition, _ in rows),
        "unresolved": sum(disposition == "unresolved" for disposition, _ in rows),
        "interpretation": (
            "Gold labels are used only to score feedback dispositions after ranking; "
            "they are never available to the feedback index or reranker."
        ),
    }



def _feedback_disposition_slices(examples, baseline, index):
    """Aggregate disposition quality by evidence strength, rank and feature family.

    Gold labels are read only after the index and feedback engine have produced
    candidate dispositions. No gold label enters feature generation or ranking.
    """
    rows = []
    engine = LexicalSenseFeedbackEngine()
    for example, ranked in zip(examples, baseline):
        if not ranked:
            continue
        candidates = tuple(
            LexicalSenseCandidate(
                candidate_id=f"{example.lemma}|{example.part_of_speech}|{synset_id}",
                synset_id=synset_id,
            )
            for synset_id, _ in ranked
        )
        scores = {
            candidate.candidate_id: score
            for candidate, (_, score) in zip(candidates, ranked)
        }
        relations = index.relations_for(example, candidates, min_documents=2)
        result = engine.rerank(
            f"{example.genre}/{example.document_id}/{example.sentence_id}/{example.token_index}",
            candidates, scores, relations, weight=0.1,
        )
        relation_by_candidate = {}
        for relation in relations:
            relation_by_candidate.setdefault(relation.candidate_id, []).append(relation)
        for item in result.feedback:
            related = relation_by_candidate.get(item.candidate_id, ())
            support_docs = max(
                (r.document_count for r in related if r.relation == "supports"), default=0
            )
            contradiction_docs = max(
                (r.document_count for r in related if r.relation == "contradicts"), default=0
            )
            families = sorted({
                "syntax" if r.feature.startswith("syn:") else
                "verb_relation" if r.feature.startswith("vrel:") else
                "phrase" if r.feature.startswith("p:") else "other"
                for r in related
            }) or ["none"]
            candidate_rank = next(
                (rank for rank, candidate in enumerate(candidates)
                 if candidate.candidate_id == item.candidate_id), len(candidates)
            )
            rows.append({
                "disposition": item.disposition,
                "correct": item.synset_id == example.gold_synset_id,
                "support_documents": support_docs,
                "contradiction_documents": contradiction_docs,
                "rank_bucket": "1" if candidate_rank == 0 else "2" if candidate_rank == 1 else "3+",
                "feature_families": families,
            })

    def summarize(selected):
        support = [r for r in selected if r["disposition"] == "corroborated"]
        contradiction = [r for r in selected if r["disposition"] == "contradicted"]
        correct = sum(r["correct"] for r in selected)
        incorrect = len(selected) - correct
        return {
            "candidate_decisions": len(selected),
            "corroborated": len(support),
            "support_precision": (
                sum(r["correct"] for r in support) / len(support) if support else None
            ),
            "support_recall": (
                sum(r["correct"] for r in support) / correct if correct else None
            ),
            "contradicted": len(contradiction),
            "contradiction_precision": (
                sum(not r["correct"] for r in contradiction) / len(contradiction)
                if contradiction else None
            ),
            "contradiction_recall": (
                sum(not r["correct"] for r in contradiction) / incorrect
                if incorrect else None
            ),
        }

    dimensions = {
        "support_strength": lambda r: (
            "0" if r["support_documents"] == 0 else
            "2-3" if r["support_documents"] <= 3 else
            "4-7" if r["support_documents"] <= 7 else "8+"
        ),
        "contradiction_strength": lambda r: (
            "0" if r["contradiction_documents"] == 0 else
            "2-3" if r["contradiction_documents"] <= 3 else
            "4-7" if r["contradiction_documents"] <= 7 else "8+"
        ),
        "baseline_candidate_rank": lambda r: r["rank_bucket"],
    }
    output = {}
    for dimension, key_fn in dimensions.items():
        groups = {}
        for row in rows:
            groups.setdefault(key_fn(row), []).append(row)
        output[dimension] = {
            key: summarize(group) for key, group in sorted(groups.items())
        }
    family_groups = {}
    for row in rows:
        for family in row["feature_families"]:
            family_groups.setdefault(family, []).append(row)
    output["feature_family"] = {
        key: summarize(group) for key, group in sorted(family_groups.items())
    }
    output["candidate_decisions"] = len(rows)
    output["interpretation"] = (
        "All slices are post-hoc diagnostics. Gold labels are used only for scoring; "
        "they do not enter evidence generation, candidate ranking or slice assignment."
    )
    return output


def _document_group_summary(examples, rankings, temperature):
    grouped = _grouped_metrics(
        examples, rankings, temperature,
        lambda example: f"{example.genre}/{example.document_id}",
    )
    accuracies = sorted(
        row["top1_accuracy_all_examples"] for row in grouped.values()
    )
    coverages = [row["prediction_coverage"] for row in grouped.values()]
    if not accuracies:
        return {"document_groups": 0}
    return {
        "document_groups": len(accuracies),
        "mean_document_accuracy": sum(accuracies) / len(accuracies),
        "median_document_accuracy": accuracies[len(accuracies) // 2],
        "p10_document_accuracy": accuracies[int(0.10 * (len(accuracies) - 1))],
        "p90_document_accuracy": accuracies[int(0.90 * (len(accuracies) - 1))],
        "mean_document_prediction_coverage": sum(coverages) / len(coverages),
    }


_FEEDBACK_WEIGHTS = (0.0, 0.0125, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.35, 0.5)


def _weight_sweep(dev, baseline, index, graph) -> list[dict]:
    """Measure every development-only feedback weight and its ranking impact."""
    if len(dev) != len(baseline):
        raise ValueError("development examples and baseline rankings must align")
    rows = []
    for weight in _FEEDBACK_WEIGHTS:
        ranked = _hybrid_predictions(dev, baseline, index, weight=weight)
        temperature = _fit_temperature(dev, ranked)
        metrics = _metrics(dev, ranked, graph, temperature)
        changed_top1 = 0
        changed_order = 0
        for base_row, hybrid_row in zip(baseline, ranked):
            base_ids = tuple(item[0] for item in base_row)
            hybrid_ids = tuple(item[0] for item in hybrid_row)
            if (base_ids[0] if base_ids else None) != (hybrid_ids[0] if hybrid_ids else None):
                changed_top1 += 1
            if base_ids != hybrid_ids:
                changed_order += 1
        rows.append({
            "weight": weight,
            "temperature": temperature,
            "top1_changed_examples": changed_top1,
            "top1_changed_fraction": changed_top1 / len(dev) if dev else 0.0,
            "ranking_changed_examples": changed_order,
            "ranking_changed_fraction": changed_order / len(dev) if dev else 0.0,
            "metrics": metrics,
        })
    return rows


def _select_weight_from_sweep(sweep: Sequence[dict]) -> float:
    """Select by development proper scores; prefer the least intervention on ties."""
    if not sweep:
        return 0.0

    def lower(metrics, name):
        value = metrics.get(name)
        return float(value) if value is not None else float("inf")

    def higher(metrics, name):
        value = metrics.get(name)
        return float(value) if value is not None else float("-inf")

    def key(row):
        metrics = row["metrics"]
        weight = float(row["weight"])
        return (
            -lower(metrics, "negative_log_likelihood_answered"),
            -lower(metrics, "top1_brier_answered"),
            -lower(metrics, "expected_calibration_error_answered"),
            higher(metrics, "top1_accuracy_all_examples"),
            higher(metrics, "mean_reciprocal_rank_all_examples"),
            -weight,
        )

    return float(max(sweep, key=key)["weight"])


def _select_weight(dev, baseline, index, graph) -> float:
    """Compatibility wrapper around the auditable development weight sweep."""
    return _select_weight_from_sweep(_weight_sweep(dev, baseline, index, graph))


def _cluster_bootstrap_accuracy_delta(examples, baseline, hybrid, *, seed=20270102, replicates=1000):
    """Paired document-cluster bootstrap; keep sentences from a document together."""
    if not (len(examples) == len(baseline) == len(hybrid)):
        raise ValueError("bootstrap inputs must align")
    groups = {}
    for index, example in enumerate(examples):
        groups.setdefault((example.genre, example.document_id), []).append(index)
    keys = sorted(groups)
    if not keys:
        return {"clusters": 0, "replicates": 0, "mean_delta": None,
                "ci95_lower": None, "ci95_upper": None}
    rng = random.Random(seed)
    deltas = []
    for _ in range(replicates):
        sampled = [rng.choice(keys) for _ in keys]
        indices = [index for key in sampled for index in groups[key]]
        base_correct = sum(
            bool(baseline[index]) and baseline[index][0][0] == examples[index].gold_synset_id
            for index in indices
        )
        hybrid_correct = sum(
            bool(hybrid[index]) and hybrid[index][0][0] == examples[index].gold_synset_id
            for index in indices
        )
        deltas.append((hybrid_correct - base_correct) / len(indices))
    deltas.sort()
    return {
        "clusters": len(keys),
        "replicates": replicates,
        "mean_delta": sum(deltas) / len(deltas),
        "ci95_lower": deltas[int(0.025 * (replicates - 1))],
        "ci95_upper": deltas[int(0.975 * (replicates - 1))],
        "seed": seed,
    }


def _assert_disjoint(splits):
    documents = {
        name: {(row.genre, row.document_id) for row in rows}
        for name, rows in splits.items()
    }
    if documents["train"] & documents["dev"]:
        raise ValueError("SemCor train/dev document overlap")
    if documents["train"] & documents["test"]:
        raise ValueError("SemCor train/test document overlap")
    if documents["dev"] & documents["test"]:
        raise ValueError("SemCor dev/test document overlap")
    return {name: len(rows) for name, rows in documents.items()}


def evaluate(semcor_root: Path, wordnet_path: Path) -> dict:
    started = time.perf_counter()
    graph = WordNetLexicalGraph.from_gwn_lmf(
        wordnet_path, expected_version=WORDNET_RELEASE
    )
    integrity = graph.integrity_report()
    if integrity["senses_missing_synset"] or not graph.synsets:
        raise ValueError("Open English WordNet graph failed integrity validation")
    splits, corpus_stats, split_summary, loader_name = load_semcor(semcor_root)
    document_counts = _assert_disjoint(splits)
    if any(not splits[name] for name in ("train", "dev", "test")):
        raise ValueError("document-disjoint SemCor split is empty")

    model = SparseSenseDisambiguator()
    fit_stats = model.fit(splits["train"], graph)
    index = ContextRelationIndex(feature_mode="structural").fit(splits["train"])
    if len(index.training_documents) != document_counts["train"]:
        raise ValueError("context relation index did not use exactly the training documents")

    dev_baseline = _base_predictions(model, splits["dev"], graph)
    weight_sweep = _weight_sweep(splits["dev"], dev_baseline, index, graph)
    selected_weight = _select_weight_from_sweep(weight_sweep)
    dev_hybrid = _hybrid_predictions(
        splits["dev"], dev_baseline, index, weight=selected_weight
    )
    dev_random = _hybrid_predictions(
        splits["dev"], dev_baseline, index, weight=selected_weight, randomized=True
    )
    temperatures = {
        "baseline": _fit_temperature(splits["dev"], dev_baseline),
        "hybrid": _fit_temperature(splits["dev"], dev_hybrid),
        "randomized_control": _fit_temperature(splits["dev"], dev_random),
    }

    test_baseline = _base_predictions(model, splits["test"], graph)
    test_hybrid = _hybrid_predictions(
        splits["test"], test_baseline, index, weight=selected_weight
    )
    test_random = _hybrid_predictions(
        splits["test"], test_baseline, index,
        weight=selected_weight, randomized=True,
    )
    elapsed = time.perf_counter() - started
    peak_memory = None
    if resource is not None:
        peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_memory = int(peak_rss if __import__("sys").platform == "darwin" else peak_rss * 1024)

    methods = {
        "contextual_nb_baseline": _metrics(
            splits["test"], test_baseline, graph, temperatures["baseline"]
        ),
        "hybrid_structural_feedback": _metrics(
            splits["test"], test_hybrid, graph, temperatures["hybrid"]
        ),
        "feedback_ablation_no_relations": _metrics(
            splits["test"], test_baseline, graph, temperatures["baseline"]
        ),
        "randomized_feedback_control": _metrics(
            splits["test"], test_random, graph, temperatures["randomized_control"]
        ),
    }
    baseline_accuracy = methods["contextual_nb_baseline"]["top1_accuracy_all_examples"]
    hybrid_accuracy = methods["hybrid_structural_feedback"]["top1_accuracy_all_examples"]
    randomized_accuracy = methods["randomized_feedback_control"]["top1_accuracy_all_examples"]
    bootstrap = _cluster_bootstrap_accuracy_delta(
        splits["test"], test_baseline, test_hybrid
    )
    baseline_ece = methods["contextual_nb_baseline"]["expected_calibration_error_answered"]
    hybrid_ece = methods["hybrid_structural_feedback"]["expected_calibration_error_answered"]
    baseline_risk = methods["contextual_nb_baseline"]["selective_risk_at_50pct_target_coverage"]
    hybrid_risk = methods["hybrid_structural_feedback"]["selective_risk_at_50pct_target_coverage"]
    report = {
        "schema": "WISE.SemCorStructuralFeedbackReport.v1",
        "source": {
            "semcor_commit": "8512d600358e22e383a777d22872b42f4487bcaf",
            "wordnet_release": WORDNET_RELEASE,
            "yaml_loader": loader_name,
            "source_text_in_report": False,
        },
        "corpus": {
            "documents": corpus_stats["documents"],
            "sentences": corpus_stats["sentences"],
            "annotations": corpus_stats["annotations"],
            "usable_examples": sum(len(splits[name]) for name in ("train", "dev", "test")),
            "document_counts": document_counts,
            "split_summary": split_summary,
            "document_disjoint": True,
            "training_documents_in_relation_index": len(index.training_documents),
        },
        "training": fit_stats,
        "model_selection": {
            "feedback_weight_selected_on_development_only": selected_weight,
            "feedback_weight_sweep_on_development_only": weight_sweep,
            "feedback_disposition_slices_on_development_only": _feedback_disposition_slices(
                splits["dev"], dev_baseline, index
            ),
            "selection_objective": [
                "development negative log-likelihood (minimize)",
                "development top-1 Brier score (minimize)",
                "development expected calibration error (minimize)",
                "development top-1 accuracy (maximize; tie-breaker)",
                "development mean reciprocal rank (maximize; tie-breaker)",
                "lower feedback weight (tie-breaker)",
            ],
            "selected_hybrid_development_metrics": _metrics(
                splits["dev"], dev_hybrid, graph, temperatures["hybrid"]
            ),
            "temperature_selected_on_development_only": temperatures,
            "context_index_minimum_document_support": 2,
            "randomized_control_seed": 20270102,
        },
        "evaluation": {
            "methods": methods,
            "feedback_disposition_diagnostics": _feedback_disposition_metrics(
                splits["test"], test_baseline, index
            ),
            "feedback_disposition_slices": _feedback_disposition_slices(
                splits["test"], test_baseline, index
            ),
            "hybrid_by_lemma": _grouped_metrics(
                splits["test"], test_hybrid, temperatures["hybrid"],
                lambda example: example.lemma,
            ),
            "hybrid_by_genre": _grouped_metrics(
                splits["test"], test_hybrid, temperatures["hybrid"],
                lambda example: example.genre,
            ),
            "hybrid_document_group_summary": _document_group_summary(
                splits["test"], test_hybrid, temperatures["hybrid"]
            ),
            "accuracy_delta_hybrid_minus_baseline": (
                hybrid_accuracy - baseline_accuracy
                if hybrid_accuracy is not None and baseline_accuracy is not None else None
            ),
            "paired_document_cluster_bootstrap": bootstrap,
            "primary_success": (
                hybrid_accuracy is not None and baseline_accuracy is not None
                and hybrid_accuracy > baseline_accuracy
                and bootstrap["ci95_lower"] is not None and bootstrap["ci95_lower"] > 0.0
                and methods["hybrid_structural_feedback"]["prediction_coverage"]
                    >= methods["contextual_nb_baseline"]["prediction_coverage"]
                and baseline_ece is not None and hybrid_ece is not None
                and hybrid_ece <= baseline_ece + 0.01
                and baseline_risk is not None and hybrid_risk is not None
                and hybrid_risk <= baseline_risk + 0.01
                and randomized_accuracy is not None
                and hybrid_accuracy > randomized_accuracy
            ),
            "interpretation": (
                "A positive accuracy delta is not sufficient by itself; inspect coverage, "
                "selective risk, calibration and randomized control before claiming improvement."
            ),
        },
        "resources": {
            "elapsed_seconds": round(elapsed, 3),
            "peak_rss_bytes": peak_memory,
            "research_process_limit_bytes": None,
            "final_deployment_memory_target_bytes": 2 * 1024 * 1024 * 1024,
        },
        "limitations": [
            "The lexical feedback index is a document-backed contextual co-occurrence signal, not a proof of semantic truth.",
            "SemCor measures annotated lexical-sense selection, not complete sentence understanding.",
            "The same training partition supplies the baseline and the complementary relation index; their evidence features differ, but this is not an independent external corpus.",
            "Calibration is fitted on development documents and evaluated on frozen test documents.",
            "No source sentences, token text, or corpus files are included in the report.",
        ],
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--semcor-root", required=True, type=Path)
    parser.add_argument("--wordnet", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = evaluate(args.semcor_root, args.wordnet)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "schema": report["schema"],
        "document_disjoint": report["corpus"]["document_disjoint"],
        "selected_feedback_weight": report["model_selection"]["feedback_weight_selected_on_development_only"],
        "accuracy_delta": report["evaluation"]["accuracy_delta_hybrid_minus_baseline"],
        "methods": report["evaluation"]["methods"],
        "resources": report["resources"],
        "output": str(args.output),
    }, sort_keys=True))


if __name__ == "__main__":
    main()
