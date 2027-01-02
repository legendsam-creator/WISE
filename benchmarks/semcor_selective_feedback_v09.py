"""Development-selected, rank-aware contradiction-only WISE-HI experiment.

The policy is predeclared: suppress feedback on the baseline top candidate,
ignore support relations, and consider only contradiction relations for
non-top candidates backed by at least four training documents. Parameters are
selected on development documents; the frozen test split is evaluated once.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from benchmarks.semcor_wsd_v16 import load_semcor
from benchmarks.semcor_structural_feedback_v04 import (
    _assert_disjoint,
    _base_predictions,
    _cluster_bootstrap_accuracy_delta,
    _fit_temperature,
    _metrics,
    _select_weight_from_sweep,
    _temperature_scale,
)
from wise_n.lexical_feedback_v1 import (
    ContextRelationIndex,
    LexicalSenseCandidate,
    LexicalSenseFeedbackEngine,
)
from wise_n.word_sense_v16 import SparseSenseDisambiguator
from wise_n.wordnet_semantics_v15 import WORDNET_RELEASE, WordNetLexicalGraph


WEIGHTS = (0.0, 0.0125, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.35, 0.5)
MIN_CONTRADICTION_DOCUMENTS = 4
MIN_CANDIDATE_RANK = 2


def _gate_contradiction_relations(candidates, relations, *,
                                  min_candidate_rank=MIN_CANDIDATE_RANK,
                                  min_documents=MIN_CONTRADICTION_DOCUMENTS):
    """Keep only strong contradictions against non-top baseline candidates."""
    if isinstance(min_candidate_rank, bool) or not isinstance(min_candidate_rank, int) or min_candidate_rank < 1:
        raise ValueError("min_candidate_rank must be a positive integer")
    if isinstance(min_documents, bool) or not isinstance(min_documents, int) or min_documents < 1:
        raise ValueError("min_documents must be a positive integer")
    ranks = {candidate.candidate_id: rank
             for rank, candidate in enumerate(candidates, start=1)}
    if len(ranks) != len(candidates):
        raise ValueError("candidate IDs must be unique")
    kept = []
    for relation in relations:
        rank = ranks.get(relation.candidate_id)
        if (rank is not None and relation.relation == "contradicts"
                and rank >= min_candidate_rank
                and relation.document_count >= min_documents):
            kept.append(relation)
    return tuple(sorted(kept, key=lambda row: (
        row.candidate_id, row.feature, row.relation, row.relation_id
    )))


def _selective_predictions(examples, baseline, index, *, weight):
    if len(examples) != len(baseline):
        raise ValueError("examples and baseline rankings must align")
    engine = LexicalSenseFeedbackEngine()
    output = []
    audit = {"mentions": len(examples), "relations_seen": 0,
             "relations_kept": 0, "mentions_with_kept_evidence": 0,
             "kept_by_baseline_rank": {}}
    for example, ranked in zip(examples, baseline):
        if not ranked:
            output.append(())
            continue
        candidates = tuple(LexicalSenseCandidate(
            candidate_id=f"{example.lemma}|{example.part_of_speech}|{synset_id}",
            synset_id=synset_id,
        ) for synset_id, _ in ranked)
        base_scores = {
            candidate.candidate_id: score
            for candidate, (_, score) in zip(candidates, ranked)
        }
        relations = index.relations_for(example, candidates, min_documents=2)
        kept = _gate_contradiction_relations(candidates, relations)
        audit["relations_seen"] += len(relations)
        audit["relations_kept"] += len(kept)
        if kept:
            audit["mentions_with_kept_evidence"] += 1
        for relation in kept:
            rank = next(i for i, c in enumerate(candidates, start=1)
                        if c.candidate_id == relation.candidate_id)
            key = str(rank)
            audit["kept_by_baseline_rank"][key] = (
                audit["kept_by_baseline_rank"].get(key, 0) + 1
            )
        result = engine.rerank(
            f"{example.genre}/{example.document_id}/{example.sentence_id}/{example.token_index}",
            candidates, base_scores, kept, weight=weight,
        )
        output.append(tuple(
            (synset_id, score)
            for _, synset_id, score in result.ranked_candidates
        ))
    return output, audit


def _sweep(dev, baseline, index, graph):
    rows = []
    for weight in WEIGHTS:
        ranked, audit = _selective_predictions(dev, baseline, index, weight=weight)
        temperature = _fit_temperature(dev, ranked)
        rows.append({
            "weight": weight,
            "temperature": temperature,
            "metrics": _metrics(dev, ranked, graph, temperature),
            "audit": audit,
        })
    return rows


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
    model = SparseSenseDisambiguator()
    training = model.fit(splits["train"], graph)
    index = ContextRelationIndex(feature_mode="structural").fit(splits["train"])
    if len(index.training_documents) != document_counts["train"]:
        raise ValueError("relation index training documents do not match train split")

    dev_baseline = _base_predictions(model, splits["dev"], graph)
    sweep = _sweep(splits["dev"], dev_baseline, index, graph)
    selected_weight = _select_weight_from_sweep([
        {"weight": row["weight"], "metrics": row["metrics"]} for row in sweep
    ])
    selected_row = next(row for row in sweep if row["weight"] == selected_weight)
    selected_temperature = selected_row["temperature"]

    # The frozen test split is first evaluated only after all policy selection
    # has completed on development documents.
    test_baseline = _base_predictions(model, splits["test"], graph)
    test_selective, test_audit = _selective_predictions(
        splits["test"], test_baseline, index, weight=selected_weight
    )
    test_temperature = selected_temperature
    baseline_temperature = _fit_temperature(splits["dev"], dev_baseline)
    baseline_metrics = _metrics(
        splits["test"], test_baseline, graph, baseline_temperature
    )
    selective_metrics = _metrics(
        splits["test"], test_selective, graph, test_temperature
    )
    bootstrap = _cluster_bootstrap_accuracy_delta(
        splits["test"], test_baseline, test_selective
    )
    elapsed = time.perf_counter() - started
    return {
        "schema": "WISE.SemCorSelectiveContradictionGatingReport.v1",
        "policy": {
            "name": "rank-aware-contradiction-only",
            "minimum_contradiction_documents": MIN_CONTRADICTION_DOCUMENTS,
            "minimum_baseline_candidate_rank": MIN_CANDIDATE_RANK,
            "support_relations_used": False,
            "top_baseline_candidate_eligible_for_feedback": False,
            "policy_parameters_fixed_before_test_evaluation": True,
        },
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
            "usable_examples": sum(len(splits[k]) for k in ("train", "dev", "test")),
            "document_counts": document_counts,
            "split_summary": split_summary,
            "document_disjoint": True,
            "training_documents_in_relation_index": len(index.training_documents),
        },
        "training": training,
        "development_selection": {
            "weight_sweep": sweep,
            "selected_weight": selected_weight,
            "selected_temperature": selected_temperature,
            "selection_objective": [
                "development negative log-likelihood (minimize)",
                "development top-1 Brier score (minimize)",
                "development expected calibration error (minimize)",
                "development top-1 accuracy (maximize; tie-breaker)",
                "development mean reciprocal rank (maximize; tie-breaker)",
                "lower feedback weight (tie-breaker)",
            ],
        },
        "test_evaluation": {
            "baseline": baseline_metrics,
            "selective_contradiction_only": selective_metrics,
            "accuracy_delta": (
                selective_metrics["top1_accuracy_all_examples"]
                - baseline_metrics["top1_accuracy_all_examples"]
            ),
            "paired_document_cluster_bootstrap": bootstrap,
            "selective_evidence_audit": test_audit,
            "primary_success": (
                selective_metrics["top1_accuracy_all_examples"]
                > baseline_metrics["top1_accuracy_all_examples"]
                and bootstrap["ci95_lower"] is not None
                and bootstrap["ci95_lower"] > 0
                and selective_metrics["prediction_coverage"]
                >= baseline_metrics["prediction_coverage"]
                and selective_metrics["expected_calibration_error_answered"]
                <= baseline_metrics["expected_calibration_error_answered"] + 0.01
                and selective_metrics["selective_risk_at_50pct_target_coverage"]
                <= baseline_metrics["selective_risk_at_50pct_target_coverage"] + 0.01
            ),
        },
        "resources": {
            "elapsed_seconds": round(elapsed, 3),
            "final_deployment_memory_target_bytes": 2 * 1024 * 1024 * 1024,
            "research_process_limit_bytes": None,
        },
        "limitations": [
            "The relation index is a contextual co-occurrence signal, not proof of semantic truth.",
            "Policy thresholds are heuristic and selected for this exploratory experiment; external validation is required.",
            "SemCor evaluates lexical-sense selection, not complete sentence understanding.",
            "The frozen test split is not used for policy selection.",
            "No source sentences or token text are included in the report.",
        ],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--semcor-root", required=True, type=Path)
    parser.add_argument("--wordnet", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = evaluate(args.semcor_root, args.wordnet)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                           encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "primary_success": report["test_evaluation"]["primary_success"],
        "selected_weight": report["development_selection"]["selected_weight"],
        "test_accuracy_delta": report["test_evaluation"]["accuracy_delta"],
    }, sort_keys=True))


if __name__ == "__main__":
    main()
