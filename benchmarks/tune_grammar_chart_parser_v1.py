"""Validation-only tuning for chart budget and packed-forest ranking.

The official test split is loaded only to report its size. It is never parsed,
scored, used for selection, or passed to grammar induction.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.evaluate_grammar_chart_parser_v1 import load_archive
from wise_n.grammar_chart_parser_v1 import GrammarChartParser, evaluate_projected_spans


CONFIGS = (
    {"name": "baseline", "top_k": 8, "budget": 250_000, "lexical_weight": 1.0, "grammar_weight": 1.0},
    {"name": "budget_50k", "top_k": 8, "budget": 50_000, "lexical_weight": 1.0, "grammar_weight": 1.0},
    {"name": "budget_100k", "top_k": 8, "budget": 100_000, "lexical_weight": 1.0, "grammar_weight": 1.0},
    {"name": "topk4_budget100k", "top_k": 4, "budget": 100_000, "lexical_weight": 1.0, "grammar_weight": 1.0},
    {"name": "lexical_075", "top_k": 8, "budget": 100_000, "lexical_weight": 0.75, "grammar_weight": 1.0},
    {"name": "grammar_075", "top_k": 8, "budget": 100_000, "lexical_weight": 1.0, "grammar_weight": 0.75},
)


def sample_by_document(rows, per_document: int):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row.document_id].append(row)
    selected = []
    for document_id in sorted(grouped):
        values = grouped[document_id]
        if len(values) <= per_document:
            selected.extend(values)
            continue
        # Evenly spaced deterministic sample, preserving document coverage.
        indexes = [round(i * (len(values) - 1) / (per_document - 1))
                   for i in range(per_document)] if per_document > 1 else [0]
        selected.extend(values[index] for index in indexes)
    return selected


def metrics(evaluation):
    return {
        "sentences": evaluation.sentences,
        "complete_parse_rate": (
            evaluation.complete_parses / evaluation.sentences
            if evaluation.sentences else 0.0
        ),
        "best_parse_precision": evaluation.precision,
        "best_parse_recall": evaluation.recall,
        "best_parse_f1": evaluation.f1,
        "packed_forest_oracle_span_recall": evaluation.oracle_span_recall,
        "truncated_sentences": evaluation.truncated_sentences,
        "truncated_sentence_rate": (
            evaluation.truncated_sentences / evaluation.sentences
            if evaluation.sentences else 0.0
        ),
        "top_k_pruned_sentences": evaluation.top_k_pruned_sentences,
        "top_k_pruned_sentence_rate": (
            evaluation.top_k_pruned_sentences / evaluation.sentences
            if evaluation.sentences else 0.0
        ),
        "global_budget_exhausted_sentences": evaluation.budget_exhausted_sentences,
        "global_budget_exhausted_sentence_rate": (
            evaluation.budget_exhausted_sentences / evaluation.sentences
            if evaluation.sentences else 0.0
        ),
        "best_parse_missed_spans_by_label": dict(evaluation.best_missed_by_label),
        "forest_missed_spans_by_label": dict(evaluation.forest_missed_by_label),
        "best_parse_extra_spans_by_label": dict(evaluation.best_extra_by_label),
    }


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--archive", required=True)
    cli.add_argument("--report", required=True)
    cli.add_argument("--sample-per-document", type=int, default=6)
    args = cli.parse_args()
    if args.sample_per_document < 1:
        raise ValueError("sample-per-document must be positive")

    sentences, source_failures = load_archive(Path(args.archive))
    train = [row for row in sentences if row.split == "train"]
    validation = [row for row in sentences if row.split == "validation"]
    if not train or not validation:
        raise RuntimeError("training and validation documents are required")
    train_docs = {row.document_id for row in train}
    validation_docs = {row.document_id for row in validation}
    if train_docs & validation_docs:
        raise RuntimeError("document leakage between training and validation")

    tuning_rows = sample_by_document(validation, args.sample_per_document)
    if {row.document_id for row in tuning_rows} != validation_docs:
        raise RuntimeError("tuning sample failed to preserve validation document coverage")

    tuning_results = []
    for config in CONFIGS:
        parser = GrammarChartParser(
            top_k=config["top_k"],
            max_chart_items=config["budget"],
            lexical_weight=config["lexical_weight"],
            grammar_weight=config["grammar_weight"],
        ).fit(train)
        result = evaluate_projected_spans(parser, tuning_rows)
        tuning_results.append({
            "config": config,
            "metrics": metrics(result),
        })

    # Prefer best-parse F1, then forest recall, then fewer truncated sentences,
    # then the smaller budget. This makes the trade-off deterministic.
    best = max(
        tuning_results,
        key=lambda row: (
            row["metrics"]["best_parse_f1"],
            row["metrics"]["packed_forest_oracle_span_recall"],
            -row["metrics"]["global_budget_exhausted_sentences"],
            -row["metrics"]["top_k_pruned_sentences"],
            -row["config"]["budget"],
        ),
    )
    selected = best["config"]
    parser = GrammarChartParser(
        top_k=selected["top_k"],
        max_chart_items=selected["budget"],
        lexical_weight=selected["lexical_weight"],
        grammar_weight=selected["grammar_weight"],
    ).fit(train)
    final_validation = evaluate_projected_spans(parser, validation)

    report = {
        "schema": "WISE.GrammarChartParserValidationTuning.v1",
        "selection_split": "validation",
        "training_documents": len(train_docs),
        "validation_documents": len(validation_docs),
        "validation_sentences": len(validation),
        "tuning_sample_sentences": len(tuning_rows),
        "test_split_used_for_selection": False,
        "test_split_parsed_or_scored": False,
        "source_parse_failures": source_failures,
        "tuning_results": tuning_results,
        "selected_config": selected,
        "selected_config_full_validation": metrics(final_validation),
        "selection_rule": "best parse F1, then forest oracle recall, then fewer global budget exhaustions, then fewer top-K pruned sentences, then lower budget",
    }
    Path(args.report).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
