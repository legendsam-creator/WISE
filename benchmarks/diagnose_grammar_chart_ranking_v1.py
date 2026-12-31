"""Separate full-parse ranking failures from partial-chart candidate coverage.

Runs only on training and validation documents. The reserved test split is
never parsed, scored, or used to choose settings.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.evaluate_grammar_chart_parser_v1 import load_archive
from wise_n.grammar_chart_parser_v1 import (
    GrammarChartParser,
    projected_gold_spans,
)


def _counts_by_label(spans):
    counts = Counter()
    for _start, _end, label in spans:
        counts[label] += 1
    return dict(sorted(counts.items()))


def diagnose_validation(parser, rows):
    """Report complete-parse ranking gaps separately from incomplete charts."""
    groups = {
        name: {
            "sentences": 0,
            "top_k_pruned_sentences": 0,
            "budget_exhausted_sentences": 0,
            "gold": Counter(),
            "best_hits": Counter(),
            "forest_hits": Counter(),
            "best_missed": Counter(),
            "forest_missed": Counter(),
            "retained_correct_not_in_best": Counter(),
            "best_extra": Counter(),
            "top_root_categories": Counter(),
            "top_k_root_categories": Counter(),
            "root_score_margin_sum": 0.0,
            "root_score_margin_count": 0,
        }
        for name in ("complete", "incomplete")
    }
    root_symbols = ("S", "FRAG", "NP", "VP", "ADJP", "ADVP")

    for sentence in rows:
        forest = parser.parse(sentence.tokens)
        group_name = "complete" if forest.complete else "incomplete"
        group = groups[group_name]
        group["sentences"] += 1
        group["top_k_pruned_sentences"] += int(forest.top_k_pruned)
        group["budget_exhausted_sentences"] += int(forest.budget_exhausted)

        gold = projected_gold_spans(sentence)
        available = forest.spans()
        best = forest.best_spans() if forest.complete else frozenset()
        group["gold"].update(_counts_by_label(gold))
        group["best_hits"].update(_counts_by_label(gold & best))
        group["forest_hits"].update(_counts_by_label(gold & available))
        group["best_missed"].update(_counts_by_label(gold - best))
        group["forest_missed"].update(_counts_by_label(gold - available))
        if forest.complete:
            # Only this quantity is a genuine complete-derivation selection gap:
            # the gold span occurs in a retained complete root derivation, but
            # not in the single highest-scoring derivation.
            group["retained_correct_not_in_best"].update(
                _counts_by_label((gold & available) - best)
            )
        group["best_extra"].update(_counts_by_label(best - gold))

        by_id = {item.alternative_id: item for item in forest.alternatives}
        roots = [by_id[item_id] for item_id in forest.roots if item_id in by_id]
        if roots:
            group["top_root_categories"][roots[0].symbol] += 1
            group["top_k_root_categories"].update(item.symbol for item in roots)
            if len(roots) > 1:
                group["root_score_margin_sum"] += roots[0].score - roots[1].score
                group["root_score_margin_count"] += 1

    output = {}
    for name, group in groups.items():
        sentence_count = group["sentences"]
        gold_total = sum(group["gold"].values())
        forest_hits = sum(group["forest_hits"].values())
        best_hits = sum(group["best_hits"].values())
        output[name] = {
            "sentences": sentence_count,
            "top_k_pruned_sentences": group["top_k_pruned_sentences"],
            "budget_exhausted_sentences": group["budget_exhausted_sentences"],
            "gold_spans": gold_total,
            "best_parse_gold_hits": best_hits,
            "best_parse_gold_recall": best_hits / gold_total if gold_total else 0.0,
            "forest_gold_hits": forest_hits,
            "forest_gold_candidate_recall": (
                forest_hits / gold_total if gold_total else 0.0
            ),
            "gold_spans_by_label": dict(sorted(group["gold"].items())),
            "best_parse_hits_by_label": dict(sorted(group["best_hits"].items())),
            "forest_hits_by_label": dict(sorted(group["forest_hits"].items())),
            "best_parse_missed_by_label": dict(sorted(group["best_missed"].items())),
            "forest_missed_by_label": dict(sorted(group["forest_missed"].items())),
            "retained_correct_not_in_best_by_label": dict(
                sorted(group["retained_correct_not_in_best"].items())
            ),
            "best_parse_extra_by_label": dict(sorted(group["best_extra"].items())),
            "top_root_category_counts": dict(sorted(group["top_root_categories"].items())),
            "top_k_root_category_counts": dict(
                sorted(group["top_k_root_categories"].items())
            ),
            "mean_top_vs_second_root_score_margin": (
                group["root_score_margin_sum"] / group["root_score_margin_count"]
                if group["root_score_margin_count"] else None
            ),
        }

    complete_gap = sum(
        output["complete"]["retained_correct_not_in_best_by_label"].values()
    )
    output["complete"]["retained_correct_not_in_best_total"] = complete_gap
    output["incomplete"]["retained_correct_not_in_best_total"] = 0

    return {
        "schema": "WISE.GrammarChartRankingDiagnosis.v1",
        "split": "validation",
        "test_split_parsed_or_scored": False,
        "parser": parser.summary(),
        "root_policy": {
            "accepted_full_span_symbols": list(root_symbols),
            "explicit_start_symbol": False,
            "learned_root_category_prior": False,
            "diagnosis": (
                "The parser currently ranks full-span S, FRAG, NP, VP, ADJP, "
                "and ADVP items directly by their inside scores. These scores "
                "have no explicit learned start-symbol/root-category prior."
            ),
        },
        "label_policy": {
            "FRAG_is_fallback_for_unmapped_pos": True,
            "diagnosis": (
                "category() maps non-root POS without a dedicated phrase "
                "category to FRAG (including DET, NUM, PUNCT, INTJ, and X). "
                "FRAG therefore mixes fragment structure with fallback token "
                "categories and should not be interpreted as a clean phrase type."
            ),
        },
        "interpretation": {
            "complete_retained_correct_not_in_best": (
                "A gold span exists in at least one retained complete root "
                "derivation but not in the highest-scoring root derivation."
            ),
            "incomplete_forest_hits": (
                "Partial chart evidence only; these are not complete parses "
                "and must not be counted as ranking wins or ranking failures."
            ),
        },
        "by_parse_status": output,
    }


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--archive", required=True)
    cli.add_argument("--report", required=True)
    cli.add_argument("--top-k", type=int, default=8)
    cli.add_argument("--max-chart-items", type=int, default=250_000)
    cli.add_argument("--lexical-weight", type=float, default=1.0)
    cli.add_argument("--grammar-weight", type=float, default=1.0)
    args = cli.parse_args()

    sentences, _source_failures = load_archive(Path(args.archive))
    train = [row for row in sentences if row.split == "train"]
    validation = [row for row in sentences if row.split == "validation"]
    train_docs = {row.document_id for row in train}
    validation_docs = {row.document_id for row in validation}
    if not train or not validation or train_docs & validation_docs:
        raise RuntimeError("disjoint training and validation documents are required")

    parser = GrammarChartParser(
        top_k=args.top_k,
        max_chart_items=args.max_chart_items,
        lexical_weight=args.lexical_weight,
        grammar_weight=args.grammar_weight,
    ).fit(train)
    report = diagnose_validation(parser, validation)
    report["document_audit"] = {
        "training_documents": len(train_docs),
        "validation_documents": len(validation_docs),
        "document_overlap": 0,
        "validation_sentences": len(validation),
    }
    Path(args.report).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
