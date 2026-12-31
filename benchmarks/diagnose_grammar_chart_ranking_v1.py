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
    PHRASE_CATEGORIES,
    START_SYMBOL,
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
            root_categories = [
                (item.left.symbol if item.left is not None
                 else by_id[item.left_id].symbol)
                for item in roots
                if item.left is not None or item.left_id in by_id
            ]
            if root_categories:
                group["top_root_categories"][root_categories[0]] += 1
                group["top_k_root_categories"].update(root_categories)
            if len(roots) > 1:
                group["root_score_margin_sum"] += roots[0].score - roots[1].score
                group["root_score_margin_count"] += 1

    output = {}
    for name, group in groups.items():
        sentence_count = group["sentences"]
        gold_total = sum(group["gold"].values())
        forest_hits = sum(group["forest_hits"].values())
        best_hits = sum(group["best_hits"].values())
        best_precision = (
            best_hits / (best_hits + sum(group["best_extra"].values()))
            if best_hits + sum(group["best_extra"].values()) else 0.0
        )
        best_recall = best_hits / gold_total if gold_total else 0.0
        best_f1 = (
            2 * best_precision * best_recall / (best_precision + best_recall)
            if best_precision + best_recall else 0.0
        )
        output[name] = {
            "sentences": sentence_count,
            "top_k_pruned_sentences": group["top_k_pruned_sentences"],
            "budget_exhausted_sentences": group["budget_exhausted_sentences"],
            "gold_spans": gold_total,
            "best_parse_gold_hits": best_hits,
            "best_parse_gold_recall": best_recall,
            "best_parse_span_precision": best_precision,
            "best_parse_span_f1": best_f1,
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
            "start_symbol": START_SYMBOL,
            "accepted_full_span_symbols": sorted(parser.start_by_symbol),
            "explicit_start_symbol": True,
            "learned_root_category_prior": True,
            "start_rule_probabilities": {
                rule.rhs[0]: rule.probability for rule in parser.start_rules
            },
            "diagnosis": (
                "A complete parse must be licensed by a training-induced "
                "START -> root-category production. The winning category is "
                "the START child, not an arbitrary full-span chart symbol."
            ),
        },
        "label_policy": {
            "generic_FRAG_fallback": False,
            "typed_fragment_categories": sorted(
                symbol for symbol in parser.start_by_symbol
                if symbol.startswith("FRAG_")
            ),
            "phrase_categories_by_upos": PHRASE_CATEGORIES,
            "diagnosis": (
                "Constituent type is selected from the head POS and clausal "
                "dependency evidence. Grammatical function remains attached "
                "to dependent chart symbols. Non-verbal sentence roots use "
                "typed FRAG_<category> labels; FRAG is no longer a catch-all."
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
            "research_resource_policy": (
                "No operating-system memory cap, per-cell top-K cap, or global "
                "packed-node cap is applied unless explicitly supplied. The "
                "2 GiB constraint is reserved for the final deployment profile."
            ),
        },
        "by_parse_status": output,
    }


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--archive", required=True)
    cli.add_argument("--report", required=True)
    cli.add_argument("--top-k", type=int, default=None)
    cli.add_argument("--max-chart-items", type=int, default=None)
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
