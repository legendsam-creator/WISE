"""Held-out MASC evaluation for the WISE PCFG chart parser.

Only train documents induce grammar/lexical probabilities. Test documents are
used once for evaluation and are never fed back into grammar construction.
"""
from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import PurePosixPath
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.fetch_human_authored_eval_sources import _decode_annotation_bytes
from benchmarks.human_authored_meaning_eval_v1 import parse_masc_conll08
from wise_n.grammar_chart_parser_v1 import GrammarChartParser, evaluate_projected_spans


def load_archive(path: Path):
    rows = []
    failures = 0
    with zipfile.ZipFile(path) as archive:
        for item in archive.infolist():
            if item.is_dir():
                continue
            name = PurePosixPath(item.filename).as_posix()
            if "__MACOSX/" in name or PurePosixPath(name).name.startswith("._"):
                continue
            if PurePosixPath(name).suffix.casefold() not in {".conll", ".txt", ".tsv", ".dep"}:
                continue
            try:
                text, _meta = _decode_annotation_bytes(archive.read(item), name)
                rows.extend(parse_masc_conll08(text, source_path=name))
            except (UnicodeError, ValueError, IndexError):
                failures += 1
    if not rows:
        raise RuntimeError("no MASC-CONLL sentences parsed")
    return rows, failures


def main() -> int:
    cli = argparse.ArgumentParser()
    cli.add_argument("--archive", required=True)
    cli.add_argument("--report", required=True)
    cli.add_argument("--top-k", type=int, default=8)
    cli.add_argument("--max-chart-items", type=int, default=250_000)
    cli.add_argument("--lexical-weight", type=float, default=1.0)
    cli.add_argument("--grammar-weight", type=float, default=1.0)
    cli.add_argument("--evaluation-split", choices=("validation", "test"), default="validation")
    args = cli.parse_args()
    sentences, parse_failures = load_archive(Path(args.archive))
    train = [row for row in sentences if row.split == "train"]
    validation = [row for row in sentences if row.split == "validation"]
    test = [row for row in sentences if row.split == "test"]
    evaluation_rows = validation if args.evaluation_split == "validation" else test
    train_docs = {row.document_id for row in train}
    evaluation_docs = {row.document_id for row in evaluation_rows}
    overlap = sorted(train_docs & evaluation_docs)
    if overlap:
        raise RuntimeError("document leakage between training and evaluation")
    parser = GrammarChartParser(
        top_k=args.top_k, max_chart_items=args.max_chart_items,
        lexical_weight=args.lexical_weight, grammar_weight=args.grammar_weight,
    ).fit(train)
    evaluation = evaluate_projected_spans(parser, evaluation_rows)
    report = {
        "schema": "WISE.GrammarChartParserEvaluation.v1",
        "parser": parser.summary(),
        "source": "MASC-CONLL human-authored CoNLL-2008 dependency annotations",
        "annotation_boundary": (
            "Reported phrase spans are contiguous dependency-subtree projections. "
            "MASC-CONLL does not provide independent constituency trees or coreference chains."
        ),
        "split": {
            "train_sentences": len(train),
            "validation_sentences": len(validation),
            "test_sentences_reserved": len(test),
            "evaluation_split": args.evaluation_split,
            "evaluation_sentences": len(evaluation_rows),
            "train_documents": len(train_docs),
            "evaluation_documents": len(evaluation_docs),
            "document_overlap": len(overlap),
        },
        "heldout_evaluation": {
            "sentences": evaluation.sentences,
            "complete_parses": evaluation.complete_parses,
            "complete_parse_rate": (
                evaluation.complete_parses / evaluation.sentences
                if evaluation.sentences else 0.0
            ),
            "gold_projected_spans": evaluation.gold_spans,
            "best_parse_spans": evaluation.predicted_spans,
            "exact_span_matches": evaluation.exact_matches,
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
        },
        "source_parse_failures": parse_failures,
        "raw_text_in_report": False,
        "independent_test_evaluation_performed": args.evaluation_split == "test",
        "test_used_for_rule_selection": False,
    }
    Path(args.report).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
