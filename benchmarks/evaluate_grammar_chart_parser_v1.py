"""Held-out MASC evaluation for the WISE PCFG chart parser.

Only train documents induce grammar/lexical probabilities. Test documents are
used once for evaluation and are never fed back into grammar construction.
"""
from __future__ import annotations

import argparse
from collections import Counter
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


def evaluate_gold_argument_candidates(parser, sentences):
    """Measure predicate-conditioned argument-span recall on held-out gold."""
    gold_count = best_hits = forest_hits = 0
    by_relation = Counter()
    best_by_relation = Counter()
    forest_by_relation = Counter()
    for sentence in sentences:
        forest = parser.parse(sentence.tokens)
        forest_spans = forest.spans()
        best_spans = forest.best_spans()
        forest_phrases = {(start, end) for start, end, label in forest_spans
                          if label in {"NP", "PP", "ADJP", "ADVP"}}
        best_phrases = {(start, end) for start, end, label in best_spans
                        if label in {"NP", "PP", "ADJP", "ADVP"}}
        forest_clauses = sorted(
            ((start, end) for start, end, label in forest_spans if label == "S"),
            key=lambda span: (span[1] - span[0], span[0]),
        )
        best_clauses = sorted(
            ((start, end) for start, end, label in best_spans if label == "S"),
            key=lambda span: (span[1] - span[0], span[0]),
        )
        for predicate in sentence.predicates:
            index = predicate.token_index
            forest_clause = next(
                (span for span in forest_clauses if span[0] <= index < span[1]),
                (0, len(sentence.tokens)),
            )
            best_clause = next(
                (span for span in best_clauses if span[0] <= index < span[1]),
                (0, len(sentence.tokens)),
            )
            for argument in predicate.arguments:
                gold_count += 1
                relation = argument.grammatical_relation or "unknown"
                by_relation[relation] += 1
                span = (argument.start_token, argument.end_token + 1)
                best_hit = (
                    span in best_phrases
                    and best_clause[0] <= span[0]
                    and span[1] <= best_clause[1]
                )
                forest_hit = (
                    span in forest_phrases
                    and forest_clause[0] <= span[0]
                    and span[1] <= forest_clause[1]
                )
                best_hits += int(best_hit)
                forest_hits += int(forest_hit)
                best_by_relation[relation] += int(best_hit)
                forest_by_relation[relation] += int(forest_hit)
    return {
        "gold_argument_spans": gold_count,
        "best_parse_predicate_conditioned_span_hits": best_hits,
        "packed_forest_predicate_conditioned_span_hits": forest_hits,
        "best_parse_argument_candidate_recall": best_hits / gold_count if gold_count else 0.0,
        "packed_forest_argument_candidate_recall": forest_hits / gold_count if gold_count else 0.0,
        "by_grammatical_relation": {
            relation: {
                "gold": count,
                "best_parse_hits": best_by_relation[relation],
                "packed_forest_hits": forest_by_relation[relation],
                "best_parse_recall": best_by_relation[relation] / count if count else 0.0,
                "packed_forest_recall": forest_by_relation[relation] / count if count else 0.0,
            }
            for relation, count in sorted(by_relation.items())
        },
        "note": (
            "A hit requires an exact gold argument span to occur as a chart phrase "
            "inside the smallest chart clause containing its gold predicate. "
            "This is candidate coverage, not semantic-role accuracy."
        ),
    }


def main() -> int:
    cli = argparse.ArgumentParser()
    cli.add_argument("--archive", required=True)
    cli.add_argument("--report", required=True)
    cli.add_argument("--top-k", type=int, default=8)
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
    parser = GrammarChartParser(top_k=args.top_k).fit(train)
    evaluation = evaluate_projected_spans(parser, evaluation_rows)
    argument_candidates = evaluate_gold_argument_candidates(parser, evaluation_rows)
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
        },
        "predicate_argument_candidate_coverage": argument_candidates,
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
