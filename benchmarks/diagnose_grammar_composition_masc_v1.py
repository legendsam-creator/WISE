"""Construction-level grammar attachment diagnostics on MASC validation only.

The archive loader parses supported MASC files before rows are assigned to
document-level train/validation/test splits. The grammar is induced from train
rows and attachment candidates are scored only against validation rows. Test
rows are parsed for split partitioning but are not fitted, scored, or selected.
The evaluator never acquires the independent PUD corpus.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.evaluate_grammar_chart_parser_v1 import load_archive
from wise_n.grammar_chart_parser_v1 import GrammarChartParser
from wise_n.grammar_composition_v1 import build_grammar_attachment_forest
from wise_n.linguistic_transfer_v17 import (
    LINGUISTIC_TRANSFER_SCHEMA,
    LinguisticTransferAnalysis,
    TransferToken,
)

FAMILY_RELATIONS = {
    "embedded_predicates": frozenset({"ccomp", "xcomp", "csubj"}),
    "relative_clauses": frozenset({"acl:relcl"}),
    "adverbial_attachment": frozenset({"advcl", "advcl:relcl", "advmod", "obl"}),
    "coordination": frozenset({"conj", "parataxis"}),
}
TARGET_RELATIONS = frozenset().union(*FAMILY_RELATIONS.values())


def _family(relation: str) -> str | None:
    for family, labels in FAMILY_RELATIONS.items():
        if relation in labels:
            return family
    return None


def _metrics(predicted: set, gold: set) -> dict:
    correct = len(predicted & gold)
    precision = correct / len(predicted) if predicted else 0.0
    recall = correct / len(gold) if gold else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )
    return {
        "predicted": len(predicted),
        "gold": len(gold),
        "correct": correct,
        "false_positives": len(predicted - gold),
        "missed": len(gold - predicted),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def _build_parser(
    *, top_k: int | None, max_chart_items: int | None
) -> GrammarChartParser:
    """Construct the explicitly bounded parser used by MASC diagnostics."""
    return GrammarChartParser(top_k=top_k, max_chart_items=max_chart_items)


def _alignment_analysis(tokens: tuple[str, ...]) -> LinguisticTransferAnalysis:
    """Build source-token anchors; no validation POS or dependency labels enter the parser."""
    text = " ".join(tokens)
    cursor = 0
    aligned = []
    for index, surface in enumerate(tokens):
        start = cursor
        end = start + len(surface)
        aligned.append(TransferToken(
            index=index,
            surface=surface,
            lemma=surface.casefold(),
            upos="X",
            start=start,
            end=end,
            morphology="surface_only_chart_alignment",
            lemma_confidence=1.0,
            pos_confidence=0.0,
        ))
        cursor = end + 1
    return LinguisticTransferAnalysis(
        schema=LINGUISTIC_TRANSFER_SCHEMA,
        text=text,
        tokens=tuple(aligned),
        arguments=(),
        features=(),
        morphology_coverage=0.0,
        pos_coverage=0.0,
        semantic_grounding_coverage=0.0,
    )


def _error_record(edge: tuple, metadata: dict) -> dict:
    sentence_id, governor, dependent, relation = edge
    return {
        "document_id": metadata[sentence_id]["document_id"],
        "sentence_id": sentence_id,
        "governor_token_index": governor,
        "dependent_token_index": dependent,
        "relation": relation,
    }


def evaluate_validation(
    parser: GrammarChartParser,
    rows: Iterable[object],
    *,
    training_documents: set[str],
    max_errors_per_family: int = 25,
) -> dict:
    rows = tuple(rows)
    if any(getattr(row, "split", None) != "validation" for row in rows):
        raise ValueError("only MASC validation rows may be evaluated")
    validation_documents = {row.document_id for row in rows}
    overlap = training_documents & validation_documents
    if overlap:
        raise ValueError("training/validation document overlap")

    predicted_by_family = {name: set() for name in FAMILY_RELATIONS}
    gold_by_family = {name: set() for name in FAMILY_RELATIONS}
    metadata = {}
    source_relation_counts = Counter()
    complete = truncated = top_k_pruned = budget_exhausted = 0

    for sentence in rows:
        metadata[sentence.sentence_id] = {
            "document_id": sentence.document_id,
        }
        for relation in sentence.dependency_relations:
            if relation:
                source_relation_counts[str(relation).casefold()] += 1
        forest = parser.parse(sentence.tokens)
        complete += int(forest.complete)
        truncated += int(forest.truncated)
        top_k_pruned += int(forest.top_k_pruned)
        budget_exhausted += int(forest.budget_exhausted)

        analysis = _alignment_analysis(tuple(sentence.tokens))
        attachments = build_grammar_attachment_forest(forest, analysis)
        for candidate in attachments.candidates:
            family = _family(candidate.relation)
            if family is None:
                continue
            predicted_by_family[family].add((
                sentence.sentence_id,
                candidate.governor_index,
                candidate.dependent_index,
                candidate.relation,
            ))

        for dependent, (governor, relation) in enumerate(zip(
            sentence.heads, sentence.dependency_relations
        )):
            normalized_relation = str(relation).casefold()
            family = _family(normalized_relation)
            if family is None or governor < 0:
                continue
            gold_by_family[family].add((
                sentence.sentence_id, governor, dependent, normalized_relation,
            ))

    result = {}
    for family in FAMILY_RELATIONS:
        predicted = predicted_by_family[family]
        gold = gold_by_family[family]
        summary = _metrics(predicted, gold)
        false_positives = sorted(predicted - gold)
        missed = sorted(gold - predicted)
        summary["false_positive_examples"] = [
            _error_record(edge, metadata)
            for edge in false_positives[:max_errors_per_family]
        ]
        summary["missed_attachment_examples"] = [
            _error_record(edge, metadata)
            for edge in missed[:max_errors_per_family]
        ]
        summary["examples_truncated"] = (
            len(false_positives) > max_errors_per_family
            or len(missed) > max_errors_per_family
        )
        result[family] = summary

    all_predicted = set().union(*predicted_by_family.values())
    all_gold = set().union(*gold_by_family.values())

    per_relation = {}
    for relation in sorted(TARGET_RELATIONS):
        relation_predicted = {edge for edge in all_predicted if edge[3] == relation}
        relation_gold = {edge for edge in all_gold if edge[3] == relation}
        summary = _metrics(relation_predicted, relation_gold)
        false_positives = sorted(relation_predicted - relation_gold)
        missed = sorted(relation_gold - relation_predicted)
        summary["false_positive_examples"] = [
            _error_record(edge, metadata)
            for edge in false_positives[:max_errors_per_family]
        ]
        summary["missed_attachment_examples"] = [
            _error_record(edge, metadata)
            for edge in missed[:max_errors_per_family]
        ]
        summary["examples_truncated"] = (
            len(false_positives) > max_errors_per_family
            or len(missed) > max_errors_per_family
        )
        per_relation[relation] = summary
    parser_summary = parser.summary()
    return {
        "schema": "WISE.MASCGrammarCompositionValidation.v1",
        "split": "validation",
        "annotation_source": "MASC-CONLL human-authored CoNLL-2008 dependency annotations",
        "annotation_boundary": (
            "Scores exact chart candidate dependency attachments against held-out "
            "human basic dependency edges. These are attachment-candidate metrics, "
            "not independent constituency or semantic-role accuracy."
        ),
        "test_split_parsed_for_partitioning": True,
        "test_split_used_for_fitting": False,
        "test_split_scored": False,
        "test_split_used_for_selection": False,
        "raw_text_or_token_surfaces_in_report": False,
        "source_token_indices_are_zero_based": True,
        "parser": parser_summary,
        "search_profile": {
            "top_k_per_chart_cell": parser_summary.get("top_k"),
            "max_chart_items_per_sentence": parser_summary.get("max_chart_items"),
            "bounded": (
                parser_summary.get("top_k") is not None
                or parser_summary.get("max_chart_items") is not None
            ),
            "scores_cover_returned_forest_candidates_only": True,
        },
        "documents": {
            "training_documents": len(training_documents),
            "validation_documents": len(validation_documents),
            "validation_sentences": len(rows),
            "document_overlap": len(overlap),
        },
        "parse_coverage": {
            "complete_parses": complete,
            "complete_parse_rate": complete / len(rows) if rows else 0.0,
            "truncated_sentences": truncated,
            "top_k_pruned_sentences": top_k_pruned,
            "global_budget_exhausted_sentences": budget_exhausted,
        },
        "overall": _metrics(all_predicted, all_gold),
        "per_construction": result,
        "per_relation": per_relation,
        "per_relation_examples_cap": max_errors_per_family,
        "gold_relation_label_normalization": {
            "method": "casefold_only",
            "cross_scheme_mapping_applied": False,
            "note": (
                "CoNLL-2008 source labels are case-folded to match parser labels. "
                "No equivalence between Penn Treebank/CoNLL-2008 and UD labels "
                "is assumed."
            ),
        },
        "gold_relation_counts_validation": dict(sorted(source_relation_counts.items())),
        "target_relations_without_gold_support": [
            relation for relation in sorted(TARGET_RELATIONS)
            if source_relation_counts[relation] == 0
        ],
        "selection_guidance": (
            "Use only this validation report to change grammar induction, rule "
            "coverage or ranking. Do not inspect or score PUD until grammar choices "
            "are frozen."
        ),
    }


def main() -> int:
    cli = argparse.ArgumentParser()
    cli.add_argument("--archive", required=True)
    cli.add_argument("--report", required=True)
    cli.add_argument("--max-errors-per-family", type=int, default=25)
    cli.add_argument("--top-k", type=int, default=None)
    cli.add_argument("--max-chart-items", type=int, default=None)
    if cli.parse_args().max_errors_per_family < 0:
        raise ValueError("max-errors-per-family must be non-negative")
    args = cli.parse_args()

    sentences, parse_failures = load_archive(Path(args.archive))
    train = [row for row in sentences if row.split == "train"]
    validation = [row for row in sentences if row.split == "validation"]
    if not train or not validation:
        raise RuntimeError("MASC training and validation splits are required")
    training_documents = {row.document_id for row in train}
    parser = _build_parser(
        top_k=args.top_k,
        max_chart_items=args.max_chart_items,
    ).fit(train)
    report = evaluate_validation(
        parser,
        validation,
        training_documents=training_documents,
        max_errors_per_family=args.max_errors_per_family,
    )
    report["source_parse_failures"] = parse_failures
    split_rows = {
        split: [row for row in sentences if row.split == split]
        for split in ("train", "validation", "test")
    }
    report["source_split_accounting"] = {
        "archive_rows_parsed": len(sentences),
        "rows_by_split": {
            split: {
                "sentences": len(split_rows[split]),
                "documents": len({row.document_id for row in split_rows[split]}),
            }
            for split in ("train", "validation", "test")
        },
        "test_rows_parsed_for_partitioning": len(split_rows["test"]),
        "test_rows_used_for_fitting": False,
        "test_rows_scored": False,
        "test_rows_used_for_selection": False,
        "parse_failures_scope": "all supported archive members before split partitioning",
    }
    Path(args.report).write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
