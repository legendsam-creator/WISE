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
from wise_n.grammar_chart_parser_v1 import GrammarChartParser, PackedForest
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


def _best_returned_root_forest(forest: PackedForest) -> PackedForest | None:
    """Keep only the highest-scoring root returned by the chart parser."""
    if not forest.roots:
        return None
    return PackedForest(
        schema=forest.schema,
        tokens=forest.tokens,
        alternatives=forest.alternatives,
        roots=(forest.roots[0],),
        complete=forest.complete,
        truncated=forest.truncated,
        top_k_pruned=forest.top_k_pruned,
        budget_exhausted=forest.budget_exhausted,
    )


def _family(relation: str) -> str | None:
    for family, labels in FAMILY_RELATIONS.items():
        if relation in labels:
            return family
    return None


def _canonical_masc_relation(relation: str) -> str | None:
    """Map only documented CoNLL-2008 labels to WISE's UD-like targets.

    CoNLL-2008 COORD attaches the second conjunct to the first conjunct and
    therefore corresponds to UD conj. CoNLL-2008 CONJ attaches the second
    conjunct to the conjunction token; it is not a UD conj edge.
    """
    normalized = str(relation or "").casefold()
    if normalized == "coord":
        return "conj"
    if normalized == "conj":
        return None
    return normalized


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


def _parse_quality_status(sentence: dict) -> str:
    """Distinguish complete, rootless, and search-truncated chart results."""
    if sentence["budget_exhausted"]:
        return "budget_exhausted"
    if sentence["top_k_pruned"]:
        return "top_k_pruned"
    if sentence["truncated"]:
        return "truncated_other"
    if sentence["complete"]:
        return "complete_root_untruncated"
    return "no_complete_root_untruncated"


_PARSE_STATUS_PRIORITY = {
    "complete_root_untruncated": 0,
    "no_complete_root_untruncated": 1,
    "truncated_other": 2,
    "top_k_pruned": 3,
    "budget_exhausted": 4,
}


def _select_error_examples(edges: set, metadata: dict, limit: int) -> list[dict]:
    """Prefer examples from clean complete parses, then sort deterministically."""
    ordered = sorted(
        edges,
        key=lambda edge: (
            _PARSE_STATUS_PRIORITY[_parse_quality_status(metadata[edge[0]])],
            edge[0], edge[1], edge[2], edge[3],
        ),
    )
    return [_error_record(edge, metadata) for edge in ordered[:limit]]


def _error_record(edge: tuple, metadata: dict) -> dict:
    sentence_id, governor, dependent, relation = edge
    sentence = metadata[sentence_id]
    return {
        "document_id": sentence["document_id"],
        "sentence_id": sentence_id,
        "governor_token_index": governor,
        "dependent_token_index": dependent,
        "relation": relation,
        "gold_dependent_head_index": sentence["heads"][dependent],
        "gold_dependent_relation": sentence["relations"][dependent],
        "governor_pos": sentence["pos"][governor],
        "dependent_pos": sentence["pos"][dependent],
        "token_distance": abs(governor - dependent),
        "parse_status": {
            "complete": sentence["complete"],
            "truncated": sentence["truncated"],
            "top_k_pruned": sentence["top_k_pruned"],
            "budget_exhausted": sentence["budget_exhausted"],
        },
    }


def _error_profile(edges: set, metadata: dict) -> dict:
    """Aggregate validation-only structure around false and missed edges."""
    gold_relations = Counter()
    governor_pos = Counter()
    dependent_pos = Counter()
    distance_bands = Counter()
    parse_status = Counter()
    same_head_wrong_relation = 0
    same_relation_wrong_head = 0
    both_head_and_relation_differ = 0
    for sentence_id, governor, dependent, relation in edges:
        sentence = metadata[sentence_id]
        gold_head = sentence["heads"][dependent]
        gold_relation = sentence["relations"][dependent]
        gold_relations[gold_relation or "<missing>"] += 1
        governor_pos[sentence["pos"][governor]] += 1
        dependent_pos[sentence["pos"][dependent]] += 1
        distance = abs(governor - dependent)
        distance_bands[
            "adjacent" if distance == 1 else "same_position" if distance == 0
            else "2_to_3" if distance <= 3 else "4_or_more"
        ] += 1
        parse_status[_parse_quality_status(sentence)] += 1
        head_matches = gold_head == governor
        relation_matches = _canonical_masc_relation(gold_relation) == relation
        if head_matches and not relation_matches:
            same_head_wrong_relation += 1
        elif relation_matches and not head_matches:
            same_relation_wrong_head += 1
        elif not head_matches and not relation_matches:
            both_head_and_relation_differ += 1
    return {
        "gold_dependent_relation_counts": dict(sorted(gold_relations.items())),
        "governor_pos_counts": dict(sorted(governor_pos.items())),
        "dependent_pos_counts": dict(sorted(dependent_pos.items())),
        "token_distance_bands": dict(sorted(distance_bands.items())),
        "parse_status_counts": dict(sorted(parse_status.items())),
        "same_gold_head_wrong_relation": same_head_wrong_relation,
        "same_gold_relation_wrong_head": same_relation_wrong_head,
        "both_head_and_relation_differ": both_head_and_relation_differ,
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
    canonical_gold_relation_counts = Counter()
    native_predicted_by_relation = defaultdict(set)
    native_gold_by_relation = defaultdict(set)
    partial_chart_candidates_by_relation = defaultdict(set)
    partial_chart_candidate_sentences_by_relation = defaultdict(set)
    predicted_by_parse_status = defaultdict(set)
    gold_by_parse_status = defaultdict(set)
    best_root_predicted_by_family = {name: set() for name in FAMILY_RELATIONS}
    best_root_predicted_by_parse_status = defaultdict(set)
    complete = truncated = top_k_pruned = budget_exhausted = 0

    for sentence in rows:
        for relation in sentence.dependency_relations:
            if relation:
                source_relation_counts[str(relation).casefold()] += 1
        forest = parser.parse(sentence.tokens)
        metadata[sentence.sentence_id] = {
            "document_id": sentence.document_id,
            "pos": tuple(str(value).casefold() for value in sentence.pos),
            "heads": tuple(int(value) for value in sentence.heads),
            "relations": tuple(str(value).casefold() for value in sentence.dependency_relations),
            "complete": bool(forest.complete),
            "truncated": bool(forest.truncated),
            "top_k_pruned": bool(forest.top_k_pruned),
            "budget_exhausted": bool(forest.budget_exhausted),
        }
        complete += int(forest.complete)
        truncated += int(forest.truncated)
        top_k_pruned += int(forest.top_k_pruned)
        budget_exhausted += int(forest.budget_exhausted)

        analysis = _alignment_analysis(tuple(sentence.tokens))
        attachments = build_grammar_attachment_forest(forest, analysis)
        best_root_forest = _best_returned_root_forest(forest)
        best_root_attachments = (
            build_grammar_attachment_forest(best_root_forest, analysis)
            if best_root_forest is not None else None
        )
        if forest.roots:
            for candidate in attachments.candidates:
                native_relation = str(candidate.relation).casefold()
                native_predicted_by_relation[native_relation].add((
                    sentence.sentence_id,
                    candidate.governor_index,
                    candidate.dependent_index,
                ))
                canonical_relation = _canonical_masc_relation(native_relation)
                if canonical_relation is None:
                    continue
                family = _family(canonical_relation)
                if family is None:
                    continue
                candidate_edge = (
                    sentence.sentence_id,
                    candidate.governor_index,
                    candidate.dependent_index,
                    canonical_relation,
                )
                predicted_by_family[family].add(candidate_edge)
                predicted_by_parse_status[
                    _parse_quality_status(metadata[sentence.sentence_id])
                ].add(candidate_edge)
        else:
            # Rootless chart fragments are local hypotheses, not attachments
            # from a coherent sentence parse. Keep them visible in a separate
            # diagnostic instead of mixing them into parse-level precision/F1.
            for candidate in attachments.candidates:
                canonical_relation = _canonical_masc_relation(candidate.relation)
                if canonical_relation not in TARGET_RELATIONS:
                    continue
                partial_chart_candidates_by_relation[canonical_relation].add((
                    sentence.sentence_id,
                    candidate.governor_index,
                    candidate.dependent_index,
                ))
                partial_chart_candidate_sentences_by_relation[canonical_relation].add(
                    sentence.sentence_id
                )

        if best_root_attachments is not None:
            for candidate in best_root_attachments.candidates:
                canonical_relation = _canonical_masc_relation(candidate.relation)
                if canonical_relation is None:
                    continue
                family = _family(canonical_relation)
                if family is None:
                    continue
                best_edge = (
                    sentence.sentence_id,
                    candidate.governor_index,
                    candidate.dependent_index,
                    canonical_relation,
                )
                best_root_predicted_by_family[family].add(best_edge)
                best_root_predicted_by_parse_status[
                    _parse_quality_status(metadata[sentence.sentence_id])
                ].add(best_edge)

        for dependent, (governor, relation) in enumerate(zip(
            sentence.heads, sentence.dependency_relations
        )):
            native_relation = str(relation).casefold()
            if governor >= 0:
                native_gold_by_relation[native_relation].add((
                    sentence.sentence_id, governor, dependent,
                ))
            canonical_relation = _canonical_masc_relation(native_relation)
            if canonical_relation is None or governor < 0:
                continue
            canonical_gold_relation_counts[canonical_relation] += 1
            family = _family(canonical_relation)
            if family is None:
                continue
            gold_edge = (
                sentence.sentence_id, governor, dependent, canonical_relation,
            )
            gold_by_family[family].add(gold_edge)
            gold_by_parse_status[
                _parse_quality_status(metadata[sentence.sentence_id])
            ].add(gold_edge)

    result = {}
    for family in FAMILY_RELATIONS:
        predicted = predicted_by_family[family]
        gold = gold_by_family[family]
        summary = _metrics(predicted, gold)
        false_positives = sorted(predicted - gold)
        missed = sorted(gold - predicted)
        summary["false_positive_examples"] = _select_error_examples(
            predicted - gold, metadata, max_errors_per_family
        )
        summary["missed_attachment_examples"] = _select_error_examples(
            gold - predicted, metadata, max_errors_per_family
        )
        summary["false_positive_profile"] = _error_profile(predicted - gold, metadata)
        summary["missed_attachment_profile"] = _error_profile(gold - predicted, metadata)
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
        best_root_predicted = {
            edge for edge in set().union(*best_root_predicted_by_family.values())
            if edge[3] == relation
        }
        best_root_metrics = _metrics(best_root_predicted, relation_gold)
        best_root_metrics["false_positive_examples"] = _select_error_examples(
            best_root_predicted - relation_gold, metadata, max_errors_per_family
        )
        best_root_metrics["missed_attachment_examples"] = _select_error_examples(
            relation_gold - best_root_predicted, metadata, max_errors_per_family
        )
        best_root_metrics["metrics_by_parse_status"] = {
            status: _metrics(
                {edge for edge in best_root_predicted_by_parse_status[status] if edge[3] == relation},
                {edge for edge in gold_by_parse_status[status] if edge[3] == relation},
            )
            for status in sorted(
                set(best_root_predicted_by_parse_status) | set(gold_by_parse_status)
            )
        }
        summary["best_returned_root"] = best_root_metrics
        summary["metrics_by_parse_status"] = {
            status: _metrics(
                {edge for edge in predicted_by_parse_status[status] if edge[3] == relation},
                {edge for edge in gold_by_parse_status[status] if edge[3] == relation},
            )
            for status in sorted(
                set(predicted_by_parse_status) | set(gold_by_parse_status)
            )
        }
        false_positives = sorted(relation_predicted - relation_gold)
        missed = sorted(relation_gold - relation_predicted)
        summary["false_positive_examples"] = _select_error_examples(
            relation_predicted - relation_gold, metadata, max_errors_per_family
        )
        summary["missed_attachment_examples"] = _select_error_examples(
            relation_gold - relation_predicted, metadata, max_errors_per_family
        )
        summary["false_positive_profile"] = _error_profile(relation_predicted - relation_gold, metadata)
        summary["missed_attachment_profile"] = _error_profile(relation_gold - relation_predicted, metadata)
        summary["examples_truncated"] = (
            len(false_positives) > max_errors_per_family
            or len(missed) > max_errors_per_family
        )
        per_relation[relation] = summary
    native_relation_metrics = {
        relation: _metrics(
            native_predicted_by_relation[relation],
            native_gold_by_relation[relation],
        )
        for relation in ("coord", "conj")
    }
    parser_summary = parser.summary()
    return {
        "schema": "WISE.MASCGrammarCompositionValidation.v1",
        "split": "validation",
        "annotation_source": "MASC-CONLL human-authored CoNLL-2008 dependency annotations",
        "annotation_boundary": (
            "Scores exact dependency attachments extracted only from chart forests "
            "with a returned sentence root against held-out human basic dependency "
            "edges. Rootless partial-chart hypotheses are reported separately and "
            "excluded from parse-level precision/recall/F1; these are not independent "
            "constituency or semantic-role accuracy."
        ),
        "test_split_parsed_for_partitioning": True,
        "test_split_used_for_fitting": False,
        "test_split_scored": False,
        "test_split_used_for_selection": False,
        "raw_text_or_token_surfaces_in_report": False,
        "source_token_indices_are_zero_based": True,
        "parser": parser_summary,
        "best_parse_selection": {
            "method": "first root after parser sorts START roots by descending score and alternative ID",
            "score_is_calibrated_probability": False,
            "scope": "highest-scoring returned root; may be affected by search pruning",
        },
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
            "sentences_by_parse_status": dict(sorted(Counter(
                _parse_quality_status(item) for item in metadata.values()
            ).items())),
        },
        "overall": _metrics(all_predicted, all_gold),
        "partial_chart_diagnostics": {
            "scope": (
                "Rootless partial-chart hypotheses; not coherent sentence parses "
                "and excluded from attachment precision/recall/F1."
            ),
            "candidate_counts_by_relation": {
                relation: len(partial_chart_candidates_by_relation[relation])
                for relation in sorted(TARGET_RELATIONS)
                if partial_chart_candidates_by_relation[relation]
            },
            "sentences_with_candidates_by_relation": {
                relation: len(partial_chart_candidate_sentences_by_relation[relation])
                for relation in sorted(TARGET_RELATIONS)
                if partial_chart_candidate_sentences_by_relation[relation]
            },
            "total_candidates": sum(
                len(values) for values in partial_chart_candidates_by_relation.values()
            ),
        },
        "per_construction": result,
        "per_relation": per_relation,
        "per_relation_examples_cap": max_errors_per_family,
        "gold_relation_label_normalization": {
            "method": "casefold_only_before_source_scheme_mapping",
            "note": "Case-fold source labels; semantic conversion is specified separately.",
        },
        "source_relation_canonicalization": {
            "source_scheme": "CoNLL-2008 / Penn-derived dependencies",
            "mapping": {"coord": "conj"},
            "excluded_from_ud_conj": {
                "conj": (
                    "CoNLL-2008 CONJ is the second conjunct dependent on the "
                    "conjunction token; it is not the UD first-conjunct-headed conj edge."
                )
            },
            "mapping_rationale": (
                "CoNLL-2008 labels COORD for a conjunct coordinated with its parent; "
                "the dependency is from the parent conjunct head to the second conjunct."
            ),
            "cross_scheme_mappings_are_not_inferred_for_other_labels": True,
        },
        "gold_relation_counts_validation": dict(sorted(source_relation_counts.items())),
        "canonical_gold_relation_counts_validation": dict(sorted(canonical_gold_relation_counts.items())),
        "native_relation_metrics": native_relation_metrics,
        "native_candidate_relation_counts": {
            relation: len(native_predicted_by_relation[relation])
            for relation in ("coord", "conj")
        },
        "target_relations_without_gold_support": [
            relation for relation in sorted(TARGET_RELATIONS)
            if canonical_gold_relation_counts[relation] == 0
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
