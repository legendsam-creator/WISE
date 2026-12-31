"""Construction-level grammar attachment diagnostics on MASC validation only.

The grammar is induced from MASC training documents. This evaluator scores
chart-derived attachment candidates against the held-out MASC validation
dependency edges. It never reads, parses, or scores the reserved test split
and never acquires the independent PUD corpus.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.evaluate_grammar_chart_parser_v1 import load_archive
from wise_n.grammar_chart_parser_v1 import (
    START_SYMBOL,
    GrammarChartParser,
    category,
    base_category,
    projected_gold_spans,
    upos,
)
from wise_n.grammar_composition_v1 import build_grammar_attachment_forest
from wise_n.linguistic_transfer_v17 import (
    LINGUISTIC_TRANSFER_SCHEMA,
    LinguisticTransferAnalysis,
    TransferToken,
)

FAMILY_RELATIONS = {
    "embedded_predicates": frozenset({"ccomp", "xcomp", "csubj"}),
    "relative_clauses": frozenset({"acl:relcl"}),
    "adnominal_clauses": frozenset({"acl"}),
    "adverbial_attachment": frozenset({"advcl", "advcl:relcl", "advmod", "obl"}),
    "coordination": frozenset({"conj", "parataxis"}),
}
TARGET_RELATIONS = frozenset().union(*FAMILY_RELATIONS.values())

CONLL08_RELATIONS = frozenset({
    "NMOD", "P", "PMOD", "SBJ", "OBJ", "ROOT", "ADV", "NAME", "VC",
    "COORD", "DEP", "TMP", "CONJ", "LOC", "AMOD", "PRD", "APPO", "IM",
    "HYPH", "HMOD", "SUB", "OPRD", "SUFFIX", "DIR", "TITLE", "MNR",
    "POSTHON", "PRP", "PRT", "LGS", "EXT", "PRN", "EXTR", "DTV", "PUT",
    "BNF", "VOC", "SU",
})
UD_RELATION_SIGNATURE = frozenset({
    "acl", "acl:relcl", "advcl", "advmod", "ccomp", "xcomp", "csubj",
    "conj", "parataxis", "nsubj", "nsubj:pass", "obj", "obl", "nmod",
    "det", "aux", "case", "mark", "punct", "root",
})


def _source_relation_audit(rows: Iterable[object]) -> dict:
    counts = Counter(str(r) for row in rows for r in row.dependency_relations if r)
    observed = set(counts)
    ud_labels = sorted(observed & UD_RELATION_SIGNATURE)
    legacy_labels = sorted(r for r in observed if r in CONLL08_RELATIONS)
    scheme = (
        "mixed" if ud_labels and legacy_labels else
        "ud_like" if ud_labels else
        "conll2008_legacy" if legacy_labels else "unknown"
    )
    comparable = scheme == "ud_like"
    if comparable:
        reason = "Observed source labels use a UD-like relation inventory."
    elif scheme in {"mixed", "conll2008_legacy"}:
        reason = (
            "CoNLL-2008 DEPREL labels such as NMOD, SBJ, OBJ, SUB and COORD "
            "are not one-to-one UD labels such as acl:relcl, ccomp or advcl. "
            "Exact UD construction metrics are not measurable from this source."
        )
    else:
        reason = "Source relation inventory is not established as UD-compatible."
    return {
        "scheme": scheme,
        "observed_relation_counts": dict(sorted(counts.items())),
        "ud_signature_labels_observed": ud_labels,
        "known_conll2008_labels_observed": legacy_labels,
        "construction_metrics_comparable": comparable,
        "reason": reason,
    }


def _family(relation: str) -> str | None:
    if relation == "acl:relcl":
        return "relative_clauses"
    if relation.split(":", 1)[0] == "acl":
        return "adnominal_clauses"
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
    progress: bool = False,
    include_constructions: bool = True,
) -> dict:
    rows = tuple(rows)
    if any(getattr(row, "split", None) != "validation" for row in rows):
        raise ValueError("only MASC validation rows may be evaluated")
    validation_documents = {row.document_id for row in rows}
    overlap = training_documents & validation_documents
    if overlap:
        raise ValueError("training/validation document overlap")
    annotation_relation_audit = _source_relation_audit(rows)

    predicted_by_family = {name: set() for name in FAMILY_RELATIONS}
    gold_by_family = {name: set() for name in FAMILY_RELATIONS}
    metadata = {}
    complete = truncated = top_k_pruned = budget_exhausted = 0
    span_groups = {
        name: {
            "sentences": 0,
            "gold": set(),
            "best": set(),
            "forest": set(),
            "retained_correct_not_in_best": 0,
            "top_root_categories": Counter(),
            "all_root_categories": Counter(),
            "root_score_margins": [],
        }
        for name in ("complete", "incomplete")
    }
    root_gold_sentences = root_predictions = 0
    root_top_correct = root_candidate_correct = 0
    root_confusion = defaultdict(Counter)
    root_subtype_confusion = defaultdict(Counter)
    root_subtype_correct = 0
    root_subtype_candidate_hits = 0
    root_subtype_error_examples = []
    root_subtype_candidate_rank_counts = Counter()
    root_head_candidate_rank_counts = Counter()
    root_exact_candidate_rank_counts = Counter()
    root_exact_candidate_score_gaps = []
    root_pos_confusion = defaultdict(Counter)
    top_predicted_root_pos_counts = Counter()
    root_false_positives_by_predicted_category = Counter()
    root_head_alignment = Counter()
    gold_root_pos_candidate_hits = 0
    gold_root_surface_seen = 0
    gold_root_subtype_pos_training_hits = 0
    gold_category_available_at_gold_head_hits = 0
    root_error_examples = []
    evaluation_started = time.perf_counter()

    for row_index, sentence in enumerate(rows, start=1):
        metadata[sentence.sentence_id] = {
            "document_id": sentence.document_id,
        }
        sentence_started = time.perf_counter()
        if progress:
            print(json.dumps({
                "event": "masc_validation_sentence_start",
                "row": row_index,
                "total": len(rows),
                "token_count": len(sentence.tokens),
            }), file=sys.stderr, flush=True)
        # This diagnostic scores exact best derivations. Viterbi keeps the
        # best path per (span, symbol, lexical head) state without limiting
        # lexical POS candidates, grammar rules, or input length.
        parse_best = getattr(parser, "parse_viterbi", parser.parse)
        forest = parse_best(sentence.tokens)
        if progress:
            print(json.dumps({
                "event": "masc_validation_parse_complete",
                "row": row_index,
                "total": len(rows),
                "elapsed_seconds": round(time.perf_counter() - sentence_started, 3),
                "elapsed_total_seconds": round(time.perf_counter() - evaluation_started, 3),
                "token_count": len(sentence.tokens),
                "packed_alternatives": len(forest.alternatives),
                "complete": forest.complete,
            }), file=sys.stderr, flush=True)
        status = "complete" if forest.complete else "incomplete"
        span_group = span_groups[status]
        span_group["sentences"] += 1

        gold_spans = projected_gold_spans(sentence)
        forest_spans = forest.spans()
        best_spans = forest.best_spans() if forest.complete else frozenset()
        span_group["gold"].update(
            (sentence.sentence_id, start, end, label)
            for start, end, label in gold_spans
        )
        span_group["forest"].update(
            (sentence.sentence_id, start, end, label)
            for start, end, label in forest_spans
        )
        span_group["best"].update(
            (sentence.sentence_id, start, end, label)
            for start, end, label in best_spans
        )
        if forest.complete:
            span_group["retained_correct_not_in_best"] += len(
                (gold_spans & forest_spans) - best_spans
            )

        by_id = {item.alternative_id: item for item in forest.alternatives}
        root_items = [
            by_id[item_id] for item_id in forest.roots if item_id in by_id
        ]
        root_category_symbols = []
        root_categories = []
        root_head_pos_tags = []
        root_head_indexes = []
        root_scores = []
        for root_item in root_items:
            child = root_item.left or by_id.get(root_item.left_id or "")
            if child is not None:
                root_category_symbols.append(child.symbol)
                root_categories.append(base_category(child.symbol))
                root_head_pos_tags.append(child.pos_tag or "<unknown>")
                root_head_indexes.append(child.head_index)
                root_scores.append(float(root_item.score))
        if root_head_pos_tags:
            top_predicted_root_pos_counts[root_head_pos_tags[0]] += 1
        if root_categories:
            span_group["top_root_categories"][root_categories[0]] += 1
            span_group["all_root_categories"].update(root_categories)
        if len(root_items) > 1:
            span_group["root_score_margins"].append(
                root_items[0].score - root_items[1].score
            )

        gold_root_positions = [
            index for index, head in enumerate(sentence.heads)
            if head < 0 or head >= len(sentence.tokens)
        ]
        if len(gold_root_positions) == 1:
            root_gold_sentences += 1
            gold_root = gold_root_positions[0]
            gold_root_subtype = category(
                sentence.pos[gold_root],
                sentence.dependency_relations[gold_root],
                True,
            )
            gold_root_category = base_category(gold_root_subtype)
            predicted_root = (
                root_categories[0]
                if forest.complete and root_categories else "<no_complete_root>"
            )
            gold_root_pos = upos(sentence.pos[gold_root])
            predicted_root_pos = (
                root_head_pos_tags[0]
                if forest.complete and root_head_pos_tags else "<no_complete_root>"
            )
            predicted_root_head_index = (
                root_head_indexes[0]
                if forest.complete and root_head_indexes else None
            )
            gold_root_word = sentence.tokens[gold_root]
            lexical_pos_candidates = (
                {tag for tag, _score in parser.pos_candidates(gold_root_word)}
                if hasattr(parser, "pos_candidates") else set()
            )
            gold_pos_is_candidate = gold_root_pos in lexical_pos_candidates
            gold_surface_seen = gold_root_word.casefold() in getattr(
                parser, "lexicon", {}
            )
            gold_category_pos_count = getattr(
                parser, "start_pos_counts", {}
            ).get((gold_root_subtype, gold_root_pos), 0)
            gold_root_subtype_training_count = getattr(
                parser, "start_counts", {}
            ).get(gold_root_subtype, 0)
            gold_head_candidates = [
                {
                    "category": category_symbol,
                    "root_subtype": root_subtype,
                    "pos_tag": root_pos,
                    "rank": rank,
                    "score": round(score, 6),
                }
                for rank, (category_symbol, root_subtype, root_pos, head_index, score)
                in enumerate(zip(
                    root_categories, root_category_symbols,
                    root_head_pos_tags, root_head_indexes, root_scores
                ), start=1)
                if head_index == gold_root
            ]
            subtype_ranks = [
                rank for rank, candidate_subtype in enumerate(
                    root_category_symbols, start=1
                )
                if candidate_subtype == gold_root_subtype
            ]
            head_ranks = [
                rank for rank, head_index in enumerate(root_head_indexes, start=1)
                if head_index == gold_root
            ]
            exact_ranks = [
                rank for rank, (candidate_subtype, head_index) in enumerate(
                    zip(root_category_symbols, root_head_indexes), start=1
                )
                if candidate_subtype == gold_root_subtype
                and head_index == gold_root
            ]
            subtype_rank = subtype_ranks[0] if subtype_ranks else None
            head_rank = head_ranks[0] if head_ranks else None
            exact_rank = exact_ranks[0] if exact_ranks else None
            root_subtype_candidate_rank_counts[
                str(subtype_rank) if subtype_rank is not None else "not_found"
            ] += 1
            root_head_candidate_rank_counts[
                str(head_rank) if head_rank is not None else "not_found"
            ] += 1
            root_exact_candidate_rank_counts[
                str(exact_rank) if exact_rank is not None else "not_found"
            ] += 1
            exact_candidate_score_gap = None
            if exact_rank is not None and root_scores:
                exact_candidate_score_gap = root_scores[0] - root_scores[exact_rank - 1]
                root_exact_candidate_score_gaps.append(exact_candidate_score_gap)
            gold_category_at_gold_head = any(
                candidate["category"] == gold_root_category
                for candidate in gold_head_candidates
            )
            if forest.complete:
                root_head_alignment[
                    "predicted_head_matches_gold"
                    if predicted_root_head_index == gold_root
                    else "predicted_head_differs_from_gold"
                ] += 1
            gold_root_pos_candidate_hits += int(gold_pos_is_candidate)
            gold_root_surface_seen += int(gold_surface_seen)
            gold_root_subtype_pos_training_hits += int(gold_category_pos_count > 0)
            gold_category_available_at_gold_head_hits += int(
                gold_category_at_gold_head
            )
            root_pos_confusion[gold_root_pos][predicted_root_pos] += 1
            predicted_root_subtype = (
                root_category_symbols[0]
                if forest.complete and root_category_symbols else "<no_complete_root>"
            )
            root_subtype_confusion[gold_root_subtype][predicted_root_subtype] += 1
            root_subtype_correct += int(predicted_root_subtype == gold_root_subtype)
            root_subtype_candidate_hits += int(
                gold_root_subtype in set(root_category_symbols)
            )
            if (predicted_root_subtype != gold_root_subtype
                    and len(root_subtype_error_examples) < max_errors_per_family):
                root_subtype_error_examples.append({
                    "document_id": sentence.document_id,
                    "sentence_id": sentence.sentence_id,
                    "gold_root_token_index": gold_root,
                    "gold_root_subtype": gold_root_subtype,
                    "predicted_root_subtype": predicted_root_subtype,
                    "predicted_root_head_index": predicted_root_head_index,
                    "predicted_head_matches_gold": (
                        predicted_root_head_index == gold_root
                    ),
                    "gold_root_subtype_training_count": gold_root_subtype_training_count,
                    "gold_root_subtype_rank": subtype_rank,
                    "gold_root_head_rank": head_rank,
                    "gold_exact_root_rank": exact_rank,
                    "gold_exact_root_score_gap": (
                        round(exact_candidate_score_gap, 6)
                        if exact_candidate_score_gap is not None else None
                    ),
                    "root_candidates_with_gold_head": gold_head_candidates,
                })
            # Include every unique gold root in the confusion matrix. Incomplete
            # parses are explicit misses, not silently removed from accuracy.
            root_confusion[gold_root_category][predicted_root] += 1
            root_predictions += int(forest.complete)
            root_top_correct += int(predicted_root == gold_root_category)
            root_candidate_correct += int(
                gold_root_category in set(root_categories)
            )
            if predicted_root != gold_root_category:
                root_false_positives_by_predicted_category[predicted_root] += 1
                if len(root_error_examples) < max_errors_per_family:
                    root_error_examples.append({
                        "document_id": sentence.document_id,
                        "sentence_id": sentence.sentence_id,
                        "gold_root_token_index": gold_root,
                        "gold_root_category": gold_root_category,
                        "gold_root_subtype": gold_root_subtype,
                        "predicted_root_category": predicted_root,
                        "predicted_root_subtype": (
                            root_category_symbols[0]
                            if forest.complete and root_category_symbols else "<no_complete_root>"
                        ),
                        "gold_root_pos": gold_root_pos,
                        "predicted_root_pos": predicted_root_pos,
                        "predicted_root_head_index": predicted_root_head_index,
                        "predicted_head_matches_gold": (
                            predicted_root_head_index == gold_root
                        ),
                        "gold_root_pos_is_lexical_candidate": gold_pos_is_candidate,
                        "gold_root_surface_seen_in_training": gold_surface_seen,
                        "gold_root_category_pos_training_count": gold_category_pos_count,
                        "root_candidates_with_gold_head": gold_head_candidates,
                        "gold_category_available_at_gold_head": (
                            gold_category_at_gold_head
                        ),
                    })

        complete += int(forest.complete)
        truncated += int(forest.truncated)
        top_k_pruned += int(forest.top_k_pruned)
        budget_exhausted += int(forest.budget_exhausted)

        if include_constructions:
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
                family = _family(relation)
                if family is None or governor < 0:
                    continue
                gold_by_family[family].add((
                    sentence.sentence_id, governor, dependent, relation,
                ))

    span_diagnostics = {}
    for status, group in span_groups.items():
        gold = group["gold"]
        best = group["best"]
        candidates = group["forest"]
        labels = sorted({item[3] for item in gold | best | candidates})
        per_label_best = {}
        per_label_candidates = {}
        per_label_best_false_positives = {}
        per_label_candidate_false_positives = {}
        for label in labels:
            gold_label = {item for item in gold if item[3] == label}
            best_label = {item for item in best if item[3] == label}
            candidate_label = {item for item in candidates if item[3] == label}
            per_label_best[label] = _metrics(best_label, gold_label)
            per_label_candidates[label] = _metrics(candidate_label, gold_label)
            best_false_positives = sorted(best_label - gold_label)
            candidate_false_positives = sorted(candidate_label - gold_label)
            def span_error(item):
                return {
                    "document_id": metadata[item[0]]["document_id"],
                    "sentence_id": item[0],
                    "start_token_index": item[1],
                    "end_token_index_exclusive": item[2],
                    "predicted_category": item[3],
                }
            per_label_best_false_positives[label] = [
                span_error(item) for item in best_false_positives[:max_errors_per_family]
            ]
            per_label_candidate_false_positives[label] = [
                span_error(item) for item in candidate_false_positives[:max_errors_per_family]
            ]
        margins = group["root_score_margins"]
        span_diagnostics[status] = {
            "sentences": group["sentences"],
            "best_parse_span_metrics": _metrics(best, gold),
            "root_conditioned_chart_candidate_span_metrics": _metrics(candidates, gold),
            "per_label_best_parse_span_metrics": per_label_best,
            "per_label_root_conditioned_chart_candidate_span_metrics": per_label_candidates,
            "per_label_best_parse_false_positive_examples": per_label_best_false_positives,
            "per_label_root_conditioned_chart_false_positive_examples": per_label_candidate_false_positives,
            "retained_correct_not_in_best_total": (
                group["retained_correct_not_in_best"]
            ),
            "top_root_category_counts": dict(sorted(
                group["top_root_categories"].items()
            )),
            "all_retained_root_category_counts": dict(sorted(
                group["all_root_categories"].items()
            )),
            "mean_top_vs_second_root_score_margin": (
                sum(margins) / len(margins) if margins else None
            ),
        }

    root_model = parser.summary()
    root_and_span_diagnostics = {
        "annotation_boundary": (
            "Root categories are evaluated against the unique MASC dependency root. "
            "Phrase spans are contiguous dependency-subtree projections, not "
            "independent constituency annotations. Best parses use exact "
            "Viterbi per-span/category/head-index/head-POS states; the candidate "
            "chart unions all retained root-conditioned Viterbi states, not all parse trees."
        ),
        "training_root_model": {
            "start_symbol": START_SYMBOL,
            "start_category_counts": dict(sorted(
                getattr(parser, "start_counts", {}).items()
            )),
            "start_rule_probabilities": root_model.get(
                "start_rule_probabilities", {}
            ),
            "single_root_training_sentences": root_model.get(
                "single_root_training_sentences"
            ),
            "rootless_training_sentences": root_model.get(
                "rootless_training_sentences"
            ),
            "multi_root_training_sentences": root_model.get(
                "multi_root_training_sentences"
            ),
            "accepted_root_categories": sorted({
                base_category(symbol)
                for symbol in getattr(parser, "start_by_symbol", {})
            }),
            "accepted_root_subtypes": sorted(
                getattr(parser, "start_by_symbol", {})
            ),
            "research_search_unbounded": root_model.get(
                "research_search_unbounded"
            ),
        },
        "validation_root_category": {
            "gold_unique_root_sentences": root_gold_sentences,
            "complete_root_predictions": root_predictions,
            "top_category_correct": root_top_correct,
            "top_category_accuracy": (
                root_top_correct / root_gold_sentences if root_gold_sentences else 0.0
            ),
            "candidate_category_hits": root_candidate_correct,
            "candidate_category_recall": (
                root_candidate_correct / root_gold_sentences if root_gold_sentences else 0.0
            ),
            "false_positives_by_predicted_category": dict(sorted(
                root_false_positives_by_predicted_category.items()
            )),
            "top_predicted_root_head_pos_counts": dict(sorted(
                top_predicted_root_pos_counts.items()
            )),
            "gold_to_predicted_root_head_pos_confusion": {
                gold: dict(sorted(predicted.items()))
                for gold, predicted in sorted(root_pos_confusion.items())
            },
            "predicted_root_head_alignment": dict(sorted(root_head_alignment.items())),
            "gold_root_pos_candidate_hits": gold_root_pos_candidate_hits,
            "gold_root_surface_seen_in_training": gold_root_surface_seen,
            "gold_root_subtype_pos_training_hits": gold_root_subtype_pos_training_hits,
            "gold_category_available_at_gold_head_hits": (
                gold_category_available_at_gold_head_hits
            ),
            "top_root_subtype_correct": root_subtype_correct,
            "top_root_subtype_accuracy": (
                root_subtype_correct / root_gold_sentences if root_gold_sentences else 0.0
            ),
            "root_subtype_candidate_hits": root_subtype_candidate_hits,
            "root_subtype_candidate_recall": (
                root_subtype_candidate_hits / root_gold_sentences
                if root_gold_sentences else 0.0
            ),
            "root_subtype_candidate_rank_counts": dict(sorted(
                root_subtype_candidate_rank_counts.items()
            )),
            "gold_head_candidate_rank_counts": dict(sorted(
                root_head_candidate_rank_counts.items()
            )),
            "gold_exact_root_candidate_hits": sum(
                count for rank, count in root_exact_candidate_rank_counts.items()
                if rank != "not_found"
            ),
            "gold_exact_root_candidate_rank_counts": dict(sorted(
                root_exact_candidate_rank_counts.items()
            )),
            "mean_top_minus_gold_exact_root_score_gap": (
                sum(root_exact_candidate_score_gaps)
                / len(root_exact_candidate_score_gaps)
                if root_exact_candidate_score_gaps else None
            ),
            "root_subtype_confusion": {
                gold: dict(sorted(predicted.items()))
                for gold, predicted in sorted(root_subtype_confusion.items())
            },
            "root_subtype_error_examples": root_subtype_error_examples,
            "misclassified_examples": root_error_examples,
            "complete_root_prediction_coverage": (
                root_predictions / root_gold_sentences if root_gold_sentences else 0.0
            ),
            "confusion": {
                gold: dict(sorted(predicted.items()))
                for gold, predicted in sorted(root_confusion.items())
            },
        },
        "span_ranking_by_parse_status": span_diagnostics,
    }

    result = {}
    for family in FAMILY_RELATIONS if include_constructions else ():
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
        summary["metrics_valid"] = annotation_relation_audit["construction_metrics_comparable"]
        if not summary["metrics_valid"]:
            summary["precision"] = None
            summary["recall"] = None
            summary["f1"] = None
            summary["metrics_note"] = annotation_relation_audit["reason"]
        summary["examples_truncated"] = (
            len(false_positives) > max_errors_per_family
            or len(missed) > max_errors_per_family
        )
        result[family] = summary

    all_predicted = set().union(*predicted_by_family.values())
    all_gold = set().union(*gold_by_family.values())
    overall = _metrics(all_predicted, all_gold) if include_constructions else None
    per_relation = {
        relation: _metrics(
            {edge for edge in all_predicted if edge[3] == relation},
            {edge for edge in all_gold if edge[3] == relation},
        )
        for relation in sorted(TARGET_RELATIONS)
    } if include_constructions else {}
    if include_constructions and not annotation_relation_audit["construction_metrics_comparable"]:
        for summary in (overall, *per_relation.values()):
            summary["precision"] = None
            summary["recall"] = None
            summary["f1"] = None
            summary["metrics_valid"] = False
            summary["metrics_note"] = annotation_relation_audit["reason"]
    return {
        "schema": "WISE.MASCGrammarCompositionValidation.v2",
        "split": "validation",
        "annotation_source": "MASC-CONLL CoNLL-2008 syntactic dependencies derived from Penn Treebank annotations",
        "annotation_relation_audit": annotation_relation_audit,
        "annotation_boundary": (
            "MASC-CONLL uses CoNLL-2008 DEPREL labels, not Universal Dependencies labels. "
            "Root-category and projected-span diagnostics remain usable; relation-specific "
            "UD clause metrics are valid only when the source relation audit identifies "
            "a UD-like relation inventory. Projected spans are not independent constituency gold."
        ),
        "test_split_used_for_selection": False,
        "test_split_parsed_or_scored": False,
        "raw_text_or_token_surfaces_in_report": False,
        "source_token_indices_are_zero_based": True,
        "parser": parser.summary(),
        "root_and_span_diagnostics": root_and_span_diagnostics,
        "construction_metrics_included": include_constructions,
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
        "overall": overall,
        "per_construction": result if include_constructions else {},
        "per_relation": per_relation,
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
    cli.add_argument(
        "--root-category-only",
        action="store_true",
        help="score every validation root/span but omit attachment-family metrics",
    )
    args = cli.parse_args()
    if args.max_errors_per_family < 0:
        raise ValueError("max-errors-per-family must be non-negative")

    sentences, parse_failures = load_archive(Path(args.archive))
    train = [row for row in sentences if row.split == "train"]
    validation = [row for row in sentences if row.split == "validation"]
    if not train or not validation:
        raise RuntimeError("MASC training and validation splits are required")
    training_documents = {row.document_id for row in train}
    parser = GrammarChartParser().fit(train)
    report = evaluate_validation(
        parser,
        validation,
        training_documents=training_documents,
        max_errors_per_family=args.max_errors_per_family,
        progress=True,
        include_constructions=not args.root_category_only,
    )
    report["source_parse_failures"] = parse_failures
    Path(args.report).write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
