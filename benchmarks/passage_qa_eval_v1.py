"""Evaluation harness for adjudicated human-authored passage QA.

Input is one JSONL record per source document. Reports contain aggregate
metrics only: no passage text, question text, document IDs or annotator IDs.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Iterable

from wise_n.english_meaning_graph_v2 import PredicateRoleFrameLearner
from wise_n.linguistic_transfer_v17 import EnglishLinguisticTransfer
from wise_n.passage_question_reasoner_v1 import PassageAnswer, PassageQuestionReasonerV1
from wise_n.shared_semantic_system_v1 import SharedSemanticSystemV1
from wise_n.syntax_answer_candidates_v1 import (
    SyntaxGroundedAnswerCandidateLayerV1,
)
from wise_n.word_sense_v16 import SparseSenseDisambiguator
from wise_n.wordnet_semantics_v15 import WordNetLexicalGraph

SCHEMA = "WISE.PassageQAEvaluation.v1"
SPLITS = {"train", "validation", "test"}


def read_records(path: Path, *, expected_split: str) -> tuple[dict, ...]:
    if expected_split not in SPLITS:
        raise ValueError("expected_split must be train, validation, or test")
    records = []
    seen_documents: set[str] = set()
    seen_questions: set[str] = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        item = json.loads(line)
        if not isinstance(item, dict):
            raise ValueError(f"line {line_number}: each record must be an object")
        document_id = str(item.get("document_id", "")).strip()
        if not document_id or document_id in seen_documents:
            raise ValueError(f"line {line_number}: missing or duplicate document_id")
        seen_documents.add(document_id)
        if item.get("split") != expected_split:
            raise ValueError(
                f"line {line_number}: expected {expected_split!r} split; "
                "do not mix validation and reserved test records"
            )
        if item.get("authorship") != "human":
            raise ValueError(f"line {line_number}: source text must be marked human-authored")
        for field in ("source", "source_license"):
            if not str(item.get(field, "")).strip():
                raise ValueError(f"line {line_number}: {field} is required")
        if not str(item.get("annotator_id", item.get("annotator_provenance", ""))).strip():
            raise ValueError(f"line {line_number}: annotator provenance is required")
        if item.get("annotation_status") != "adjudicated":
            raise ValueError(f"line {line_number}: annotations must be adjudicated")
        utterances = item.get("utterances")
        questions = item.get("questions")
        if not isinstance(utterances, list) or not utterances:
            raise ValueError(f"line {line_number}: utterances must be a non-empty list")
        if any(not isinstance(u, dict) or not isinstance(u.get("text"), str)
               or not u["text"].strip() for u in utterances):
            raise ValueError(f"line {line_number}: every utterance needs non-empty text")
        if not isinstance(questions, list) or not questions:
            raise ValueError(f"line {line_number}: questions must be a non-empty list")
        source_text = item.get("source_text")
        if source_text is None:
            passage = "\n".join(u["text"] for u in utterances)
        else:
            if not isinstance(source_text, str):
                raise ValueError(f"line {line_number}: source_text must be a string")
            passage = source_text
            previous_end = -1
            for utterance in utterances:
                start, end = utterance.get("source_start"), utterance.get("source_end")
                if (isinstance(start, bool) or not isinstance(start, int)
                        or isinstance(end, bool) or not isinstance(end, int)
                        or not 0 <= start < end <= len(passage)
                        or start < previous_end
                        or passage[start:end] != utterance["text"]):
                    raise ValueError(
                        f"line {line_number}: utterance source offsets do not match source_text"
                    )
                previous_end = end
        for question in questions:
            if not isinstance(question, dict):
                raise ValueError(f"line {line_number}: each question must be an object")
            question_id = str(question.get("question_id", "")).strip()
            if not question_id or question_id in seen_questions:
                raise ValueError(f"line {line_number}: missing or duplicate question_id")
            seen_questions.add(question_id)
            if not str(question.get("text", "")).strip():
                raise ValueError(f"line {line_number}: question text is required")
            if not str(question.get("question_type", "")).strip():
                raise ValueError(f"line {line_number}: question_type is required")
            answerable = question.get("answerable")
            spans = question.get("gold_answer_spans")
            if not isinstance(answerable, bool) or not isinstance(spans, list):
                raise ValueError(f"line {line_number}: answerable and gold_answer_spans are required")
            if answerable != bool(spans):
                raise ValueError("answerable must agree with whether gold answer spans exist")
            normalized = []
            for span in spans:
                if (not isinstance(span, list) or len(span) != 2
                        or any(isinstance(v, bool) or not isinstance(v, int) for v in span)):
                    raise ValueError(f"line {line_number}: answer spans must be [start, end] integers")
                start, end = span
                if start < 0 or end <= start or end > len(passage):
                    raise ValueError(f"line {line_number}: gold answer span is outside passage")
                normalized.append((start, end))
            if len(set(normalized)) != len(normalized):
                raise ValueError(f"line {line_number}: duplicate gold answer span")
        paragraph_breaks = item.get("paragraph_breaks", [])
        if (not isinstance(paragraph_breaks, list)
                or any(isinstance(v, bool) or not isinstance(v, int) for v in paragraph_breaks)
                or paragraph_breaks != sorted(set(paragraph_breaks))
                or any(v <= 0 or v >= len(utterances) for v in paragraph_breaks)):
            raise ValueError(f"line {line_number}: invalid paragraph_breaks")
        records.append(item)
    if not records:
        raise ValueError("evaluation input contains no documents")
    return tuple(records)


def _empty_counts() -> dict:
    return {
        "documents": 0, "questions": 0, "answerable": 0, "unanswerable": 0, "correct_decisions": 0,
        "answered": 0, "abstained": 0, "exact_correct": 0,
        "wrong_answer": 0, "missed_answer": 0,
        "false_answer_on_unanswerable": 0, "traceable_answers": 0,
    }


def _metrics(counts: dict) -> dict:
    c = dict(counts)
    total = c["questions"]
    answered = c["answered"]
    answerable = c["answerable"]
    unanswerable = c["unanswerable"]
    c.update({
        "exact_accuracy_all": c["correct_decisions"] / total if total else 0.0,
        "coverage": answered / total if total else 0.0,
        "selective_risk": c["wrong_answer"] / answered if answered else 0.0,
        "answerable_exact_match": c["exact_correct"] / answerable if answerable else 0.0,
        "answerable_coverage": (
            (answerable - c["missed_answer"]) / answerable if answerable else 0.0
        ),
        "unanswerable_abstention_accuracy": (
            (unanswerable - c["false_answer_on_unanswerable"]) / unanswerable
            if unanswerable else 0.0
        ),
        "evidence_traceability": (
            c["traceable_answers"] / answered if answered else 0.0
        ),
    })
    return c


def score_predictions(records: Iterable[dict], predictions: dict[str, PassageAnswer],
                      documents: dict[str, object]) -> dict:
    total = _empty_counts()
    by_genre: dict[str, dict] = defaultdict(_empty_counts)
    by_question_type: dict[str, dict] = defaultdict(_empty_counts)
    statuses: dict[str, int] = defaultdict(int)
    status_by_question_type: dict[str, Counter] = defaultdict(Counter)
    missed_answers_by_status: Counter = Counter()
    wrong_answers_by_question_type: Counter = Counter()
    false_answers_by_question_type: Counter = Counter()
    false_answers_by_status: Counter = Counter()
    for record in records:
        document_id = record["document_id"]
        document = documents[document_id]
        passage = document.text
        utterance_evidence = {
            evidence.evidence_id
            for utterance in document.utterances for evidence in utterance.evidence
        }
        genre = str(record.get("genre", "unspecified"))
        total["documents"] += 1
        by_genre[genre]["documents"] += 1
        for question in record["questions"]:
            prediction = predictions[question["question_id"]]
            groups = (total, by_genre[genre], by_question_type[question["question_type"]])
            for counts in groups:
                counts["questions"] += 1
                counts["answerable" if question["answerable"] else "unanswerable"] += 1
                counts["answered" if prediction.answer is not None else "abstained"] += 1
            statuses[prediction.status] += 1
            status_by_question_type[question["question_type"]][prediction.status] += 1
            if prediction.answer is None:
                if question["answerable"]:
                    missed_answers_by_status[prediction.status] += 1
                    for counts in groups:
                        counts["missed_answer"] += 1
                else:
                    for counts in groups:
                        counts["correct_decisions"] += 1
                continue
            valid_span = (
                prediction.source_span is not None
                and 0 <= prediction.source_span[0] < prediction.source_span[1] <= len(passage)
            )
            quote_matches = (
                valid_span and prediction.source_quote == passage[slice(*prediction.source_span)]
                and prediction.answer == prediction.source_quote
            )
            evidence_valid = bool(prediction.evidence_ids) and set(
                prediction.evidence_ids
            ) <= utterance_evidence
            traceable = bool(quote_matches and evidence_valid)
            if traceable:
                for counts in groups:
                    counts["traceable_answers"] += 1
            exact = any(
                valid_span and tuple(span) == prediction.source_span
                for span in question["gold_answer_spans"]
            )
            if question["answerable"] and exact:
                for counts in groups:
                    counts["exact_correct"] += 1
                    counts["correct_decisions"] += 1
            else:
                if not question["answerable"]:
                    false_answers_by_question_type[question["question_type"]] += 1
                    false_answers_by_status[prediction.status] += 1
                else:
                    wrong_answers_by_question_type[question["question_type"]] += 1
                for counts in groups:
                    counts["wrong_answer"] += 1
                    if not question["answerable"]:
                        counts["false_answer_on_unanswerable"] += 1
    return {
        "schema": SCHEMA,
        "split": next(iter(records))["split"] if isinstance(records, tuple) else "provided",
        "overall": _metrics(total),
        "by_genre": {key: _metrics(value) for key, value in sorted(by_genre.items())},
        "by_question_type": {
            key: _metrics(value) for key, value in sorted(by_question_type.items())
        },
        "prediction_status_counts": dict(sorted(statuses.items())),
        "error_breakdown": {
            "prediction_status_by_question_type": {
                key: dict(sorted(value.items()))
                for key, value in sorted(status_by_question_type.items())
            },
            "answerable_abstentions_by_status": dict(sorted(missed_answers_by_status.items())),
            "wrong_answers_by_question_type": dict(sorted(wrong_answers_by_question_type.items())),
            "false_answers_on_unanswerable_by_question_type": dict(sorted(false_answers_by_question_type.items())),
            "false_answers_on_unanswerable_by_status": dict(sorted(false_answers_by_status.items())),
        },
        "data_policy": {
            "raw_text_exported": False,
            "question_text_exported": False,
            "document_ids_exported": False,
            "annotator_ids_exported": False,
            "test_split_used_for_tuning": False,
        },
    }


def score_syntax_candidate_diagnostics(records: Iterable[dict], candidate_sets: dict) -> dict:
    """Measure candidate span recall and expose aggregate error patterns."""
    questions = answerable = unanswerable = 0
    questions_with_candidates = answerable_with_candidates = 0
    answerable_with_exact_span = unanswerable_with_candidates = 0
    candidate_rows = unique_candidate_spans = exact_candidate_spans = 0
    by_question_type: dict[str, dict] = {}
    by_grammatical_relation: dict[str, dict] = {}

    def bucket() -> dict:
        return {
            "questions": 0, "answerable_questions": 0, "unanswerable_questions": 0,
            "questions_with_candidates": 0, "unanswerable_questions_with_candidates": 0,
            "answerable_questions_with_exact_span": 0,
            "candidate_rows": 0, "unique_candidate_spans": 0,
            "exact_gold_span_candidate_spans": 0,
        }

    for record in records:
        for question in record["questions"]:
            questions += 1
            is_answerable = question["answerable"]
            answerable += int(is_answerable)
            unanswerable += int(not is_answerable)
            result = candidate_sets.get(question["question_id"])
            candidates = tuple(getattr(result, "candidates", ()))
            spans = {tuple(item.source_span) for item in candidates}
            gold = {tuple(span) for span in question["gold_answer_spans"]}
            exact = spans & gold
            candidate_rows += len(candidates)
            unique_candidate_spans += len(spans)
            has_candidates = bool(spans)
            questions_with_candidates += int(has_candidates)
            answerable_with_candidates += int(is_answerable and has_candidates)
            unanswerable_with_candidates += int(not is_answerable and has_candidates)
            exact_candidate_spans += len(exact)
            answerable_with_exact_span += int(is_answerable and bool(exact))

            qtype = str(question.get("question_type", "unknown"))
            qbucket = by_question_type.setdefault(qtype, bucket())
            qbucket["questions"] += 1
            qbucket["answerable_questions"] += int(is_answerable)
            qbucket["unanswerable_questions"] += int(not is_answerable)
            qbucket["questions_with_candidates"] += int(has_candidates)
            qbucket["unanswerable_questions_with_candidates"] += int(not is_answerable and has_candidates)
            qbucket["answerable_questions_with_exact_span"] += int(is_answerable and bool(exact))
            qbucket["candidate_rows"] += len(candidates)
            qbucket["unique_candidate_spans"] += len(spans)
            qbucket["exact_gold_span_candidate_spans"] += len(exact)

            relation_spans: dict[str, set[tuple[int, int]]] = {}
            relation_gold: dict[str, set[tuple[int, int]]] = {}
            for item in candidates:
                relation = str(getattr(item, "grammatical_relation", "unknown"))
                relation_spans.setdefault(relation, set()).add(tuple(item.source_span))
                relation_gold.setdefault(relation, set()).update(gold)
            for relation, rel_spans in relation_spans.items():
                rbucket = by_grammatical_relation.setdefault(relation, bucket())
                rel_exact = rel_spans & relation_gold[relation]
                rbucket["questions"] += 1
                rbucket["answerable_questions"] += int(is_answerable)
                rbucket["unanswerable_questions"] += int(not is_answerable)
                rbucket["questions_with_candidates"] += 1
                rbucket["unanswerable_questions_with_candidates"] += int(not is_answerable)
                rbucket["answerable_questions_with_exact_span"] += int(is_answerable and bool(rel_exact))
                rbucket["candidate_rows"] += sum(
                    1 for item in candidates
                    if str(getattr(item, "grammatical_relation", "unknown")) == relation
                )
                rbucket["unique_candidate_spans"] += len(rel_spans)
                rbucket["exact_gold_span_candidate_spans"] += len(rel_exact)

    def finalize(groups: dict[str, dict], *, include_unanswerable_rate: bool = True) -> dict:
        output = {}
        for name, values in sorted(groups.items()):
            item = dict(values)
            item["candidate_span_precision"] = (
                values["exact_gold_span_candidate_spans"] / values["unique_candidate_spans"]
                if values["unique_candidate_spans"] else 0.0
            )
            item["answerable_exact_span_recall"] = (
                values["answerable_questions_with_exact_span"] / values["answerable_questions"]
                if values["answerable_questions"] else 0.0
            )
            if include_unanswerable_rate:
                item["unanswerable_candidate_rate"] = (
                    values["unanswerable_questions_with_candidates"] / values["unanswerable_questions"]
                    if values["unanswerable_questions"] else None
                )
            output[name] = item
        return output

    return {
        "schema": "WISE.SyntaxAnswerCandidateDiagnostics.v1",
        "questions": questions,
        "answerable_questions": answerable,
        "unanswerable_questions": unanswerable,
        "questions_with_candidates": questions_with_candidates,
        "answerable_questions_with_candidates": answerable_with_candidates,
        "answerable_questions_with_exact_gold_span": answerable_with_exact_span,
        "unanswerable_questions_with_candidates": unanswerable_with_candidates,
        "candidate_rows": candidate_rows,
        "unique_candidate_spans": unique_candidate_spans,
        "exact_gold_span_candidate_spans": exact_candidate_spans,
        "mean_unique_candidate_spans_per_question": (
            unique_candidate_spans / questions if questions else 0.0
        ),
        "candidate_span_precision": (
            exact_candidate_spans / unique_candidate_spans if unique_candidate_spans else 0.0
        ),
        "answerable_candidate_coverage": (
            answerable_with_candidates / answerable if answerable else 0.0
        ),
        "answerable_exact_span_recall": (
            answerable_with_exact_span / answerable if answerable else 0.0
        ),
        "unanswerable_candidate_rate": (
            unanswerable_with_candidates / unanswerable if unanswerable else 0.0
        ),
        "by_question_type": finalize(by_question_type),
        "by_grammatical_relation": finalize(by_grammatical_relation, include_unanswerable_rate=False),
        "candidate_generation_only": True,
        "changes_answer_predictions": False,
        "candidate_scores_are_calibrated_probabilities": False,
        "semantic_roles_asserted": False,
    }



def score_syntax_span_overlap_diagnostics(records: Iterable[dict], candidate_sets: dict) -> dict:
    """Classify candidate/gold span overlap without treating overlap as correctness."""
    names = ("exact", "candidate_contains_gold", "candidate_inside_gold",
             "partial_overlap", "disjoint")
    totals = {
        "answerable_questions": 0, "answerable_questions_with_overlap": 0,
        "answerable_questions_with_exact_span": 0,
        "unanswerable_questions": 0, "unanswerable_questions_with_candidates": 0,
        "gold_spans": 0, "gold_spans_with_overlap": 0,
        "gold_spans_with_boundary_error_le_2": 0,
        "candidate_spans": 0, "unanswerable_candidate_spans": 0,
        **{f"candidate_{name}_spans": 0 for name in names},
        **{f"gold_best_{name}_spans": 0 for name in names},
        "boundary_error_sum": 0, "boundary_error_count": 0,
    }
    by_question_type: dict[str, dict] = {}

    def bucket() -> dict:
        return {
            "answerable_questions": 0, "answerable_questions_with_overlap": 0,
            "answerable_questions_with_exact_span": 0,
            "unanswerable_questions": 0, "unanswerable_questions_with_candidates": 0,
            "gold_spans": 0, "gold_spans_with_overlap": 0,
            "gold_spans_with_boundary_error_le_2": 0,
            "candidate_spans": 0, "unanswerable_candidate_spans": 0,
            **{f"candidate_{name}_spans": 0 for name in names},
            **{f"gold_best_{name}_spans": 0 for name in names},
            "boundary_error_sum": 0, "boundary_error_count": 0,
        }

    def classify(candidate: tuple[int, int], gold: tuple[int, int]) -> str:
        cs, ce = candidate
        gs, ge = gold
        if candidate == gold:
            return "exact"
        if cs <= gs and ce >= ge:
            return "candidate_contains_gold"
        if gs <= cs and ge >= ce:
            return "candidate_inside_gold"
        if max(cs, gs) < min(ce, ge):
            return "partial_overlap"
        return "disjoint"

    priority = {name: index for index, name in enumerate(names)}
    for record in records:
        for question in record["questions"]:
            qtype = str(question.get("question_type", "unknown"))
            group = by_question_type.setdefault(qtype, bucket())
            result = candidate_sets.get(question["question_id"])
            candidates = {tuple(item.source_span)
                          for item in getattr(result, "candidates", ())}
            gold_spans = {tuple(span) for span in question["gold_answer_spans"]}
            target_groups = (totals, group)
            is_answerable = bool(question["answerable"])
            for values in target_groups:
                if is_answerable:
                    values["answerable_questions"] += 1
                else:
                    values["unanswerable_questions"] += 1
                    values["unanswerable_questions_with_candidates"] += int(bool(candidates))
                    values["unanswerable_candidate_spans"] += len(candidates)
                values["candidate_spans"] += len(candidates)

            if not is_answerable:
                continue
            candidate_classes = {}
            for candidate in candidates:
                candidate_classes[candidate] = min(
                    (classify(candidate, gold) for gold in gold_spans),
                    key=lambda value: priority[value],
                ) if gold_spans else "disjoint"
            for values in target_groups:
                values["gold_spans"] += len(gold_spans)
                for category in names:
                    values[f"candidate_{category}_spans"] += sum(
                        value == category for value in candidate_classes.values()
                    )
            question_overlap = False
            question_exact = False
            for gold in gold_spans:
                categories = [classify(candidate, gold) for candidate in candidates]
                best = min(categories, key=lambda value: priority[value]) if categories else "disjoint"
                overlap_candidates = [
                    candidate for candidate in candidates
                    if classify(candidate, gold) != "disjoint"
                ]
                has_overlap = bool(overlap_candidates)
                question_overlap = question_overlap or has_overlap
                question_exact = question_exact or best == "exact"
                boundary_error = min(
                    (abs(candidate[0] - gold[0]) + abs(candidate[1] - gold[1])
                     for candidate in overlap_candidates),
                    default=None,
                )
                for values in target_groups:
                    values[f"gold_best_{best}_spans"] += 1
                    values["gold_spans_with_overlap"] += int(has_overlap)
                    values["gold_spans_with_boundary_error_le_2"] += int(
                        boundary_error is not None and boundary_error <= 2
                    )
                    if boundary_error is not None:
                        values["boundary_error_sum"] += boundary_error
                        values["boundary_error_count"] += 1
            for values in target_groups:
                values["answerable_questions_with_overlap"] += int(question_overlap)
                values["answerable_questions_with_exact_span"] += int(question_exact)

    def finalize(values: dict) -> dict:
        result = dict(values)
        result["answerable_question_overlap_rate"] = (
            values["answerable_questions_with_overlap"] / values["answerable_questions"]
            if values["answerable_questions"] else 0.0
        )
        result["gold_span_overlap_rate"] = (
            values["gold_spans_with_overlap"] / values["gold_spans"]
            if values["gold_spans"] else 0.0
        )
        result["gold_span_boundary_error_le_2_rate"] = (
            values["gold_spans_with_boundary_error_le_2"] / values["gold_spans"]
            if values["gold_spans"] else 0.0
        )
        result["mean_boundary_error_among_overlaps"] = (
            values["boundary_error_sum"] / values["boundary_error_count"]
            if values["boundary_error_count"] else None
        )
        result["unanswerable_candidate_rate"] = (
            values["unanswerable_questions_with_candidates"] / values["unanswerable_questions"]
            if values["unanswerable_questions"] else 0.0
        )
        return result

    return {
        "schema": "WISE.SyntaxAnswerCandidateSpanOverlapDiagnostics.v1",
        "classification_order": list(names),
        "overlap_is_not_answer_support": True,
        "overall": finalize(totals),
        "by_question_type": {
            name: finalize(values) for name, values in sorted(by_question_type.items())
        },
        "candidate_selection_performed": False,
        "answer_predictions_changed": False,
    }


def score_syntax_candidate_ranking(records: Iterable[dict], candidate_sets: dict) -> dict:
    """Measure raw-score top-k ranking without selecting or promoting candidates."""
    cutoffs = (1, 3, 5, 10)
    totals = {
        k: {"answerable": 0, "answerable_hit": 0, "unanswerable": 0,
            "unanswerable_with_candidate": 0, "candidate_rows": 0,
            "exact_candidate_rows": 0}
        for k in cutoffs
    }
    by_question_type: dict[str, dict] = {}
    by_relation: dict[str, dict] = {}
    reciprocal_rank_sum = 0.0
    reciprocal_rank_count = 0

    def bucket():
        return {"answerable": 0, "answerable_hit": 0, "unanswerable": 0,
                "unanswerable_with_candidate": 0, "candidate_rows": 0,
                "exact_candidate_rows": 0}

    for record in records:
        for question in record["questions"]:
            result = candidate_sets.get(question["question_id"])
            candidates = tuple(getattr(result, "candidates", ()))
            # Deduplicate source spans, retaining the strongest score per span.
            best = {}
            for item in candidates:
                span = tuple(item.source_span)
                score = float(getattr(item, "syntactic_score", 0.0))
                if span not in best or score > best[span][0]:
                    best[span] = (score, item)
            ordered = sorted(
                ((score, span, item) for span, (score, item) in best.items()),
                key=lambda row: (-row[0], row[1], getattr(row[2], "candidate_id", "")),
            )
            gold = {tuple(span) for span in question["gold_answer_spans"]}
            first_rank = next(
                (rank for rank, (_, span, _) in enumerate(ordered, 1) if span in gold),
                None,
            )
            if question["answerable"] and first_rank is not None:
                reciprocal_rank_sum += 1.0 / first_rank
                reciprocal_rank_count += 1

            qtype = str(question.get("question_type", "unknown"))
            groups = [totals[k] for k in cutoffs]
            type_group = by_question_type.setdefault(qtype, {k: bucket() for k in cutoffs})
            groups.extend(type_group[k] for k in cutoffs)
            relations = {str(getattr(item, "grammatical_relation", "unknown")) for item in candidates}
            for relation in relations:
                rel_group = by_relation.setdefault(relation, {k: bucket() for k in cutoffs})
                groups.extend(rel_group[k] for k in cutoffs)

            for k in cutoffs:
                top = ordered[:k]
                hit = any(span in gold for _, span, _ in top)
                exact_rows = sum(span in gold for _, span, _ in top)
                for group in (totals[k], type_group[k]):
                    group["candidate_rows"] += len(top)
                    group["exact_candidate_rows"] += exact_rows
                    if question["answerable"]:
                        group["answerable"] += 1
                        group["answerable_hit"] += int(hit)
                    else:
                        group["unanswerable"] += 1
                        group["unanswerable_with_candidate"] += int(bool(top))
                for relation in relations:
                    rel_group = by_relation[relation][k]
                    rel_top = [
                        row for row in top
                        if str(getattr(row[2], "grammatical_relation", "unknown")) == relation
                    ]
                    rel_group["candidate_rows"] += len(rel_top)
                    rel_group["exact_candidate_rows"] += sum(span in gold for _, span, _ in rel_top)
                    if question["answerable"]:
                        rel_group["answerable"] += 1
                        rel_group["answerable_hit"] += int(any(span in gold for _, span, _ in rel_top))
                    else:
                        rel_group["unanswerable"] += 1
                        rel_group["unanswerable_with_candidate"] += int(bool(rel_top))

    def finish(groups):
        output = {}
        for name, values in sorted(groups.items()):
            output[name] = {}
            for k, v in values.items():
                output[name][str(k)] = {
                    **v,
                    "answerable_top_k_exact_span_recall": (
                        v["answerable_hit"] / v["answerable"] if v["answerable"] else 0.0
                    ),
                    "top_k_candidate_span_precision": (
                        v["exact_candidate_rows"] / v["candidate_rows"]
                        if v["candidate_rows"] else 0.0
                    ),
                    "unanswerable_top_k_candidate_rate": (
                        v["unanswerable_with_candidate"] / v["unanswerable"]
                        if v["unanswerable"] else 0.0
                    ),
                }
        return output

    return {
        "schema": "WISE.SyntaxAnswerCandidateRankingDiagnostics.v1",
        "ranked_by": "raw syntactic_score descending",
        "overall": finish({"overall": totals})["overall"],
        "by_question_type": finish(by_question_type),
        "by_grammatical_relation": finish(by_relation),
        "mean_reciprocal_rank_answerable_with_exact_candidate": (
            reciprocal_rank_sum / reciprocal_rank_count if reciprocal_rank_count else 0.0
        ),
        "answerable_questions_with_exact_candidate": reciprocal_rank_count,
        "candidate_scores_are_calibrated_probabilities": False,
        "candidate_selection_performed": False,
        "answer_predictions_changed": False,
    }


class _MemoizedAnalyzer:
    """Share the exact analysis used by meaning construction with diagnostics."""

    def __init__(self, analyzer: EnglishLinguisticTransfer) -> None:
        self._analyzer = analyzer
        self.analyses: dict[str, object] = {}
        self._cache: dict[tuple[str, tuple, tuple], object] = {}

    def analyze(self, text: str, *args, **kwargs):
        # Preserve every analyzer option used by the meaning-graph builder.
        # The diagnostics reuse the latest exact analysis for each source text.
        key = (text, args, tuple(sorted(kwargs.items())))
        if key not in self._cache:
            self._cache[key] = self._analyzer.analyze(text, *args, **kwargs)
        self.analyses[text] = self._cache[key]
        return self._cache[key]

    def __getattr__(self, name: str):
        return getattr(self._analyzer, name)


def evaluate(
    records: tuple[dict, ...],
    analyzer: EnglishLinguisticTransfer,
    *,
    role_frames: PredicateRoleFrameLearner | None = None,
    sense_disambiguator: SparseSenseDisambiguator | None = None,
    sense_model_parameters: dict | None = None,
    component_metadata: dict | None = None,
) -> dict:
    memoized_analyzer = _MemoizedAnalyzer(analyzer)
    system = SharedSemanticSystemV1(
        memoized_analyzer,
        role_frames=role_frames,
        sense_disambiguator=sense_disambiguator,
        sense_model_parameters=sense_model_parameters,
    )
    reasoner = PassageQuestionReasonerV1()
    predictions: dict[str, PassageAnswer] = {}
    documents = {}
    syntax_candidate_layer = SyntaxGroundedAnswerCandidateLayerV1()
    syntax_candidate_sets = {}
    syntax_candidate_ablation_sets = {
        "head_only": {},
        "nominal_phrase": {},
        "marker_inclusive": {},
    }
    for index, record in enumerate(records):
        texts = tuple(item["text"] for item in record["utterances"])
        source_text = record.get("source_text")
        source_spans = (
            tuple((item["source_start"], item["source_end"]) for item in record["utterances"])
            if source_text is not None else None
        )
        interpreted = system.interpret_document(
            texts,
            document_id=f"eval-document-{index}",
            paragraph_breaks=tuple(record.get("paragraph_breaks", ())),
            source_text=source_text,
            utterance_spans=source_spans,
        )
        documents[record["document_id"]] = interpreted.document
        analyses = {
            utterance.utterance_id: memoized_analyzer.analyses[utterance.text]
            for utterance in interpreted.document.utterances
        }
        for question in record["questions"]:
            predictions[question["question_id"]] = reasoner.answer(
                interpreted.document, question["text"]
            )
            question_id = question["question_id"]
            syntax_candidate_sets[question_id] = syntax_candidate_layer.generate(
                interpreted.document, analyses, question["text"]
            )
            syntax_candidate_ablation_sets["head_only"][question_id] = (
                syntax_candidate_layer.generate(
                    interpreted.document, analyses, question["text"],
                    include_nominal_phrase=False, include_marker_phrase=False,
                )
            )
            syntax_candidate_ablation_sets["nominal_phrase"][question_id] = (
                syntax_candidate_layer.generate(
                    interpreted.document, analyses, question["text"],
                    include_nominal_phrase=True, include_marker_phrase=False,
                )
            )
            syntax_candidate_ablation_sets["marker_inclusive"][question_id] = (
                syntax_candidate_layer.generate(
                    interpreted.document, analyses, question["text"],
                    include_nominal_phrase=True, include_marker_phrase=True,
                )
            )
    report = score_predictions(records, predictions, documents)
    report["syntax_candidate_diagnostics"] = score_syntax_candidate_diagnostics(
        records, syntax_candidate_sets
    )
    report["syntax_candidate_ranking_diagnostics"] = score_syntax_candidate_ranking(
        records, syntax_candidate_sets
    )
    report["syntax_candidate_span_overlap_diagnostics"] = score_syntax_span_overlap_diagnostics(
        records, syntax_candidate_sets
    )
    report["syntax_candidate_ablation"] = {
        "schema": "WISE.SyntaxAnswerCandidateAblation.v1",
        "same_analyzer_outputs_reused": True,
        "candidate_selection_performed": False,
        "answer_predictions_changed": False,
        "variants": {
            name: {
                "candidate_diagnostics": score_syntax_candidate_diagnostics(records, sets),
                "ranking_diagnostics": score_syntax_candidate_ranking(records, sets),
                "span_overlap_diagnostics": score_syntax_span_overlap_diagnostics(records, sets),
            }
            for name, sets in syntax_candidate_ablation_sets.items()
        },
    }
    report["split"] = records[0]["split"]
    report["analyzer"] = "caller-supplied compact EnglishLinguisticTransfer"
    report["semantic_components"] = component_metadata or {
        "wordnet_graph_loaded": analyzer.graph is not None,
        "predicate_role_frames_loaded": role_frames is not None,
        "semcor_sense_model_loaded": sense_disambiguator is not None,
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--compact-model", type=Path, required=True)
    parser.add_argument("--human-authored-jsonl", type=Path, required=True)
    parser.add_argument("--split", choices=sorted(SPLITS), default="validation")
    parser.add_argument("--confirm-test", action="store_true")
    parser.add_argument("--wordnet", type=Path)
    parser.add_argument("--role-frame-model", type=Path)
    parser.add_argument("--sense-model", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.split == "test" and not args.confirm_test:
        parser.error("--split test requires --confirm-test; keep the reserved test set sealed")
    records = read_records(args.human_authored_jsonl, expected_split=args.split)
    payload = json.loads(args.compact_model.read_text(encoding="utf-8"))
    analyzer = EnglishLinguisticTransfer.from_compact_dict(payload)
    component_paths = (args.wordnet, args.role_frame_model, args.sense_model)
    if any(path is not None for path in component_paths) and not all(
        path is not None for path in component_paths
    ):
        parser.error("--wordnet, --role-frame-model and --sense-model must be supplied together")
    role_frames = None
    sense_disambiguator = None
    sense_parameters = None
    component_metadata = None
    if all(path is not None for path in component_paths):
        graph = WordNetLexicalGraph.from_gwn_lmf(
            args.wordnet, expected_version="2026"
        )
        integrity = graph.integrity_report()
        if integrity["senses_missing_synset"] or integrity["synset_relations_missing_target"]:
            raise ValueError("Open English WordNet failed graph integrity validation")
        analyzer.graph = graph
        role_payload = json.loads(args.role_frame_model.read_text(encoding="utf-8"))
        role_frames = PredicateRoleFrameLearner.from_compact_dict(role_payload)
        sense_bundle = json.loads(args.sense_model.read_text(encoding="utf-8"))
        if sense_bundle.get("schema") != "WISE.SemCorSenseModelBundle.v1":
            raise ValueError("unsupported SemCor sense model bundle")
        if sense_bundle.get("wordnet_release") != graph.version:
            raise ValueError("SemCor model and WordNet release do not match")
        if (sense_bundle.get("training_split") != "SemCor train documents"
                or sense_bundle.get("selection_split") != "SemCor development documents"
                or sense_bundle.get("test_documents_used_for_training_or_selection") != 0):
            raise ValueError("SemCor model provenance or split policy is invalid")
        sense_disambiguator = SparseSenseDisambiguator.from_compact_dict(
            sense_bundle.get("model")
        )
        sense_parameters = sense_bundle.get("selected_parameters")
        if not isinstance(sense_parameters, dict):
            raise ValueError("SemCor model bundle is missing selected scoring parameters")
        component_metadata = {
            "wordnet_graph_loaded": True,
            "wordnet_release": graph.version,
            "predicate_role_frames_loaded": True,
            "role_frame_training_documents": role_payload["training_documents"],
            "semcor_sense_model_loaded": True,
            "semcor_training_split": sense_bundle["training_split"],
            "semcor_selection_split": sense_bundle["selection_split"],
            "semcor_training_examples": sense_bundle["fit_stats"].get("training_annotations_used", 0),
            "sense_scoring_parameters_selected_on_development": True,
        }
    report = evaluate(
        records, analyzer, role_frames=role_frames,
        sense_disambiguator=sense_disambiguator,
        sense_model_parameters=sense_parameters,
        component_metadata=component_metadata,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                           encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
