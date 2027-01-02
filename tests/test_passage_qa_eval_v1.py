import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks.passage_qa_eval_v1 import (
    read_records, score_predictions, score_syntax_candidate_diagnostics,
    score_syntax_candidate_ranking, score_syntax_span_overlap_diagnostics,
)
from wise_n.passage_question_reasoner_v1 import PassageAnswer
from wise_n.document_meaning_v1 import compose_document
from wise_n.utterance_meaning_v1 import MeaningEvidence, UtteranceMeaning


def _record(split="validation"):
    text = "Maya delivered the parcel."
    return {
        "document_id": "doc-1",
        "source": "licensed human-authored fixture",
        "source_license": "CC-BY-4.0",
        "authorship": "human",
        "annotator_id": "annotator-1",
        "annotation_status": "adjudicated",
        "genre": "narrative",
        "split": split,
        "utterances": [{"text": text}],
        "questions": [{
            "question_id": "q-1", "text": "Who delivered the parcel?",
            "question_type": "who", "answerable": True,
            "gold_answer_spans": [[0, 4]],
        }],
    }


def test_read_records_accepts_adjudicated_human_authored_jsonl(tmp_path):
    path = tmp_path / "eval.jsonl"
    path.write_text(json.dumps(_record()) + "\n", encoding="utf-8")
    rows = read_records(path, expected_split="validation")
    assert len(rows) == 1
    assert rows[0]["document_id"] == "doc-1"


def test_read_records_rejects_mixed_or_wrong_split(tmp_path):
    path = tmp_path / "eval.jsonl"
    path.write_text(json.dumps(_record("test")) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="expected 'validation'"):
        read_records(path, expected_split="validation")


def test_read_records_rejects_non_adjudicated_data(tmp_path):
    row = _record()
    row["annotation_status"] = "draft"
    path = tmp_path / "eval.jsonl"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="adjudicated"):
        read_records(path, expected_split="validation")


def test_score_predictions_measures_exactness_abstention_and_traceability():
    text = "Maya delivered the parcel."
    evidence = MeaningEvidence("ev-1", "gold", "Maya", "fixture", 1.0, 0, 4)
    meaning = UtteranceMeaning("u1", text, evidence=(evidence,))
    document = compose_document((meaning,), document_id="doc-1", candidate_ranker=False)
    prediction = PassageAnswer(
        schema="WISE.PassageAnswer.v1", status="answered",
        question="Who delivered the parcel?", answer="Maya",
        explanation="fixture", evidence_ids=("ev-1",), source_utterance_id="u1",
        source_span=(0, 4), source_quote="Maya",
    )
    report = score_predictions(
        (_record(),), {"q-1": prediction}, {"doc-1": document}
    )
    metrics = report["overall"]
    assert metrics["exact_accuracy_all"] == 1.0
    assert metrics["documents"] == 1
    assert metrics["coverage"] == 1.0
    assert metrics["selective_risk"] == 0.0
    assert metrics["evidence_traceability"] == 1.0


def test_score_predictions_counts_false_answers_on_unanswerable_questions():
    row = _record()
    row["questions"][0]["answerable"] = False
    row["questions"][0]["gold_answer_spans"] = []
    text = "Maya delivered the parcel."
    meaning = UtteranceMeaning("u1", text)
    document = compose_document((meaning,), document_id="doc-1", candidate_ranker=False)
    prediction = PassageAnswer(
        schema="WISE.PassageAnswer.v1", status="answered", question="Who?",
        answer="Maya", explanation="unsupported", evidence_ids=("bogus",),
        source_span=(0, 4), source_quote="Maya",
    )
    report = score_predictions((row,), {"q-1": prediction}, {"doc-1": document})
    metrics = report["overall"]
    assert metrics["false_answer_on_unanswerable"] == 1
    assert metrics["exact_accuracy_all"] == 0.0
    assert metrics["selective_risk"] == 1.0
    assert metrics["evidence_traceability"] == 0.0


def test_error_breakdown_separates_abstention_and_false_answer_causes():
    row = _record()
    row["questions"].append({
        "question_id": "q-2", "text": "Where was the parcel delivered?",
        "question_type": "where", "answerable": False,
        "gold_answer_spans": [],
    })
    text = "Maya delivered the parcel."
    meaning = UtteranceMeaning("u1", text)
    document = compose_document((meaning,), document_id="doc-1", candidate_ranker=False)
    predictions = {
        "q-1": PassageAnswer(
            schema="WISE.PassageAnswer.v1", status="insufficient_passage_evidence",
            question="Who delivered the parcel?", answer=None, explanation="abstained",
        ),
        "q-2": PassageAnswer(
            schema="WISE.PassageAnswer.v1", status="answered",
            question="Where was the parcel delivered?", answer="Maya",
            explanation="unsupported", source_span=(0, 4), source_quote="Maya",
        ),
    }
    report = score_predictions((row,), predictions, {"doc-1": document})
    errors = report["error_breakdown"]
    assert errors["answerable_abstentions_by_status"] == {"insufficient_passage_evidence": 1}
    assert errors["false_answers_on_unanswerable_by_question_type"] == {"where": 1}
    assert errors["prediction_status_by_question_type"]["who"] == {
        "insufficient_passage_evidence": 1
    }



def test_read_records_validates_original_source_offsets(tmp_path):
    row = _record()
    row["source_text"] = "Maya delivered the parcel."
    row["utterances"] = [{
        "text": "Maya delivered the parcel.",
        "source_start": 0,
        "source_end": 26,
    }]
    path = tmp_path / "offsets.jsonl"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    assert read_records(path, expected_split="validation")[0]["source_text"] == row["source_text"]

    row["utterances"][0]["source_start"] = 1
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="source offsets"):
        read_records(path, expected_split="validation")



def test_syntax_candidate_diagnostics_measure_recall_without_changing_predictions():
    row = _record()
    row["questions"].append({
        "question_id": "q-2", "text": "Where was it delivered?",
        "question_type": "where", "answerable": False, "gold_answer_spans": [],
    })
    candidates = {
        "q-1": SimpleNamespace(candidates=(
            SimpleNamespace(source_span=(0, 4)),
            SimpleNamespace(source_span=(5, 14)),
            SimpleNamespace(source_span=(0, 4)),
        )),
        "q-2": SimpleNamespace(candidates=(
            SimpleNamespace(source_span=(5, 14)),
        )),
    }
    report = score_syntax_candidate_diagnostics((row,), candidates)
    assert report["questions"] == 2
    assert report["candidate_rows"] == 4
    assert report["unique_candidate_spans"] == 3
    assert report["exact_gold_span_candidate_spans"] == 1
    assert report["answerable_exact_span_recall"] == 1.0
    assert report["candidate_span_precision"] == pytest.approx(1 / 3)
    assert report["unanswerable_candidate_rate"] == 1.0
    assert report["by_question_type"]["who"]["answerable_questions_with_exact_span"] == 1
    assert report["by_question_type"]["where"]["unanswerable_candidate_rate"] == 1.0
    assert report["by_grammatical_relation"]["unknown"]["unique_candidate_spans"] == 3
    assert "unanswerable_candidate_rate" not in report["by_grammatical_relation"]["unknown"]
    assert report["changes_answer_predictions"] is False
    assert report["semantic_roles_asserted"] is False



def test_memoized_analyzer_forwards_and_caches_keyword_options():
    from benchmarks.passage_qa_eval_v1 import _MemoizedAnalyzer

    class Analyzer:
        def __init__(self):
            self.calls = []

        def analyze(self, text, *, generate_indirect_object_candidates=False):
            self.calls.append((text, generate_indirect_object_candidates))
            return object()

    underlying = Analyzer()
    memoized = _MemoizedAnalyzer(underlying)
    first = memoized.analyze("Maya delivered it.", generate_indirect_object_candidates=True)
    second = memoized.analyze("Maya delivered it.", generate_indirect_object_candidates=True)
    third = memoized.analyze("Maya delivered it.", generate_indirect_object_candidates=False)
    assert first is second
    assert third is not first
    assert underlying.calls == [
        ("Maya delivered it.", True),
        ("Maya delivered it.", False),
    ]
    assert memoized.analyses["Maya delivered it."] is third



def test_syntax_candidate_ranking_diagnostics_report_top_k_without_selection():
    candidates = {
        "q1": SimpleNamespace(candidates=(
            SimpleNamespace(source_span=(0, 4), syntactic_score=0.9, candidate_id="a",
                            grammatical_relation="nsubj"),
            SimpleNamespace(source_span=(10, 14), syntactic_score=0.8, candidate_id="b",
                            grammatical_relation="obj"),
            SimpleNamespace(source_span=(5, 9), syntactic_score=0.7, candidate_id="c",
                            grammatical_relation="obl"),
        )),
        "q2": SimpleNamespace(candidates=(
            SimpleNamespace(source_span=(20, 24), syntactic_score=0.95, candidate_id="d",
                            grammatical_relation="obj"),
        )),
    }
    rows = ({"questions": (
        {"question_id": "q1", "question_type": "who", "answerable": True,
         "gold_answer_spans": ((10, 14),)},
        {"question_id": "q2", "question_type": "where", "answerable": False,
         "gold_answer_spans": ()},
    )},)
    report = score_syntax_candidate_ranking(rows, candidates)
    assert report["overall"]["1"]["answerable_top_k_exact_span_recall"] == 0.0
    assert report["overall"]["3"]["answerable_top_k_exact_span_recall"] == 1.0
    assert report["overall"]["3"]["top_k_candidate_span_precision"] == pytest.approx(0.25)
    assert report["overall"]["1"]["unanswerable_top_k_candidate_rate"] == 1.0
    assert report["by_question_type"]["who"]["3"]["answerable_top_k_exact_span_recall"] == 1.0
    assert report["by_grammatical_relation"]["obj"]["3"]["answerable_top_k_exact_span_recall"] == 1.0
    assert report["candidate_selection_performed"] is False
    assert report["answer_predictions_changed"] is False



def test_syntax_span_overlap_diagnostics_separate_exact_containment_and_near_miss():
    candidates = {
        "q1": SimpleNamespace(candidates=(
            SimpleNamespace(source_span=(0, 4)),
            SimpleNamespace(source_span=(0, 5)),
            SimpleNamespace(source_span=(1, 4)),
            SimpleNamespace(source_span=(3, 6)),
            SimpleNamespace(source_span=(7, 9)),
        )),
        "q2": SimpleNamespace(candidates=(
            SimpleNamespace(source_span=(8, 16)),
            SimpleNamespace(source_span=(10, 12)),
            SimpleNamespace(source_span=(12, 16)),
        )),
        "q3": SimpleNamespace(candidates=(
            SimpleNamespace(source_span=(20, 24)),
        )),
    }
    rows = ({"questions": (
        {"question_id": "q1", "question_type": "who", "answerable": True,
         "gold_answer_spans": ((0, 4),)},
        {"question_id": "q2", "question_type": "what", "answerable": True,
         "gold_answer_spans": ((10, 14),)},
        {"question_id": "q3", "question_type": "where", "answerable": False,
         "gold_answer_spans": ()},
    )},)
    report = score_syntax_span_overlap_diagnostics(rows, candidates)
    overall = report["overall"]
    assert overall["candidate_exact_spans"] == 1
    assert overall["candidate_candidate_contains_gold_spans"] == 2
    assert overall["candidate_candidate_inside_gold_spans"] == 2
    assert overall["candidate_partial_overlap_spans"] == 2
    assert overall["candidate_disjoint_spans"] == 1
    assert overall["gold_best_exact_spans"] == 1
    assert overall["gold_best_candidate_contains_gold_spans"] == 1
    assert overall["gold_spans_with_overlap"] == 2
    assert overall["unanswerable_candidate_rate"] == 1.0
    assert report["overlap_is_not_answer_support"] is True
    assert report["candidate_selection_performed"] is False
    assert report["answer_predictions_changed"] is False
