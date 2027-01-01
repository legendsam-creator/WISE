from __future__ import annotations

import pytest

from wise_n.role_selection_v1 import (
    CalibratedPredicateRoleSelectorV1,
    RoleCandidateCalibrationRow,
)


def _row(index, correct, support=4, group=None, rank=1, match="exact"):
    return RoleCandidateCalibrationRow(
        document_id=f"doc-{index}",
        group_id=group or f"pair-{index}",
        candidate_id=f"candidate-{index}",
        roleset="repair.01",
        role="ARG1",
        support_documents=support,
        support_count=support + 2,
        match_level=match,
        rank=rank,
        is_correct=correct,
    )


def test_selector_fails_closed_when_validation_sample_is_too_small():
    selector = CalibratedPredicateRoleSelectorV1(minimum_calibration_examples=20)
    selector.fit([_row(i, True) for i in range(19)])

    assert selector.calibrated is False
    assert selector.summary()["status"] == "insufficient_validation_evidence"
    decision = selector.decide(
        candidate_id="runtime-1",
        support_documents=20,
        match_level="exact",
        uniquely_top_ranked=True,
        evidence_linked=True,
    )
    assert decision.selected is False
    assert decision.status == "uncalibrated_abstention"


def test_selector_requires_high_precision_lower_confidence_bound():
    selector = CalibratedPredicateRoleSelectorV1(
        target_precision=0.80,
        minimum_calibration_examples=20,
    )
    selector.fit([_row(i, i < 19) for i in range(20)])

    assert selector.calibrated is False


def test_selector_calibrates_and_selects_only_supported_unique_exact_candidate():
    selector = CalibratedPredicateRoleSelectorV1(
        target_precision=0.80,
        minimum_calibration_examples=20,
    )
    selector.fit([_row(i, True, support=5) for i in range(25)])

    assert selector.calibrated is True
    assert selector.minimum_support_documents == 5
    accepted = selector.decide(
        candidate_id="runtime-1",
        support_documents=5,
        match_level="exact",
        uniquely_top_ranked=True,
        evidence_linked=True,
    )
    assert accepted.selected is True
    assert accepted.status == "selected_predicate_specific_role"

    for kwargs, expected in (
        ({"match_level": "predicate_relation_backoff", "uniquely_top_ranked": True,
          "evidence_linked": True, "support_documents": 9}, "backoff_candidate_abstention"),
        ({"match_level": "exact", "uniquely_top_ranked": False,
          "evidence_linked": True, "support_documents": 9}, "ambiguous_candidate_abstention"),
        ({"match_level": "exact", "uniquely_top_ranked": True,
          "evidence_linked": False, "support_documents": 9}, "missing_evidence_abstention"),
        ({"match_level": "exact", "uniquely_top_ranked": True,
          "evidence_linked": True, "support_documents": 4}, "insufficient_training_support"),
    ):
        decision = selector.decide(candidate_id="runtime-2", **kwargs)
        assert decision.selected is False
        assert decision.status == expected


def test_top_rank_ties_are_not_calibrated_as_a_selected_role():
    selector = CalibratedPredicateRoleSelectorV1(
        target_precision=0.80,
        minimum_calibration_examples=2,
    )
    rows = [
        _row(0, True, support=4, group="ambiguous", rank=1),
        _row(1, False, support=4, group="ambiguous", rank=1),
    ]
    selector.fit(rows)
    assert selector.calibrated is False


def test_duplicate_candidate_ids_are_rejected():
    selector = CalibratedPredicateRoleSelectorV1(minimum_calibration_examples=1)
    rows = [_row(0, True), _row(0, False, group="other")]
    with pytest.raises(ValueError, match="duplicate role candidate id"):
        selector.fit(rows)


def test_selector_counts_independent_documents_not_candidate_rows():
    selector = CalibratedPredicateRoleSelectorV1(target_precision=0.80, minimum_calibration_examples=20, minimum_calibration_documents=10)
    rows = []
    for document in range(5):
        for candidate in range(5):
            index = document * 5 + candidate
            row = _row(index, True)
            rows.append(RoleCandidateCalibrationRow(document_id=f"same-doc-{document}", group_id=row.group_id, candidate_id=row.candidate_id, roleset=row.roleset, role=row.role, support_documents=row.support_documents, support_count=row.support_count, match_level=row.match_level, rank=row.rank, is_correct=row.is_correct))
    selector.fit(rows)
    assert selector.calibrated is False
    assert selector.summary()["validation_documents_at_operating_point"] == 5


def test_marker_exact_candidates_are_eligible_but_backoff_remains_ineligible():
    rows = [
        RoleCandidateCalibrationRow(
            document_id=f"doc-{i}", group_id=f"g{i}", candidate_id=f"c{i}",
            roleset="send.01", role="ARG2", support_documents=12, support_count=20,
            match_level="exact_marker", rank=1, is_correct=True,
        ) for i in range(1, 401)
    ]
    selector = CalibratedPredicateRoleSelectorV1(
        target_precision=0.95, minimum_calibration_examples=20, minimum_calibration_documents=10
    ).fit(rows)
    assert selector.calibrated is True
    decision = selector.decide(
        candidate_id="marker", support_documents=12,
        match_level="exact_marker", uniquely_top_ranked=True, evidence_linked=True,
    )
    assert decision.selected is True
    backoff = selector.decide(
        candidate_id="backoff", support_documents=12,
        match_level="predicate_relation_backoff", uniquely_top_ranked=True, evidence_linked=True,
    )
    assert backoff.selected is False
