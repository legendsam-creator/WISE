from dataclasses import replace

import pytest

from wise_n.shared_semantic_system_v1 import SharedSemanticSystemV1
from wise_n.utterance_meaning_v1 import (
    EventFrame,
    InterpretationGroup,
    RoleAssignment,
    UtteranceMeaning,
)


def _meaning():
    text = "Ruth gave Ben the book."
    return UtteranceMeaning(
        utterance_id="u1",
        text=text,
        mentions=(),
        predicates=(),
        events=(),
    )


def test_reasoner_abstains_when_no_event_candidate_exists():
    meaning = _meaning()
    result = SharedSemanticSystemV1.reason(meaning)
    assert result.status == "no_event_candidate"
    assert result.executable is False


def test_reasoner_preserves_competing_event_readings():
    base = _meaning()
    # A minimal valid ambiguous graph with two alternatives for one predicate.
    from wise_n.utterance_meaning_v1 import (
        MeaningEvidence, MeaningMention, PredicateNode, MeaningCandidate,
    )
    evidence = (
        MeaningEvidence("ev-p", "predicate", "gave", "unit", 1.0, 5, 9),
        MeaningEvidence("ev-a", "role", "Ruth as agent", "unit", 0.8, 0, 4),
        MeaningEvidence("ev-b", "role", "Ben as agent", "unit", 0.8, 10, 13),
    )
    mentions = (
        MeaningMention("m-p", "gave", 5, 9, mention_type="predicate",
                       grounding_status="not_required", evidence_ids=("ev-p",)),
        MeaningMention("m-r", "Ruth", 0, 4),
        MeaningMention("m-b", "Ben", 10, 13),
    )
    predicate = PredicateNode("p", "give", "m-p", status="unresolved")
    first = EventFrame("e1", "p", (RoleAssignment("m-r", "agent", evidence_ids=("ev-a",)),))
    second = EventFrame("e2", "p", (RoleAssignment("m-b", "agent", evidence_ids=("ev-b",)),))
    meaning = UtteranceMeaning(
        utterance_id="u-ambiguous", text=base.text, mentions=mentions,
        predicates=(predicate,), events=(first, second),
        interpretation_groups=(InterpretationGroup(
            "g", "p", ("e1", "e2"), status="ambiguous"
        ),),
        evidence=evidence,
    )
    assessment = SharedSemanticSystemV1.reason(meaning)
    assert assessment.status == "ambiguous"
    assert assessment.alternative_readings == (("e1", "e2"),)
    assert all(item.status == "ambiguous_reading" for item in assessment.findings)


def test_reasoner_does_not_promote_grammatical_roles_to_semantic_roles():
    from wise_n.utterance_meaning_v1 import (
        MeaningEvidence, MeaningMention, PredicateNode,
    )
    text = "Ruth gave Ben the book."
    evidence = (
        MeaningEvidence("ev-p", "predicate", "gave", "unit", 1.0, 5, 9),
        MeaningEvidence("ev-r", "attachment", "nsubj", "unit", 0.9, 0, 4),
    )
    mentions = (
        MeaningMention("m-p", "gave", 5, 9, mention_type="predicate",
                       grounding_status="not_required", evidence_ids=("ev-p",)),
        MeaningMention("m-r", "Ruth", 0, 4),
    )
    meaning = UtteranceMeaning(
        "u-role", text, mentions=mentions,
        predicates=(PredicateNode("p", "give", "m-p", status="unresolved"),),
        events=(EventFrame(
            "e", "p", (RoleAssignment("m-r", "unresolved", "nsubj",
                                       0.99, ("ev-r",)),)
        ),),
        evidence=evidence,
    )
    assessment = SharedSemanticSystemV1.reason(meaning)
    assert assessment.status == "insufficient_evidence"
    assert assessment.findings[0].status == "candidate_only"
    assert assessment.findings[0].unresolved_participants == ("Ruth",)


def test_reasoner_rejects_non_meaning_input():
    with pytest.raises(TypeError, match="UtteranceMeaning"):
        SharedSemanticSystemV1.reason({"text": "hello"})
