from wise_n.document_meaning_v1 import compose_document
from wise_n.shared_semantic_system_v1 import SharedSemanticSystemV1
from wise_n.passage_question_reasoner_v1 import PassageQuestionReasonerV1
from wise_n.utterance_meaning_v1 import (
    EventFrame, MeaningCandidate, MeaningEvidence, MeaningMention, PredicateNode,
    RoleAssignment, UtteranceMeaning,
)


def _passage():
    text = "Maya delivered the parcel to Omar."
    evidence = (
        MeaningEvidence("ev-p", "predicate", "delivered", "gold-fixture", 1.0, 5, 14),
        MeaningEvidence("ev-m", "participant", "Maya", "gold-fixture", 1.0, 0, 4),
        MeaningEvidence("ev-o", "participant", "Omar", "gold-fixture", 1.0, 29, 33),
        MeaningEvidence("ev-event", "event", "Maya delivered parcel to Omar", "gold-fixture", 1.0, 0, len(text)),
    )
    mentions = (
        MeaningMention("m-p", "delivered", 5, 14, mention_type="predicate",
                       grounding_status="not_required", evidence_ids=("ev-p",)),
        MeaningMention("m-maya", "Maya", 0, 4, evidence_ids=("ev-m",)),
        MeaningMention("m-omar", "Omar", 29, 33, evidence_ids=("ev-o",)),
    )
    sense = MeaningCandidate("sense-deliver", "deliver.verb", "lexical_sense", "fixture")
    predicate = PredicateNode(
        "p", "deliver", "m-p", sense_candidates=(sense,),
        selected_sense_id="sense-deliver", status="resolved",
        evidence_ids=("ev-p",),
    )
    event = EventFrame(
        "e", "p",
        (
            RoleAssignment("m-maya", "agent", "nsubj", 0.99, ("ev-m",)),
            RoleAssignment("m-omar", "recipient", "obl", 0.98, ("ev-o",)),
        ),
        tense="past", polarity="positive", modality="asserted",
        claim_status="asserted", status="selected",
        evidence_ids=("ev-event",),
    )
    meaning = UtteranceMeaning(
        "u0", text, mentions=mentions, predicates=(predicate,),
        events=(event,), evidence=evidence,
    )
    return compose_document((meaning,), document_id="fixture", candidate_ranker=False)


def test_passage_question_answers_with_exact_source_span():
    result = PassageQuestionReasonerV1().answer(_passage(), "Who delivered the parcel?")
    assert result.status == "answered"
    assert result.answer == "Maya"
    assert result.source_quote == "Maya"
    assert result.source_span == (0, 4)
    assert set(result.evidence_ids) >= {"ev-m", "ev-event"}


def test_passage_question_resolves_recipient_from_question_context():
    result = PassageQuestionReasonerV1().answer(
        _passage(), "Who did Maya deliver the parcel to?"
    )
    assert result.status == "answered"
    assert result.answer == "Omar"


def test_passage_question_abstains_for_why_without_causal_evidence():
    result = PassageQuestionReasonerV1().answer(
        _passage(), "Why did Maya deliver the parcel?"
    )
    assert result.status == "unsupported_inference"
    assert result.answer is None


def test_passage_question_abstains_on_unresolved_cross_sentence_pronoun():
    result = PassageQuestionReasonerV1().answer(
        _passage(), "Who did he deliver the parcel to?"
    )
    assert result.status == "unresolved_reference"
    assert result.answer is None


def test_passage_question_abstains_when_event_is_not_selected():
    document = _passage()
    from dataclasses import replace
    utterance = document.utterances[0]
    event = replace(utterance.events[0], status="candidate")
    meaning = replace(utterance, events=(event,))
    document = compose_document((meaning,), document_id="candidate", candidate_ranker=False)
    result = PassageQuestionReasonerV1().answer(document, "Who delivered the parcel?")
    assert result.status == "insufficient_passage_evidence"
    assert result.answer is None


def test_shared_semantic_assessment_remains_non_executable():
    assert SharedSemanticSystemV1.schema == "WISE.SharedSemanticSystem.v1"



def test_passage_answer_uses_original_source_offsets_with_whitespace_gaps():
    source = "  Maya delivered the parcel to Omar.   "
    base = _passage()
    utterance = base.utterances[0]
    document = compose_document(
        (utterance,), document_id="source-span-answer", candidate_ranker=False,
        source_text=source, utterance_spans=((2, 2 + len(utterance.text)),),
    )
    result = PassageQuestionReasonerV1().answer(document, "Who delivered the parcel?")
    assert result.status == "answered"
    assert result.source_span == (2, 6)
    assert result.source_quote == "Maya"
    assert source[slice(*result.source_span)] == "Maya"
