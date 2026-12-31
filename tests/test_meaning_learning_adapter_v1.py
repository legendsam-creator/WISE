from __future__ import annotations

from wise_n.meaning_learning_adapter_v1 import experiences_from_utterance_meaning
from wise_n.utterance_meaning_v1 import (
    EntityNode, EventFrame, MeaningEvidence, MeaningMention,
    PredicateNode, RoleAssignment, UtteranceMeaning,
)


TRUSTED = "masc_gold_propbank_fixture"


def make_meaning(
    *, evidence_source: str = TRUSTED, event_status: str = "selected",
    claim_status: str = "asserted",
) -> UtteranceMeaning:
    text = "Ruth gave Ben the book."
    evidence = tuple(MeaningEvidence(
        evidence_id=evidence_id,
        kind=kind,
        value=value,
        source=evidence_source,
        confidence=0.98,
        start=start,
        end=end,
        source_ref=f"fixture/{evidence_id}",
    ) for evidence_id, kind, value, start, end in (
        ("ev-ruth", "entity_annotation", "Ruth", 0, 4),
        ("ev-ben", "entity_annotation", "Ben", 10, 13),
        ("ev-book", "entity_annotation", "book", 18, 22),
        ("ev-predicate", "predicate_annotation", "gave", 5, 9),
        ("ev-role-ruth", "semantic_role", "giver", 0, 4),
        ("ev-role-ben", "semantic_role", "recipient", 10, 13),
        ("ev-role-book", "semantic_role", "theme", 18, 22),
    ))
    entities = (
        EntityNode("entity-ruth", "Ruth", ("person",), ("ev-ruth",)),
        EntityNode("entity-ben", "Ben", ("person",), ("ev-ben",)),
        EntityNode("entity-book", "book", ("physical_object",), ("ev-book",)),
    )
    mentions = (
        MeaningMention(
            "mention-ruth", "Ruth", 0, 4, entity_id="entity-ruth",
            grounding_status="grounded", evidence_ids=("ev-ruth",),
        ),
        MeaningMention(
            "mention-gave", "gave", 5, 9, mention_type="predicate",
            grounding_status="not_required", evidence_ids=("ev-predicate",),
        ),
        MeaningMention(
            "mention-ben", "Ben", 10, 13, entity_id="entity-ben",
            grounding_status="grounded", evidence_ids=("ev-ben",),
        ),
        MeaningMention(
            "mention-book", "book", 18, 22, entity_id="entity-book",
            grounding_status="grounded", evidence_ids=("ev-book",),
        ),
    )
    predicate = PredicateNode(
        predicate_id="predicate-give", lemma="give", mention_id="mention-gave",
        status="unresolved", evidence_ids=("ev-predicate",),
    )
    event = EventFrame(
        event_id="event-give", predicate_id="predicate-give",
        participants=(
            RoleAssignment(
                "mention-ruth", "giver", "nsubj", 0.98, ("ev-role-ruth",),
            ),
            RoleAssignment(
                "mention-ben", "recipient", "iobj", 0.98, ("ev-role-ben",),
            ),
            RoleAssignment(
                "mention-book", "theme", "obj", 0.98, ("ev-role-book",),
            ),
        ),
        tense="past", polarity="positive", modality="asserted",
        claim_status=claim_status, status=event_status, confidence=0.98,
        evidence_ids=("ev-predicate",),
    )
    return UtteranceMeaning(
        utterance_id="utterance-ruth-gave", text=text,
        mentions=mentions, entities=entities, predicates=(predicate,),
        events=(event,), evidence=evidence,
    )


def test_only_selected_asserted_meaning_with_trusted_evidence_becomes_training():
    meaning = make_meaning()
    experiences = experiences_from_utterance_meaning(
        meaning,
        source="MASC",
        source_ref="document-1/sentence-1",
        document_id="document-1",
        split="train",
        trusted_evidence_sources={TRUSTED},
        roleset_by_predicate={"predicate-give": "give.01"},
        participant_upos_by_mention_id={
            "mention-ruth": "PROPN",
            "mention-ben": "PROPN",
            "mention-book": "NOUN",
        },
    )
    assert len(experiences) == 3
    assert {item.target["role"] for item in experiences} == {
        "giver", "recipient", "theme",
    }
    assert {item.target["roleset"] for item in experiences} == {"give.01"}
    assert all(item.split == "train" for item in experiences)
    assert all(item.evidence for item in experiences)
    assert {
        item.inputs["participant_upos"] for item in experiences
    } == {"PROPN", "NOUN"}


def test_untrusted_dependency_hypotheses_never_become_gold_learning_labels():
    meaning = make_meaning(evidence_source="wise_v18_dependency_hypothesis")
    result = experiences_from_utterance_meaning(
        meaning,
        source="MASC",
        source_ref="document-2/sentence-1",
        document_id="document-2",
        split="train",
        trusted_evidence_sources={TRUSTED},
        roleset_by_predicate={"predicate-give": "give.01"},
    )
    assert result == ()


def test_candidate_or_hypothetical_events_are_not_trained_as_facts():
    for meaning in (
        make_meaning(event_status="candidate", claim_status="asserted"),
        make_meaning(event_status="selected", claim_status="hypothesized"),
    ):
        result = experiences_from_utterance_meaning(
            meaning,
            source="MASC",
            source_ref="document-3/sentence-1",
            document_id="document-3",
            split="train",
            trusted_evidence_sources={TRUSTED},
            roleset_by_predicate={"predicate-give": "give.01"},
        )
        assert result == ()


def test_wordnet_sense_is_not_guessed_as_a_propbank_roleset():
    result = experiences_from_utterance_meaning(
        make_meaning(),
        source="MASC",
        source_ref="document-4/sentence-1",
        document_id="document-4",
        split="train",
        trusted_evidence_sources={TRUSTED},
        roleset_by_predicate={},
    )
    assert result == ()


def test_unknown_participant_pos_is_preserved_as_unknown_not_guessed():
    result = experiences_from_utterance_meaning(
        make_meaning(),
        source="MASC",
        source_ref="document-5/sentence-1",
        document_id="document-5",
        split="dev",
        trusted_evidence_sources={TRUSTED},
        roleset_by_predicate={"predicate-give": "give.01"},
    )
    assert result
    assert {item.inputs["participant_upos"] for item in result} == {"X"}
