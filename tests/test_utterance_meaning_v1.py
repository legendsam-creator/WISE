from dataclasses import replace

import pytest

from wise_n.utterance_meaning_v1 import (
    DiscourseLink,
    EntityNode,
    EventFrame,
    InterpretationGroup,
    MeaningCandidate,
    MeaningEvidence,
    MeaningMention,
    PredicateNode,
    RoleAssignment,
    ScopeOperator,
    SemanticRelation,
    UTTERANCE_MEANING_SCHEMA,
    UnresolvedSpan,
    UtteranceMeaning,
)


def _example():
    text = "Ruth gave Ben the book."
    ruth = EntityNode("entity-ruth", "Ruth", ("person",), ("ev-ruth",))
    ben = EntityNode("entity-ben", "Ben", ("person",), ("ev-ben",))
    book = EntityNode("entity-book", "book", ("physical_object",), ("ev-book",))
    spans = {
        "ruth": (0, 4),
        "gave": (5, 9),
        "ben": (10, 13),
        "book": (18, 22),
    }
    mentions = (
        MeaningMention(
            "mention-ruth", "Ruth", *spans["ruth"],
            entity_id="entity-ruth", grounding_status="grounded",
            evidence_ids=("ev-ruth",),
        ),
        MeaningMention(
            "mention-gave", "gave", *spans["gave"],
            mention_type="predicate", grounding_status="not_required",
            evidence_ids=("ev-predicate",),
        ),
        MeaningMention(
            "mention-ben", "Ben", *spans["ben"],
            entity_id="entity-ben", grounding_status="grounded",
            evidence_ids=("ev-ben",),
        ),
        MeaningMention(
            "mention-book", "book", *spans["book"],
            entity_id="entity-book", grounding_status="grounded",
            evidence_ids=("ev-book",),
        ),
    )
    predicate = PredicateNode(
        predicate_id="predicate-give",
        lemma="give",
        mention_id="mention-gave",
        sense_candidates=(
            MeaningCandidate(
                "give-01", "transfer possession", "wordnet_sense", "oewn",
                0.91, ("ev-sense-give",),
            ),
        ),
        selected_sense_id="give-01",
        status="resolved",
        evidence_ids=("ev-predicate",),
    )
    event = EventFrame(
        event_id="event-give",
        predicate_id="predicate-give",
        participants=(
            RoleAssignment(
                "mention-ruth", "giver", "nsubj", 0.98, ("ev-role-ruth",)
            ),
            RoleAssignment(
                "mention-ben", "recipient", "iobj", 0.96, ("ev-role-ben",)
            ),
            RoleAssignment(
                "mention-book", "theme", "obj", 0.97, ("ev-role-book",)
            ),
        ),
        tense="past",
        aspect="simple",
        polarity="positive",
        modality="asserted",
        claim_status="asserted",
        status="selected",
        confidence=0.95,
        evidence_ids=("ev-predicate",),
    )
    evidence = tuple(
        MeaningEvidence(
            evidence_id=key,
            kind="annotated_span" if not key.startswith("ev-role") else "semantic_role",
            value=value,
            source="unit_test_fixture",
            confidence=0.95,
            start=start,
            end=end,
        )
        for key, value, start, end in (
            ("ev-ruth", "Ruth", 0, 4),
            ("ev-predicate", "gave", 5, 9),
            ("ev-sense-give", "give.01 lexical sense", 5, 9),
            ("ev-ben", "Ben", 10, 13),
            ("ev-book", "book", 18, 22),
            ("ev-role-ruth", "giver", 0, 4),
            ("ev-role-ben", "recipient", 10, 13),
            ("ev-role-book", "theme", 18, 22),
        )
    )
    return UtteranceMeaning(
        utterance_id="utterance-1",
        text=text,
        mentions=mentions,
        entities=(ruth, ben, book),
        predicates=(predicate,),
        events=(event,),
        interpretation_groups=(
            InterpretationGroup(
                "choice-give", "predicate-give", ("event-give",),
                status="selected", selected_event_id="event-give",
                confidence=0.95,
            ),
        ),
        evidence=evidence,
    )


def test_meaning_graph_models_predicate_participant_roles_and_scope():
    meaning = _example()
    assert meaning.schema == UTTERANCE_MEANING_SCHEMA
    event = meaning.events[0]
    assert event.tense == "past"
    assert event.polarity == "positive"
    assert event.claim_status == "asserted"
    assert {
        (item.semantic_role, item.mention_id) for item in event.participants
    } == {
        ("giver", "mention-ruth"),
        ("recipient", "mention-ben"),
        ("theme", "mention-book"),
    }
    assert meaning.executable is False


def test_meaning_graph_json_round_trip_preserves_structure():
    meaning = _example()
    restored = UtteranceMeaning.from_dict(meaning.to_dict())
    assert restored == meaning
    assert isinstance(restored.to_dict()["events"][0]["participants"], list)


def test_meaning_graph_accepts_multiple_competing_views_for_one_predicate():
    base = _example()
    first = replace(base.events[0], event_id="event-view-1", status="candidate")
    second = replace(
        base.events[0],
        event_id="event-view-2",
        status="candidate",
        participants=(
            RoleAssignment("mention-ben", "agent", "nsubj", 0.55, ("ev-role-ben",)),
            RoleAssignment("mention-ruth", "theme", "obj", 0.55, ("ev-role-ruth",)),
        ),
    )
    meaning = replace(
        base,
        events=(first, second),
        interpretation_groups=(
            InterpretationGroup(
                "choice-give", "predicate-give",
                ("event-view-1", "event-view-2"), status="ambiguous",
            ),
        ),
    )
    assert len(meaning.events) == 2
    assert meaning.interpretation_groups[0].status == "ambiguous"
    assert meaning.interpretation_groups[0].selected_event_id is None


def test_meaning_graph_rejects_alternatives_from_different_predicates():
    base = _example()
    other_predicate = PredicateNode("predicate-open", "open", status="unresolved")
    other_event = EventFrame(
        "event-open", "predicate-open", (),
    )
    with pytest.raises(ValueError, match="same predicate"):
        replace(
            base,
            predicates=base.predicates + (other_predicate,),
            events=base.events + (other_event,),
            interpretation_groups=(
                InterpretationGroup(
                    "choice-bad", "predicate-give",
                    ("event-give", "event-open"), status="ambiguous",
                ),
            ),
        )


def test_meaning_graph_rejects_dangling_participant_mentions():
    base = _example()
    broken = replace(
        base.events[0],
        participants=(RoleAssignment("missing-mention", "agent"),),
    )
    with pytest.raises(ValueError, match="missing participant"):
        replace(base, events=(broken,))


def test_meaning_graph_rejects_dangling_predicate_mentions():
    base = _example()
    broken = replace(base.predicates[0], mention_id="missing-mention")
    with pytest.raises(ValueError, match="missing mention"):
        replace(base, predicates=(broken,))


def test_meaning_graph_rejects_wrong_mention_surface_offsets():
    base = _example()
    broken = replace(base.mentions[0], start=1, end=5)
    with pytest.raises(ValueError, match="surface does not match"):
        replace(base, mentions=(broken,) + base.mentions[1:])


def test_meaning_graph_rejects_spans_beyond_utterance():
    base = _example()
    broken = replace(base.mentions[0], start=0, end=len(base.text) + 1)
    with pytest.raises(ValueError, match="start <= end"):
        replace(base, mentions=(broken,) + base.mentions[1:])


def test_meaning_graph_rejects_unknown_polarity_and_invalid_confidence():
    base = _example()
    with pytest.raises(ValueError, match="polarity"):
        replace(base, events=(replace(base.events[0], polarity="maybe"),))
    with pytest.raises(ValueError, match="confidence"):
        replace(base, events=(replace(base.events[0], confidence=1.1),))
    with pytest.raises(ValueError, match="claim_status"):
        replace(base, events=(replace(base.events[0], claim_status="guessed"),))


def test_meaning_graph_rejects_a_resolved_predicate_without_a_selected_sense():
    base = _example()
    with pytest.raises(ValueError, match="resolved predicates"):
        broken = replace(base.predicates[0], selected_sense_id=None)
        replace(base, predicates=(broken,))


def test_meaning_graph_rejects_ambiguous_mention_with_one_candidate():
    candidate = MeaningCandidate("person-1", "person", "entity_type", "test", 0.7)
    with pytest.raises(ValueError, match="at least two candidates"):
        MeaningMention(
            "m", "someone", 0, 4,
            grounding_status="ambiguous", candidates=(candidate,),
        )


def test_meaning_graph_rejects_unresolved_mention_with_entity_identity():
    with pytest.raises(ValueError, match="cannot assert"):
        MeaningMention(
            "m", "Ruth", 0, 4, entity_id="entity-ruth",
            grounding_status="unresolved",
        )


def test_meaning_graph_tracks_negation_modality_and_quantifier_scope():
    base = _example()
    event = replace(
        base.events[0],
        polarity="negative",
        modality="possible",
    )
    operators = (
        ScopeOperator("scope-not", "negation", "not", "event-give"),
        ScopeOperator(
            "scope-every", "quantifier", "every", "mention-ruth",
            scope_operator_id="scope-not",
        ),
    )
    meaning = replace(base, events=(event,), scope_operators=operators)
    assert meaning.events[0].polarity == "negative"
    assert meaning.events[0].modality == "possible"
    assert meaning.scope_operators[1].scope_operator_id == "scope-not"


def test_meaning_graph_rejects_scope_operator_cycles():
    base = _example()
    operators = (
        ScopeOperator("scope-a", "condition", "if", "event-give", "scope-b"),
        ScopeOperator("scope-b", "modality", "might", "event-give", "scope-a"),
    )
    with pytest.raises(ValueError, match="cycle"):
        replace(base, scope_operators=operators)


def test_meaning_graph_supports_cross_sentence_coreference_links():
    text = "Asha placed a cup on the table. She moved it."
    a, cup, she, it = (
        ("Asha", 0, 4), ("cup", 14, 17), ("She", 32, 35), ("it", 42, 44)
    )
    entities = (
        EntityNode("entity-asha", "Asha", ("person",)),
        EntityNode("entity-cup", "cup", ("physical_object",)),
    )
    mentions = (
        MeaningMention("m-asha", a[0], a[1], a[2], entity_id="entity-asha", grounding_status="grounded"),
        MeaningMention("m-cup", cup[0], cup[1], cup[2], entity_id="entity-cup", grounding_status="grounded"),
        MeaningMention("m-she", she[0], she[1], she[2], entity_id="entity-asha", grounding_status="grounded"),
        MeaningMention("m-it", it[0], it[1], it[2], entity_id="entity-cup", grounding_status="grounded"),
    )
    meaning = UtteranceMeaning(
        "discourse-1", text, mentions=mentions, entities=entities,
        discourse_links=(
            DiscourseLink("coref-she", "m-she", "m-asha", "coreference", 0.9),
            DiscourseLink("coref-it", "m-it", "m-cup", "coreference", 0.9),
        ),
    )
    assert len(meaning.discourse_links) == 2


def test_meaning_graph_preserves_unresolved_text_instead_of_guessing():
    text = "The visitor moved it."
    start = text.index("it")
    meaning = UtteranceMeaning(
        "unresolved-1", text,
        unresolved=(
            UnresolvedSpan("unknown-it", "it", start, start + 2, "multiple_possible_referents"),
        ),
    )
    assert meaning.unresolved[0].reason == "multiple_possible_referents"


def test_meaning_graph_rejects_dangling_relation_and_discourse_references():
    base = _example()
    with pytest.raises(ValueError, match="unresolved endpoint"):
        replace(
            base,
            relations=(SemanticRelation("r", "missing", "causes", "event-give"),),
        )
    with pytest.raises(ValueError, match="unresolved mention"):
        replace(
            base,
            discourse_links=(DiscourseLink("d", "missing", "mention-ruth"),),
        )


def test_meaning_graph_rejects_missing_evidence_references():
    base = _example()
    broken = replace(base.events[0], evidence_ids=("missing-evidence",))
    with pytest.raises(ValueError, match="missing evidence"):
        replace(base, events=(broken,))


def test_meaning_graph_rejects_dangling_candidate_evidence_references():
    base = _example()
    candidate = base.predicates[0].sense_candidates[0]
    broken_candidate = replace(candidate, evidence_ids=("missing-sense-evidence",))
    broken_predicate = replace(
        base.predicates[0], sense_candidates=(broken_candidate,)
    )
    with pytest.raises(ValueError, match="missing evidence"):
        replace(base, predicates=(broken_predicate,))


def test_candidate_specific_evidence_survives_json_round_trip():
    meaning = _example()
    candidate = meaning.predicates[0].sense_candidates[0]
    assert candidate.evidence_ids == ("ev-sense-give",)
    restored = UtteranceMeaning.from_dict(meaning.to_dict())
    assert restored.predicates[0].sense_candidates[0].evidence_ids == (
        "ev-sense-give",
    )
