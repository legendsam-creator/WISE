import pytest

from wise_n.document_meaning_v1 import compose_document
from wise_n.mrs_drs_v1 import build_drs, build_mrs
from wise_n.utterance_meaning_v1 import (
    EntityNode,
    EventFrame,
    MeaningEvidence,
    MeaningMention,
    PredicateNode,
    RoleAssignment,
    ScopeOperator,
    UtteranceMeaning,
)


def _evidence(identifier, text, kind, value, span=None):
    start, end = span if span is not None else (None, None)
    return MeaningEvidence(
        identifier, kind, value, "unit-test", confidence=None,
        start=start, end=end,
    )


def _mention(identifier, text, surface, kind="entity", *, entity_id=None,
             grounding_status="unresolved", evidence_ids=()):
    start = text.index(surface)
    return MeaningMention(
        identifier, surface, start, start + len(surface),
        mention_type=kind, entity_id=entity_id,
        grounding_status=grounding_status, evidence_ids=tuple(evidence_ids),
    )


def _scoped_sentence():
    text = "Every student might not leave."
    student_span = (text.index("student"), text.index("student") + len("student"))
    leave_span = (text.index("leave"), text.index("leave") + len("leave"))
    evidence = (
        _evidence("ev-student", text, "mention", "student", student_span),
        _evidence("ev-leave", text, "predicate", "leave", leave_span),
        _evidence("ev-role", text, "argument", "nsubj candidate", student_span),
        _evidence("ev-event", text, "event", "leave candidate", leave_span),
        _evidence("ev-not", text, "scope", "not", (text.index("not"), text.index("not") + 3)),
        _evidence("ev-might", text, "scope", "might", (text.index("might"), text.index("might") + 5)),
    )
    student = _mention(
        "m-student", text, "student", evidence_ids=("ev-student",)
    )
    leave = _mention(
        "m-leave", text, "leave", "predicate",
        grounding_status="not_required", evidence_ids=("ev-leave",),
    )
    predicate = PredicateNode(
        "p-leave", "leave", mention_id="m-leave",
        status="unresolved", evidence_ids=("ev-leave",),
    )
    event = EventFrame(
        "e-leave", "p-leave",
        (RoleAssignment(
            "m-student", "unresolved", "nsubj",
            evidence_ids=("ev-role",),
        ),),
        tense="unspecified", aspect="unspecified",
        polarity="negative", modality="possible",
        claim_status="hypothesized", status="candidate",
        evidence_ids=("ev-event",),
    )
    # The child operator deliberately appears before its parent in the tuple.
    operators = (
        ScopeOperator(
            "op-might", "modality", "might", "e-leave",
            scope_operator_id="op-not", evidence_ids=("ev-might",),
        ),
        ScopeOperator(
            "op-not", "negation", "not", "e-leave",
            evidence_ids=("ev-not",),
        ),
    )
    return UtteranceMeaning(
        "u-scoped", text, mentions=(student, leave),
        predicates=(predicate,), events=(event,),
        scope_operators=operators, evidence=evidence,
    )


def test_mrs_projection_preserves_event_arguments_and_scope_without_fabricating_hcons():
    meaning = _scoped_sentence()
    mrs = meaning.to_mrs()

    assert mrs.schema == "WISE.MRSProjection.v1"
    assert mrs.completeness == "partial"
    assert not mrs.executable
    assert mrs.handle_constraints == ()
    assert mrs.index_variable_id is not None

    event_ep = next(item for item in mrs.predications if item.predicate == "event:leave")
    participant = next(item for item in event_ep.arguments if item.role == "PARTICIPANT_1")
    assert participant.semantic_role == "unresolved"
    assert participant.grammatical_role == "nsubj"
    event_var = next(item for item in mrs.variables if item.variable_id == participant.value)
    assert event_var.sort == "x"

    scopes = {item.kind: item for item in mrs.scope_candidates}
    assert {"negation", "modality", "quantifier"} <= set(scopes)
    assert scopes["modality"].parent_scope_id == "op-not"
    modality_ep = next(item for item in mrs.predications if item.source_ids == ("op-might",))
    parent_argument = next(item for item in modality_ep.arguments if item.role == "PARENT_SCOPE")
    parent_variable = next(
        item for item in mrs.variables
        if item.variable_id == parent_argument.value
    )
    assert parent_variable.source_id == "op-not:label"
    assert parent_argument.value_type == "handle"
    event_handle = next(
        item for item in mrs.predications if item.source_ids == ("e-leave",)
    ).label
    negation_ep = next(item for item in mrs.predications if item.source_ids == ("op-not",))
    target_argument = next(item for item in negation_ep.arguments if item.role == "SCOPE_TARGET")
    assert target_argument.value == event_handle
    assert target_argument.value_type == "handle"
    assert scopes["quantifier"].value == "every"
    assert scopes["quantifier"].target_id == "m-student"
    assert scopes["quantifier"].source == "surface_adjacent_quantifier_candidate"
    assert any(
        item.kind == "surface_quantifier_scope_candidate"
        for item in mrs.evidence
    )
    assert all(item.status == "candidate" for item in mrs.scope_candidates)


def test_mrs_connective_composition_is_overt_and_candidate_only():
    text = "Ruth left because Ben called."
    left = _mention("m-left", text, "left", "predicate", grounding_status="not_required")
    right = _mention("m-called", text, "called", "predicate", grounding_status="not_required")
    meaning = UtteranceMeaning(
        "u-cause", text,
        mentions=(left, right),
        predicates=(
            PredicateNode("p-left", "leave", mention_id="m-left"),
            PredicateNode("p-call", "call", mention_id="m-called"),
        ),
        events=(
            EventFrame("e-left", "p-left", ()),
            EventFrame("e-call", "p-call", ()),
        ),
    )

    mrs = build_mrs(meaning)
    assert len(mrs.composition_links) == 1
    link = mrs.composition_links[0]
    assert link.relation == "cause"
    assert link.connective == "because"
    assert text[link.start:link.end] == "because"
    assert link.status == "candidate"
    assert mrs.handle_constraints == ()


def test_drs_persistent_memory_keeps_candidate_antecedents_as_distinct_referents():
    first_text = "Ruth arrived."
    ruth = _mention(
        "m-ruth", first_text, "Ruth", entity_id="entity-ruth",
        grounding_status="grounded",
    )
    first = UtteranceMeaning(
        "u1", first_text,
        mentions=(ruth,),
        entities=(EntityNode("entity-ruth", "Ruth"),),
    )
    second_text = "She waited."
    she = _mention("m-she", second_text, "She")
    second = UtteranceMeaning("u2", second_text, mentions=(she,))

    document = compose_document((first, second), document_id="drs-memory")
    drs = document.to_drs()
    assert drs.schema == "WISE.DRSProjection.v1"
    assert not drs.executable
    assert drs.identity_resolution_enabled is False

    main_box_u2 = next(
        item for item in drs.boxes
        if item.source_utterance_id == "u2" and item.kind == "main_utterance_candidate"
    )
    accessible = next(item for item in drs.accessibility if item.box_id == main_box_u2.box_id)
    ruth_ref = next(item for item in drs.referents if "m-ruth" in item.source_ids)
    she_ref = next(item for item in drs.referents if "m-she" in item.source_ids)
    assert ruth_ref.referent_id in accessible.accessible_referent_ids
    assert ruth_ref.variable_id != she_ref.variable_id

    link_condition = next(
        item for item in drs.conditions
        if item.kind == "discourse_reference_candidate"
        and "m-she" in item.source_ids and "m-ruth" in item.source_ids
    )
    assert len(link_condition.referent_ids) == 2
    assert set(link_condition.referent_ids) == {ruth_ref.referent_id, she_ref.referent_id}
    assert link_condition.status == "candidate"


def test_drs_does_not_export_referents_from_negated_or_modal_event_contexts():
    first = _scoped_sentence()
    second_text = "She waited."
    second = UtteranceMeaning(
        "u-after", second_text,
        mentions=(_mention("m-she", second_text, "She"),),
    )
    document = compose_document((first, second), document_id="drs-scope")
    drs = build_drs(document)

    student_ref = next(item for item in drs.referents if "m-student" in item.source_ids)
    main_box = next(
        item for item in drs.boxes
        if item.source_utterance_id == "u-after" and item.kind == "main_utterance_candidate"
    )
    accessible = next(item for item in drs.accessibility if item.box_id == main_box.box_id)
    assert student_ref.box_id != next(
        item.box_id for item in drs.boxes
        if item.source_utterance_id == "u-scoped" and item.kind == "main_utterance_candidate"
    )
    assert student_ref.referent_id not in accessible.accessible_referent_ids
    assert any(item.kind == "negation_scope_candidate" for item in drs.boxes)
    assert any(item.kind == "modality_scope_candidate" for item in drs.boxes)


def test_drs_keeps_quoted_mentions_inside_reported_speech_context():
    first_text = 'Ruth said, "Milo left."'
    ruth = _mention("m-ruth", first_text, "Ruth")
    milo = _mention("m-milo", first_text, "Milo")
    said = _mention(
        "m-said", first_text, "said", "predicate",
        grounding_status="not_required",
    )
    left = _mention(
        "m-left", first_text, "left", "predicate",
        grounding_status="not_required",
    )
    first = UtteranceMeaning(
        "u-quote", first_text,
        mentions=(ruth, milo, said, left),
        predicates=(
            PredicateNode("p-say", "say", mention_id="m-said"),
            PredicateNode("p-leave", "leave", mention_id="m-left"),
        ),
        events=(
            EventFrame("e-say", "p-say", ()),
            EventFrame("e-leave", "p-leave", ()),
        ),
    )
    second_text = "He stayed."
    second = UtteranceMeaning(
        "u-later", second_text,
        mentions=(_mention("m-he", second_text, "He"),),
    )
    drs = compose_document((first, second), document_id="drs-quote").to_drs()

    milo_ref = next(item for item in drs.referents if "m-milo" in item.source_ids)
    assert next(item for item in drs.boxes if item.box_id == milo_ref.box_id).kind == (
        "reported_speech_scope_candidate"
    )
    later_box = next(
        item for item in drs.boxes
        if item.source_utterance_id == "u-later" and item.kind == "main_utterance_candidate"
    )
    later_access = next(item for item in drs.accessibility if item.box_id == later_box.box_id)
    assert milo_ref.referent_id not in later_access.accessible_referent_ids


def test_projection_serialization_contains_source_and_evidence_provenance():
    mrs = _scoped_sentence().to_mrs()
    payload = mrs.to_dict()
    assert payload["schema"] == "WISE.MRSProjection.v1"
    assert payload["utterance_id"] == "u-scoped"
    assert payload["predications"]
    assert all("evidence_ids" in item for item in payload["predications"])



def test_drs_scope_nesting_is_independent_of_operator_tuple_order():
    from dataclasses import replace

    meaning = _scoped_sentence()
    reversed_meaning = replace(
        meaning, scope_operators=tuple(reversed(meaning.scope_operators))
    )
    first = compose_document(
        (meaning, _utterance_after_scope()), document_id="scope-order-a"
    ).to_drs()
    second = compose_document(
        (reversed_meaning, _utterance_after_scope()), document_id="scope-order-b"
    ).to_drs()

    for drs in (first, second):
        by_source = {box.source_id: box for box in drs.boxes}
        parent_box = by_source["op-not"]
        child_box = by_source["op-might"]
        assert child_box.parent_box_id == parent_box.box_id
        event_condition = next(
            item for item in drs.conditions
            if item.kind == "event_candidate" and "e-leave" in item.source_ids
        )
        assert event_condition.box_id == child_box.box_id
        student_ref = next(
            item for item in drs.referents if "m-student" in item.source_ids
        )
        assert student_ref.box_id == child_box.box_id
        later_box = next(
            item for item in drs.boxes
            if item.source_utterance_id == "u-after" and item.kind == "main_utterance_candidate"
        )
        later_access = next(
            item for item in drs.accessibility if item.box_id == later_box.box_id
        )
        assert student_ref.referent_id not in later_access.accessible_referent_ids


def _utterance_after_scope():
    text = "She waited."
    return UtteranceMeaning(
        "u-after", text, mentions=(_mention("m-she", text, "She"),)
    )


def test_drs_places_explicit_scope_under_reported_speech_context():
    text = 'Ruth said, "Milo might leave."'
    ruth = _mention("m-ruth", text, "Ruth")
    milo = _mention("m-milo", text, "Milo")
    said = _mention(
        "m-said", text, "said", "predicate", grounding_status="not_required"
    )
    leave = _mention(
        "m-leave", text, "leave", "predicate", grounding_status="not_required"
    )
    evidence = (
        _evidence("ev-milo", text, "mention", "Milo", (text.index("Milo"), text.index("Milo") + 4)),
        _evidence("ev-leave-quote", text, "predicate", "leave", (text.index("leave"), text.index("leave") + 5)),
        _evidence("ev-might-quote", text, "scope", "might", (text.index("might"), text.index("might") + 5)),
    )
    meaning = UtteranceMeaning(
        "u-quote-scope", text, mentions=(ruth, milo, said, leave),
        predicates=(
            PredicateNode("p-say", "say", mention_id="m-said"),
            PredicateNode("p-leave", "leave", mention_id="m-leave"),
        ),
        events=(
            EventFrame("e-say", "p-say", ()),
            EventFrame("e-leave", "p-leave", ()),
        ),
        scope_operators=(
            ScopeOperator(
                "op-might-quote", "modality", "might", "e-leave",
                evidence_ids=("ev-might-quote",),
            ),
        ),
        evidence=evidence,
    )
    drs = compose_document((meaning,), document_id="drs-quote-scope").to_drs()
    quote_box = next(
        item for item in drs.boxes if item.kind == "reported_speech_scope_candidate"
    )
    scope_box = next(
        item for item in drs.boxes if item.source_id == "op-might-quote"
    )
    assert scope_box.parent_box_id == quote_box.box_id
    milo_ref = next(item for item in drs.referents if "m-milo" in item.source_ids)
    event_ref = next(item for item in drs.referents if "e-leave" in item.source_ids)
    assert milo_ref.box_id == quote_box.box_id
    assert event_ref.box_id == scope_box.box_id



def test_drs_preserves_paragraph_contexts_and_prior_candidate_memory():
    first_text = "Ruth arrived."
    ruth = _mention(
        "m-ruth-paragraph", first_text, "Ruth",
        entity_id="entity-ruth-paragraph", grounding_status="grounded",
    )
    first = UtteranceMeaning(
        "u-paragraph-1", first_text,
        mentions=(ruth,),
        entities=(EntityNode("entity-ruth-paragraph", "Ruth"),),
    )
    second_text = "She waited."
    second = UtteranceMeaning(
        "u-paragraph-2", second_text,
        mentions=(_mention("m-she-paragraph", second_text, "She"),),
    )
    document = compose_document(
        (first, second), paragraph_breaks=(1,), document_id="drs-paragraphs"
    )
    drs = document.to_drs()

    paragraph_boxes = [item for item in drs.boxes if item.kind == "paragraph_context"]
    assert len(paragraph_boxes) == 2
    main_boxes = {
        item.source_utterance_id: item
        for item in drs.boxes if item.kind == "main_utterance_candidate"
    }
    assert main_boxes["u-paragraph-1"].parent_box_id != main_boxes["u-paragraph-2"].parent_box_id
    ruth_ref = next(item for item in drs.referents if "m-ruth-paragraph" in item.source_ids)
    second_access = next(
        item for item in drs.accessibility
        if item.box_id == main_boxes["u-paragraph-2"].box_id
    )
    assert ruth_ref.referent_id in second_access.accessible_referent_ids
    assert {item.box_id for item in drs.accessibility} == {
        item.box_id for item in drs.boxes
    }


def test_mrs_clausal_participant_uses_embedded_event_variable():
    text = "Maya said Ben left."
    mentions = (
        _mention("m-maya", text, "Maya"),
        _mention("m-said", text, "said", "predicate", grounding_status="not_required"),
        _mention("m-ben", text, "Ben"),
        _mention("m-left", text, "left", "predicate", grounding_status="not_required"),
    )
    meaning = UtteranceMeaning(
        "u-clausal", text,
        mentions=mentions,
        predicates=(
            PredicateNode("p-say", "say", mention_id="m-said"),
            PredicateNode("p-leave", "leave", mention_id="m-left"),
        ),
        events=(
            EventFrame(
                "e-say", "p-say",
                (RoleAssignment("m-left", "content", "ccomp"),),
            ),
            EventFrame("e-leave", "p-leave", ()),
        ),
    )
    mrs = build_mrs(meaning)
    outer_event = next(item for item in mrs.predications if item.predicate == "event:say")
    participant = next(item for item in outer_event.arguments if item.role == "PARTICIPANT_1")
    embedded_event_variable = next(
        item for item in mrs.variables if item.source_id == "e-leave"
    )
    assert participant.value == embedded_event_variable.variable_id
