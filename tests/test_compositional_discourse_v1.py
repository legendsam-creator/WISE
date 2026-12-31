from __future__ import annotations

import re

from wise_n.compositional_discourse_v1 import compose_document
from wise_n.linguistic_transfer_v17 import TransferToken
from wise_n.utterance_meaning_v1 import (
    EntityNode,
    EventFrame,
    MeaningMention,
    PredicateNode,
    RoleAssignment,
    UtteranceMeaning,
)


def _tokens(text: str):
    verbs = {
        "know", "knows", "left", "leave", "rained", "rains", "stay", "stays",
        "asked", "ask", "said", "say", "arrived", "arrive", "continued",
        "continue", "passed", "pass", "met", "meet", "close", "help",
        "approved", "approve", "proceed", "proceeds", "spoke", "speak",
        "want", "wants", "retain", "leave", "work", "fail", "failed",
        "repair", "repaired", "call", "called", "ask", "asked", "wonder",
        "include", "included", "discuss", "laugh", "laughed", "run", "ran",
        "read", "bought", "buy", "underlie", "reduce", "built", "build",
        "suggest", "improve", "acquire",
    }
    auxiliaries = {"can", "could", "will", "would", "did", "do", "does", "is", "are", "was"}
    subordinators = {"that", "if", "because", "although", "when", "while", "whether", "since", "before", "after", "until"}
    coordinators = {"and", "but", "or"}
    rows = []
    for index, match in enumerate(re.finditer(r"[A-Za-z]+|[^\w\s]", text)):
        word = match.group(0)
        low = word.casefold()
        upos = (
            "PUNCT" if not word.isalnum()
            else "AUX" if low in auxiliaries
            else "VERB" if low in verbs or low.endswith(("ed", "ing"))
            else "SCONJ" if low in subordinators
            else "CCONJ" if low in coordinators
            else "ADP" if low in {"to", "as", "in"}
            else "DET" if low in {"a", "an", "the"}
            else "PRON" if low in {"he", "she", "it", "they", "we", "i", "you", "who", "which", "them"}
            else "ADJ" if low in {"desirable", "likely", "ready", "decreased"}
            else "PROPN" if word[:1].isupper()
            else "NOUN"
        )
        lemma = {
            "knows": "know", "rained": "rain", "rains": "rain",
            "stays": "stay", "asked": "ask", "said": "say",
            "arrived": "arrive", "continued": "continue",
            "passed": "pass", "spoke": "speak", "met": "meet",
            "approved": "approve", "proceeds": "proceed",
            "wants": "want", "asked": "ask", "failed": "fail",
            "repaired": "repair", "called": "call", "included": "include",
            "laughed": "laugh", "ran": "run",
        }.get(low, low)
        rows.append(TransferToken(
            index=index,
            surface=word,
            lemma=lemma,
            upos=upos,
            start=match.start(),
            end=match.end(),
            morphology="unspecified",
            lemma_confidence=0.95,
            pos_confidence=0.95,
        ))
    return tuple(rows)


def _meaning(
    utterance_id: str,
    text: str,
    *,
    entities=(),
    event_specs=(),
    unresolved_mentions=(),
):
    mentions = []
    entity_nodes = []
    evidence = []
    used = set()

    def add_mention(surface, entity_id, grounding_status, mention_id, mention_type="entity"):
        start = text.index(surface)
        end = start + len(surface)
        if (start, end) in used:
            raise AssertionError(f"duplicate mention span {surface!r}")
        used.add((start, end))
        mentions.append(MeaningMention(
            mention_id=mention_id,
            surface=surface,
            start=start,
            end=end,
            mention_type=mention_type,
            entity_id=entity_id,
            grounding_status=grounding_status,
        ))

    for mention_id, surface, entity_id, label, categories, role in entities:
        add_mention(surface, entity_id, "grounded", mention_id)
        entity_nodes.append(EntityNode(entity_id, label, tuple(categories)))
    for mention_id, surface in unresolved_mentions:
        add_mention(surface, None, "unresolved", mention_id)

    predicates = []
    events = []
    for event_id, lemma, surface, participant_roles, claim_status in event_specs:
        predicate_id = f"pred-{event_id}"
        predicate_mention_id = f"pred-mention-{event_id}"
        add_mention(surface, None, "not_required", predicate_mention_id, "predicate")
        predicates.append(PredicateNode(
            predicate_id=predicate_id,
            lemma=lemma,
            mention_id=predicate_mention_id,
            status="unresolved",
        ))
        participants = tuple(
            RoleAssignment(mention_id, "unresolved", role)
            for mention_id, role in participant_roles
        )
        events.append(EventFrame(
            event_id=event_id,
            predicate_id=predicate_id,
            participants=participants,
            claim_status=claim_status,
        ))
    return UtteranceMeaning(
        utterance_id=utterance_id,
        text=text,
        mentions=tuple(sorted(mentions, key=lambda item: item.start)),
        entities=tuple(entity_nodes),
        predicates=tuple(predicates),
        events=tuple(events),
    )


def test_composes_nested_complement_and_causal_clauses():
    text = "I know that she left because it rained."
    meaning = _meaning(
        "u-nested",
        text,
        event_specs=(
            ("e-know", "know", "know", (), "asserted"),
            ("e-left", "leave", "left", (), "asserted"),
            ("e-rained", "rain", "rained", (), "asserted"),
        ),
    )
    document = compose_document([meaning], token_sequences=[_tokens(text)])

    links = {(item.source_event_id, item.target_event_id, item.relation) for item in document.clause_links}
    assert ("e-know", "e-left", "complement_clause_candidate") in links
    assert ("e-left", "e-rained", "causal_clause_candidate") in links
    assert all(item.status == "hypothesized" for item in document.clause_links)
    assert document.executable is False


def test_fronted_conditional_connects_subordinate_to_matrix_event():
    text = "If it rains, we stay."
    meaning = _meaning(
        "u-if",
        text,
        event_specs=(
            ("e-rains", "rain", "rains", (), "hypothesized"),
            ("e-stay", "stay", "stay", (), "hypothesized"),
        ),
    )
    document = compose_document([meaning], token_sequences=[_tokens(text)])

    link = next(item for item in document.clause_links if item.relation == "conditional_clause_candidate")
    assert link.source_event_id == "e-stay"
    assert link.target_event_id == "e-rains"


def test_document_coreference_selects_only_unique_typed_non_person_reference():
    first_text = "The project passed review."
    first = _meaning(
        "u-project",
        first_text,
        entities=(("m-project", "project", "entity-project", "project", ("entity_type:object",), "nsubj"),),
        event_specs=(("e-passed", "pass", "passed", (("m-project", "nsubj"),), "asserted"),),
    )
    second_text = "It will proceed."
    second = _meaning(
        "u-it",
        second_text,
        unresolved_mentions=(("m-it", "It"),),
        event_specs=(("e-proceed", "proceed", "proceed", (("m-it", "nsubj"),), "hypothesized"),),
    )

    document = compose_document([first, second])
    link = next(item for item in document.coreference_candidates if item.source_mention_id == "m-it")

    assert link.target_mention_id == "m-project"
    assert link.status == "selected"
    assert link.confidence >= 0.78


def test_personal_pronoun_does_not_claim_gender_from_person_type_alone():
    first_text = "The engineer arrived."
    first = _meaning(
        "u-person",
        first_text,
        entities=(("m-engineer", "engineer", "entity-engineer", "engineer", ("entity_type:person",), "nsubj"),),
        event_specs=(("e-arrive", "arrive", "arrived", (("m-engineer", "nsubj"),), "asserted"),),
    )
    second = _meaning(
        "u-she",
        "She continued.",
        unresolved_mentions=(("m-she", "She"),),
        event_specs=(("e-continue", "continue", "continued", (("m-she", "nsubj"),), "asserted"),),
    )
    document = compose_document([first, second])

    link = next(item for item in document.coreference_candidates if item.source_mention_id == "m-she")
    assert link.target_mention_id == "m-engineer"
    assert link.status == "candidate"


def test_two_compatible_people_keep_pronoun_antecedent_ambiguous():
    first_text = "John met Peter."
    first = _meaning(
        "u-people",
        first_text,
        entities=(
            ("m-john", "John", "entity-john", "John", ("entity_type:person",), "nsubj"),
            ("m-peter", "Peter", "entity-peter", "Peter", ("entity_type:person",), "obj"),
        ),
        event_specs=(("e-met", "meet", "met", (("m-john", "nsubj"), ("m-peter", "obj")), "asserted"),),
    )
    second = _meaning(
        "u-he",
        "He left.",
        unresolved_mentions=(("m-he", "He"),),
        event_specs=(("e-left", "leave", "left", (("m-he", "nsubj"),), "asserted"),),
    )
    document = compose_document([first, second])

    candidates = [item for item in document.coreference_candidates if item.source_mention_id == "m-he"]
    assert {item.target_mention_id for item in candidates} == {"m-john", "m-peter"}
    assert all(item.status == "ambiguous" for item in candidates)


def test_questions_commands_quoted_content_and_hypothetical_claims_are_distinguished():
    question_text = "Can you help?"
    question = _meaning("u-question", question_text)
    command_text = "Close the gate."
    command = _meaning("u-command", command_text)
    quote_text = 'Mary asked, "Did the team leave?"'
    quote = _meaning(
        "u-quote",
        quote_text,
        entities=(("m-mary", "Mary", "entity-mary", "Mary", ("entity_type:person",), "nsubj"),),
        event_specs=(
            ("e-ask", "ask", "asked", (("m-mary", "nsubj"),), "asserted"),
            ("e-leave", "leave", "leave", (), "asserted"),
        ),
    )
    hypothetical_text = "If it rains, we stay."
    hypothetical = _meaning(
        "u-hypothetical",
        hypothetical_text,
        event_specs=(
            ("e-rain", "rain", "rains", (), "hypothesized"),
            ("e-stay2", "stay", "stay", (), "hypothesized"),
        ),
    )
    document = compose_document(
        [question, command, quote, hypothetical],
        token_sequences=[
            _tokens(question_text),
            _tokens(command_text),
            _tokens(quote_text),
            _tokens(hypothetical_text),
        ],
    )

    outer = {item.utterance_id: item for item in document.speech_acts if item.scope == "outer"}
    assert outer["u-question"].act_type == "question"
    assert outer["u-command"].act_type == "command"
    assert outer["u-hypothetical"].claim_status == "hypothesized"

    quoted = next(item for item in document.speech_acts if item.utterance_id == "u-quote" and item.scope == "quoted")
    assert quoted.act_type == "question"
    assert quoted.claim_status == "reported"
    assert quoted.speaker_mention_id == "m-mary"
    assert "e-leave" in quoted.event_ids


def test_composition_rejects_token_stream_count_mismatch():
    meaning = _meaning("u-one", "A sentence.")
    try:
        compose_document([meaning], token_sequences=[])
    except ValueError as error:
        assert "align one-to-one" in str(error)
    else:
        raise AssertionError("expected token stream mismatch to fail")



def test_untyped_long_distance_antecedent_is_candidate_not_selected():
    first = _meaning(
        "u-device",
        "The device arrived.",
        unresolved_mentions=(("m-device", "device"),),
        event_specs=(("e-arrive-device", "arrive", "arrived", (("m-device", "nsubj"),), "asserted"),),
    )
    intervening = [
        _meaning(f"u-middle-{index}", f"An unrelated statement {index}.")
        for index in range(1, 6)
    ]
    final = _meaning(
        "u-device-pronoun",
        "It failed.",
        unresolved_mentions=(("m-it-long", "It"),),
        event_specs=(("e-fail", "fail", "failed", (("m-it-long", "nsubj"),), "asserted"),),
    )

    document = compose_document([first, *intervening, final])
    candidates = [
        item for item in document.coreference_candidates
        if item.source_mention_id == "m-it-long"
    ]

    assert any(item.target_mention_id == "m-device" for item in candidates)
    assert all(item.status != "selected" for item in candidates)
    assert document.executable is False


def test_prepositional_since_is_not_misread_as_a_causal_clause():
    text = "He worked since 2020 and rested."
    meaning = _meaning(
        "u-since-preposition",
        text,
        event_specs=(
            ("e-worked", "work", "worked", (), "asserted"),
            ("e-rested", "rest", "rested", (), "asserted"),
        ),
    )
    tokens = list(_tokens(text))
    since = next(item for item in tokens if item.surface == "since")
    tokens[tokens.index(since)] = TransferToken(
        since.index, since.surface, since.lemma, "ADP",
        since.start, since.end, since.morphology,
        since.lemma_confidence, since.pos_confidence,
    )

    document = compose_document([meaning], token_sequences=[tokens])
    assert document.clause_links == ()


def test_subordinating_since_remains_a_causal_clause_candidate():
    text = "He worked since she arrived."
    meaning = _meaning(
        "u-since-clause",
        text,
        event_specs=(
            ("e-worked2", "work", "worked", (), "asserted"),
            ("e-arrived2", "arrive", "arrived", (), "asserted"),
        ),
    )
    document = compose_document([meaning], token_sequences=[_tokens(text)])

    assert any(item.relation == "causal_clause_candidate" and item.marker == "since"
               for item in document.clause_links)


def test_coordination_between_noun_phrases_is_not_a_clause_link():
    text = "Mary and Bob laughed and ran."
    meaning = _meaning(
        "u-coordination",
        text,
        unresolved_mentions=(("m-mary", "Mary"), ("m-bob", "Bob")),
        event_specs=(
            ("e-laugh", "laugh", "laughed", (("m-bob", "nsubj"),), "asserted"),
            ("e-run", "run", "ran", (("m-bob", "nsubj"),), "asserted"),
        ),
    )
    document = compose_document([meaning], token_sequences=[_tokens(text)])

    links = [item for item in document.clause_links if item.relation == "coordinate_clause_candidate"]
    assert len(links) == 1



def test_scare_quotes_without_reporting_or_internal_event_are_not_quoted_speech():
    text = 'The so-called "widget" arrived.'
    meaning = _meaning(
        "u-scare-quote",
        text,
        event_specs=(("e-arrived", "arrive", "arrived", (), "asserted"),),
    )
    document = compose_document([meaning], token_sequences=[_tokens(text)])

    assert not any(item.scope == "quoted" for item in document.speech_acts)
    assert any(item.scope == "outer" and item.act_type == "statement"
               for item in document.speech_acts)



def test_unique_recent_typed_it_is_selected_while_distant_untyped_stays_candidate():
    distant = _meaning(
        "u-old-device",
        "The device arrived.",
        unresolved_mentions=(("m-old-device", "device"),),
        event_specs=(("e-old-arrive", "arrive", "arrived", (("m-old-device", "nsubj"),), "asserted"),),
    )
    intervening = [
        _meaning(f"u-filler-{index}", f"An unrelated statement {index}.")
        for index in range(1, 6)
    ]
    recent = _meaning(
        "u-project",
        "The project passed review.",
        entities=(("m-project-recent", "project", "entity-project-recent", "project", ("entity_type:object",), "nsubj"),),
        event_specs=(("e-project-pass", "pass", "passed", (("m-project-recent", "nsubj"),), "asserted"),),
    )
    final = _meaning(
        "u-it-after-project",
        "It will proceed.",
        unresolved_mentions=(("m-it-after-project", "It"),),
        event_specs=(("e-proceed-project", "proceed", "proceed", (("m-it-after-project", "nsubj"),), "hypothesized"),),
    )

    document = compose_document([distant, *intervening, recent, final])
    options = [
        item for item in document.coreference_candidates
        if item.source_mention_id == "m-it-after-project"
    ]
    selected = [item for item in options if item.status == "selected"]

    assert len(selected) == 1
    assert selected[0].target_mention_id == "m-project-recent"
    distant_option = next(item for item in options if item.target_mention_id == "m-old-device")
    assert distant_option.status == "candidate"


def test_competing_recent_typed_non_person_antecedents_remain_ambiguous():
    first = _meaning(
        "u-two-things",
        "The project arrived and the device waited.",
        entities=(
            ("m-project-a", "project", "entity-project-a", "project", ("entity_type:object",), "nsubj"),
            ("m-device-a", "device", "entity-device-a", "device", ("entity_type:object",), "nsubj"),
        ),
        event_specs=(
            ("e-project-arrive", "arrive", "arrived", (("m-project-a", "nsubj"),), "asserted"),
            ("e-device-wait", "wait", "waited", (("m-device-a", "nsubj"),), "asserted"),
        ),
    )
    second = _meaning(
        "u-it-two-things",
        "It failed.",
        unresolved_mentions=(("m-it-two-things", "It"),),
        event_specs=(("e-fail-two", "fail", "failed", (("m-it-two-things", "nsubj"),), "asserted"),),
    )

    document = compose_document([first, second])
    options = [
        item for item in document.coreference_candidates
        if item.source_mention_id == "m-it-two-things"
    ]

    assert len(options) >= 2
    assert all(item.status == "ambiguous" for item in options)



def test_antecedent_ranking_matches_pronoun_argument_family_over_old_subject_salience():
    first = _meaning(
        "u-team-reports",
        "The team reviewed the reports.",
        entities=(
            ("m-team", "team", "entity-team", "team", ("entity_type:group",), "nsubj"),
            ("m-reports", "reports", "entity-reports", "reports", ("entity_type:collection",), "obj"),
        ),
        event_specs=(
            ("e-review", "review", "reviewed", (("m-team", "nsubj"), ("m-reports", "obj")), "asserted"),
        ),
    )
    second = _meaning(
        "u-manager-them",
        "The manager praised them.",
        entities=(
            ("m-manager", "manager", "entity-manager", "manager", ("entity_type:person",), "nsubj"),
        ),
        unresolved_mentions=(("m-them", "them"),),
        event_specs=(
            ("e-praise", "praise", "praised", (("m-manager", "nsubj"), ("m-them", "obj")), "asserted"),
        ),
    )

    document = compose_document([first, second])
    candidates = [
        item for item in document.coreference_candidates
        if item.source_mention_id == "m-them"
    ]
    top = max(candidates, key=lambda item: item.confidence)

    assert top.target_mention_id == "m-reports"
    assert top.status in {"candidate", "ambiguous"}
    assert document.executable is False



def test_infinitival_complement_requires_a_nearby_verbal_selector():
    text = "It is desirable to retain them."
    meaning = _meaning(
        "u-desirable-infinitive",
        text,
        unresolved_mentions=(("m-it-desirable", "It"), ("m-them-desirable", "them")),
        event_specs=(
            ("e-be-desirable", "be", "is", (("m-it-desirable", "nsubj"),), "asserted"),
            ("e-retain-desirable", "retain", "retain", (("m-them-desirable", "obj"),), "asserted"),
        ),
    )
    document = compose_document([meaning], token_sequences=[_tokens(text)])
    assert not any(
        item.relation == "infinitival_complement_candidate"
        for item in document.clause_links
    )


def test_infinitival_complement_is_retained_after_a_verb_selector():
    text = "She wants to leave."
    meaning = _meaning(
        "u-want-infinitive",
        text,
        unresolved_mentions=(("m-she-wants", "She"),),
        event_specs=(
            ("e-want", "want", "wants", (("m-she-wants", "nsubj"),), "asserted"),
            ("e-leave", "leave", "leave", (), "asserted"),
        ),
    )
    document = compose_document([meaning], token_sequences=[_tokens(text)])
    assert any(
        item.relation == "infinitival_complement_candidate"
        and item.source_event_id == "e-want"
        and item.target_event_id == "e-leave"
        for item in document.clause_links
    )


def test_as_nominal_supplement_is_not_linked_as_a_causal_clause():
    text = "The machine failed as a result, and the team repaired it."
    meaning = _meaning(
        "u-as-result",
        text,
        unresolved_mentions=(("m-machine-as", "machine"), ("m-team-as", "the team"), ("m-it-as", "it")),
        event_specs=(
            ("e-fail-as", "fail", "failed", (("m-machine-as", "nsubj"),), "asserted"),
            ("e-repair-as", "repair", "repaired", (("m-team-as", "nsubj"), ("m-it-as", "obj")), "asserted"),
        ),
    )
    document = compose_document([meaning], token_sequences=[_tokens(text)])
    assert not any(
        item.relation == "causal_clause_candidate" and item.marker == "as"
        for item in document.clause_links
    )


def test_as_introduces_a_subject_bearing_clause_when_its_subject_follows():
    text = "As he left, she called."
    meaning = _meaning(
        "u-as-clause",
        text,
        unresolved_mentions=(("m-he-as", "he"), ("m-she-as", "she")),
        event_specs=(
            ("e-left-as", "leave", "left", (("m-he-as", "nsubj"),), "asserted"),
            ("e-called-as", "call", "called", (("m-she-as", "nsubj"),), "asserted"),
        ),
    )
    document = compose_document([meaning], token_sequences=[_tokens(text)])
    assert any(
        item.relation == "causal_clause_candidate" and item.marker == "as"
        for item in document.clause_links
    )


def test_whether_clause_requires_a_question_or_complement_taking_predicate():
    text = "The device failed or whether it would work."
    meaning = _meaning(
        "u-whether-after-failed",
        text,
        unresolved_mentions=(("m-device-whether", "device"), ("m-it-whether", "it")),
        event_specs=(
            ("e-fail-whether", "fail", "failed", (("m-device-whether", "nsubj"),), "asserted"),
            ("e-work-whether", "work", "work", (("m-it-whether", "nsubj"),), "asserted"),
        ),
    )
    document = compose_document([meaning], token_sequences=[_tokens(text)])
    assert not any(
        item.marker == "whether" and item.relation == "complement_clause_candidate"
        for item in document.clause_links
    )


def test_whether_clause_is_candidate_after_a_question_complement_taker():
    text = "The team asked whether it would work."
    meaning = _meaning(
        "u-asked-whether",
        text,
        unresolved_mentions=(("m-team-whether", "team"), ("m-it-asked-whether", "it")),
        event_specs=(
            ("e-asked-whether", "ask", "asked", (("m-team-whether", "nsubj"),), "asserted"),
            ("e-work-asked-whether", "work", "work", (("m-it-asked-whether", "nsubj"),), "asserted"),
        ),
    )
    document = compose_document([meaning], token_sequences=[_tokens(text)])
    assert any(
        item.marker == "whether" and item.relation == "complement_clause_candidate"
        for item in document.clause_links
    )


def test_coordination_does_not_link_verbs_across_a_noun_phrase_enumeration():
    text = "The initiative included students and specialists to discuss topics."
    meaning = _meaning(
        "u-nominal-enumeration",
        text,
        unresolved_mentions=(("m-initiative-enum", "initiative"), ("m-students-enum", "students"), ("m-specialists-enum", "specialists")),
        event_specs=(
            ("e-included-enum", "include", "included", (("m-initiative-enum", "nsubj"), ("m-students-enum", "obj")), "asserted"),
            ("e-discuss-enum", "discuss", "discuss", (("m-specialists-enum", "nsubj"),), "asserted"),
        ),
    )
    document = compose_document([meaning], token_sequences=[_tokens(text)])
    assert not any(
        item.relation == "coordinate_clause_candidate"
        for item in document.clause_links
    )



def test_prepositional_to_before_adjectival_participle_is_not_an_infinitive():
    text = "The plan leads to decreased costs."
    meaning = _meaning(
        "u-to-decreased-adjective",
        text,
        unresolved_mentions=(("m-plan-to-adj", "plan"),),
        event_specs=(
            ("e-lead-to-adj", "lead", "leads", (("m-plan-to-adj", "nsubj"),), "asserted"),
            ("e-decrease-to-adj", "decrease", "decreased", (), "asserted"),
        ),
    )
    document = compose_document([meaning], token_sequences=[_tokens(text)])

    assert not any(
        item.relation == "infinitival_complement_candidate"
        for item in document.clause_links
    )


def test_coordination_allows_short_prepositional_fronted_adjunct():
    text = "The team arrived and in August left."
    meaning = _meaning(
        "u-coord-pp-adjunct",
        text,
        entities=(("m-team-pp", "team", "entity-team-pp", "team", ("entity_type:group",), "nsubj"),),
        event_specs=(
            ("e-arrive-pp", "arrive", "arrived", (("m-team-pp", "nsubj"),), "asserted"),
            ("e-leave-pp", "leave", "left", (("m-team-pp", "nsubj"),), "asserted"),
        ),
    )
    document = compose_document([meaning], token_sequences=[_tokens(text)])

    assert any(
        item.relation == "coordinate_clause_candidate"
        and item.marker == "and"
        and item.source_event_id == "e-arrive-pp"
        and item.target_event_id == "e-leave-pp"
        for item in document.clause_links
    )


def test_bare_complement_requires_an_intervening_embedded_subject():
    text = "Alice said he left."
    meaning = _meaning(
        "u-bare-complement-subject",
        text,
        unresolved_mentions=(("m-alice-said", "Alice"), ("m-he-left", "he")),
        event_specs=(
            ("e-say-bare", "say", "said", (("m-alice-said", "nsubj"),), "asserted"),
            ("e-leave-bare", "leave", "left", (("m-he-left", "nsubj"),), "asserted"),
        ),
    )
    document = compose_document([meaning], token_sequences=[_tokens(text)])

    assert any(
        item.relation == "bare_complement_clause_candidate"
        and item.source_event_id == "e-say-bare"
        and item.target_event_id == "e-leave-bare"
        for item in document.clause_links
    )
    assert all(item.status == "hypothesized" for item in document.clause_links)


def test_bare_complement_abstains_when_target_has_no_embedded_subject():
    text = "Alice said quickly ended."
    meaning = _meaning(
        "u-bare-complement-no-subject",
        text,
        unresolved_mentions=(("m-alice-said-alone", "Alice"),),
        event_specs=(
            ("e-say-no-subject", "say", "said", (("m-alice-said-alone", "nsubj"),), "asserted"),
            ("e-end-no-subject", "end", "ended", (), "asserted"),
        ),
    )
    document = compose_document([meaning], token_sequences=[_tokens(text)])

    assert not any(
        item.relation == "bare_complement_clause_candidate"
        for item in document.clause_links
    ), document.clause_links


def test_zero_marker_object_relative_is_a_low_confidence_candidate():
    text = "Alice read the book Bob bought."
    meaning = _meaning(
        "u-implicit-object-relative",
        text,
        unresolved_mentions=(
            ("m-alice-read", "Alice"),
            ("m-book-read", "book"),
            ("m-bob-bought", "Bob"),
        ),
        event_specs=(
            ("e-read", "read", "read", (("m-alice-read", "nsubj"), ("m-book-read", "obj")), "asserted"),
            ("e-buy", "buy", "bought", (("m-bob-bought", "nsubj"),), "asserted"),
        ),
    )
    document = compose_document([meaning], token_sequences=[_tokens(text)])

    relative = [
        item for item in document.clause_links
        if item.relation == "relative_clause_candidate"
        and item.source_event_id == "e-read"
        and item.target_event_id == "e-buy"
    ]
    assert len(relative) == 1
    assert relative[0].marker == ""
    assert relative[0].status == "hypothesized"
    assert relative[0].confidence <= 0.4


def test_zero_marker_relative_abstains_across_a_coordinator():
    text = "Alice read the book and Bob slept."
    meaning = _meaning(
        "u-no-implicit-relative-across-coordination",
        text,
        unresolved_mentions=(
            ("m-alice-read-coord", "Alice"),
            ("m-book-coord", "book"),
            ("m-bob-slept-coord", "Bob"),
        ),
        event_specs=(
            ("e-read-coord", "read", "read", (("m-alice-read-coord", "nsubj"), ("m-book-coord", "obj")), "asserted"),
            ("e-sleep-coord", "sleep", "slept", (("m-bob-slept-coord", "nsubj"),), "asserted"),
        ),
    )
    document = compose_document([meaning], token_sequences=[_tokens(text)])

    assert not any(
        item.relation == "relative_clause_candidate" and item.marker == ""
        for item in document.clause_links
    )


def test_reduced_subject_relative_uses_shared_nominal_head_evidence():
    text = "The mechanisms underlying learning changed."
    meaning = _meaning(
        "u-reduced-subject-relative",
        text,
        unresolved_mentions=(("m-mechanisms", "mechanisms"),),
        event_specs=(
            ("e-underlying", "underlie", "underlying", (("m-mechanisms", "nsubj"),), "asserted"),
            ("e-change", "change", "changed", (("m-mechanisms", "nsubj"),), "asserted"),
        ),
    )
    document = compose_document([meaning], token_sequences=[_tokens(text)])

    assert any(
        item.relation == "relative_clause_candidate"
        and item.source_event_id == "e-change"
        and item.target_event_id == "e-underlying"
        and item.confidence <= 0.45
        for item in document.clause_links
    )


def test_that_complement_can_follow_a_non_question_selecting_predicate():
    text = "The studies suggest that learners improve."
    meaning = _meaning(
        "u-suggest-that",
        text,
        unresolved_mentions=(("m-studies", "studies"), ("m-learners", "learners")),
        event_specs=(
            ("e-suggest", "suggest", "suggest", (("m-studies", "nsubj"),), "asserted"),
            ("e-improve", "improve", "improve", (("m-learners", "nsubj"),), "asserted"),
        ),
    )
    document = compose_document([meaning], token_sequences=[_tokens(text)])

    assert any(
        item.relation == "complement_clause_candidate"
        and item.source_event_id == "e-suggest"
        and item.target_event_id == "e-improve"
        for item in document.clause_links
    )


def test_in_order_to_is_a_purpose_clause_not_a_selected_verb_complement():
    text = "They changed the design in order to reduce costs."
    meaning = _meaning(
        "u-purpose-in-order-to",
        text,
        unresolved_mentions=(("m-they-change", "They"),),
        event_specs=(
            ("e-change-design", "change", "changed", (("m-they-change", "nsubj"),), "asserted"),
            ("e-reduce-costs", "reduce", "reduce", (), "asserted"),
        ),
    )
    document = compose_document([meaning], token_sequences=[_tokens(text)])

    assert any(
        item.relation == "purpose_clause_candidate"
        and item.source_event_id == "e-change-design"
        and item.target_event_id == "e-reduce-costs"
        for item in document.clause_links
    )


def test_zero_marker_object_relative_uses_antecedent_object_gap_evidence():
    text = "Alice read the book Bob bought."
    meaning = _meaning(
        "u-zero-relative-object-gap",
        text,
        unresolved_mentions=(
            ("m-alice-read", "Alice"),
            ("m-book-read", "the book"),
            ("m-bob-bought", "Bob"),
        ),
        event_specs=(
            ("e-read-book", "read", "read", (("m-alice-read", "nsubj"), ("m-book-read", "obj")), "asserted"),
            ("e-bought-book", "buy", "bought", (("m-bob-bought", "nsubj"), ("m-book-read", "obj")), "asserted"),
        ),
    )
    document = compose_document([meaning], token_sequences=[_tokens(text)])
    assert any(
        item.relation == "relative_clause_candidate"
        and item.source_event_id == "e-read-book"
        and item.target_event_id == "e-bought-book"
        and item.confidence < 0.5
        for item in document.clause_links
    )


def test_reduced_head_relative_can_be_a_low_confidence_candidate():
    text = "The study examined mechanisms underlying learning."
    meaning = _meaning(
        "u-reduced-head-relative",
        text,
        unresolved_mentions=(("m-study", "study"), ("m-mechanisms", "mechanisms")),
        event_specs=(
            ("e-examined", "examine", "examined", (("m-study", "nsubj"), ("m-mechanisms", "obj")), "asserted"),
            ("e-underlying", "underlie", "underlying", (), "asserted"),
        ),
    )
    document = compose_document([meaning], token_sequences=[_tokens(text)])
    assert any(
        item.relation == "relative_clause_candidate"
        and item.source_event_id == "e-examined"
        and item.target_event_id == "e-underlying"
        and item.confidence <= 0.36
        for item in document.clause_links
    )


def test_fronted_reduced_participial_clause_is_an_adverbial_candidate():
    text = "Placed under care, he was encouraged."
    meaning = _meaning(
        "u-fronted-reduced-adverbial",
        text,
        unresolved_mentions=(("m-he-encouraged", "he"),),
        event_specs=(
            ("e-placed", "place", "Placed", (), "asserted"),
            ("e-encouraged", "encourage", "encouraged", (("m-he-encouraged", "nsubj"),), "asserted"),
        ),
    )
    document = compose_document([meaning], token_sequences=[_tokens(text)])
    assert any(
        item.relation == "adverbial_clause_candidate"
        and item.source_event_id == "e-encouraged"
        and item.target_event_id == "e-placed"
        and item.confidence <= 0.36
        for item in document.clause_links
    )


def test_complement_attachment_skips_adjunct_event_without_subject():
    text = "Studies suggest that, despite difficulties in acquiring grammar, learners improve."
    meaning = _meaning(
        "u-complement-after-adjunct",
        text,
        unresolved_mentions=(("m-studies-suggest", "Studies"), ("m-learners-improve", "learners")),
        event_specs=(
            ("e-suggest-adjunct", "suggest", "suggest", (("m-studies-suggest", "nsubj"),), "asserted"),
            ("e-acquire-adjunct", "acquire", "acquiring", (), "asserted"),
            ("e-improve-adjunct", "improve", "improve", (("m-learners-improve", "nsubj"),), "asserted"),
        ),
    )
    document = compose_document([meaning], token_sequences=[_tokens(text)])
    assert any(
        item.relation == "complement_clause_candidate"
        and item.source_event_id == "e-suggest-adjunct"
        and item.target_event_id == "e-improve-adjunct"
        for item in document.clause_links
    )


def test_that_complement_skips_an_intervening_modifier_for_subject_bearing_clause():
    text = "The studies suggest that, despite the difficulties in acquiring grammar, adult learners improve."
    meaning = _meaning(
        "u-that-with-intervening-adverbial",
        text,
        unresolved_mentions=(
            ("m-studies-nested", "studies"),
            ("m-learners-nested", "adult learners"),
        ),
        event_specs=(
            ("e-suggest-nested", "suggest", "suggest", (("m-studies-nested", "nsubj"),), "asserted"),
            ("e-acquire-nested", "acquire", "acquiring", (), "asserted"),
            ("e-improve-nested", "improve", "improve", (("m-learners-nested", "nsubj"),), "asserted"),
        ),
    )
    document = compose_document([meaning], token_sequences=[_tokens(text)])

    assert any(
        item.relation == "complement_clause_candidate"
        and item.source_event_id == "e-suggest-nested"
        and item.target_event_id == "e-improve-nested"
        for item in document.clause_links
    )
