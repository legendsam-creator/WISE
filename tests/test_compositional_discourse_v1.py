from __future__ import annotations

import re
from dataclasses import replace

from wise_n.compositional_discourse_v1 import _event_token_map, compose_document
from wise_n.linguistic_transfer_v17 import TransferToken
from wise_n.utterance_meaning_v1 import (
    EntityNode,
    EventFrame,
    MeaningEvidence,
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
            else "ADP" if low in {"to", "as", "in", "on", "with", "by", "for", "from", "without", "despite"}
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
        unresolved_mentions=(("m-she-nested", "she"), ("m-it-rained-nested", "it")),
        event_specs=(
            ("e-know", "know", "know", (), "asserted"),
            ("e-left", "leave", "left", (("m-she-nested", "nsubj"),), "asserted"),
            ("e-rained", "rain", "rained", (("m-it-rained-nested", "nsubj"),), "asserted"),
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
        unresolved_mentions=(("m-it-if", "it"), ("m-we-if", "we")),
        event_specs=(
            ("e-rains", "rain", "rains", (("m-it-if", "nsubj"),), "hypothesized"),
            ("e-stay", "stay", "stay", (("m-we-if", "nsubj"),), "hypothesized"),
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
        unresolved_mentions=(("m-he-since", "He"), ("m-she-since", "she")),
        event_specs=(
            ("e-worked2", "work", "worked", (("m-he-since", "nsubj"),), "asserted"),
            ("e-arrived2", "arrive", "arrived", (("m-she-since", "nsubj"),), "asserted"),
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
    tokens = tuple(
        replace(token, morphology="VerbForm=Fin")
        if token.surface in {"laughed", "ran"} else token
        for token in _tokens(text)
    )
    document = compose_document([meaning], token_sequences=[tokens])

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
    tokens = tuple(
        replace(token, morphology="VerbForm=Fin")
        if token.surface in {"arrived", "left"} else token
        for token in _tokens(text)
    )
    document = compose_document([meaning], token_sequences=[tokens])

    coordinated = next(
        item for item in document.clause_links
        if item.relation == "coordinate_clause_candidate"
        and item.marker == "and"
        and item.source_event_id == "e-arrive-pp"
        and item.target_event_id == "e-leave-pp"
    )
    evidence_kinds = {
        item.kind for item in document.evidence
        if item.evidence_id in coordinated.evidence_ids
    }
    assert "clause_connector" in evidence_kinds
    assert "shared_subject_inheritance" in evidence_kinds
    assert coordinated.confidence >= 0.78


def test_bare_complement_requires_an_intervening_embedded_subject():
    text = "Alice said Bob left."
    meaning = _meaning(
        "u-bare-complement-subject",
        text,
        unresolved_mentions=(("m-alice-said", "Alice"), ("m-bob-left", "Bob")),
        event_specs=(
            ("e-say-bare", "say", "said", (("m-alice-said", "nsubj"),), "asserted"),
            ("e-leave-bare", "leave", "left", (("m-bob-left", "nsubj"),), "asserted"),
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
    )


def test_overt_relative_attaches_to_event_governing_its_antecedent():
    text = "Researchers examined students who arrived."
    meaning = _meaning(
        "u-overt-relative-antecedent",
        text,
        unresolved_mentions=(("m-researchers", "Researchers"), ("m-students", "students"), ("m-who", "who")),
        event_specs=(
            ("e-examine", "examine", "examined", (("m-researchers", "nsubj"), ("m-students", "obj")), "asserted"),
            ("e-arrive", "arrive", "arrived", (("m-who", "nsubj"),), "asserted"),
        ),
    )
    document = compose_document([meaning], token_sequences=[_tokens(text)])
    assert any(
        item.relation == "relative_clause_candidate"
        and item.source_event_id == "e-examine"
        and item.target_event_id == "e-arrive"
        for item in document.clause_links
    )


def test_with_gerund_clause_can_be_an_adverbial_candidate():
    text = "The measures were compared, with one study testing the same subjects."
    meaning = _meaning(
        "u-with-gerund-adverbial",
        text,
        unresolved_mentions=(("m-measures", "measures"), ("m-study", "one study"), ("m-subjects", "subjects")),
        event_specs=(
            ("e-compare", "compare", "compared", (("m-measures", "nsubj"),), "asserted"),
            ("e-test", "test", "testing", (("m-study", "nsubj"), ("m-subjects", "obj")), "asserted"),
        ),
    )
    document = compose_document([meaning], token_sequences=[_tokens(text)])
    assert any(
        item.relation == "adverbial_clause_candidate"
        and item.marker == "with"
        and item.source_event_id == "e-compare"
        and item.target_event_id == "e-test"
        for item in document.clause_links
    )
    link = next(
        item for item in document.clause_links
        if item.relation == "adverbial_clause_candidate" and item.marker == "with"
    )
    evidence_kinds = {
        item.kind for item in document.evidence
        if item.evidence_id in link.evidence_ids
    }
    assert "explicit_embedded_subject" in evidence_kinds
    assert link.confidence >= 0.54


def test_reduced_relative_attaches_to_later_matrix_event_when_predicate_is_gerund_taker():
    text = "The students arriving early were admitted."
    meaning = _meaning(
        "u-reduced-relative-later-matrix",
        text,
        unresolved_mentions=(("m-students-arriving", "students"),),
        event_specs=(
            ("e-arrive-reduced", "arrive", "arriving", (("m-students-arriving", "nsubj"),), "asserted"),
            ("e-admit-reduced", "admit", "admitted", (("m-students-arriving", "nsubj"),), "asserted"),
        ),
    )

    document = compose_document([meaning], token_sequences=[_tokens(text)])

    assert any(
        item.relation == "relative_clause_candidate"
        and item.source_event_id == "e-admit-reduced"
        and item.target_event_id == "e-arrive-reduced"
        and item.confidence <= 0.42
        for item in document.clause_links
    )


def test_reduced_relative_passive_participle_attaches_to_antecedent_event():
    text = "The reports reviewed yesterday were published."
    meaning = _meaning(
        "u-reduced-relative-passive",
        text,
        unresolved_mentions=(("m-reports-reviewed", "reports"),),
        event_specs=(
            ("e-review-reduced", "review", "reviewed", (("m-reports-reviewed", "nsubj"),), "asserted"),
            ("e-publish-reduced", "publish", "published", (("m-reports-reviewed", "nsubj"),), "asserted"),
        ),
    )

    tokens = tuple(
        replace(
            token,
            upos="AUX" if token.surface == "were" else
                 "VERB" if token.surface in {"reviewed", "published"} else token.upos,
            morphology=(
                "VerbForm=Fin" if token.surface == "were"
                else "VerbForm=Part" if token.surface in {"reviewed", "published"}
                else token.morphology
            ),
        )
        for token in _tokens(text)
    )
    document = compose_document([meaning], token_sequences=[tokens])

    assert any(
        item.relation == "relative_clause_candidate"
        and item.source_event_id == "e-publish-reduced"
        and item.target_event_id == "e-review-reduced"
        for item in document.clause_links
    )


def test_infinitival_complement_rejects_participial_adjective_after_preposition_to():
    text = "The plan leads to decreased costs."
    meaning = _meaning(
        "u-to-decreased-participle",
        text,
        unresolved_mentions=(("m-plan-to-part", "plan"),),
        event_specs=(
            ("e-lead-to-part", "lead", "leads", (("m-plan-to-part", "nsubj"),), "asserted"),
            ("e-decrease-to-part", "decrease", "decreased", (), "asserted"),
        ),
    )
    tokens = tuple(
        replace(token, upos="VERB", morphology="VerbForm=Part")
        if token.surface.casefold() == "decreased" else token
        for token in _tokens(text)
    )

    document = compose_document([meaning], token_sequences=[tokens])

    assert not any(
        item.relation == "infinitival_complement_candidate"
        for item in document.clause_links
    )


def test_coordination_abstains_when_events_have_only_object_arguments():
    text = "The report included the findings and discussed the results."
    meaning = _meaning(
        "u-coordination-object-only",
        text,
        unresolved_mentions=(
            ("m-report-object-only", "report"),
            ("m-findings-object-only", "the findings"),
            ("m-results-object-only", "the results"),
        ),
        event_specs=(
            ("e-include-object-only", "include", "included", (("m-findings-object-only", "obj"),), "asserted"),
            ("e-discuss-object-only", "discuss", "discussed", (("m-results-object-only", "obj"),), "asserted"),
        ),
    )

    document = compose_document([meaning], token_sequences=[_tokens(text)])

    candidates = [
        item for item in document.clause_links
        if item.relation == "coordinate_clause_candidate"
    ]
    assert not candidates



def test_coordination_does_not_cross_into_a_when_clause_from_an_including_supplement():
    # Contrast from GUM_academic_exposure-7: the nearest annotated events in
    # this reduced graph are "including" and "stops", but "and" is inside the
    # when-clause rather than coordinating those two predicates.
    text = "Such a scenario may be found in different situations, including when one studies a language in a classroom and then stops taking classes."
    meaning = _meaning(
        "u-gum-including-when-coordination",
        text,
        unresolved_mentions=(("m-scenario-including", "scenario"), ("m-classes-stops", "classes")),
        event_specs=(
            ("e-including-supplement", "include", "including", (("m-scenario-including", "nsubj"),), "asserted"),
            ("e-stops-in-when", "stop", "stops", (("m-classes-stops", "obj"),), "asserted"),
        ),
    )
    document = compose_document([meaning], token_sequences=[_tokens(text)])

    assert not any(
        item.relation == "coordinate_clause_candidate"
        and {item.source_event_id, item.target_event_id}
        == {"e-including-supplement", "e-stops-in-when"}
        for item in document.clause_links
    )


def test_coordination_does_not_link_matrix_verb_to_participle_inside_or_noun_list():
    # Contrast from GUM_academic_exposure-12: "or" enumerates research types;
    # "acquired by children" modifies the final noun phrase.
    text = "We do not consider case studies, observational data, or research on L2s acquired by children."
    meaning = _meaning(
        "u-gum-or-nominal-list-relative",
        text,
        unresolved_mentions=(("m-we-consider", "We"), ("m-case-studies", "case studies"),
                             ("m-research", "research"), ("m-l2s", "L2s"),
                             ("m-children", "children")),
        event_specs=(
            ("e-consider-list", "consider", "consider", (("m-case-studies", "obj"),), "asserted"),
            ("e-acquired-relative", "acquire", "acquired",
             (("m-research", "nsubj"), ("m-children", "obl")), "asserted"),
        ),
    )
    tokens = tuple(
        replace(token, upos="VERB")
        if token.surface.casefold() == "consider" else (
            replace(token, morphology="unspecified")
            if token.surface.casefold() == "acquired" else token
        )
        for token in _tokens(text)
    )
    document = compose_document([meaning], token_sequences=[tokens])

    assert not any(
        item.relation == "coordinate_clause_candidate"
        and item.marker == "or"
        for item in document.clause_links
    )


def test_reduced_relative_attaches_underlying_participle_to_its_nominal_antecedent():
    # Contrast from GUM_academic_exposure-2: "underlying" modifies
    # "mechanisms"; it is not an independent matrix clause.
    text = "The study provided insight into the neurocognitive mechanisms underlying learning."
    meaning = _meaning(
        "u-gum-underlying-mechanisms",
        text,
        unresolved_mentions=(("m-study-underlying", "study"),
                             ("m-mechanisms-underlying", "mechanisms")),
        event_specs=(
            ("e-provided-insight", "provide", "provided",
             (("m-study-underlying", "nsubj"), ("m-mechanisms-underlying", "obj")), "asserted"),
            ("e-underlying", "underlie", "underlying",
             (("m-mechanisms-underlying", "nsubj"),), "asserted"),
        ),
    )
    document = compose_document([meaning], token_sequences=[_tokens(text)])

    assert any(
        item.relation == "relative_clause_candidate"
        and item.source_event_id == "e-provided-insight"
        and item.target_event_id == "e-underlying"
        and item.confidence <= 0.42
        for item in document.clause_links
    )


def test_reduced_relative_following_attaches_to_full_nominal_phrase_antecedent():
    # Contrast from GUM_academic_exposure-11: "following adult L2 training"
    # modifies the complete nominal phrase "a period of limited exposure".
    text = "Researchers investigated a period of limited exposure following adult training."
    meaning = _meaning(
        "u-gum-following-period",
        text,
        unresolved_mentions=(("m-researchers-following", "Researchers"),
                             ("m-period-following", "a period of limited exposure")),
        event_specs=(
            ("e-investigated-period", "investigate", "investigated",
             (("m-researchers-following", "nsubj"), ("m-period-following", "obj")), "asserted"),
            ("e-following-period", "follow", "following",
             (("m-period-following", "nsubj"),), "asserted"),
        ),
    )
    document = compose_document([meaning], token_sequences=[_tokens(text)])

    assert any(
        item.relation == "relative_clause_candidate"
        and item.source_event_id == "e-investigated-period"
        and item.target_event_id == "e-following-period"
        for item in document.clause_links
    )


def test_prepositional_with_nominal_phrase_is_not_an_adverbial_clause():
    text = "The measures were compared, with one study as an example."
    meaning = _meaning(
        "u-with-nominal-example",
        text,
        unresolved_mentions=(("m-measures-with-nominal", "measures"),
                             ("m-study-with-nominal", "one study")),
        event_specs=(
            ("e-compare-with-nominal", "compare", "compared",
             (("m-measures-with-nominal", "nsubj"),), "asserted"),
        ),
    )
    document = compose_document([meaning], token_sequences=[_tokens(text)])

    assert not any(
        item.relation == "adverbial_clause_candidate" and item.marker == "with"
        for item in document.clause_links
    )



def test_designed_to_investigate_is_retained_as_a_purpose_infinitive_candidate():
    # GUM_academic_exposure-11 labels this infinitival purpose clause advcl;
    # WISE currently represents its selector relation as an infinitival
    # complement candidate. Keep the attachment visible while the relation
    # mapping is evaluated separately.
    text = "The studies were designed to investigate the effects."
    meaning = _meaning(
        "u-gum-designed-to-investigate",
        text,
        unresolved_mentions=(("m-studies-designed", "studies"), ("m-effects-investigate", "effects")),
        event_specs=(
            ("e-designed", "design", "designed", (("m-studies-designed", "nsubj"),), "asserted"),
            ("e-investigate", "investigate", "investigate", (("m-effects-investigate", "obj"),), "asserted"),
        ),
    )
    tokens = tuple(
        replace(token, upos="VERB")
        if token.surface.casefold() == "investigate" else token
        for token in _tokens(text)
    )
    document = compose_document([meaning], token_sequences=[tokens])

    assert any(
        item.relation == "infinitival_complement_candidate"
        and item.source_event_id == "e-designed"
        and item.target_event_id == "e-investigate"
        for item in document.clause_links
    )


def test_gerund_inside_nominal_in_phrase_is_not_misattached_as_an_adverbial_clause():
    # Contrast with the positive "with one study testing..." case: here
    # "in acquiring grammar" completes the noun "difficulties", rather than
    # modifying a matrix event as an adjunct.
    text = "The difficulties in acquiring grammar remained."
    meaning = _meaning(
        "u-gum-difficulties-in-acquiring",
        text,
        unresolved_mentions=(("m-difficulties-acquiring", "difficulties"),),
        event_specs=(
            ("e-acquiring", "acquire", "acquiring", (), "asserted"),
            ("e-remained", "remain", "remained", (("m-difficulties-acquiring", "nsubj"),), "asserted"),
        ),
    )
    tokens = tuple(
        replace(token, upos="VERB")
        if token.surface.casefold() == "remained" else token
        for token in _tokens(text)
    )
    document = compose_document([meaning], token_sequences=[tokens])

    assert not any(
        item.relation == "adverbial_clause_candidate" and item.marker == "in"
        for item in document.clause_links
    )



def test_coordination_uses_independent_subjects_on_opposite_sides_of_marker():
    text = "Alice arrived and Bob left."
    meaning = _meaning(
        "u-independent-subject-coordination",
        text,
        unresolved_mentions=(("m-alice-independent", "Alice"), ("m-bob-independent", "Bob")),
        event_specs=(
            ("e-arrive-independent", "arrive", "arrived",
             (("m-alice-independent", "nsubj"),), "asserted"),
            ("e-leave-independent", "leave", "left",
             (("m-bob-independent", "nsubj"),), "asserted"),
        ),
    )
    tokens = tuple(
        replace(token, morphology="VerbForm=Fin")
        if token.surface in {"arrived", "left"} else token
        for token in _tokens(text)
    )
    document = compose_document([meaning], token_sequences=[tokens])
    coordinated = next(
        item for item in document.clause_links
        if item.relation == "coordinate_clause_candidate"
    )
    evidence_kinds = {
        item.kind for item in document.evidence
        if item.evidence_id in coordinated.evidence_ids
    }

    assert coordinated.confidence >= 0.72
    assert "independent_clause_subjects" in evidence_kinds
    assert "subject_evidence_incomplete" not in evidence_kinds



def test_reduced_relative_uses_matrix_nominal_head_when_subject_projection_is_nonlocal():
    text = "The report described mechanisms underlying learning."
    meaning = _meaning(
        "u-reduced-relative-nonlocal-subject",
        text,
        unresolved_mentions=(("m-report-nonlocal", "report"),
                             ("m-mechanisms-nonlocal", "mechanisms")),
        event_specs=(
            ("e-describe-nonlocal", "describe", "described",
             (("m-report-nonlocal", "nsubj"),
              ("m-mechanisms-nonlocal", "obj")), "asserted"),
            # The current argument projection incorrectly carries the matrix
            # subject into the reduced participial event. The matrix object
            # remains the stronger nominal antecedent.
            ("e-underlie-nonlocal", "underlie", "underlying",
             (("m-report-nonlocal", "nsubj"),), "asserted"),
        ),
    )
    document = compose_document([meaning], token_sequences=[_tokens(text)])

    assert any(
        item.relation == "relative_clause_candidate"
        and item.source_event_id == "e-describe-nonlocal"
        and item.target_event_id == "e-underlie-nonlocal"
        for item in document.clause_links
    )



def test_event_span_alignment_recovers_unique_verbal_lemma_after_span_mismatch():
    text = "The team may investigate."
    meaning = _meaning(
        "u-event-span-recovery",
        text,
        event_specs=(
            ("e-investigate-recovery", "investigate", "investigate", (), "asserted"),
        ),
    )
    predicate = meaning.predicates[0]
    predicate_mention = next(
        item for item in meaning.mentions
        if item.mention_id == predicate.mention_id
    )
    shifted = replace(
        predicate_mention,
        surface="The",
        start=0,
        end=3,
    )
    meaning = replace(
        meaning,
        mentions=tuple(
            shifted if item.mention_id == shifted.mention_id else item
            for item in meaning.mentions
        ),
    )
    tokens = tuple(
        replace(token, upos="VERB", lemma="investigate")
        if token.surface == "investigate" else token
        for token in _tokens(text)
    )

    mapped = _event_token_map(meaning, tokens)

    assert mapped["e-investigate-recovery"].surface == "investigate"



def test_coordination_does_not_cross_a_subordinator_after_the_coordinator():
    text = "They stopped taking classes and when the group was immersed, they moved."
    meaning = _meaning(
        "u-coordination-subordinator-after-marker",
        text,
        unresolved_mentions=(("m-classes-cross", "classes"),
                             ("m-group-cross", "group")),
        event_specs=(
            ("e-taking-cross", "take", "taking",
             (("m-classes-cross", "obj"),), "asserted"),
            ("e-immerse-cross", "immerse", "immersed",
             (("m-group-cross", "nsubj"),), "asserted"),
        ),
    )
    document = compose_document([meaning], token_sequences=[_tokens(text)])

    assert not any(
        item.relation == "coordinate_clause_candidate"
        and item.source_event_id == "e-taking-cross"
        and item.target_event_id == "e-immerse-cross"
        for item in document.clause_links
    )



def test_implicit_finite_relative_requires_shared_nominal_argument():
    text = "The report researchers examined impressed the committee."
    meaning = _meaning(
        "u-implicit-finite-relative",
        text,
        unresolved_mentions=(("m-report-finite-relative", "report"),),
        event_specs=(
            ("e-examine-finite-relative", "examine", "examined",
             (("m-report-finite-relative", "obj"),), "asserted"),
            ("e-impress-finite-relative", "impress", "impressed",
             (("m-report-finite-relative", "nsubj"),), "asserted"),
        ),
    )
    tokens = tuple(
        replace(token, morphology="VerbForm=Fin")
        if token.surface in {"examined", "impressed"} else token
        for token in _tokens(text)
    )

    document = compose_document([meaning], token_sequences=[tokens])

    assert any(
        item.relation == "implicit_relative_clause_candidate"
        and item.source_event_id == "e-impress-finite-relative"
        and item.target_event_id == "e-examine-finite-relative"
        and item.confidence <= 0.46
        for item in document.clause_links
    )


def test_passive_purpose_infinitive_is_adverbial_not_xcomp():
    text = "The studies were designed to investigate effects."
    meaning = _meaning(
        "u-passive-purpose-infinitive",
        text,
        unresolved_mentions=(("m-studies-purpose", "studies"),
                             ("m-effects-purpose", "effects")),
        event_specs=(
            ("e-design-purpose", "design", "designed",
             (("m-studies-purpose", "nsubj"),), "asserted"),
            ("e-investigate-purpose", "investigate", "investigate",
             (("m-effects-purpose", "obj"),), "asserted"),
        ),
    )
    tokens = tuple(
        replace(
            token,
            morphology=(
                "VerbForm=Part|Voice=Pass"
                if token.surface == "designed"
                else "VerbForm=Inf"
                if token.surface == "investigate"
                else token.morphology
            ),
            upos="VERB" if token.surface == "investigate" else token.upos,
        )
        for token in _tokens(text)
    )

    document = compose_document([meaning], token_sequences=[tokens])

    assert any(
        item.relation == "adverbial_infinitive_candidate"
        and item.source_event_id == "e-design-purpose"
        and item.target_event_id == "e-investigate-purpose"
        for item in document.clause_links
    )
    assert not any(
        item.relation == "infinitival_complement_candidate"
        and item.source_event_id == "e-design-purpose"
        and item.target_event_id == "e-investigate-purpose"
        for item in document.clause_links
    )


def test_explicit_csubj_participant_links_clause_inside_subject_span():
    text = "To fix them requires sophisticated computers."
    meaning = _meaning(
        "u-explicit-csubj",
        text,
        unresolved_mentions=(("m-infinitive-subject", "To fix them"),
                             ("m-them-csubj", "them")),
        event_specs=(
            ("e-fix-csubj", "fix", "fix",
             (("m-them-csubj", "obj"),), "asserted"),
            ("e-require-csubj", "require", "requires",
             (("m-infinitive-subject", "csubj"),), "asserted"),
        ),
    )
    tokens = tuple(
        replace(token, upos="VERB")
        if token.surface in {"fix", "requires"} else token
        for token in _tokens(text)
    )

    document = compose_document([meaning], token_sequences=[tokens])

    assert any(
        item.relation == "clausal_subject_candidate"
        and item.source_event_id == "e-require-csubj"
        and item.target_event_id == "e-fix-csubj"
        and item.marker == "to"
        for item in document.clause_links
    )


def test_parataxis_requires_independent_subjects_and_punctuation_boundary():
    text = "Alice arrived, Bob left."
    meaning = _meaning(
        "u-parataxis-independent-subjects",
        text,
        unresolved_mentions=(("m-alice-parataxis", "Alice"),
                             ("m-bob-parataxis", "Bob")),
        event_specs=(
            ("e-arrive-parataxis", "arrive", "arrived",
             (("m-alice-parataxis", "nsubj"),), "asserted"),
            ("e-leave-parataxis", "leave", "left",
             (("m-bob-parataxis", "nsubj"),), "asserted"),
        ),
    )
    tokens = tuple(
        replace(token, morphology="VerbForm=Fin")
        if token.surface in {"arrived", "left"} else token
        for token in _tokens(text)
    )

    document = compose_document([meaning], token_sequences=[tokens])

    assert any(
        item.relation == "paratactic_clause_candidate"
        and item.source_event_id == "e-arrive-parataxis"
        and item.target_event_id == "e-leave-parataxis"
        and item.marker == ","
        for item in document.clause_links
    )



def test_fronted_gerund_with_shared_matrix_subject_is_csubj_candidate():
    text = "Moving them distributes the wear."
    meaning = _meaning(
        "u-fronted-gerund-csubj",
        text,
        unresolved_mentions=(("m-them-fronted", "them"),),
        event_specs=(
            ("e-move-fronted", "move", "Moving",
             (("m-them-fronted", "obj"),), "asserted"),
            ("e-distribute-fronted", "distribute", "distributes",
             (("m-them-fronted", "nsubj"),), "asserted"),
        ),
    )
    tokens = tuple(
        replace(token, upos="VERB")
        if token.surface in {"Moving", "distributes"} else token
        for token in _tokens(text)
    )

    document = compose_document([meaning], token_sequences=[tokens])

    assert any(
        item.relation == "clausal_subject_candidate"
        and item.source_event_id == "e-distribute-fronted"
        and item.target_event_id == "e-move-fronted"
        and item.marker == ""
        for item in document.clause_links
    )




def test_colon_led_that_is_reformulation_uses_finite_matrix_not_nearby_nominal_noise():
    text = "We examine neurocognition: that is, they lead to change."
    meaning = _meaning(
        "u-parataxis-that-is-reformulation",
        text,
        unresolved_mentions=(("m-we-reformulation", "We"),
                             ("m-they-reformulation", "they")),
        event_specs=(
            ("e-examine-reformulation", "examine", "examine",
             (("m-we-reformulation", "nsubj"),), "asserted"),
            # Simulates an upstream POS error that marks a nearby noun as
            # verbal; the parataxis selector must prefer finite predicates.
            ("e-neurocognition-noise", "neurocognition", "neurocognition",
             (), "asserted"),
            ("e-lead-reformulation", "lead", "lead",
             (("m-they-reformulation", "nsubj"),), "asserted"),
        ),
    )
    tokens = tuple(
        replace(
            token,
            upos="VERB",
            morphology="VerbForm=Fin" if token.surface in {"examine", "lead"} else "unspecified",
        )
        if token.surface in {"examine", "neurocognition", "lead"} else token
        for token in _tokens(text)
    )

    document = compose_document([meaning], token_sequences=[tokens])

    assert any(
        item.relation == "paratactic_clause_candidate"
        and item.source_event_id == "e-examine-reformulation"
        and item.target_event_id == "e-lead-reformulation"
        and item.marker == "that"
        for item in document.clause_links
    )


def test_modal_auxiliary_supports_finite_left_clause_in_parataxis():
    text = "Kim could spend the night, I told you."
    meaning = _meaning(
        "u-parataxis-modal-left-clause",
        text,
        unresolved_mentions=(("m-kim-modal-parataxis", "Kim"),
                             ("m-i-modal-parataxis", "I")),
        event_specs=(
            ("e-spend-modal-parataxis", "spend", "spend",
             (("m-kim-modal-parataxis", "nsubj"),), "asserted"),
            ("e-tell-modal-parataxis", "tell", "told",
             (("m-i-modal-parataxis", "nsubj"),), "asserted"),
        ),
    )
    tokens = tuple(
        replace(token, upos="AUX")
        if token.surface == "could"
        else replace(token, morphology="VerbForm=Fin", upos="VERB")
        if token.surface == "told"
        else replace(token, morphology="VerbForm=Inf", upos="VERB")
        if token.surface == "spend"
        else token
        for token in _tokens(text)
    )

    document = compose_document([meaning], token_sequences=[tokens])

    assert any(
        item.relation == "paratactic_clause_candidate"
        and item.source_event_id == "e-spend-modal-parataxis"
        and item.target_event_id == "e-tell-modal-parataxis"
        for item in document.clause_links
    )



def test_fronted_infinitive_can_be_subject_of_auxiliary_governed_matrix_clause():
    text = "To apply the major questions doctrine to override that clear text would deny borrowers relief."
    meaning = _meaning(
        "u-csubj-fronted-infinitive",
        text,
        unresolved_mentions=(
            ("m-major-questions-csubj", "major questions"),
            ("m-clear-text-csubj", "that clear text"),
            ("m-borrowers-csubj", "borrowers"),
        ),
        event_specs=(
            ("e-apply-csubj", "apply", "apply",
             (("m-major-questions-csubj", "obj"),), "asserted"),
            ("e-override-csubj", "override", "override",
             (("m-clear-text-csubj", "obj"),), "asserted"),
            ("e-deny-csubj", "deny", "deny",
             (("m-clear-text-csubj", "nsubj"),
              ("m-borrowers-csubj", "obj")), "asserted"),
        ),
    )
    tokens = tuple(
        replace(
            token,
            upos="DET" if token.surface == "that" else
                 "AUX" if token.surface == "would" else
                 "VERB" if token.surface in {"apply", "override", "deny"} else token.upos,
            morphology=(
                "VerbForm=Fin" if token.surface == "deny"
                else "VerbForm=Inf" if token.surface in {"apply", "override"}
                else token.morphology
            ),
        )
        for token in _tokens(text)
    )

    document = compose_document([meaning], token_sequences=[tokens])

    assert any(
        item.relation == "clausal_subject_candidate"
        and item.source_event_id == "e-deny-csubj"
        and item.target_event_id == "e-apply-csubj"
        and item.marker == "to"
        for item in document.clause_links
    )


def test_for_np_to_infinitive_is_csubj_of_impersonal_takes():
    text = "It takes around a million years for evolutionary change to happen."
    meaning = _meaning(
        "u-csubj-for-infinitive",
        text,
        unresolved_mentions=(
            ("m-it-csubj-for", "It"),
            ("m-evolutionary-change", "evolutionary change"),
        ),
        event_specs=(
            ("e-take-csubj-for", "take", "takes",
             (("m-it-csubj-for", "nsubj"),), "asserted"),
            ("e-happen-csubj-for", "happen", "happen",
             (("m-evolutionary-change", "nsubj"),), "asserted"),
        ),
    )
    tokens = tuple(
        replace(
            token,
            upos="VERB",
            morphology="VerbForm=Fin" if token.surface == "takes" else
                       "VerbForm=Inf" if token.surface == "happen" else token.morphology,
        )
        if token.surface in {"takes", "happen"} else token
        for token in _tokens(text)
    )

    document = compose_document([meaning], token_sequences=[tokens])

    assert any(
        item.relation == "clausal_subject_candidate"
        and item.source_event_id == "e-take-csubj-for"
        and item.target_event_id == "e-happen-csubj-for"
        and item.marker == "for"
        for item in document.clause_links
    )


def test_whether_clause_after_open_question_is_csubj():
    text = "It remains an open question whether the construct should be expanded."
    meaning = _meaning(
        "u-csubj-whether-question",
        text,
        unresolved_mentions=(
            ("m-it-whether", "It"),
            ("m-open-question", "an open question"),
            ("m-construct-whether", "the construct"),
        ),
        event_specs=(
            ("e-remain-whether", "remain", "remains",
             (("m-it-whether", "nsubj"), ("m-open-question", "obj")), "asserted"),
            ("e-expand-whether", "expand", "expanded",
             (("m-construct-whether", "nsubj"),), "asserted"),
        ),
    )
    tokens = tuple(
        replace(token, upos="VERB", morphology="VerbForm=Fin")
        if token.surface == "remains"
        else replace(token, upos="VERB", morphology="VerbForm=Part|Voice=Pass")
        if token.surface == "expanded" else token
        for token in _tokens(text)
    )

    document = compose_document([meaning], token_sequences=[tokens])

    assert any(
        item.relation == "clausal_subject_candidate"
        and item.source_event_id == "e-remain-whether"
        and item.target_event_id == "e-expand-whether"
        and item.marker == "whether"
        for item in document.clause_links
    )


def test_passive_that_clause_can_be_clausal_subject():
    text = "It is asserted by the Crown that both parents knew this."
    meaning = _meaning(
        "u-csubj-passive-that",
        text,
        unresolved_mentions=(
            ("m-it-asserted", "It"),
            ("m-crown-asserted", "the Crown"),
            ("m-parents-asserted", "both parents"),
        ),
        event_specs=(
            ("e-assert-csubj", "assert", "asserted",
             (("m-it-asserted", "nsubj"), ("m-crown-asserted", "obl")), "asserted"),
            ("e-know-csubj", "know", "knew",
             (("m-parents-asserted", "nsubj"),), "asserted"),
        ),
    )
    tokens = tuple(
        replace(
            token, upos="VERB",
            morphology=(
                "VerbForm=Part|Voice=Pass" if token.surface == "asserted"
                else "VerbForm=Fin" if token.surface == "knew"
                else token.morphology
            ),
        )
        if token.surface in {"asserted", "knew"} else token
        for token in _tokens(text)
    )

    document = compose_document([meaning], token_sequences=[tokens])

    assert any(
        item.relation == "clausal_subject_candidate"
        and item.source_event_id == "e-assert-csubj"
        and item.target_event_id == "e-know-csubj"
        and item.marker == "that"
        for item in document.clause_links
    )



def test_controlled_participial_clause_after_comma_is_advcl():
    text = "He sailed west, arriving in San Francisco."
    meaning = _meaning(
        "u-controlled-participial-advcl-arriving",
        text,
        unresolved_mentions=(("m-he-sailed", "He"),
                             ("m-san-francisco", "San Francisco")),
        event_specs=(
            ("e-sail-controlled", "sail", "sailed",
             (("m-he-sailed", "nsubj"),), "asserted"),
            ("e-arrive-controlled", "arrive", "arriving",
             (("m-san-francisco", "obl"),), "asserted"),
        ),
    )
    tokens = tuple(
        replace(
            token,
            upos="VERB",
            morphology=(
                "VerbForm=Fin" if token.surface == "sailed"
                else "VerbForm=Part" if token.surface == "arriving"
                else token.morphology
            ),
        )
        if token.surface in {"sailed", "arriving"} else token
        for token in _tokens(text)
    )

    clause_evidence = replace(
        _dependency_evidence(
            text, "arriving", "sailed", "advcl",
            "ev-arriving-controlled-advcl",
        ),
        kind="grammatical_clause",
    )
    meaning = replace(meaning, evidence=(clause_evidence,))
    document = compose_document([meaning], token_sequences=[tokens])

    assert any(
        item.relation == "adverbial_dependency_candidate"
        and item.source_event_id == "e-sail-controlled"
        and item.target_event_id == "e-arrive-controlled"
        for item in document.clause_links
    )


def test_unmarked_controlled_gerund_without_clause_evidence_abstains():
    text = "Norton lost his fortune investing in Peruvian rice."
    meaning = _meaning(
        "u-controlled-participial-advcl-investing",
        text,
        unresolved_mentions=(("m-norton-invest", "Norton"),
                             ("m-fortune-invest", "his fortune"),
                             ("m-rice-invest", "Peruvian rice")),
        event_specs=(
            ("e-lose-invest", "lose", "lost",
             (("m-norton-invest", "nsubj"),
              ("m-fortune-invest", "obj")), "asserted"),
            ("e-invest-invest", "invest", "investing",
             (("m-rice-invest", "obl"),), "asserted"),
        ),
    )
    tokens = tuple(
        replace(
            token,
            upos="VERB",
            morphology=(
                "VerbForm=Fin" if token.surface == "lost"
                else "VerbForm=Ger" if token.surface == "investing"
                else token.morphology
            ),
        )
        if token.surface in {"lost", "investing"} else token
        for token in _tokens(text)
    )

    document = compose_document([meaning], token_sequences=[tokens])

    assert not any(
        item.source_event_id == "e-lose-invest"
        and item.target_event_id == "e-invest-invest"
        and item.relation in {
            "controlled_adverbial_participle_candidate",
            "adverbial_dependency_candidate",
        }
        for item in document.clause_links
    )


def test_reduced_relative_with_overt_subject_is_not_controlled_advcl():
    text = "The students arriving early were admitted."
    meaning = _meaning(
        "u-reduced-relative-not-controlled-advcl",
        text,
        unresolved_mentions=(("m-students-not-controlled", "students"),),
        event_specs=(
            ("e-arrive-not-controlled", "arrive", "arriving",
             (("m-students-not-controlled", "nsubj"),), "asserted"),
            ("e-admit-not-controlled", "admit", "admitted",
             (("m-students-not-controlled", "nsubj"),), "asserted"),
        ),
    )
    tokens = tuple(
        replace(token, upos="VERB", morphology="VerbForm=Part")
        if token.surface in {"arriving", "admitted"} else token
        for token in _tokens(text)
    )

    document = compose_document([meaning], token_sequences=[tokens])

    assert not any(
        item.relation == "controlled_adverbial_participle_candidate"
        for item in document.clause_links
    )


def test_fronted_infinitive_csubj_is_not_mistaken_for_xcomp():
    text = "To apply the major questions doctrine to override that clear text would deny borrowers relief."
    meaning = _meaning(
        "u-csubj-fronted-infinitive",
        text,
        unresolved_mentions=(
            ("m-major-questions-csubj", "major questions"),
            ("m-clear-text-csubj", "that clear text"),
            ("m-borrowers-csubj", "borrowers"),
        ),
        event_specs=(
            ("e-apply-csubj", "apply", "apply",
             (("m-major-questions-csubj", "obj"),), "asserted"),
            ("e-override-csubj", "override", "override",
             (("m-clear-text-csubj", "obj"),), "asserted"),
            ("e-deny-csubj", "deny", "deny",
             (("m-clear-text-csubj", "nsubj"),
              ("m-borrowers-csubj", "obj")), "asserted"),
        ),
    )
    tokens = tuple(
        replace(
            token,
            upos="DET" if token.surface == "that" else
                 "AUX" if token.surface == "would" else
                 "VERB" if token.surface in {"apply", "override", "deny"} else token.upos,
            morphology=(
                "VerbForm=Fin" if token.surface == "deny"
                else "VerbForm=Inf" if token.surface in {"apply", "override"}
                else token.morphology
            ),
        )
        for token in _tokens(text)
    )

    document = compose_document([meaning], token_sequences=[tokens])

    assert any(
        item.relation == "clausal_subject_candidate"
        and item.source_event_id == "e-deny-csubj"
        and item.target_event_id == "e-apply-csubj"
        for item in document.clause_links
    )


def test_for_np_to_infinitive_is_csubj_of_impersonal_takes():
    text = "It takes around a million years for evolutionary change to happen."
    meaning = _meaning(
        "u-csubj-for-infinitive",
        text,
        unresolved_mentions=(
            ("m-it-csubj-for", "It"),
            ("m-evolutionary-change", "evolutionary change"),
        ),
        event_specs=(
            ("e-take-csubj-for", "take", "takes",
             (("m-it-csubj-for", "nsubj"),), "asserted"),
            ("e-happen-csubj-for", "happen", "happen",
             (("m-evolutionary-change", "nsubj"),), "asserted"),
        ),
    )
    tokens = tuple(
        replace(
            token,
            upos="VERB",
            morphology="VerbForm=Fin" if token.surface == "takes" else
                       "VerbForm=Inf" if token.surface == "happen" else token.morphology,
        )
        if token.surface in {"takes", "happen"} else token
        for token in _tokens(text)
    )

    document = compose_document([meaning], token_sequences=[tokens])

    assert any(
        item.relation == "clausal_subject_candidate"
        and item.source_event_id == "e-take-csubj-for"
        and item.target_event_id == "e-happen-csubj-for"
        and item.marker == "for"
        for item in document.clause_links
    )


def test_whether_clause_after_open_question_is_csubj():
    text = "It remains an open question whether the construct should be expanded."
    meaning = _meaning(
        "u-csubj-whether-question",
        text,
        unresolved_mentions=(
            ("m-it-whether", "It"),
            ("m-open-question", "an open question"),
            ("m-construct-whether", "the construct"),
        ),
        event_specs=(
            ("e-remain-whether", "remain", "remains",
             (("m-it-whether", "nsubj"), ("m-open-question", "obj")), "asserted"),
            ("e-expand-whether", "expand", "expanded",
             (("m-construct-whether", "nsubj"),), "asserted"),
        ),
    )
    tokens = tuple(
        replace(token, upos="VERB", morphology="VerbForm=Fin")
        if token.surface == "remains"
        else replace(token, upos="VERB", morphology="VerbForm=Part|Voice=Pass")
        if token.surface == "expanded" else token
        for token in _tokens(text)
    )

    document = compose_document([meaning], token_sequences=[tokens])

    assert any(
        item.relation == "clausal_subject_candidate"
        and item.source_event_id == "e-remain-whether"
        and item.target_event_id == "e-expand-whether"
        and item.marker == "whether"
        for item in document.clause_links
    )


def test_passive_that_clause_can_be_clausal_subject():
    text = "It is asserted by the Crown that both parents knew this."
    meaning = _meaning(
        "u-csubj-passive-that",
        text,
        unresolved_mentions=(
            ("m-it-asserted", "It"),
            ("m-crown-asserted", "the Crown"),
            ("m-parents-asserted", "both parents"),
        ),
        event_specs=(
            ("e-assert-csubj", "assert", "asserted",
             (("m-it-asserted", "nsubj"), ("m-crown-asserted", "obl")), "asserted"),
            ("e-know-csubj", "know", "knew",
             (("m-parents-asserted", "nsubj"),), "asserted"),
        ),
    )
    tokens = tuple(
        replace(
            token, upos="VERB",
            morphology=(
                "VerbForm=Part|Voice=Pass" if token.surface == "asserted"
                else "VerbForm=Fin" if token.surface == "knew"
                else token.morphology
            ),
        )
        if token.surface in {"asserted", "knew"} else token
        for token in _tokens(text)
    )

    document = compose_document([meaning], token_sequences=[tokens])

    assert any(
        item.relation == "clausal_subject_candidate"
        and item.source_event_id == "e-assert-csubj"
        and item.target_event_id == "e-know-csubj"
        and item.marker == "that"
        for item in document.clause_links
    )



def test_nominal_acl_link_keeps_the_noun_head_separate_from_matrix_event():
    text = "The difficulties in acquiring grammar remain."
    meaning = _meaning(
        "u-nominal-acl-head",
        text,
        unresolved_mentions=(("m-difficulties-acl", "difficulties"),
                             ("m-grammar-acl", "grammar")),
        event_specs=(
            ("e-remain-acl", "remain", "remain",
             (("m-difficulties-acl", "nsubj"),), "asserted"),
            ("e-acquire-acl", "acquire", "acquiring",
             (("m-grammar-acl", "obj"),), "asserted"),
        ),
    )
    difficulty_mention = next(
        item for item in meaning.mentions
        if item.mention_id == "m-difficulties-acl"
    )
    head_start = text.index("difficulties")
    head_end = head_start + len("difficulties")
    meaning = replace(
        meaning,
        mentions=tuple(
            replace(item, head_start=head_start, head_end=head_end)
            if item.mention_id == difficulty_mention.mention_id else item
            for item in meaning.mentions
        ),
    )
    raw_tokens = _tokens(text)
    difficulty_token = next(item for item in raw_tokens if item.surface == "difficulties")
    acquiring_token = next(item for item in raw_tokens if item.surface == "acquiring")
    remain_token = next(item for item in raw_tokens if item.surface == "remain")
    dependency_evidence = (
        MeaningEvidence(
            evidence_id="ev-difficulties-governed-by-remain",
            kind="grammatical_argument",
            value="nsubj;test;no_marker",
            source="wise_v18_dependency_hypothesis",
            confidence=0.95,
            start=difficulty_token.start,
            end=difficulty_token.end,
            source_ref=f"doc:sentence:head:{remain_token.index}",
        ),
        MeaningEvidence(
            evidence_id="ev-acquiring-acl-of-difficulties",
            kind="grammatical_argument",
            value="acl;test;no_marker",
            source="wise_v18_dependency_hypothesis",
            confidence=0.95,
            start=acquiring_token.start,
            end=acquiring_token.end,
            source_ref=f"doc:sentence:head:{difficulty_token.index}",
        ),
    )
    meaning = replace(meaning, evidence=dependency_evidence)
    tokens = tuple(
        replace(token, upos="VERB", morphology="VerbForm=Ger")
        if token.surface == "acquiring"
        else replace(token, upos="VERB", morphology="VerbForm=Fin")
        if token.surface == "remain" else token
        for token in _tokens(text)
    )

    document = compose_document([meaning], token_sequences=[tokens])

    link = next(
        item for item in document.clause_links
        if item.relation == "nominal_acl_candidate"
    )
    assert link.source_event_id == "e-remain-acl"
    assert link.target_event_id == "e-acquire-acl"
    assert link.source_mention_id == "m-difficulties-acl"
    assert link.marker == ""
    assert link.confidence >= 0.50


def test_reduced_relative_link_preserves_nominal_head_mention():
    text = "The students arriving early were admitted."
    meaning = _meaning(
        "u-reduced-relative-nominal-head",
        text,
        unresolved_mentions=(("m-students-relative-head", "students"),),
        event_specs=(
            ("e-arrive-relative-head", "arrive", "arriving",
             (("m-students-relative-head", "nsubj"),), "asserted"),
            ("e-admit-relative-head", "admit", "admitted",
             (("m-students-relative-head", "nsubj"),), "asserted"),
        ),
    )

    document = compose_document([meaning], token_sequences=[_tokens(text)])

    link = next(
        item for item in document.clause_links
        if item.relation == "relative_clause_candidate"
        and item.source_event_id == "e-admit-relative-head"
        and item.target_event_id == "e-arrive-relative-head"
    )
    assert link.source_mention_id == "m-students-relative-head"



def _dependency_evidence(text, child_surface, parent_surface, relation, evidence_id):
    tokens = _tokens(text)
    child = next(item for item in tokens if item.surface == child_surface)
    parent = next(item for item in tokens if item.surface == parent_surface)
    return MeaningEvidence(
        evidence_id=evidence_id,
        kind="grammatical_argument",
        value=f"{relation};unit-test;no_marker",
        source="wise_v18_dependency_hypothesis",
        confidence=0.96,
        start=child.start,
        end=child.end,
        source_ref=f"doc:sentence:head:{parent.index}",
    )


def test_explicit_advcl_dependency_overrides_infinitival_xcomp_guess():
    text = "The studies were designed to investigate the effects."
    meaning = _meaning(
        "u-direct-advcl",
        text,
        unresolved_mentions=(("m-studies-direct-advcl", "studies"),
                             ("m-effects-direct-advcl", "effects")),
        event_specs=(
            ("e-design-direct-advcl", "design", "designed",
             (("m-studies-direct-advcl", "nsubj"),), "asserted"),
            ("e-investigate-direct-advcl", "investigate", "investigate",
             (("m-effects-direct-advcl", "obj"),), "asserted"),
        ),
    )
    tokens = tuple(
        replace(
            token,
            upos="AUX" if token.surface == "were" else
                 "VERB" if token.surface in {"designed", "investigate"} else token.upos,
            morphology=(
                "VerbForm=Fin" if token.surface == "were"
                else "VerbForm=Part|Voice=Pass" if token.surface == "designed"
                else "VerbForm=Inf" if token.surface == "investigate"
                else token.morphology
            ),
        )
        for token in _tokens(text)
    )
    meaning = replace(
        meaning,
        evidence=(
            _dependency_evidence(
                text, "investigate", "designed", "advcl",
                "ev-investigate-direct-advcl",
            ),
        ),
    )

    document = compose_document([meaning], token_sequences=[tokens])

    assert any(
        item.relation == "adverbial_dependency_candidate"
        and item.source_event_id == "e-design-direct-advcl"
        and item.target_event_id == "e-investigate-direct-advcl"
        for item in document.clause_links
    )
    assert not any(
        item.relation == "infinitival_complement_candidate"
        and item.source_event_id == "e-design-direct-advcl"
        and item.target_event_id == "e-investigate-direct-advcl"
        for item in document.clause_links
    )


def test_explicit_parataxis_dependency_creates_clause_link():
    text = "Alice arrived, Bob left."
    meaning = _meaning(
        "u-direct-parataxis",
        text,
        unresolved_mentions=(("m-alice-direct-parataxis", "Alice"),
                             ("m-bob-direct-parataxis", "Bob")),
        event_specs=(
            ("e-arrive-direct-parataxis", "arrive", "arrived",
             (("m-alice-direct-parataxis", "nsubj"),), "asserted"),
            ("e-leave-direct-parataxis", "leave", "left",
             (("m-bob-direct-parataxis", "nsubj"),), "asserted"),
        ),
    )
    tokens = tuple(
        replace(token, upos="VERB", morphology="VerbForm=Fin")
        if token.surface in {"arrived", "left"} else token
        for token in _tokens(text)
    )
    meaning = replace(
        meaning,
        evidence=(
            _dependency_evidence(
                text, "left", "arrived", "parataxis",
                "ev-left-direct-parataxis",
            ),
        ),
    )

    document = compose_document([meaning], token_sequences=[tokens])

    assert any(
        item.relation == "paratactic_dependency_candidate"
        and item.source_event_id == "e-arrive-direct-parataxis"
        and item.target_event_id == "e-leave-direct-parataxis"
        for item in document.clause_links
    )


def test_explicit_csubj_dependency_creates_clause_link():
    text = "To fix them requires sophisticated computers."
    meaning = _meaning(
        "u-direct-csubj",
        text,
        unresolved_mentions=(("m-them-direct-csubj", "them"),),
        event_specs=(
            ("e-fix-direct-csubj", "fix", "fix",
             (("m-them-direct-csubj", "obj"),), "asserted"),
            ("e-require-direct-csubj", "require", "requires", (), "asserted"),
        ),
    )
    tokens = tuple(
        replace(
            token,
            upos="VERB",
            morphology="VerbForm=Inf" if token.surface == "fix"
            else "VerbForm=Fin" if token.surface == "requires"
            else token.morphology,
        )
        if token.surface in {"fix", "requires"} else token
        for token in _tokens(text)
    )
    meaning = replace(
        meaning,
        evidence=(
            replace(
                _dependency_evidence(
                    text, "fix", "requires", "csubj",
                    "ev-fix-direct-csubj",
                ),
                kind="grammatical_clause",
            ),
        ),
    )

    document = compose_document([meaning], token_sequences=[tokens])

    assert any(
        item.relation == "clausal_subject_candidate"
        and item.source_event_id == "e-require-direct-csubj"
        and item.target_event_id == "e-fix-direct-csubj"
        for item in document.clause_links
    )


def test_nominal_acl_requires_explicit_acl_dependency_evidence():
    text = "The studies include the people working there."
    meaning = _meaning(
        "u-no-proximity-only-acl",
        text,
        unresolved_mentions=(("m-studies-no-proximity", "studies"),
                             ("m-people-no-proximity", "people")),
        event_specs=(
            ("e-include-no-proximity", "include", "include",
             (("m-studies-no-proximity", "nsubj"),), "asserted"),
            ("e-work-no-proximity", "work", "working",
             (("m-people-no-proximity", "nsubj"),), "asserted"),
        ),
    )
    tokens = tuple(
        replace(token, upos="VERB", morphology="VerbForm=Fin")
        if token.surface == "include"
        else replace(token, upos="VERB", morphology="VerbForm=Ger")
        if token.surface == "working" else token
        for token in _tokens(text)
    )

    document = compose_document([meaning], token_sequences=[tokens])

    assert not any(
        item.relation == "nominal_acl_candidate"
        for item in document.clause_links
    )



def test_composer_consumes_separate_grammatical_clause_evidence():
    text = "Researchers examined the effects while students arrived."
    meaning = _meaning(
        "u-clause-evidence-channel",
        text,
        unresolved_mentions=(("m-effects-clause-evidence", "effects"),
                             ("m-students-clause-evidence", "students")),
        event_specs=(
            ("e-examine-clause-evidence", "examine", "examined",
             (("m-effects-clause-evidence", "obj"),), "asserted"),
            ("e-arrive-clause-evidence", "arrive", "arrived",
             (("m-students-clause-evidence", "nsubj"),), "asserted"),
        ),
    )
    tokens = tuple(
        replace(token, upos="VERB", morphology="VerbForm=Fin")
        if token.surface in {"examined", "arrived"} else token
        for token in _tokens(text)
    )
    clause_evidence = replace(
        _dependency_evidence(
            text, "arrived", "examined", "advcl",
            "ev-arrived-grammatical-clause",
        ),
        kind="grammatical_clause",
    )
    meaning = replace(meaning, evidence=(clause_evidence,))

    document = compose_document([meaning], token_sequences=[tokens])

    assert any(
        item.relation == "adverbial_dependency_candidate"
        and item.source_event_id == "e-examine-clause-evidence"
        and item.target_event_id == "e-arrive-clause-evidence"
        for item in document.clause_links
    )



def test_clause_linker_rejects_advcl_target_that_is_also_case_dependent():
    text = "Researchers found including students."
    meaning = _meaning(
        "u-clause-target-case-role",
        text,
        unresolved_mentions=(("m-researchers-case-target", "Researchers"),
                             ("m-students-case-target", "students")),
        event_specs=(
            ("e-find-case-target", "find", "found",
             (("m-researchers-case-target", "nsubj"),), "asserted"),
            ("e-include-case-target", "include", "including",
             (("m-students-case-target", "obj"),), "asserted"),
        ),
    )
    clause_evidence = replace(
        _dependency_evidence(
            text, "including", "found", "advcl",
            "ev-including-advcl-target",
        ),
        kind="grammatical_clause",
    )
    case_evidence = _dependency_evidence(
        text, "including", "students", "case",
        "ev-including-case-target",
    )
    meaning = replace(meaning, evidence=(clause_evidence, case_evidence))
    tokens = tuple(
        replace(token, upos="VERB", morphology="VerbForm=Fin")
        if token.surface == "found"
        else replace(token, upos="VERB", morphology="VerbForm=Ger")
        if token.surface == "including" else token
        for token in _tokens(text)
    )

    document = compose_document([meaning], token_sequences=[tokens])

    assert not any(
        item.relation == "adverbial_dependency_candidate"
        and item.target_event_id == "e-include-case-target"
        for item in document.clause_links
    )



def test_nominal_acl_does_not_attach_to_auxiliary_only_matrix_event():
    text = "We are aware of six studies designed to investigate the effects."
    meaning = _meaning(
        "u-acl-copular-no-lexical-governor",
        text,
        unresolved_mentions=(("m-studies-copular-acl", "studies"),
                             ("m-effects-copular-acl", "effects")),
        event_specs=(
            ("e-aware-copular-acl", "be", "are", (), "asserted"),
            ("e-design-copular-acl", "design", "designed",
             (("m-studies-copular-acl", "nsubj"),), "asserted"),
            ("e-investigate-copular-acl", "investigate", "investigate",
             (("m-effects-copular-acl", "obj"),), "asserted"),
        ),
    )
    tokens = tuple(
        replace(
            token,
            upos="AUX" if token.surface == "are" else
                 "VERB" if token.surface in {"designed", "investigate"} else token.upos,
            morphology=(
                "VerbForm=Fin" if token.surface == "are"
                else "VerbForm=Part" if token.surface == "designed"
                else "VerbForm=Inf" if token.surface == "investigate"
                else token.morphology
            ),
        )
        for token in _tokens(text)
    )
    acl_evidence = replace(
        _dependency_evidence(
            text, "designed", "studies", "acl",
            "ev-designed-studies-acl",
        ),
        kind="grammatical_clause",
    )
    nsubj_evidence = _dependency_evidence(
        text, "studies", "are", "nsubj",
        "ev-studies-are-nsubj",
    )
    meaning = replace(meaning, evidence=(acl_evidence, nsubj_evidence))

    document = compose_document([meaning], token_sequences=[tokens])

    assert not any(
        item.relation == "nominal_acl_candidate"
        and item.source_event_id == "e-aware-copular-acl"
        and item.target_event_id == "e-design-copular-acl"
        for item in document.clause_links
    )



def test_complement_marker_does_not_attach_matrix_verb_to_acl_participle():
    text = (
        "Studies suggest that, despite the difficulties in acquiring "
        "grammar, adult learners approximate outcomes."
    )
    meaning = _meaning(
        "u-ccomp-acl-intervening-phrase",
        text,
        unresolved_mentions=(("m-difficulties-ccomp", "difficulties"),
                             ("m-grammar-ccomp", "grammar"),
                             ("m-learners-ccomp", "adult learners")),
        event_specs=(
            ("e-suggest-ccomp", "suggest", "suggest", (), "asserted"),
            ("e-acquire-acl", "acquire", "acquiring",
             (("m-grammar-ccomp", "obj"),), "asserted"),
            ("e-approximate-ccomp", "approximate", "approximate",
             (("m-learners-ccomp", "nsubj"),), "asserted"),
        ),
    )
    tokens = tuple(
        replace(
            token,
            upos="VERB" if token.surface.casefold() in {"suggest", "acquiring", "approximate"} else token.upos,
            morphology=(
                "VerbForm=Fin" if token.surface.casefold() == "suggest"
                else "VerbForm=Ger" if token.surface.casefold() == "acquiring"
                else "VerbForm=Fin" if token.surface.casefold() == "approximate"
                else token.morphology
            ),
        )
        for token in _tokens(text)
    )
    acl_evidence = replace(
        _dependency_evidence(
            text, "acquiring", "difficulties", "acl",
            "ev-acquiring-acl-ccomp-test",
        ),
        kind="grammatical_clause",
    )
    meaning = replace(meaning, evidence=(acl_evidence,))

    document = compose_document([meaning], token_sequences=[tokens])

    assert not any(
        item.relation == "complement_clause_candidate"
        and item.source_event_id == "e-suggest-ccomp"
        and item.target_event_id == "e-acquire-acl"
        for item in document.clause_links
    )



def test_nominal_acl_dependency_path_does_not_require_entity_mention():
    text = "The learners can approximate despite the difficulties in acquiring grammar."
    meaning = _meaning(
        "u-acl-no-ner-mention",
        text,
        unresolved_mentions=(("m-learners-no-ner-acl", "learners"),
                             ("m-grammar-no-ner-acl", "grammar")),
        event_specs=(
            ("e-approximate-no-ner-acl", "approximate", "approximate",
             (("m-learners-no-ner-acl", "nsubj"),), "asserted"),
            ("e-acquire-no-ner-acl", "acquire", "acquiring",
             (("m-grammar-no-ner-acl", "obj"),), "asserted"),
        ),
    )
    tokens = tuple(
        replace(
            token,
            upos="AUX" if token.surface == "can" else
                 "VERB" if token.surface in {"approximate", "acquiring"} else token.upos,
            morphology=(
                "VerbForm=Fin" if token.surface == "can"
                else "VerbForm=Inf" if token.surface == "approximate"
                else "VerbForm=Ger" if token.surface == "acquiring"
                else token.morphology
            ),
        )
        for token in _tokens(text)
    )
    acl_evidence = replace(
        _dependency_evidence(
            text, "acquiring", "difficulties", "acl",
            "ev-acquiring-no-ner-acl",
        ),
        kind="grammatical_clause",
    )
    nominal_governor_evidence = _dependency_evidence(
        text, "difficulties", "approximate", "obl",
        "ev-difficulties-no-ner-governor",
    )
    meaning = replace(
        meaning,
        evidence=(acl_evidence, nominal_governor_evidence),
    )

    document = compose_document([meaning], token_sequences=[tokens])

    link = next(
        item for item in document.clause_links
        if item.relation == "nominal_acl_candidate"
        and item.source_event_id == "e-approximate-no-ner-acl"
        and item.target_event_id == "e-acquire-no-ner-acl"
    )
    assert link.source_mention_id is None
    assert link.confidence >= 0.50


def test_temporal_marker_abstains_when_nearest_candidate_has_no_subject():
    text = (
        "The studies tested learners after years of exposure, "
        "mainly on paradigms meant to target grammar."
    )
    meaning = _meaning(
        "u-temporal-nearest-acl-target",
        text,
        unresolved_mentions=(("m-learners-temporal", "learners"),
                             ("m-paradigms-temporal", "paradigms")),
        event_specs=(
            ("e-test-temporal", "test", "tested",
             (("m-learners-temporal", "obj"),), "asserted"),
            ("e-mean-temporal", "mean", "meant",
             (("m-paradigms-temporal", "nsubj"),), "asserted"),
        ),
    )
    tokens = tuple(
        replace(token, morphology="VerbForm=Fin")
        if token.surface in {"tested", "meant"} else token
        for token in _tokens(text)
    )
    document = compose_document([meaning], token_sequences=[tokens])

    assert not any(
        item.relation == "temporal_clause_candidate"
        and item.source_event_id == "e-test-temporal"
        and item.target_event_id == "e-mean-temporal"
        for item in document.clause_links
    )



def test_nominal_acl_uses_bounded_subject_fallback_when_pp_governor_is_not_projected():
    text = (
        "Despite the difficulties in acquiring L2 grammar, "
        "adult learners can approximate native-like levels."
    )
    meaning = _meaning(
        "u-acl-bounded-subject-fallback",
        text,
        unresolved_mentions=(
            ("m-difficulties-fallback", "difficulties"),
            ("m-grammar-fallback", "grammar"),
            ("m-learners-fallback", "adult learners"),
            ("m-levels-fallback", "native-like levels"),
        ),
        event_specs=(
            ("e-acquire-fallback", "acquire", "acquiring",
             (("m-grammar-fallback", "obj"),), "asserted"),
            ("e-approximate-fallback", "approximate", "approximate",
             (("m-learners-fallback", "nsubj"),
              ("m-levels-fallback", "obj")), "asserted"),
        ),
    )
    tokens = tuple(
        replace(
            token,
            upos="VERB" if token.surface in {"acquiring", "approximate"} else token.upos,
            morphology=(
                "VerbForm=Ger" if token.surface == "acquiring"
                else "VerbForm=Inf" if token.surface == "approximate"
                else token.morphology
            ),
        )
        for token in _tokens(text)
    )
    acl_evidence = replace(
        _dependency_evidence(
            text, "acquiring", "difficulties", "acl",
            "ev-acquiring-bounded-acl",
        ),
        kind="grammatical_clause",
    )
    meaning = replace(meaning, evidence=(acl_evidence,))

    document = compose_document([meaning], token_sequences=[tokens])

    link = next(
        item for item in document.clause_links
        if item.relation == "nominal_acl_candidate"
        and item.source_event_id == "e-approximate-fallback"
        and item.target_event_id == "e-acquire-fallback"
    )
    evidence = next(
        item for item in document.evidence
        if item.evidence_id in link.evidence_ids
    )
    assert evidence.kind == "nominal_acl_bounded_subject_path"
    assert link.confidence <= 0.56
