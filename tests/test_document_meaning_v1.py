import pytest

from wise_n.document_meaning_v1 import DocumentMeaning, compose_document, reason_document
from wise_n.utterance_meaning_v1 import (
    EventFrame, MeaningMention, PredicateNode, RoleAssignment, UtteranceMeaning,
)


def _mention(identifier, surface, start, end, kind="entity"):
    return MeaningMention(
        mention_id=identifier, surface=surface, start=start, end=end,
        mention_type=kind,
    )


def _utterance(identifier, text, mentions=(), predicates=(), events=()):
    return UtteranceMeaning(
        utterance_id=identifier, text=text, mentions=tuple(mentions),
        predicates=tuple(predicates), events=tuple(events),
    )


def test_document_coreference_is_candidate_only_and_cross_utterance():
    first = _utterance("u1", "Ruth arrived.", (_mention("m-ruth", "Ruth", 0, 4),))
    second = _utterance("u2", "She waited.", (_mention("m-she", "She", 0, 3),))
    document = compose_document((first, second), document_id="doc-1")

    assert len(document.discourse_references) == 1
    link = document.discourse_references[0]
    assert (link.source_utterance_id, link.source_mention_id) == ("u2", "m-she")
    assert (link.target_utterance_id, link.target_mention_id) == ("u1", "m-ruth")
    assert link.status == "candidate"
    assert not document.executable
    assert document.discourse_references[0].evidence_ids


def test_document_coreference_preserves_multiple_antecedent_candidates():
    first = _utterance("u1", "Ruth called Ben.", (
        _mention("m-ruth", "Ruth", 0, 4),
        _mention("m-ben", "Ben", 12, 15),
    ))
    second = _utterance("u2", "She answered.", (_mention("m-she", "She", 0, 3),))
    document = compose_document((first, second))

    assert len(document.discourse_references) == 2
    assert {item.target_mention_id for item in document.discourse_references} == {
        "m-ruth", "m-ben"
    }
    assert {item.rank for item in document.discourse_references} == {1, 2}
    assert all(item.status == "candidate" for item in document.discourse_references)


def test_document_clause_composition_retains_event_links_and_connective():
    text = "Ruth left because Ben called."
    mentions = (
        _mention("m-left", "left", 5, 9, "predicate"),
        _mention("m-called", "called", 22, 28, "predicate"),
    )
    predicates = (
        PredicateNode("p-left", "leave", mention_id="m-left"),
        PredicateNode("p-call", "call", mention_id="m-called"),
    )
    events = (
        EventFrame("e-left", "p-left", ()),
        EventFrame("e-call", "p-call", ()),
    )
    meaning = _utterance("u1", text, mentions, predicates, events)
    document = compose_document((meaning,))

    assert len(document.clauses) == 2
    assert document.clauses[0].parent_clause_id is None
    assert document.clauses[1].parent_clause_id == document.clauses[0].clause_id
    assert document.clauses[1].relation == "cause"
    assert document.clauses[1].connective == "because"
    assert document.clauses[1].evidence_ids


def test_speech_act_and_quote_boundaries_are_evidence_backed_candidates():
    meaning = _utterance("u1", 'Ruth said, "Wait!"')
    document = compose_document((meaning,))

    assert document.speech_acts[0].act == "exclamation"
    assert document.speech_acts[0].status == "candidate"
    assert len(document.quote_boundaries) == 1
    quote = document.quote_boundaries[0]
    assert meaning.text[quote.start:quote.end] == '"Wait!"'
    assert quote.evidence_ids


def test_unresolved_pronoun_and_plural_agreement_do_not_force_a_link():
    singular = _utterance("u1", "Ruth arrived.", (_mention("m-ruth", "Ruth", 0, 4),))
    plural_pronoun = _utterance("u2", "They waited.", (_mention("m-they", "They", 0, 4),))
    document = compose_document((singular, plural_pronoun))

    assert document.discourse_references == ()
    assert any(item.kind == "unresolved_anaphora" for item in document.evidence)


def test_document_meaning_roundtrip_is_json_ready():
    meaning = _utterance("u1", "Ruth arrived.", (_mention("m-ruth", "Ruth", 0, 4),))
    document = compose_document((meaning,))
    payload = document.to_dict()
    assert payload["schema"] == "WISE.DocumentMeaning.v1"
    assert payload["utterances"][0]["utterance_id"] == "u1"
    assert DocumentMeaning.from_dict(payload) == document



def test_document_reasoning_reuses_shared_utterance_reasoner_without_cross_sentence_promotion():
    first = _utterance("u1", "Ruth arrived.")
    second = _utterance("u2", "She waited.")
    document = compose_document((first, second))

    class FakeReasoner:
        def reason(self, meaning):
            return {"utterance_id": meaning.utterance_id, "executable": False}

    result = reason_document(document, FakeReasoner())
    assert [item[0] for item in result.utterance_results] == ["u1", "u2"]
    assert result.cross_utterance_inference_enabled is False
    assert result.executable is False



def test_document_coreference_tracks_earlier_mentions_within_same_sentence():
    meaning = _utterance("u1", "Ruth told Ben she left.", (
        _mention("m-ruth", "Ruth", 0, 4),
        _mention("m-ben", "Ben", 10, 13),
        _mention("m-she", "she", 14, 17),
    ))
    document = compose_document((meaning,))

    links = [item for item in document.discourse_references
             if item.source_mention_id == "m-she"]
    assert {item.target_mention_id for item in links} == {"m-ruth", "m-ben"}
    assert all(item.status == "candidate" for item in links)



def test_document_paragraph_boundaries_are_preserved_and_evidence_backed():
    first = _utterance("u1", "Ruth arrived.")
    second = _utterance("u2", "She waited.")
    third = _utterance("u3", "Then she left.")
    document = compose_document((first, second, third), paragraph_breaks=(2,))

    assert [item.utterance_ids for item in document.paragraphs] == [
        ("u1", "u2"), ("u3",)
    ]
    assert all(item.evidence_ids for item in document.paragraphs)
    assert DocumentMeaning.from_dict(document.to_dict()) == document


def test_document_rejects_invalid_paragraph_breaks():
    first = _utterance("u1", "Ruth arrived.")
    second = _utterance("u2", "She waited.")
    with pytest.raises(ValueError, match="paragraph breaks"):
        compose_document((first, second), paragraph_breaks=(2,))



def test_document_candidate_ranking_uses_predicate_participant_prominence():
    mentions = (
        _mention("m-ruth", "Ruth", 0, 4),
        _mention("m-called", "called", 5, 11, "predicate"),
        _mention("m-ben", "Ben", 12, 15),
    )
    predicates = (PredicateNode("p-call", "call", mention_id="m-called"),)
    events = (EventFrame(
        "e-call", "p-call", (
            RoleAssignment("m-ruth", "Agent", "nsubj"),
            RoleAssignment("m-ben", "Patient", "obj"),
        )
    ),)
    first = _utterance("u1", "Ruth called Ben.", mentions, predicates, events)
    second = _utterance("u2", "She answered.", (_mention("m-she", "She", 0, 3),))
    document = compose_document((first, second))

    links = sorted(document.discourse_references, key=lambda item: item.rank)
    assert [item.target_mention_id for item in links] == ["m-ruth", "m-ben"]
    evidence = {item.evidence_id: item.value for item in document.evidence}
    assert "target_role=nsubj" in evidence[links[0].evidence_ids[0]]
    assert "not_a_probability" in evidence[links[0].evidence_ids[0]]
    assert all(item.status == "candidate" for item in links)



def test_document_preserves_salient_cross_paragraph_focus_candidates():
    def subject_utterance(uid, name):
        mentions = (
            _mention(f"m-{name.lower()}", name, 0, len(name)),
            _mention(f"m-{name.lower()}-verb", "arrived", len(name) + 1, len(name) + 8, "predicate"),
        )
        predicates = (PredicateNode(
            f"p-{name.lower()}", "arrive", mention_id=f"m-{name.lower()}-verb"
        ),)
        events = (EventFrame(
            f"e-{name.lower()}", f"p-{name.lower()}", (
                RoleAssignment(f"m-{name.lower()}", "Agent", "nsubj"),
            )
        ),)
        return _utterance(
            uid, f"{name} arrived.", mentions, predicates, events
        )

    prior = tuple(
        subject_utterance(f"u-{name.lower()}", name)
        for name in ("Ruth", "Ben", "Milo", "Nora", "Zoe", "Ava", "Leo")
    )
    pronoun = _utterance(
        "u-she", "She waited.", (_mention("m-she", "She", 0, 3),)
    )
    document = compose_document((*prior, pronoun), paragraph_breaks=(1,))

    links = [
        item for item in document.discourse_references
        if item.source_mention_id == "m-she"
    ]
    assert len(links) <= 7
    assert any(item.target_mention_id == "m-ruth" for item in links)
    evidence = {item.evidence_id: item.value for item in document.evidence}
    ruth_link = next(item for item in links if item.target_mention_id == "m-ruth")
    assert "focus=paragraph_memory" in evidence[ruth_link.evidence_ids[0]]
    assert all(item.status == "candidate" for item in links)


def test_document_adds_candidate_only_cataphora_across_an_overt_clause_boundary():
    text = "Before she spoke, Mary left."
    mentions = (
        _mention("m-she", "she", 7, 10),
        _mention("m-spoke", "spoke", 11, 16, "predicate"),
        _mention("m-mary", "Mary", 18, 22),
        _mention("m-left", "left", 23, 27, "predicate"),
    )
    predicates = (
        PredicateNode("p-speak", "speak", mention_id="m-spoke"),
        PredicateNode("p-leave", "leave", mention_id="m-left"),
    )
    events = (
        EventFrame("e-speak", "p-speak", (
            RoleAssignment("m-she", "Agent", "nsubj"),
        )),
        EventFrame("e-leave", "p-leave", (
            RoleAssignment("m-mary", "Agent", "nsubj"),
        )),
    )
    meaning = _utterance("u1", text, mentions, predicates, events)
    document = compose_document((meaning,))

    links = [
        item for item in document.discourse_references
        if item.source_mention_id == "m-she"
    ]
    assert len(links) == 1
    assert links[0].target_mention_id == "m-mary"
    assert links[0].relation == "cataphora_candidate"
    assert links[0].status == "candidate"
    evidence = {item.evidence_id: item.value for item in document.evidence}
    assert "direction=future" in evidence[links[0].evidence_ids[0]]
    assert not document.executable


def test_document_does_not_guess_cataphora_without_clause_boundary_and_subject_evidence():
    text = "She met Mary."
    mentions = (
        _mention("m-she", "She", 0, 3),
        _mention("m-met", "met", 4, 7, "predicate"),
        _mention("m-mary", "Mary", 8, 12),
    )
    predicates = (PredicateNode("p-meet", "meet", mention_id="m-met"),)
    events = (EventFrame("e-meet", "p-meet", (
        RoleAssignment("m-she", "Agent", "nsubj"),
        RoleAssignment("m-mary", "Patient", "obj"),
    )),)
    meaning = _utterance("u1", text, mentions, predicates, events)
    document = compose_document((meaning,))

    assert document.discourse_references == ()
    assert any(item.kind == "unresolved_anaphora" for item in document.evidence)




def test_document_candidate_ranker_changes_order_without_selecting_identity():
    from wise_n.document_meaning_v1 import CANDIDATE_RANKER_FEATURES

    mentions = (
        _mention("m-ruth", "Ruth", 0, 4),
        _mention("m-called", "called", 5, 11, "predicate"),
        _mention("m-ben", "Ben", 12, 15),
    )
    predicates = (PredicateNode("p-call", "call", mention_id="m-called"),)
    events = (EventFrame("e-call", "p-call", (
        RoleAssignment("m-ruth", "Agent", "nsubj"),
        RoleAssignment("m-ben", "Patient", "obj"),
    )),)
    first = _utterance("u1", "Ruth called Ben.", mentions, predicates, events)
    second = _utterance("u2", "She answered.", (_mention("m-she", "She", 0, 3),))
    weights = {name: 0.0 for name in CANDIDATE_RANKER_FEATURES}
    weights["object_role"] = 8.0
    weights["subject_role"] = -8.0
    ranker = {"schema": "WISE.DocumentCandidateRanker.v1", "weights": weights}

    document = compose_document((first, second), candidate_ranker=ranker)
    links = sorted(
        (item for item in document.discourse_references
         if item.source_mention_id == "m-she"),
        key=lambda item: item.rank,
    )

    assert [item.target_mention_id for item in links] == ["m-ben", "m-ruth"]
    assert all(item.status == "candidate" for item in links)
    assert document.executable is False


def test_document_candidate_budget_can_expand_for_offline_diagnostics_only():
    text = "Ruth Ben Milo Nora Zoe Ava Leo Mia."
    names = ("Ruth", "Ben", "Milo", "Nora", "Zoe", "Ava", "Leo", "Mia")
    mentions = tuple(
        _mention(f"m-{name.lower()}", name, text.index(name), text.index(name) + len(name))
        for name in names
    )
    first = _utterance("u1", text, mentions)
    second = _utterance("u2", "She waited.", (_mention("m-she", "She", 0, 3),))

    device_document = compose_document((first, second))
    diagnostic_document = compose_document(
        (first, second), candidate_budget=128, offline_diagnostics=True
    )
    device_links = [
        item for item in device_document.discourse_references
        if item.source_mention_id == "m-she"
    ]
    diagnostic_links = [
        item for item in diagnostic_document.discourse_references
        if item.source_mention_id == "m-she"
    ]

    assert len(device_links) <= 7
    assert len(diagnostic_links) == 8
    assert all(item.status == "candidate" for item in diagnostic_links)


def test_document_candidate_ranker_rejects_invalid_weight_payload():
    with pytest.raises(ValueError, match="feature schema"):
        compose_document(
            (_utterance("u1", "Ruth arrived."),),
            candidate_ranker={
                "schema": "WISE.DocumentCandidateRanker.v1",
                "weights": {"bias": 1.0},
            },
        )


def test_document_uses_surface_subject_evidence_when_parser_role_is_missing():
    text = "Before she spoke, Mary left."
    mentions = (
        _mention("m-she", "she", 7, 10),
        _mention("m-spoke", "spoke", 11, 16, "predicate"),
        _mention("m-mary", "Mary", 18, 22),
        _mention("m-left", "left", 23, 27, "predicate"),
    )
    predicates = (
        PredicateNode("p-speak", "speak", mention_id="m-spoke"),
        PredicateNode("p-leave", "leave", mention_id="m-left"),
    )
    events = (
        EventFrame("e-speak", "p-speak", ()),
        EventFrame("e-leave", "p-leave", ()),
    )
    meaning = _utterance("u1", text, mentions, predicates, events)
    document = compose_document((meaning,))

    link = next(
        item for item in document.discourse_references
        if item.source_mention_id == "m-she"
    )
    assert link.target_mention_id == "m-mary"
    evidence = {item.evidence_id: item.value for item in document.evidence}
    assert "target_role=surface_subject_candidate" in evidence[link.evidence_ids[0]]
    assert link.status == "candidate"
    assert document.executable is False


def test_document_can_preserve_predicate_name_as_entity_candidate_with_later_subject_evidence():
    first_text = "Hope spoke."
    first = _utterance(
        "u1", first_text,
        (
            _mention("m-hope", "Hope", 0, 4, "predicate"),
            _mention("m-spoke", "spoke", 5, 10, "predicate"),
        ),
        (
            PredicateNode("p-hope", "hope", mention_id="m-hope"),
            PredicateNode("p-spoke", "speak", mention_id="m-spoke"),
        ),
        (
            EventFrame("e-hope", "p-hope", ()),
            EventFrame("e-spoke", "p-spoke", ()),
        ),
    )
    second = _utterance(
        "u2", "She left.",
        (_mention("m-she", "She", 0, 3),),
    )
    document = compose_document((first, second))

    links = [
        item for item in document.discourse_references
        if item.source_mention_id == "m-she"
    ]
    assert any(item.target_mention_id == "m-hope" for item in links)
    assert all(item.status == "candidate" for item in links)


def test_document_expanded_candidate_budget_requires_explicit_offline_mode():
    meaning = _utterance("u1", "Ruth arrived.")
    with pytest.raises(ValueError, match="offline_diagnostics=True"):
        compose_document((meaning,), candidate_budget=128)


def test_packaged_document_candidate_ranker_is_compact_and_loadable():
    from wise_n.document_meaning_v1 import (
        CANDIDATE_RANKER_FEATURES,
        load_default_document_candidate_ranker,
    )

    payload = load_default_document_candidate_ranker()
    assert payload["schema"] == "WISE.DocumentCandidateRanker.v1"
    assert set(payload["weights"]) == set(CANDIDATE_RANKER_FEATURES)
    assert payload["training_split"] == "development"
    assert payload["inference_policy"]["automatic_antecedent_selection"] is False
    assert payload["blend"] == 0.2
    assert payload["scope"] == "same_paragraph_only"


def test_document_candidate_evidence_records_default_ranker_provenance():
    first = _utterance(
        "u1", "Nora called Milo.",
        (
            _mention("m-nora", "Nora", 0, 4),
            _mention("m-called", "called", 5, 11, "predicate"),
            _mention("m-milo", "Milo", 12, 16),
        ),
        (PredicateNode("p-call", "call", mention_id="m-called"),),
        (EventFrame("e-call", "p-call", (
            RoleAssignment("m-nora", "Agent", "nsubj"),
            RoleAssignment("m-milo", "Patient", "obj"),
        )),),
    )
    second = _utterance(
        "u2", "She answered.", (_mention("m-she", "She", 0, 3),)
    )
    document = compose_document((first, second))
    link = next(
        item for item in document.discourse_references
        if item.source_mention_id == "m-she"
    )
    evidence = {item.evidence_id: item.value for item in document.evidence}
    assert "ranker=WISE.DocumentCandidateRanker.v1;blend=0.20;same_paragraph_only" in evidence[
        link.evidence_ids[0]
    ]


def test_document_ranker_does_not_change_cross_paragraph_priority():
    from wise_n.document_meaning_v1 import (
        CANDIDATE_RANKER_FEATURES,
        _candidate_priority,
    )

    features = {name: 0.0 for name in CANDIDATE_RANKER_FEATURES}
    features.update({
        "bias": 1.0,
        "recency": 0.4,
        "role_score": 0.1,
        "same_paragraph": 0.0,
        "paragraph_distance": 0.5,
        "subject_role": 1.0,
    })
    weights = {name: 0.0 for name in CANDIDATE_RANKER_FEATURES}
    weights["subject_role"] = 8.0

    baseline = _candidate_priority(features, None)
    ranked = _candidate_priority(features, weights, 0.2)
    assert ranked == baseline


def test_document_keeps_paragraph_focus_when_future_candidates_fill_slots():
    first = _utterance(
        "u1", "Ruth arrived.",
        (
            _mention("m-ruth", "Ruth", 0, 4),
            _mention("m-ruth-arrived", "arrived", 5, 12, "predicate"),
        ),
        (PredicateNode("p-ruth-arrive", "arrive", mention_id="m-ruth-arrived"),),
        (EventFrame("e-ruth-arrive", "p-ruth-arrive", (
            RoleAssignment("m-ruth", "Agent", "nsubj"),
        )),),
    )
    text = "Milo saw Ben and Zoe while Ava told Leo, she spoke, Mary left and Nora smiled."
    names = ("Milo", "saw", "Ben", "Zoe", "Ava", "told", "Leo", "she", "spoke", "Mary", "left", "Nora", "smiled")
    spans = {
        name: (text.index(name), text.index(name) + len(name))
        for name in names
    }
    mentions = (
        _mention("m-milo", "Milo", *spans["Milo"]),
        _mention("m-saw", "saw", *spans["saw"], "predicate"),
        _mention("m-ben", "Ben", *spans["Ben"]),
        _mention("m-zoe", "Zoe", *spans["Zoe"]),
        _mention("m-ava", "Ava", *spans["Ava"]),
        _mention("m-told", "told", *spans["told"], "predicate"),
        _mention("m-leo", "Leo", *spans["Leo"]),
        _mention("m-she", "she", *spans["she"]),
        _mention("m-spoke", "spoke", *spans["spoke"], "predicate"),
        _mention("m-mary", "Mary", *spans["Mary"]),
        _mention("m-left", "left", *spans["left"], "predicate"),
        _mention("m-nora", "Nora", *spans["Nora"]),
        _mention("m-smiled", "smiled", *spans["smiled"], "predicate"),
    )
    predicates = tuple(
        PredicateNode(f"p-{name}", lemma, mention_id=f"m-{name}")
        for name, lemma in (
            ("saw", "see"), ("told", "tell"), ("spoke", "speak"),
            ("left", "leave"), ("smiled", "smile"),
        )
    )
    events = (
        EventFrame("e-saw", "p-saw", (
            RoleAssignment("m-milo", "Agent", "nsubj"),
            RoleAssignment("m-ben", "Patient", "obj"),
        )),
        EventFrame("e-told", "p-told", (
            RoleAssignment("m-ava", "Agent", "nsubj"),
            RoleAssignment("m-leo", "Recipient", "iobj"),
        )),
        EventFrame("e-spoke", "p-spoke", (
            RoleAssignment("m-she", "Agent", "nsubj"),
        )),
        EventFrame("e-left", "p-left", (
            RoleAssignment("m-mary", "Agent", "nsubj"),
        )),
        EventFrame("e-smiled", "p-smiled", (
            RoleAssignment("m-nora", "Agent", "nsubj"),
        )),
    )
    second = _utterance("u2", text, mentions, predicates, events)
    document = compose_document((first, second), paragraph_breaks=(1,))

    she_links = [
        item for item in document.discourse_references
        if item.source_mention_id == "m-she"
    ]
    assert any(item.target_mention_id == "m-ruth" for item in she_links)
    assert len(she_links) <= 7
    assert all(item.status == "candidate" for item in she_links)
