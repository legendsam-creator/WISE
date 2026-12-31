from dataclasses import dataclass, replace
from typing import Tuple

import pytest

from wise_n.connection_learning_v18 import ConceptProfile
from wise_n.linguistic_connection_v18 import (
    AlignedMention,
    PreparedMention,
    PreparedSentence,
    SciERMention,
    SciERRecord,
)
from wise_n.linguistic_transfer_v17 import (
    ArgumentHypothesis,
    ClauseHypothesis,
    LinguisticTransferAnalysis,
    TransferToken,
)
from wise_n.utterance_meaning_adapter_v1 import (
    adapt_prepared_sentence,
    adapt_prepared_sentences,
)


@dataclass(frozen=True)
class EvidenceAtom:
    kind: str
    value: str
    source: str
    confidence: float
    document_id: str


@dataclass(frozen=True)
class ParticipantAnchor:
    participant_id: str
    label: str
    categories: frozenset[str]


@dataclass(frozen=True)
class InterpretationView:
    view_id: str
    predicate_id: str
    predicate_lemma: str
    participant_ids: Tuple[str, str]
    roles: Tuple[str, str]
    evidence: tuple[EvidenceAtom, ...]


@dataclass(frozen=True)
class LenticularCase:
    case_id: str
    document_id: str
    participants: Tuple[ParticipantAnchor, ParticipantAnchor]
    views: tuple[InterpretationView, ...]


def _prepared(sentence, mention_specs, arguments, *, doc="doc-1", sid="s-1"):
    raw_tokens = []
    cursor = 0
    for index, word in enumerate(sentence.split()):
        surface = word.strip(".,!?")
        start = sentence.index(surface, cursor)
        end = start + len(surface)
        cursor = end
        low = surface.casefold()
        pos = (
            "AUX" if low in {
                "am", "is", "are", "was", "were", "be", "been", "being",
                "do", "does", "did", "have", "has", "had", "can", "could",
                "may", "might", "must", "shall", "should", "will", "would",
            } else
            "VERB" if low in {
                "gave", "given", "study", "studying", "publish", "improve",
                "evaluate", "reviewed", "work", "worked", "working", "write",
                "wrote", "written", "eat", "eaten", "built", "said", "left",
                "stayed", "try", "go", "arrived",
            } else
            "CCONJ" if low in {"and", "but", "or"} else
            "SCONJ" if low in {"if", "unless", "because", "although", "when", "while", "provided"} else
            "ADV" if low in {"not", "never", "neither", "only", "just", "merely"} else
            "ADP" if low in {
                "about", "above", "across", "after", "against", "along", "among",
                "around", "as", "at", "before", "behind", "below", "beneath",
                "beside", "between", "beyond", "by", "despite", "down", "during",
                "for", "from", "in", "inside", "into", "near", "of", "off", "on",
                "onto", "out", "outside", "over", "past", "through", "throughout",
                "to", "toward", "towards", "under", "underneath", "until", "up",
                "upon", "via", "with", "within", "without",
            } else
            "DET" if low in {"a", "an", "the", "this", "that"} else
            "PROPN" if word[:1].isupper() else "NOUN"
        )
        lemma = {
            "gave": "give", "given": "give", "is": "be", "are": "be",
            "was": "be", "were": "be", "been": "be", "being": "be",
            "does": "do", "did": "do", "has": "have", "had": "have",
            "studying": "study", "studied": "study", "worked": "work",
            "working": "work", "wrote": "write", "written": "write",
            "eaten": "eat", "built": "build", "stayed": "stay",
            "arrived": "arrive", "said": "say", "left": "leave",
            "reviewed": "review",
        }.get(low, low)
        morphology = {
            "was": "past", "were": "past", "did": "past", "had": "past",
            "worked": "past", "studied": "past", "wrote": "past",
            "stayed": "past", "arrived": "past", "said": "past", "left": "past",
            "studying": "gerund", "working": "gerund",
            "given": "participle", "written": "participle", "eaten": "participle",
        }.get(low, "unspecified")
        raw_tokens.append(TransferToken(
            index, surface, lemma, pos, start, end, morphology, 0.96, 0.96
        ))

    raw_mentions = []
    prepared_mentions = []
    for index, (surface, entity_type, token_index) in enumerate(mention_specs):
        token = raw_tokens[token_index]
        mention = SciERMention(surface, entity_type, f"m{index}")
        profile = ConceptProfile(
            f"{doc}:{sid}:{mention.mention_id}",
            surface,
            frozenset({f"entity_type:{entity_type.casefold()}"}),
            ("test_entity_type_evidence",),
        )
        aligned = AlignedMention(
            mention, (token_index,), token.start, token.end, token_index
        )
        raw_mentions.append(mention)
        prepared_mentions.append(PreparedMention(aligned, profile))

    record = SciERRecord(doc, sid, sentence, tuple(raw_mentions), ())
    analysis = LinguisticTransferAnalysis(
        schema="WISE.LinguisticTransfer.v1",
        text=sentence,
        tokens=tuple(raw_tokens),
        arguments=tuple(arguments),
        features=(),
        morphology_coverage=1.0,
        pos_coverage=1.0,
        semantic_grounding_coverage=0.0,
    )
    prepared = PreparedSentence(
        record, analysis, tuple(prepared_mentions), (), {}
    )
    return prepared, raw_tokens, prepared_mentions


def _argument(head, child, relation, confidence=0.91, source="test_ud", marker=None):
    return ArgumentHypothesis(head, child, relation, confidence, source, marker)


def _lse_case(prepared, left_profile, right_profile, predicate_head, views, *, name="pair"):
    record = prepared.record
    participants = (
        ParticipantAnchor(left_profile.concept_id, left_profile.label, frozenset({"entity_type:person"})),
        ParticipantAnchor(right_profile.concept_id, right_profile.label, frozenset({"entity_type:person"})),
    )
    raw_predicate_id = (
        f"{record.document_id}:{record.sentence_id}:predicate:{predicate_head}"
    )
    fixed_views = tuple(
        InterpretationView(
            view_id=view_id,
            predicate_id=raw_predicate_id,
            predicate_lemma="give",
            participant_ids=(participants[0].participant_id, participants[1].participant_id),
            roles=roles,
            evidence=(EvidenceAtom(
                "test_view", view_id, "test_lse", 0.8, record.document_id
            ),),
        )
        for view_id, roles in views
    )
    return LenticularCase(
        f"{record.document_id}:{record.sentence_id}:{name}",
        record.document_id,
        participants,
        fixed_views,
    )


def test_active_sentence_preserves_exact_spans_and_grammatical_roles():
    sentence = "Ruth gave Ben a book."
    prepared, _, _ = _prepared(
        sentence,
        [("Ruth", "Person", 0), ("Ben", "Person", 2), ("book", "Object", 4)],
        [
            _argument(1, 0, "nsubj"),
            _argument(1, 2, "iobj"),
            _argument(1, 4, "obj"),
        ],
    )

    meaning = adapt_prepared_sentence(prepared)
    mention_lookup = {item.mention_id: item for item in meaning.mentions}

    assert meaning.text == sentence
    assert len(meaning.predicates) == 1
    assert meaning.predicates[0].lemma == "give"
    event = meaning.events[0]
    assert {
        (item.grammatical_role, mention_lookup[item.mention_id].surface)
        for item in event.participants
    } == {("nsubj", "Ruth"), ("iobj", "Ben"), ("obj", "book")}
    assert {item.semantic_role for item in event.participants} == {"unresolved"}
    for mention in meaning.mentions:
        assert sentence[mention.start:mention.end] == mention.surface
    assert meaning.executable is False


def test_passive_alternation_keeps_passive_grammar_unconverted_to_semantics():
    sentence = "Book was given by Ruth to Ben."
    prepared, _, _ = _prepared(
        sentence,
        [("Book", "Object", 0), ("Ruth", "Person", 4), ("Ben", "Person", 6)],
        [
            _argument(2, 0, "nsubj:pass"),
            _argument(2, 4, "obl:agent", marker="by"),
            _argument(2, 6, "obl", marker="to"),
        ],
    )

    meaning = adapt_prepared_sentence(prepared)
    event = meaning.events[0]
    assert {item.grammatical_role for item in event.participants} == {
        "nsubj:pass", "obl:agent", "obl"
    }
    assert all(item.semantic_role == "unresolved" for item in event.participants)
    assert meaning.predicates[0].lemma == "give"


def test_two_predicates_are_coexisting_events_not_interpretation_alternatives():
    sentence = "Methods improve accuracy while researchers evaluate datasets."
    prepared, _, _ = _prepared(
        sentence,
        [
            ("Methods", "Method", 0),
            ("accuracy", "Metric", 2),
            ("researchers", "Person", 4),
            ("datasets", "Dataset", 6),
        ],
        [
            _argument(1, 0, "nsubj"),
            _argument(1, 2, "obj"),
            _argument(5, 4, "nsubj"),
            _argument(5, 6, "obj"),
        ],
    )

    meaning = adapt_prepared_sentence(prepared)
    mention_lookup = {item.mention_id: item for item in meaning.mentions}
    event_surfaces = [
        {mention_lookup[item.mention_id].surface for item in event.participants}
        for event in meaning.events
    ]

    assert {item.lemma for item in meaning.predicates} == {"improve", "evaluate"}
    assert len(meaning.events) == 2
    assert meaning.interpretation_groups == ()
    assert {"Methods", "accuracy"} in event_surfaces
    assert {"researchers", "datasets"} in event_surfaces
    assert not any({"Methods", "datasets"}.issubset(surfaces) for surfaces in event_surfaces)


def test_lse_alternatives_are_pair_scoped_and_keep_other_event_participants():
    sentence = "Ruth gave Ben a book."
    prepared, _, prepared_mentions = _prepared(
        sentence,
        [("Ruth", "Person", 0), ("Ben", "Person", 2), ("book", "Object", 4)],
        [
            _argument(1, 0, "nsubj"),
            _argument(1, 2, "iobj"),
            _argument(1, 4, "obj"),
        ],
    )
    ruth_profile, ben_profile = (
        prepared_mentions[0].profile, prepared_mentions[1].profile
    )
    forward = _lse_case(
        prepared, ruth_profile, ben_profile, 1,
        [("view-forward", ("nsubj", "iobj")), ("view-reversed", ("obj", "nsubj"))],
        name="forward",
    )
    reverse = _lse_case(
        prepared, ben_profile, ruth_profile, 1,
        [("view-mirror", ("iobj", "nsubj"))],
        name="reverse",
    )

    meaning = adapt_prepared_sentence(
        prepared, lenticular_cases=(forward, reverse)
    )
    group = meaning.interpretation_groups[0]
    alternatives = [
        event for event in meaning.events if event.event_id in group.event_ids
    ]
    mention_lookup = {item.mention_id: item for item in meaning.mentions}

    assert len(meaning.interpretation_groups) == 1
    assert group.status == "ambiguous"
    assert len(alternatives) == 2
    for event in alternatives:
        assert {
            mention_lookup[item.mention_id].surface for item in event.participants
        } == {"Ruth", "Ben", "book"}
        assert all(item.semantic_role == "unresolved" for item in event.participants)


def test_single_lse_view_adds_evidence_without_selecting_semantic_roles():
    sentence = "Ruth gave Ben a book."
    prepared, _, prepared_mentions = _prepared(
        sentence,
        [("Ruth", "Person", 0), ("Ben", "Person", 2), ("book", "Object", 4)],
        [_argument(1, 0, "nsubj"), _argument(1, 2, "iobj"), _argument(1, 4, "obj")],
    )
    case = _lse_case(
        prepared, prepared_mentions[0].profile, prepared_mentions[1].profile, 1,
        [("one-view", ("nsubj", "iobj"))],
    )

    meaning = adapt_prepared_sentence(prepared, lenticular_cases=(case,))

    assert meaning.interpretation_groups == ()
    assert any(item.source == "test_lse" for item in meaning.evidence)
    assert all(item.semantic_role == "unresolved" for event in meaning.events for item in event.participants)


def test_unaligned_dependency_argument_is_retained_as_unresolved_mention():
    sentence = "The team reviewed report."
    prepared, _, _ = _prepared(
        sentence,
        [("team", "Organisation", 1)],
        [_argument(2, 1, "nsubj"), _argument(2, 3, "obj")],
    )

    meaning = adapt_prepared_sentence(prepared)
    report = next(item for item in meaning.mentions if item.surface == "report")

    assert report.grounding_status == "unresolved"
    assert report.entity_id is None
    assert any(
        participant.mention_id == report.mention_id
        for participant in meaning.events[0].participants
    )


def test_lse_case_from_another_document_is_rejected():
    sentence = "Ruth gave Ben a book."
    prepared, _, prepared_mentions = _prepared(
        sentence,
        [("Ruth", "Person", 0), ("Ben", "Person", 2), ("book", "Object", 4)],
        [_argument(1, 0, "nsubj"), _argument(1, 2, "iobj"), _argument(1, 4, "obj")],
    )
    good_case = _lse_case(
        prepared, prepared_mentions[0].profile, prepared_mentions[1].profile, 1,
        [("one-view", ("nsubj", "iobj"))],
    )
    bad_case = LenticularCase(
        good_case.case_id, "different-document", good_case.participants, good_case.views
    )

    with pytest.raises(ValueError, match="document_id"):
        adapt_prepared_sentence(prepared, lenticular_cases=(bad_case,))


def test_batch_adapter_associates_lse_cases_by_exact_document_and_sentence():
    prepared_a, _, _ = _prepared(
        "Ruth gave Ben a book.",
        [("Ruth", "Person", 0), ("Ben", "Person", 2), ("book", "Object", 4)],
        [_argument(1, 0, "nsubj"), _argument(1, 2, "iobj"), _argument(1, 4, "obj")],
        doc="doc-a", sid="s-a",
    )
    prepared_b, _, _ = _prepared(
        "Researchers study methods.",
        [("Researchers", "Person", 0), ("methods", "Method", 2)],
        [_argument(1, 0, "nsubj"), _argument(1, 2, "obj")],
        doc="doc-b", sid="s-b",
    )
    case = _lse_case(
        prepared_a,
        prepared_a.mentions[0].profile,
        prepared_a.mentions[1].profile,
        1,
        [("a-view", ("nsubj", "iobj"))],
    )

    meanings = adapt_prepared_sentences(
        (prepared_a, prepared_b), lenticular_cases=(case,)
    )

    assert len(meanings) == 2
    assert meanings[0].text == "Ruth gave Ben a book."
    assert meanings[1].text == "Researchers study methods."
    assert meanings[0].evidence


def test_assertive_copula_extracts_grounded_taxonomic_relation_and_rule_reasoner_uses_it():
    from wise_n.utterance_rulebook_v1 import UtteranceRuleReasoner

    sentence = "The dog is an animal."
    prepared, _, _ = _prepared(
        sentence,
        [("dog", "Animal", 1), ("animal", "Animal", 4)],
        [
            _argument(2, 1, "nsubj"),
            _argument(2, 4, "attr"),
        ],
    )

    meaning = adapt_prepared_sentence(prepared)
    assert len(meaning.relations) == 1
    assert meaning.predicates[0].lemma == "be"
    relation = meaning.relations[0]
    assert relation.label == "subclass_of"
    assert relation.claim_status == "asserted"
    assert relation.confidence is not None and relation.confidence >= 0.42
    assert relation.evidence_ids
    assert all(
        evidence_id in {item.evidence_id for item in meaning.evidence}
        for evidence_id in relation.evidence_ids
    )

    result = UtteranceRuleReasoner().reason(meaning)
    assert (
        "is_a", (relation.source_id, relation.target_id)
    ) in {(item.predicate, item.arguments) for item in result.derived_facts}
    assert result.executable is False


def test_proper_name_copula_extracts_instance_membership():
    sentence = "Fido is a dog."
    prepared, _, _ = _prepared(
        sentence,
        [("Fido", "Person", 0), ("dog", "Animal", 3)],
        [
            _argument(1, 0, "nsubj"),
            _argument(1, 3, "attr"),
        ],
    )

    meaning = adapt_prepared_sentence(prepared)
    assert len(meaning.relations) == 1
    assert meaning.relations[0].label == "instance_of"


def test_copular_taxonomy_rule_abstains_on_negation_modality_and_conditionals():
    examples = (
        (
            "The dog is not an animal.",
            [("dog", "Animal", 1), ("animal", "Animal", 5)],
            [
                _argument(2, 1, "nsubj"),
                _argument(2, 5, "attr"),
                _argument(2, 3, "neg"),
            ],
        ),
        (
            "The dog may be an animal.",
            [("dog", "Animal", 1), ("animal", "Animal", 5)],
            [
                _argument(3, 1, "nsubj"),
                _argument(3, 5, "attr"),
                _argument(3, 2, "aux"),
            ],
        ),
        (
            "If Fido is a dog.",
            [("Fido", "Person", 1), ("dog", "Animal", 4)],
            [
                _argument(2, 1, "nsubj"),
                _argument(2, 4, "attr"),
            ],
        ),
    )
    for sentence, mentions, arguments in examples:
        prepared, _, _ = _prepared(sentence, mentions, arguments)
        meaning = adapt_prepared_sentence(prepared)
        assert meaning.relations == ()


def test_event_scope_extracts_past_progressive_negation_and_evidence():
    sentence = "The researcher was not studying."
    prepared, _, _ = _prepared(
        sentence,
        [("researcher", "Person", 1)],
        [_argument(4, 1, "nsubj")],
    )

    meaning = adapt_prepared_sentence(prepared)
    event = meaning.events[0]

    assert event.tense == "past"
    assert event.aspect == "progressive"
    assert event.polarity == "negative"
    assert event.modality == "unknown"
    assert event.claim_status == "asserted"
    assert {item.kind for item in meaning.scope_operators} >= {
        "negation", "temporal"
    }
    for operator in meaning.scope_operators:
        assert sentence[ 
            next(item.start for item in meaning.evidence if item.evidence_id == operator.evidence_ids[0]):
            next(item.end for item in meaning.evidence if item.evidence_id == operator.evidence_ids[0])
        ]


def test_future_modality_and_prepositional_roles_remain_hypotheses():
    sentence = "The researcher will study in Nairobi."
    prepared, _, _ = _prepared(
        sentence,
        [("researcher", "Person", 1), ("Nairobi", "Place", 5)],
        [
            _argument(3, 1, "nsubj"),
            _argument(3, 5, "obl", marker="in"),
        ],
    )

    meaning = adapt_prepared_sentence(prepared)
    event = meaning.events[0]

    assert event.tense == "future"
    assert event.modality == "intended"
    assert event.claim_status == "hypothesized"
    assert any(
        operator.kind == "modality" and operator.value == "intended"
        for operator in meaning.scope_operators
    )
    role_hypotheses = [
        relation for relation in meaning.relations
        if relation.relation_type == "semantic_role_hypothesis"
    ]
    assert {relation.label for relation in role_hypotheses} == {
        "role_candidate:location", "role_candidate:time"
    }
    assert all(relation.claim_status == "hypothesized" for relation in role_hypotheses)


def test_ambiguous_by_phrase_keeps_agent_and_instrument_as_candidates():
    sentence = "The machine was repaired by the technician."
    prepared, _, _ = _prepared(
        sentence,
        [("machine", "Object", 1), ("technician", "Person", 6)],
        [
            _argument(3, 1, "nsubj:pass"),
            _argument(3, 6, "obl", marker="by"),
        ],
    )

    meaning = adapt_prepared_sentence(prepared)
    candidates = {
        relation.label for relation in meaning.relations
        if relation.relation_type == "semantic_role_hypothesis"
    }

    assert candidates == {
        "role_candidate:agent",
        "role_candidate:instrument",
        "role_candidate:means",
    }
    assert not any(
        participant.semantic_role not in {"unresolved", "unknown"}
        for event in meaning.events for participant in event.participants
    )


def test_condition_scope_is_preserved_and_does_not_assert_taxonomy():
    sentence = "If Fido is a dog."
    prepared, _, _ = _prepared(
        sentence,
        [("Fido", "Person", 1), ("dog", "Animal", 4)],
        [
            _argument(2, 1, "nsubj"),
            _argument(2, 4, "attr"),
        ],
    )

    meaning = adapt_prepared_sentence(prepared)

    assert meaning.events[0].claim_status == "hypothesized"
    assert any(item.kind == "condition" for item in meaning.scope_operators)
    assert meaning.relations == ()


def test_role_hypotheses_reach_reasoner_as_candidates_not_asserted_facts():
    from wise_n.utterance_rulebook_v1 import UtteranceRuleReasoner

    sentence = "The researcher will study in Nairobi."
    prepared, _, _ = _prepared(
        sentence,
        [("researcher", "Person", 1), ("Nairobi", "Place", 5)],
        [
            _argument(3, 1, "nsubj"),
            _argument(3, 5, "obl", marker="in"),
        ],
    )

    meaning = adapt_prepared_sentence(prepared)
    result = UtteranceRuleReasoner().reason(meaning)

    role_relation_ids = {item.relation_id for item in meaning.relations}
    role_candidates = {
        item.label for item in result.candidate_claims
        if item.kind == "semantic_relation"
        and item.source_id in role_relation_ids
    }
    assert role_candidates == {
        "role_candidate:location", "role_candidate:time"
    }
    assert result.semantic_roles == ()
    assert not any(item.predicate == "semantic_role" for item in result.derived_facts)



def test_compact_reasoner_composes_prepared_sentences_across_one_document():
    from wise_n.compact_symbolic_reasoner_v1 import CompactSymbolicReasoner

    first, _, _ = _prepared(
        "Ruth said she left.",
        [("Ruth", "Person", 0), ("she", "Person", 2)],
        [
            _argument(1, 0, "nsubj"),
            _argument(3, 2, "nsubj"),
        ],
        doc="shared-doc", sid="s-1",
    )
    second, _, _ = _prepared(
        "She arrived.",
        [("She", "Person", 0)],
        [_argument(1, 0, "nsubj")],
        doc="shared-doc", sid="s-2",
    )

    document = CompactSymbolicReasoner().analyse_prepared_document((first, second))

    assert len(document.utterances) == 2
    first_speaker = next(
        item for item in document.utterances[0].mentions if item.surface == "Ruth"
    )
    later_pronoun = next(
        item for item in document.utterances[1].mentions if item.surface == "She"
    )
    assert any(
        item.source_mention_id == later_pronoun.mention_id
        and item.target_mention_id == first_speaker.mention_id
        for item in document.coreference_candidates
    )
    assert any(
        item.relation == "bare_complement_clause_candidate"
        for item in document.clause_links
    )
    assert document.executable is False


def test_compact_document_composer_rejects_cross_document_sentences():
    from wise_n.compositional_discourse_v1 import analyse_prepared_document

    first, _, _ = _prepared(
        "Ruth arrived.",
        [("Ruth", "Person", 0)],
        [_argument(1, 0, "nsubj")],
        doc="doc-a", sid="s-1",
    )
    second, _, _ = _prepared(
        "Ben left.",
        [("Ben", "Person", 0)],
        [_argument(1, 0, "nsubj")],
        doc="doc-b", sid="s-2",
    )

    with pytest.raises(ValueError, match="same document"):
        analyse_prepared_document((first, second))



def test_argumentless_infinitival_predicates_are_retained_as_event_candidates():
    prepared, raw_tokens, _mentions = _prepared(
        "Researchers plan to investigate.", (), ()
    )
    adjusted = tuple(
        replace(
            token,
            upos="VERB",
            morphology="VerbForm=Inf" if token.surface == "investigate" else "VerbForm=Fin",
        )
        if token.surface in {"plan", "investigate"} else token
        for token in raw_tokens
    )
    prepared = replace(
        prepared,
        analysis=replace(prepared.analysis, tokens=adjusted),
    )

    meaning = adapt_prepared_sentence(prepared)
    event_lemmas = {
        predicate.lemma
        for event in meaning.events
        for predicate in meaning.predicates
        if predicate.predicate_id == event.predicate_id
    }

    assert {"plan", "investigate"}.issubset(event_lemmas)
    investigate = next(
        event for event in meaning.events
        if next(
            predicate.lemma for predicate in meaning.predicates
            if predicate.predicate_id == event.predicate_id
        ) == "investigate"
    )
    assert investigate.participants == ()



def test_clause_relation_hypotheses_are_preserved_as_nonparticipant_evidence():
    prepared, raw_tokens, _mentions = _prepared(
        "The students arriving early were admitted.",
        [("students", "Organisation", 1)],
        (),
    )
    analysis = replace(
        prepared.analysis,
        clause_relations=(
            ClauseHypothesis(
                head_index=1,
                child_index=2,
                relation="acl",
                confidence=0.74,
                source="test_dependency_clause",
                marker=None,
            ),
        ),
    )
    prepared = replace(prepared, analysis=analysis)

    meaning = adapt_prepared_sentence(prepared)

    clause_evidence = next(
        item for item in meaning.evidence
        if item.kind == "grammatical_clause"
    )
    assert clause_evidence.value.split(";", 1)[0] == "acl"
    assert clause_evidence.source_ref.endswith(":head:1")
    assert (clause_evidence.start, clause_evidence.end) == (
        raw_tokens[2].start, raw_tokens[2].end
    )
    assert all(
        participant.grammatical_role != "acl"
        for event in meaning.events
        for participant in event.participants
    )
