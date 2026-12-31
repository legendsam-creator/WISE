from dataclasses import dataclass

import pytest

from wise_n.clause_composition_v1 import compose_clause_graph
from wise_n.linguistic_transfer_v17 import (
    ArgumentHypothesis,
    LinguisticTransferAnalysis,
    TransferToken,
)
from wise_n.utterance_meaning_v1 import (
    EventFrame,
    MeaningEvidence,
    MeaningMention,
    PredicateNode,
    UtteranceMeaning,
)


def _graph(text, predicate_specs):
    mentions = []
    predicates = []
    events = []
    evidence = []
    for index, (surface, lemma, start, end) in enumerate(predicate_specs):
        mention_id = f"m-p-{index}"
        predicate_id = f"p-{index}"
        evidence_id = f"ev-p-{index}"
        mentions.append(MeaningMention(
            mention_id=mention_id,
            surface=surface,
            start=start,
            end=end,
            mention_type="predicate",
            grounding_status="not_required",
            evidence_ids=(evidence_id,),
        ))
        evidence.append(MeaningEvidence(
            evidence_id=evidence_id,
            kind="predicate_anchor",
            value=lemma,
            source="test",
            confidence=1.0,
            start=start,
            end=end,
        ))
        predicates.append(PredicateNode(
            predicate_id=predicate_id,
            lemma=lemma,
            mention_id=mention_id,
            status="unresolved",
            evidence_ids=(evidence_id,),
        ))
        events.append(EventFrame(
            event_id=f"e-{index}",
            predicate_id=predicate_id,
            participants=(),
            claim_status="unknown",
            status="candidate",
        ))
    return UtteranceMeaning(
        utterance_id="u-test",
        text=text,
        mentions=tuple(mentions),
        predicates=tuple(predicates),
        events=tuple(events),
        evidence=tuple(evidence),
    )


def _token(index, surface, start, end, upos):
    return TransferToken(
        index=index,
        surface=surface,
        lemma=surface.casefold(),
        upos=upos,
        start=start,
        end=end,
        morphology="unspecified",
        lemma_confidence=1.0,
        pos_confidence=1.0,
    )


def _analysis(text, tokens, arguments):
    return LinguisticTransferAnalysis(
        schema="WISE.LinguisticTransfer.v1",
        text=text,
        tokens=tuple(tokens),
        arguments=tuple(arguments),
        features=(),
        morphology_coverage=1.0,
        pos_coverage=1.0,
        semantic_grounding_coverage=0.0,
    )


def test_composes_explicit_complement_clause_without_flattening_events():
    text = "Ruth said she left."
    meaning = _graph(text, [("said", "say", 5, 9), ("left", "leave", 14, 18)])
    analysis = _analysis(text, [
        _token(0, "Ruth", 0, 4, "PROPN"),
        _token(1, "said", 5, 9, "VERB"),
        _token(2, "she", 10, 13, "PRON"),
        _token(3, "left", 14, 18, "VERB"),
        _token(4, ".", 18, 19, "PUNCT"),
    ], [ArgumentHypothesis(1, 3, "ccomp", 0.91, "ud_gold")])

    result = compose_clause_graph(meaning, analysis)

    assert len(result.events) == 2
    assert len(result.relations) == 1
    relation = result.relations[0]
    assert (relation.source_id, relation.target_id) == ("p-0", "p-1")
    assert relation.relation_type == "complement_clause"
    assert relation.evidence_ids
    assert result.executable is False


def test_composes_causal_subordinate_clause_only_from_explicit_dependency():
    text = "Rain stopped because crews arrived."
    meaning = _graph(text, [("stopped", "stop", 5, 12), ("arrived", "arrive", 27, 34)])
    analysis = _analysis(text, [
        _token(0, "Rain", 0, 4, "NOUN"),
        _token(1, "stopped", 5, 12, "VERB"),
        _token(2, "because", 13, 20, "SCONJ"),
        _token(3, "crews", 21, 26, "NOUN"),
        _token(4, "arrived", 27, 34, "VERB"),
        _token(5, ".", 34, 35, "PUNCT"),
    ], [ArgumentHypothesis(1, 4, "advcl", 0.88, "ud_gold", "because")])

    result = compose_clause_graph(meaning, analysis)

    assert result.relations[0].relation_type == "causal"
    assert result.relations[0].label == "because"


def test_negation_and_modal_scope_attach_to_the_lexical_predicate():
    text = "Ruth may not leave."
    meaning = _graph(text, [("leave", "leave", 13, 17)])
    analysis = _analysis(text, [
        _token(0, "Ruth", 0, 4, "PROPN"),
        _token(1, "may", 5, 8, "AUX"),
        _token(2, "not", 9, 12, "ADV"),
        _token(3, "leave", 13, 17, "VERB"),
        _token(4, ".", 17, 18, "PUNCT"),
    ], [
        ArgumentHypothesis(3, 1, "aux", 0.96, "ud_gold"),
        ArgumentHypothesis(3, 2, "neg", 0.97, "ud_gold"),
    ])

    result = compose_clause_graph(meaning, analysis)

    assert {(item.kind, item.value, item.target_id) for item in result.scope_operators} == {
        ("modality", "may", "p-0"),
        ("negation", "not", "p-0"),
    }
    assert result.events[0].polarity == "negative"
    assert result.events[0].modality == "possible"


def test_does_not_infer_clause_relation_from_adjacency_alone():
    text = "Ruth arrived. Ben left."
    meaning = _graph(text, [("arrived", "arrive", 5, 12), ("left", "leave", 18, 22)])
    analysis = _analysis(text, [
        _token(0, "Ruth", 0, 4, "PROPN"),
        _token(1, "arrived", 5, 12, "VERB"),
        _token(2, ".", 12, 13, "PUNCT"),
        _token(3, "Ben", 14, 17, "PROPN"),
        _token(4, "left", 18, 22, "VERB"),
        _token(5, ".", 22, 23, "PUNCT"),
    ], [])

    result = compose_clause_graph(meaning, analysis)

    assert result.relations == ()
    assert result.scope_operators == ()


def test_rejects_mismatched_source_text():
    meaning = _graph("Ruth left.", [("left", "leave", 5, 9)])
    analysis = _analysis("Ruth stayed.", [
        _token(0, "stayed", 5, 11, "VERB")
    ], [])

    with pytest.raises(ValueError, match="exactly"):
        compose_clause_graph(meaning, analysis)


def test_duplicate_application_is_idempotent():
    text = "Ruth said she left."
    meaning = _graph(text, [("said", "say", 5, 9), ("left", "leave", 14, 18)])
    analysis = _analysis(text, [
        _token(0, "Ruth", 0, 4, "PROPN"),
        _token(1, "said", 5, 9, "VERB"),
        _token(2, "she", 10, 13, "PRON"),
        _token(3, "left", 14, 18, "VERB"),
    ], [ArgumentHypothesis(1, 3, "ccomp", 0.91, "ud_gold")])

    once = compose_clause_graph(meaning, analysis)
    twice = compose_clause_graph(once, analysis)

    assert twice.relations == once.relations
    assert twice.evidence == once.evidence
    assert twice.scope_operators == once.scope_operators
