from dataclasses import dataclass

import pytest

from wise_n.clause_composition_v1 import (
    build_clause_dependency_forest,
    compose_clause_graph,
    compose_clause_graph_with_forest,
)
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
    meaning = _graph(text, [("leave", "leave", 13, 18)])
    analysis = _analysis(text, [
        _token(0, "Ruth", 0, 4, "PROPN"),
        _token(1, "may", 5, 8, "AUX"),
        _token(2, "not", 9, 12, "ADV"),
        _token(3, "leave", 13, 18, "VERB"),
        _token(4, ".", 18, 19, "PUNCT"),
    ], [
        ArgumentHypothesis(3, 1, "aux", 0.96, "ud_gold"),
        ArgumentHypothesis(3, 2, "advmod", 0.97, "ud_gold"),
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



def test_composes_conditional_clause_without_claiming_a_causal_relation():
    text = "If it rains, roads flood."
    meaning = _graph(text, [("flood", "flood", 19, 24), ("rains", "rain", 6, 11)])
    analysis = _analysis(text, [
        _token(0, "If", 0, 2, "SCONJ"),
        _token(1, "it", 3, 5, "PRON"),
        _token(2, "rains", 6, 11, "VERB"),
        _token(3, ",", 11, 12, "PUNCT"),
        _token(4, "roads", 13, 18, "NOUN"),
        _token(5, "flood", 19, 24, "VERB"),
        _token(6, ".", 24, 25, "PUNCT"),
    ], [ArgumentHypothesis(5, 2, "advcl", 0.91, "ud_gold", "if")])

    result = compose_clause_graph(meaning, analysis)

    assert len(result.relations) == 1
    assert result.relations[0].relation_type == "conditional"
    assert result.relations[0].label == "if"


def test_relative_clause_attaches_to_the_explicit_antecedent_mention():
    text = "The pilot who arrived waved."
    pilot_evidence = MeaningEvidence(
        "ev-pilot", "source_span", "pilot", "test", 1.0, 4, 9
    )
    arrived_evidence = MeaningEvidence(
        "ev-arrived", "predicate_anchor", "arrive", "test", 1.0, 14, 21
    )
    waved_evidence = MeaningEvidence(
        "ev-waved", "predicate_anchor", "wave", "test", 1.0, 22, 27
    )
    pilot = MeaningMention(
        "m-pilot", "pilot", 4, 9, mention_type="entity",
        grounding_status="unresolved", evidence_ids=("ev-pilot",)
    )
    arrived = MeaningMention(
        "m-arrived", "arrived", 14, 21, mention_type="predicate",
        grounding_status="not_required", evidence_ids=("ev-arrived",)
    )
    waved = MeaningMention(
        "m-waved", "waved", 22, 27, mention_type="predicate",
        grounding_status="not_required", evidence_ids=("ev-waved",)
    )
    meaning = UtteranceMeaning(
        utterance_id="u-relative",
        text=text,
        mentions=(pilot, arrived, waved),
        predicates=(
            PredicateNode("p-arrived", "arrive", "m-arrived", status="unresolved",
                          evidence_ids=("ev-arrived",)),
            PredicateNode("p-waved", "wave", "m-waved", status="unresolved",
                          evidence_ids=("ev-waved",)),
        ),
        events=(
            EventFrame("e-arrived", "p-arrived", (), status="candidate"),
            EventFrame("e-waved", "p-waved", (), status="candidate"),
        ),
        evidence=(pilot_evidence, arrived_evidence, waved_evidence),
    )
    analysis = _analysis(text, [
        _token(0, "The", 0, 3, "DET"),
        _token(1, "pilot", 4, 9, "NOUN"),
        _token(2, "who", 10, 13, "PRON"),
        _token(3, "arrived", 14, 21, "VERB"),
        _token(4, "waved", 22, 27, "VERB"),
        _token(5, ".", 27, 28, "PUNCT"),
    ], [ArgumentHypothesis(1, 3, "acl:relcl", 0.93, "ud_gold")])

    result = compose_clause_graph(meaning, analysis)

    assert len(result.relations) == 1
    relation = result.relations[0]
    assert relation.source_id == "m-pilot"
    assert relation.target_id == "p-arrived"
    assert relation.relation_type == "relative_clause"



def test_ambiguous_subordinator_keeps_neutral_relation_type():
    text = "Researchers worked while engineers tested."
    meaning = _graph(text, [("worked", "work", 12, 18), ("tested", "test", 35, 41)])
    analysis = _analysis(text, [
        _token(0, "Researchers", 0, 11, "NOUN"),
        _token(1, "worked", 12, 18, "VERB"),
        _token(2, "while", 19, 24, "SCONJ"),
        _token(3, "engineers", 25, 34, "NOUN"),
        _token(4, "tested", 35, 41, "VERB"),
        _token(5, ".", 41, 42, "PUNCT"),
    ], [ArgumentHypothesis(1, 4, "advcl", 0.82, "clause_marker_rule", "while")])

    result = compose_clause_graph(meaning, analysis)

    assert result.relations[0].relation_type == "ambiguous_subordination"
    assert result.relations[0].label == "while"



def test_packed_clause_forest_preserves_competing_attachments_and_abstains():
    text = "Ruth said Ben believed she left."
    meaning = _graph(text, [
        ("said", "say", 5, 9),
        ("believed", "believe", 14, 22),
        ("left", "leave", 27, 31),
    ])
    analysis = _analysis(text, [
        _token(0, "Ruth", 0, 4, "PROPN"),
        _token(1, "said", 5, 9, "VERB"),
        _token(2, "Ben", 10, 13, "PROPN"),
        _token(3, "believed", 14, 22, "VERB"),
        _token(4, "she", 23, 26, "PRON"),
        _token(5, "left", 27, 31, "VERB"),
        _token(6, ".", 31, 32, "PUNCT"),
    ], [
        ArgumentHypothesis(1, 5, "ccomp", 0.81, "candidate_a", "that"),
        ArgumentHypothesis(3, 5, "advcl", 0.78, "candidate_b", "while"),
    ])

    forest = build_clause_dependency_forest(analysis)
    result, returned_forest = compose_clause_graph_with_forest(meaning, analysis)

    assert returned_forest == forest
    assert len(forest.groups) == 1
    assert forest.groups[0].status == "ambiguous"
    assert len(forest.groups[0].alternatives) == 2
    assert result.relations == ()
    assert any(
        item.surface == "left" and item.reason == "ambiguous_clause_attachment"
        for item in result.unresolved
    )


def test_single_clause_dependency_is_not_marked_ambiguous():
    text = "Ruth said she left."
    analysis = _analysis(text, [
        _token(0, "Ruth", 0, 4, "PROPN"),
        _token(1, "said", 5, 9, "VERB"),
        _token(2, "she", 10, 13, "PRON"),
        _token(3, "left", 14, 18, "VERB"),
    ], [ArgumentHypothesis(1, 3, "ccomp", 0.91, "ud_gold")])

    forest = build_clause_dependency_forest(analysis)

    assert len(forest.groups) == 1
    assert forest.groups[0].status == "single"
    assert len(forest.groups[0].alternatives) == 1
