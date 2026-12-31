from __future__ import annotations

import pytest

from wise_n.compositional_meaning_v19 import (
    CompositionalMeaningEngine,
    DerivationalAffixLearner,
    build_meaning_training_examples,
    fit_meaning_evidence_model,
    transferable_gloss_scores,
    transferable_context_scores,
    unique_transfer_winner,
    weighted_transferable_context_scores,
)
from wise_n.linguistic_analysis_v15 import MorphemeRuleLearner
from wise_n.word_sense_v16 import WordSenseExample
from wise_n.semantic_ir import COMPOSITIONAL_MEANING_PREDICTION_SCHEMA, SemanticFrame
from wise_n.unified import UnsupportedTaskError, WorldTaskExecutor
from wise_n.wordnet_semantics_v15 import (
    LexicalEntry,
    LexicalSense,
    WordNetLexicalGraph,
    WordNetRelation,
    WordNetSynset,
)


def _graph() -> WordNetLexicalGraph:
    entries = [
        LexicalEntry("bank-n", "bank", "n"),
        LexicalEntry("take-off-v", "take_off", "v"),
        LexicalEntry("play-v", "play", "v"),
        LexicalEntry("teach-v", "teach", "v"),
        LexicalEntry("teacher-n", "teacher", "n"),
        LexicalEntry("work-v", "work", "v"),
        LexicalEntry("worker-n", "worker", "n"),
        LexicalEntry("bright-a", "bright", "a"),
        LexicalEntry("drama-n", "drama", "n"),
    ]
    senses = [
        LexicalSense("bank-finance", None, "bank-n", "bank", "n", "bank-finance"),
        LexicalSense("bank-river", None, "bank-n", "bank", "n", "bank-river"),
        LexicalSense("takeoff-aircraft", None, "take-off-v", "take_off", "v", "takeoff-aircraft"),
        LexicalSense("takeoff-remove", None, "take-off-v", "take_off", "v", "takeoff-remove"),
        LexicalSense("play-activity", None, "play-v", "play", "v", "play-activity"),
        LexicalSense("play-performance", None, "play-v", "play", "v", "play-performance"),
        LexicalSense("teach-action", None, "teach-v", "teach", "v", "teach-action"),
        LexicalSense("teacher-agent", None, "teacher-n", "teacher", "n", "teacher-agent"),
        LexicalSense("work-action", None, "work-v", "work", "v", "work-action"),
        LexicalSense("worker-agent", None, "worker-n", "worker", "n", "worker-agent"),
        LexicalSense("bright-common", None, "bright-a", "bright", "a", "bright-common"),
        LexicalSense("bright-satellite", None, "bright", "bright", "s", "bright-satellite"),
        LexicalSense("drama-sense", None, "drama-n", "drama", "n", "drama-concept"),
    ]
    synsets = [
        WordNetSynset("bank-finance", "n", None,
                      ("financial institution that accepts deposits and lends money",), (), ("bank-n",)),
        WordNetSynset("bank-river", "n", None,
                      ("sloping land beside a river or stream",), (), ("bank-n",)),
        WordNetSynset("takeoff-aircraft", "v", None,
                      ("leave the ground and become airborne",), (), ("take-off-v",)),
        WordNetSynset("takeoff-remove", "v", None,
                      ("remove clothing from the body",), (), ("take-off-v",)),
        WordNetSynset("play-activity", "v", None,
                      ("engage in an activity for enjoyment",), (), ("play-v",)),
        WordNetSynset("play-performance", "v", None,
                      ("dramatic performance or theatrical work presented on stage",), (), ("play-v",)),
        WordNetSynset("teach-action", "v", None,
                      ("impart knowledge or instruct a learner",), (), ("teach-v",)),
        WordNetSynset("teacher-agent", "n", None,
                      ("person who teaches or instructs",), (), ("teacher-n",)),
        WordNetSynset("work-action", "v", None,
                      ("perform a job or task",), (), ("work-v",)),
        WordNetSynset("worker-agent", "n", None,
                      ("person who works or performs a job",), (), ("worker-n",)),
        WordNetSynset("bright-common", "a", None,
                      ("giving out or reflecting much light",), (), ("bright-a",)),
        WordNetSynset("bright-satellite", "s", None,
                      ("intelligent and quick to learn",), (), ("bright",)),
        WordNetSynset("drama-concept", "n", None,
                      ("theatrical performance acted by actors on stage",), (), ("drama-n",)),
    ]
    relations = [
        WordNetRelation("teacher-agent", "teach-action", "agent", "sense", "sense"),
        WordNetRelation("worker-agent", "work-action", "agent", "sense", "sense"),
    ]
    return WordNetLexicalGraph(
        version="test", license="test-only", entries=entries, senses=senses,
        synsets=synsets, relations=relations,
    )


def _example(doc: str, lemma: str, pos: str, gold: str, terms: tuple[str, ...]) -> WordSenseExample:
    return WordSenseExample(
        document_id=doc,
        genre="synthetic",
        sentence_id=f"{doc}-s1",
        token_index=1,
        lemma=lemma,
        part_of_speech=pos,
        gold_synset_id=gold,
        context_terms=terms,
        context_features=(),
    )


def _bank_training(graph: WordNetLexicalGraph) -> list[WordSenseExample]:
    examples = []
    for index, terms in enumerate((
        ("financial", "institution", "deposits", "lends", "money"),
        ("banking", "loan", "account", "cash", "deposit"),
        ("financial", "loan", "money", "credit", "lender"),
    )):
        examples.append(_example(f"finance-{index}", "bank", "n", "bank-finance", terms))
    for index, terms in enumerate((
        ("river", "stream", "water", "shore", "flood"),
        ("river", "water", "current", "stream", "shore"),
        ("river", "muddy", "shore", "stream", "flood"),
    )):
        examples.append(_example(f"river-{index}", "bank", "n", "bank-river", terms))
    return examples


def test_unseen_replay_is_composed_from_known_prefix_and_root_without_forced_selection():
    graph = _graph()
    engine = CompositionalMeaningEngine(graph)

    result = engine.analyse("replay", "Please replay the recording.", "v")

    assert result.decision.selected_view_id is None
    assert len(result.candidates) == 2
    assert {candidate.operation for candidate in result.candidates} == {"repetition"}
    assert {candidate.morphemes for candidate in result.candidates} == {("re", "play")}
    assert {candidate.part_of_speech for candidate in result.candidates} == {"v"}


def test_lse_selects_root_sense_for_unseen_derived_word_using_context():
    graph = _graph()
    examples = [
        _example("play-game-0", "play", "v", "play-activity",
                 ("game", "recreation", "enjoyment", "activity")),
        _example("play-game-1", "play", "v", "play-activity",
                 ("enjoyment", "activity", "game", "recreation")),
        _example("play-game-2", "play", "v", "play-activity",
                 ("recreation", "fun", "activity", "enjoyment")),
        _example("play-stage-0", "play", "v", "play-performance",
                 ("theatrical", "performance", "stage", "drama")),
        _example("play-stage-1", "play", "v", "play-performance",
                 ("stage", "theatrical", "drama", "performance")),
        _example("play-stage-2", "play", "v", "play-performance",
                 ("performance", "actor", "theatrical", "stage")),
    ]
    model, stats = fit_meaning_evidence_model(
        examples, graph, forbidden_document_ids={"unseen-derived-word"}
    )
    assert stats["ambiguous_examples_used"] == 6
    engine = CompositionalMeaningEngine(graph, evidence_model=model)

    result = engine.analyse(
        "replay",
        "The director replayed the theatrical performance on stage for the actors.",
        "v",
        document_id="unseen-derived-word",
    )

    assert result.status == "selected"
    assert result.decision.selected_view_id == "morph:re:repetition:play-performance"
    assert result.decision.ranked_views[0].posterior_probability >= 0.75


def test_inflection_then_derivation_generalises_to_replayed():
    graph = _graph()
    morphology = MorphemeRuleLearner((
        ("walked", "walk", "Tense=Past|VerbForm=Fin"),
        ("talked", "talk", "Tense=Past|VerbForm=Fin"),
    ))
    engine = CompositionalMeaningEngine(graph, inflectional_morphology=morphology)

    result = engine.analyse(
        "replayed",
        "The editor replayed the recording after the meeting.",
        "v",
    )

    assert result.inflectional_lemma == "replay"
    assert result.inflectional_rule == "ed->"
    assert any(item.operation == "repetition" for item in result.candidates)


def test_oewn_morphosemantic_edges_induce_agent_suffix_pattern():
    graph = _graph()
    learner = DerivationalAffixLearner(min_support=2).fit(graph)

    agent_rules = [
        item for item in learner.rules
        if item.affix == "er" and item.relation == "agent"
        and item.base_pos == "v" and item.derived_pos == "n"
    ]

    assert len(agent_rules) == 1
    assert agent_rules[0].support == 2
    assert agent_rules[0].confidence > 0.6


def test_lse_uses_context_to_select_financial_sense_on_unseen_document():
    graph = _graph()
    train = _bank_training(graph)
    training_views, stats = build_meaning_training_examples(train, graph)
    assert stats["ambiguous_examples_used"] == 6
    assert stats["positive_view_examples"] == 6
    model, _ = fit_meaning_evidence_model(
        train, graph, forbidden_document_ids={"new-finance-document"}
    )
    engine = CompositionalMeaningEngine(graph, evidence_model=model)

    result = engine.analyse(
        "bank",
        "The financial institution approved the loan and manages customer deposits.",
        "n",
        document_id="new-finance-document",
    )

    assert result.status == "selected"
    assert result.decision.selected_view_id == "sense:bank-finance"
    assert result.decision.ranked_views[0].posterior_probability >= 0.75


def test_lse_disambiguates_multiword_expression_as_one_lexical_unit():
    graph = _graph()
    examples = [
        _example("aircraft-0", "take off", "v", "takeoff-aircraft",
                 ("aircraft", "ground", "airborne", "depart")),
        _example("aircraft-1", "take off", "v", "takeoff-aircraft",
                 ("plane", "ground", "airborne", "flight")),
        _example("aircraft-2", "take off", "v", "takeoff-aircraft",
                 ("aircraft", "leave", "ground", "airborne")),
        _example("clothing-0", "take off", "v", "takeoff-remove",
                 ("remove", "clothing", "coat", "body")),
        _example("clothing-1", "take off", "v", "takeoff-remove",
                 ("remove", "clothing", "shirt", "body")),
        _example("clothing-2", "take off", "v", "takeoff-remove",
                 ("clothing", "remove", "jacket", "body")),
    ]
    model, stats = fit_meaning_evidence_model(
        examples, graph, forbidden_document_ids={"new-aircraft-document"}
    )
    assert stats["ambiguous_examples_used"] == 6
    engine = CompositionalMeaningEngine(graph, evidence_model=model)

    result = engine.analyse(
        "take off",
        "The aircraft became airborne after it left the ground.",
        "v",
        document_id="new-aircraft-document",
    )

    assert result.status == "selected"
    assert result.decision.selected_view_id == "sense:takeoff-aircraft"


def test_ambiguous_word_without_context_evidence_is_not_forced():
    graph = _graph()
    result = CompositionalMeaningEngine(graph).analyse("bank", "", "n")

    assert result.status == "ambiguous"
    assert result.decision.selected_view_id is None
    assert len(result.decision.ranked_views) == 2


def test_adjective_satellite_senses_are_included_in_adjective_candidates():
    graph = _graph()
    result = CompositionalMeaningEngine(graph).analyse("bright", "An intelligent student.", "a")

    assert {item.synset_id for item in result.candidates} == {
        "bright-common", "bright-satellite"
    }



def test_selected_compositional_meaning_maps_to_non_executable_semantic_frame():
    graph = _graph()
    training = _bank_training(graph)
    model, _ = fit_meaning_evidence_model(training, graph)
    engine = CompositionalMeaningEngine(graph, evidence_model=model)
    analysis = engine.analyse(
        "bank",
        "The financial institution approved the loan and manages customer deposits.",
        "n",
        document_id="frame-finance-heldout",
    )

    frame = analysis.to_semantic_frame(
        surface="bank", start=4, end=8
    )

    assert frame.task_schema == COMPOSITIONAL_MEANING_PREDICTION_SCHEMA
    assert frame.executable is False
    assert frame.task["status"] == "selected"
    assert frame.task["selected_candidate_id"] == analysis.decision.selected_view_id
    assert frame.task["selection_policy"]["minimum_posterior_probability"] == 0.75
    assert frame.task["selection_policy"]["minimum_margin"] == 0.20
    assert frame.evidence[0].surface == "bank"
    assert frame.evidence[0].label.startswith("meaning_candidate:")
    with pytest.raises(UnsupportedTaskError):
        WorldTaskExecutor().execute(frame, object())


def test_ambiguous_compositional_meaning_maps_to_unresolved_not_selected_evidence():
    graph = _graph()
    analysis = CompositionalMeaningEngine(graph).analyse("bank", "", "n")
    frame = analysis.to_semantic_frame(surface="bank", start=10, end=14)

    assert frame.task["status"] == "ambiguous"
    assert frame.task["selected_candidate_id"] is None
    assert frame.evidence == ()
    assert len(frame.unresolved) == 1
    assert frame.unresolved[0].reason == "compositional_meaning_ambiguous"
    assert frame.executable is False


def test_semantic_frame_revalidates_lse_selection_policy_instead_of_trusting_selected_flag():
    graph = _graph()
    training = _bank_training(graph)
    model, _ = fit_meaning_evidence_model(training, graph)
    analysis = CompositionalMeaningEngine(
        graph, evidence_model=model
    ).analyse(
        "bank",
        "The financial institution approved the loan and manages customer deposits.",
        "n",
    )
    frame = analysis.to_semantic_frame()
    task = frame.to_dict()["task"]
    task["selection_policy"]["minimum_posterior_probability"] = 1.0

    with pytest.raises(ValueError, match="does not satisfy"):
        SemanticFrame(
            task=task,
            source="test",
            confidence=frame.confidence,
            evidence=frame.evidence,
            unresolved=frame.unresolved,
        )


def test_semantic_frame_round_trip_preserves_abstention_and_candidate_alternatives():
    graph = _graph()
    analysis = CompositionalMeaningEngine(graph).analyse("bank", "", "n")
    frame = analysis.to_semantic_frame(surface="bank", start=0, end=4)

    restored = SemanticFrame.from_dict(frame.to_dict())

    assert restored.task == frame.task
    assert restored.task["selected_candidate_id"] is None
    assert len(restored.task["ranked_candidates"]) == 2
    assert restored.unresolved == frame.unresolved
    assert restored.executable is False



def test_derivational_boundary_induction_handles_whitelisted_spelling_changes():
    cases = (
        ("bake", "baker", "er", "silent_e_drop"),
        ("teach", "teacher", "er", "direct"),
        ("happy", "happiness", "ness", "y_to_i"),
        ("create", "creation", "ion", "silent_e_drop"),
        ("run", "runner", "er", "consonant_doubling"),
    )
    for base, derived, suffix, spelling_change in cases:
        assert DerivationalAffixLearner._suffix_pair_details(base, derived) == (
            base, derived, suffix, spelling_change
        )
        assert DerivationalAffixLearner._suffix_pair(base, derived) == (
            base, derived, suffix
        )
        assert suffix not in {"r", "per"}

    assert DerivationalAffixLearner._suffix_pair_details("bake", "bakery") is None


def test_spelling_aware_inverse_boundaries_recover_lexical_bases():
    from wise_n.compositional_meaning_v19 import _suffix_base_candidates

    assert ("bake", "silent_e_drop") in _suffix_base_candidates("baker", "er")
    assert ("happy", "y_to_i") in _suffix_base_candidates("happiness", "ness")
    assert ("create", "silent_e_drop") in _suffix_base_candidates("creation", "ion")
    assert ("run", "consonant_doubling") in _suffix_base_candidates("runner", "er")


def test_transferable_gloss_ranker_distinguishes_unseen_derived_word_senses():
    graph = _graph()
    engine = CompositionalMeaningEngine(graph)
    candidates = engine._derivational_candidates(
        "replay", "v", frozenset({"theatrical", "performance", "stage", "actors"})
    )
    scores = transferable_gloss_scores(
        graph, candidates, frozenset({"theatrical", "performance", "stage", "actors"})
    )
    assert scores["morph:re:repetition:play-performance"] > scores[
        "morph:re:repetition:play-activity"
    ]


def test_transfer_features_are_trained_and_no_context_still_abstains():
    graph = _graph()
    model, _ = fit_meaning_evidence_model(_bank_training(graph), graph)
    assert "transfer_gloss_rank=top" in model._feature_log_likelihood
    assert any(key.startswith("transfer_gloss_strength=") for key in model._feature_log_likelihood)

    result = CompositionalMeaningEngine(graph, evidence_model=model).analyse(
        "bank", "", "n", document_id="unseen-no-context"
    )
    assert result.decision.selected_view_id is None
    assert result.status in {"ambiguous", "abstained"}



def test_semantic_context_ranker_expands_monosemous_anchors_and_abstains_on_ties():
    graph = _graph()
    engine = CompositionalMeaningEngine(graph)
    candidates = engine._derivational_candidates(
        "replay", "v", frozenset({"drama"})
    )

    scores = transferable_context_scores(
        graph, candidates, frozenset({"drama"}), ("p:n:drama",)
    )

    assert scores["morph:re:repetition:play-performance"] > scores[
        "morph:re:repetition:play-activity"
    ]
    assert unique_transfer_winner(scores) == "morph:re:repetition:play-performance"
    assert unique_transfer_winner({"left": 0.2, "right": 0.2}) is None
    no_context = transferable_context_scores(graph, candidates, frozenset())
    assert unique_transfer_winner(no_context) is None
    assert all(value == 0.0 for value in no_context.values())


def test_weighted_candidate_context_ranker_prefers_direct_gloss_match():
    graph = _graph()
    engine = CompositionalMeaningEngine(graph)
    candidates = engine._derivational_candidates(
        "replay", "v", frozenset({"theatrical", "performance", "stage"})
    )
    scores = weighted_transferable_context_scores(
        graph,
        candidates,
        frozenset({"theatrical", "performance", "stage"}),
    )

    assert scores["morph:re:repetition:play-performance"] > scores[
        "morph:re:repetition:play-activity"
    ]
    assert unique_transfer_winner(scores) == "morph:re:repetition:play-performance"
    assert all(0.0 <= score <= 1.0 for score in scores.values())
    no_context = weighted_transferable_context_scores(graph, candidates, frozenset())
    assert unique_transfer_winner(no_context) is None
