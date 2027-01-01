from __future__ import annotations

import pytest

from wise_n.contextual_grounding_v10 import ContextualLexicon
from wise_n.linguistic_analysis_v15 import (
    EnglishLinguisticAnalyzer,
    LexicalRelationGraph,
    LinguisticLogicInterpreter,
    MorphemeRuleLearner,
    MorphologyAwareLexicon,
    SyntacticConstructionMemory,
    parse_conllu,
)
from wise_n.logic_query_v14 import LogicParseError


def _rules():
    return MorphemeRuleLearner([
        ("walked", "walk", "Tense=Past"),
        ("played", "play", "Tense=Past"),
        ("worked", "work", "Tense=Past"),
        ("tested", "test", "Tense=Past"),
        ("liked", "like", "Tense=Past"),
        ("serviced", "service", "Tense=Past"),
        ("aerostats", "aerostat", "Number=Plur"),
        ("crews", "crew", "Number=Plur"),
        ("devices", "device", "Number=Plur"),
        ("laboratories", "laboratory", "Number=Plur"),
        ("studies", "study", "Number=Plur"),
        ("sensors", "sensor", "Number=Plur"),
    ], min_support=2, min_confidence=0.55, min_margin=0.05)


def test_learner_extracts_reusable_suffix_rewrite_rules():
    learner = _rules()
    assert any(rule.surface_suffix == "ed" and rule.lemma_suffix == "" for rule in learner.rules)
    assert any(rule.surface_suffix == "ies" and rule.lemma_suffix == "y" for rule in learner.rules)
    assert learner.predict("aerostats").lemma == "aerostat"
    assert learner.predict("laboratories").lemma == "laboratory"


def test_ambiguous_rewrites_are_reported_as_candidates_not_guessed():
    learner = MorphemeRuleLearner([
        ("walked", "walk", "Tense=Past"),
        ("played", "play", "Tense=Past"),
        ("liked", "like", "Tense=Past"),
        ("baked", "bake", "Tense=Past"),
    ], min_support=1, min_confidence=0.99, min_margin=0.45)
    assert learner.predict("worked") is None
    assert learner.candidates("worked")


def test_morphology_adapter_resolves_unseen_forms_of_new_domain_terms():
    lexicon = ContextualLexicon([
        ("airworthy", "attr:airworthy", "airworthy certified aerostat"),
        ("airworthy", "attr:airworthy", "airworthy flight-capable platform"),
        ("aerostat", "type:aerostat", "an aerostat is a lighter-than-air aircraft"),
        ("aerostat", "type:aerostat", "the aerostat is a buoyant aviation craft"),
        ("service", "rel:maintained_by", "service and maintenance of a craft"),
        ("service", "rel:maintained_by", "a service team maintains the craft"),
        ("certified", "attr:certified", "certified approved safety team"),
        ("certified", "attr:certified", "the certified crew meets standards"),
        ("crew", "type:crew", "crew team of trained operators"),
        ("crew", "type:crew", "a crew is a group of operators"),
    ], min_support=2)
    interpreter = LinguisticLogicInterpreter(lexicon, _rules())
    frame = interpreter.interpret(
        "List airworthy aerostats serviced by certified crews."
    )
    assert frame.task["select"] == {"type": "aerostat", "attribute": "airworthy"}
    assert frame.task["where"]["all"] == [{
        "relation": "maintained_by",
        "target_type": "crew",
        "target_attribute": "certified",
    }]
    morphology = [
        item for item in frame.evidence if item.label.startswith("morph:lemma:")
    ]
    assert {item.surface for item in morphology} == {"aerostats", "serviced", "crews"}


def test_adapter_abstains_when_morphological_candidates_point_to_conflicting_senses():
    rules = MorphemeRuleLearner([
        ("buses", "bus", "Number=Plur"),
        ("buses", "buse", "Number=Plur"),
        ("boxes", "box", "Number=Plur"),
        ("houses", "house", "Number=Plur"),
    ], min_support=1)
    lexicon = ContextualLexicon([
        ("bus", "type:vehicle", "bus vehicle route"),
        ("bus", "type:vehicle", "public bus transport"),
        ("buse", "type:fictional_object", "buse imaginary object"),
        ("buse", "type:fictional_object", "the fictional buse"),
    ], min_support=2)
    decision = MorphologyAwareLexicon(lexicon, rules).resolve("buses", "buses")
    assert decision.label is None
    assert decision.status == "ambiguous_morphology"


def test_linguistic_analysis_preserves_spans_and_morpheme_segments():
    lexicon = ContextualLexicon([
        ("service", "rel:maintained_by", "service maintains a platform"),
        ("service", "rel:maintained_by", "service and maintenance work"),
        ("aerostat", "type:aerostat", "an aerostat is an aircraft"),
        ("aerostat", "type:aerostat", "the aerostat is a craft"),
    ], min_support=2)
    adapter = MorphologyAwareLexicon(lexicon, _rules())
    analysis = EnglishLinguisticAnalyzer(_rules(), adapter).analyze(
        "The laboratories serviced aerostats."
    )
    rows = {token.surface: token for token in analysis.tokens}
    assert rows["laboratories"].lemma == "laboratory"
    assert rows["serviced"].lemma == "service"
    assert rows["aerostats"].lemma == "aerostat"
    assert rows["serviced"].segments[0].kind == "lemma"
    assert rows["serviced"].segments[1].kind == "inflectional_morpheme"
    sentence = "The laboratories serviced aerostats."
    assert sentence[rows["laboratories"].start:rows["laboratories"].end] == "laboratories"


def test_lexical_relation_graph_keeps_etymology_separate_and_cited():
    graph = LexicalRelationGraph()
    graph.add("helpful", "help", "derivation_of", "annotated word-family example")
    with pytest.raises(ValueError, match="source reference"):
        graph.add("helpful", "help", "etymological_origin", "unsupported origin")
    graph.add(
        "kind", "cynd", "etymological_origin", "historical dictionary",
        source_reference="https://example.org/etymology/kind",
    )
    assert len(graph.related("helpful")) == 1
    assert len(graph.related("kind", "etymological_origin")) == 1


def test_syntactic_memory_learns_dependency_constructions_from_conllu():
    sentences = parse_conllu(
        "1\tstudents\tstudent\tNOUN\tNNS\tNumber=Plur\t2\tnsubj\t_\t_\n"
        "2\tplay\tplay\tVERB\tVBP\tVerbForm=Fin\t0\troot\t_\t_\n"
        "3\tgames\tgame\tNOUN\tNNS\tNumber=Plur\t2\tobj\t_\t_\n"
    )
    syntax = SyntacticConstructionMemory().fit_sentences(sentences)
    assert syntax.support("VERB", "nsubj", "NOUN") == 1
    assert syntax.support("VERB", "obj", "NOUN") == 1
    assert syntax.construction_count == 2


def test_conllu_rejects_malformed_rows():
    with pytest.raises(ValueError, match="10 tab-separated"):
        parse_conllu("1\tbad\tbad\tNOUN")


def test_known_forms_use_observed_lemmas_before_general_suffix_rules():
    learner = MorphemeRuleLearner([
        ("cats", "cat", "Number=Plur"),
        ("dogs", "dog", "Number=Plur"),
        ("series", "series", "Number=Sing"),
        ("species", "species", "Number=Sing"),
        ("went", "go", "Tense=Past"),
    ], min_support=2, min_confidence=0.55, min_margin=0.05)

    # The productive s -> empty rule would incorrectly turn "series" into
    # "serie" if it overrode an exact observed surface-form/lemma pair.
    assert learner.predict("series").lemma == "series"
    # Exact training evidence also preserves observed irregular mappings.
    assert learner.predict("went").lemma == "go"


def test_productive_morphology_requires_explicit_inflection_features():
    learner = MorphemeRuleLearner([
        # Valid inflectional evidence remains productive.
        ("walked", "walk", "Tense=Past"),
        ("played", "play", "Tense=Past"),
        ("worked", "work", "Tense=Past"),
        # These malformed/unlicensed changes must not become rewrite rules.
        ("for", "fo", "_"),
        ("generation", "generat", "Gender=Neut"),
        ("models", "model", "_"),
    ], min_support=2, min_confidence=0.55, min_margin=0.05)

    assert learner.predict("walked").lemma == "walk"
    assert learner.predict("played").lemma == "play"
    assert learner.predict("for") is None
    assert learner.predict("generation") is None
    # Unannotated surface/lemma differences are not admitted as productive
    # morphology even when they share a plausible suffix.
    assert all(rule.feature_family not in {"other", "unspecified"} for rule in learner.rules)

def test_infinitive_morphology_is_preserved_for_clause_candidate_gating():
    learner = MorphemeRuleLearner([
        ("repair", "repair", "VerbForm=Inf"),
        ("inspect", "inspect", "VerbForm=Inf"),
        ("calibrate", "calibrate", "VerbForm=Inf"),
    ], min_support=1)
    assert learner.predict("repair").feature_family == "infinitive"
    assert learner.predict("inspect").feature_family == "infinitive"
