from __future__ import annotations

import gzip

import pytest

from wise_n.contextual_grounding_v10 import ContextualLexicon
from wise_n.linguistic_analysis_v15 import LinguisticLogicInterpreter, MorphemeRuleLearner
from wise_n.wordnet_semantics_v15 import WordNetLexicalGraph, WordNetSemanticBridge


XML = """<?xml version="1.0" encoding="UTF-8"?>
<LexicalResource xmlns:dc="https://globalwordnet.github.io/schemas/dc/">
  <Lexicon id="oewn" label="Open English WordNet" language="en"
           email="test@example.invalid" license="CC BY 4.0" version="2026">
    <LexicalEntry id="bank-n">
      <Lemma writtenForm="bank" partOfSpeech="n"/>
      <Sense id="bank-finance" synset="bank-finance-synset" dc:identifier="bank%1:14:00::"/>
      <Sense id="bank-river" synset="bank-river-synset">
        <SenseRelation relType="exemplifies" target="bank-river-synset"/>
      </Sense>
    </LexicalEntry>
    <LexicalEntry id="depository-n">
      <Lemma writtenForm="depository" partOfSpeech="n"/>
      <Sense id="depository-sense" synset="bank-finance-synset"/>
    </LexicalEntry>
    <LexicalEntry id="credit-union-n">
      <Lemma writtenForm="credit union" partOfSpeech="n"/>
      <Sense id="credit-union-sense" synset="bank-finance-synset"/>
    </LexicalEntry>
    <LexicalEntry id="financial-institution-n">
      <Lemma writtenForm="financial institution" partOfSpeech="n"/>
      <Sense id="financial-institution-sense" synset="financial-institution-synset"/>
    </LexicalEntry>
    <LexicalEntry id="crew-n">
      <Lemma writtenForm="crew" partOfSpeech="n"/>
      <Sense id="crew-sense" synset="crew-synset"/>
    </LexicalEntry>
    <LexicalEntry id="service-v">
      <Lemma writtenForm="service" partOfSpeech="v"/>
      <Sense id="service-sense" synset="service-synset">
        <SenseRelation relType="derivation" target="service-noun-sense"/>
      </Sense>
    </LexicalEntry>
    <LexicalEntry id="service-n">
      <Lemma writtenForm="service" partOfSpeech="n"/>
      <Sense id="service-noun-sense" synset="service-noun-synset"/>
    </LexicalEntry>
    <LexicalEntry id="river-n">
      <Lemma writtenForm="river" partOfSpeech="n"/>
      <Sense id="river-sense" synset="river-synset"/>
    </LexicalEntry>
    <Synset id="bank-finance-synset" ili="i00001" partOfSpeech="n">
      <Definition>a financial institution that accepts deposits and makes loans</Definition>
      <Example>the bank approved the mortgage</Example>
      <SynsetRelation relType="hypernym" target="financial-institution-synset"/>
    </Synset>
    <Synset id="bank-river-synset" ili="i00002" partOfSpeech="n">
      <Definition>sloping land beside a river or stream</Definition>
      <Example>they sat on the river bank</Example>
    </Synset>
    <Synset id="financial-institution-synset" ili="i00003" partOfSpeech="n">
      <Definition>an institution that handles money</Definition>
    </Synset>
    <Synset id="crew-synset" ili="i00004" partOfSpeech="n">
      <Definition>a team of people who work together</Definition>
    </Synset>
    <Synset id="service-synset" ili="i00005" partOfSpeech="v">
      <Definition>perform work or provide maintenance for someone or something</Definition>
    </Synset>
    <Synset id="service-noun-synset" ili="i00006" partOfSpeech="n">
      <Definition>work done for another person or organization</Definition>
    </Synset>
    <Synset id="river-synset" ili="i00007" partOfSpeech="n">
      <Definition>a large natural stream of water</Definition>
    </Synset>
  </Lexicon>
</LexicalResource>
"""


def _write_xml(tmp_path):
    path = tmp_path / "wordnet-fixture.xml.gz"
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write(XML)
    return path


def test_gwn_lmf_loader_preserves_ambiguous_senses_and_multiword_lemmas(tmp_path):
    graph = WordNetLexicalGraph.from_gwn_lmf(_write_xml(tmp_path))
    bank = graph.senses_for("bank", "n")
    assert {item.sense_id for item in bank} == {"bank-finance", "bank-river"}
    assert len(graph.senses_for("credit union", "n")) == 1
    assert len(graph.senses_for("credit_union", "n")) == 1
    assert graph.version == "2026"
    assert graph.license == "CC BY 4.0"
    with pytest.raises(ValueError, match="release mismatch"):
        WordNetLexicalGraph.from_gwn_lmf(_write_xml(tmp_path), expected_version="2099")


def test_synset_membership_and_hypernym_relations_are_distinct(tmp_path):
    graph = WordNetLexicalGraph.from_gwn_lmf(_write_xml(tmp_path))
    synonyms = graph.synonyms_for_sense("bank-finance")
    assert set(synonyms) == {"bank", "depository", "credit union"}
    parents = graph.related_synsets("bank-finance", relation="hypernym")
    assert [(item.synset_id, depth) for item, depth in parents] == [
        ("financial-institution-synset", 1)
    ]


def test_gloss_overlap_ranks_but_does_not_force_word_sense_selection(tmp_path):
    graph = WordNetLexicalGraph.from_gwn_lmf(_write_xml(tmp_path))
    river = graph.rank_senses_by_context("bank", "river water shore")
    assert len(graph._gloss_term_cache) == 2
    cache_before_repeat = dict(graph._gloss_term_cache)
    river_again = graph.rank_senses_by_context("bank", "river water shore")
    assert river_again == river
    assert graph._gloss_term_cache == cache_before_repeat
    finance = graph.rank_senses_by_context("bank", "deposit money loan mortgage")
    assert river.candidates[0].sense.sense_id == "bank-river"
    assert finance.candidates[0].sense.sense_id == "bank-finance"
    assert river.status == "ranked_candidates_not_disambiguated"
    assert finance.status == "ranked_candidates_not_disambiguated"
    assert len(river.candidates) == 2


def test_sense_derivation_is_not_confused_with_inflection_or_etymology(tmp_path):
    graph = WordNetLexicalGraph.from_gwn_lmf(_write_xml(tmp_path))
    relations = graph.relations_for_sense("service-sense", "derivation")
    assert len(relations) == 1
    assert relations[0].target_id == "service-noun-sense"
    assert graph.relations_for_sense("service-sense", "etymological_origin") == ()


def test_morphology_normalization_can_retrieve_wordnet_candidates_without_selecting_them(tmp_path):
    graph = WordNetLexicalGraph.from_gwn_lmf(_write_xml(tmp_path))
    morphology = MorphemeRuleLearner([
        ("crews", "crew", "Number=Plur"),
        ("devices", "device", "Number=Plur"),
        ("sensors", "sensor", "Number=Plur"),
    ], min_support=2, min_confidence=0.51, min_margin=0.0)
    bridge = WordNetSemanticBridge(graph)
    candidate = morphology.predict("crews")
    assert candidate is not None and candidate.lemma == "crew"
    assert bridge.candidate_senses(candidate.lemma)[0].sense_id == "crew-sense"


def test_wordnet_candidate_evidence_is_added_to_verified_semantic_frame(tmp_path):
    graph = WordNetLexicalGraph.from_gwn_lmf(_write_xml(tmp_path))
    lexicon = ContextualLexicon([
        ("blue", "attr:blue", "blue beacon"),
        ("blue", "attr:blue", "blue sensor"),
        ("beacon", "type:beacon", "beacon device"),
        ("beacon", "type:beacon", "beacon equipment"),
        ("service", "rel:serviced_by", "service a craft with maintenance"),
        ("service", "rel:serviced_by", "service team maintains the equipment"),
        ("silver", "attr:silver", "silver crew"),
        ("silver", "attr:silver", "silver operators"),
        ("crew", "type:crew", "crew team of operators"),
        ("crew", "type:crew", "crew group of workers"),
    ], min_support=2)
    morphology = MorphemeRuleLearner([
        ("serviced", "service", "Tense=Past"),
        ("calibrated", "calibrate", "Tense=Past"),
        ("replayed", "replay", "Tense=Past"),
        ("tested", "test", "Tense=Past"),
        ("beacons", "beacon", "Number=Plur"),
        ("crews", "crew", "Number=Plur"),
        ("sensors", "sensor", "Number=Plur"),
    ], min_support=2, min_confidence=0.51, min_margin=0.0)
    interpreter = LinguisticLogicInterpreter(
        lexicon, morphology, wordnet_graph=graph
    )
    frame = interpreter.interpret("Count blue beacons serviced by silver crews.")
    assert frame.task_schema == "WISE.LogicQuery.v1"
    wordnet_rows = [
        item for item in frame.evidence
        if item.label.startswith("wordnet_sense_candidate:")
    ]
    assert wordnet_rows
    assert any(item.surface == "serviced" for item in wordnet_rows)
    assert any(item.surface == "crews" for item in wordnet_rows)
    assert all("candidate_membership" in item.source for item in wordnet_rows)
    assert all(item.confidence == 1.0 for item in wordnet_rows)


def test_unknown_domain_lemma_is_not_given_a_made_up_wordnet_sense(tmp_path):
    graph = WordNetLexicalGraph.from_gwn_lmf(_write_xml(tmp_path))
    assert graph.senses_for("aerostat") == ()
    ranking = graph.rank_senses_by_context("aerostat", "lighter than air aircraft")
    assert ranking.status == "no_wordnet_entry"


def test_integrity_report_exposes_unresolved_relation_references(tmp_path):
    graph = WordNetLexicalGraph.from_gwn_lmf(_write_xml(tmp_path))
    report = graph.integrity_report()
    assert report["entries"] == 8
    assert report["senses_missing_synset"] == 0
    assert report["synset_relations_missing_target"] == 0
    assert report["sense_relations_missing_target"] == 0
    assert report["total_relations"] >= 2


def test_wordnet_types_are_available_through_lazy_package_exports():
    from wise_n import WordNetLexicalGraph as PackageWordNetGraph
    from wise_n import WordNetSemanticBridge as PackageWordNetBridge

    assert PackageWordNetGraph is WordNetLexicalGraph
    assert PackageWordNetBridge is WordNetSemanticBridge
