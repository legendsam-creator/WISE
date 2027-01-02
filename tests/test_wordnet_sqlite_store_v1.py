import gzip

import pytest

from wise_n.wordnet_sqlite_store_v1 import SQLiteWordNetLexicalStore
from wise_n.wordnet_semantics_v15 import WordNetLexicalGraph
from wise_n.vector_symbolic_memory_v1 import encode_lexical_sense_slot


XML = """<?xml version="1.0" encoding="UTF-8"?>
<Lexicon id="oewn" label="Open English WordNet" version="2026" license="CC BY 4.0 + Princeton WordNet License">
  <LexicalEntry id="entry-pilot">
    <Lemma writtenForm="pilot" partOfSpeech="n"><Pronunciation>ˈpaɪlət</Pronunciation></Lemma>
    <Sense id="sense-pilot" synset="synset-aviator" />
  </LexicalEntry>
  <LexicalEntry id="entry-aviator">
    <Lemma writtenForm="aviator" partOfSpeech="n" />
    <Sense id="sense-aviator" synset="synset-aviator" />
  </LexicalEntry>
  <LexicalEntry id="entry-person">
    <Lemma writtenForm="person" partOfSpeech="n" />
    <Sense id="sense-person" synset="synset-person" />
  </LexicalEntry>
  <Synset id="synset-aviator" partOfSpeech="n" members="entry-pilot entry-aviator">
    <Definition>A person who flies an aircraft.</Definition>
    <Example>The pilot checked the aircraft.</Example>
    <SynsetRelation relType="hypernym" target="synset-person" />
  </Synset>
  <Synset id="synset-person" partOfSpeech="n" members="entry-person">
    <Definition>A human being.</Definition>
  </Synset>
</Lexicon>
"""


def _write_xml(path):
    path.write_text(XML, encoding="utf-8")
    return path


def test_streams_wordnet_xml_into_disk_store_and_queries_senses(tmp_path):
    source = _write_xml(tmp_path / "mini-oewn.xml")
    database = tmp_path / "wordnet.sqlite"
    with SQLiteWordNetLexicalStore.import_gwn_lmf(source, str(database)) as store:
        assert store.metadata["version"] == "2026"
        assert store.counts() == {
            "lexical_entries": 3,
            "lexical_senses": 3,
            "wordnet_synsets": 2,
            "wordnet_relations": 1,
        }
        senses = store.senses_for("PILOT", "n")
        assert len(senses) == 1
        assert senses[0].sense_id == "sense-pilot"
        assert senses[0].synset_id == "synset-aviator"
        assert store.senses_for("unknown") == ()


def test_disk_store_preserves_synonym_and_relation_queries(tmp_path):
    source = _write_xml(tmp_path / "mini-oewn.xml")
    with SQLiteWordNetLexicalStore.import_gwn_lmf(source, str(tmp_path / "lex.sqlite")) as store:
        assert store.synonyms_for_sense("sense-pilot") == ("aviator", "pilot")
        relations = store.relations_for_synset("synset-aviator", "hypernym")
        assert len(relations) == 1
        assert relations[0].target_id == "synset-person"
        related = store.related_synsets("sense-pilot", relation="hypernym", max_hops=2)
        assert [(item.synset_id, depth) for item, depth in related] == [
            ("synset-person", 1)
        ]


def test_streaming_import_supports_gzip_sources(tmp_path):
    source = tmp_path / "mini-oewn.xml.gz"
    with gzip.open(source, "wt", encoding="utf-8") as handle:
        handle.write(XML)
    with SQLiteWordNetLexicalStore.import_gwn_lmf(
        source, str(tmp_path / "compressed.sqlite")
    ) as store:
        assert store.senses_for("aviator")[0].synset_id == "synset-aviator"


def test_import_rejects_wrong_release_and_rolls_back(tmp_path):
    source = _write_xml(tmp_path / "mini-oewn.xml")
    database = tmp_path / "wrong-version.sqlite"
    with pytest.raises(ValueError, match="release mismatch"):
        SQLiteWordNetLexicalStore.import_gwn_lmf(
            source, str(database), expected_version="2025"
        )
    with SQLiteWordNetLexicalStore(str(database)) as store:
        assert store._table_exists("wordnet_meta")
        assert store._connection.execute(
            "SELECT COUNT(*) FROM lexical_entries"
        ).fetchone()[0] == 0


def test_import_rejects_reusing_a_populated_database(tmp_path):
    source = _write_xml(tmp_path / "mini-oewn.xml")
    database = str(tmp_path / "once.sqlite")
    with SQLiteWordNetLexicalStore.import_gwn_lmf(source, database):
        pass
    with pytest.raises(ValueError, match="already contains"):
        SQLiteWordNetLexicalStore.import_gwn_lmf(source, database)


def test_invalid_hop_limit_is_rejected(tmp_path):
    source = _write_xml(tmp_path / "mini-oewn.xml")
    with SQLiteWordNetLexicalStore.import_gwn_lmf(
        source, str(tmp_path / "hops.sqlite")
    ) as store:
        with pytest.raises(ValueError, match="max_hops"):
            store.related_synsets("sense-pilot", max_hops=0)
        with pytest.raises(ValueError, match="max_hops"):
            store.related_synsets("sense-pilot", max_hops=True)


def test_unknown_sense_returns_no_synonyms_or_relations(tmp_path):
    source = _write_xml(tmp_path / "mini-oewn.xml")
    with SQLiteWordNetLexicalStore.import_gwn_lmf(
        source, str(tmp_path / "unknown.sqlite")
    ) as store:
        assert store.sense_by_id("missing") is None
        assert store.synonyms_for_sense("missing") == ()
        assert store.relations_for_sense("missing") == ()



def test_sqlite_store_matches_in_memory_wordnet_queries(tmp_path):
    source = _write_xml(tmp_path / "equivalence.xml")
    graph = WordNetLexicalGraph.from_gwn_lmf(source)
    with SQLiteWordNetLexicalStore.import_gwn_lmf(
        source, str(tmp_path / "equivalence.sqlite")
    ) as store:
        assert store.senses_for("pilot", "n") == graph.senses_for("pilot", "n")
        assert store.synonyms_for_sense("sense-pilot") == graph.synonyms_for_sense("sense-pilot")
        assert store.relations_for_synset("synset-aviator") == graph.relations_for_synset("synset-aviator")
        assert [
            (synset.synset_id, depth)
            for synset, depth in store.related_synsets("sense-pilot", max_hops=2)
        ] == [
            (synset.synset_id, depth)
            for synset, depth in graph.related_synsets("sense-pilot", max_hops=2)
        ]



def test_disk_fetched_wordnet_sense_can_feed_vector_symbolic_memory(tmp_path):
    source = _write_xml(tmp_path / "sense-to-vector.xml")
    with SQLiteWordNetLexicalStore.import_gwn_lmf(
        source, str(tmp_path / "sense-to-vector.sqlite")
    ) as store:
        sense = store.sense_by_id("sense-pilot")
        assert sense is not None
        vector = encode_lexical_sense_slot("agent", sense, 1024, seed=7)
        assert vector.dimension == 1024
