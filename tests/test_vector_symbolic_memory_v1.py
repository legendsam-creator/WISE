import pytest

from wise_n.vector_symbolic_memory_v1 import (
    AssociativeMemory,
    SQLiteAssociativeMemory,
    BinaryVector,
    bind,
    bundle,
    encode_record,
    encode_lexical_sense_record,
    encode_lexical_sense_slot,
    encode_sense_record,
    encode_sense_slot,
    encode_slot,
    permute,
    random_vector,
    similarity,
)
from wise_n.wordnet_semantics_v15 import (
    LexicalEntry, LexicalSense, WordNetLexicalGraph, WordNetSynset,
)


def _tiny_wordnet_graph():
    return WordNetLexicalGraph(
        version="test",
        license="test",
        entries=(
            LexicalEntry("entry-pilot", "pilot", "n"),
            LexicalEntry("entry-aviator", "aviator", "n"),
            LexicalEntry("entry-bank", "bank", "n"),
        ),
        senses=(
            LexicalSense("sense-pilot", None, "entry-pilot", "pilot", "n", "synset-aviator"),
            LexicalSense("sense-aviator", None, "entry-aviator", "aviator", "n", "synset-aviator"),
            LexicalSense("sense-bank", None, "entry-bank", "bank", "n", "synset-bank-finance"),
        ),
        synsets=(
            WordNetSynset("synset-aviator", "n", None, (), (), ("entry-pilot", "entry-aviator")),
            WordNetSynset("synset-bank-finance", "n", None, (), (), ("entry-bank",)),
        ),
        relations=(),
    )


def test_deterministic_random_hypervectors_are_reproducible():
    assert random_vector("concept:pilot", 4096, seed=17) == random_vector(
        "concept:pilot", 4096, seed=17
    )
    assert random_vector("concept:pilot", 4096, seed=17) != random_vector(
        "concept:pilot", 4096, seed=18
    )


def test_xor_binding_is_self_inverse():
    role = random_vector("role:agent", 2048, seed=3)
    value = random_vector("entity:pilot", 2048, seed=3)
    assert bind(bind(role, value), role) == value
    assert bind(role, value) == bind(value, role)


def test_permutation_is_reversible_and_wraps_at_dimension():
    vector = random_vector("sequence", 257, seed=4)
    assert permute(permute(vector, 19), -19) == vector
    assert permute(vector, 257) == vector


def test_hamming_similarity_is_normalized_and_exact_for_identical_vectors():
    left = BinaryVector(8, 0b11110000)
    right = BinaryVector(8, 0b11100000)
    assert similarity(left, left) == 1.0
    assert similarity(left, right) == pytest.approx(7 / 8)
    assert 0.0 <= similarity(left, right) <= 1.0


def test_majority_bundle_uses_bitwise_votes():
    values = (
        BinaryVector(8, 0b11110000),
        BinaryVector(8, 0b11100000),
        BinaryVector(8, 0b10110000),
    )
    assert bundle(values) == BinaryVector(8, 0b11110000)


def test_even_bundle_ties_are_deterministic():
    values = (BinaryVector(32, 0), BinaryVector(32, (1 << 32) - 1))
    assert bundle(values, tie_seed=9) == bundle(values, tie_seed=9)
    assert bundle(values, tie_seed=9) != bundle(values, tie_seed=10)


def test_associative_memory_returns_nearest_match_first():
    memory = AssociativeMemory(2048)
    exact = random_vector("exact", 2048, seed=1)
    distant = BinaryVector(2048, exact.bits ^ ((1 << 2048) - 1))
    memory.add("distant", distant)
    memory.add("exact", exact)
    matches = memory.query(exact, top_k=2)
    assert [item.key for item in matches] == ["exact", "distant"]
    assert matches[0].score == 1.0
    assert len(memory) == 2


def test_role_value_binding_can_be_unbound_with_the_role_vector():
    role = random_vector(("role", "agent"), 4096, seed=5)
    value = random_vector(("value", "pilot"), 4096, seed=5)
    encoded = encode_slot("agent", "pilot", dimension=4096, seed=5)
    assert bind(encoded, role) == value


def test_record_encoding_is_deterministic_and_preserves_dimension():
    fields = {"agent": "pilot", "action": "wave", "time": "past"}
    first = encode_record(fields, dimension=4096, seed=11)
    second = encode_record(dict(reversed(tuple(fields.items()))),
                           dimension=4096, seed=11)
    assert first == second
    assert first.dimension == 4096


@pytest.mark.parametrize("operation", [
    lambda: BinaryVector(0, 0),
    lambda: BinaryVector(4, 16),
    lambda: random_vector("bad", 0),
    lambda: bundle(()),
    lambda: encode_record({}),
    lambda: AssociativeMemory(0),
])
def test_invalid_vector_inputs_are_rejected(operation):
    with pytest.raises(ValueError):
        operation()


def test_dimension_mismatches_and_invalid_query_limits_are_rejected():
    left = random_vector("left", 64)
    right = random_vector("right", 65)
    with pytest.raises(ValueError, match="dimensions"):
        bind(left, right)
    with pytest.raises(ValueError, match="dimensions"):
        similarity(left, right)
    memory = AssociativeMemory(64)
    with pytest.raises(ValueError, match="dimensions"):
        memory.add("wrong", right)
    with pytest.raises(ValueError, match="top_k"):
        memory.query(left, top_k=0)


def test_sqlite_memory_persists_vectors_and_reopens(tmp_path):
    database = tmp_path / "wise-memory.sqlite"
    query = random_vector("query", 257, seed=21)
    near = BinaryVector(257, query.bits ^ 0b11)
    with SQLiteAssociativeMemory(str(database), 257, batch_size=2) as memory:
        memory.add("far", BinaryVector(257, query.bits ^ ((1 << 257) - 1)))
        memory.add("near", near)
        memory.add("exact", query)
        assert len(memory) == 3
        assert [item.key for item in memory.query(query, top_k=2)] == [
            "exact", "near"
        ]
    with SQLiteAssociativeMemory(str(database), 257, batch_size=1) as reopened:
        assert len(reopened) == 3
        assert reopened.query(query, top_k=1)[0].key == "exact"


def test_sqlite_memory_updates_and_removes_keys(tmp_path):
    database = tmp_path / "wise-memory-update.sqlite"
    first = random_vector("first", 128, seed=1)
    second = random_vector("second", 128, seed=2)
    with SQLiteAssociativeMemory(str(database), 128) as memory:
        memory.add("item", first)
        memory.add("item", second)
        assert len(memory) == 1
        assert memory.query(second, top_k=1)[0].score == 1.0
        assert memory.remove("item")
        assert not memory.remove("item")
        assert len(memory) == 0


def test_sqlite_memory_rejects_schema_dimension_mismatch(tmp_path):
    database = tmp_path / "wise-memory-schema.sqlite"
    with SQLiteAssociativeMemory(str(database), 128):
        pass
    with pytest.raises(ValueError, match="schema/dimension mismatch"):
        SQLiteAssociativeMemory(str(database), 256)


def test_sqlite_memory_rejects_wrong_dimensions_and_invalid_batch_size(tmp_path):
    with pytest.raises(ValueError, match="batch_size"):
        SQLiteAssociativeMemory(str(tmp_path / "bad.sqlite"), 128, batch_size=0)
    with SQLiteAssociativeMemory(str(tmp_path / "valid.sqlite"), 128) as memory:
        with pytest.raises(ValueError, match="dimensions"):
            memory.add("bad", random_vector("bad", 129))
        with pytest.raises(ValueError, match="dimensions"):
            memory.query(random_vector("bad", 129))


def test_sqlite_memory_rejects_corrupted_vector_blob(tmp_path):
    import sqlite3
    database = tmp_path / "wise-memory-corrupt.sqlite"
    vector = random_vector("stored", 128, seed=6)
    with SQLiteAssociativeMemory(str(database), 128) as memory:
        memory.add("item", vector)
    connection = sqlite3.connect(database)
    connection.execute(
        "UPDATE memory_vectors SET vector = ? WHERE key = ?",
        (sqlite3.Binary(b"short"), "item"),
    )
    connection.commit()
    connection.close()
    with SQLiteAssociativeMemory(str(database), 128) as memory:
        with pytest.raises(ValueError, match="corrupt vector length"):
            memory.query(vector, top_k=1)



def test_sqlite_add_many_streams_and_matches_in_memory_top_k(tmp_path):
    vectors = [
        (f"item-{index}", random_vector(("batch", index), 257, seed=13))
        for index in range(30)
    ]
    query = vectors[12][1]
    expected = AssociativeMemory(257)
    for key, vector in vectors:
        expected.add(key, vector)
    database = tmp_path / "wise-memory-batch.sqlite"
    with SQLiteAssociativeMemory(str(database), 257, batch_size=3) as memory:
        memory.add_many(iter(vectors))
        assert len(memory) == len(vectors)
        assert memory.query(query, top_k=7) == expected.query(query, top_k=7)


def test_binary_vector_rejects_non_integer_dimensions_and_bits():
    with pytest.raises(ValueError, match="positive integer"):
        BinaryVector(True, 0)
    with pytest.raises(ValueError, match="non-negative integer"):
        BinaryVector(8, True)
    with pytest.raises(ValueError, match="positive integer"):
        BinaryVector(8.5, 0)



def test_resolved_lexical_sense_encoding_does_not_need_full_wordnet_graph():
    graph = _tiny_wordnet_graph()
    pilot = graph.senses["sense-pilot"]
    aviator = graph.senses["sense-aviator"]
    first = encode_lexical_sense_slot("agent", pilot, 1024, seed=3)
    second = encode_lexical_sense_slot("agent", aviator, 1024, seed=3)
    assert first == second
    record = encode_lexical_sense_record(
        {"agent": pilot, "alias": aviator}, 1024, seed=3
    )
    assert record.dimension == 1024



def test_resolved_sense_record_requires_synset_identity():
    from wise_n.wordnet_semantics_v15 import LexicalSense
    invalid = LexicalSense("sense-x", None, "entry-x", "x", "n", "")
    with pytest.raises(ValueError, match="sense.synset_id"):
        encode_lexical_sense_slot("agent", invalid, 256)



def test_wordnet_synonyms_share_sense_grounded_hypervectors():
    graph = _tiny_wordnet_graph()
    pilot = encode_sense_slot("agent", "sense-pilot", graph, 2048, seed=17)
    aviator = encode_sense_slot("agent", "sense-aviator", graph, 2048, seed=17)
    bank = encode_sense_slot("agent", "sense-bank", graph, 2048, seed=17)
    assert pilot == aviator
    assert similarity(pilot, aviator) == 1.0
    assert bank != pilot


def test_sense_record_requires_explicit_known_wordnet_senses():
    graph = _tiny_wordnet_graph()
    first = encode_sense_record(
        {"agent": "sense-pilot", "action": "sense-aviator"},
        graph, 1024, seed=9,
    )
    second = encode_sense_record(
        {"action": "sense-aviator", "agent": "sense-pilot"},
        graph, 1024, seed=9,
    )
    assert first == second
    with pytest.raises(KeyError, match="unknown WordNet sense"):
        encode_sense_slot("agent", "missing-sense", graph, 1024)
