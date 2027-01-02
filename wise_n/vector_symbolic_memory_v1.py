"""Compact binary vector-symbolic primitives for isolated WISE research.

This module provides deterministic packed-bit operations and a tiny associative
memory baseline. It is not a language model, ontology, or validated reasoning
engine; downstream experiments must measure collision rates and transfer.
"""
from __future__ import annotations

import hashlib
import heapq
import sqlite3
from dataclasses import dataclass
from typing import Iterable, Mapping

from .wordnet_semantics_v15 import LexicalSense, WordNetLexicalGraph


@dataclass(frozen=True)
class BinaryVector:
    """A fixed-width binary hypervector stored as one Python integer."""

    dimension: int
    bits: int

    def __post_init__(self) -> None:
        if (isinstance(self.dimension, bool) or not isinstance(self.dimension, int)
                or self.dimension < 1):
            raise ValueError("dimension must be a positive integer")
        if isinstance(self.bits, bool) or not isinstance(self.bits, int) or self.bits < 0:
            raise ValueError("bits must be a non-negative integer")
        if self.bits >> self.dimension:
            raise ValueError("bits exceed vector dimension")

    @property
    def packed_bytes(self) -> int:
        return (self.dimension + 7) // 8


def _mask(dimension: int) -> int:
    if dimension < 1:
        raise ValueError("dimension must be positive")
    return (1 << dimension) - 1


def random_vector(key: object, dimension: int = 8192, seed: int = 0) -> BinaryVector:
    """Generate a stable pseudorandom hypervector without NumPy or Torch."""
    mask = _mask(dimension)
    needed = (dimension + 7) // 8
    seed_bytes = str(int(seed)).encode("ascii")
    key_bytes = repr(key).encode("utf-8")
    output = bytearray()
    counter = 0
    while len(output) < needed:
        digest = hashlib.blake2b(
            seed_bytes + b"\0" + key_bytes + counter.to_bytes(8, "little"),
            digest_size=64,
        ).digest()
        output.extend(digest)
        counter += 1
    bits = int.from_bytes(output[:needed], "little") & mask
    return BinaryVector(dimension, bits)


def _same_dimension(left: BinaryVector, right: BinaryVector) -> None:
    if left.dimension != right.dimension:
        raise ValueError("hypervector dimensions must match")


def bind(left: BinaryVector, right: BinaryVector) -> BinaryVector:
    """XOR binding; self-inverse and preserves vector dimensionality."""
    _same_dimension(left, right)
    return BinaryVector(left.dimension, left.bits ^ right.bits)


def permute(vector: BinaryVector, shifts: int = 1) -> BinaryVector:
    """Circularly rotate bit positions by shifts."""
    dimension = vector.dimension
    shift = int(shifts) % dimension
    if shift == 0:
        return vector
    mask = _mask(dimension)
    rotated = ((vector.bits << shift) & mask) | (vector.bits >> (dimension - shift))
    return BinaryVector(dimension, rotated)


def similarity(left: BinaryVector, right: BinaryVector) -> float:
    """Return normalized Hamming similarity in [0, 1]."""
    _same_dimension(left, right)
    distance = (left.bits ^ right.bits).bit_count()
    return 1.0 - distance / left.dimension


def bundle(vectors: Iterable[BinaryVector], tie_seed: int = 0) -> BinaryVector:
    """Majority bundle; deterministic tie-breaking handles even bundle sizes."""
    values = tuple(vectors)
    if not values:
        raise ValueError("at least one vector is required")
    dimension = values[0].dimension
    if any(value.dimension != dimension for value in values):
        raise ValueError("hypervector dimensions must match")
    if len(values) == 1:
        return values[0]
    tie = random_vector(("bundle-tie", tie_seed), dimension, seed=0)
    result = 0
    count = len(values)
    half = count // 2
    for index in range(dimension):
        ones = sum((value.bits >> index) & 1 for value in values)
        if ones > half or (count % 2 == 0 and ones == half
                           and ((tie.bits >> index) & 1)):
            result |= 1 << index
    return BinaryVector(dimension, result)


@dataclass(frozen=True)
class MemoryMatch:
    key: str
    score: float


class AssociativeMemory:
    """Small in-memory nearest-neighbour baseline over packed binary vectors."""

    def __init__(self, dimension: int):
        if dimension < 1:
            raise ValueError("dimension must be positive")
        self.dimension = dimension
        self._items: dict[str, BinaryVector] = {}

    def add(self, key: str, vector: BinaryVector) -> None:
        if not isinstance(key, str) or not key:
            raise ValueError("memory key must be a non-empty string")
        if vector.dimension != self.dimension:
            raise ValueError("hypervector dimensions must match memory")
        self._items[key] = vector

    def query(self, vector: BinaryVector, top_k: int = 5) -> tuple[MemoryMatch, ...]:
        if vector.dimension != self.dimension:
            raise ValueError("hypervector dimensions must match memory")
        if top_k < 1:
            raise ValueError("top_k must be positive")
        ranked = (
            MemoryMatch(key, similarity(vector, stored))
            for key, stored in self._items.items()
        )
        return tuple(heapq.nsmallest(
            top_k, ranked, key=lambda item: (-item.score, item.key)
        ))

    def __len__(self) -> int:
        return len(self._items)


def encode_slot(role: str, value: str, dimension: int = 8192,
                seed: int = 0) -> BinaryVector:
    """Encode one role/value association using XOR binding."""
    role_vector = random_vector(("role", role), dimension, seed)
    value_vector = random_vector(("value", value), dimension, seed)
    return bind(role_vector, value_vector)


def encode_record(fields: Mapping[str, str], dimension: int = 8192,
                  seed: int = 0) -> BinaryVector:
    """Bundle independently bound role/value associations into one record."""
    if not fields:
        raise ValueError("record must contain at least one field")
    slots = [
        encode_slot(role, value, dimension=dimension, seed=seed)
        for role, value in sorted(fields.items())
    ]
    return bundle(slots, tie_seed=seed)



def encode_lexical_sense_slot(
    role: str,
    sense: LexicalSense,
    dimension: int = 8192,
    seed: int = 0,
) -> BinaryVector:
    """Encode an already-resolved WordNet sense without loading the full graph."""
    if not isinstance(sense, LexicalSense):
        raise TypeError("sense must be a LexicalSense record")
    for field in ("sense_id", "lemma", "part_of_speech", "synset_id"):
        value = getattr(sense, field, None)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"sense.{field} must be a non-empty string")
    if not isinstance(role, str) or not role:
        raise ValueError("role must be a non-empty string")
    return encode_slot(
        role, "wordnet-synset:" + sense.synset_id,
        dimension=dimension, seed=seed,
    )


def encode_sense_slot(
    role: str,
    sense_id: str,
    lexical_graph: WordNetLexicalGraph,
    dimension: int = 8192,
    seed: int = 0,
) -> BinaryVector:
    """Bind a role to an evidence-backed WordNet synset identity.

    Lexical synonyms resolving to the same synset share a concept vector;
    distinct senses remain distinct. The function does not perform WSD: callers
    must supply a validated sense ID and preserve alternative senses upstream.
    """
    if not isinstance(lexical_graph, WordNetLexicalGraph):
        raise TypeError("lexical_graph must be a WordNetLexicalGraph")
    sense = lexical_graph.senses.get(sense_id)
    if sense is None:
        raise KeyError(f"unknown WordNet sense ID: {sense_id!r}")
    if sense.synset_id not in lexical_graph.synsets:
        raise ValueError("WordNet sense references a missing synset")
    return encode_lexical_sense_slot(role, sense, dimension, seed)


def encode_lexical_sense_record(
    fields: Mapping[str, LexicalSense],
    dimension: int = 8192,
    seed: int = 0,
) -> BinaryVector:
    """Bundle resolved sense records without retaining a full WordNet graph."""
    if not fields:
        raise ValueError("sense record must contain at least one field")
    slots = [
        encode_lexical_sense_slot(role, sense, dimension, seed)
        for role, sense in sorted(fields.items())
    ]
    return bundle(slots, tie_seed=seed)


def encode_sense_record(
    fields: Mapping[str, str],
    lexical_graph: WordNetLexicalGraph,
    dimension: int = 8192,
    seed: int = 0,
) -> BinaryVector:
    """Bundle role/sense associations after explicit contextual WSD selection."""
    if not fields:
        raise ValueError("sense record must contain at least one field")
    slots = [
        encode_sense_slot(role, sense_id, lexical_graph, dimension, seed)
        for role, sense_id in sorted(fields.items())
    ]
    return bundle(slots, tie_seed=seed)


class SQLiteAssociativeMemory:
    """Disk-backed associative memory with bounded batch retrieval.

    Vectors are stored as fixed-width little-endian BLOBs. Query scans rows in
    bounded batches and retains only top_k matches in Python memory. This is a
    simple exact Hamming baseline, not an approximate-nearest-neighbour index.
    """

    schema = "WISE.SQLiteAssociativeMemory.v1"

    def __init__(self, path: str, dimension: int, batch_size: int = 256):
        if dimension < 1:
            raise ValueError("dimension must be positive")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.dimension = dimension
        self.batch_size = batch_size
        self._connection = sqlite3.connect(path)
        self._connection.execute(
            "CREATE TABLE IF NOT EXISTS memory_meta ("
            "singleton INTEGER PRIMARY KEY CHECK(singleton = 1), "
            "schema TEXT NOT NULL, dimension INTEGER NOT NULL)"
        )
        self._connection.execute(
            "CREATE TABLE IF NOT EXISTS memory_vectors ("
            "key TEXT PRIMARY KEY, vector BLOB NOT NULL)"
        )
        row = self._connection.execute(
            "SELECT schema, dimension FROM memory_meta WHERE singleton = 1"
        ).fetchone()
        if row is None:
            self._connection.execute(
                "INSERT INTO memory_meta(singleton, schema, dimension) "
                "VALUES(1, ?, ?)",
                (self.schema, dimension),
            )
            self._connection.commit()
        elif row != (self.schema, dimension):
            self._connection.close()
            raise ValueError(
                f"memory schema/dimension mismatch: stored={row!r}, "
                f"requested={(self.schema, dimension)!r}"
            )

    def add(self, key: str, vector: BinaryVector) -> None:
        self.add_many(((key, vector),))

    def add_many(self, items: Iterable[tuple[str, BinaryVector]]) -> None:
        """Insert/update vectors in one transaction while consuming input lazily."""
        def packed_rows():
            for key, vector in items:
                if not isinstance(key, str) or not key:
                    raise ValueError("memory key must be a non-empty string")
                if not isinstance(vector, BinaryVector) or vector.dimension != self.dimension:
                    raise ValueError("hypervector dimensions must match memory")
                packed = vector.bits.to_bytes(vector.packed_bytes, "little")
                yield key, sqlite3.Binary(packed)

        with self._connection:
            self._connection.executemany(
                "INSERT INTO memory_vectors(key, vector) VALUES(?, ?) "
                "ON CONFLICT(key) DO UPDATE SET vector=excluded.vector",
                packed_rows(),
            )

    def query(self, vector: BinaryVector, top_k: int = 5) -> tuple[MemoryMatch, ...]:
        if vector.dimension != self.dimension:
            raise ValueError("hypervector dimensions must match memory")
        if top_k < 1:
            raise ValueError("top_k must be positive")
        cursor = self._connection.execute(
            "SELECT key, vector FROM memory_vectors ORDER BY key"
        )

        def candidates():
            while True:
                rows = cursor.fetchmany(self.batch_size)
                if not rows:
                    break
                for key, packed in rows:
                    if len(packed) != (self.dimension + 7) // 8:
                        raise ValueError(
                            f"corrupt vector length for memory key {key!r}"
                        )
                    stored_bits = int.from_bytes(packed, "little")
                    score = 1.0 - (
                        (vector.bits ^ stored_bits).bit_count() / self.dimension
                    )
                    yield MemoryMatch(key, score)

        # nsmallest keeps only top_k candidates in memory and costs O(N log k),
        # rather than sorting the entire memory once per scanned record.
        return tuple(heapq.nsmallest(
            top_k, candidates(), key=lambda item: (-item.score, item.key)
        ))

    def remove(self, key: str) -> bool:
        with self._connection:
            cursor = self._connection.execute(
                "DELETE FROM memory_vectors WHERE key = ?", (key,)
            )
        return cursor.rowcount > 0

    def __len__(self) -> int:
        row = self._connection.execute(
            "SELECT COUNT(*) FROM memory_vectors"
        ).fetchone()
        return int(row[0])

    def close(self) -> None:
        self._connection.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
