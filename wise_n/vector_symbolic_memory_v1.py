"""Compact binary vector-symbolic primitives for isolated WISE research.

This module provides deterministic packed-bit operations and a tiny associative
memory baseline. It is not a language model, ontology, or validated reasoning
engine; downstream experiments must measure collision rates and transfer.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Iterable, Mapping


@dataclass(frozen=True)
class BinaryVector:
    """A fixed-width binary hypervector stored as one Python integer."""

    dimension: int
    bits: int

    def __post_init__(self) -> None:
        if self.dimension < 1:
            raise ValueError("dimension must be positive")
        if self.bits < 0 or self.bits >> self.dimension:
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
        return tuple(sorted(ranked, key=lambda item: (-item.score, item.key))[:top_k])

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
