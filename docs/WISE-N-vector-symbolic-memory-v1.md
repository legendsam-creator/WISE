# WISE Vector-Symbolic Memory v1 — research prototype

**Status:** isolated implementation prototype; not yet an accepted cognitive capability.

## Hypothesis

Packed binary hypervectors may provide a compact associative representation for concept keys and simple role/value bindings. This could complement (not replace) WISE's explicit graph and evidence stores. The experiment asks whether approximate retrieval and compositional binding are useful under strict RAM budgets.

## Implementation

Module: wise_n/vector_symbolic_memory_v1.py

- BinaryVector stores a fixed-width vector as a Python integer.
- random_vector uses deterministic BLAKE2b expansion; it does not require NumPy or Torch.
- bind uses XOR and is self-inverse.
- permute performs circular bit-position rotation.
- bundle performs bitwise majority with deterministic tie-breaking for even bundle sizes.
- similarity uses normalized Hamming similarity.
- AssociativeMemory provides a simple top-k nearest-neighbour baseline.
- encode_slot binds a role vector to a value vector.
- encode_record bundles role/value associations.

## Boundaries

This module does not learn natural-language meanings, prove facts, resolve ambiguity, or establish general intelligence. Deterministic pseudorandom vectors are not semantic embeddings. Hamming-nearest retrieval can return false matches, and bundling introduces interference. The Python-integer representation is a prototype, not a claim of optimal ARM64 speed or whole-device memory use.

No vector-symbolic representation may overwrite source evidence or become an accepted fact without independent validation. Keep the explicit meaning graph and provenance as the authoritative representation.

## Required experiments before promotion

1. Collision and retrieval curves over increasing vocabulary sizes and dimensions.
2. Role/value decoding under increasing bundle width and distractor counts.
3. Noise, missing-field and contradictory-memory tests.
4. Comparison with exact dictionaries, sparse binary vectors, inverted indexes, SQLite/graph retrieval and compact learned embeddings.
5. Storage, resident memory, latency and energy measurements on the target ARM64 device.
6. Held-out compositional tasks with randomized symbols and independently generated controls.
7. Ablations for dimension, bundle width, tie-breaking, seed and cache policy.

## Reproduction

Run:

    python -m pytest -q tests/test_vector_symbolic_memory_v1.py

The unit tests establish operation invariants only. They are not a retrieval benchmark and do not establish downstream reasoning gains.
