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
- AssociativeMemory provides an in-memory top-k nearest-neighbour baseline.
- SQLiteAssociativeMemory stores packed vectors as disk BLOBs, supports streamed batched inserts in one transaction, and scans rows in bounded batches. `heapq.nsmallest` retains only top-k results in O(N log k) selection work. It remains an exact Hamming scan, not an approximate index.
- encode_slot binds a role vector to a value vector.
- encode_record bundles role/value associations.
- encode_sense_slot resolves a supplied WordNet sense ID to its synset identity; synonyms in the same synset share a concept vector, while distinct senses remain distinct.
- encode_lexical_sense_slot and encode_lexical_sense_record accept already-resolved LexicalSense records, avoiding a requirement to keep the complete WordNet graph resident during encoding. They do not perform word-sense disambiguation.

## Boundaries

This module does not learn natural-language meanings, prove facts, resolve ambiguity, or establish general intelligence. Deterministic pseudorandom vectors are not semantic embeddings. WordNet grounding adds shared identity only after an upstream WSD component selects a sense; it does not create graded semantic similarity or resolve ambiguity by itself. Hamming-nearest retrieval can return false matches, and bundling introduces interference. The Python-integer representation is a prototype, not a claim of optimal ARM64 speed or whole-device memory use.

No vector-symbolic representation may overwrite source evidence or become an accepted fact without independent validation. Keep the explicit meaning graph and provenance as the authoritative representation.

## Required experiments before promotion

1. Collision and retrieval curves over increasing vocabulary sizes and dimensions.
2. Role/value decoding under increasing bundle width and distractor counts.
3. Noise, missing-field and contradictory-memory tests.
4. Compare SQLite scan latency and memory as the store grows; test corruption detection, interrupted writes and concurrent readers.
5. Compare exact dictionaries, sparse binary vectors, inverted indexes, SQLite/graph retrieval and compact learned embeddings.
6. Measure WordNet sense grounding on ambiguous lemmas, synonym substitution and polysemy; compare raw surface-key encoding against resolved-synset encoding.
6. Storage, resident memory, latency and energy measurements on the target ARM64 device.
7. Held-out compositional tasks with randomized symbols and independently generated controls.
8. Ablations for dimension, bundle width, tie-breaking, seed and cache policy.

## Reproduction and benchmark

Run unit tests:

    python -m pytest -q tests/test_vector_symbolic_memory_v1.py tests/test_vector_symbolic_memory_benchmark_v1.py

Run a retrieval/collision characterization:

    python -m benchmarks.evaluate_vector_symbolic_memory_v1 --records 2000 --dimension 2048 --queries 50 --noise-fraction 0.05

The benchmark reports sampled exact-collision rate, exact/noisy top-1 retrieval recall, in-memory versus SQLite query latency, batched insertion time, packed payload bytes and SQLite file size. It also includes direct dictionary lookup as an exact-key baseline. Results are workload-specific; sampled collision rates are estimates, and no downstream reasoning gain is implied.

The unit tests establish operation invariants only. The benchmark characterizes retrieval behavior, not semantic understanding or general reasoning.

