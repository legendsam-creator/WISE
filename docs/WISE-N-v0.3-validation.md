# WISE-N v0.3 — validation record

Date: 2026-12-29

## Scope

This experiment tests systematic recombination of a small set of learned primitive lexical meanings, plus runtime acquisition of new *named compound concepts* from explicit controlled-English definitions. It does not test broad natural-language understanding or frontier-level general intelligence.

## Architecture under test

- A trained softmax lexical grounder maps individual words to 16 fixed primitive classes plus `OTHER`.
- The learned model receives individual token-to-meaning examples only; it sees no full query or relation-composition examples.
- A hand-written compositional grammar converts grounded tokens into typed TaskIR.
- A runtime concept library stores new concept definitions as nested typed relation expressions.
- The evaluator is checked against an independently implemented recursive reference evaluator.

The learned grounder has 17,425 parameters and 69,700 raw parameter bytes in float32. This is not the total runtime footprint.

## Multi-seed results

Each seed uses 240 complete query signatures (1–2 constraints) for the exact-composition memorizer baseline, then evaluates WISE-N on 1,200 held-out 3–4-constraint queries. The grounder itself sees zero complete queries.

| Seed | Held-out queries | Exact TaskIR | Correct answers | Independently verified | Runtime-defined concept trials | Concept accuracy | Peak process RSS |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 1,200 | 1,200 | 1,200 | 1,200 | 600 | 100% | 161.02 MiB |
| 1,337 | 1,200 | 1,200 | 1,200 | 1,200 | 600 | 100% | 161.14 MiB |
| 20,261,229 | 1,200 | 1,200 | 1,200 | 1,200 | 600 | 100% | 160.77 MiB |
| **Total** | **3,600** | **3,600** | **3,600** | **3,600** | **1,800** | **100%** | — |

The runtime concept test defines four names not present in the model's primitive vocabulary:

1. `flarn`: an azure boulder connected to a crimson oak.
2. `zindle`: a metallic keeper guarded by a flarn.
3. `vext`: a jade gadget neighboring a zindle.
4. `klynn`: a cobalt beacon above a vext.

The system then answers `count klynns` in independently generated worlds without retraining the grounder. All 1,800 results matched the independent evaluator.

## Resource measurement

Tests and benchmark were run on a hosted x86-64 Linux environment with `ulimit -v 2097152`, limiting each process to 2 GiB of virtual address space. Peak resident set size was approximately 161 MiB. This is **not** a whole-device physical-memory cap, not a Raspberry Pi measurement, and not evidence that the system is frontier-class.

GitHub Actions run 1 also completed successfully. Its pipeline installs dependencies, runs the tests under the same per-process virtual-address-space limit, runs the 1,200-query benchmark, and uploads a JSON report artifact.

## Baselines and interpretation

- An exact-composition memorizer trained on 1–2-constraint signatures accepted 0% of the deliberately deeper 3–4-constraint test cases.
- A flat single-intent baseline accepted 0% of the multi-constraint test cases.
- These baselines are deliberately limited and are not a substitute for a fair matched BitNet or small-language-model comparison.
- The independent symbolic evaluator agrees with WISE-N on the generated tasks; this verifies semantic execution, but does not establish that the learned controller is better than a hand-built parser or lookup table.

## Limitations / next falsification tests

1. The grammar is controlled English, not unrestricted language.
2. The grounder learns known primitive aliases; it has not demonstrated robust learning of unseen primitive meanings or arbitrary synonyms.
3. The composition operators and definition grammar are engineered, not learned.
4. The synthetic world and generated queries are narrow. New datasets must test language ambiguity, paraphrase shift, compositional depth, adversarial token collisions and OOD concepts.
5. No BitNet or conventional small model was run in the same process on the same device. That matched comparison is still outstanding.
6. No physical Raspberry Pi test has been run.

The result supports a limited claim: a small learned lexical component can be separated from a typed compositional engine, and that engine can apply explicitly defined new compound concepts to held-out synthetic worlds. It does not yet show that WISE can acquire general concepts from unstructured experience.
