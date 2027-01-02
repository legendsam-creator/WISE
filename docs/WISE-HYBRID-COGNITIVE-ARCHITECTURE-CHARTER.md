# WISE Hybrid Cognitive Architecture — Engineering Charter

**Status:** Active research direction  
**Target branch:** research/hybrid-cognitive-architecture  
**Baseline:** research/grammar-chart-parser-v1 and existing WISE-N research lines  
**Deployment constraint:** final offline inference must operate on a device with 2 GiB installed RAM (Raspberry Pi-class).  
**Development/training constraint:** no 2 GiB restriction. Use available CPU, GPU, TPU, storage and cloud resources where justified.  
**External inference dependency:** none required at final runtime. Larger teacher models may be used optionally during development, with outputs independently validated.

## 1. Mission

Develop WISE as a general-purpose cognitive system that can acquire and organize knowledge, understand language, construct explicit representations, reason over multiple steps, plan, learn reusable procedures, evaluate conclusions and improve from experience. Frontier-level intelligence is an ambitious research objective, not an established capability or promised outcome.

The engineering objective is **more useful reasoning capability per resident byte and per unit of computation**, not simply a larger parameter count.

## 2. Non-negotiable invariants

1. The 2 GiB limit applies to the complete final deployed device/runtime, not research, training, dataset preparation, teacher models or experimentation.
2. The final system must work offline and must not require cloud inference or a third-party LLM.
3. Preserve existing WISE subsystems and research artifacts unless controlled evidence justifies replacement.
4. Keep experimental hypotheses separate from accepted/release functionality.
5. Every promoted capability requires reproducible tests, held-out evaluation, independent verification where applicable, and explicit limitations.
6. Never equate synthetic benchmark success, intent classification, or recombination over a fixed ontology with unrestricted understanding or general intelligence.
7. Keep competing approaches alive long enough to compare them fairly; do not commit prematurely to neural-only or symbolic-only architecture.
8. Preserve ambiguity and provenance. Candidate interpretations are not supported answers until independently validated.
9. Do not use Local Bridge MCP for WISE implementation unless the user explicitly changes this instruction.
10. Do not merge research branches into the primary branch merely because tests pass; review scientific validity, regressions, interfaces, resource use and evidence.

## 3. Three architecture candidates

### A — Hybrid Cognitive WISE (preferred working hypothesis)

Compact neural perception and contextual language components; morphology, lexical semantics, grammar and syntax; a unified evidence-carrying meaning representation; symbolic/probabilistic deduction and constraint solving; concept induction and program synthesis; causal models, planning and search; vector-symbolic associative representations where useful; externalized long-term knowledge and episodic memory; adaptive computation and independent verification.

### B — Non-neural Cognitive WISE

Grammar induction, lexical/semantic analysis, vector-symbolic or hyperdimensional computing, inductive logic programming, rule learning, knowledge graphs, constraint solving, theorem proving, program synthesis, planning and cognitive memory. This candidate tests how much capability can be achieved without neural inference. Do not assume it matches neural language generalisation.

### C — Neural-Symbolic WISE

Distilled compact contextual encoders and specialized models, learned semantic representations, retrieval-augmented external memory, sparse specialists or conditional computation where measurements justify them, symbolic execution and verification, calibration and abstention.

All candidates must use compatible task/meaning interfaces and the same evaluation suite wherever possible.

## 4. Shared cognitive architecture

1. **Perception:** tokenize, normalize, detect morphology, entities, predicates, events, quantities and discourse cues.
2. **Language analysis:** preserve competing lexical senses and syntactic parses; distinguish grammatical evidence from semantic-role hypotheses.
3. **Meaning representation:** reuse and extend the existing WISE.UtteranceMeaning.v1 contract (and preserve compatibility with WISE.SemanticFrame.v1) as the evidence-carrying graph/frame containing source offsets, entities, events, participant candidates, relations, scope, negation, modality, time, discourse links, uncertainty and alternative readings. Do not create a competing meaning schema without an explicit migration decision.
4. **Knowledge and memory:** retrieve relevant lexical, factual, episodic and procedural knowledge from versioned external stores.
5. **Reasoning engines:** dispatch to logical deduction, probabilistic inference, graph traversal, induction, causal analysis, constraint solving, program synthesis or search.
6. **Planning/controller:** decompose tasks, select engines, allocate time/memory/compute budgets, request missing evidence and decide when to stop.
7. **Execution boundary:** execute only typed, validated and authorized plans; analysis candidates must not silently become executable actions.
8. **Independent verification:** use separate evaluators, proofs, counterexamples, invariants, source checks or execution tests appropriate to the task.
9. **Learning:** retain only evidence-backed updates; maintain provenance, versioning, rollback and regression tests.

The representation must preserve source offsets and provenance from input through final answer. Distinguish observations, learned associations, hypotheses, deductions and verified conclusions.

## 5. Memory and 2 GiB deployment design

Do not load the complete knowledge base or every specialist into RAM.

- **Working memory (RAM):** current task, active graph, bounded search frontier, active model and temporary state.
- **Associative/index memory:** compact indexes, hot concept cache and vector-symbolic keys. Where a WSD component has independently resolved a lexical sense, encode the WordNet synset identity rather than the raw surface word; this shares identity across synonyms but does not itself resolve ambiguity or create semantic similarity.
- **Long-term memory (disk):** lexical resources, knowledge graph, episodes, procedures, document indexes, evidence records and model files.
- **Cold research artifacts:** datasets, checkpoints and full training traces remain outside the deployed working set.

Investigate memory mapping, demand paging, compressed graph adjacency, inverted indexes, sparse structures, quantized models, structured pruning, low-rank adapters, distillation, cache policies, prefetching and incremental indexing. Measure I/O costs; disk is not equivalent to RAM.

The 2 GiB budget must include OS/background services, WISE process memory, active model weights, caches, temporary tensors, allocator overhead and safety reserve. Report peak physical RSS/PSS and whole-device memory pressure on actual ARM64 hardware. A process virtual-address-space limit on hosted x86-64 CI is not a Raspberry Pi test.

## 6. Parallel research programmes

- **Language:** morphology, WSD, syntax, semantic roles, discourse and open-domain meaning.
- **Learning:** concept induction, relation discovery, bounded relational rule induction, operator learning, active learning, continual learning and counterexample-driven refinement.
- **Non-neural program learning:** bounded expression synthesis with CEGIS and relational conjunction induction; require held-out graph/task validation and compare against simple baselines. Keep the finite DSL explicit, never execute generated source, and report candidate budgets, counterexamples and truncation.
- **Reasoning:** logic, mathematics, causal reasoning, planning, theorem proving and program synthesis.
- **Neural:** compact encoders, specialized models, distillation, quantization and calibration.
- **Memory:** knowledge graph, episodic/procedural memory, retrieval, contradiction tracking and provenance.
- **Systems:** ARM64 inference, bounded memory, storage/index design, latency, energy, observability and offline packaging.

Use GPU/TPU where appropriate for training and large-scale experimentation. CPU symbolic research and dataset pipelines should proceed independently. GPU is not a mandatory dependency for final inference.

## 7. Immediate source repair queue

These are source-inspection findings on the grammar-chart-parser / neural-SRL research branch. Reproduce them with tests before or while fixing:

1. **GrammarChartParser unary closure:** unary_close() uses a hard-coded 32-round limit. Replace it with convergence-based closure and explicit cycle protection; preserve scoring/derivation semantics and add a derivation deeper than 32 test.
2. **Repeated grammar fitting:** GrammarChartParser.fit() accumulates counters, lexicon, documents and root statistics across repeated calls. Make fit() a deterministic replacement fit, or add an explicitly named incremental-fit API. Test fit(A), fit(B) against a fresh fit(B).
3. **Neural SRL candidate/gold mismatch:** candidate generation excludes predicate-overlapping spans while role vocabulary/gold-label collection may include them. Define one shared eligibility rule and ensure every gold target is representable or explicitly counted as skipped. Do not silently discard annotation evidence.
4. **Checkpoint integrity:** PredicateConditionedSpanScorer.load_state_dict() must validate schema, role-label order, dimensions and required keys before loading weights. Reject mismatches clearly.
5. **Span pooling:** replace Python-loop span means with vectorized prefix-sum pooling; test numerical equivalence and gradients.
6. **Model selection:** training must select/save the best validation checkpoint using a declared metric, retain final-epoch metadata, support deterministic seeds and early stopping, and never use test data for selection.
7. **Evaluation scope:** gold-predicate-conditioned SRL must remain labeled conditional SRL. Add separate predicate-discovery and end-to-end metrics before claiming end-to-end SRL.

These items are not presumed to be current failures on every branch. Re-check latest source and tests before applying changes; preserve fixes already made elsewhere.

## 8. Benchmark and scientific acceptance gates

Build a common evaluation suite with independent train/development/test partitions, document/source separation, held-out constructions, unseen combinations, adversarial controls and human-authored examples. Track language interpretation, paraphrase robustness, WSD, ambiguity preservation, semantic-role/event grounding, multi-step logic and mathematics, planning under changing constraints, causal interventions/counterfactuals, concept/operator acquisition, continual-learning retention, unseen-domain generalisation, calibration, selective risk, contradiction detection, memory, latency, throughput, energy and offline reliability.

Every experiment requires a hypothesis, reproducible baseline, data provenance, seeds, ablations, negative controls, confidence intervals where appropriate, resource measurements and a retain/revise/reject decision. Compare strong symbolic, statistical, neural and hybrid baselines. Guard against benchmark leakage and synthetic task overfitting.

## 9. Implementation sequence

### Phase 0 — Preserve and baseline
Confirm branch/commit and working tree before edits. Inventory architecture, open branches, tests, CI and artifacts. Record existing results as historical evidence, not automatically current release claims. Add this charter as durable source of truth.

### Phase 1 — Correctness and contracts
Fix/retest the immediate repair queue. Define versioned meaning-graph and engine interfaces. Add property-based and metamorphic tests. Keep unsupported interpretations non-executable.

### Phase 2 — Parallel prototypes
Build vector-symbolic memory, non-neural reasoning/program-induction, relational rule induction, hybrid controller and evidence-carrying meaning graph prototypes. Compare against existing WISE routes using matched tests and held-out graph/task benchmarks.

### Phase 3 — Learning and generalisation
Add active learning, counterexample generation, teacher-assisted annotation with independent validation, distillation and continual learning. Expand natural-language and cross-domain held-out evaluations. Add causal and planning tasks.

### Phase 4 — Adaptive resource controller
Route by estimated task difficulty and evidence sufficiency. Calibrate estimates using measured operation counts, peak memory and latency in persistent aggregate statistics; never treat estimates as measurements or hard runtime limits. Bound compute, memory, search and retrieval. Prefetch likely-needed external knowledge. Verify before accepting answers or executing plans.

### Phase 5 — Physical deployment gate
Build an offline ARM64 package. Measure complete-device RAM and WISE peak memory on the actual 2 GiB target. Measure latency, energy, storage I/O, thermal throttling and long-run stability. Run core evaluations offline. Do not claim readiness from hosted CI caps alone.

## 10. Definition of done

A component is complete only when its contract, implementation, unit/property tests, independent evaluation, resource profile, provenance and limitations are documented. A release candidate must pass integration and regression tests, demonstrate measurable improvement over a relevant baseline, and fit the measured device budget. Frontier-level intelligence remains an open research claim and must not be asserted without broad, independent evidence.

## 11. Session continuity rule

At the start of every WISE work session, read this charter before proposing or implementing architecture changes. Update it when a user-approved strategic change occurs. Do not silently narrow the objective to a language-only parser, a single neural model, a fixed synthetic benchmark, or a Pi-constrained training setup.


## 12. Implementation status — 2027-01-02

A dedicated research branch, research/hybrid-cognitive-architecture, was created from research/grammar-chart-parser-v1. The following first implementation slice has been committed on that branch:

- Added this charter as the durable architectural source of truth.
- Changed GrammarChartParser.fit() to replacement-fit semantics after validating the requested split, and reset all learned grammar state before fitting.
- Replaced the parser's fixed 32-round unary closure with a worklist and per-derivation cycle protection.
- Added parser regression tests for repeated fitting and unary chains deeper than 32 with a cyclic alternative.
- Made neural SRL training reject gold argument spans that its candidate generator cannot represent, and restricted the role vocabulary to candidate-eligible spans.
- Replaced Python-loop span means with Torch prefix-sum pooling.
- Added checkpoint required-key and role-label-order validation.
- Added tests for candidate/gold consistency, vectorized pooling numerical equivalence and gradient flow, and checkpoint label-order rejection.
- Added an isolated packed-binary vector-symbolic memory prototype with deterministic hypervectors, XOR binding, permutation, majority bundling, Hamming similarity, associative retrieval and role/value record encoding. Its research note explicitly prevents treating it as semantic understanding or validated reasoning. Added a SQLite-backed variant that stores packed vectors on disk and scans them in bounded batches while retaining only top-k matches; it is an exact-scan baseline, not an ANN index.

**Validation status:** code changes are committed, but this session has not yet run the repository test suite or observed a GitHub Actions result. Do not describe these changes as tested or passing until CI or an equivalent reproducible test run confirms them. The next action is to open a draft pull request against research/grammar-chart-parser-v1, inspect CI, repair any failures, then continue the cognitive architecture prototypes. The existing WISE.UtteranceMeaning.v1 contract should be reused rather than duplicated.


## 13. Follow-on implementation — bounded program induction and adaptive routing

The first follow-on prototypes have been added without replacing existing WISE systems:

- `wise_n/program_induction_v1.py` provides a bounded enumerative DSL for safe scalar transformations. It uses immutable expression trees and a closed evaluator; it never executes generated Python. Search depth, candidate count and equivalent-signature retention are bounded. Outputs are not automatically added as constants. Type-aware signatures distinguish Python values such as `True` and `1`. This is a research baseline, not a general coding system.
- `wise_n/adaptive_reasoning_controller_v1.py` routes an already validated `WISE.SemanticFrame.v1` to a compatible registered engine using evidence sufficiency and estimated operation, memory and latency costs. It abstains on non-executable frames. It does not execute plans, does not turn `WISE.UtteranceMeaning.v1` into an executable object, and does not treat estimated budgets as hard runtime enforcement.
- The existing `wise_n/induction.py` concept inducer, `logic_query_v14.py` planner/agent, and `agent_v13.py` query planner/executor remain the authoritative existing capabilities. New prototypes must complement these rather than duplicate or silently replace them.
- Program induction and routing must be evaluated on held-out examples, counterexamples and matched baselines. Engine adapters must reuse existing semantic/task contracts and independent verification.

**Validation update:** on 2027-01-02, Kaggle CPU run v4 checked out commit `3e88c2a30dcabf666a495a667cf66e13a5f6e64e`. The focused suite passed **68 tests** and the complete repository suite passed **461 tests**. This result validates that commit only; follow-on controller commits require a fresh full-suite run before they can be marked validated.


**Validation note:** Kaggle CPU run v5 checked out the controller implementation before its final test-fixture correction. It reported **470 passed, 1 failed**; the failure was the new non-executable-classification test using an invalid status value rejected by the existing SemanticFrame contract. The fixture was corrected to the contract's `accepted` status in commit `59aa0eee0c0366090953e1515261d08f27f3d3c6`. Kaggle CPU run v6 checked out commit `59aa0eee0c0366090953e1515261d08f27f3d3c6` after the fixture correction. The focused suite passed **68 tests** and the complete repository suite passed **471 tests in 33.23 seconds**. Both exit codes were zero. This validates that commit; later commits require their own fresh validation.


## 14. Counterexample-guided program induction

The bounded scalar synthesizer now includes a CEGIS loop. A caller-supplied verifier can reject a candidate with a new input/output counterexample; WISE then constrains the next synthesis round with that example. Candidate search across rounds shares a total budget, and repeated counterexample inputs are rejected to prevent non-progress. A result is verified only relative to the supplied verifier, not a formal proof unless that verifier provides one. The CEGIS tests passed in Kaggle CPU run v10 at commit `107ec6ee62bb40fffc3a6a167e190566d4ef191f`; the full repository suite passed 488 tests.


## 15. Neural SRL checkpoint selection

The training script now tracks validation exact predicate-role-span F1 and saves a checkpoint only when the score strictly improves. Ties preserve the earlier epoch. Checkpoints are written atomically, store CPU weights plus role-label and selection metadata, and the final validation report is computed after reloading the selected best checkpoint. The reserved test partition remains excluded from training and checkpoint selection. The metric tracker has separate unit tests. The checkpoint tracker tests and complete repository suite passed in Kaggle CPU run v10 at commit `107ec6ee62bb40fffc3a6a167e190566d4ef191f`. The training script also passed Python bytecode compilation. Actual model training still depends on the licensed MASC-CONLL archive being available.


**Validation update — Kaggle CPU run v10:** checked out commit `107ec6ee62bb40fffc3a6a167e190566d4ef191f`; focused tests **73 passed in 5.84 seconds**; complete repository suite **488 passed in 33.97 seconds**; full-suite exit code zero; neural SRL training script bytecode compilation passed. This validates the code at that commit. No training was started because the licensed archive was not attached, and no physical Raspberry Pi run has occurred.


## 16. Vector-symbolic retrieval characterization

The packed-binary memory now uses bounded top-k selection via `heapq.nsmallest` and supports streamed SQLite batch insertion in one transaction. The benchmark `benchmarks/evaluate_vector_symbolic_memory_v1.py` compares in-memory Hamming retrieval, SQLite Hamming retrieval and exact-key dictionary lookup; it measures sampled exact collisions, noisy top-1 recall, latency and storage.

**Kaggle CPU run v15**, checked out commit `0b7a7ae033e7689d6f55f93eaf8082c3450f370e`:
- Focused suite: **75 passed in 4.85 seconds**.
- Complete suite: **491 passed in 33.65 seconds**.
- Training script bytecode compilation: passed.
- Benchmark: 2,000 records, 2,048-bit vectors, 5,000 sampled vector pairs and 50 exact/noisy queries.
- Sampled exact collisions: **0 / 5,000**.
- Exact top-1 recall: **100%** in memory and SQLite.
- Top-1 recall after 5% bit corruption (102 flipped bits): **100%** in memory and SQLite.
- In-memory Hamming queries: 148.3 ms exact / 149.7 ms noisy total for 50 queries.
- SQLite Hamming queries: 338.3 ms exact / 336.3 ms noisy total for 50 queries.
- Packed vector payload: 512,000 bytes; SQLite file: 655,360 bytes.

These results establish only the behavior of this synthetic retrieval workload. They do not establish semantic representation quality, reasoning accuracy, collision behavior at much larger vocabularies, or Raspberry Pi performance. Dictionary lookup is an exact-key baseline and is not directly comparable to nearest-neighbour retrieval.


## 17. Existing-engine execution adapters

The adaptive controller now dispatches three existing WISE engines through read-only adapters:
- `LogicQueryPlanner` v1.4 for `WISE.LogicQuery.v1`.
- `QueryPlanner` v1.3 for `WISE.ConceptQuery.v1`.
- `WorldTaskExecutor` for `WISE.SymbolicRule.v1`.

Each adapter consumes a validated SemanticFrame and a World, computes an answer and an independent reference result, and returns both. The controller accepts an answer only when the adapter's verification flag is true and the answer exactly equals the reference result. It measures actual adapter latency and blocks mismatches. It does not persist memory, reinterpret raw text, or automatically retry another engine after a failed verification. The registry's resource estimates are tied to the World snapshot used to build it; rebuild after world changes. The optional SQLite cost model calibrates engine/schema/complexity estimates from measured operation counts, peak memory and latency; it stores aggregate statistics only, does not retain task content, and remains advisory rather than hard runtime enforcement. Kaggle v41 validated the integrated cost-calibration and relational export implementation (110 focused tests and 526 full-suite tests passed). Kaggle v42 added a two-hop relational-rule export/execution regression; 111 focused tests and 527 full-suite tests passed. See `docs/WISE-HYBRID-VALIDATION-REPORT-v42.md`. These results validate code paths and constructed tests only; they do not establish open-domain reasoning, automatic per-engine RSS instrumentation, GPU training, or Raspberry Pi deployment.


## 19. External relational dataset evaluation infrastructure

A provenance-aware external relational-dataset evaluator now enforces separate train/test Worlds, disjoint entity IDs, split-local edges, explicit source/license metadata, boolean labels, and reports per-task learning coverage alongside aggregate metrics. It is evaluation infrastructure only; no external dataset has yet been attached or scored.
