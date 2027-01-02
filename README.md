> **Active research direction:** WISE is pursuing a hybrid cognitive architecture with parallel non-neural and neural-symbolic candidates. The durable engineering constraints, architecture, implementation sequence and acceptance gates are recorded in [the WISE Hybrid Cognitive Architecture Charter](docs/WISE-HYBRID-COGNITIVE-ARCHITECTURE-CHARTER.md). Read this charter before starting or redirecting WISE work. The 2 GiB Raspberry Pi limit applies only to final offline inference; research and training are unrestricted by that device limit.

Current architecture prototypes: [vector-symbolic memory](docs/WISE-N-vector-symbolic-memory-v1.md) and its [retrieval benchmark](benchmarks/evaluate_vector_symbolic_memory_v1.py), [bounded program induction with CEGIS](docs/WISE-N-program-induction-v1.md) and its [held-out benchmark](docs/WISE-N-program-induction-benchmark-v1.md), [adaptive reasoning controller](docs/WISE-N-adaptive-reasoning-controller-v1.md) with [persistent cost calibration](docs/WISE-N-engine-cost-model-v1.md), and [disk-backed WordNet lexical storage](docs/WISE-N-wordnet-sqlite-store-v1.md) with its [memory benchmark](docs/WISE-N-wordnet-sqlite-store-benchmark-v1.md), plus [relational rule induction](docs/WISE-N-relational-rule-induction-v1.md), which exports via `WISE.SymbolicRule.v1`, with its [held-out benchmark](benchmarks/evaluate_relational_rule_induction_v1.py). These are research components, not yet release capabilities.

# WISE-N v0.3 — compositional concept learning

**Status:** experimental research prototype. This version changes the learning target from one task label to reusable semantic primitives and supports runtime definitions of new named concepts that can be composed and queried.

## Research question

Can a compact learned lexical grounder recognise primitive concepts, then compose them into nested structures and solve combinations never observed as complete training examples? Can a user define a new concept by describing it in terms of existing concepts, and then use that new name in subsequent instructions without retraining the neural component?

## Architecture

1. **TinyLexicalGrounder** — a compact supervised softmax classifier over hashed word and character features. It maps lexical forms (e.g. `azure`, `boulder`, `touching`) to canonical semantic atoms (`attr:blue`, `type:stone`, `rel:connected_to`).
2. **Compositional parser** — creates typed TaskIR trees from recognised atoms. Action parsing is anchored to the start of the instruction; each relation is paired within its own clause.
3. **Runtime concept library** — accepts definitions such as `define flarn as azure boulder connected to crimson oak`, and later definitions may refer to earlier named concepts (`define zindle as metallic keeper guarded by flarn`). Definitions are structurally expanded, so forward references and cycles are rejected.
4. **Recursive typed evaluator** — matches nodes against nested concept expressions and conjunctive relation constraints.
5. **Independent reference evaluator** — a separate recursive implementation checks the selected answers.

The grounder is trained on primitive word-to-meaning examples only. It sees **zero complete query examples**. The composition benchmark includes 240 memorized complete query signatures with 1–2 constraints, while WISE-N is tested on 3–4-constraint combinations. A second test defines entirely new concept names at runtime, composes them to depth three, and queries them in randomized worlds.

### What is and is not learned

The neural component learns lexical grounding of known primitive words. The parser and typed composition operators are engineered. New compound concepts are acquired from explicit definitions and stored as nested expressions; the system does not yet autonomously invent definitions, discover new primitive meanings, or learn an unrestricted semantic grammar. This is evidence of systematic recombination, not general intelligence.

## Install and run

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python -m benchmarks.compositional_benchmark --train-compositions 240 --test 1200 --output results/compositional_report.json
```

Train and save the primitive grounder:

```bash
python -m wise_n.train --output artifacts/wise_primitive_grounder.npz
```

## Benchmark design

- Primitive meanings: 16 classes across attributes, entity types and relations, plus `OTHER`.
- Grounder training: individual lexical aliases only; no complete queries or nested compositions.
- Memorizer baseline: 240 complete query signatures with at most two constraints.
- Main test: 1,200 independently generated queries with 3–4 constraints, randomized worlds and multiple surface forms.
- Runtime concept test: four newly named concepts composed to depth three, then queried across randomized worlds. The names do not appear in the primitive training vocabulary.
- Correctness: exact TaskIR comparison, exact answers and independent reference evaluation.
- Metrics: parse success, exact TaskIR rate, answer accuracy, verification rate, latency, parameter count and hosted-process RSS.

## Limitations and next research gates

- Controlled English grammar, not unrestricted natural-language understanding.
- The learned component grounds words from a fixed primitive ontology; unseen primitive meanings are not learned yet.
- Composition and the definition parser are symbolic; the system does not yet learn new operators or infer definitions from arbitrary prose.
- Synthetic relational-world accuracy is not equivalent to natural-language reasoning benchmarks.
- Hosted x86-64 measurements are not a physical Raspberry Pi measurement. The CI benchmark uses `ulimit -v 2097152`, a 2 GiB per-process virtual-address-space cap, and records peak RSS. This is not a whole-device physical-RAM cap and does not prove Raspberry Pi deployment.
- BitNet and conventional small language model baselines are not run in this CI job; they need reproducible pinned checkpoints and matched runtime configurations.

## CI

`.github/workflows/wise-n-v03.yml` runs tests and the compositional/concept-acquisition benchmark on GitHub Actions for pushes, pull requests and manual dispatch.


---

# WISE-N v0.4 — example-driven concept induction

v0.4 adds a different learning path: instead of being given a verbal definition, WISE receives labeled positive and negative examples of entities in small relational worlds. It searches for the smallest consistent conjunction of typed predicates (root type, root attribute and one-hop relation predicates), learns separate concepts, and composes them without seeing examples of the combined concept.

**Important distinction:** this is transparent symbolic program induction over a fixed feature vocabulary. The learner is not yet an unrestricted neural concept learner and does not discover arbitrary primitive meanings from raw language.

## v0.4 architecture

- wise_n/induction.py — executable literals, exact conjunctive concept induction and a concept library that composes independently learned concepts.
- wise_n/induction_data.py — labeled graph-example generation, including near-miss negatives and shifted test environments.
- tests/test_induction.py — induction, concept composition, transfer, contradictory-label and independent-reference tests.
- benchmarks/induction_benchmark.py — three-seed held-out compositional-transfer benchmark.
- .github/workflows/wise-n-v04.yml — GitHub Actions validation and artifact upload.

## Reproduce v0.4

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python -m benchmarks.induction_benchmark
```

GitHub Actions enforces a 2 GiB per-process virtual-address-space limit for these runs. Hosted-runner RSS is reported separately; this is not a physical Raspberry Pi whole-device memory test.

## v0.4 validation

The initial GitHub Actions run completed successfully. Across three seeds, the system:
- learned two concepts separately from 240 labeled examples per seed;
- composed them into a third concept with zero examples of that combined concept;
- classified 600 shifted-environment examples correctly;
- recovered the generator's exact conjunctive rule in all three seeds;
- used approximately 35.76 MiB peak process RSS on the hosted x86-64 runner.

These are controlled synthetic results. The test environment changes identifiers, distractor count and distractor-edge distribution, but keeps the same primitive type/attribute/relation vocabulary. The result is not evidence of unrestricted concept learning or frontier-level intelligence.

See the v0.4 design and evaluation protocol at docs/WISE-N-v0.4-design-and-evaluation.md and the v0.4 results at docs/WISE-N-v0.4-results.md.

## Next falsification gates

Noisy labels; naturally distributed examples; disjunction and negation; held-out primitive relations; recursive/multi-hop induction; natural-language descriptions; strong rule-learning and compact neural baselines; and physical Raspberry Pi testing.


---

# WISE-N v0.5 — robust induction with noisy and incomplete evidence

v0.5 adds a separate learner while preserving the exact v0.4 path. It distinguishes a known-false relation from unobserved relation evidence, ignores missing labels during supervised fitting, uses balanced-accuracy scoring for noisy labels, and abstains when a required predicate cannot be evaluated.

A greedy Gini decision-tree baseline with true/false/unknown branches is trained on the same examples and the same primitive feature vocabulary.

## v0.5 validation

GitHub Actions run 52596657223 completed successfully. The full suite passed (26 tests), and the benchmark report was uploaded as the artifact named wise-n-v05-robust-induction-report.

Across three seeds at each of 1%, 5%, and 10% requested label-noise rates:
- WISE recovered the exact hidden conjunction in all 9 runs.
- WISE and the decision-tree baseline both achieved 100% balanced accuracy on complete held-out shifted environments.
- On partially observed shifted environments, WISE had 76.46% coverage and 100% selective accuracy: it abstained where evidence was missing and made no incorrect predictions among the cases it answered.
- The decision tree had 100% coverage and 88.40% average balanced accuracy on those same partial tests. It answered more cases, but made some errors.
- Peak process RSS was 38.36 MiB on the hosted x86-64 runner.

This is a coverage-versus-error trade-off, not evidence that WISE outperforms the decision-tree baseline overall. The evaluation remains synthetic and uses a fixed primitive ontology. CI's 2 GiB setting is a per-process virtual-address-space limit, not a physical Raspberry Pi memory test.

See docs/WISE-N-v0.5-design-and-evaluation.md and docs/WISE-N-v0.5-results.md. Reproduce with:

python -m pytest -q
python -m benchmarks.robust_induction_benchmark


---


# WISE-N v0.6 — bounded relational logic and zero-shot composition

v0.6 adds typed multi-hop path induction (up to three hops), positive and negated path predicates, and explicit AND/OR/NOT composition of independently learned concepts. The evaluation composes three learned components as (alpha OR beta) AND NOT blocker. No labeled examples of that final expression are supplied.

## v0.6 validation

GitHub Actions run 52599712388 completed successfully. The full repository test suite passed (33 tests) under a 2 GiB per-process virtual-address-space limit.

Across five independent seeds:
- WISE learned alpha (three hops), beta (two hops), and blocker (two hops) independently from 432 labeled examples per seed.
- All three exact component rules were recovered in all five seeds.
- The final Boolean expression received zero combined-concept training examples.
- WISE classified all 2,560 held-out composition cases correctly (100% accuracy and balanced accuracy).
- The matched path-feature decision-tree baseline also achieved 100% accuracy. This indicates parity in this controlled benchmark, not superiority.
- Mean time to induce all three components was about 8.10 ms per seed.
- Peak process RSS was 38.43 MiB on the hosted x86-64 runner.

Important limitation: the final Boolean combination was unseen, but its constituent typed paths were individually represented in training examples. This is compositional generalisation over known primitives, not discovery of wholly unseen relation meanings or unseen path definitions. The data is synthetic and uses a fixed ontology. CI's 2 GiB limit is per-process virtual address space, not a physical Raspberry Pi whole-device memory test.

See docs/WISE-N-v0.6-design-and-evaluation.md and docs/WISE-N-v0.6-results.md. Reproduce with:
python -m pytest -q
python -m benchmarks.relational_logic_v06_benchmark


---

# WISE-N v0.7 — structural primitive discovery

v0.7 adds a bounded symbolic primitive-inventory stage. It identifies opaque symbols by their structural roles in graph data (node type, node attribute, or edge relation), remaps those symbols to randomized opaque identifiers, and tests whether the existing symbolic path inducer still learns the component rules.

**No neural model was added.** This stage adds no trainable parameters, pretrained checkpoint, embedding model, tokenizer model, or external LLM. The implementation uses finite vocabularies, deterministic remapping, bounded path search and symbolic induction.

The benchmark uses five seeds, three separately labeled concepts per seed, and held-out graphs with fresh identifiers and distractor layouts. The report measures accuracy, balanced accuracy, induction time, inventory size and process RSS.

Important boundary: this is structural role discovery and robustness to opaque labels, not natural-language meaning discovery. It does not infer synonyms or learn semantic equivalence between unrelated symbols. See docs/WISE-N-v0.7-design-and-evaluation.md and docs/WISE-N-v0.7-results.md.


---

# WISE-N v0.8 — bounded behavioral relation-equivalence

v0.8 adds a compact symbolic discovery layer that compares opaque relation labels by their observed root-relative typed contexts and their occurrence rates in positive and negative examples. It masks missing relation evidence, skips missing labels, applies conservative complete-link grouping, and canonicalizes the relations only when the evidence passes bounded similarity and prevalence checks.

**v0.8 validation:** GitHub Actions run [52606023076](https://github.com/legendsam-creator/WISE/actions/runs/52606023076) passed the full suite (48 tests) and the five-seed benchmark under a 2 GiB per-process virtual-address-space cap.

Across five seeds and 640 held-out synthetic examples:
- All three expected relation aliases were recovered in all five seeds.
- Alias-pair precision and recall were both 100%, with no decoy merges.
- The downstream bounded path inducer achieved 100% held-out accuracy after canonicalization.
- Mean equivalence discovery took 1.382 ms; mean downstream induction took 2.737 ms.
- Peak hosted-process RSS was 35.98 MiB.

**Important boundary:** this is observational equivalence over sampled synthetic typed contexts, not unrestricted synonym learning or natural-language understanding. The benchmark uses three aliases of a single fixture relation, a same-context decoy, 8% unknown evidence, 4% label noise, and 4% missing labels. It does not establish general intelligence or physical Raspberry Pi readiness. No neural model or trainable neural parameters were added.

See docs/WISE-N-v0.8-design-and-evaluation.md and docs/WISE-N-v0.8-results.md.


---

# WISE-N v0.9 — symbolic language-to-TaskIR grounding

v0.9 adds a separate symbolic interpretation route. It maps observed one-word aliases to the existing primitive ontology, composes them through the controlled-English query grammar, and emits the existing `WISE.ConceptQuery.v1` TaskIR. Conflicting aliases, unsupported content words, insufficiently supported tokens, and unconsumed semantic tokens are rejected rather than guessed.

**Non-neural execution route:** v0.9 uses a finite exact lexicon and a bounded parser. It has zero trainable numeric parameters and does not import NumPy or load the legacy TinyLexicalGrounder. The older v0.3 learned path remains available separately.

The evaluation uses lexical examples only for training (zero complete queries), then tests 1,200 generated 3–4-constraint instructions. It compares against a narrow exact-query memorizer that sees 1–2-constraint examples. This is a controlled-English compositional test, not unrestricted natural-language understanding.

See docs/WISE-N-v0.9-design-and-evaluation.md and docs/WISE-N-v0.9-results.md.


## v0.9 validation

GitHub Actions run [52607926707](https://github.com/legendsam-creator/WISE/actions/runs/52607926707) passed the full repository suite (60 tests) and the symbolic language-grounding benchmark under a 2 GiB per-process virtual-address-space cap.

Across 1,200 held-out generated instructions containing 3–4 relational constraints:
- Exact TaskIR: 1,200/1,200.
- Correct answers and independent verification: 1,200/1,200.
- Mean parser latency: 0.0753 ms; P95: 0.0926 ms.
- Peak hosted-process RSS: 102.73 MiB.
- Zero trainable numeric parameters; NumPy was not imported by this route.
- All three unsupported/malformed request controls were refused.

The lexicon was trained on 122 individual word-to-primitive examples and saw zero complete queries. This is supervised exact lexical association plus controlled-English composition, not unrestricted natural-language understanding. The fixed ontology, grammar and templates remain assumptions of the experiment. See docs/WISE-N-v0.9-results.md.


---

# WISE-N v1.0 — contextual vocabulary learning

v1.0 adds an incremental, open-label lexical learner that accepts new word-to-concept examples, stores multiple senses for ambiguous words, and uses sparse surrounding-context evidence to resolve them. The new route is separate from v0.9 and does not import the fixed v0.9 primitive inventory.

The semantic parser is broader than the exact v0.9 lexicon: it accepts human-written paraphrases, newly taught aliases, and simple queries without relation constraints. It still uses a bounded shallow action/entity/relation grammar; this is not unrestricted language understanding.

The v1.0 gate checks two context-specific senses of bank, new terms taught from a few examples, eight human-authored English instructions, independent evaluator verification, and refusal when evidence is insufficient. The prompts are authored evaluation items, not an independently collected language corpus.

See docs/WISE-N-v1.0-design-and-evaluation.md and docs/WISE-N-v1.0-results.md. No pretrained model, embeddings, external LLM, NumPy, or trainable neural weights are used by this research route. It stores discrete word and context frequency counts.


---

# WISE-N v1.2 — unified semantic architecture (initial integration)

The v1.2 research branch introduces a common WISE.SemanticFrame.v1 envelope and a single UnifiedWISE interpretation/execution interface for the existing lexical and symbolic routes.

- TinyLexicalGrounder v0.3, SymbolicGrounder v0.9 and ContextualLexicon v1.0 are exposed through adapters that preserve evidence and provenance.
- SparseLabelMemory v1.1 is exposed as an utterance/slot classification route. Classification is not promoted to an executable command.
- The existing WISE.ConceptQuery.v1 remains the executable query payload.
- WorldTaskExecutor accepts only validated concept-query frames and compares results with the independent reference evaluator.
- Integration tests exercise varied human-written instructions through the shared interface.

This is an initial integration milestone, not unrestricted natural-language understanding. The v1.1 MASSIVE benchmark remains a separate measured release gate. See docs/WISE-N-unified-architecture-v1.2.md and docs/WISE-N-research-roadmap.md for architecture, boundaries and subsequent research goals.


---

# WISE-N v1.3 — end-to-end bounded agent integration

v1.3 connects contextual instruction interpretation, the versioned semantic frame, persistent verified memory, cost-ordered symbolic planning, read-only execution and an independent reference evaluator.

The complete integration gate passed:
- 102 repository tests under a 2 GiB per-process virtual-memory cap.
- 400 held-out instructions across 20 parallel benchmark shards.
- 397 distinct task compositions and zero complete-query training examples.
- 100% exact semantic interpretation, 100% answer agreement with the independent evaluator, and 100% verified execution.
- Maximum shard process RSS: 22.12 MiB; mean end-to-end latency: 3.27 ms.

This is compositional generalisation within a fixed vocabulary, controlled grammar and synthetic relational World. It is not unrestricted language understanding, open-domain planning or frontier-level intelligence. A physical 2 GB device test and independent human-authored evaluations remain outstanding.

See docs/WISE-N-v1.3-end-to-end.md and docs/WISE-N-v1.3-results.md.


---

# WISE-N v1.4 — unfamiliar concept learning and validated operator discovery

v1.4 adds three research components:

- Boolean semantic frames with explicit AND / OR / NOT groups, bounded planning, stale-plan rejection and independent reference evaluation.
- Example-driven relational concept induction using unfamiliar graph vocabularies, with separate training, validation and held-out splits.
- Candidate reasoning-operator discovery from demonstrations and counterexamples. Candidate operators are non-executable until a separate validation certificate passes.

The release gate adds a 400-case, two-domain synthetic compositional benchmark and an independent CLINC150 evaluation. The CLINC150 evaluation withholds the complete `auto_and_commute` and `travel` domains from training and measures both held-out-domain rejection and out-of-scope rejection.

**Important:** CLINC150 measures intent-level classification, not full semantic parsing or task execution. The concept and operator tests are graph-based program-induction experiments using labeled examples, not unsupervised concept discovery. Final performance claims remain pending the full v1.4 Actions report.

See the [v1.4 design](docs/WISE-N-v1.4-generalisation.md) and [inspected results](docs/WISE-N-v1.4-results.md). The v1.4 research branch is [research/v1.4-generalisation-and-logic](https://github.com/legendsam-creator/WISE/tree/research/v1.4-generalisation-and-logic).

## WISE-N v1.5 — linguistic structure and unfamiliar-domain transfer

The v1.5 research branch adds morphology-aware lexical grounding, evidence-labelled lexical relations, a grammar-construction inventory, and a lexical-semantic bridge to the core Open English WordNet 2026 release. The external audits separately measure suffixal morphology, learner-grammar construction coverage, and real WordNet source fidelity/graph integrity. None is a full natural-language understanding benchmark.

The WordNet audit verifies the pinned 2026 XML asset by SHA-256 and does not commit the database. Sense ambiguity is preserved; gloss-overlap ranking is not treated as validated disambiguation. See [the v1.5 linguistic design and evaluation protocol](docs/WISE-N-v1.5-linguistic-analysis.md).

## WISE-N v1.6 research direction — open-domain English

The next research stage is specified in [the v1.6 open-English research plan](docs/WISE-N-v1.6-open-english-research-plan.md). It separates open-domain meaning analysis, contextual word-sense selection, real parsing and evidence-backed etymology. These are planned capabilities, not current validated features. The plan preserves WISE's non-neural default and requires independent evaluation, provenance and abstention before execution.

## WISE-N v1.6-B — SemCor word-sense-selection prototype

The `development` branch now contains an initial non-neural contextual WSD prototype. It compares most-frequent-sense, WordNet gloss overlap and sparse contextual Naive Bayes using document-held-out SemCor annotations aligned to Open English WordNet 2026. Confidence thresholds are selected on the development split, not the held-out test split. The CI job uploads aggregate metrics only; the corpus text is not committed or distributed by WISE. See [the v1.6-B evaluation protocol](docs/WISE-N-v1.6-semcor-wsd.md). This stage does not establish universal or human-level word-sense selection.


---

# WISE-N v1.8 — example-driven semantic connection learning

The experimental v1.8 branch adds a separate learner for reusable
subject–relation–object patterns and validated two-edge composition. WordNet
is optional upstream evidence rather than the learning engine. The subsystem
requires grounded category profiles and labeled examples; it does not yet
parse arbitrary English or claim open-domain understanding.

See [the v1.8 design and limitations](docs/WISE-N-v1.8-connection-learning.md).


## v1.8 linguistic-to-connection integration (experimental)

The separate linguistic adapter aligns annotated entity mentions with WISE's
English sentence analysis, grounds concepts using train-fitted entity-type
evidence plus WISE POS/morphology evidence, and optionally adds unambiguous
Open English WordNet taxonomy evidence. It generates relation examples and
bounded two-edge composition examples with document IDs, evidence provenance,
and contrastive negatives.

The first natural-text benchmark uses the document-separated SciER scientific
entity/relation corpus. It uses gold mention spans to isolate connection
learning; it does **not** measure end-to-end named-entity recognition. The
SciER out-of-distribution split evaluates new paper documents and unseen
entity combinations, but uses the same nine relation labels as training.
The benchmark does not establish broad open-domain English understanding.

See [the v1.8 linguistic connection integration design](docs/WISE-N-v1.8-linguistic-connection-integration.md).


---

# WISE-N — meaning-centred understanding roadmap

The next research programme moves from lexical and relation recognition toward explicit, evidence-carrying interpretations of complete utterances. Its stages cover a shared utterance-meaning graph, predicate/participant grounding, compositional semantics, discourse, evidence-carrying reasoning and independent generalisation.

The first non-executable meaning-graph contract, WISE.UtteranceMeaning.v1, is under research on the utterance-meaning branch. It preserves entity mentions, predicates, event frames, participant roles, scope operators, discourse links, alternative readings and unresolved spans. It does not parse text or claim broad language understanding by itself.

- Roadmap: docs/WISE-N-research-roadmap.md
- Representation contract: docs/WISE-N-utterance-meaning-v1.md
- Syntax-to-meaning adapter: docs/WISE-N-utterance-meaning-adapter-v1.md (research/utterance-meaning-adapter-v1)
- Wiki-ready roadmap page: wiki/Research-Roadmap.md

The repository copy is prepared for the GitHub Wiki, but the connected GitHub tools used for this change do not expose Wiki-page editing. The Wiki itself must be updated separately from the supplied page.
