# WISE-N compact symbolic core v1

**Status:** experimental integration on `research/wise-compact-symbolic-core-v1`.
This branch is separate from the morphology/context experiment. It is not
merged into `development` or `main`.

## Purpose

Build reusable reasoning ability from a compact set of typed relations and
rules rather than a neural language model or a retained training corpus.

The integrated path is:

`WISE PreparedSentence(s) → UtteranceMeaning.v1 → DocumentMeaning.v1 → supported facts → bounded rule closure → provenance-carrying conclusions`

The core reuses four independently developed components:

- `utterance_meaning_v1.py` represents entities, mentions, predicates, event
  frames, semantic relations, scope, discourse links, competing readings,
  source evidence and unresolved spans.
- `utterance_meaning_adapter_v1.py` converts WISE's existing prepared
  linguistic analysis into the meaning graph. It does not read gold relation
  labels from the source record, and grammatical roles remain distinct from
  semantic roles.
- `rules_engine.py` evaluates a small Datalog-style rule language with
  stratified negation, indexed facts, proof records and explicit resource
  budgets.
- `utterance_rulebook_v1.py` admits only policy-approved asserted/inferred
  facts, runs English relation rules, and reconstructs evidence/source
  provenance for derived conclusions.

`compact_symbolic_reasoner_v1.py` provides one entry point for these parts. Its
`analyse_prepared_document(...)` method builds a cross-sentence document graph
through `compositional_discourse_v1.py`.

## What it can infer

The syntax adapter now adds two layers of event interpretation before rule
inference:

- Clause-local event scope: tense, aspect, polarity, modality and explicit
  negation/condition/modality/temporal scope operators are captured from nearby
  auxiliaries, morphology and cue tokens. Scope is bounded by punctuation and
  coordination; deeply nested scope and long-distance operator attachment remain
  unresolved research problems.
- Prepositional semantic-role hypotheses: markers such as `by`, `with`, `to`,
  `from`, `in`, `on`, `during`, `for`, `through` and `about` can produce
  role candidates such as agent, instrument, recipient, source, location, time,
  beneficiary, path or topic. Ambiguous markers deliberately produce multiple
  hypotheses. These are stored as hypothesized relations, not selected roles or
  asserted facts.

The starter English rule pack covers selected, typed relations:

- dependency-backed copular statements such as “The dog is an animal” (common-noun
  subject → subclass relation) and “Fido is a dog” (proper-name subject → instance
  relation), when both aligned concepts are grounded and the local clause is not
  negated, modal or conditional;
- subclass and instance inheritance;
- transitive part/whole composition and inverse direction;
- symmetry for coreference, synonymy and antonymy (not transitivity);
- temporal before/after inversion and transitive precedence;
- transitive entailment;
- participant membership and explicit recording of grammatical or
  independently selected semantic roles.

The rulebook deliberately does **not** assume that causation is transitive,
that a grammatical subject is necessarily an agent, or that every WordNet
edge is valid for the current sentence. Unknown or unsupported relations remain
candidate evidence instead of being promoted to conclusions.

## Document composition and discourse

`compositional_discourse_v1.py` adds a lightweight document-level layer
without changing the `UtteranceMeaning.v1` contract:

- Clause links connect matrix and embedded event frames for complement,
  infinitival, conditional, causal, concessive, temporal and coordinated
  clauses, plus overt-marker relative clauses. Fronted conditionals and
  relative clauses are linked in matrix-to-subordinate direction. Connector
  gates now use POS, local event/subject evidence and predicate selection:
  infinitival candidates need a verbal selector and verbal target; "as" as an
  ADP needs a directly following subject-bearing clause; "whether" needs a
  question/complement-taking matrix predicate; coordination requires event
  endpoints with clause-argument evidence and rejects a nominal list followed
  by "to" plus an infinitive while allowing a short fronted adjunct such as
  "and in August left". Bare zero-marker complements are lower-confidence
  hypotheses and require a recognized selector plus an independently
  represented embedded subject between the events. Zero-relativizer object-gap
  clauses (for example, "the book I read") remain unresolved: a heuristic was
  tested on development data, generated too few correct links to justify its
  false positives, and was removed. Connector-based attachments are never
  treated as verified dependency parses.
- Coreference candidates are built across the current document window from
  grounded antecedent mentions, pronoun class, entity type, recency and a
  small grammatical argument-family compatibility cue (subject versus
  non-subject argument). This cue only reorders hypotheses; it does not
  convert grammatical roles into semantic roles or resolve a reference.
  A unique, strongly typed non-person reference such as an unambiguous `it`
  may be selected; personal pronouns are not assigned gender from names or
  person-type alone. Competing people stay ambiguous, and first-/second-person
  deixis remains unresolved without a speaker model. No uncertain entity
  identities are merged.
- Speech-act frames distinguish statements, questions, commands and
  exclamations. Quoted spans receive separate frames with `claim_status=reported`,
  and an identified reporting-subject mention is attached as a speaker
  candidate. Conditional cues mark claims as hypothesized rather than
  asserting their contents.

Use the document path when sentence order and discourse context are available:

```python
from wise_n.compact_symbolic_reasoner_v1 import CompactSymbolicReasoner

document = CompactSymbolicReasoner().analyse_prepared_document(prepared_sentences)
print(document.clause_links)
print(document.coreference_candidates)
print(document.speech_acts)
```

The new layer is deliberately bounded: it requires already prepared sentences,
uses clause-marker heuristics rather than a complete syntactic parser, covers
only a small pronoun inventory, and cannot reliably resolve gender, speaker
deixis, cataphora, exophora, event anaphora or ambiguous plural agreement.
Quoted content is represented as reported, not asserted as the narrator's
belief. The selected coreference status is a typed local decision, not a
universal guarantee. All document graphs remain non-executable.

## Runtime and memory policy

The default symbolic inference limits are:

| Limit | Default |
|---|---:|
| Derived + input facts | 8,000 |
| Rule matches per inference | 20,000 |

The engine also has explicit plan-state limits if action planning is called.
The symbolic core uses the Python standard library; the syntax adapter consumes
an existing WISE `PreparedSentence`. No neural weights, vector database,
SemCor training set or expanded example memory are required by the rule
reasoner. These fact/match ceilings limit internal reasoning work; they are
not a hard operating-system RSS limit. The test workflow measures actual
process memory separately.

## Use

```python
from wise_n.compact_symbolic_reasoner_v1 import CompactSymbolicReasoner

# prepared is produced by WISE's existing linguistic preparation pipeline.
analysis = CompactSymbolicReasoner().analyse_prepared_sentence(prepared)
print(analysis.reasoning.derived_facts)
print(analysis.reasoning.unresolved_mention_ids)
```

For an already validated graph, call `reason_meaning(meaning)` directly.

Every derived conclusion carries its proof, originating relation IDs and
underlying evidence IDs. The input graph is not mutated. Unsupported,
hypothesized and ambiguous claims are retained as candidate/unresolved
evidence, not silently converted into known facts.

## Important boundary

This is **not unrestricted English understanding or general intelligence**.
The symbolic core reasons over a meaning graph; it does not itself tokenize or
parse arbitrary raw English. It relies on WISE's current upstream linguistic
pipeline to produce a `PreparedSentence`. The current argument parser uses
bounded clause-aware hypotheses, not a complete English grammar or a trained
general-purpose dependency parser. Preposition-role mappings are ambiguity
candidates, not universal lexical rules. Scope extraction does not yet resolve
all nested conditionals, quantifier scope, all reported-speech forms,
discourse-wide anaphora or long-distance dependencies. The document layer
covers a bounded subset and still requires independently held-out evaluation
before broader claims are made.

`UtteranceMeaning.v1` and `UtteranceReasoningResult` are non-executable
representations. They do not create TaskIR, authorize an action or bypass the
existing independent execution verifier. No changes are made to
`WorldTaskExecutor` or the existing verification contract.

## Held-out discourse benchmark

`benchmarks/discourse_benchmark_v1.py` evaluates the document composer on
human-annotated Georgetown University Multilayer Corpus (GUM) documents through
the pinned Universal Dependencies export at revision
`8e168382a25686ca6253deb7c4ef839494ddb154`.

The benchmark reads four independent annotation layers from the original
CoNLL-U files:

- UD dependency trees, used to derive event-headed clause attachment targets
  for complement, open-complement, adverbial, coordination, relative and
  selected other clause constructions.
- `Entity` MISC spans and entity IDs, including `ana`, `coref`, and
  `cata` link labels, used to score prior antecedents and expose split-
  antecedent/cataphoric cases separately.
- `XML=<quote>` / `XML=</quote>` markers, used as quotation boundary labels.
- `s_type` labels, used to score declarative, interrogative and imperative
  sentence types.

The official GUM document partitions are kept separate. The WISE linguistic
transfer model and entity-type learner are fitted on GUM train only; development
is used for error analysis and rule changes. The official test partition is
kept untouched until development rules are frozen. Downloaded split files are
verified against pinned Git blob hashes and kept in a local cache; corpus text
and annotation files are not copied into this repository.

**License restriction:** this GUM release is CC BY-NC-SA 4.0. The workflow and
its reports are therefore marked non-commercial research/evaluation only.
This benchmark is not cleared for commercial training or commercial release
gates; a commercial dataset with suitable permissions is required for that
purpose.

**Scoring limitations:**

- Coreference uses gold/oracle mention boundaries so the score is conditional
  on mention detection. Entity types are WISE predictions from the train-only
  learner; gold test entity types are not fed to the resolver.
- Clause attachment scoring covers event-headed UD edges that can be aligned
  to WISE event frames. It is not a full constituent-tree or complete UD clause
  parsing score. Non-event-headed and unalignable structures are counted or
  reported separately rather than silently treated as correct.
- The GUM `ana` class includes nominal anaphors, not only pronouns. The report
  therefore separates the third-person-pronoun subset from nominal anaphora
  and first-/second-person deixis.
- Candidate generation, candidate ranking and automatic selection are scored
  separately. A resolver that abstains on every case can have zero false
  commits but also zero useful selective coverage; that is not counted as a
  successful resolver.

Run the development benchmark with:

```bash
python -m benchmarks.discourse_benchmark_v1 --split dev
```

Only after development tuning is frozen, run the independent final split:

```bash
python -m benchmarks.discourse_benchmark_v1 --split test
```

The dedicated GitHub Actions workflow defaults to `dev`. The `test` split
requires an explicit manual workflow choice; it is not used for ordinary
push-triggered tuning.

## Validation

Latest validation on commit `3c26101942452d1f7cedd47ad81fa1fd0383afde`:

- [Discourse benchmark run #100](https://github.com/legendsam-creator/WISE/actions/runs/52945533463) completed successfully on the full GUM development split (30 documents, 1,575 sentences).
- [Symbolic core run #138](https://github.com/legendsam-creator/WISE/actions/runs/52945533508) completed successfully: 104 focused symbolic tests passed in 5.08 seconds under a 512 MiB virtual-memory cap, and 375 repository regression tests passed in 15.47 seconds under a 2 GiB virtual-memory cap.

Development-split metrics:

| Task | Metric | Score |
|---|---|---:|
| Event-headed clause attachment | Precision | 0.3016 |
| Event-headed clause attachment | Recall | 0.1648 |
| Event-headed clause attachment | F1 | 0.2132 |
| Pronoun antecedent candidates | Candidate recall | 0.4642 |
| Pronoun antecedent candidates | Top-1 precision | 0.2880 |
| Automatic pronoun selection | Selected links | 2 |
| Automatic pronoun selection | Correct selected links | 2 |
| Speech-act type | Accuracy | 0.9413 |
| Quotation opening boundary | F1 | 0.6429 |
| Quotation closing boundary | F1 | 0.5952 |

The current clause F1 of 0.2132 is only marginally above the earlier 0.2119 development result and remains a weak score. Recall remains low: 1,302 eligible event-headed clause edges were missed, including 220 implicit relative-clause edges. The recent relative-marker and prepositional-adverbial rules are still hypotheses under development; the benchmark does not justify freezing them. The coreference result remains a low-coverage candidate resolver: only two links were selected across the scored pronoun set. Two correct selections are not evidence of broad or reliable reference resolution.

Coreference scores use oracle GUM mention boundaries, so they are conditional on mention detection. The resolver's entity types are WISE train-fitted predictions, not gold test labels. Clause scoring covers only event-headed UD edges that can be aligned to WISE event frames; it is not a full constituent-tree or complete dependency-parsing score. These are development results, not final held-out test results. The official GUM test split has not been run and remains untouched. Do not run it until clause and adverbial rules are frozen against development errors and the development regression gates are met.

These are process virtual-address-space caps, not measured peak RSS or physical-RAM measurements. They are reproducible CI ceilings, not a guarantee for all host configurations. The existing morphology/context branch's SemCor benchmark is not a dependency of these fast symbolic tests. No score from synthetic or rule-fixture tests should be interpreted as a general English-understanding accuracy estimate.
