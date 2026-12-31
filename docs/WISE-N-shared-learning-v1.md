# WISE shared learning and comprehension v1

**Status:** isolated research implementation on research/shared-learning-comprehension-v1. It combines the current grammar-chart/attachment line with the utterance meaning, document meaning and MRS/DRS research line. It does not change main or development.

## Research objective

Provide one durable learning lifecycle for WISE's heterogeneous learners while keeping English comprehension evidence-led. A model must be traceable to the training examples and source documents that produced it. Development evidence must independently validate it before promotion. The final test split must remain frozen and cannot update the model.

## Shared lifecycle

human/source evidence
  -> LearningExperience.v1
  -> SQLite LearningStore
  -> train-only examples
  -> learner adapter
  -> fitted model
  -> document-disjoint development evaluation
  -> reject OR promote versioned knowledge
  -> deterministic reconstruction
  -> frozen test evaluation

The shared coordinator does not force every learner into the same algorithm. It standardises the experience contract, provenance, split handling, validation policy, promotion record and reconstruction process. Each learner remains a specialist behind an adapter.

## Persistent experience memory

wise_n/learning_memory_v1.py stores:

- objective-specific examples with input, target, source reference and evidence;
- source-document split assignments, preventing a document from appearing in train, development and test under the same source;
- fitted-run IDs, adapter identity, model fingerprint and training-example IDs;
- development validation records, promotion versions and one frozen test evaluation per promoted run;
- an append-only audit trail for ingestion, fitting, validation, promotion and held-out evaluation.

Repeated identical example writes are idempotent. Reusing an example ID with different content or reassigning a source document to another split is rejected. Only examples explicitly marked train are exposed to learner fitting.

Learned models are reconstructed from the stored training evidence. This avoids making a transient in-memory model object the only copy of learned knowledge. The first version stores source examples and run metadata rather than a universal serialized neural-weight format.

## Learner adapters

The first shared adapters connect existing WISE components:

| Adapter | Existing learner | Learning objective |
|---|---|---|
| contextual-lexicon-v1 | ContextualLexicon | Context-sensitive lexical grounding |
| morpheme-rules-v1 | MorphemeRuleLearner | Suffixal morphology and lemma recovery |
| predicate-role-frames-v1 | PredicateRoleFrameLearner | Predicate-specific PropBank/NomBank role candidates |

The predicate-role learner preserves frame-specific rolesets. It does not rewrite ARG0 as agent or ARG1 as patient. If several candidates remain, the adapter abstains rather than choosing one.

## English meaning integration

wise_n/meaning_learning_adapter_v1.py converts an existing UtteranceMeaning.v1 graph into predicate-role training experiences only when:

1. the event is selected and its claim is asserted or inferred;
2. the caller supplies an explicit PropBank/NomBank roleset for the predicate;
3. the semantic role and grammatical relation are present;
4. every supporting evidence reference exists in the meaning graph; and
5. every supporting evidence source is in the caller's explicit trusted-source allowlist.

Dependency hypotheses, unresolved semantic roles, ambiguous event groups, hypothesized claims and untrusted evidence do not become gold training labels. Unknown participant POS is kept as X unless an independently grounded POS mapping is supplied.

This adapter is a controlled bridge from language representation into learning; it does not claim that the upstream parser or meaning graph is already correct.

## Validation and promotion policy

The shared coordinator reports overall accuracy, coverage, selective accuracy and selective error rate separately. A validation policy can set minimum example count, independent document count, accuracy, coverage and selective accuracy. Failing any gate rejects the run.

A fitted run can receive one development validation record. A rejected run cannot be revalidated against the same development set. A promoted model gets a versioned record. Its test evaluation is allowed once, after promotion, and cannot modify the model or its status.

The data split is enforced by source document rather than individual sentence. For multi-objective corpora, each objective can reuse a document's assigned split, but the document cannot move between splits.

## Reproduction

Run focused tests:

    python -m pytest -q tests/test_shared_learning_v1.py
    python -m pytest -q tests/test_shared_learning_adapters_v1.py
    python -m pytest -q tests/test_meaning_learning_adapter_v1.py

Run all regression tests:

    python -m pytest -q

The dedicated GitHub Actions workflow runs the focused tests, syntax compilation and the complete regression suite under the repository's existing 2 GiB per-process virtual-memory cap.

## Initial CI validation (2026-12-31)

The isolated research branch passed GitHub Actions run
[52970023173](https://github.com/legendsam-creator/WISE/actions/runs/52970023173)
at commit `7b7a5f6a927693d8bd951ffe32f708b02e8d4abc`.

- Shared learning lifecycle, learner adapters and meaning bridge: **15 passed**.
- Parser, coreference, utterance/document meaning, MRS/DRS and English meaning graph integration: **99 passed**.
- Complete repository regression suite: **497 passed** in 27.00 seconds.
- Source compilation passed under Python 3.12.
- Tests ran on GitHub-hosted Linux with a 2 GiB per-process virtual-memory cap.

These results validate the current code contracts and compatibility with the
repository's existing regression suite. The shared lifecycle's fit/validation/
promotion/reconstruction path is exercised with deterministic fixtures; the
learner-adapter checks use small controlled examples. This run does not measure
a real improvement in open-ended English comprehension or establish
sample-efficiency on a new human-annotated corpus. Those remain separate
research gates.

## Current limitations and next gates

- This first shared store has no cross-device replication or concurrent multi-process write coordinator. SQLite WAL is local durable storage.
- Model reconstruction requires the same adapter implementation and compatible library versions; model fingerprints detect a changed reconstruction.
- The first three adapters are narrow. They do not provide a universal learner, autonomous curriculum design or arbitrary program induction.
- The meaning-graph bridge requires trusted annotation provenance and explicit frame IDs. It will not infer gold roles from grammatical syntax alone.
- A correct validation result establishes only the adapter/task/source split being tested. It does not certify general English understanding.
- The current learning API does not yet learn discourse/coreference rules or use chart-forest alternatives as training targets. Those should be added only after separate annotated evaluation gates are defined.

Next gates:
1. Run the full branch regression and resolve integration failures.
2. Add source-specific adapters for MASC role learning, UD morphology/syntax, SemCor sense learning and document-level discourse without mixing their incompatible annotation targets.
3. Compare shared-adapter learning against fixed baselines on unseen documents, reporting per-objective accuracy, coverage, selective risk and calibration.
4. Test persistent reconstruction after a process restart and concurrent ingestion; add migration tests before changing the SQLite schema.
5. Connect chart-forest and discourse candidates to learning only through human-reviewed evidence, preserving alternatives and abstention.
6. Evaluate the full raw-English-to-meaning path end to end on new human-authored documents. Keep parser span recovery, predicate attachment, lexical sense, semantic roles, coreference and scope as separate metrics.
