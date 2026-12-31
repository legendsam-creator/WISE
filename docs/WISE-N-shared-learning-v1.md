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

The WISE-native predicate-role learner preserves frame-specific rolesets and abstains when candidates remain ambiguous. The MASC-specific PropBank/NomBank adapter now retains that frame learner as a diagnostic baseline and adds a contextual classifier over predicate/argument position, local token context, grammatical relation and POS. It reports how often the previous frame-only rule saw zero, one or multiple candidates; it still predicts only source-scheme roleset/role pairs and never rewrites ARG0 as agent or ARG1 as patient.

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
- Document coreference, typed bridging and eRST discourse are now separate train/dev adapter objectives. They remain research classifiers, not runtime assertions or a general discourse reasoner. Chart-forest alternatives are still not training targets; they require separate human-reviewed evaluation gates.

Next gates:
1. Run the full branch regression and resolve integration failures.
2. Add source-specific adapters for MASC role learning, UD morphology/syntax, SemCor sense learning and document-level discourse without mixing their incompatible annotation targets.
3. Compare shared-adapter learning against fixed baselines on unseen documents, reporting per-objective accuracy, coverage, selective risk and calibration.
4. Test persistent reconstruction after a process restart and concurrent ingestion; add migration tests before changing the SQLite schema.
5. Connect chart-forest and discourse candidates to learning only through human-reviewed evidence, preserving alternatives and abstention.
6. Evaluate the full raw-English-to-meaning path end to end on new human-authored documents. Keep parser span recovery, predicate attachment, lexical sense, semantic roles, coreference and scope as separate metrics.


## Human-annotated corpus adapters (v1)

The shared lifecycle now has source-specific converters in
`wise_n/corpus_learning_v1.py`. They normalize evidence into
`LearningExperience.v1` but do not collapse different annotation schemes into
one target vocabulary.

| Corpus layer | Shared objective | Ingestion and guardrails |
|---|---|---|
| Global WordNet SemCor | `word_sense` | Reuses WISE's existing Teanga YAML / OEWN token, Penn POS and contextual feature extraction. Stable Brown-document split is rechecked at ingestion. `SemCorWordSenseAdapter` wraps the existing WordNet-constrained sparse WSD learner and is registered explicitly after the matching WordNet graph is loaded. |
| UD English-EWT | `morphology`, `ud_dependency_attachment`, `ud_dependency_relation` | CoNLL-U rows retain `# newdoc id` grouping. Morphology examples use FORM/LEMMA/FEATS. Attachment is a binary candidate-head task with a positive gold head and deterministic ROOT/lexical distractors, using sentence length, token position, head/dependent windows and intervening-token POS context. A separate relation task receives one gold-arc example per dependent and predicts UD DEPREL conditioned on the gold HEAD; it is not presented as end-to-end parse accuracy. The caller supplies the official train/dev/test partition. |
| MASC-CONLL | `masc_dependency_attachment`, `masc_dependency_relation`, `masc_predicate_role` | Reads the actual CoNLL-2008 layout: columns 1–10 carry ID/FORM/LEMMA/GPOS/PPOS/SPLIT_FORM/SPLIT_LEMMA/PPOSS/HEAD/DEPREL, column 11 is the PRED roleset, and columns 12+ are predicate-indexed ARG labels. It does not use the later CoNLL-2009 PHEAD/PDEPREL/FILLPRED layout. Binary attachment candidates use sentence context and deterministic ROOT/lexical distractors; a separate DEPREL classifier is trained/evaluated on gold HEAD arcs. Predicate-role classification adds predicate/argument context while preserving PropBank/NomBank rolesets and ARG labels verbatim. The legacy frame-only candidate count is reported to separate zero-support from ambiguous-frame abstentions. No universal ARG0=agent or ARG1=patient rewrite is performed. |
| GUM WebAnno TSV3 | `coreference_link`, `bridging_relation` | Reads one document at a time and validates relation target IDs and sentence alignment. Coreference identity examples are derived from identity clusters and their own negative antecedents. Typed bridging is independent: explicit typed edges are positive examples and bounded prior-mention candidates without a bridge edge receive the `__NO_BRIDGE__` target. Bridging features do not include coreference-cluster identity. The document must occur in the requested official `splits.md` partition. |
| GUM eRST .rs4 | `discourse_relation` | Reads segment/group hierarchy, relation name/type, nuclearity and signal annotations. Relation prediction and nuclearity prediction use separate feature views/heads; relation type is reconstructed from the training-only relation-to-type map. Features include parent/child structure, child position/count, tree depth, sibling text/kind, parent text and nearby segment context. The current node's gold relation, relation family and gold nuclearity are not copied into input features. The requested document must occur in the supplied official split manifest. |

### Adapter registration

UD attachment/relation, MASC attachment/relation, document coreference,
bridging and structured eRST relation adapters are registered by default with
`SharedLearningCoordinator`.
The SemCor adapter requires an explicitly loaded Open English WordNet graph:

    from wise_n.corpus_learning_v1 import SemCorWordSenseAdapter
    coordinator.register(SemCorWordSenseAdapter(wordnet_graph))

The SemCor adapter uses the current WISE `SparseSenseDisambiguator`; it does
not invent synsets, and an unsupported or untrained candidate can still abstain.
MASC PropBank/NomBank roles use a source-specific contextual classifier and a
parallel frame-support baseline. This keeps MASC labels separate from
WISE-native semantic-role labels while allowing local predicate/argument
context to disambiguate frame candidates. Development diagnostics report the
legacy candidate-count histogram (zero, one or multiple) and the new
classifier's accuracy/coverage without exporting corpus text or feature values.

### Annotation and leakage boundaries

- SemCor document split is checked against the existing stable Brown-document
  hash assignment; token examples from a document cannot be placed in another split.
- UD uses the official file partition supplied by the corpus loader and preserves
  `newdoc` groups. Run train, dev and test converters on their respective corpus
  partitions, not on an already mixed file.
- MASC has no invented random split: the corpus consumer must supply a document
  split established by the source release or a documented project-level
  document manifest. All sentences from one document must stay together.
- GUM imports official document IDs from `splits.md`; each document is read
  wholly into one split. Only the existing explicit license-compatible genre
  allowlist is accepted by the GUM WebAnno importer.
- All adapters keep corpus name, source reference, annotation family and
  document ID in the shared evidence record. Deterministic negative examples
  are derived from each document's annotated gold parse/coreference structure.
- Dependency relation labels are evaluated as syntax, never semantic roles.
  Attachment prediction and relation classification are separate tasks, with
  relation accuracy conditioned on the gold head.
- Coreference and typed bridging use separate candidate spaces and targets;
  bridge negatives are explicitly `__NO_BRIDGE__`, not coreference negatives.
- eRST relation and nuclearity inputs use observable tree/context features;
  target labels are not repeated as input features. Relation type mappings use
  training data only.
- Coreference, bridging and eRST predictions remain learning outputs, not
  asserted facts in the runtime meaning graph.

### What this integration validates—and does not

The new tests use small synthetic fixtures to validate corpus schemas,
provenance, split checks, role/frame preservation, and the conversion of
gold annotations into shared experiences. They do not claim that full SemCor,
MASC, UD or GUM datasets have already been downloaded, ingested, fitted or
evaluated in this run. No source corpus data is committed. Full-corpus
experiments must report per-source and per-objective train/dev/test document
counts, candidate coverage, accuracy, coverage, selective accuracy, selective
risk and calibration; held-out test remains frozen under the shared coordinator.

A further integration gate remains for MASC's original GrAF PropBank files and
additional MASC coreference/discourse layers. The adapter in this version
targets the MASC-CONLL dependency + predicate-indexed semantic-role release;
it does not claim to cover every MASC annotation package.


## Pinned real-corpus experiment runner

`benchmarks/run_corpus_shared_learning_v1.py` and
`.github/workflows/wise-n-corpus-shared-learning-v1.yml` provide a reproducible
real-release import and development-comparison run. The workflow fetches pinned
SemCor, Open English WordNet 2026, UD English-EWT, MASC-CONLL and GUM V12.2.0
inputs; it verifies the SemCor and GUM commits and checksums the WordNet and
MASC assets. UD train/dev/test document IDs are checked for overlap. UD test
content is only scanned for `# newdoc id` markers to report the reserved
document count; no test tokens, heads, relations or labels are imported.

MASC-CONLL has no universal official split manifest in the selected archive.
This experiment therefore applies a fixed SHA-256 document split
(`WISE-MASC-CONLL-document-split-v1`, 70/15/15) to archive document paths.
The split rule is deterministic and the chosen test documents are never read
beyond their archive names. GUM uses the pinned upstream `splits.md` manifest.
SemCor reuses the previously established SHA-256 Brown-document assignment;
test filenames are counted but their YAML is never opened.

The runner streams each train/dev source into SQLite in batches, fits one
WISE adapter and one transparent training-only baseline per objective, and
validates both on document-disjoint development examples. It records document
counts, imported-example counts, train/dev coverage, accuracy, coverage,
selective accuracy and selective error rate. It does not promote a model, load
or score test annotations, or export corpus text. Only aggregate report JSON is
uploaded by CI. The research workflow does not impose the 2 GiB deployment
memory target on corpus ingestion or development fitting; runtime memory
budgets are evaluated separately for the deployed product.

Invocation is available in the workflow, or locally with:

    python -m benchmarks.run_corpus_shared_learning_v1 \
      --semcor-root /path/to/semcor/data \
      --wordnet /path/to/english-wordnet-2026.xml.gz \
      --ud-train /path/to/en_ewt-ud-train.conllu \
      --ud-dev /path/to/en_ewt-ud-dev.conllu \
      --ud-test /path/to/en_ewt-ud-test.conllu \
      --masc-conll-archive /path/to/masc-conll.zip \
      --gum-root /path/to/gum \
      --output results/wise-real-corpus-report.json

This workflow is the execution path for the pinned real data. Synthetic importer
tests do not substitute for the full-corpus report, and corpus import success
must not be reported until the workflow artifact contains a completed run.
