# WISE-N real SemCor adaptive-versus-random sample-efficiency evaluation v0.1

## Research question

Does iterative model-guided selection improve the sparse WISE word-sense
learner's accuracy at a fixed annotation budget, compared with random
selection from the same source-document training pool?

This is an evaluation of WSD training efficiency, not a claim of complete
sentence understanding or general English competence.

## Fixed data protocol

- SemCor source: Global WordNet SemCor reannotation at commit
  `8512d600358e22e383a777d22872b42f4487bcaf`.
- WordNet: Open English WordNet 2026, checksum-verified before parsing.
- Existing WISE source-document hash partition: 70% train, 15% development,
  15% test. The unit of splitting is the Brown source document, not a sentence
  or individual sense annotation. The query-pool cap is applied only after this
  document-level split has been fixed.
- Only training documents are selectable. The active selector does not inspect
  labels for examples still in the unlabelled pool.
- To bound repeated model scoring, a fixed experiment query pool of at most
  4,000 training examples is selected once by stable SHA-256 order of
  source-derived example IDs. This pool choice is independent of gold labels
  and is shared by every adaptive and random arm. The complete held-out
  development and test splits remain unchanged.
- Examples whose lemma/POS has no OEWN candidate set remain in the dataset and
  coverage denominator, but cannot be queried by this WSD learner. Examples
  with a non-empty candidate set but a gold sense absent from that set remain
  in the selectable pool and are counted as learner candidate misses after
  their labels are revealed. This distinction is based on the inventory, not
  on filtering by gold labels.
- Development metrics are reported at each fixed learning-curve budget.
- The primary frozen-test checkpoint is fixed at 10% of eligible training
  annotations before the run. A second full-training checkpoint provides a
  reference. The test split is not used for query selection, threshold tuning,
  or budget choice.

## Matched experiment

For each of three fixed seeds:

1. Construct one deterministic random permutation of training example IDs.
2. Give both adaptive and random arms the exact same initial bootstrap examples.
3. Fit the existing sparse WSD learner using only those revealed training labels.
4. For each next budget, the adaptive arm evaluates the remaining unlabelled
   contexts using the current contextual-Naive-Bayes prediction and the
   WordNet gloss-overlap prediction.
5. Query priorities use ranking ambiguity, disagreement, unseen-lemma novelty,
   and predicted-sense diversity. Query copies have their gold sense field
   blanked before any predictor receives them.
6. A one-pass O(N log N) ranked-batch selector scores the candidate pool once
   for the requested batch; it avoids recalculating every remaining candidate
   score after each individual item selected.
7. The random arm adds the same number of examples from its fixed random order.
8. Both arms are refitted at each requested budget and evaluated on the same
   development documents. At the predeclared test checkpoints, both fitted
   models are evaluated on the same frozen test documents.

The active arm recomputes model predictions between acquisition rounds, but
within each round ranks the fixed query pool in one pass and sorts once. This
keeps selection scoring O(N) plus O(N log N) sorting per round, rather than
rescoring all remaining examples after each item selected.

The primary paired outcome is contextual-NB top-1 accuracy at the 10% training
budget. MFS and gloss-overlap are reported alongside it. Each seed's paired
adaptive-minus-random difference is retained; mean, sample standard deviation,
and positive/negative/tie counts are reported. A small seed count is not
presented as a universal statistical guarantee.

## Label-leakage controls

- SemCor example IDs are hashes of source references and objective, not of the
  gold synset. Label changes cannot change selection tie-break IDs.
- The curriculum sampler does not read the example target or annotation payload.
- The prediction helper constructs a query copy with an empty gold-synset field
  before calling the predictors.
- Predicted-sense diversity uses model hypotheses, not the source annotation.
- Labels are read by the learner only after examples have been selected.
- The test split is absent from the active-query pool and fit calls.

## Workload controls

The GitHub Actions job downloads the pinned SemCor revision once and the
checksum-verified OEWN 2026 inventory once. It calls the existing
field-selective SemCor loader once, builds the three document splits once, and
loads one WordNet graph. All budget checkpoints and random seeds reuse those
in-memory structures. The workflow does not rerun the v1.6 full WSD calibration
experiment per budget and does not upload raw corpus files or sentence text.

## Run

The PR workflow is `.github/workflows/wise-n-semcor-adaptive-sampling-v01.yml`.
It runs the semantic-training regression tests, parses the source corpus once,
executes the matched sample-efficiency experiment, and uploads aggregate JSON
metrics only.

For manual reproduction:

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-wsd.txt
python -m benchmarks.semcor_adaptive_sampling_v01 \
  --semcor-root /path/to/semcor/data \
  --wordnet /path/to/english-wordnet-2026.xml.gz \
  --output results/wise_semcor_adaptive_sampling_v01.json
```

## Interpretation limits

SemCor is a finite reannotated Brown Corpus sample. This experiment evaluates
annotated content-word sense selection on that source distribution. Positive
results would support a sample-efficiency improvement for this WSD learner and
protocol only. They would not establish domain-general semantics, compositional
sentence understanding, or improvement to every WISE subsystem. A negative or
neutral result is a valid research outcome and should not trigger a claim of
progress.
