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
  and is shared by every adaptive and random arm. In the completed run, the
  full training split had 150,812 lemma/POS-queryable examples; the experiment
  used a deterministic 4,000-example pool. The complete held-out development
  and test splits remain unchanged.
- Examples whose lemma/POS has no OEWN candidate set remain in the dataset and
  coverage denominator, but cannot be queried by this WSD learner. Examples
  with a non-empty candidate set but a gold sense absent from that set remain
  in the selectable pool and are counted as learner candidate misses after
  their labels are revealed. This distinction is based on the inventory, not
  on filtering by gold labels.
- Development metrics are reported at each fixed learning-curve budget.
- Budget fractions refer to the 4,000-example experiment pool, not to the
  entire 150,812-example queryable training split. The primary 400-example
  checkpoint is 10% of the pool (about 0.265% of the full queryable training
  split). The 4,000-example checkpoint is the full experiment pool (about
  2.65% of the full queryable training split), not the full SemCor training
  split. The test split is not used for query selection, threshold tuning,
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

The primary paired outcome is contextual-NB top-1 accuracy at 400 examples
(10% of the experiment pool). MFS and gloss-overlap are reported alongside it.
Each seed's paired adaptive-minus-random difference is retained; mean, sample
standard deviation, and positive/negative/tie counts are reported. A small
seed count is not presented as a universal statistical guarantee.

## Completed real-corpus result

Run: [GitHub Actions run 52818599026](https://github.com/legendsam-creator/WISE/actions/runs/52818599026)
on feature commit `28d4d5a63b3a6237a04e512a32a2bb571d3db611`.
The complete SemCor corpus was parsed once; OEWN 2026 was loaded once. All
budgets and three seeds reused those in-memory structures.

Corpus and split counts:

| Measure | Count |
|---|---:|
| SemCor source documents | 352 |
| SemCor sentences | 37,176 |
| Source sense annotations | 229,571 |
| Train documents / annotation examples | 238 / 151,701 |
| Lemma/POS-queryable train examples | 150,812 |
| Development documents / examples | 52 / 38,429 |
| Test documents / examples | 62 / 39,441 |
| Development gold-sense candidate coverage | 98.668% |
| Test gold-sense candidate coverage | 98.504% |

The experiment selected 4,000 training examples from the 150,812 queryable
examples using the same stable-hash pool for both arms. Budgets were 200, 400,
1,200 and 4,000. The primary test checkpoint was 400; the second was 4,000
(the complete experiment pool, not the complete SemCor training split).

At the primary 400-example test checkpoint:

| Metric | Adaptive | Random | Paired difference |
|---|---:|---:|---:|
| Contextual-NB top-1 accuracy | 16.741% | 16.876% | -0.134 pp |
| Contextual-NB prediction coverage | 28.065% | 26.612% | +1.453 pp |
| Contextual-NB selective accuracy | 59.656% | 63.429% | -3.773 pp |
| MFS top-1 accuracy | 16.970% | 16.917% | +0.052 pp |
| Gloss-overlap top-1 accuracy | 40.045% | 40.045% | 0.000 pp |

Contextual-NB adaptive-minus-random deltas were negative in all three seeds:
-0.132, -0.246 and -0.025 percentage points. MFS had one positive and two
negative seed deltas; its small mean advantage is not consistent. Gloss overlap
was identical because it is not fitted from the selected training labels.

Development contextual-NB accuracy was 0.455 percentage points lower for
adaptive at 400 examples and 2.788 points lower at 1,200 examples, averaged
across the three seeds. At 4,000 examples, both arms were identical because
they had received the same complete experiment pool. The frozen test split was
not evaluated at the 1,200-example checkpoint.

The adaptive policy did increase lexical breadth: at 400 examples it selected
about 358 distinct lemmas on average versus 325 for random; at 1,200 it
selected about 1,158 versus 846. That broader coverage coincided with lower
contextual-NB accuracy and lower selective accuracy. A plausible explanation
is that the unseen-lemma novelty bonus spreads the budget too thinly across
lemmas for this per-lemma sparse learner to observe multiple contexts and
competing senses. This is a hypothesis supported by the learning-curve pattern,
not a proven causal finding.

**Decision:** the current adaptive policy does not pass the sample-efficiency
objective for contextual-NB WSD. Its higher prediction coverage is a real
trade-off, but it is not an accuracy improvement. Do not claim that adaptive
selection is better than random on SemCor. The next experiment should ablate
the unseen-lemma novelty bonus and explicitly test a balance between new-lemma
coverage and repeated, sense-diverse evidence for already-seen lemmas.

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
annotated content-word sense selection on that source distribution. A positive result would support a sample-efficiency improvement for this WSD
learner and protocol only. The completed v0.1 result was negative for the
current adaptive policy: it did not improve contextual-NB top-1 accuracy over
random at the primary test checkpoint. This does not establish whether a
revised active-query policy can help. No result here establishes domain-general
semantics, compositional sentence understanding, or improvement to every WISE
subsystem.
