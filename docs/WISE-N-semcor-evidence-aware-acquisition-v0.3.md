# WISE-N evidence-aware SemCor acquisition v0.3

## Research objective

The v0.2 ablation showed that novelty-led acquisition expanded lemma/POS
coverage rapidly but did not improve held-out contextual WSD accuracy over
matched random sampling. This experiment teaches the acquisition system to
distinguish three different states:

1. **Known evidence:** how many usable annotations support a lemma/POS pair.
2. **Unresolved sense evidence:** how much of the WordNet candidate inventory
   has training support, and whether the current predicted sense is supported.
3. **Context evidence:** how often the current query's contextual features have
   appeared for the pair overall and under its predicted sense.

Absence of a model ranking is no longer treated as maximum ranking ambiguity.
It is a separate lack-of-evidence condition.

## Evidence-aware acquisition

The new policies combine label-free uncertainty and predictor disagreement
with evidence deficits at pair, candidate-sense and context-feature levels.
Evidence deficits use diminishing returns:

- Pair support: `1 / sqrt(1 + usable_pair_annotations)`.
- Predicted-sense support: `1 / sqrt(1 + labelled_or_provisionally_predicted_sense_support)`.
- Context support: mean inverse-square-root support across the query's unique
  context features, measured globally for the pair and for the predicted sense.

Candidate-sense support coverage measures the proportion of candidate synsets
represented by usable training labels or label-free predicted-sense exposure
from earlier selections in the current batch. It does not inspect the query's
gold sense.

Within each acquisition batch, the selector greedily recomputes evidence
deficits after each selected example. A provisional count is added for the
lemma/POS pair and its visible context features. The model's predicted sense
is used only as a provisional diversity estimate; it is never inserted as a
gold label. The learner itself is refitted only after the selected annotations
are revealed.

The trace reports aggregate score contributions and the evidence state before
selection. It does not report source sentences or gold labels.

## Predeclared policy comparison

The four v0.2 policies remain as baselines. Three additional evidence-aware
policies vary the relative weighting of uncertainty, disagreement, pair
support, candidate-sense support and context-feature support:

- `evidence_aware_hybrid`
- `evidence_aware_uncertainty`
- `evidence_aware_context`

All policies use the same training pool, random-seed bootstraps, development
split and annotation budgets. Screening is performed on development only.
The selected policy is evaluated against matched random sampling on the frozen
test split at the predeclared 400-example checkpoint. Test results are not used
for policy selection or tuning.

## Limitations and interpretation

This is an acquisition improvement for the existing sparse per-lemma/POS WSD
learner. Its context counts do not transfer learned feature relationships
across different lemmas. Candidate-sense coverage is a proxy for evidence
breadth, not proof that the model has learned a sense correctly. Provisional
predicted-sense support may be wrong; the gold label is only incorporated
after annotation and model fitting.

The benchmark does not establish open-domain semantic understanding or
general English comprehension. A positive result would show improved
annotation efficiency for this WSD task only.
