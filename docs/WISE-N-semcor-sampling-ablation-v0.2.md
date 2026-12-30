# WISE-N SemCor sampling-policy ablation v0.2

## Research question

The first document-held-out SemCor experiment found that the active policy
increased prediction coverage but did not improve contextual-Naive-Bayes
top-1 accuracy over matched random sampling at the primary annotation budget.
The active arm selected substantially more distinct lemmas. This follow-up
tests whether a fixed unseen lemma/POS novelty bonus spreads scarce labels too
thinly for the existing sparse per-lemma/POS learner.

## Predeclared policy variants

All variants retain the same fixed uncertainty, predictor-disagreement, and
error weights. The remaining score mass is redistributed among unseen
lemma/POS novelty, predicted-sense rarity within a lemma, known lemma/POS
revisiting, and lemma rarity.

| Policy | Unseen-pair novelty | Predicted-sense rarity | Known-pair revisit | Lemma rarity |
|---|---:|---:|---:|---:|
| baseline_novelty | 0.18 | 0.02 | 0.00 | 0.01 |
| reduced_novelty | 0.06 | 0.11 | 0.03 | 0.01 |
| balanced_revisit | 0.02 | 0.12 | 0.06 | 0.01 |
| novelty_off | 0.00 | 0.14 | 0.06 | 0.01 |

The fixed components are uncertainty 0.42, model disagreement 0.32, and
pre-selection error 0.05. Total score weight remains 1.00 in each variant.

A known-pair revisit bonus applies only when the current fitted learner has
already seen that lemma/POS pair. Predicted-sense rarity is computed from
label-free model predictions over the remaining training pool. No gold target
or unselected annotation is read by the selection scorer.

## Evaluation protocol

- Reuse the same pinned SemCor revision, OEWN 2026 graph, source-document
  train/development/test split, fixed 4,000-example query pool, and three
  seeds as v0.1.
- Load and parse SemCor once and load OEWN once per workflow run. All policy
  variants reuse the same in-memory corpus splits and graph.
- Each seed uses the same deterministic bootstrap for every policy and the
  corresponding random arm.
- Screen all four policies on the complete development split at each budget.
  The predeclared selection rule is the highest mean development contextual
  NB top-1 accuracy at the 400-example primary budget across the three seeds;
  alphabetical policy name is the deterministic tie-break.
- The screening stage does not evaluate the frozen test split. Only the
  development-selected policy is evaluated on the frozen test split at the
  primary 400-example checkpoint.
- Test data is not used to select the policy, tune weights, or choose a
  budget. The prior v0.1 baseline's frozen-test result remains the historical
  comparison point.
- Report per-seed and mean development accuracy, coverage, selective
  accuracy, and selected distinct-lemma counts. Report the selected policy's
  paired test deltas against matched random sampling.

## Interpretation limits

This ablation evaluates sample selection for WISE's existing sparse WSD
learner. It does not measure broad semantic understanding, sentence-level
comprehension, or open-domain English generalisation. A gain would justify a
larger follow-up, not a claim of general language understanding. Results from
three seeds and one document-separated corpus should be treated as preliminary.
