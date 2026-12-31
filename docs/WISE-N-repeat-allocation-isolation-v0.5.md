# WISE-N SemCor repeated-evidence isolation v0.5

## Research question

Does forcing additional observations for already-seen lemma/POS pairs improve held-out word-sense discrimination, or does it mainly change which test examples receive predictions?

The earlier controlled-repeat information-gain arm changed two things at once: it added a 30% repeat quota and removed the small novelty bonus. Its result therefore could not isolate the effect of repetition. This experiment corrects that confound.

## One-variable treatment

Two arms are compared:

- **No forced repeats:** repeat_fraction = 0.00. The selector may still revisit a lemma/POS pair when its ordinary acquisition score ranks that query highly.
- **Repeat quota:** repeat_fraction = 0.30. Thirty percent of each acquisition batch is reserved for candidate queries whose lemma/POS pair was already represented in the fitted model before that batch began.

Both arms use exactly the same values for uncertainty, disagreement, novelty, predicted-sense diversity, and expected information gain. Both receive the same seed-specific random bootstrap, query pool, batch sizes, model class, smoothing parameter and evaluation splits. The only between-arm acquisition parameter changed is repeat_fraction.

This estimates the effect of forcing additional revisits, not repetition versus no repetition whatsoever. The actual share of selected queries belonging to previously represented pairs is recorded for both arms.

## Data and checkpoints

- SemCor is pinned to the existing source revision and split by document.
- The query pool contains up to 4,000 queryable training examples selected by a stable hash of source-derived IDs, independent of gold labels.
- Development and test documents are held out from acquisition and fitting.
- Three fixed seeds (11, 29, 47) create paired, identical bootstraps for the two arms.
- Training budgets are 200, 400 and 1,200 selected examples.
- Frozen test evaluation is predeclared at 400 and 1,200 examples.
- SemCor and Open English WordNet are each loaded once per run.

## Matched-coverage evaluation

Native test reporting retains top-1 accuracy across the full test set, natural prediction coverage, and selective accuracy among answered examples.

The experiment also produces two confidence-ranked selective-accuracy curves:

1. **Each arm's own answerable set:** each arm ranks its answerable test examples by contextual-NB confidence. At each operating point, both arms contribute exactly the same number of predictions. This compares the policies at identical overall test coverage, even if the answered examples differ.
2. **Shared answerable examples:** both arms are restricted to the intersection of test examples they can answer. Each arm ranks that exact same example pool by its own confidence and accepts the same number of examples. This is the stricter comparison for sense discrimination because the underlying test cases are identical.

Confidence ranking is label-free. Ties are resolved deterministically by example ID. Test gold labels are accessed only after the accepted predictions have been selected, to calculate correctness. The shared-case curve is reported separately because it excludes cases answerable by only one arm.

## Interpretation gates

Evidence that repetition improves sense discrimination requires more than an increase in natural coverage or the number of trained lemma/POS pairs.

The strongest positive result would be a repeat-arm gain in selective accuracy on the shared-answerable curve at several matched-coverage points, repeated across seeds, without a compensating loss in overall top-1 accuracy. A gain only on the each-arm-own-answerable curve, but not on shared cases, may reflect changed case selection rather than better sense ranking.

The report includes per-seed outcomes and mean paired differences with sample standard deviations. Three seeds are a small research comparison, not a high-powered significance test. Results should be treated as evidence for or against this specific intervention on this learner and corpus, not as proof of broad semantic understanding.

## Scope and limitations

The learner remains a sparse per-lemma/POS Naive Bayes WSD model constrained to WordNet candidate senses. The expected-information-gain score is a model-based proxy, not a calibrated forecast of downstream accuracy. SemCor is a finite corpus sample and does not establish generalization to unfamiliar domains or complete sentence understanding.

No held-out examples or labels influence query selection, repeat-quota allocation, confidence ranking, or budget choice. Only aggregate metrics are written to the artifact; source sentence text is not emitted.
