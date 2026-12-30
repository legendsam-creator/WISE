# WISE-N expected learning value and repeat-evidence evaluation v0.4

## Research question

Does selecting an observation for its estimated expected learning value improve
sense discrimination and contextual reliability more than evidence-deficit
scoring or matched random sampling? In particular, do repeated observations
for already-seen lemma/POS pairs improve held-out decisions, or do they merely
increase answer coverage?

## Acquisition objective

The new `expected_information_gain` component estimates the expected entropy
reduction for a queried context. It uses the current contextual-NB posterior
over candidate senses, then simulates one count update for each possible
annotation label. The post-update posterior entropy is averaged under the
current predicted label distribution. The normalized reduction is a
label-free value-of-information proxy.

The estimate is deliberately described as a proxy, not a calibrated forecast
of downstream accuracy. It is restricted to the existing sparse WSD model and
the queried lemma/POS pair. It does not imply transfer to unfamiliar lemmas.
The query's gold label is blanked before prediction and is never read by the
acquisition scorer.

The new policy is screened alongside the prior baselines. Its expected-value
weight is explicit and the previous evidence-aware policies remain intact.

## Repeat-evidence test

Held-out evaluation now reports each lemma/POS pair's training support and
groups pairs into support bands: unseen, 1-2, 3-5, and 6+ annotations.
For every band and pair, the report separates:

- top-1 accuracy across all examples;
- coverage (share with a prediction);
- selective accuracy (accuracy among answered examples).

This makes it possible to test whether additional observations improve
discrimination and reliability, rather than mistaking increased coverage for
better predictions. Per-pair results must be interpreted with their sample
sizes; sparse groups are descriptive, not conclusive.

## Decision criteria

A policy is not considered an improvement merely because top-1 accuracy rises.
The review must examine, at minimum:

1. paired held-out top-1 accuracy against the shared-bootstrap random baseline;
2. coverage and selective accuracy separately;
3. held-out accuracy and selective accuracy by training-support band;
4. per-lemma/POS sample sizes and outcomes;
5. whether repeated-pair acquisitions improve held-out sense discrimination
   without degrading selective reliability;
6. variation across the fixed seeds.

The development split alone is used to screen policy choices. The frozen test
split is evaluated only after policy selection at the predeclared checkpoint.
No gold labels may influence acquisition.

## Limitations

Expected entropy reduction assumes the current model posterior is informative;
miscalibration can make its estimated value misleading. The simulated update
is a local approximation to one additional annotation, not a complete
counterfactual retraining of WISE. The experiment remains a SemCor/WordNet
word-sense-disambiguation study, not evidence of broad natural-language
understanding or unfamiliar-domain semantic generalization.
