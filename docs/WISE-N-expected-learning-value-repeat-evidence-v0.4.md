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
of downstream accuracy. Its current posterior is calculated over the full
WordNet candidate inventory, including senses without fitted examples, and it
simulates one local sparse-NB update for each possible observed label. It is
restricted to the existing sparse WSD model and the queried lemma/POS pair. It does not imply transfer to unfamiliar lemmas.
The query's gold label is blanked before prediction and is never read by the
acquisition scorer.

The new policy is screened alongside the prior baselines. Its expected-value
weight is explicit and the previous evidence-aware policies remain intact.

## Controlled repeat intervention

The experiment includes three predeclared arms:

1. `evidence_aware_hybrid`: the v0.3 evidence-deficit and uncertainty baseline.
2. `expected_information_gain`: the expected entropy-reduction score, without a repeat quota.
3. `controlled_repeat_information_gain`: the same information-gain score, with 30% of each newly acquired batch reserved for lemma/POS pairs already represented in the fitted bootstrap model.

The repeat quota is applied only to pairs already present before that acquisition batch begins. Each batch is then fitted before the next one is selected. This distinguishes a controlled revisit intervention from merely counting repeated labels that happened to occur in the query pool. Within-batch marginal value is discounted for already provisionally selected examples from the same pair.

All three policies share seed-specific random bootstraps and are evaluated against the corresponding matched random arm. The three policies are predeclared and all are evaluated at the same frozen-test checkpoint; test outcomes are not used to select a policy.

## Repeat-evidence test

Held-out evaluation reports each lemma/POS pair's training support and
groups pairs into support bands: unseen, 1-2, 3-5, and 6+ annotations. Every
predeclared policy reports support-band metrics for both adaptive and matched
random arms, plus the actual acquisition share for previously seen pairs.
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
