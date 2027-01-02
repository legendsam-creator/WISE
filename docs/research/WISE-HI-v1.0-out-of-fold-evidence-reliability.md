# WISE-HI v1.0: out-of-fold evidence reliability learning

## Motivation

WISE-HI v0.3–v0.9 established that contextual structural evidence is informative in post-hoc slices, but a uniform additive reranker is not useful enough:

- v0.4 improved exploratory top-1 accuracy by 0.330 percentage points, but calibration worsened.
- v0.5 and v0.6 selected feedback weight 0.0 under calibration-first selection.
- v0.7 showed strong rank- and feature-family variation in evidence reliability.
- v0.8 reproduced those diagnostics on development data without using frozen-test labels.
- v0.9's rank-aware contradiction-only gate selected weight 0.0; test predictions remained identical to baseline.

The next hypothesis is not that stronger evidence should receive a larger fixed bonus. It is that candidate-level evidence reliability must be estimated from examples that are independent of the evidence index that generated them.

## Proposed experiment

Train a small candidate-correctness model using **document-grouped out-of-fold (OOF) evidence examples** from the training partition.

For each training fold:

1. Hold out complete source documents as the OOF target fold.
2. Fit the sparse WSD candidate model on the other training folds only.
3. Fit the structural context-relation index on those same other folds only.
4. Generate baseline candidate rankings and relation features for the held-out fold.
5. Label each candidate as correct/incorrect using the held-out training annotation, solely as the supervised target.
6. Discard fold-local models/indexes after extracting aggregate numerical feature rows.

After all folds, fit the reliability estimator on OOF feature rows and training-only correctness targets. The reliability estimator must never see in-fold evidence for the examples it is trained to score.

Then:

- Fit the ordinary WSD model and relation index on the complete training partition.
- Generate features on development documents; select model/calibration hyperparameters there.
- Freeze the selected configuration.
- Evaluate the test partition exactly once.
- Do not use test labels for feature design, threshold selection, or debugging.

## Candidate feature schema (initial, fixed before test)

Candidate features should be numeric, bounded, and source-text-free:

- Baseline candidate probability and log probability.
- Baseline rank and normalized rank.
- Top-candidate probability margin.
- Candidate-set size.
- Support and contradiction relation counts.
- Maximum distinct-document evidence count by relation type.
- Aggregated support/contradiction strength using log(1 + document count).
- Counts by evidence family: syntax, verb relation, phrase, other.
- Evidence balance and whether the candidate is baseline rank 1.

No raw sentence, token, lemma, or source document identifier is a model feature. Document IDs are used only to enforce fold grouping and are not retained in model rows.

## Learning and runtime options

Start with a regularized logistic model as a transparent, low-complexity baseline. Compare it against a monotonic hand-scored calibration baseline. If useful, evaluate a small gradient-boosted or neural tabular model as a separate research arm.

Development and training compute are unrestricted. Use GPU/TPU acceleration for neural or large-scale training when it materially improves throughput; use CPU for sparse indexing, feature extraction, and small logistic models when that is more efficient. Do not cap research memory or compute to the final deployment budget.

The final deployed WISE runtime alone must be profiled and optimized to fit a device with 2 GiB installed memory. Model distillation, quantization, pruning, and compact feature storage belong after evidence of research value.

## Leakage and validity gates

- Fold assignment is deterministic and grouped by source document, never by individual token.
- Each OOF example's baseline model and evidence index exclude its entire source document.
- The OOF correctness target is not included in its feature vector.
- Development data is used for model selection and calibration only.
- Test data is evaluated once after the design is frozen.
- Compare against the exact same baseline, with paired document-cluster bootstrap confidence intervals.
- Report top-1 accuracy, MRR, NLL, Brier score, ECE, coverage, selective risk, and candidate-set coverage.
- Include a shuffled-target control and a no-evidence feature ablation.
- Preserve aggregate-only artifacts; do not emit source text or token-level records.

## Success criteria

Do not adopt the reliability model unless it improves a predeclared primary metric with a paired document-cluster 95% interval excluding zero, while avoiding material regressions in NLL, Brier score, ECE, coverage, and selective risk. A better ranking alone is insufficient if confidence quality deteriorates.

If no candidate reliability model beats baseline under these gates, retain baseline ranking and redirect research toward candidate generation, syntactic parsing, or semantic-role evidence quality rather than increasing feedback weights.

## Current status

Implemented in this branch:

- Deterministic document-grouped fold assignment helper.
- Source-text-free candidate evidence feature extraction.
- L2-regularized logistic reliability estimator using NumPy.
- Unit tests for fold stability, feature extraction, invalid inputs, and model fitting.

Not yet implemented: the five-fold out-of-fold SemCor dataset builder, end-to-end model selection, shuffled-target control, and benchmark integration. The estimator must not be used for WISE inference until those stages and leakage checks pass. The v0.9 result is recorded in PR #32; that PR remains draft and unmerged.
