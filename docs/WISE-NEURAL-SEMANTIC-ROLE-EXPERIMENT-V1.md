# WISE neural semantic-role experiment v1

**Status:** first contextual neural research prototype; not integrated into accepted meaning and not a general semantic parser.

## Placement in WISE

This experiment is part of the existing research/grammar-chart-parser-v1 research line. It does not create a separate product architecture or impose deployment limits on research.

The project-wide target remains a broadly capable AI whose final inference runtime can operate locally on a Raspberry Pi with 2 GiB installed RAM. That constraint applies to the final deployed model and runtime only. Development, data preparation, training, evaluation and research may use available CPU/GPU/TPU resources.

Kaggle GPU is the recommended first training environment. TPU is not required for this PyTorch prototype. No Kaggle run has been claimed by adding the notebook.

## Experiment

The first contextual model uses a pretrained MiniLM-class encoder and a predicate-conditioned span classifier. It encodes a sentence once, then represents each candidate argument span using:

- contextual predicate token state;
- candidate start and end token states;
- mean-pooled span state;
- a small span-width embedding.

The classifier predicts PropBank/NomBank roles plus __NO_ROLE__. Training retains all positive argument spans and uses deterministic negative sampling. The negative sampling ratio is recorded.

## Evaluation boundary

This first gate deliberately conditions on gold predicate anchors to isolate the contextual role/span decision. It generates argument spans from token positions rather than gold argument boundaries, but does not measure predicate discovery. It is not raw-text end-to-end SRL. The corpus POS tags are not needed by this prototype.

Training and validation remain document-disjoint. The reserved test split is counted but never used for fitting, tuning or model selection. Sentences truncated by the configured encoder length are skipped and reported. The initial default is 128 wordpieces and a maximum candidate span width of five words.

Report exact predicate-role-span precision/recall/F1, per-role metrics, document split sizes, skipped long sentences, runtime, and checkpoint size. Scores are uncalibrated ranking outputs. No threshold is auto-selected and no prediction is auto-accepted.

## Files

- wise_n/neural_semantic_role_span_v1.py — contextual encoder adapter and span head.
- benchmarks/train_neural_semantic_role_span_v1.py — document-disjoint training/evaluation CLI.
- notebooks/WISE-Neural-SRL-Kaggle-GPU-v1.ipynb — Kaggle GPU entry point.
- tests/test_neural_semantic_role_span_v1.py — candidate and negative-sampling tests.

## Promotion gates

1. Run tests and inspect the training/evaluation implementation.
2. Execute the Kaggle notebook on the licensed MASC-CONLL input.
3. Compare with the current NB and grammar-derived baselines on the same six validation documents, while clearly separating conditional and end-to-end metrics.
4. Investigate role-span precision, false-positive ratio, rare-role performance and unseen predicates.
5. Add predicate detection and raw-text POS/tagging as separate end-to-end gates.
6. Calibrate and define abstention on validation only.
7. Export and profile CPU/INT8 inference on actual Raspberry Pi hardware against the final 2 GiB installed-RAM budget.

Passing the conditional role experiment does not itself establish general English understanding or frontier-level intelligence.
