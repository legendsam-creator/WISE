# WISE semantic-role labeler v1

**Status:** first supervised research baseline; not a general semantic parser.

## Scope

The model learns PropBank/NomBank role labels from MASC-CONLL. It is a
multinomial Naive Bayes ranker over predicate/argument candidate features:
predicate and argument lemmas/POS, normalized grammatical-relation family,
distance, direction, and lexical/syntactic interactions. A no-role class
models dependency children that are not annotated as semantic arguments.

The model accepts only training-split sentences. The evaluation script trains
on document-disjoint MASC training documents and scores validation documents.
The reserved test split is counted but never used for fitting, tuning, or
selection.

## Important evaluation boundary

The first evaluation supplies gold predicate anchors and gold argument-span
heads, with dependency paths derived from the source dependency tree. It
therefore measures semantic-role classification conditional on predicate and
argument-span identification being correct. It does not measure predicate
detection, argument span recall, end-to-end argument discovery, or general
English understanding.

The model reports uncalibrated softmax-normalized scores. They are ranking
scores, not calibrated probabilities. Predictions remain candidates and are
never auto-accepted into `UtteranceMeaning`. Integrating them into the meaning
adapter requires a separate calibration and selective-risk study.

## Run

```bash
python -m benchmarks.evaluate_semantic_role_labeler_v1 \
  --archive masc-conll.zip \
  --report semantic-role-validation.json
```

Report exact role labels and confusion by role, including the no-role class.
Review macro F1 alongside per-role precision/recall; class imbalance makes
accuracy alone insufficient. A later gate must evaluate role predictions
using independently predicted predicates and argument boundaries, and test
cross-domain transfer beyond MASC.
