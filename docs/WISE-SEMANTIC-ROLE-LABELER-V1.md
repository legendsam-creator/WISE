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

## First MASC validation result

Run #100 evaluated the dependency-path version on 148 validation sentences
from six documents. Training used 1,946 sentences from 28 disjoint documents;
603 test sentences remained reserved.

| Measure | Validation result |
|---|---:|
| Candidate accuracy including NO_ROLE | 78.06% |
| Macro F1 across observed semantic roles | 48.73% |
| Correct candidate labels | 1,156 / 1,481 |
| Training candidate examples | 21,018 |
| Gold argument spans without a unique dependency head | 0 |
| Training/validation document overlap | 0 |

Frequent roles were substantially stronger than rare roles: A0 F1 78.90%,
A1 75.64%, A2 69.37%, AM-TMP 72.57%, AM-MNR 81.08%, and SU 86.96%.
The model did not correctly predict A3, AM-ADV, AM-DIR, AM-DIS or AM-NEG
in this validation sample. The largest frequent confusion is A0 versus A1
(67 A0 instances predicted as A1), followed by A1 versus A0 (28) and A2
versus A1 (27).

The earlier direct-child-only experiment scored 77.81% candidate accuracy
and 29.43% macro F1, but it excluded many non-direct-child gold arguments.
The candidate set changed in the dependency-path experiment, so these two
macro-F1 values are not a controlled apples-to-apples model comparison.
The new result is the more complete conditional evaluation.

This is a useful first baseline, not yet a deployable semantic-role system.
Scores are uncalibrated, role predictions remain candidates, and the
evaluation uses gold predicate anchors and gold argument-span heads. It does
not measure predicate detection, argument-boundary discovery, end-to-end
meaning accuracy, or transfer to unrelated domains.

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
