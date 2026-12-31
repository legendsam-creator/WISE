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


## Predicate-sense error diagnosis

Workflow run 52999998974 added validation-only aggregate diagnostics grouped by predicate
lemma/roleset and dependency path. Gold rolesets were used only to group
errors after prediction; they were not supplied to the role classifier.
The reserved test split remained untouched.

A simple predicate-sense Naive Bayes baseline using the predicate lemma,
nearby lexical/POS context, and local dependency context achieved 27.24%
top-1 accuracy and 7.28% macro F1 over 525 validation predicates. Although
87.81% of validation predicate-sense instances had an exact lemma/roleset
pair represented in training, accuracy on those seen pairs was only 31.02%.
The 64 unseen sense instances scored 0%. This baseline is not reliable enough
to condition semantic-role predictions. The apparent training coverage must
not be mistaken for successful sense disambiguation.

The largest dependency-path error bucket was `DOWN:NMOD`:
100 errors, including 35 A0/A1 swaps. `support.01` had nine
candidate errors, seven of them A0/A1 swaps; `success.01`
had four? [corrected below: five errors, all five A0/A1 swaps]. Other large
predicate buckets included `help` (15 errors), `be`
(14), and `zip` (12). These are diagnostic clusters, not
proof that a roleset-specific rule will generalize.

**Decision:** do not add gold-roleset conditioning to the role model and do
not use the current sense predictor at inference. The next model experiment
should target the structural A0/A1 ambiguity around nominal modifiers and
longer dependency paths, using features available at inference and document-
held-out validation. Any candidate change must beat the current 48.73% macro
role F1 without sacrificing role coverage; PUD/test remains sealed.


## Governor-context feature experiments and decision

Three validation-only variants were tested against the original candidate
feature baseline. All used the same MASC document-disjoint train/validation
split; the reserved test split was not used.

| Variant | Candidate accuracy | Macro role F1 |
|---|---:|---:|
| Original baseline | 78.06% | 48.73% |
| Governor lexical/POS/relation context | 77.45% | 48.09% |
| Reduced governor POS/relation context | 76.77% | 48.23% |
| Governor sibling-frame context | 77.58% | 48.95% |

The sibling-frame variant produced a small macro-F1 increase, but it did not
solve the target errors: A0 F1 fell from 78.90% to 75.67%, A2 F1 fell from
69.37% to 67.88%, and A0/A1 swaps rose from 95 to 110. Candidate accuracy
also fell by 0.48 percentage points. The other two variants regressed on both
headline metrics.

**Decision:** reject all governor-context variants and restore the original
candidate feature model. The validation evidence does not support keeping
these changes. The corrected candidate builder and experimental tests were
also removed. The next research direction should be a genuinely predicate-
level model or a better argument-candidate representation, not further
addition of sparse local governor features. Continue to preserve the current
baseline as the comparator and keep test partitions sealed.
