# WISE semantic-role labeler v1

**Status:** first supervised research baseline plus an isolated predicate-level reranking experiment; not a general semantic parser.

## Scope

The baseline learns PropBank/NomBank role labels from MASC-CONLL. It is a multinomial Naive Bayes ranker over predicate/argument candidate features: predicate and argument lemmas/POS, normalized grammatical-relation family, distance, direction, and lexical/syntactic interactions. A no-role class models dependency children that are not annotated as semantic arguments.

The baseline accepts only training-split sentences. The evaluation script trains on document-disjoint MASC training documents and scores validation documents. The reserved test split is counted but never used for fitting, tuning, or selection.

## Important evaluation boundary

The evaluation supplies gold predicate anchors and gold argument-span heads, with dependency paths derived from the source dependency tree. It therefore measures semantic-role classification conditional on predicate and argument-span identification being correct. It does not measure predicate detection, argument span recall, end-to-end argument discovery, or general English understanding.

The baseline reports uncalibrated softmax-normalized scores. They are ranking scores, not calibrated probabilities. Predictions remain candidates and are never auto-accepted into `UtteranceMeaning`.

## First MASC validation result

The dependency-path baseline was evaluated on 148 validation sentences from six documents. Training used 1,946 sentences from 28 disjoint documents; 603 test sentences remained reserved.

| Measure | Validation result |
|---|---:|
| Candidate accuracy including NO_ROLE | 78.06% |
| Macro F1 across observed semantic roles | 48.73% |
| Correct candidate labels | 1,156 / 1,481 |
| Training candidate examples | 21,018 |
| Gold argument spans without a unique dependency head | 0 |
| Training/validation document overlap | 0 |

Frequent roles were substantially stronger than rare roles: A0 F1 78.90%, A1 75.64%, A2 69.37%, AM-TMP 72.57%, AM-MNR 81.08%, and SU 86.96%. The model did not correctly predict A3, AM-ADV, AM-DIR, AM-DIS or AM-NEG in this validation sample. The largest frequent confusion is A0 versus A1 (67 A0 instances predicted as A1), followed by A1 versus A0 (28) and A2 versus A1 (27).

This is a research baseline, not a deployable semantic-role system. It does not measure predicate detection, argument-boundary discovery, end-to-end meaning accuracy, calibration, or transfer to unrelated domains.

## Predicate-level structured assignment experiment

A separate experimental decoder was added without changing the baseline. For each predicate, it takes the baseline's candidate-level role rankings and reranks the complete candidate set using a training-only pairwise co-occurrence signal: which distinct semantic roles tend to appear together in annotated predicate argument sets. The signal is bounded PMI with smoothing; coordinate updates use the independent model's log scores as the unary term. The fixed pairwise weight is 0.25. No predicate roleset is used.

The decoder's fit method rejects any sentence outside the training split. The evaluator checks document separation, compares both methods on exactly the same validation predicate groups and candidates, and reports per-role precision/recall/F1, confusion, candidate accuracy, and macro role F1. The reserved test partition is counted but not evaluated.

This remains a conditional experiment: it inherits the gold predicate and argument-head candidate boundaries, and it is not connected to WISE's meaning graph or execution path. Its score is not calibrated and must not be treated as a probability or accepted meaning.

**Validation decision: reject the structured reranker.** On the same 1,481 candidate labels across 525 validation predicates, independent classification scored 78.055% candidate accuracy and 48.730% macro role F1. The structured reranker scored 78.055% accuracy and 48.573% macro role F1. It made no net candidate-correctness gain and reduced macro F1 by 0.157 percentage points. A0 and A1 F1 were unchanged; the A0-to-A1 and A1-to-A0 errors remained 67 and 28. A2 F1 rose by 0.257 points, but AM-LOC F1 fell by 2.299 points. The target A0/A1 ambiguity was not improved. Keep this implementation only as a reproducible negative experiment; do not integrate it or replace the independent baseline. The reserved 603-sentence test split remains untouched.


## Input-derived predicate and argument-span candidate experiment

The next evaluation removes gold argument heads and gold argument boundaries
from candidate construction. A POS-only detector proposes predicate tokens
(`V`, `VERB`, `AUX`, and Penn-style `VB*`). For each proposed predicate,
the candidate generator enumerates every contiguous span of one to five
tokens that does not contain the predicate. It uses no gold argument span,
gold dependency head, dependency relation, or dependency-path feature to
construct or score a candidate. Predicate lemma is approximated by the
observed token surface; gold rolesets are not used.

Training labels are assigned only after the candidate set exists: a generated
span receives its annotated semantic role only when its start and end exactly
match a MASC argument span for the same detected predicate. Other generated
spans receive `NO_ROLE`. POS-proposed non-predicate tokens are trained as
negative predicate candidates by giving their generated spans `NO_ROLE`.
The model is trained on training documents only.

Validation reports predicate detection precision/recall, the number of
generated spans, candidate classification metrics, and exact
predicate-role-span precision/recall/F1. Gold predicates missed by the POS
detector and gold argument spans longer than the candidate limit remain
false negatives in exact-span evaluation. The reported candidate coverage
upper bound makes the span-length restriction explicit.

This is a stronger candidate-discovery test than the original gold-head
evaluation, but it is not raw-text end-to-end parsing: it relies on the
corpus-provided POS tags. It also does not yet discover arbitrary
discontinuous arguments, spans longer than five tokens, or predicate senses.
Scores remain uncalibrated and are not automatically accepted into WISE's
meaning graph. The reserved test documents are counted but never evaluated.

**Initial validation result: reject the exhaustive-span classifier as a useful role model.** The POS detector proposed 340 predicates against 525 gold predicates (95.59% precision, 61.90% recall). It generated 28,036 spans. The candidate space covered 511 unique gold predicate-role spans (49.71% of the 1,028 annotated argument spans); 351 gold arguments belonged to missed predicates, and 44 annotations contained the predicate token. No gold span exceeded the five-token limit.

With a fixed uniform class prior to counter the 546,560-to-10,085 training imbalance between `NO_ROLE` and positive roles, the model achieved 94.93% candidate accuracy but only 0.45% conditional macro role F1. Exact predicate-role-span F1 was **3.40%** (20 correct of 664 predicted against 511 gold spans). It predicted only A0/A1 with any frequency; A2 and adjunct recall remained zero. The high candidate accuracy is dominated by the many negative span proposals and is not a useful semantic score. The balanced-prior adjustment did not solve the feature/generalization problem. Keep this as a negative baseline, not a WISE integration.

### Chart-parser phrase candidate follow-up

A second candidate source uses the WISE grammar chart parser rather than enumerating every contiguous span. The parser is induced from training documents only; its own lexical POS proposals identify predicate candidates, and its phrase forest proposes argument spans. The semantic-role classifier sees only these proposed spans and lexical/category/distance features. It does not receive gold argument boundaries, gold argument heads, gold dependency paths, or gold POS at validation inference. The bounded validation gate uses top-k 4, a 20,000-item chart budget, and an 80-token limit. Training and validation documents are disjoint; the 603-sentence test partition is reserved and was not used for training or selection.

**Completed validation result: reject this chart-phrase role model for integration.** On 148 validation sentences, the parser proposed 318 predicates against 525 gold predicates (84.91% precision, 51.43% recall; F1 64.06%). It generated 16,693 phrase-span candidates. The chart proposed 318 of 544 distinct gold predicate-role-span records in the exact-span accounting (58.46% coverage). The classifier achieved 81.28% candidate accuracy including `NO_ROLE`, but only 2.94% conditional macro role F1. Exact predicate-role-span performance was **173 / 1,923 / 544** (correct / predicted / gold): precision 9.00%, recall 31.80%, F1 **14.03%**. Macro exact role F1 was 3.90%. A0 and A1 accounted for nearly all correct predictions; most adjunct roles and SU had zero exact matches. The model over-predicted A0/A1 spans, so its recall gain came with very low precision.

The parser itself is the main operational limitation: only 35/148 validation sentences had complete parses (23.65%); 134 were truncated and 108 exhausted the chart budget. During training-candidate extraction, only 661/1,946 sentences had complete parses, with 1,285 parse failures and 8 token-limit skips. The model therefore learns from a restricted and biased subset of parser outputs. These results do not justify connecting it to WISE's meaning graph. Retain the implementation and report as a reproducible negative experiment, not as a semantic-role capability. Do not tune against the reserved test partition. The next useful research step is to improve chart coverage/completion and predicate recall independently, then rerun the same frozen role evaluation before changing the classifier.


### Exact Viterbi parser coverage follow-up

A separate MASC grammar-parser validation run evaluated exact Viterbi best derivations independently of the semantic-role classifier. It used the same 28 training documents and six document-disjoint validation documents (148 sentences), with no test documents used for training or selection. The exact Viterbi parser completed 138/148 validation sentences (93.24%); there were no chart-budget exhaustion or truncation events. For complete parses, its best-parse dependency-subtree span projection achieved 70.80% precision, 71.49% recall, and 71.14% F1 over 2,157 projected gold spans. The union of retained root-conditioned Viterbi states had 91.89% root-category candidate recall.

These span figures are **not independent constituency gold**: MASC-CONLL supplies CoNLL-2008 dependency annotations, and the projected phrase spans are derived from dependency subtrees. The relation audit also confirms that its legacy labels (for example, SBJ, OBJ, NMOD, SUB, and COORD) are not a UD relation inventory; UD-specific construction metrics are therefore not reported. This parser result supports better structural coverage than the bounded chart run, but does not establish semantic-role accuracy.

The exact Viterbi semantic-role evaluation was attempted after the bounded role evaluation. It entered the exact-Viterbi candidate-generation stage but hit the 45-minute GitHub Actions job timeout before producing a role report; downstream predicate-sense diagnostics, the aggregate semantic-role artifact, and that run's full regression step were consequently skipped. Do not interpret the cancellation as a model score or as a semantic-role regression. The separate grammar-parser workflow completed its full regression suite: **419 tests passed**. The grammar-composition workflow's complete regression suite also passed.

**Operational decision:** keep the bounded chart semantic-role result as the only completed parser-discovered role score (exact-span F1 14.03%, rejected for integration). Do not rerun the full exact-Viterbi role stage in the main 45-minute workflow. Exact Viterbi remains a promising parser candidate, but its semantic-role utility is unmeasured. A future role experiment should first use a deliberately bounded, document-disjoint training subset and a fixed validation protocol, report its sample size and runtime, and be treated as exploratory rather than directly comparable with the full-data bounded result. Keep the reserved test partition untouched.

### Bounded exact-Viterbi semantic-role follow-up

A bounded exploratory gate now evaluates the exact Viterbi parser on a
stable four-document subset of the 28 training documents, while retaining all
148 validation sentences from the same six document-disjoint validation
documents. The subset is selected by ascending SHA-256 of each training
document ID, with the ID as a deterministic tie-breaker; all sentences from
each selected document are retained. The report records the selected document
IDs, sentence count, and subset-selection policy. The reserved 603-sentence
test partition remains excluded.

This experiment is explicitly exploratory and is **not directly comparable**
with the full 28-document bounded-chart result. It tests whether exact parser
candidate extraction can be completed within a controlled CI budget and
whether its role predictions justify further work. The exact-Viterbi step has
a 12-minute step timeout and is isolated from the main bounded-chart result.
A timeout is an operational failure to measure, not a role-model score. No
integration decision may be based on parser completion alone: compare exact
predicate-role-span precision/recall/F1, predicate detection, candidate
coverage, training parse coverage, and runtime. Keep the full-data conditional
baseline and the bounded-chart negative result unchanged.

## Earlier rejected experiments

A simple predicate-sense Naive Bayes baseline achieved 27.24% top-1 accuracy and 7.28% macro F1 over 525 validation predicates. Although 87.81% of validation predicate-sense instances had an exact lemma/roleset pair represented in training, accuracy on seen pairs was only 31.02%; unseen-sense accuracy was 0%. It is not used to condition semantic-role predictions.

Three governor-context variants were tested against the original candidate feature baseline:

| Variant | Candidate accuracy | Macro role F1 |
|---|---:|---:|
| Original baseline | 78.06% | 48.73% |
| Governor lexical/POS/relation context | 77.45% | 48.09% |
| Reduced governor POS/relation context | 76.77% | 48.23% |
| Governor sibling-frame context | 77.58% | 48.95% |

The sibling-frame variant did not solve the target errors: A0 F1 fell from 78.90% to 75.67%, A2 F1 fell from 69.37% to 67.88%, and A0/A1 swaps rose from 95 to 110. Candidate accuracy also fell by 0.48 percentage points. All three variants were rejected and the baseline restored.

## Run

```bash
python -m benchmarks.evaluate_semantic_role_labeler_v1 \
  --archive masc-conll.zip \
  --report semantic-role-validation.json

python -m benchmarks.evaluate_semantic_role_decoder_v1 \
  --archive masc-conll.zip \
  --report predicate-role-decoder-validation.json
```

The input-derived candidate experiment must be evaluated on validation before any tuning. Any future gate must also evaluate raw-text POS tagging and transfer beyond MASC. PUD/test partitions remain sealed until the relevant model and selection criteria are frozen.
