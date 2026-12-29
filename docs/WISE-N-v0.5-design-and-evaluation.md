# WISE-N v0.5 — noisy and incomplete evidence

## Research question

Can WISE infer a compact relational concept when some labels are wrong, some labels are absent, and some relation evidence was not observed? Does the resulting learner generalize better than a stronger, independently implemented baseline trained on the same examples?

## Implemented changes

- PartiallyObservedExample distinguishes a known false relation from a relation that was not observed.
- Missing labels are represented as None and are excluded from supervised fitting.
- NoiseRobustInducer scores bounded conjunctions using balanced accuracy. It uses a three-valued conjunction: a known false predicate makes the rule false; all known true predicates make it true; otherwise the prediction is unknown.
- Candidate predicates are filtered by positive support and discrimination from negatives. A bounded search selects the shortest conjunction within a small tolerance of the best balanced-accuracy score.
- TernaryDecisionTree supplies a greedy Gini decision-tree baseline with true, false and unknown branches.
- Both methods receive the same examples and fixed primitive feature vocabulary.

## Benchmark protocol

Three seeds are evaluated at each of 1%, 5% and 10% requested label-noise rates. Each run uses:

- 80 positive examples and 20 near-miss negatives per required predicate;
- 12% independently masked relation evidence;
- 10% missing labels;
- a clean, complete held-out environment with different node identifiers and more distractors;
- a second held-out environment with 20% relation-evidence missingness.

The held-out sets are scored with the same evaluator. For predictions that abstain, balanced accuracy counts the unresolved case against the relevant class. Coverage and selective accuracy are also reported separately. This prevents a model from looking accurate merely by abstaining frequently.

## Important limitations

This is a controlled synthetic falsification experiment, not natural-language or real-world concept learning. The ontology is still fixed. The robust inducer searches conjunctions with one root type and one root attribute; it does not yet support disjunction, negation, recursive/multi-hop induction, unseen primitive meanings, or autonomous language grounding. The decision-tree implementation is one stronger baseline than entity-ID memorization, not a comprehensive comparison against ILP, Bayesian program learning or compact neural classifiers. The 2 GiB CI setting is a per-process virtual-address-space limit on a hosted x86-64 runner, not a physical Raspberry Pi memory limit.

## Reproduction

python -m pip install -r requirements.txt
python -m pytest -q
python -m benchmarks.robust_induction_benchmark
