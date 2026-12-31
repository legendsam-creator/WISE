# WISE-N v0.4 benchmark results

**GitHub Actions:** run 1, `52593741522` — completed successfully  
**Run page:** https://github.com/legendsam-creator/WISE/actions/runs/52593741522  
**Artifact:** `wise-n-v04-induction-report`

## Results

Three independent seeds (41, 73, 2026) were run. For each seed, WISE induced two concepts independently from positive/negative labeled graph examples, composed them into a third concept with no examples of that combination, and tested the composition in a changed synthetic environment.

| Metric | Result |
|---|---:|
| Independent seeds | 3 |
| Held-out examples | 600 |
| Correct classifications | 600 / 600 |
| Accuracy | 100% |
| Balanced accuracy | 100% |
| Precision | 100% |
| Recall | 100% |
| Specificity | 100% |
| Exact oracle rule recovery | 3 / 3 seeds |
| Training examples for composed concept | 0 |
| Mean concept-induction wall time | ~1.87 ms per seed |
| Mean held-out classification latency | ~0.0044 ms per entity |
| Peak process RSS | 35.76 MiB |

Per seed, WISE used 240 labeled examples to learn the two components (120 per component). The combined concept was composed from their learned rules and received zero training examples. It was evaluated on 60 positive and 140 negative entities in the shifted environment.

## What this establishes

In this controlled setting, WISE inferred exact conjunctive rules from positive and negative examples, combined two independently acquired concepts, and transferred the composition to examples with new entity IDs, more distractors and a changed distractor-edge distribution. An independent reference evaluator agreed with every prediction.

## What this does not establish

- This is **symbolic program induction over a fixed ontology**, not autonomous neural concept discovery.
- The data generator used a hidden oracle rule to construct labeled examples. WISE was not given the rule, but it was given clean, balanced near-miss examples.
- The concept vocabulary remained fixed: entity types, attributes and relations were not novel.
- The test environment changed identifiers and distractor patterns, but it was not a wholly new semantic domain.
- The concept grammar is conjunctive and one-hop. Disjunction, negation, noisy labels, multi-hop recursive induction and arbitrary natural-language descriptions are not supported yet.
- The baseline is deliberately weak identity memorization (balanced accuracy 50% on unseen IDs); this is not a comparison against a strong decision-tree, ILP, Bayesian program-learning or compact neural baseline.
- BitNet and small-language-model baselines were not included.
- Resource measurements are from a GitHub-hosted x86-64 runner. The job enforced a 2 GiB per-process virtual-address-space limit and recorded 35.76 MiB peak process RSS. This is not a physical Raspberry Pi measurement.

## Next falsification stage

1. Train/test with naturally distributed rather than balanced near-miss examples.
2. Introduce 1%, 5% and 10% noisy labels; add abstention and confidence calibration.
3. Compare against decision trees, inductive logic programming, Bayesian program learning and a compact neural classifier using identical train/test examples.
4. Hold out primitive relations and attribute combinations.
5. Expand from one-hop conjunctions to bounded recursive/multi-hop concepts.
6. Add natural-language example descriptions and test semantic parsing separately from rule induction.
7. Perform an actual Raspberry Pi 2 GB evaluation with a whole-device memory budget, energy measurement and thermal monitoring.
