# WISE-N v1.4 — research results

**Branch:** \`research/v1.4-generalisation-and-logic\`  
**Validated commit:** \`4cf2a13c77c19aa5e0f0c69dfd2075f1945d7fca\`  
**GitHub Actions run:** https://github.com/legendsam-creator/WISE/actions/runs/52704592848  
**Overall run status:** success

## 1. Full repository regression

- **125 tests passed** in 9.74 seconds.
- Regression ran under a 2 GiB per-process virtual-memory cap.
- Tests include the existing releases, v1.3 integration, Boolean logic interpretation, new-concept induction, candidate operator discovery and promotion gates, CLINC audit plumbing, and sparse predictor equivalence.

The sparse TF-IDF classifier was optimized with a lazily built feature-to-class inverted index and cached class norms. The cache is invalidated on every incremental observation and rebuilt after deserialization. Tests compare its predictions and score values against the previous direct cosine computation.

## 2. Held-out Boolean reasoning

The 20-shard benchmark covered 400 project-authored held-out tasks across two graph environments.

| Metric | Result |
|---|---:|
| Exact semantic frames | 400/400 (100%) |
| Independent reference answer matches | 400/400 (100%) |
| Verified executions | 400/400 (100%) |
| Campus cases | 200 |
| Aviation cases | 200 |
| AND cases | 134 |
| OR cases | 133 |
| NOT cases | 133 |
| Unknown concept control | Abstained in all shards |
| Maximum process RSS | 21.95 MiB |
| Mean end-to-end task time | 1.39 ms |
| Maximum serialized verified-memory size | 18,968 bytes |

There were zero complete-query training examples. The primitive lexical associations were separately supervised. This is a strong controlled-grammar composition result, but the prompts and task environments are project-authored and the vocabulary is known to the interpreter. It is not an independent human instruction benchmark.

## 3. Independent human-authored language evaluation — CLINC150

The workflow downloaded the pinned CLINC150 corpus from repository commit \`828f8093932c8fe6ca7936c3d2e52903b1c523de\`. The repository's LICENSE file specifies **CC BY 3.0**.

The model is WISE's sparse, non-neural intent learner. It has zero trainable neural parameters and uses no pretrained model.

Training excluded the complete \`auto_and_commute\` and \`travel\` domains:

| Split | Examples |
|---|---:|
| Training, 120 known intents | 12,000 |
| Seen-domain validation | 2,400 |
| Held-out-domain validation | 600 |
| Out-of-scope validation | 100 |
| Seen-domain test | 3,600 |
| Held-out-domain test | 900 |
| Out-of-scope test | 1,000 |

The acceptance threshold was calibrated only on the separate OOS validation split, with a target OOS false-accept rate of 5%. Held-out-domain validation rows were not used to select this threshold.

| Evaluation | Result |
|---|---:|
| Seen-domain raw intent accuracy | 87.28% |
| Seen-domain coverage | 80.22% |
| Accuracy among accepted seen-domain predictions | 92.94% |
| Held-out-domain false-accept rate | 11.67% (105/900) |
| Held-out-domain rejection rate | 88.33% |
| OOS test false-accept rate | 6.50% (65/1,000) |
| OOS test rejection rate | 93.50% |
| Majority-label baseline on the training distribution | 0.83% |
| Serialized sparse memory | 2,942,222 bytes |
| External evaluation elapsed time | 4.61 seconds |

**Interpretation:** the sparse classifier has useful intent-level performance on its seen domains and a large gap over the majority baseline. Its open-set behaviour is not yet good enough to claim robust unfamiliar-domain understanding: it accepts 11.67% of examples from the two completely held-out domains and 6.50% of the separate OOS test examples at the chosen threshold. Some unfamiliar utterances are still forced into known intent classes. Do not hide this result behind the 92.94% selective accuracy.

This benchmark evaluates utterance-level intent classification and abstention only. It does not test full semantic-frame interpretation, planning, graph reasoning or tool execution on those CLINC utterances.

## 4. New-concept and operator-discovery tests

The v1.4 concept learner induces bounded typed relational concepts from labeled positive and negative graph examples. Tests use invented identifiers and feature names not present in the previous WISE vocabulary, including \`aerostat\`, \`flightworthy\`, \`serviced_through\`, and \`certified_team\`.

Candidate reasoning operators are mined from source-target demonstrations and contrastive counterexamples. They remain non-executable hypotheses until a separate validation split covers positive cases and rejects counterexamples. Promotion requires a validation certificate issued by the same discovery instance. A separate held-out split checks the promoted operator.

The tests verify:
- learning a concept without a supplied target definition;
- rejecting concepts that fail validation;
- discovering a path operator from examples;
- withholding execution until validation passes;
- rejecting a false-positive counterexample;
- rejecting manually forged or cross-instance validation certificates;
- checking the promoted operator on held-out examples.

These are reproducible graph program-induction experiments, not an open-ended natural-language-to-program learner. Operators are limited to typed graph paths; arbitrary code synthesis, general-purpose planning, and autonomous action are not implemented.

## 5. Release assessment

**Validated within scope:** the v1.4 software integration, regression tests, bounded Boolean query composition, the synthetic two-domain execution benchmark, the example-driven concept/operator workflow, and the CLINC150 intent-level audit.

**Not established:** unrestricted NLU, open-domain conversation, general intelligence, discovery of arbitrary reasoning programs, general task execution in real environments, or operation within 2 GB of physical RAM. The 2 GiB constraint in CI is a virtual-memory limit, not a physical-device test.

## 6. Next research gates

1. Improve open-set and domain-shift detection using validation-only calibration, unknown-intent discovery, and stronger comparisons against non-neural baselines.
2. Collect independently authored task instructions and score exact semantic structures—not only intent labels.
3. Extend concept learning to noisy, incomplete, contradictory examples and to unseen graph schemas.
4. Expand operator discovery beyond typed paths to composable transformations with explicit preconditions and predicted effects.
5. Test concept and operator proposals on independently authored counterexamples and multiple held-out environments.
6. Add a real read-only environment adapter with independently checked postconditions.
7. Measure physical RAM, start-up time and continual-learning retention on the low-memory target device.

The results above are tied to this exact commit, corpus revision, task split, interpreter grammar and resource configuration.
