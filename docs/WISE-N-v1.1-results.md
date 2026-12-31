# WISE-N v1.1 results

**Status: corrected pinned evaluation completed on 2026-12-30.** The report artifact from GitHub Actions run 52687403773 was downloaded and inspected. Dataset revision: 94958ebe4ab780f71b185b8be505c1ef8e60dbd2 (MASSIVE 1.1, CC BY 4.0).

## Final held-out test results

| Metric | en-US | sw-KE |
|---|---:|---:|
| Intent accuracy | 60.22% | 59.75% |
| Intent macro-F1 | 58.53% | 60.13% |
| Intent coverage | 90.69% | 90.92% |
| Intent selective accuracy | 63.63% | 62.80% |
| Gold-span slot-type accuracy | 28.10% | 26.35% |
| Slot macro-F1 | 33.30% | 31.54% |
| Slot coverage | 87.35% | 87.89% |
| Slot selective accuracy | 30.42% | 28.81% |

The slot majority-label baselines were 14.78% for English and 14.60% for Kenyan Swahili. The intent majority baseline was 7.03% in both locales. WISE exceeds these simple baselines, but slot-type accuracy remains weak. Gold spans isolate phrases; this is not end-to-end slot-boundary detection.

## Incremental learning result

Adding the final 40% of training observations reduced accuracy on the same held-out test rows:

| Change after update | en-US | sw-KE |
|---|---:|---:|
| Intent accuracy | -0.94 pp | -1.61 pp |
| Slot-type accuracy | -0.71 pp | -2.07 pp |

Incremental accumulation is therefore not yet a demonstrated continual-learning solution. A future learner needs replay, consolidation, drift checks, or a validated update policy, and must show retention on held-out data.

## Cross-language diagnostic

Training on English and testing directly on Kenyan Swahili produced 9.89% intent accuracy at 50.24% coverage. This is weak transfer; the two locales should continue to be evaluated with their own supervised learning data.

## Resource and method notes

- Zero neural weights, pretrained models, embeddings, or external LLMs.
- The sparse learner's runtime implementation uses the Python standard library.
- Serialized intent memory was approximately 2.78 MiB (English) and 3.12 MiB (Swahili); slot memory was approximately 2.87 MiB and 3.20 MiB respectively.
- Benchmark process peak RSS was 183.51 MiB. The benchmark process had NumPy loaded, while Torch and TensorFlow were not loaded; this includes the evaluation environment and is not a standalone WISE deployment measurement.
- The complete GitHub Actions run took 53 minutes 38 seconds, including the repository suite, dataset evaluation, and report upload.

## Interpretation

The sparse classifier performs meaningfully above a majority-label baseline on this single-turn assistant-command dataset, but its slot accuracy and incremental retention need further work. MASSIVE does not measure open-domain conversation, arbitrary instruction-to-task execution, or general reasoning. These results are a language-learning diagnostic, not proof of general intelligence.

Reproduce using the pinned dataset and workflow described in docs/WISE-N-v1.1-design-and-evaluation.md.
