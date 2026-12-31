# WISE-N v0.8 results

**Status: validated by GitHub Actions.**

- Validated commit: `a20970966f4d89934c2b3bde5b098693be266e34`
- Workflow run: [52606023076](https://github.com/legendsam-creator/WISE/actions/runs/52606023076)
- Full repository tests: **48 passed** under a 2 GiB per-process virtual-address-space limit.
- Behavioral-equivalence benchmark: passed and uploaded as `wise-n-v08-behavioral-equivalence-report`.

## Benchmark results

Five seeds (19, 37, 61, 89, 131), each with 144 training examples and 128 held-out examples. Total: 720 training examples and 640 held-out examples.

| Measure | Result |
|---|---:|
| Alias groups recovered | 5 / 5 seeds |
| Alias-pair precision | 100% |
| Alias-pair recall | 100% |
| False alias merges | 0 |
| Missed alias pairs | 0 |
| Downstream held-out accuracy | 100% |
| Downstream balanced accuracy | 100% |
| Held-out errors | 0 / 640 |
| Mean relation-equivalence discovery | 1.382 ms |
| Mean downstream concept induction | 2.737 ms |
| Peak process RSS | 35.98 MiB |

All three expected alias pairs were recovered in each seed. No decoy relation was merged into the alias group. After canonicalization, the existing bounded path inducer achieved 128/128 correct answers in each held-out seed (64 positive and 64 negative). The same inducer failed to fit the task on the raw alias-labeled training data in all five seeds, so alias canonicalization was necessary in this controlled fixture.

## Evidence conditions

The benchmark used:
- 8% requested unknown relation-evidence masking;
- 4% label noise;
- 4% missing labels;
- three opaque aliases for one fixture relation;
- a same-context decoy relation with a distinct class-conditional occurrence rate;
- fresh held-out graph identifiers and distractor layouts.

The fixture counterbalances alias appearances separately within positive and negative examples, so the experiment tests equivalence rather than random alias-frequency imbalance.

## Interpretation and limitations

This supports a narrow claim: WISE identified relation labels with matching observed root-relative typed-context profiles and class-conditioned occurrence rates, grouped them without merging the decoy, and enabled existing symbolic induction to generalize to held-out synthetic examples.

It does **not** prove unrestricted semantic synonymy, natural-language understanding, or general intelligence. It demonstrates observational equivalence only over the sampled typed contexts. Other relations may appear equivalent in this sample but diverge in unseen contexts or after distribution shift. The synthetic data fixture supplies one hidden canonical relation with aliases; it is not open-ended primitive invention.

The peak RSS is a hosted Linux x86-64 process measurement. The 2 GiB CI setting is a per-process virtual-address-space cap, not a physical Raspberry Pi whole-device memory test. No physical Raspberry Pi run was performed.

No neural model, trainable parameter matrix, embeddings, tokenizer model, pretrained checkpoint, or external LLM was added in v0.8. The new discovery layer is bounded, finite-vocabulary symbolic processing.
