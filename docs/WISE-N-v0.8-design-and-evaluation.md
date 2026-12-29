# WISE-N v0.8 — bounded behavioral relation-equivalence discovery

## Research question

Can WISE infer that several opaque relation labels are behaviorally interchangeable from their observed structural contexts, without receiving a synonym dictionary or a neural language model?

## Non-neural design constraint

v0.8 adds no neural network, trainable parameters, embeddings, tokenizer model, pretrained checkpoint, external LLM, or dense trainable matrix. The learner uses:
- finite relation inventories;
- bounded root-relative typed edge-context signatures;
- class-conditioned occurrence profiles;
- cosine similarity with per-class prevalence checks;
- deterministic complete-link clustering;
- explicit canonicalization into compact relation IDs.

Search is bounded by maximum graph depth, a maximum relation vocabulary, a maximum context vocabulary per relation, and a fixed pair-comparison budget.

## Method

1. Receive labeled, partially observed relational examples.
2. Ignore examples with missing labels for label-conditioned profiling.
3. Exclude relation evidence marked unknown; it is not treated as a false observation.
4. For each relation, count root-relative source and target type/attribute contexts, separated by positive and negative labels.
5. Compare profiles using context-distribution similarity and per-class occurrence-rate tolerances.
6. Merge relations only when every cross-pair in the proposed group clears the threshold (complete-link clustering).
7. Canonicalize discovered groups and pass the resulting graphs to the existing v0.6 bounded symbolic path inducer.
8. Evaluate alias-pair precision/recall and downstream transfer on fresh held-out graphs.

## Falsification design

The synthetic fixture replaces one underlying relation with three opaque aliases selected independently across examples. A fourth relation has the same typed endpoint context but a different positive/negative occurrence profile; it is a hard negative for contextual clustering. Training observations contain 8% unknown relation evidence, 4% label noise, and 4% missing labels. The benchmark uses five seeds and independent held-out worlds.

The expected equivalence pairs are known only to the benchmark evaluator, not the inducer. The benchmark also records whether the downstream path learner succeeds without canonicalization.

## What this does not prove

The method discovers **observational equivalence within sampled contexts**, not unrestricted semantic synonymy. Two unrelated relations that are indistinguishable across the observed contexts can be merged; distribution shift or new contexts may break the equivalence. This is not natural-language grounding, translation, novel operator invention, or general intelligence.

The generator uses a fixed hidden task rule and synthetic graphs. Hosted x86-64 process RSS and a 2 GiB per-process virtual-address-space cap are not a physical Raspberry Pi whole-device memory test.
