# WISE-N v0.7 — structural primitive discovery

## Research question

Can WISE infer the structural roles of previously opaque symbols from relational examples, then learn reusable concepts without relying on English-like ontology names?

## Non-neural design constraint

This stage adds no neural network, pretrained checkpoint, embeddings, tokenizer model, external LLM, or learned dense parameter matrix. It uses:
- finite symbol inventories;
- typed graph structure;
- bounded path enumeration;
- exact/greedy symbolic rule induction;
- deterministic opaque-symbol remapping.

The implementation adds no trainable parameters. Memory use grows with observed vocabulary and candidate paths, bounded by configured caps.

## Method

1. Observe labeled relational graph examples.
2. Discover which symbols occur in node-type, attribute, and edge-relation positions.
3. Build a deterministic, seeded opaque vocabulary that replaces human-readable symbols with randomized identifiers.
4. Train the existing bounded path inducer on the opaque graphs.
5. Evaluate on fresh graph IDs and distractor layouts transformed using the same inventory mapping.

The learner is not supplied with English names such as "connected_to" or "tree". The role inventory is inferred from graph positions. It is not supplied with the target path definition.

## Evaluation

Five seeds, three independent concepts per seed, 432 labeled examples per seed, and 384 held-out examples per seed (1,920 total). Report accuracy, balanced accuracy, induction time, inventory size and process RSS. CI applies a 2 GiB per-process virtual-address-space cap.

## What this does not prove

Opaque-token robustness is not semantic understanding. The system does not infer that two different symbols mean the same thing, translate prose into symbols, discover relation meanings from natural language, or invent new operators. It learns structural roles and task-specific path rules from labeled graph examples. The graph generator still uses a fixed hidden ontology, even though WISE sees randomized opaque labels.

This is a small symbolic research component, not frontier intelligence. Hosted x86-64 memory measurements are not a physical Raspberry Pi deployment test.
