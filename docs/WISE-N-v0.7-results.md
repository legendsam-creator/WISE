# WISE-N v0.7 results

**Status: validated by GitHub Actions.**

- Validation commit: `1fed0eb93a6c3e27a2041e01ced472c07f1dccd2`
- Pull-request workflow run: [52603441097](https://github.com/legendsam-creator/WISE/actions/runs/52603441097)
- Full repository test suite: passed under a 2 GiB per-process virtual-address-space limit.
- Structural primitive-discovery benchmark: passed; report artifact: `wise-n-v07-primitive-discovery-report`.

## Benchmark results

Five independent seeds (17, 31, 59, 83, 127) were run. Each seed used 432 labeled training examples and 384 held-out examples across three component concepts.

| Measure | Result |
|---|---:|
| Held-out examples | 1,920 |
| Mean accuracy | 100% |
| Mean balanced accuracy | 100% |
| Precision / recall | 100% / 100% |
| Exact training fit | 5 of 5 seeds |
| Mean induction time | 4.584 ms |
| Peak process RSS | 39.49 MiB |
| Discovered inventory | 6 node types, 4 attributes, 6 relations |

Every seed classified all 384 held-out examples correctly (192 positive and 192 negative). No false positives or false negatives were observed in this benchmark.

## Interpretation and limits

The measured result supports a narrow claim: WISE can identify which observed symbols occupy node-type, node-attribute, and edge-relation positions, remap them to opaque identifiers, and preserve the existing bounded symbolic path-learning behavior on this synthetic test.

It does **not** establish semantic understanding, synonym discovery, natural-language grounding, novel operator invention, or general intelligence. The synthetic graph generator uses a fixed hidden ontology; held-out examples vary graph identifiers and distractor layouts but retain the same underlying task rules and symbol inventory.

The 39.49 MiB RSS value is for a hosted Linux x86-64 process. The 2 GiB CI setting is a per-process virtual-address-space cap, not a physical-memory cap on an entire Raspberry Pi. No physical Raspberry Pi benchmark was performed.

No neural model, pretrained checkpoint, embedding model, tokenizer model, external LLM, or trainable dense parameter matrix was added in v0.7. The stage remains finite-vocabulary, bounded symbolic processing.
