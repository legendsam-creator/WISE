# WISE-N v1.3 end-to-end results

**Status: complete — GitHub Actions run 52698369412 passed on 2026-12-30.**

## Validation

- Full regression suite: **102 passed in 18.58 seconds** under a 2 GiB per-process virtual-memory cap.
- Parallel benchmark: **20/20 shards passed**, each with 20 tasks.
- Held-out instructions: **400**.
- Distinct semantic task compositions: **397**.
- Complete-query training examples: **0**. The interpreter did receive lexical alias examples, so this is compositional generalisation from known primitive meanings, not zero-shot learning from no data.

## Measured results

| Metric | Result |
|---|---:|
| Exact SemanticFrame construction | 400/400 (100%) |
| Answer matches independent reference | 400/400 (100%) |
| Verified executions | 400/400 (100%) |
| Verified-memory replay | 20/20 shards passed |
| Unknown-content abstention | 20/20 shards passed |
| Maximum serialized episodic memory | 17,444 bytes |
| Maximum shard process RSS | 22.12 MiB |
| Mean end-to-end time per task | 3.27 ms |
| Complete workflow wall time | 1 minute 31 seconds |

The benchmark uses a fixed lexical inventory and controlled grammar to compose two- and three-relation tasks over fresh randomized relational Worlds. All task answers are compared with an independent reference evaluator. The memory replay path rechecks a retrieved answer against the reference evaluator before returning it.

## Parallel runner configuration

The v1.3 workflow uses a 20-element matrix and sets max-parallel to 20. It uploads one report per shard, then validates the complete set before aggregating all 400 cases. The actual schedule is subject to the account-wide GitHub Actions concurrency limit and other running workflows.

## Interpretation and limitations

The result demonstrates a functioning integration for the tested bounded environment: contextual language interpretation, shared semantic representation, task/world-bound persistent memory, cost-ordered symbolic planning, execution and independent checking work together on held-out compositions.

It does **not** demonstrate unrestricted natural-language understanding, unknown primitive discovery, broad real-world planning, open-domain conversation or frontier-level intelligence. The task generator and test grammar are project-authored, the primitive meanings are known to the learner, and the environment is synthetic. Independent human-authored instructions, unfamiliar domains and a physical 2 GB device test remain mandatory next gates.

The measured 22.12 MiB is process RSS for the benchmark runner under a 2 GiB virtual-memory cap. It is not a whole-device physical RAM measurement and does not include a long-running service, large external knowledge store or concurrent workloads.

Reproduce with the workflow at .github/workflows/wise-n-v13-end-to-end.yml.
