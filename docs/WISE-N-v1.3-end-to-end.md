# WISE-N v1.3 — end-to-end bounded agent integration

**Status:** research implementation and benchmark gate. This release is not evidence of frontier-level intelligence.

## Objective

Connect the contextual language interpreter, versioned SemanticFrame, persistent verified memory, typed symbolic query planner, read-only World executor, and independent reference evaluator into one measurable pipeline.

The request lifecycle is:

1. Interpret text into a validated SemanticFrame with source evidence and confidence.
2. Reject unsupported, classification-only, or low-confidence frames.
3. Fingerprint the complete read-only World and retrieve only task-and-world-specific verified memory.
4. Compile a deterministic execution plan. For relational queries, estimate predicate selectivity and run restrictive filters first.
5. Execute a bounded typed query or previously induced symbolic rule.
6. Independently evaluate the result with the reference implementation.
7. Persist the result only when execution and reference evaluation agree.
8. Return phase timings and a structured execution trace.

## Safety and correctness boundaries

- Only WISE ConceptQuery and bounded SymbolicRule frames can execute.
- Intent/slot classifications and symbolic-discovery artifacts remain non-executable.
- Only read-only relational World operations are supported. No real-world side effects are performed.
- Memory is keyed by semantic-task digest and complete World fingerprint, so changed facts cannot reuse old answers.
- Persistent records are versioned, checksummed, bounded by entry count, and written using atomic replacement.
- Cache hits are independently rechecked before being returned.
- Plans are bound to task and World digests; stale plans and plans with filters that differ from the semantic task are rejected.
- The reference evaluator is independent of the query planner's execution path.

## Unfamiliar-task benchmark

The v1.3 benchmark creates 400 held-out instructions across 20 independent shards. It supplies no complete-query training examples. It samples new 2- and 3-relation combinations from the learned lexical primitives, varies surface forms, and evaluates the instructions over freshly randomized relational Worlds.

It measures exact semantic-frame construction, answer agreement with the independent reference evaluator, verified execution, cache replay, refusal of unknown semantic content, runtime, memory serialization size, and peak process RSS.

**Interpretation boundary:** These are unseen compositions within a bounded grammar and fixed primitive inventory. They do not test unknown primitive meanings, arbitrary natural-language syntax, open-domain dialogue, unrestricted planning, or general intelligence. The benchmark generator and interpreter are project code; an independently authored human-instruction study is still required.

## Parallel execution

The workflow launches 20 benchmark matrix shards and sets max-parallel to 20. Each shard evaluates 20 tasks under a 2 GiB per-process virtual-memory cap. A final job verifies that all 20 reports arrived before combining the 400-task report.

GitHub documents up to 20 concurrent standard hosted jobs on its Free plan. Standard hosted runner usage is free for public repositories, but concurrent capacity is shared with other workflow jobs. The workflow requests 20-way parallelism; GitHub schedules actual jobs subject to current account availability.

## Deployment memory

The CI limit is a 2 GiB per-process virtual-address-space cap, not a physical 2 GB device measurement. The benchmark records peak resident memory for the WISE process. It does not yet include a long-running multi-user service, large knowledge corpus, or hardware-level testing on the target laptop. The sparse MASSIVE classifier's serialized state is measured separately and is not automatically resident in this end-to-end pipeline.

## Next research gates

1. Replace synthetic-only task compositions with blinded, independently authored instructions and unfamiliar domains.
2. Add safe clarification and multi-turn context while retaining explicit abstention.
3. Add general plan operators as non-executable hypotheses, promoting only those that pass counterexample and held-out validation.
4. Measure full-process RSS, latency, persistent memory growth, and recovery on the target 2 GB hardware.
5. Evaluate learning without catastrophic forgetting; v1.1 incremental updates reduced held-out accuracy.
6. Expand beyond the relational World executor into separately authorized, reversible tool environments with postcondition verification.
