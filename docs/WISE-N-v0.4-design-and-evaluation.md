# WISE-N v0.4 — example-driven concept induction

## Research question

Can WISE infer a reusable concept from labeled positive and negative examples, without receiving a verbal definition or complete task template, then combine separately learned concepts and transfer the composition to a new graph environment?

## Implemented method

The current prototype searches a fixed primitive vocabulary for the minimum conjunction of executable literals consistent with all training examples:

- root entity type;
- root entity attribute;
- one-hop outgoing relation to a target with a specified type and attribute.

The learner gets only `(world, entity_id, positive/negative)` examples. It is not passed the oracle concept or its definition. Candidate literals are generated from the primitive ontology; the learner selects the smallest conjunction that covers all positives and excludes all negatives. It fails explicitly when labels are inconsistent, the concept needs more literals than allowed, or the common candidate set exceeds the search guard.

Two concepts with the same root type and attribute can be composed by taking the conjunction of their learned literals. In the benchmark, WISE learns each component separately and receives zero examples of the combined concept.

## Benchmark protocol

Three independent random seeds. For each seed:

1. Learn concept alpha from 48 positive examples and 72 near-miss negatives.
2. Learn concept beta from a separate 48 positive examples and 72 near-miss negatives.
3. Compose alpha and beta into gamma without training examples for gamma.
4. Test gamma on 60 positive and 140 negative examples in an environment with different entity identifiers, more distractor entities, and a shifted distractor-edge distribution.
5. Verify predictions using a separately written reference evaluator.
6. Record precision, recall, specificity, balanced accuracy, exact oracle-rule recovery, inference time and hosted-process RSS.

The held-out environment shares the primitive ontology. This is distribution/identifier transfer, not transfer to a wholly new semantic domain.

## Why the negative examples matter

Negatives are generated as near misses that violate one required literal at a time. They prevent a trivial one-feature rule from explaining all examples. This makes the minimum consistent conjunction identifiable in this synthetic setting, but is still a controlled teaching protocol.

## Limitations

- The method is exact symbolic program induction over a fixed feature ontology, not an unrestricted neural concept learner.
- The synthetic generator constructs examples from a hidden oracle rule; WISE sees only labeled examples, not that rule.
- It currently supports conjunction, not disjunction, negation, uncertainty, noisy examples or recursive multi-hop concept induction.
- The shifted test retains the same type, attribute and relation vocabulary.
- High synthetic accuracy does not imply broad natural-language understanding or frontier intelligence.
- CI enforces a 2 GiB per-process virtual address space limit and records RSS on hosted x86-64. It is not a physical Raspberry Pi memory/latency/power measurement.
- No BitNet or conventional small-language-model baseline is included in this run.

## Next falsification tests

1. Remove balanced near-miss sampling; test robustness under naturally distributed examples.
2. Add label noise (1%, 5%, 10%) and measure calibration/abstention.
3. Add disjunction and negation; ensure induction does not collapse to overfit rules.
4. Hold out primitive relations and target attributes to measure compositional generalisation rather than ontology lookup.
5. Provide descriptions/examples in ordinary natural language and measure how well WISE's semantic parser maps them into evidence.
6. Compare against a decision tree, rule learner, and compact neural classifier on exactly the same examples and hardware.
7. Run on a physical Raspberry Pi under a whole-device memory budget, recording peak RSS, CPU time, energy and thermal throttling.

## CI command

```bash
ulimit -v 2097152
python -m pytest -q
python -m benchmarks.induction_benchmark
```
