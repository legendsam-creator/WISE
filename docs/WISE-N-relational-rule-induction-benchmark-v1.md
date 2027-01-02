# Relational rule induction benchmark

Run:

```bash
python -m benchmarks.evaluate_relational_rule_induction_v1 --records 1000 --train-fraction 0.7
```

The benchmark generates a deterministic graph dataset, learns a root-constrained conjunction on
one set of root nodes, then evaluates it on disjoint held-out root nodes. It
reports rule size, candidate count, fit/inference time, precision, recall,
accuracy and a majority baseline.

This is a synthetic engineering benchmark for one existential relation
pattern. It does not test natural-language grounding, open-world reasoning,
causality or broad generalization. Real evaluation must include independently
authored graph tasks and human-authored language-to-meaning examples.
