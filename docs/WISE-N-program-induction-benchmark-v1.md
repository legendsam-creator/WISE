# WISE Program Induction Benchmark v1

Run:

```bash
python -m benchmarks.evaluate_program_induction_v1 --max-candidates 20000 --max-rounds 5
```

The benchmark evaluates twelve fixed transformations in the current closed
expression DSL. Each task starts with two demonstrations; a verifier checks
held-out inputs and supplies counterexamples to bounded CEGIS. It reports
held-out accuracy, verified tasks, candidate counts, counterexamples,
truncation and elapsed time.

The benchmark measures finite transformations expressible in the DSL. It does
not evaluate natural-language instruction following, arbitrary algorithms,
loops, recursion, stateful procedures or general intelligence. Held-out cases
are finite tests, not formal proofs of correctness for all inputs.
