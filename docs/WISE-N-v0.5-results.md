# WISE-N v0.5 results

**Status:** pending GitHub Actions execution. Do not treat the design targets as measured results.

The machine-readable benchmark is written to results/robust_induction_report.json. It reports per-seed performance at 1%, 5% and 10% label-noise rates, exact rule recovery, partial-evidence abstention/coverage, a matched Gini decision-tree baseline, and hosted-runner RSS.

## Interpretation rules

- Report both balanced accuracy and coverage on partially observed test data.
- Treat an abstention as unresolved, not as a correct negative.
- Compare both models on identical generated examples.
- Do not describe this experiment as frontier intelligence or as proof that WISE can learn arbitrary real-world concepts.
- Do not infer Raspberry Pi physical-memory readiness from a process VM cap on GitHub-hosted infrastructure.

The final numerical results must be copied from the successful Actions artifact after the run completes.
