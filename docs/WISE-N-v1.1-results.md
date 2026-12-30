# WISE-N v1.1 results

**Status: evaluation pending.** This file is deliberately not populated with expected or invented performance values. The first CI run must download the pinned MASSIVE 1.1 files, run the full repository tests and benchmark, and upload the measured report.

The benchmark records:
- English and Kenyan Swahili intent accuracy, macro-F1, coverage and selective accuracy.
- Gold-span slot-type accuracy, including ambiguous surface-form cases.
- Test-domain breakdown and test-word OOV rate.
- Accuracy before and after incremental updates on the same held-out test examples.
- English-to-Swahili zero-shot intent transfer as a separate diagnostic.
- Sparse state size, process RSS, and neural parameter count.

The result file will be updated only after the report artifact has been inspected. The evaluation is not considered passed merely because the workflow starts or the unit tests pass.
