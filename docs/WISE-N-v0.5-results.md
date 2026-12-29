# WISE-N v0.5 results

**GitHub Actions run:** 52596657223 — completed successfully  
**Run:** https://github.com/legendsam-creator/WISE/actions/runs/52596657223  
**Artifact:** wise-n-v05-robust-induction-report  
**Artifact SHA-256:** 95d10f58ea67ef200037fb3fc3d7a8acae112dc0e93efa4a03636fc5f634477d

## Protocol

Three seeds (17, 37, 73) were tested at each of 1%, 5%, and 10% requested label-noise rates. Each training set contained 80 positive and 80 near-miss negative examples, with 12% independently masked outgoing-relation evidence and 10% missing labels. Each case was evaluated on 160 clean shifted examples and 160 partially observed shifted examples.

The robust inducer and greedy Gini decision-tree baseline received the same training examples and the same primitive candidate vocabulary.

## Results

| Requested label noise | Exact rules recovered | WISE clean shifted balanced accuracy | Tree clean shifted balanced accuracy | WISE partial balanced accuracy / coverage | Tree partial balanced accuracy / coverage |
|---:|---:|---:|---:|---:|---:|
| 1% | 3/3 | 100% | 100% | 76.46% / 76.46% | 90.63% / 100% |
| 5% | 3/3 | 100% | 100% | 76.46% / 76.46% | 88.54% / 100% |
| 10% | 3/3 | 100% | 100% | 76.46% / 76.46% | 86.04% / 100% |

Across all nine cases:
- Exact hidden-rule recovery: 9/9.
- Clean shifted evaluation: both methods achieved 100% balanced accuracy.
- WISE partial-evidence selective accuracy: 100% on the cases where it made a prediction.
- WISE partial-evidence coverage: 76.46%; unresolved cases were abstentions, not correct answers.
- Decision-tree partial-evidence balanced accuracy: 88.40% average at 100% coverage.
- Mean WISE induction time: approximately 24.3 ms per fit.
- Peak process RSS: 38.36 MiB on the hosted x86-64 runner.

## Interpretation

WISE recovered the intended conjunction under the tested label-noise levels. Its three-valued logic avoided false predictions when a required relation was unobserved, but this conservative policy caused it to abstain on about 23.5% of partially observed test cases. The decision tree produced an answer for every case and achieved higher overall balanced accuracy, at the cost of some incorrect predictions. The result is a real coverage-versus-error trade-off; it does not establish overall superiority of WISE.

## Limits

- Synthetic relational graph examples and a fixed primitive ontology.
- Only outgoing-relation observations are masked; root type and root attributes remain fully observed.
- The learner is limited to bounded conjunctions with one root type and one root attribute.
- No disjunction, negation, recursive or multi-hop rule induction, novel primitive discovery, unrestricted language grounding, or frontier-reasoning claim is supported.
- The Gini tree is one matched baseline, not a broad benchmark against ILP, Bayesian program learning, or compact neural models.
- CI's 2 GiB limit applies to a single Linux process virtual address space. RSS is a hosted x86-64 process measurement, not a physical Raspberry Pi whole-device test.


## Abstention accounting

Across the nine partially observed evaluations, WISE's answered predictions were all correct (100% selective accuracy), but it answered only 76.46% of cases. The Gini tree answered 100% of cases and averaged 88.40% balanced accuracy. The tree therefore had better overall coverage-adjusted accuracy, while WISE was more conservative. WISE's abstention is a deterministic consequence of missing a required relation predicate; it is not a calibrated probability estimate.
