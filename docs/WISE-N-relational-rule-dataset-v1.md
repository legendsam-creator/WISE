# External relational-rule dataset evaluation

The benchmark harness `benchmarks.evaluate_relational_rule_dataset_v1` evaluates the bounded relational learner on a researcher-supplied dataset. It does not download or generate evaluation examples.

## Dataset contract

Each JSON dataset must declare provenance and contain one or more tasks:

- `schema`: `WISE.RelationalRuleDataset.v1`
- `dataset_id`: stable dataset identifier
- `source`: non-empty `name`, `version`, and `license`; optional `url`
- `tasks`: each task has a `task_id`, `train_world`, `train_labels`, `test_world`, and `test_labels`

A world contains `nodes` with `id`, `kind`, and string-array `attributes`, plus `edges` with `source`, `relation`, and `target`.

Train and test worlds are physically separate. Node IDs must not overlap between splits, and each split's edges must reference nodes in that split only. Both train and test labels must include positive and negative examples. Labels must be JSON booleans. These restrictions make entity leakage and accidental label coercion visible.

## Run

```bash
python -m benchmarks.evaluate_relational_rule_dataset_v1 path/to/curated-dataset.json \
  --max-path-depth 2 --max-features 20000 --max-candidates 100000 \
  --output evaluation-report.json
```

The report includes dataset provenance, task/record coverage, per-task learning status, confusion counts, precision, recall and accuracy. Tasks for which the learner returns no solution or truncates are reported as uncovered; they are not silently dropped from coverage.

## Evidence requirements

- Use a dataset with an explicit license and documented source.
- Keep authoring and annotation independent from the learner implementation.
- Freeze train/test splits before tuning.
- Include adversarial negatives, ambiguous graph structures, distribution shifts and multiple relation/path patterns.
- Report no-solution and truncated tasks as failures of coverage.
- Compare against majority and simple rule baselines.
- Do not interpret a high score on a small curated dataset as open-domain reasoning or frontier-level intelligence.

The included unit-test fixture validates the evaluator contract only. It is not a benchmark dataset and must not be cited as performance evidence.
