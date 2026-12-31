# SQuAD 2.0 validation adapter

WISE now has a deterministic adapter for the official SQuAD 2.0 development
JSON. It maps the public development split to WISE's `validation` split;
it does not label it as a final test set.

SQuAD 2.0 questions were written by crowdworkers against Wikipedia passages.
Its unanswerable questions were deliberately authored to resemble answerable
questions. The official distribution is CC BY-SA 4.0. See the
[official SQuAD page](https://rajpurkar.github.io/SQuAD-explorer/) and
Rajpurkar, Jia and Liang (2018), *Know What You Don't Know: Unanswerable
Questions for SQuAD*.

## Conversion

```bash
python -m benchmarks.squad_v2_adapter_v1 \
  --input data/squad/dev-v2.0.json \
  --output data/wise/squad2-validation.jsonl
```

The adapter preserves the original context string and validates every
answer_start offset against the exact context substring. All alternative
annotated answers are retained as acceptable spans. `is_impossible` is mapped
to an unanswerable item with an empty gold span list. SQuAD's plausible answers
for unanswerable questions are deliberately ignored; they are not answer keys.

The adapter records crowdworker provenance without inventing individual
annotator IDs. It uses the dataset's CC BY-SA 4.0 license metadata. The
evaluation harness exports aggregate metrics only; it does not include raw
passage or question text in reports.

## Split discipline

- SQuAD train remains training material and is not converted by this adapter.
- SQuAD dev is validation material only.
- The official SQuAD test labels are hidden and cannot be locally evaluated.
- Do not tune on any private WISE test split.
- A final generalization claim requires a separately reserved, source-document
  disjoint test set and additional genres beyond Wikipedia encyclopedic prose.

SQuAD is a strong first check for passage grounding and abstention, but one
genre cannot establish unrestricted English understanding.
