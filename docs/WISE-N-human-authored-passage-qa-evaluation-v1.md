# WISE human-authored passage QA evaluation v1

## Purpose

This benchmark harness evaluates the shared semantic pipeline and passage
question reasoner end to end. It consumes adjudicated question/answer
annotations over human-authored source passages and reports answer quality,
coverage, abstention, selective risk and evidence traceability.

The harness does not create or synthesize a benchmark corpus. No benchmark
score is valid until a separately sourced, licensed, human-authored and
adjudicated JSONL dataset is supplied.

## Input contract

One JSONL record per source document:

- `document_id`: stable source-document identity, never exported in reports.
- `source`, `source_license`: provenance and redistribution basis.
- `authorship`: exactly `human`.
- `annotator_id`: accountable annotation provenance, not exported.
- `annotation_status`: exactly `adjudicated`.
- `genre`: source genre used for stratified reporting.
- `split`: exactly one of `train`, `validation`, or `test`.
- `utterances`: ordered objects with source `text`; utterances are joined by
  one newline, matching the shared document graph offsets.
- `paragraph_breaks`: optional zero-based utterance indices.
- `questions`: unique question IDs, question text/type, answerability, and
  one or more exact character-span answers in the joined passage.

All gold answer spans are document-level half-open character offsets. An
unanswerable question has `answerable=false` and an empty span list. Multiple
valid answer spans are allowed for paraphrased or repeated answers.

## Leakage controls

- A record cannot mix split labels.
- Document IDs and question IDs must be unique within the input.
- Validation is the default CLI split.
- Test evaluation requires the explicit `--confirm-test` flag.
- Tune models and thresholds on training/validation only. Do not inspect test
  errors or change code based on test outcomes before a final locked run.
- Keep source documents intact within a single split; never split sentences
  from one source document across splits.

## Metrics

- exact accuracy over all questions;
- exact match on answerable questions;
- total and answerable coverage;
- selective risk among emitted answers;
- abstention accuracy on unanswerable questions;
- evidence traceability (answer span matches source quote and all evidence IDs
  exist in the interpreted document);
- breakdowns by source genre and question type;
- prediction status counts to diagnose why WISE abstains.

Reports contain aggregate metrics only. They do not export source passages,
questions, document IDs or annotator IDs.

## Candidate corpus strategy

GUM and MASC are useful human-authored, annotated linguistic resources already
used by WISE, but their existing annotations are not a passage-QA benchmark.
To use them here, licensed documents must be split by source document first;
question writers must then author natural questions independently of model
outputs; a second annotator must adjudicate answerability and exact evidence
spans. Include answerable and genuinely unanswerable questions, multiple
English genres, and varied construction types. Do not template questions from
gold labels and describe them as human-authored.

## Current status

The evaluator and schema contract are implemented and tested. No independent
passage-QA corpus is included in this commit, so no passage-QA accuracy or
generalization claim is made. The next data gate is sourcing and adjudicating
the corpus before running a locked validation evaluation.
