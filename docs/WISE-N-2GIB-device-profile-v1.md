# WISE English meaning graph: 2 GiB device profile

## Scope

The 2 GiB target applies **only to the final on-device WISE inference
runtime**. It is not a training or research-pipeline limit. MASC, SemCor, UD,
and Open English WordNet fitting/evaluation run in the cloud/CI training
environment without an artificial per-process memory cap. Their measured peak
RSS is reported for capacity planning; it is not used to constrain training.
Training may use more RAM, additional corpora, or larger intermediate models
when that improves the final exported model.

## Constrained inference path

Use `EnglishLinguisticTransfer.to_compact_dict()` /
`from_compact_dict()` to export and load the UD-trained morphology, POS,
dependency-pattern, and predicate-valency tables. The device loader uses
`graph=None`, so it does not load Open English WordNet XML, its role index,
SemCor training features, or corpus archives. Load the separately compacted
predicate-specific role frame with `PredicateRoleFrameLearner.to_compact_dict()`
/ `from_compact_dict()`. Both assets retain counts and opaque evidence hashes,
not raw document IDs or sentence text.

The participant-POS backoff only applies to the same predicate lemma and
grammatical relation. It does not transfer PropBank roles across verbs or
rolesets, and it retains the independent-document support minimum. Candidate
relations remain hypotheses: no semantic role is accepted and no result is
executable.

## Required smoke gate

After cloud training completes and exports the compact assets, CI runs
`benchmarks.english_2gib_runtime_smoke_v1` in a separate process for 250
repeated inferences under a 1.5 GiB virtual-memory cap and a 512 MiB peak RSS
budget. These limits apply only to the deployable inference process, not to
training, corpus loading, fitting, or held-out evaluation. The smoke test loads
both exported training assets, checks coordinated argument hypotheses,
evidence integrity, compact-model round-tripping, zero accepted semantic
roles, and zero executable results.

This verifies the lightweight meaning-graph path, not the complete WISE
application or all Windows background services. Actual acceptance still
requires running the smoke test on the 2 GiB Windows device under its normal
workload. The full research corpus benchmark remains cloud-only.
