# WISE English meaning graph: 2 GiB device profile

## Scope

The 2 GiB target applies to **on-device inference for the lightweight English
meaning graph**, not to fitting or evaluating the full research corpora. The
full MASC/SemCor/UD/WordNet research benchmark is a CI/cloud job; its latest
measured process peak was about 1,358 MiB and it should not be run alongside
ordinary desktop workloads on a 2 GiB machine.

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

CI runs `benchmarks.english_2gib_runtime_smoke_v1` for 250 repeated inferences
under a 1.5 GiB virtual-memory cap and a 512 MiB peak RSS budget. It loads
both exported training assets, checks coordinated argument hypotheses,
evidence integrity, compact-model round-tripping, zero accepted semantic
roles, and zero executable results.

This verifies the lightweight meaning-graph path, not the complete WISE
application or all Windows background services. Actual acceptance still
requires running the smoke test on the 2 GiB Windows device under its normal
workload. The full research corpus benchmark remains cloud-only.
