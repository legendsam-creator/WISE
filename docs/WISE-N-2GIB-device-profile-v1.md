# WISE English meaning graph: 2 GiB device profile

## Scope

The 2 GiB target applies **only to the final on-device WISE inference
runtime**. It is not a training, corpus-ingestion, development, or research-pipeline
limit. These stages may use all available CPU, RAM, GPU/TPU, storage, and
parallelism in the chosen environment. MASC, SemCor, UD, GAP development,
GUM development, and Open English WordNet fitting/evaluation run without an
artificial WISE per-process memory cap. Their measured peak RSS is reported
for capacity planning, not used to constrain training. Larger corpora and
intermediate models are allowed when they improve the final exported assets.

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
both exported linguistic/role assets and, when supplied, the compact
document-candidate ranker. It checks coordinated argument hypotheses,
repeated document composition, candidate evidence integrity, compact-model
round-tripping, zero accepted semantic roles, and zero executable results.

The latest constrained document-ranker smoke completed 250 repeated document
compositions, generated 500 candidate links and 1,750 evidence records, and
measured 23.85 MiB peak RSS against a 512 MiB RSS cap and 1.5 GiB virtual
address-space cap. It loaded the packaged 2 KB candidate ranker. This smoke
used a small synthetic linguistic/role setup and did not load the full trained
linguistic or role-frame assets, WordNet, SemCor, raw corpora, or the complete
application.

The 2 GiB requirement applies to the complete finished WISE operational
process and its loaded assets, including document composition, the compact
candidate ranker, lexical/syntactic inference state, request buffers, and
background components that ship in the same process. The current 512 MiB smoke loads the packaged compact document ranker and
exercises repeated document composition, but it still verifies only the
lightweight meaning-graph/document path; it does not prove the complete WISE
application or all Windows background services fit under 2 GiB.
Actual acceptance requires an integrated cold-start and sustained-workload
smoke on the 2 GiB Windows device. Training and development remain unrestricted
by this device budget. The full research corpus benchmark remains cloud-only.
