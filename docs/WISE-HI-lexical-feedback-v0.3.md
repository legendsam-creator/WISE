# WISE-HI v0.3 — lexical-sense feedback research gate

**Status:** design and implementation gate; no lexical-sense feedback is claimed as implemented yet.

## Why this milestone is necessary

The v0.2 adapter successfully connects the English meaning-graph constructor, including SemCor-derived contextual sense candidates, to the v0.1 hybrid reasoner. However, inspection of the actual data flow exposes an important boundary:

- Lexical senses are stored as `MeaningCandidate` objects on `MeaningMention.candidates`.
- The v0.1 reasoner currently produces feedback for supported `SemanticRelation` candidate claims.
- The lexical edge label `candidate_sense` is not a supported relation policy.
- Therefore, the current feedback does not directly corroborate, contradict, or rerank a WordNet/SemCor sense candidate.

The v0.2 integration tests establish adapter wiring and evidence preservation. They do not establish lexical-sense feedback or improved word-sense disambiguation. This document corrects that boundary explicitly.

## Research question

Can independent, evidence-traceable semantic context improve the ranking of lexical-sense candidates beyond the existing contextual WSD baseline, on document-disjoint human-annotated examples, without using test labels, reducing coverage through indiscriminate abstention, or promoting hypotheses to accepted facts?

## Proposed v0.3 interface

Introduce a separate typed feedback record for lexical candidates. Do not overload semantic-relation feedback.

Minimum fields:

- `mention_id` and `candidate_id`
- stable `synset_id` parsed/validated against the pinned Open English WordNet inventory
- `disposition`: `corroborated`, `contradicted`, `conflicted`, or `unresolved`
- supporting and counterevidence references
- a machine-readable reason and evidence provenance
- optional calibrated ranking adjustment, explicitly not an accepted sense

The interface must preserve all original candidate records and evidence. A feedback signal is advisory and cannot create a sense, remove the gold-unseen candidate failure, or automatically select a sense.

## Evidence policy

A candidate cannot support itself. Candidate evidence IDs must be excluded from its independent-support set. Any contextual compatibility signal must identify its source and derivation, and must be independent of the candidate's own WordNet/SemCor prediction record.

Use only validated relations from the pinned lexical inventory and validated context evidence. If the system cannot establish independent support, return `unresolved`. Do not infer semantic roles from grammatical labels or assume that WordNet taxonomic proximity proves contextual sense identity.

## Evaluation design

Use the existing pinned SemCor source and Open English WordNet release. Preserve the current stable document-level split:

- train documents: fit existing WSD components only;
- development documents: select any feedback weights or thresholds;
- frozen test documents: final evaluation only.

Compare on the exact same examples:

1. Existing contextual WSD baseline, without hybrid lexical feedback.
2. Hybrid lexical feedback enabled.
3. Feedback ablation with no independent context evidence.
4. Randomized feedback control, matched for the number of candidate adjustments.

Report:

- candidate-set coverage (including gold sense absent from candidate set);
- top-1 accuracy and mean reciprocal rank;
- precision/recall on any feedback disposition that is treated as ranking evidence;
- selective risk at fixed coverage and coverage at fixed risk;
- calibration metrics where score semantics permit them;
- unresolved/conflicted rates;
- per-lemma and per-document-group results;
- latency and peak memory under the compact runtime profile.

No performance claim is accepted from unit tests, synthetic examples, or a non-frozen test set. The primary success criterion is a reproducible improvement over the baseline on frozen held-out documents, with no material degradation in coverage or calibration. If feedback does not improve the baseline, report the null result and retain the baseline.

## Required tests and safeguards

- candidate IDs and synset IDs are validated and stable;
- candidate evidence cannot corroborate itself;
- independent support and counterevidence are separately traceable;
- positive and negative evidence yields `conflicted`;
- unsupported or ambiguous context remains `unresolved`;
- no feedback path mutates source text, evidence, asserted/inferred relations, or accepted event frames;
- no candidate is automatically promoted to selected/accepted;
- repeated feedback is bounded and deterministic;
- test labels and test-derived statistics are inaccessible during fitting and calibration;
- all outputs remain non-executable.

## Scope boundary

This milestone does not require a 5T model, external LLM, GPU or TPU. First establish whether a compact symbolic/contextual feedback mechanism adds measurable value. Large-scale neural integration is a later, evidence-dependent research question.

## Current verification context

- v0.1 bidirectional symbolic reasoner is on PR #23.
- v0.2 contextual adapter is on PR #24.
- PR #24 commit `18d60f5f5f189bccff167e1bf8b8dfc58d06abd4` passed the WISE-N rulebook workflow and English meaning-graph evaluation workflow.
- Those passing workflows validate integration and existing graph/WSD evaluation, not the proposed v0.3 lexical-feedback effect.
