# WISE shared semantic system v1

## Purpose

`wise_n/shared_semantic_system_v1.py` is the common orchestration boundary for
raw English utterances and caller-delimited documents. It connects the fitted
English linguistic-transfer model to the existing meaning graph, lexical
sense candidates, predicate-role hypotheses, document composition, and MRS/DRS
projections.

## Contract

- The caller supplies a fitted analyzer; inference never trains on its input.
- Every utterance is interpreted through `build_utterance_meaning_v2`.
- Multiple utterances are composed through `compose_document`, preserving
  cross-utterance discourse candidates rather than selecting antecedents.
- Predicate senses and event/role alternatives remain in
  `WISE.UtteranceMeaning.v1`.
- MRS and DRS are projections of the same graph, not independent competing
  semantic stores.
- Evidence is traceable to source spans and model/lexical evidence records.
- No semantic graph or assessment authorizes execution.

## Evidence-first reasoning

`SharedSemanticSystemV1.reason` does not invent facts. It reports each event as
one of: evidence-supported, ambiguous reading, candidate-only, insufficient
role evidence, or non-asserted claim. A reading is evidence-supported only if
the event and predicate are selected/resolved, all participant semantic roles
are resolved with evidence references, and the claim is asserted. Grammatical
dependency labels alone are never promoted to semantic roles.

If the graph contains alternative readings, the assessment preserves their
event IDs and returns an ambiguous status. Unresolved spans remain explicit.
If there are no event candidates, the result says so instead of inferring an
event from word presence.

## API

- `interpret_utterance(text)` returns a shared meaning graph, an evidence
  assessment and an MRS projection.
- `interpret_document(utterances)` interprets each caller-delimited utterance,
  composes a document meaning, and returns a DRS projection.
- `reason(meaning)` audits a previously produced meaning graph.

Document segmentation is explicit. This release does not claim robust automatic
sentence segmentation, complete syntax, complete lexical sense selection,
universal semantic-role labeling, or unrestricted-English understanding.

## Next validation gates

1. Train and package a reproducible analyzer from the approved English training
   partitions; compare it against the current component-level baselines.
2. Run genuinely different English forms: questions, commands, fragments,
   passive constructions, coordination, embedding, negation, modality,
   conditionals, idioms, and multi-sentence references.
3. Add adjudicated graph gold for predicates, roles, scope, sense alternatives,
   discourse links and claim status.
4. Evaluate graph exact match, event/role F1, ambiguity preservation,
   inference correctness, evidence traceability, calibration, selective risk,
   coverage, and unsupported-claim rate.
5. Keep an independent human-authored test set sealed from all development.

The current module is a shared integration layer, not evidence that the above
capabilities have already been achieved.
