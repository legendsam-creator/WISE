# WISE-N Utterance Meaning v1 — semantic representation contract

**Status:** Stage 1 implementation on research/utterance-meaning-v1, based on the current v1.8 connection-learning head. This is a data contract and validation layer, not a natural-language parser and not evidence that WISE already understands arbitrary English.

## Objective

Create one inspectable representation for what an utterance expresses before WISE decides whether it can execute a task. Existing WISE components can continue to use their current learners internally, but their supported results should eventually be projected into this shared representation without discarding provenance, ambiguity, or uncertainty.

The new contract is WISE.UtteranceMeaning.v1 in wise_n/utterance_meaning_v1.py.

It is deliberately separate from WISE.SemanticFrame.v1 and executable TaskIR. A meaning graph never authorizes execution. A later adapter must explicitly validate a supported meaning and project only an approved subset into an executable task schema.

## Representation

| Element | Purpose |
|---|---|
| MeaningEvidence | Source, method, span, confidence and optional source reference for one piece of evidence |
| EntityNode | A canonical entity/concept independent of its surface mentions |
| MeaningMention | A source-text span, with grounding state and possible entity candidates |
| PredicateNode | A predicate anchor and its candidate lexical senses |
| RoleAssignment | One mention's semantic role and optional grammatical role within a particular event |
| EventFrame | Predicate, participants, tense, aspect, polarity, modality and claim status |
| SemanticRelation | A typed relationship between meaning-graph nodes |
| ScopeOperator | Explicit negation, modality, quantifier, condition, causal, temporal, reported-speech or focus scope |
| DiscourseLink | Cross-mention coreference, anaphora or related discourse connection |
| InterpretationGroup | Multiple candidate event frames for one predicate, with an explicit selected/ambiguous/unresolved status |
| UnresolvedSpan | Text that WISE has not grounded or interpreted safely |

### Three distinctions the schema must preserve

1. **Polarity is not modality.** Positive versus negative describes the content of an event or relation. Possible, necessary, intended, and counterfactual describe its modal status.
2. **Claim status is not confidence.** Asserted, inferred, hypothesized, and unknown distinguish the epistemic origin of a claim. A confidence score does not turn an inference into an observation.
3. **A candidate is not a selected interpretation.** Ambiguous predicate senses and alternative event frames remain separate. InterpretationGroup alternatives must belong to the same predicate anchor; different predicates may express coexisting events and must not be treated as mutually exclusive readings.

## Illustrative meaning

For "Ruth gave Ben the book", a valid event frame can identify:

- give as the predicate;
- Ruth as giver/agent;
- Ben as recipient;
- book as theme;
- past tense, positive polarity and asserted claim status.

For "Ruth did not give Ben the book", the event's polarity changes to negative and the negation operator is attached to the event. For "Ruth might give Ben the book", modality changes to possible. For "Every visitor moved a chair", quantifier scope must be explicit rather than inferred from word proximity alone.

These are representation examples, not claims that the current WISE parser produces these analyses automatically.

## Validation invariants

The model rejects:

- malformed or unsupported schema versions;
- out-of-range confidence values;
- mention/evidence spans outside the original utterance;
- mention surfaces that do not match their source offsets;
- duplicate or globally colliding graph IDs;
- dangling entity, predicate, event, participant, discourse, relation, scope or evidence references;
- a selected sense not present in the candidate list;
- a selected interpretation that is not one of its group's event frames;
- alternative event frames grouped under different predicates;
- cycles in scope-operator nesting; and
- an event assigned to multiple competing interpretation groups.

The tests cover serialization round trips, event-role representation, alternative readings, negation/modality/quantifier scope, coreference, unresolved spans, and rejection of invalid references.

## Relationship to existing WISE work

- v1.7 EnglishLinguisticTransfer supplies bounded POS, morphology, dependency-pattern and argument hypotheses. It is not yet a full dependency parser.
- v1.8 learns reusable participant-role patterns from structured examples and integrates linguistic evidence. Its natural-text evaluation is still conditional on annotated entity mentions and relation supervision.
- LSE v1.9 preserves competing participant-role views scoped to one predicate. Its current SciER benchmark does not contain gold attachment/view labels and cannot certify view-selection correctness. Its reported candidate-view coverage is low; it remains a research input, not a validated understanding layer.
- WISE.SemanticFrame.v1 remains the compatibility envelope for existing task/classification routes. The new utterance meaning graph is the richer pre-execution representation.

## What Stage 1 does not do

It does not tokenize or parse text, discover predicates, identify participants, choose senses, resolve pronouns, infer causality, or prove entailments. It validates a meaning graph supplied by an upstream analyzer. It does not import a pretrained language model or external LLM.

## Next implementation gates

1. **Syntax-to-meaning adapter:** connect the current v1.8 prepared sentence and LSE predicate-scoped candidates to this schema. One event frame per predicate hypothesis; preserve competing participant-role alternatives. Never treat a neighbouring word or an unlinked pair as sufficient evidence.
2. **Compositional semantics:** construct and validate coordinated clauses, embedded predicates, modifiers, negation, modality, quantification and temporal/causal relations.
3. **Discourse:** resolve mentions across sentences with explicit links and abstention when antecedents are ambiguous.
4. **Reasoning:** build evidence-carrying entailment, contradiction, causal and temporal operators. Every conclusion records premises and whether it is asserted, inferred, hypothesized or unknown.
5. **Independent generalisation:** use human-authored, document-separated English examples with adjudicated meaning graphs, hard contrastive pairs, domain shifts and out-of-scope controls. Report exact graph accuracy, predicate/role F1, inference quality, calibration, coverage, selective risk and unsupported-claim rates.

No stage is promoted by synthetic exact-match accuracy alone. Each gate requires independent held-out evidence and comparison to fair baselines.
