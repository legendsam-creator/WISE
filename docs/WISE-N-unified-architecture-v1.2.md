# WISE-N v1.2 — unified semantic architecture

**Status: initial integration milestone under review.** This document describes the first shared interface, not unrestricted natural-language understanding.

## Why unify the routes

Earlier releases exposed different interpretation systems and result types:

- v0.3 used TinyLexicalGrounder with the compositional parser.
- v0.9 used an exact SymbolicGrounder and the same compositional query representation.
- v1.0 used ContextualLexicon and a contextual parser.
- v1.1 adds SparseLabelMemory for utterance-level intent and slot classification.

These learners perform different jobs. In particular, an utterance-level intent prediction is not itself a complete semantic command and must not be passed to an executor as one.

## Shared semantic frame

The new versioned envelope is WISE.SemanticFrame.v1. It carries:

- a typed task payload, such as WISE.ConceptQuery.v1 or WISE.IntentClassification.v1;
- the producing learner/route;
- grounded lexical evidence, including surface spans, labels and confidence;
- unresolved evidence and the reason it was not accepted;
- an overall confidence value.

The existing WISE.ConceptQuery.v1 remains the executable concept-query representation. It is embedded in the common frame rather than replaced, preserving backward compatibility.

The frame validates supported task schemas and nested relation constraints before it can be executed. New task schemas must be deliberately added and validated; arbitrary dictionaries are not automatically executable.

## Learner adapters

The adapters normalize existing outputs without forcing every learner into the same algorithm:

| Existing learner | Adapter | Output |
|---|---|---|
| TinyLexicalGrounder v0.3 | TinyLexicalGrounderAdapter | Shared evidence records |
| SymbolicGrounder v0.9 | SymbolicGrounderAdapter | Shared evidence records |
| ContextualLexicon v1.0 | ContextualLexiconAdapter | Evidence plus explicit unresolved spans |
| SparseLabelMemory v1.1 | SparseLabelMemoryAdapter | Intent or slot-classification semantic frame, selected explicitly |
| ConceptInducer v0.4 | SymbolicReasoningAdapter | Executable bounded symbolic-rule frame |
| NoiseRobustInducer v0.5 | SymbolicReasoningAdapter | Executable bounded rule frame with training coverage evidence |
| RelationalConceptInducer v0.6 | SymbolicReasoningAdapter | Executable multi-hop signed-path rule frame |
| PrimitiveInventory v0.7 | SymbolicReasoningAdapter | Non-executable structural-discovery evidence |
| EquivalenceDiscovery v0.8 | SymbolicReasoningAdapter | Non-executable relation-equivalence evidence |

The v1.1 adapter intentionally exposes intent or slot classification, not command interpretation. The classification schema is selected explicitly. A future intent-to-task mapping must be separately learned or validated before it becomes executable.

## Unified execution contract

UnifiedWISE provides one public surface:

1. interpret text through a selected learner adapter;
2. receive a validated WISE.SemanticFrame.v1;
3. execute only supported WISE.ConceptQuery.v1 frames through WorldTaskExecutor;
4. independently evaluate the same query through the reference evaluator;
5. return the answer, expected answer and explicit verification status.

The executor rejects classification-only frames. A future real-world executor must add authorization, side-effect policy, approval, idempotency and postcondition verification before it can operate external systems.

## Demonstration and boundaries

The integration tests exercise project-authored paraphrases through the same contextual-learning route and show that the symbolic and contextual routes emit the same ConceptQuery payload for shared examples. They are controlled integration fixtures, not an independently collected human-instruction evaluation. The MASSIVE v1.1 classification benchmark is a separate language-learning evaluation; it does not yet demonstrate the complete utterance-to-TaskIR-to-execution path.

**Current integration boundary:** v1.2 now normalizes the lexical routes (v0.3, v0.9, v1.0), the v1.1 intent/slot classifier, and the v0.4-v0.8 symbolic induction/discovery outputs. Induced conjunctions and signed relational paths can be executed through the shared world executor. Primitive inventories and relation-equivalence discoveries are preserved as evidence-only artifacts. The integration does not yet adapt every individual helper API or turn every discovery artifact into an executable command.

This establishes interface consistency and a bounded demonstration on the existing relational-world environment. It does not demonstrate unrestricted grammar, open-domain dialogue, arbitrary operator discovery, cross-domain generality or general intelligence.

## Next engineering gates

1. Bring the v1.1 MASSIVE results to a measured, inspected state.
2. Add adapters and versioned SemanticFrame payloads for the v0.4-v0.8 induced concepts, robust rules, relational path rules, primitive inventories and relation-equivalence discoveries.
3. Add persistent, versioned serialization for each learner's state and migration tests.
4. Add a common end-to-end evaluation harness with independently authored held-out human instructions, not only project-authored fixtures.
4. Add richer Semantic IR constructs for references, negation, quantification, time, modality and multi-step tasks, with independent validators.
6. Add operator proposals as non-executable hypotheses; only promote them after counterexample-based validation.
7. Add multi-turn context as a separate memory contract, with explicit expiry and relevance policies.
8. Expand language and domain coverage incrementally, publishing errors, abstention and coverage alongside accuracy.
