# WISE: gaps to broad English understanding and a non-neural closure plan

**Status:** research roadmap, not a claim of unrestricted understanding. The current
system has useful symbolic components, but it does not yet provide a complete,
reliable interpretation of arbitrary English discourse.

## Verified architecture boundary

The current branch contains:

- A versioned `UtteranceMeaning` graph that can represent mentions, entities,
  predicate anchors, event frames, participant roles, semantic relations,
  discourse links, scope operators, alternative interpretations, evidence and
  unresolved spans.
- A conservative adapter from prepared v1.8 sentences and optional LSE cases.
  It preserves source spans and grammatical dependencies, and does not promote
  grammatical relations into semantic roles.
- A rule-based linguistic transfer layer with learned morphology/POS and a
  clause-aware argument-candidate routine. Its own diagnostics explicitly say
  it is not a full dependency parser.
- A WordNet lexical graph and context-overlap ranking. The ranking returns
  candidate senses and does not by itself validate a contextual interpretation.
- A corpus-ingestion/evaluation layer for MASC-CONLL, MASC multi-annotator
  WordNet annotations, and SemCor. These sources supervise different tasks and
  must not be conflated.

A representation's ability to *store* a discourse link or scope operator is
not evidence that WISE can *infer* it. The adapter currently leaves semantic
roles unresolved, leaves predicate senses unresolved, does not construct
coreference links or scope operators, and does not carry a document-level
discourse graph across sentences. Until these producers exist and pass held-out
tests, those capabilities are representational contracts, not working
understanding.

## Measured boundary on MASC-CONLL

The full-resource MASC validation report from chart-parser run #80
(148 validation sentences; training and validation documents disjoint) gives
a concrete syntax baseline:

| Measure | Result |
|---|---:|
| Complete parse coverage | 138/148 (93.24%) |
| Top root-category accuracy | 128/148 (86.49%) |
| Gold root subtype present in candidate chart | 136/148 (91.89%) |
| Correct root-head alignment among complete parses | 104/138 (75.36%) |
| Best-parse projected-span F1 | 71.14% |
| Best-parse false-positive / missed spans | 636 / 615 |

The weakest frequent phrase categories are VP (F1 45.47%), PP (57.95%),
CONJP (53.54%) and NP (66.89%). These scores are against contiguous
dependency-subtree projections, not independently annotated constituency
trees. The source relation audit identifies legacy CoNLL-2008 labels, so
UD-specific construction precision/recall is not valid on this corpus.

A validation experiment that mapped the source label `SUB` to a clause
category increased complete parses to 139/148 but reduced projected-span F1
to 70.19%, VP F1 to 43.76%, and S F1 from 95.45% to 83.70%. Root-category
accuracy did not improve. The mapping was reverted. This experiment shows why
parse coverage alone is not an adequate selection metric.

These results measure only one syntactic slice. There is not yet a validated
end-to-end score for predicate sense, semantic roles, scope, coreference,
discourse, or instruction execution. No single percentage can responsibly
represent distance from unrestricted English understanding.

## Gaps that block broad English understanding

| Area | Current limitation | Required non-neural capability |
|---|---|---|
| Morphology | Suffixal inflection rules cover only a subset of forms; suppletion, irregular paradigms, derivation, compounds and productive multiword morphology remain incomplete. | Typed lexeme/paradigm tables plus evidence-backed rule induction; preserve competing analyses. |
| POS and syntax | Learned POS/dependency patterns and a clause-aware candidate routine are not a complete parser. Long-distance dependencies, attachment ambiguity, punctuation, fragments and unseen constructions remain weak. | A grammar-driven chart/dependency parser with a packed parse forest, explicit costs/evidence and abstention. |
| Clause composition | Main/subordinate clause boundaries, relative clauses, complements, adjuncts, coordination and control/raising are not uniformly represented as linked propositions. | Typed clause nodes and edges; predicate-scoped argument/adjunct attachment; explicit coordination and subordination. |
| Predicate and word sense | WordNet candidates exist, but contextual overlap is not sufficient to resolve polysemy, metaphor, domain shift or novel senses. | Frame/sense constraints from syntax, selectional preferences, discourse and domain; retain alternatives when evidence ties. |
| Semantic roles | Grammar labels are kept separate, correctly, but most role assignments remain unresolved. | Predicate-specific frame inventories and role constraints; evaluate exact roles against PropBank/NomBank/FrameNet labels without global ARG0/ARG1 assumptions. |
| Reference and entities | The adapter creates local mentions and some grounded entities, but does not infer pronoun/coreference links or maintain entity identity across sentences. | Document-level discourse state; candidate generation using agreement, syntax, semantic type, salience and quotation boundaries; reject ambiguous links. |
| Scope and logic | The graph can represent negation, modality, quantification, conditionals and temporal operators, but the adapter does not yet infer their scope. | Scope-aware logical forms and constraint checking for negation, quantifiers, conditionals, counterfactuals, time and aspect. |
| Discourse and pragmatics | Reported speech, speaker attribution, quotation boundaries, speech acts, discourse relations, ellipsis, presupposition and implicature are incomplete. | A discourse graph with source/speaker attribution, speech-act labels, relation hypotheses and explicit uncertainty. |
| World knowledge | WordNet is a lexical ontology, not a complete model of physical, social, causal or procedural knowledge. | Versioned, sourced knowledge graphs and event schemas; distinguish common knowledge, source facts and hypotheses. |
| Evaluation | Current corpora cover selected annotation layers and genres, not arbitrary multi-sentence English. There is not yet a validated end-to-end score for unrestricted comprehension. | Human-authored held-out discourse suites, adversarial minimal pairs, cross-genre splits, annotation adjudication and calibration. |

## Non-neural architecture to close the gaps

WISE can remain non-neural. It still needs learned structure and uncertainty
management; symbolic does not mean hand-writing every sentence pattern.

1. **One parser, one evidence graph.** Convert raw text into token/morphology
   lattices, POS alternatives, a packed syntactic parse forest and clause
   boundaries. Every edge records the rule, source evidence, support and
   competing analyses. Do not discard alternatives early.
2. **Compositional clause graph.** Build predicate/event nodes for every
   predicate candidate, including intransitives; connect clauses with typed
   relations such as complement, relative, temporal, causal, conditional,
   concessive and coordination. Keep argument and adjunct attachments distinct.
3. **Lexical/frame constraints.** Link candidate WordNet senses to
   predicate-specific frame/role inventories. Use syntax, selectional
   preferences, morphology, context and discourse as independent constraints.
   Resolve only when a calibrated margin and evidence contract are met.
4. **Document discourse graph.** Keep entity and mention IDs across sentences.
   Generate coreference candidates using agreement, grammatical constraints,
   semantic type, quotation/speaker boundaries and discourse salience. Store
   unresolved and competing antecedents; never use nearest-noun matching as
   a final decision.
5. **Scope and proposition logic.** Represent negation, quantification,
   modality, conditionals, tense/aspect and reported speech as operators with
   explicit targets and scope nesting. Validate graph consistency before
   translating any proposition into TaskIR.
6. **World model and grounded facts.** Add typed, provenance-bearing entities,
   events, causal relations, spatial/temporal facts and procedural schemas.
   Keep source assertions separate from WISE inference and user-provided facts.
7. **Selective reasoning and repair.** Run consistency checks, ask a
   clarification when multiple interpretations change the result, and abstain
   when the evidence is insufficient. Execution remains behind the existing
   TaskIR, approval and verification boundary.

## Delivery gates

- **Gate A — parser completeness:** held-out human-annotated clause trees,
  attachments, relative clauses, complements, coordination and punctuation.
  Report exact-span precision/recall and parse-forest oracle coverage.
- **Gate B — compositional meaning:** event/predicate recall, participant
  attachment, semantic-role accuracy, scope accuracy and alternate-reading
  recall on MASC-CONLL plus separately annotated examples.
- **Gate C — discourse:** human-annotated antecedents, quotation/speaker
  boundaries, speech acts and discourse relations across document-held-out
  examples. Score coreference with standard cluster metrics and report
  unresolved/abstention coverage.
- **Gate D — generalization:** unseen lemmas, constructions, genres, domains,
  long sentences, multi-sentence references and adversarial minimal pairs.
  No rule may be promoted using the final test split.
- **Gate E — constrained runtime:** after correctness gates, profile the
  exported runtime on a 2 GiB memory budget. Training and corpus analysis may
  use more memory; the deployed inference runtime must use bounded indexes,
  streaming loads and capped caches.

## Current implementation step

The utterance-meaning adapter retains lexical `VERB` tokens as candidate
predicates even when no dependency argument was recovered. This prevents
argumentless/intransitive clauses from disappearing from the graph. It does
not infer missing arguments, resolve semantic roles, or claim that the
predicate token itself has been semantically understood.

The MASC source audit confirms a legacy CoNLL-2008 relation inventory; it
does not support direct UD-specific construction scoring. A trial mapping of
its `SUB` label to a clause category raised complete-parse coverage by one
sentence but reduced validation span F1 and VP/S category scores, so that
mapping was rejected rather than retained.

Coreference candidate generation now reads nominal spans from the full packed
chart rather than only the Viterbi-best parse, and retains all antecedents by
default. An explicit antecedent limit remains available for a separately
measured deployment profile. Candidate ranking is still heuristic and no
antecedent is automatically resolved; agreement, speaker attribution and
human-annotated document-level validation remain open requirements.

The current MASC/IAA work also exposed a test-fixture compatibility issue:
Round 1's global crosswalk parser must not disable the older per-lemma
Round 1 schema when the global header is absent. The parser now selects the
global parser only when its exact crosswalk header is present, otherwise it
falls through to the strict per-lemma parser. The preceding CI run failed on
that fixture before corpus acquisition; the fallback correction is awaiting
fresh validation.

## Non-goals and safeguards

- No neural model, embeddings-as-meaning shortcut, or opaque model confidence.
- No promotion of a grammatical dependency label to a semantic role without
  predicate-specific evidence.
- No silent selection from tied parses, senses or antecedents.
- No test-set-driven rule tuning.
- No unrestricted-understanding or human-level-intelligence claim until the
  end-to-end, held-out gates above are passed.
