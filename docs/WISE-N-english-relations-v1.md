# WISE English relation reasoning v1

**Status:** research implementation; rule reasoning is evidence-only and does not establish broad English understanding.

## What is being integrated

The engine in `wise_n/rules_engine.py` is Claude's standard-library Datalog-style engine. Its original saved rule packs, legacy `ConceptQuery` bridge, tests, benchmark and workflow are preserved. The hardened copy is kept on the dedicated `research/rulebook-meaning-integration-v1` branch; the original `research/rulebook-engine` branch is not overwritten.

`wise_n/utterance_rulebook_v1.py` consumes a validated `WISE.UtteranceMeaning.v1` graph. It maps supported assertions into safe symbolic facts, runs only the English semantics rules, and returns:
- derived facts with the inference rule, source relation IDs and supporting evidence IDs;
- unresolved mentions, candidate lexical senses and unsupported claims;
- grammatical and semantic roles as separate record types; and
- explicit positive/negative contradictions.

The input graph is never changed. `UtteranceReasoningResult.executable` is always false. The reasoner does not invoke the action planner.

## A new word can inherit a known relationship

Consider a new label, `zorbit`, for which WISE has no dictionary definition. Suppose an independently reviewed source or user-provided knowledge graph supplies:

```
subclass_of(zorbit, mammal)
subclass_of(mammal, animal)
subclass_of(animal, living)
```

The rulebook can derive:

```
subclass_of(zorbit, animal)
subclass_of(zorbit, living)
is_a(zorbit, living)
```

The useful capability is compositional inheritance: the system derives consequences from relationships it has evidence for. It has **not** discovered what the word `zorbit` means from its spelling. It also does not infer unrelated biological properties such as water requirements unless a separate validated domain rule and a grounded type mapping explicitly support them. Without the first grounded relation, `zorbit` remains unresolved. A hypothesis such as `zorbit subclass_of dragon` is retained as a candidate, not asserted as a fact.

This distinction matters: generalization from known relations is achievable; guessing the lexical meaning of a wholly ungrounded word is not.

## Implemented inference policies

| Relation family | Supported behaviour | Deliberate limit |
|---|---|---|
| Taxonomy | `subclass_of` transitivity; `hypernym` / `hyponym` direction normalization; `instance_of` to `is_a`; property inheritance through an explicit class chain | No class assignment from spelling or nearby words |
| Part / whole | `part_of` transitivity and inverse `has_part` | Detailed member/substance/component meronym subtypes need a typed importer and review |
| Lexical | `synonym` and `antonym` symmetry | Neither is assumed transitive; senses must be distinguished |
| Discourse | `corefers_with` symmetry when explicitly asserted | No automatic pronoun resolution or transitive coreference closure |
| Temporal | `before` / `after` inverse and transitive closure | Only explicit temporal precedence edges are used |
| Logic | Explicit `entails` transitivity | No generic rule that arbitrary relations entail one another |
| Event roles | Store selected semantic roles separately from grammatical roles | No subject=agent or object=patient shortcut |
| Causation | Preserve as candidate/direct evidence | No transitive causal inference |

The rule pack deliberately does not include a generic `related_to` inference. It also does not infer that `causes(A,B)` and `causes(B,C)` imply `causes(A,C)`; causal chains require mechanisms and context.

## The English relationship inventory still needed

“All English relationships” is not a finite list that can be completed by writing more Datalog clauses. English meaning spans multiple layers with different semantics and different evidence requirements:

1. **Lexical form:** inflection, irregular forms and suppletion, derivation, compounds, multiword expressions, spelling variants and pronunciation.
2. **Lexical-semantic:** synonymy, antonymy, polysemy, homonymy, hypernymy/hyponymy, meronymy/holonymy, entailment and lexical opposition. These are sense-sensitive.
3. **Taxonomic and ontological:** instance-of, subclass-of, type membership, properties, constraints, disjointness and inheritance.
4. **Part/whole and material:** component, member, substance, portion, container/content and collection relations.
5. **Predicate frames and semantic roles:** agent, patient, theme, experiencer, stimulus, recipient, beneficiary, instrument, source, destination, location, path, manner, cause and purpose. These are predicate-specific, not universal grammatical mappings.
6. **Grammar and syntax:** subject, object, indirect object, oblique, modifier, determiner, complement, coordination, subordination, clause attachment and dependency relations.
7. **Event structure:** predicate identity, argument structure, event participants, state/change, causation, enablement, prevention and result.
8. **Scope and logic:** negation, quantifiers, conjunction, disjunction, conditionals, modality, counterfactuals, comparison, focus and presupposition.
9. **Time and space:** before/after/during/overlap, duration, start/end, location, containment, direction, distance, topology and motion.
10. **Discourse:** coreference, anaphora, cataphora, bridging references, ellipsis, quotation, reported speech, deixis, turn-taking and topic continuity.
11. **Pragmatics:** requests, questions, commitments, politeness, implication, irony, speech acts and context-dependent intent.

WISE must represent these as separate typed relations or operators. Treating all of them as generic binary edges, or applying transitivity to every relation, would generate false meanings.

## Existing data sources and gaps

- **Open English WordNet 2026** is already present on the `development` ancestry as `wise_n/wordnet_semantics_v15.py`. The new helper performs bounded, on-demand lookups and returns candidate edges only. It does not load the whole lexical graph into the rule engine or select a sense.

**Important implementation boundary:** the current `UtteranceMeaning.v1` adapter does not extract a complete semantic relation graph from raw English. It creates predicate/event and participant hypotheses from prepared dependency analyses, while relation labels in source records are deliberately not read as predicted meaning. The new reasoner therefore operates on reviewed `SemanticRelation` edges or future independently validated relation extraction. The tests construct such graphs directly. The path from ordinary raw English through parsing, sense disambiguation and relation construction remains an open implementation milestone. The repository's v1.5 documentation records its release inventory and licensing obligations.
- **Universal Dependencies English treebanks** already support WISE's grammar evidence layer. Dependency labels are grammatical evidence, not semantic roles.
- **VerbNet, FrameNet and PropBank** are candidate predicate-frame/role sources. They need individual license, schema, provenance and annotation-compatibility review before data is imported.
- **MASC, SemCor and other human-annotated corpora** can test alternate senses, roles, disagreement and ambiguity. Corpus source rights and annotation rights must be reviewed separately.
- **Etymology** needs its own source-backed historical graph. WordNet synonymy or spelling similarity cannot establish historical origin.

The new WordNet API is intentionally optional. Pass an already-loaded graph to `wordnet_relation_candidates`; the helper caps senses and result count and preserves sense IDs, relation names, source version and target IDs. These candidates do not enter asserted rule facts.

## Verification boundary

The integration is behind the validated meaning graph, not beside or above the executor:

```
utterance
  -> syntax / lexical evidence
  -> UtteranceMeaning.v1 (source spans, competing readings, unresolved spans)
  -> rulebook (evidence-backed derivations + proof provenance)
  -> semantic adjudication / calibration
  -> explicitly supported SemanticFrame.v1 task
  -> existing UnifiedWISE / WorldTaskExecutor
  -> independent reference evaluation
```

A rule-derived fact does not become an executable command. The existing executor continues to reject unsupported/classification-only frames and compare supported task results with its independent reference evaluator. A future projection from meaning to TaskIR requires its own validator, confidence calibration, scope checks, authorization and tests. This branch does not modify that contract.

## Tests and promotion gates

The added tests cover:
- an unfamiliar term inheriting a known taxonomy and an associated generic property;
- hypothesized, negative and unsupported relations remaining separate;
- synonym/antonym symmetry without transitivity;
- temporal, part/whole and entailment closure;
- explicit contradiction reporting;
- grammatical/semantic role separation;
- ambiguous lexical senses remaining candidates; and
- bounded WordNet candidate lookup.

The integration should not be promoted on these unit tests alone. Next gates:
1. Run the full repository suite and the original rulebook benchmark.
2. Use independently authored, document-disjoint meaning graphs with two annotators and adjudicated disagreements.
3. Add hard negative cases: role swaps, PP attachment, misleading nearby words, negation scope, quantifier scope, coreference ambiguity and causal near-misses.
4. Report precision, recall, coverage, selective risk, contradiction rate, unresolved rate, proof completeness, latency and peak RSS.
5. Compare against no-rule, WordNet-only and simple transitive-closure baselines.
6. Only after those pass, design a separate calibrated meaning-to-SemanticFrame adapter. Keep the rulebook non-executable.

**Current claim:** WISE can perform bounded compositional inference over explicitly supplied relation evidence. It does not yet understand arbitrary unfamiliar English or infer a wholly unknown word's meaning without grounding evidence.
