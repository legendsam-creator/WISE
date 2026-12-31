# WISE-N research roadmap

These are research objectives, not current capabilities or guaranteed outcomes. Each objective requires independent, reproducible evidence.

## Goal 1 — unify the existing architecture

**Near-term objective.** Place lexical, contextual, symbolic and sparse statistical learners behind shared interfaces and a versioned semantic representation.

Release gates:

- Every learner preserves provenance, confidence and unresolved evidence.
- Existing ConceptQuery TaskIR remains backward compatible.
- Classification results cannot be executed as commands.
- All query execution passes through one executor contract and independent verification.
- Legacy release tests remain green.

## Goal 2 — demonstrate robust understanding of varied human instructions

Move from project-authored examples toward independently authored, previously unseen human instructions across multiple domains, writing styles and sentence structures.

Measure exact semantic interpretation, execution accuracy, abstention coverage, selective accuracy, ambiguity handling, calibration and domain transfer. Report results by language and task; do not rely on aggregate accuracy alone.

## Goal 3 — broader natural-language understanding

Investigate more varied grammar, coreference, ellipsis, compositional references, negation, quantification, temporal expressions, modality, implicit constraints and conversational context. "Unrestricted" is a research direction, not a finite pass/fail claim.

## Goal 4 — open-domain conversation

Develop multi-turn interaction, context tracking, clarification, explanation, topic shifts and grounded responses. Evaluate factuality, coherence, context retention, appropriate abstention and resistance to unsupported assumptions.

## Goal 5 — independent reasoning-operator discovery

**v1.4 prototype:** WISE can mine bounded typed graph-path operators from source-target demonstrations, reject candidates that also explain training counterexamples, and keep each proposal non-executable until a separate validation split passes. It then measures the promoted operator on an untouched held-out split. This is a first graph-path operator family, not arbitrary program synthesis.

Next gates: discover composable transformations with explicit preconditions and predicted effects; vary graph schemas and relation types; validate on independently authored tasks; and add adversarial counterexamples and noisy examples.

## Goal 6 — measure broader generality

Test transfer to unfamiliar tasks, domains and environments; learning efficiency from limited examples; adaptation without catastrophic forgetting; and robustness under distribution shift. Compare against strong, fair baselines and publish failures as well as successes.

## v1.5 — learn linguistic structure for domain transfer

Add morphology-aware lexical grounding and evidence-labelled linguistic structures. Learn inflectional suffix transformations from annotated form/lemma pairs; keep derivation, semantic relationships, syntactic constructions and etymological origins as separate evidence classes. Feed unambiguous learned lemmas into the existing semantic interpreter, while preserving abstention for unresolved or conflicting forms.

Release gates:

- Train morphology rules only on an annotated training split and evaluate unseen lemmas on a separate test split.
- Demonstrate that inflected forms of newly learned domain vocabulary can be grounded without individually listing every surface form.
- Do not infer a word's meaning, synonymy, or etymology from spelling similarity.
- Record provenance, support, confidence, and unresolved candidates.
- Report morphology coverage and selective accuracy separately.
- Keep syntactic-pattern coverage distinct from parsing accuracy.
- Preserve v1.4 TaskIR, execution, verification, and full regression tests.

## Research integrity

- No claim of unrestricted language understanding, open-domain competence or general intelligence without evidence.
- Do not confuse memorization, template coverage or a high selective score at low coverage with general understanding.
- Keep training, validation and final test data separated.
- Keep learned predictions separate from executable actions.
- Report limitations, compute, memory, latency, coverage and error distributions.


## v1.6 — open-domain English research

The next stage targets open-domain English generalisation, context-sensitive word-sense selection and source-backed etymology. It does not claim that literal unrestricted understanding can be proven by a finite benchmark. Work is split into independent syntax, sense-selection, compositional-meaning and historical-lexicon gates.

See [the v1.6 open-English research plan](WISE-N-v1.6-open-english-research-plan.md) for architecture, candidate datasets, data-rights checks, metrics and acceptance thresholds. This is a research plan, not a statement that v1.6 capabilities already exist.

### v1.6-B — initial contextual word-sense-selection prototype

The development branch now includes a non-neural SemCor-based WSD prototype. It compares MFS, WordNet gloss overlap and sparse contextual Naive Bayes on source-document-held-out splits. Confidence selection uses development documents only; the test split is frozen. The CI report records candidate coverage, accuracy, ranking, calibration and selective risk/coverage. This is a research baseline, not yet a reliable all-English disambiguator.


## v1.8 — example-driven semantic connection learning

A separate experimental subsystem now targets reusable relationship learning
rather than direct WordNet role lookup. It induces participant-role patterns
from positive and negative subject–relation–object examples, validates them on
document-disjoint evidence, and learns bounded two-edge relation composition.
Derived connections retain premise evidence and remain hypotheses rather than
being inserted as facts.

This first implementation consumes structured examples and caller-supplied
concept categories. It does not yet parse arbitrary English or autonomously
discover concept categories. The dedicated benchmark is synthetic and is a
mechanism test, not evidence of open-domain understanding. See
[the v1.8 connection-learning design](WISE-N-v1.8-connection-learning.md).


## v1.8 — linguistic-to-connection integration

The next experiment connects WISE's existing English linguistic analyzer to
the independent v1.8 connection learner. It aligns entity spans, extracts
candidate participants and predicate/context evidence, grounds entity concepts
through a train-fitted lexical entity-type learner plus UD/POS and morphology
signals, and optionally contributes unambiguous Open English WordNet taxonomy
evidence.

Contrastive examples are generated from annotated relation pairs and
unannotated ordered pairs within the same sentence. Two-edge compositions
are generated from document-local relation paths. The learner validates
patterns on a document-disjoint development set and evaluates on a separate
in-domain test set and the corpus OOD paper split. False-acceptance rates are
compared with entity-type-only, surface-pair memorization and path-sequence
baselines. New relation label invention is not evaluated because the SciER
OOD split uses the same nine labels as training; the key test is transfer to
new entities and combinations.

The corpus supplies gold entity mentions and relation labels. This isolates
connection induction and composition from entity recognition, and gold path
edges make composition an oracle-premise experiment rather than an
end-to-end extraction result. Unlinked pairs are weak negatives because
missing annotation is not proof of a false relation. Results must be
reported with these limits. Dataset files are fetched at CI runtime from a
pinned upstream commit and are not committed to WISE. See
[the v1.8 linguistic connection integration design](WISE-N-v1.8-linguistic-connection-integration.md).


---

## Goal 7 — meaning-centred understanding

**Research objective:** WISE should construct a coherent, inspectable interpretation of what an utterance expresses, preserve competing interpretations when the evidence is insufficient, and use that representation as the basis for later reasoning. Better word prediction alone is not sufficient evidence of understanding.

This goal builds on the existing v1.7 linguistic-transfer, v1.8 semantic-connection and v1.9 Lenticular Semantic Engine research. Those systems provide useful components, but none is a complete natural-language meaning system. In particular, v1.7 argument hypotheses are not a full dependency parse; v1.8 connection induction depends on supplied concept and relation evidence; and current LSE/SciER candidate-view recurrence is not validated view-selection accuracy.

### Stage 1 — shared utterance meaning representation

**Status: initial contract implemented on research/utterance-meaning-v1.**

Introduce WISE.UtteranceMeaning.v1 as a non-executable graph that separates:
- source mentions from canonical entities;
- predicates from event instances;
- semantic participant roles from grammatical roles;
- event frames from relations between events/entities;
- polarity from modality;
- asserted claims from inferences, hypotheses and unknowns;
- selected interpretations from unresolved alternatives;
- evidence and provenance from the claims they support.

The contract includes explicit scope operators for negation, modality, quantification, conditionals, causality, temporal relationships, reported speech and focus. It includes cross-mention discourse links and source-offset validation.

**Exit gate:** serialization and invariant tests pass; invalid or unsupported references fail closed; the representation remains separate from executable TaskIR; existing WISE task schemas remain backward compatible.

### Stage 2 — syntax-to-predicate and participant grounding

**Status: conservative adapter implemented on research/utterance-meaning-adapter-v1; the independent accuracy gate is not yet passed.**

The new adapter projects v1.8 PreparedSentence outputs into UtteranceMeaning.v1 and accepts predicate-scoped LSE candidate cases without importing the separate LSE branch. It:

- preserves exact source offsets and creates unresolved mentions for dependency arguments not covered by supplied entity spans;
- creates a separate predicate and event candidate for each supported dependency head;
- stores nsubj, obj, iobj, obl, passive labels and other dependency edges as grammatical roles while leaving semantic roles unresolved;
- carries predicate, mention, argument and LSE evidence with provenance;
- canonicalizes mirrored LSE pair views, keeps alternative role mappings scoped to one predicate and one participant pair, and retains other participants in each alternative frame;
- keeps distinct predicates as coexisting events and never uses source relation labels as predicted meaning.

Focused regression coverage includes active/passive alternations, multiple predicates, shared participants, ambiguous and single LSE views, unresolved arguments, source offsets and cross-document checks. The output remains non-executable and no candidate view is automatically selected.

**Exit gate:** independently annotated predicate/argument cases must meet preregistered precision and coverage on document-separated human text. LSE view-selection accuracy remains unverified because current SciER annotations do not supply gold attachment/view labels. This gate is therefore still open.

Implementation detail: [Utterance Meaning Adapter v1](WISE-N-utterance-meaning-adapter-v1.md).
See also [the Stage 1 meaning graph contract](WISE-N-utterance-meaning-v1.md).

### Stage 3 — compositional semantics

Build meaning by composing predicates, participants, modifiers, clauses and operators. Start with event arguments and modifiers, then coordination, embedding, negation, modality, quantifier scope, temporal order and causal relations.

Use contrastive pairs where small changes must change the graph, and paraphrases where different syntax should preserve the same meaning. Preserve scope and attachment alternatives instead of flattening the sentence into an unordered bag of words.

**Exit gate:** exact meaning-graph and semantic-role metrics improve over transparent baselines on unseen compositions and constructions. Report every phenomenon separately.

### Stage 4 — discourse understanding

Connect mentions across sentences using explicit coreference/anaphora links. Add ellipsis and omitted-argument hypotheses only when supported by the discourse context. Preserve multiple antecedent candidates and ask for clarification or abstain when evidence does not resolve them.

**Exit gate:** document-separated evaluation on human-written multi-sentence examples measures reference resolution, ambiguity, context retention and false-link rates. No pronoun is resolved solely because one candidate is nearby.

### Stage 5 — evidence-carrying reasoning

Build bounded inference operators over the meaning graph:
- entailment and contradiction;
- temporal ordering and event consistency;
- causal links, kept distinct from correlation or narrative order;
- quantifier and scope reasoning;
- contextual inference with explicit premises.

Each conclusion must record its premises, rule/operator, provenance, confidence, and claim status. A derived conclusion remains inferred or hypothesized; it is never silently rewritten as a directly observed fact.

**Exit gate:** independently checked proofs or counterexamples, held-out operator compositions, adversarial negatives, and calibrated abstention. Proposed operators remain non-executable until separately validated.

### Stage 6 — independent generalisation

Build a human-authored, document-separated English meaning benchmark. Hold out domains, vocabulary, paraphrases, grammatical constructions, predicate combinations, discourse contexts and reasoning operators. Include unknown, ambiguous, contradictory and out-of-scope inputs.

Report exact graph accuracy, predicate detection, semantic-role precision/recall/F1, sense ranking, scope accuracy, discourse-link accuracy, inference correctness, contradiction detection, calibration, coverage, selective risk and unsupported-claim rates. Compare against fair symbolic and compact-model baselines where feasible.

**Exit gate:** preregistered thresholds are met on untouched test data across multiple domains and genres. Synthetic relational-world results remain useful mechanism tests but cannot substitute for this gate.

### Implementation order and research integrity

Implement one stage at a time, with focused tests and reproducible evaluation before advancing. Do not merge a downstream stage into the development line while its upstream contract or evidence gates are failing. Keep the v1.8, LSE and utterance-meaning research branches isolated until their dependencies are reviewed.

The roadmap is an intended research programme, not a claim that these capabilities already exist. A larger vocabulary, higher SemCor word-sense accuracy, a candidate relation, or structural recurrence must not be described as general understanding without independent end-to-end evidence.

See [the Utterance Meaning v1 contract](WISE-N-utterance-meaning-v1.md) and the implementation branch research/utterance-meaning-v1.
