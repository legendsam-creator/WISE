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
