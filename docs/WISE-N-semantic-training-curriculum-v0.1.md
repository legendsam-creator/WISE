# WISE-N semantic training and curriculum v0.1

## Purpose

This branch adds a reusable way to construct evidence-backed English training
objectives, prioritise the most informative examples, and fit existing WISE
linguistic learners with an explicit sample budget. It is not a user-facing game
system. The design takes inspiration from varied practice and adaptive
curriculum methods, but keeps the implementation aligned to WISE's semantic
representation and evidence requirements.

## Objective coverage

| Training objective | Evidence source | Current integration |
|---|---|---|
| Lexical retrieval | Open English WordNet 2026 sense inventory | Builds candidate-set tasks |
| Sense discrimination | Global WordNet SemCor annotations | Fits the v1.6 sparse WSD learner |
| Lexical relations | Typed OEWN sense/synset edges | Builds positive relation tasks; no invented negatives |
| Morphological analysis | UD FORM/LEMMA/FEATS | Fits the v1.5 suffixal morphology learner |
| Linguistic structure | UD FORM/LEMMA/UPOS/HEAD/DEPREL | Fits v1.7 POS, construction and argument statistics |
| Contextual substitution | Curated context-sensitive judgments | Label contract only; no automatic WordNet synonym substitution |
| Semantic scale ordering | Curated graded lexical judgments | Label contract only; no scale inferred from hypernymy |
| Compositional semantics | Curated utterance-to-meaning judgments | Label contract only; no synthetic gold meaning is generated |

The first release therefore uses actual existing labelled resources where their
scope is appropriate. It deliberately does not claim that an inventory edge or
a gloss overlap score is a gold contextual interpretation.

## Curriculum selection

The CurriculumSampler accepts only split=train items. Its deterministic greedy
selection combines relative ranking ambiguity, disagreement between independent
predictors, externally supplied error signals, evidence confidence and lexical
novelty, objective balancing, underrepresented target labels/senses, and
repeated-lemma penalties. Ranking ambiguity is
a selection heuristic, not a calibrated probability of correctness.

Prediction disagreement and ranking ambiguity are computed without reading the
gold label. Stable example IDs provide deterministic tie-breaking. If the budget
can cover all available objective types, the sampler guarantees objective
coverage before allocating repeats. The budget can be varied to measure quality
gained per labelled example rather than equating corpus passes with progress.

## Learner adapters

fit_word_sense_disambiguator rechecks the document-hash split used by the v1.6
SemCor experiment before fitting. evaluate_word_sense_model accepts only
development or test items and never fits or calibrates. The sample-efficiency
comparison fits fresh models from nested adaptive-curriculum subsets and
matched-size deterministic random subsets across multiple seeds. It evaluates
each on the same development split against MFS, gloss-overlap and contextual
NB. Inputs remain in memory; it does not reparse SemCor or reload WordNet at
every budget. This makes the training policy measurable rather than attributing
any gain to an MFS comparison alone.

fit_morphology_learner sends selected UD form/lemma/feature tuples into the
existing suffixal learner. fit_linguistic_transfer sends selected annotated UD
sentences into the v1.7 linguistic transfer learner, preserving gold dependency
evidence rather than converting it into guessed parser output.

## Evidence and safety boundaries

- Every item keeps its source, source reference, split, and confidence.
- The payload is an in-memory reference to structured annotations. Reports do
  not write source sentence text.
- WordNet edges are positive evidence only. Missing edges are not treated as
  negative labels.
- Synonyms are not automatically assumed substitutable in a sentence.
- WordNet hypernym depth is not an intensity/continuum scale.
- Contextual substitutions, graded semantics, and compositional meanings need
  reviewed labels or another validated source.
- Etymology and phonology are not generated from spelling similarity.
- Training and classification outputs remain evidence, not executable TaskIR.

## Validation

Run python -m pytest -q and
python -m benchmarks.semantic_training_v01 --output results/semantic_training_smoke.json.

The smoke benchmark uses a tiny synthetic fixture. It tests wiring, split
separation and sample-efficiency reporting; it is not a real-corpus performance
claim. The full regression suite runs in the branch-specific GitHub Actions
workflow. A later research gate must use the pinned OEWN 2026 and the existing
document-separated SemCor protocol, compare adaptive selection against random subsets and MFS/gloss overlap/current
WSD baselines, and report per-POS and per-lemma results on a frozen test split.
No full-corpus SemCor rerun is performed by the v0.1 workflow.
