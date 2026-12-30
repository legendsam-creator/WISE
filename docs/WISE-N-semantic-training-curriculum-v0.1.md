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
novelty, objective balancing, predicted-sense diversity, and repeated-lemma
penalties. Predicted-sense diversity is derived from model hypotheses, never
from gold target labels. Ranking ambiguity is a selection heuristic, not a
calibrated probability of correctness.

For SemCor, example IDs are independent of gold synsets and query predictors
receive copies whose gold-synset field is blank. The sampler never reads the
target or annotation payload. Stable example IDs provide deterministic
tie-breaking. If the budget can cover all available objective types, the
sampler guarantees objective coverage before allocating repeats.

## Learner adapters

fit_word_sense_disambiguator rechecks the document-hash split used by the v1.6
SemCor experiment before fitting. evaluate_word_sense_model accepts only
development or test items and never fits or calibrates. The synthetic smoke comparison fits fresh models from deterministic nested
subsets. The real SemCor experiment is iterative: each adaptive round fits on
the already selected training labels, predicts over the remaining unlabelled
training pool, then selects the next batch. The random arm shares the same
seeded bootstrap and adds the same number of random examples. Both arms are
evaluated against MFS, gloss-overlap and contextual NB on the same
document-held-out development split. Test documents are evaluated only at the
predeclared primary and full-query-pool checkpoints. In the completed SemCor
run, the query pool was 4,000 examples sampled independently of labels from
150,812 lemma/POS-queryable training examples; the 4,000-example checkpoint
was not full SemCor training data. At the primary 400-example test checkpoint,
adaptive contextual-NB top-1 accuracy was 0.134 percentage points below
random, despite 1.453 points more prediction coverage. On the development
split, adaptive contextual-NB accuracy was 0.455 points lower at 400 examples
and 2.788 points lower at 1,200. The current adaptive policy therefore did not
demonstrate an accuracy or sample-efficiency improvement. See the completed
[real SemCor result and analysis](WISE-N-semcor-adaptive-sampling-v0.1.md#completed-real-corpus-result).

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

The smoke benchmark uses a tiny synthetic fixture and is only a wiring test.
The real-corpus workflow is
`.github/workflows/wise-n-semcor-adaptive-sampling-v01.yml`. It downloads the
pinned SemCor and OEWN inputs once, parses the corpus once, and reuses the
in-memory document splits and WordNet graph across every seed and budget. Only
aggregate results are uploaded. This experiment tests sample efficiency for
SemCor word-sense selection, not open-domain sentence comprehension.
