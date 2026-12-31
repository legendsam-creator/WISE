# WISE v1.9 — Compositional morphology and contextual meaning

**Status:** experimental research baseline on `research/wise-morphology-context-foundation`. It is stacked on the separate LSE v1.9 research branch. It is not merged into `development` or `main` and does not replace the v1.8 connection-learning branch.

## Design objective

WISE should not need a stored entry for every possible English word form. It should reuse a compact set of lexical and grammatical rules to propose meanings for unfamiliar forms, then use phrase identity, part of speech, syntax and the surrounding context to choose among competing meanings. The design is compositional, not a claim that every word is transparently decomposable.

The processing order is:

`phrase/lexical-unit lookup → inflectional normalisation → derivational analysis → POS and syntactic constraints → lexical-semantic expansion → context ranking → select or abstain`.

A known lexicalised entry takes precedence over speculative segmentation. This prevents familiar strings such as *understand* from being automatically treated as *under* + *stand*.

## The connected baseline rules

### 1. Treat a phrase as a possible lexical unit

Before interpreting individual words, look for the complete expression in the lexical inventory. Open English WordNet stores multiword entries alongside ordinary lexical entries. A phrase such as *take off* can therefore have separate senses (for example, removal versus departure) and should be ranked as one target when the phrase has a lexical entry.

If no phrase entry exists, WISE may analyse its component words, but must not silently assume that their separate meanings compose into an established idiom.

### 2. Normalise inflection before deriving meaning

The existing `MorphemeRuleLearner` learns conservative surface-suffix → lemma-suffix transformations from annotated Universal Dependencies form/lemma pairs, grouped by morphological feature family. It supports reusable patterns such as:

- `played → play` (past form)
- `players → player` (plural form, where the UD evidence licenses it)
- `happier → happy` only when an observed rule supports that rewrite

Exact annotated forms are preferred. A changed form without an explicit inflectional feature is not promoted to a productive rule. Irregular suppletion and unsupported spelling changes remain limitations rather than guesses.

### 3. Use derivational affixes as typed meaning operators

The new layer proposes candidate structures using a small, inspectable set of English prefix and suffix priors. Examples include:

| Pattern | Candidate operation | Example inference |
|---|---|---|
| `re- + verb` | repetition / return | `replay` → play again |
| `un- + adjective` | negation / opposite | `unhappy` → not happy |
| `pre- + base` | before | `preview` → view beforehand |
| `-er + verb` | agent / instrument | `teacher` → one who teaches |
| `-ness + adjective` | state / quality | `kindness` → state or quality of being kind |
| `-less + noun` | absence | `careless` → lacking care |
| `-able + verb` | capability | `readable` → able to be read |

These are candidate generators, not universal rules and not definitions. A proposed stem must have lexical evidence in OEWN. A complete known lexical entry wins over speculative re-segmentation.

Where OEWN sense-level morphosemantic edges provide cross-part-of-speech links, `DerivationalAffixLearner` counts distinct base/derived lexical pairs and induces supported suffix → semantic-role patterns (such as agent). These support counts are evidence of recurrence, not calibrated probabilities. The general affix priors are explicitly labelled separately from corpus-induced rules.

### 4. Constrain candidates with grammar

Part of speech constrains which bases and derived forms are compatible. The contextual model also retains word order, local lexical cues, POS combinations, positional features and shallow POS-derived syntactic-frame hypotheses already present in WISE's SemCor WSD layer.

UD's dependency labels and feature bundles provide the broader grammatical inventory. This version learns morphology and dependency-construction statistics from UD English-EWT, but it does not claim to run a full dependency parser over arbitrary user text. Shallow syntactic hypotheses are evidence, not gold attachments.

### 5. Connect lexical meaning through a semantic graph

OEWN provides sense inventories, synonym sets, definitions, examples and typed semantic relations. WISE expands a candidate with its own gloss, synonyms and a bounded hypernym-definition neighbourhood. Morpheme operators transform the candidate gloss rather than inventing an unconstrained definition.

For example, the candidate `re- + play` is represented as a repetition operation applied to an attested sense of *play*. If *play* itself is ambiguous, each candidate base sense remains a separate interpretation.

### 6. Let context rank alternatives through LSE v1.9

Each candidate sense or compositional reading becomes a separate `InterpretationView` for the same target expression. The views share the same predicate and target/context participants; their evidence differs by candidate gloss, semantic overlap, morphology and context features.

`LenticularEvidenceModel` is trained from SemCor annotations as positive/negative candidate-view examples. Training is document-balanced and streamed to avoid retaining every expanded view in memory. The train documents fit the model; a document-separated development split selects confidence and margin thresholds; the frozen test split is used only once for evaluation. The training method rejects document IDs from validation and test.

A high-ranked view is selected only when its support, posterior and margin meet the chosen thresholds. Otherwise WISE returns an ambiguous or abstained result. A one-candidate morphological decomposition can be proposed without being reported as a context-validated meaning.

The LSE information-gain interface is used to surface a potentially useful distinguishing context cue. Current cue likelihoods are heuristic contrasts derived from candidate terms; they are **not calibrated observation probabilities** and are not presented as measured learning value.

### 7. Connect selected meanings to WISE's shared SemanticFrame

`MeaningAnalysis.to_semantic_frame()` converts the candidate set into the shared `SemanticFrame` envelope under `WISE.CompositionalMeaningPrediction.v1`. This is a classification/evidence artifact, not an executable task.

The frame preserves:
- the complete ranked candidate set, candidate provenance, lexical sense ID, derivational operation and morphemes;
- separate support and posterior scores (neither is relabelled as calibrated confidence);
- the exact support, posterior and margin thresholds and whether they came from document-disjoint development calibration or the fixed fallback;
- the next discriminating observation proposed by LSE, where available.

Only a candidate satisfying all three recorded gates can be selected. An ambiguous or abstained result has no selected candidate; when a target span is supplied, it becomes `UnresolvedEvidence` instead of positive `SemanticEvidence`. The `SemanticFrame.executable` property remains false for this schema, and `WorldTaskExecutor` rejects it. The meaning layer can therefore participate in WISE's common interpretation/evidence boundary without being mistaken for an authorised instruction or bypassing independent execution verification.

## Lumosity-inspired task separation

Public Lumosity descriptions identify distinct language-game activities: Taking Root focuses on combining word roots, Contextual on choosing words that fit a sentence, Editor's Choice on synonym/distractor discrimination, and Continuum on ordering words by degree of meaning. These are useful as separate evaluation task families for WISE: morphology composition, contextual selection, near-synonym discrimination, and semantic gradience. This design uses only the publicly described task concepts; it does not claim access to Lumosity's proprietary training algorithms or internal datasets.

## Data and evaluation

- **Inflection and grammar inventory:** Universal Dependencies English-EWT training data, pinned to commit `491be069d36e378f67c29f183699eea88308ea42`.
- **Sense supervision:** Global WordNet SemCor, pinned to commit `8512d600358e22e383a777d22872b42f4487bcaf`. Document splits are kept separate, including genre-qualified document IDs.
- **Lexical and morphosemantic inventory:** Open English WordNet 2026 release, checksum-verified in CI.
- **Baselines:** WISE v1.6 most-frequent-sense and sparse contextual log-odds predictors.
- **Report:** top-1 accuracy, candidate coverage, selective precision/recall/coverage, false selection rate, unseen-lemma slices, learned rule inventory, timings and peak RSS. Thresholds are selected on development documents only.

SemCor provides token-level lexical sense annotations, not a broad gold dataset of multiword-expression senses. The report therefore treats phrase-entry counts as inventory statistics and phrase selection as controlled unit-test coverage, not as a phrase-level corpus benchmark. A phrase-annotated held-out benchmark is still required.

## Release guardrails and limitations

1. Do not claim open-vocabulary understanding merely because an affix can be split from a known root.
2. Do not merge candidate senses that have the same spelling but different contextual or grammatical roles.
3. Preserve lexicalised exceptions, idioms, irregular forms and POS ambiguities.
4. Do not promote an affix or context rule using test data.
5. Do not relax precision/coverage gates to make a benchmark appear successful. If no candidate meets the development gate, keep the system selective and report that the gate was not met.
6. This is a linguistic inference component. It does not produce executable TaskIR or authorise actions.

## Source references

- Universal Dependencies morphology: https://universaldependencies.org/u/feat/
- Universal Dependencies syntax and relation inventory: https://universaldependencies.org/u/dep/
- UD English-EWT: https://universaldependencies.org/treebanks/en_ewt/index.html
- Open English WordNet: https://github.com/globalwordnet/english-wordnet
- Global WordNet SemCor: https://github.com/globalwordnet/semcor
- Princeton WordNet overview: https://wordnet.princeton.edu/
- Lumosity language games: https://www.lumosity.com/en/brain-games/language-games/
- Lumosity word games: https://www.lumosity.com/en/brain-games/word-games/
