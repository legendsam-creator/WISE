# WISE document meaning composition v1

## Purpose

`wise_n/document_meaning_v1.py` composes existing `UtteranceMeaning` graphs into one
document-level representation. It does not replace the lexical, morphology,
contextual-sense, predicate-role, evidence, or rule-reasoning layers. It keeps
their utterance graphs intact and adds references between them.

## Representation

`DocumentMeaning` contains:

- the original ordered `UtteranceMeaning` objects;
- `ParagraphNode` boundaries supplied by source structure, with evidence references;
- `ClauseNode` records linked to existing event and predicate IDs;
- cross-utterance `DiscourseReference` candidates with source/target mention IDs;
- `SpeechActFrame` and `QuoteBoundary` candidates;
- evidence records for every generated clause, anaphora, speech-act, and quote cue.

The document validator rejects dangling event, mention, clause-parent, and
evidence references. It also rejects any discourse or speech-act record whose
status is not `candidate`. `DocumentMeaning.executable` is always false.

## Conservative interpretation policy

- Clause links use explicit connective cues where available. They remain
  candidates; the current version does not prove causal, temporal, conditional,
  concessive, or complement semantics.
- Anaphora returns a ranked candidate set from preceding entity mentions.
  Cataphora is represented separately as a `cataphora_candidate` only when a
  later non-pronominal mention is in the same sentence, an overt clause boundary
  separates it from the pronoun, and the target has subject-level grammatical
  evidence. Neither relation selects an antecedent or infers gender.
- Plural pronouns are not linked to an arbitrary singular mention.
- Speech-act labels use surface punctuation and a small set of explicit command
  cues. They are not a complete pragmatic interpretation.
- Quotation spans preserve paired delimiters; speaker attribution is unresolved.

## Held-out evaluation contract

`benchmarks/document_meaning_eval_v1.py` accepts a JSONL test set containing
one record per document. Every record must have a unique `document_id`,
a held-out split (`dev` or `test`), a `source`, an `annotator_id`, and an
ordered `utterances` array. Optional gold annotations use character spans local to
each utterance:

- `gold_coreference`: source span and one or more antecedent utterance/span
  pairs; multiple antecedents represent genuine annotation ambiguity.
- `gold_clauses`: predicate span and clause relation.
- `speech_act`: human annotation for the utterance.

The report separates pronominal antecedent precision/recall, multi-antecedent
candidate coverage, candidate-generation coverage from gold-antecedent coverage,
cataphoric/unresolved pronouns, prior/same-sentence errors, cross-paragraph
links, bridging/split exclusions, and speech-act accuracy. Clause metrics are explicitly not applicable when the
source supplies no clause-relation gold labels. It exports aggregate counts
only. GUM's RST and shallow discourse-relation layers are not yet evaluated.

The GUM importer aligns token surfaces directly against each annotated
sentence before converting mention spans. It builds referent clusters from
GUM's Wikification identity annotations and explicit WebAnno coreference
relations; all earlier mentions in the same annotated cluster are gold
antecedent candidates. This avoids treating the direction of a generic
coreference edge as an antecedent direction, and avoids nearest-mention
guessing. Bridging and split relations are counted separately and excluded
from coreference scoring.

The shared document representation ranks at most seven hypotheses. It may
reserve up to two slots for same-sentence cataphora candidates when an overt
clause boundary and target subject evidence are present. When earlier-paragraph
focus candidates are also available, it reserves one future-reference slot,
four local slots, and up to two paragraph-focus slots so cataphora does not
crowd long-distance discourse memory out of the budget. Subject evidence can
come from an explicit grammatical participant role or a narrow surface pattern
where the candidate mention precedes a predicate with no intervening content
noun and at most four auxiliary, negation, or short-adverb tokens. A
predicate-typed mention is eligible as a possible entity only when this
independent subject evidence exists. These are candidate-only dual readings,
not a reassignment of the token's predicate interpretation. Remaining slots
preserve local anaphora and salient earlier-paragraph focus. Grammatical
prominence, recency and grounding evidence contribute to a heuristic priority
score; it is not a calibrated probability. No candidate is automatically
selected, and unresolved references remain unresolved. Do not
treat unit fixtures or MASC predicate/dependency labels as coreference labels.

## Human-annotated evaluation sources

The paragraph/coreference evaluator uses the pinned Georgetown University
Multilayer Corpus release V12.2.0, evaluating its official dev and test
partitions separately. The loader reads WebAnno TSV3 referent/coreference
annotations and TEI sentence/paragraph/speech-act structure. GUM is never used
to train the linguistic-transfer model; that model is trained on the pinned
UD English Web Treebank training partition only.

Only five genres with explicit CC-BY source-license statements on the GUM
license page are included: academic articles, Wikipedia biographies, Wikimedia
interviews/news, and Wikivoyage. Courtroom documents are excluded from this
run because the source documentation says only some courtroom oral arguments
are public domain; this requires per-document verification. Non-commercial
genres, including essays, fiction, and WikiHow, and Reddit data are excluded.
Each GUM partition contributes ten documents across the five included genres.
The raw JSONL and corpus text are transient and are not uploaded; only
aggregate metrics are retained.

### GUM results and limitations

| Partition | Documents | Sentences | Paragraphs | Antecedent F1 | Precision | Recall | Gold-source coverage |
|---|---:|---:|---:|---:|---:|---:|---:|
| Development | 10 | 341 | 95 | 9.55% | 15.40% | 6.92% | 52.94% |
| Test | 10 | 419 | 136 | 6.53% | 10.28% | 4.78% | 44.69% |

These are the all-candidate top-seven precision/recall/F1 scores. When scoring
only sources with human-annotated anaphoric links, pronominal F1 is 9.70% on
development and 6.75% on test. Speech-act accuracy was 100% on development and
99.67% on test. Candidate-generation coverage was 90.34% and 93.30%,
respectively. Gold-antecedent candidate coverage was 52.94% and 44.69%.
Automatic antecedent selection remained zero on both partitions.

The current candidate-only cataphora rule produced 95 development and 51 test
future-reference hypotheses; these are excluded from the prior-antecedent
coreference score. Cross-paragraph true candidate links were 71/2,195 on
development and 28/1,915 on test. The quota change preserves paragraph-focus
slots when future-reference candidates compete for the same seven-slot budget,
but long-distance reference remains weak.
The GUM test result remains a post-hoc diagnostic, not a blind final score.

**Evaluation integrity:** the initial GUM test results were inspected to
diagnose annotation-direction and cross-paragraph errors, and those findings
informed later rules. The current test score is therefore a post-hoc diagnostic,
not an untouched final holdout. GUM development was used for rule refinement;
a new, license-compatible independent test corpus is still required for a
final unbiased generalisation claim. GUM RST and shallow discourse-relation
layers are not yet evaluated, and this benchmark does not provide clause
attachment gold.

MASC remains the source for the existing held-out sentence-level dependency
and predicate-argument evaluation. Its current documentation marks the full
coreference/discourse annotation layers as in production, so it is not treated
as the source of document-level coreference gold labels.

### Independent targeted GAP pronoun benchmark

The GAP Coreference Dataset is pinned to repository revision
\`83135f26025cdd705c04f77e940d0c9201116b80\`. It contains human-labeled
pronoun-to-two-name candidate pairs, so it is an independent check of targeted
pronoun linking, not a full-document coreference benchmark. The repository
license is Apache-2.0; underlying Wikipedia source text retains its applicable
CC BY-SA terms. The workflow downloads development and validation partitions
transiently, exports aggregate metrics only, and trains only on the pinned UD
English Web Treebank training partition. GAP examples are not used to train
the linguistic-transfer analyzer; the GAP development split is used only for
the separate compact candidate-ranker asset.
The GENTLE partition was excluded because its declared CC BY-NC-SA license is
not compatible with the project's intended commercial-use constraints.

| Partition / policy | Examples | Gold candidate pairs | F1 | Precision | Recall | Gold name-span detection | Future gold-pair coverage |
|---|---:|---:|---:|---:|---:|---:|---:|
| Development, new candidate-generation rules, baseline ranker off | 2,000 | 1,799 | 55.66% | 50.73% | 61.65% | 99.94% | 62.04% (219/353) |
| Validation, new rules, baseline ranker off | 454 | 392 | 55.81% | 50.41% | 62.50% | 100.00% | 66.25% (53/80) |
| Validation, packaged ranker on | 454 | 392 | 56.45% | 51.47% | 62.50% | 100.00% | 66.25% (53/80) |
| Historical blind test, pre-rule-change snapshot only | 2,000 | 1,773 | 49.25% | 46.20% | 52.74% | 99.89% | 27.84% (93/334) |

Prior-position gold-pair coverage after the generation changes was 61.55% on
development (890/1,446) and 61.54% on validation (192/312). Candidate-source
coverage was 99.55% and 99.34%, respectively. Detected-but-unlinked gold name
mentions fell from 829 to **689** on development and from 175 to **147** on
validation. Future-reference coverage rose from 31.73% to **62.04%** on
development and from 38.75% to **66.25%** on validation. The seven-candidate
limit and zero automatic antecedent selections are preserved.

The remaining development generation rejections include 88 future candidates
without sufficient subject evidence, 25 without a detected overt clause
boundary, 54 candidate names still classified only as predicates, and 91
prior-position candidates with other unresolved generation failures. Name
detection is near complete; the remaining work is syntactic eligibility and
candidate ranking.

The packaged pairwise ranker was trained on 1,288 development candidate pairs.
On validation it raised F1 from 55.81% to **56.45%** and precision from 50.41%
to **51.47%**, with recall unchanged at 62.50%. It is therefore a modest
ranking improvement, not a large semantic breakthrough.

The GAP blind test was run exactly once on the earlier pre-rule-change
snapshot. Its 49.25% F1 is now a historical result, **not an independent
evaluation of the current branch**. It has not been rerun, and must not be used
for further tuning. The current candidate-generation and ranking changes have
only development/validation evidence; another untouched corpus is required for
a new independent final evaluation.

### Development-fitted candidate ranking

The baseline candidate generator now exposes a bounded offline diagnostic mode
(up to 512 candidate hypotheses) so training can inspect candidates beyond the
seven links retained by device inference. This larger budget is for corpus
analysis and training only; it is not used by the finished runtime.

A compact symbolic ranker is fitted on GAP development labels only using
pairwise preferences between each annotated positive and negative candidate.
It uses explicit, inspectable features: recency, target grammatical-role
evidence, paragraph locality/distance, grounding status, prior/future
direction, and overt clause-boundary evidence. The ranker is a small
regularized linear scoring rule, not a neural network. The packaged
`wise_n/document_candidate_ranker_v1.json` asset is loaded by default for
document composition; its learned score is blended at 0.2 with the existing
evidence-based priority rather than replacing it, and only for same-paragraph
candidate ranking. Cross-paragraph focus keeps the baseline priority because
GAP does not provide discourse-distance supervision. Baseline comparisons can
explicitly disable it. The model is about 2 KB and contains eleven scalar
weights. It can only reorder candidate links that the grammar/evidence layer
already generated; it cannot create a mention, bypass cataphora evidence
gates, select an antecedent, or authorize execution.
Validation is kept separate for model selection. The official GAP test split
must remain closed to further tuning after its one-time final evaluation.

## Runtime boundary

The document composition layer uses bounded lists and hashes over existing
meaning graphs. It adds no neural parameters and does not load WordNet or
SemCor. The constrained smoke now loads the packaged document ranker and
executes 250 repeated document-composition operations. This is still a
component-level smoke, not proof that the complete WISE application,
background services, and all loaded lexical assets fit under 2 GiB. The
complete-runtime acceptance test on the target Windows device remains required.
