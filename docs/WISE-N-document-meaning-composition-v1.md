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
- Pronoun resolution returns a ranked candidate set from preceding entity
  mentions. It does not select an antecedent, infer gender, or claim that
  recency alone establishes identity.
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

The shared document representation now ranks up to seven antecedent
hypotheses: five local candidates plus up to two salient earlier-paragraph
focus candidates. Grammatical subject prominence and explicit grounding
evidence contribute to the priority score. The score is a ranking heuristic,
not a calibrated probability. No candidate is automatically selected, and
unresolved references remain unresolved. Do not treat unit fixtures or
MASC predicate/dependency labels as coreference labels.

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
| Development | 10 | 341 | 95 | 9.61% | 14.87% | 7.10% | 51.68% |
| Test | 10 | 419 | 136 | 6.39% | 9.81% | 4.74% | 45.25% |

These are the all-candidate top-seven precision/recall/F1 scores. When scoring
only sources with human-annotated anaphoric links, pronominal F1 is 9.77% on
development and 6.62% on test. Speech-act accuracy was 100% on development and
99.67% on test. Candidate-generation coverage was 90.34% and 93.30%,
respectively. Gold-antecedent candidate coverage was 51.68% and 45.25%.
Automatic antecedent selection remained zero on both partitions.

The paragraph-memory change raised the test set's cross-paragraph true
candidate links from 3 to 32 (against 1,915 gold cross-paragraph links).
This is a meaningful recall improvement, but long-distance reference remains
weak. The seven-candidate configuration improves test F1 over the five-candidate
configuration, while still leaving most gold antecedents outside the candidate
set.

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

## Runtime boundary

The document composition layer uses bounded lists and hashes over existing
meaning graphs. It adds no neural parameters and does not load WordNet or
SemCor. The 2 GiB deployment claim remains unverified for the full WISE
application; the existing 512 MiB smoke test covers only the compact
utterance meaning inference path.
