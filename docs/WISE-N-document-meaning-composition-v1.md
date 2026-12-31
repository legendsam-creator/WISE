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
`split: test`, a `source`, an `annotator_id`, and an ordered
`utterances` array. Optional gold annotations use character spans local to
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

The GUM test-only import aligns token surfaces directly against each annotated
sentence before converting mention spans. It builds referent clusters from
GUM's Wikification identity annotations and explicit WebAnno coreference
relations; only earlier mentions in the same annotated cluster are gold
antecedent candidates. This avoids treating the direction of a generic
coreference edge as an antecedent direction, and avoids nearest-mention
guessing. Bridging and split relations are counted separately and excluded
from coreference scoring. Do not treat unit fixtures or
MASC predicate/dependency labels as coreference labels.

## Human-annotated evaluation sources

The paragraph/coreference evaluator uses the pinned Georgetown University
Multilayer Corpus release `V12.2.0`, restricted to its official `test`
partition. The loader reads the WebAnno TSV3 referent/coreference annotations
and TEI sentence/paragraph/speech-act structure. It never uses GUM train or
development documents.

Only five genres with explicit CC-BY source-license statements on the GUM
license page are included: academic articles, Wikipedia biographies, Wikimedia
interviews/news, and Wikivoyage. Courtroom documents are excluded from this
run because the source documentation says only some courtroom oral arguments
are public domain; this requires per-document verification. Non-commercial
genres, including essays, fiction, and WikiHow, and Reddit data are excluded.
The pinned V12.2.0 test partition contributes ten documents across the five
included genres. The raw test JSONL is transient and is not uploaded; only
aggregate metrics are retained.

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
