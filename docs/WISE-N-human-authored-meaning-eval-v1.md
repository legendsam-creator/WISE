# WISE-N Human-Authored Meaning Evaluation v1

**Status:** Run #212 (`52947527270`, commit
`7859705a1b5b1ec4b2a6b0e3bcf8e7dff19f323d`) passed the focused parser
tests, complete repository regression suite, full corpus acquisition,
MASC XML structure inspection and full multi-annotator archive parse. The
Round 1 global WordNet 3.1 crosswalk is now validated against the downloaded
archive. IAA sentence-index joins require explicit sequential item IDs;
shape-compatible ordinal joins are rejected. These results validate corpus
ingestion and mapping coverage, not WISE semantic accuracy or unrestricted
English understanding.

## Why more than one dataset is needed

No single source identified so far has all required annotation layers.
The evaluation therefore retains distinct source tiers instead of combining
incompatible labels or treating missing annotation as "unresolved".

| Source | Human annotation available | What it can evaluate | What it cannot establish |
|---|---|---|---|
| MASC-CONLL | Predicate markers, PropBank/NomBank argument labels, token spans and syntactic dependencies | Predicate anchors, predicate-to-participant attachments, semantic roles, available grammatical relations | General-domain coverage by itself; annotator disagreement unless the source provides it |
| MASC Word Sense Sentence Corpus | Multiple human WordNet 3.1 sense judgements and agreement material | Sense alternatives and explicit human disagreement for covered target words | Predicate argument roles; word-sense disagreement alone does not mean the full sentence is unresolved |
| Global WordNet SemCor reannotation | Human lexical WordNet sense labels with source sentence/document identity | Contextual lexical-sense selection on document-separated human text | Predicate-argument attachment, semantic-role labelling or full sentence meaning |
| UD English-EWT (planned supplementary tier) | Human-curated Universal Dependencies | Grammatical predicate/argument attachment, morphology and syntax | PropBank/FrameNet semantic roles |

The SemCor tier is included because earlier WISE/Lumosity-related experiments used
the Global WordNet SemCor reannotation. Those experiments' saved reports provide
aggregate results but did not preserve the underlying sentence text in their
artifacts. Its pinned upstream source is fetched separately at CI time. Its
labels remain lexical-sense supervision only.

WISE's earlier technical report also records a 29-prompt hand-authored challenge
set, but the available saved report contains only aggregate counts, not those
prompt texts or meaning labels. They are not treated as gold meaning data.
Synthetic WISE instructions are excluded from the human-authored gold set.

## Annotation contract

A source record may contain these independently sourced layers:

- **Predicate anchor:** source token index, token surface, lemma and roleset/frame
  identifier, where supplied.
- **Participant attachment:** argument span attached to one predicate anchor.
- **Semantic role:** the exact PropBank/NomBank role or FrameNet frame element
  supplied by the annotator.
- **Grammatical attachment:** dependency head/relation when supplied. It is
  separate from the semantic role.
- **Alternative interpretation:** multiple human-provided lexical senses or
  explicitly annotated frame/attachment alternatives. Annotator votes remain
  individually inspectable where source files distribute them.
- **Unresolved:** only an explicit unresolved/abstain label or a documented
  no-consensus outcome. Missing labels, absent predicates, annotation gaps,
  and parser failures are not converted into unresolved gold answers.

PropBank ARG labels are kept in their original scheme. The pipeline must not
rename ARG0 to agent or ARG1 to patient globally: role semantics vary with
predicate framesets. FrameNet frame elements, if ingested, remain in the
FrameNet namespace. Alternative sense labels and alternative role attachments
are not conflated.

## Document separation

The MASC-CONLL adapter applies a deterministic SHA-256 split to the complete
source document identity: 70% train, 15% validation and 15% test. All
sentences and predicates from one document stay together. The split manifest
checks pairwise document overlap and reports sentence, predicate and argument
counts per split.

SemCor is kept as its own lexical-sense tier and has its own document-level
split summary. WISE's prior SemCor experiment used 238 train, 52 development
and 62 test documents; this new evaluation adapter uses a stable hash policy
for reproducibility and must report the resulting counts rather than silently
reuse the older report's split. No text is uploaded in workflow artifacts.

## Current implementation

- `benchmarks/human_authored_meaning_eval_v1.py`: MASC-CONLL parser,
  PropBank/NomBank event conversion, SemCor Teanga YAML reader, deterministic
  document splits and text-free manifests.
- `benchmarks/fetch_human_authored_eval_sources.py`: downloads sources into
  the temporary CI runner, inventories MASC-CONLL and MASC multi-annotator
  assets, and fetches pinned SemCor.
- `benchmarks/inspect_masc_wordsense_structure.py`: privacy-safe inspection
  of GrAF feature-value attributes, annotation-slot structure, agreement
  tables and per-word sentence-index row counts.
- `benchmarks/parse_masc_multianotator_v1.py`: nested per-annotator GrAF
  votes, BOM-aware UTF-8/UTF-16/legacy README decoding, MASC table-separator
  handling, round/lemma-specific MASC-sense-ID and exact gloss-to-WordNet
  mapping, ambiguity-guarded POS-suffix lemma fallback, agreement-table
  ingestion, round-5 set-valued MASI records and conditional sentence-index
  joins.
- `tests/test_human_authored_meaning_eval_v1.py` and
  `tests/test_masc_multianotator_eval_v1.py`: parser, mapping, disagreement,
  context alignment, mismatch rejection and privacy-boundary tests.

### Multi-annotator mapping and context integrity

MASC Word Sense GrAF files contain one target occurrence with nested
`annotationN` feature structures for individual annotators. WISE groups those
votes under a shared occurrence identity and retains each annotator's
judgement separately.

For rounds with a README sense inventory, the XML and raw IAA-table labels are
mapped using the matching round and lemma. README rows are decoded without
silently corrupting UTF-16 data, pipe-delimited columns take precedence over
tab alignment, and dashed table separators do not terminate a sense inventory.
XML lemma keys are matched exactly first. A README base lemma may be used for
a POS-suffixed XML lemma only when it is the sole XML lemma with that base form
in that round; ambiguous base forms are rejected.

A source sense ID is accepted only when the exact round/lemma inventory maps
it. Free-text XML values can also map when their normalized text exactly
matches a README `wn_sense` gloss. This matching is Unicode-normalized,
case-insensitive and whitespace-normalized only: it does not use fuzzy
similarity, and duplicate exact glosses retain all distinct WordNet candidates.
Unknown compact codes, unmatched free-text labels and numeric MASC IDs without
an exact inventory entry remain separately classified as unmapped. They are
not guessed into WordNet numbers simply because they resemble sense numbers.
The audit reports mapping-status counts and lemma-match modes so that coverage
is measurable.

Per-word `*-sentences.txt` records are joined to their IAA table only
when the table has an explicit item-ID column whose values are exactly
`1..N` in row order, after any annotator header is removed. Equal row counts
or equal row widths alone are not proof of item identity and are now rejected.
Blank context rows, inconsistent table widths, missing item IDs and
nonsequential IDs all disable the join and are counted. The in-process loader
retains the source context row and its opaque reference only for accepted
joins. XML `orig-text` context remains independently source-anchored. The
command-line report and CI artifacts contain aggregate counts and opaque
references only—not sentence text, raw votes or annotator IDs.

The sentence-index join is an alignment step, not a substitute for checking
the original-document link and character offsets. Before using these records
as full sentence-level gold, validate that each item points to the intended
source occurrence and that the target span agrees with its annotation.

### Latest source-audit results

Run #212 parsed 60,744 Word Sense XML judgments from 43,046 target
occurrences and 15 annotators. The verified coverage split is:

| XML mapping status | Judgments | Share |
|---|---:|---:|
| Exact mapped WordNet sense | 52,313 | 86.1% |
| Unmapped code or label | 6,849 | 11.3% |
| No usable round inventory | 1,582 | 2.6% |
| Ambiguous exact-gloss mapping | 0 | 0.0% |
| **Total** | **60,744** | **100%** |

The ambiguity-aware classifier ran on the complete archive. No XML judgment
was assigned the ambiguous status in this run: mapped judgments were exact
round/lemma inventory-ID matches. The separate no-inventory bucket must not
be merged into ordinary unmapped labels. Of the 1,582 judgments without an
inventory, 791 are in two Round 1 lemmas and 791 are in one Round 5 lemma.

Round 2.2 now matches all 10 XML lemmas through the unique base-lemma
fallback and maps 13,748 of its 16,924 judgments; 3,176 remain unmapped.
Round 3 maps 7,676 of 8,363, Round 4 maps 13,093 of 14,332, and Round 5 maps
6,679 of 8,738. Round 1's README is located as
`Full_set/round1/README.round1`. Run #212's archive-derived structural
diagnostics confirmed a global `SENSE INVENTORY` section with the columns
`wn-3.1 sense` and `wn-sense-key`, followed by a separate
`WORDNET SENSES USED` summary. This is not the later per-lemma
`masc_sense_id | wn_sensenum | wn_sense` schema. The strict parser accepts
only exact WordNet sense-number or sense-key matches and derives lemma/POS
from the key; duplicate numeric aliases are withheld. Against the real
archive, eight of ten Round 1 XML lemmas matched the crosswalk. Of 12,387
Round 1 judgments, 11,117 mapped, 479 remained unmapped and 791 had no
matching inventory. No fuzzy or approximate mapping is used.

XML annotation outcomes remain 8,413 unanimous, 1,092 majority-with-dissent,
2,799 tied disagreements and 30,742 single-judgment occurrences. A further
495 judgments lack a source character span.

The IAA package yielded 4,407 multi-judged occurrences: 2,491 unanimous,
1,190 majority-with-dissent and 726 tied-disagreement outcomes. All 15,133
available raw-table votes retain a linked rater identity; no rater-slot-only
votes were needed. Round 5 contributes 494 set-valued MASI pairs, with mean
similarity 0.639676. IAA sense mapping is separately reported: 8,901 votes
have no round inventory, 5,611 are unmapped and 621 are explicit non-sense
labels. These IAA vote totals are not part of the 60,744 XML judgment totals.

Run #212 loaded 53 sentence-index files and 3,150 context rows. The strict
identity check rejected all 23 shape-compatible tables because they lacked
explicit sequential item IDs; no vote received a sentence-index context.
Twenty-eight additional joins failed row-count checks, one failed row
structure checks and two sentence-index files contained blank context rows.
The 23 former ordinal-only joins are therefore not accepted as verified
alignment. Original document IDs and character spans still require
independent verification before any context can be treated as fully aligned
sentence-level gold.

Run #212 also parsed 2,697 MASC-CONLL sentences from 47 documents, with
6,916 predicates and 13,608 arguments in the document-separated manifest.
The deterministic split contains 28 train, 9 validation and 10 test
documents, with no document overlap. One non-CoNLL format-description file
was correctly rejected as an input candidate. SemCor ingestion found 352
YAML documents and 229,571 lexical-sense annotations: 163,396 train,
31,766 validation and 34,409 test annotations across disjoint document
splits. The MASC Word Sense archive contains 569 files, including 207 XML
files; 53 word-sense XML files were parsed without failures.

See also [`WISE-ENGLISH-UNDERSTANDING-GAPS-AND-NONNEURAL-ROADMAP.md`](WISE-ENGLISH-UNDERSTANDING-GAPS-AND-NONNEURAL-ROADMAP.md) for the current capability boundary and staged symbolic-only route toward broader English understanding.\n\n## Reproducibility and data handling

Source downloads are pinned where an immutable source commit is available.
The MASC release assets are fetched from the official MASC data-download page;
their final URLs, byte counts and SHA-256 hashes are recorded. SemCor is pinned
to Global WordNet commit
\`8512d600358e22e383a777d22872b42f4487bcaf\`.

Corpus text and source archives are temporary CI inputs. Workflow artifacts
contain only inventory metadata, document-split counts, hashes and opaque
sample IDs. Raw text, annotations, and original archives are not committed or
uploaded. The final data distribution policy must continue to follow each
source's license and the underlying text's rights.

## Evaluation protocol still required

Before using this as a release gate, verify the original document links and
target spans for the joined contexts, review remaining unmapped sense labels
and source gaps, and generate the final manifest. Then evaluate the Stage 2
adapter separately on:

1. predicate detection and exact predicate-token accuracy;
2. argument-span attachment precision/recall by predicate;
3. semantic-role accuracy within the source's original label scheme;
4. grammatical relation accuracy separately from semantic roles;
5. alternative-view recall and agreement-aware sense accuracy;
6. explicit unresolved/abstention precision and coverage;
7. document-held-out performance by genre and construction.

Report exact source coverage, parse exclusions and annotation gaps. A test set
must not be used for adaptive sampling, thresholds, rule promotion or debugging
decisions. Keep the final test document IDs hidden from training and selection.

No corpus score, "understanding" claim, or Stage 2 accuracy gate is established
until the actual documents have been ingested, reviewed and evaluated.
