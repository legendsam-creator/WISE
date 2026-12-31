# WISE-N Human-Authored Meaning Evaluation v1

**Status:** source acquisition and format inspection have run successfully
on the isolated research branch. The MASC multi-annotator parser now handles
nested GrAF votes, round/lemma sense inventories, sentence-index joins and
agreement summaries. The latest mapping and alignment changes are being
validated by CI; no WISE accuracy or unrestricted-understanding result is
claimed.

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
  votes, round/lemma-specific MASC-sense-ID to WordNet-number mapping,
  agreement-table ingestion, round-5 set-valued MASI records and conditional
  sentence-index joins.
- `tests/test_human_authored_meaning_eval_v1.py` and
  `tests/test_masc_multianotator_eval_v1.py`: parser, mapping, disagreement,
  context alignment, mismatch rejection and privacy-boundary tests.

### Multi-annotator mapping and context integrity

MASC Word Sense GrAF files contain one target occurrence with nested
`annotationN` feature structures for individual annotators. WISE groups those
votes under a shared occurrence identity and retains each annotator's
judgement separately.

For rounds with a README sense inventory, the XML and raw IAA-table labels are
mapped using the matching round and lemma. A mapping is accepted only when the
source sense ID appears in that inventory. Unknown compact codes and
numeric MASC IDs without an exact inventory entry remain explicitly unmapped;
they are not guessed into WordNet numbers simply because they resemble sense
numbers. The audit reports mapping-status counts so that coverage is measurable.

Per-word `*-sentences.txt` records are joined to their IAA table by round,
lemma and item ordinal only when the number of nonempty data rows matches
exactly after removal of an annotator header. A mismatch disables that join
and is counted. The in-process loader retains the source context row and its
opaque reference for later evaluation. XML `orig-text` context is handled the
same way. The command-line report and CI artifacts contain aggregate counts
and opaque references only—not sentence text, raw votes or annotator IDs.

The sentence-index join is an alignment step, not a substitute for checking
the original-document link and character offsets. Before using these records
as full sentence-level gold, validate that each item points to the intended
source occurrence and that the target span agrees with its annotation.

The first source audit confirmed that the official MASC download page exposes
the Word Sense Sentence Corpus and MASC-CONLL assets, and the downloaded
MASC-CONLL archive uses the implemented CoNLL-2008 layout. The current CI
workflow repeats source acquisition and inspection so that these assumptions
remain reproducible.

## Reproducibility and data handling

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

Before using this as a release gate, finish CI validation of the exact XML
sense-inventory mappings and sentence-index joins, verify the original
document links and target spans, review annotation coverage, and generate the
final manifest. Then evaluate the Stage 2 adapter separately on:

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
