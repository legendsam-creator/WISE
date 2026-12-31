# WISE-N Utterance Meaning Adapter v1

**Status:** Stage 2 adapter implementation on
research/utterance-meaning-adapter-v1. This is a conservative projection from
v1.8 dependency hypotheses and optional LSE candidate views. It is not a full
parser, a validated semantic-role labeler, or proof of general English
understanding.

## Purpose and entry points

The module wise_n/utterance_meaning_adapter_v1.py exposes:

- adapt_prepared_sentence(prepared_sentence, lenticular_cases=...)
- adapt_prepared_sentences(prepared_sentences, lenticular_cases=...)

The input is the PreparedSentence object produced by
wise_n.linguistic_connection_v18.prepare_records. Optional LSE cases can be
produced by build_lenticular_cases from the separate v1.9 research branch. The
adapter accepts those cases structurally and does not import LSE at runtime.

Example:

\`\`\`python
from wise_n.lenticular_semantic_v19 import build_lenticular_cases
from wise_n.utterance_meaning_adapter_v1 import adapt_prepared_sentences

cases = build_lenticular_cases(prepared_sentences)
meanings = adapt_prepared_sentences(
    prepared_sentences,
    lenticular_cases=cases,
)
\`\`\`

## Projection rules

1. **Source spans:** aligned participant and predicate mentions retain exact
   character offsets and original surface text. Dependency arguments not
   covered by prepared entity mentions are represented as unresolved mentions.
2. **Predicate anchors:** one predicate node and one base event candidate are
   created per dependency head with at least one supported argument. Copular
   AUX heads use their nominal/adjectival complement as the lexical predicate
   anchor, matching the existing LSE convention.
3. **Grammatical versus semantic roles:** labels such as nsubj, obj, iobj,
   obl:agent and nsubj:pass are stored in grammatical_role. semantic_role
   stays unresolved. The adapter does not infer agent, patient, recipient or
   theme from syntax alone.
4. **Evidence:** source spans, predicate anchors and dependency arguments
   receive separate evidence records. Dependency confidence is retained at
   the edge; entity-category grounding confidence remains uncalibrated where
   the upstream profile supplies no calibrated probability.
5. **LSE alternatives:** candidate views are grouped by exact predicate
   anchor and canonical unordered participant pair. Mirrored forward/reverse
   cases with the same participant-to-role mapping are merged. Distinct role
   mappings remain separate EventFrame candidates in an ambiguous
   InterpretationGroup. Each alternative retains other supported
   participants for that predicate.
6. **Coexisting predicates:** different dependency heads create different
   predicate/event nodes. They are never grouped as alternative readings just
   because they share a participant.
7. **No label leakage:** source-record relation labels are never read. They
   remain benchmark supervision, not predicted meaning.

No candidate is auto-selected. LSE structural recurrence, a single candidate
view, and high dependency confidence do not prove semantic correctness.
Polarity, modality, tense, aspect, discourse links, causality and lexical sense
remain unknown or unspecified until a separate validated component supplies
evidence.

## Test coverage

The focused tests cover active/passive alternations, multiple predicates that
share a participant, pair-scoped LSE alternatives, mirrored-view de-duplication,
preservation of other participants in alternative frames, single-view evidence
without automatic selection, unresolved arguments outside supplied entity
spans, document identity checks, batch association and exact source offsets.

Run:

\`\`\`bash
python -m pytest -q tests/test_utterance_meaning_adapter_v1.py
python -m pytest -q
\`\`\`

## Current limits and next gate

This stage connects existing outputs; it does not improve upstream argument
discovery. v1.8 SciER processing still uses annotated entity spans, and
EnglishLinguisticTransfer remains a bounded hypothesis generator rather than
a complete parser. LSE's current natural-text benchmark has participant-pair
labels, not gold attachment/view labels, so it cannot measure view-selection
correctness.

The next evaluation gate requires document-disjoint, human-reviewed examples
that annotate predicate anchors, argument attachment, acceptable semantic
roles, alternate readings and unresolved cases. Measure predicate precision
and coverage, argument attachment precision/recall, role accuracy, ambiguity
retention, calibration and false-link rate. Report active/passive pairs,
argument swaps, PP attachment, embedded predicates, coordination and
misleading-nearby-word negatives separately.

Until those annotations and results exist, this adapter remains a research
projection. It must not be described as independently understanding arbitrary
English or as authorizing execution.
