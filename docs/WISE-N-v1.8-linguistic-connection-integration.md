# WISE-N v1.8 — linguistic-to-connection integration

**Status:** experimental; implemented on
\`feature/wise-v18-connection-learning\`. It has not been merged into
\`development\` or \`main\`. The natural-language CI benchmark must pass and its
report must be inspected before claiming a transfer improvement.

## Objective

Connect WISE's existing English linguistic analysis to the v1.8 connection
learner. The learner should learn how entity roles and relations behave from
examples, not merely retrieve WordNet role edges.

## Pipeline

1. **Extract candidate participants.** WISE's English analyzer tokenizes the
   sentence, predicts conservative lemmas and POS, and emits bounded
   subject/object/oblique argument hypotheses. SciER gold entity spans are
   aligned to those tokens. Relation context includes predicate cues,
   prepositions, and observed argument-position patterns.
2. **Ground concepts from multiple evidence sources.** A transparent
   entity-type learner is fitted on training documents only. During training,
   it uses leave-current-document-out counts. The grounder also retains WISE
   UD/POS and morphology evidence. An optional Open English WordNet pathway
   contributes taxonomy only for unambiguous noun senses; it is not required
   and does not serve as the relation-learning engine. Each concept profile
   preserves provenance and may remain unresolved.
3. **Generate contrastive examples.** Annotated relation triples become
   positive subject–relation–object examples. Unannotated ordered entity pairs
   in the same sentence become weak negative candidates; training negatives
   are bounded and ranked to prefer hard type/context matches. Two-edge
   document-local relation paths become composition examples.
4. **Learn and validate patterns.** Participant-role patterns can use subject
   and object concept categories plus learned sentence-context cues. Two-edge
   composition patterns include both input relation types and endpoint plus
   intermediate concept categories. Rules are promoted only after separate,
   document-disjoint validation meets precision/recall thresholds.
5. **Evaluate transfer and false acceptance.** Compare participant-role
   learning with a type-pair baseline and surface-pair memorizer. Compare
   composition with a relation-sequence-only baseline. Report precision,
   recall, F1, accuracy, false-acceptance rate, prediction coverage, and
   performance on unseen entity pairs/type pairs and unseen typed paths.

## Natural-text benchmark

The benchmark uses [SciER](https://github.com/edzq/SciER), the EMNLP 2024
entity and relation extraction dataset for scientific documents. Its LLM
friendly split has:

| Split | Sentences | Documents | Entities | Relations |
|---|---:|---:|---:|---:|
| Training | 5,575 | 80 | 18,041 | 8,743 |
| Development | 713 | 10 | 2,234 | 1,132 |
| In-domain test | 854 | 10 | 2,948 | 1,626 |
| OOD test | 580 | 6 | 1,295 | 582 |

All four splits were checked for document-ID overlap; none was found. The OOD
split includes the same nine relation labels as training, so this is a test
of transfer to new papers, entities and combinations—not invention of new
relation names.

The benchmark uses gold entity spans and relation annotations to isolate
connection learning. It therefore does not measure WISE's end-to-end entity
recognition. The composition test uses gold first/second relation edges as
premises; this measures composition given observed premises and is not an
end-to-end text-to-fact result.

## Grounding and evidence controls

- Entity-type lexical evidence is fitted on training documents only.
  Training-record predictions exclude their own document.
- The held-out entity mention type annotation is retained only for scoring
  and is not read by the grounder.
- UD/POS and morphology categories are derived from WISE's sentence analysis.
- WordNet is optional, adds taxonomy only for unambiguous senses, and is not
  required to create a concept profile.
- Each derived composition retains the two premise evidence IDs and remains
  \`hypothesis_not_asserted_fact\`.
- Validation and held-out examples require document separation.

## Negative-example limitation

An unannotated entity pair is not necessarily a false relation. It may be
unlabeled or expressed elsewhere in the paper. These are therefore weak
negative examples. Training negatives are capped and hard-negative ranked,
and validation/test false-acceptance results must be interpreted with this
annotation limitation.

## CI reproduction

The dedicated GitHub Actions workflow fetches SciER and UD EWT at pinned
commits at runtime. It does not commit the datasets or upload source
sentences. Only aggregate JSON benchmark reports are retained.

\`\`\`bash
python -m pytest -q tests/test_connection_learning_v18.py tests/test_linguistic_connection_v18.py
python -m benchmarks.scier_connection_learning_v18 \
  --train data/external/scier/train.jsonl \
  --validation data/external/scier/dev.jsonl \
  --test data/external/scier/test.jsonl \
  --test-ood data/external/scier/test_ood.jsonl \
  --ud-train data/external/ewt/train.conllu \
  --output results/wise_v18_scier_connection_report.json
\`\`\`

## Decision gates

No improvement is accepted merely because the benchmark script completes.
Inspect per-relation promotion rates and held-out metrics. Require a measurable
improvement over the type-pair baseline on unseen pairs/paths without an
unacceptable false-acceptance increase. Report abstention and coverage so a
system that predicts nothing cannot appear successful. Relations without
sufficient examples, balanced validation, or reliable concepts remain
unpromoted.

A pass on SciER is evidence only for this specialist scientific-document
setting. It does not establish general English understanding, open-world
reasoning, cross-sentence coreference, or autonomous discovery of new
relation names.


## Bounded induction and participant alignment (revision)

The first natural-text run failed to demonstrate transfer: the role learner and
composition learner promoted zero rules, and both abstained on every OOD
candidate. Diagnostics exposed a pattern-cover limit and weak alignment between
heuristic dependency arguments and entity mentions. The v1.8 research branch
therefore applies the following changes before repeating the same split:

- Participant profiles are projected onto a compact vocabulary: training-only
  entity-type categories and aligned grammatical participant roles. Raw
  morphology and free-form predicate/cue tokens remain available as diagnostics
  but do not multiply pattern candidates.
- A mention receives a grammatical role only when a WISE argument hypothesis
  maps to its syntactic head or token span. Pair evidence records when two
  aligned participants share a predicate and which dependency roles connect
  them.
- Composition uses the compact entity-type vocabulary rather than the full
  morphology profile.
- Pattern selection is bounded and may leave some training positives uncovered;
  it no longer expands a rule set or invents abstractions merely to fit every
  positive training example. Candidate and selected pattern counts are emitted.
- A proposal must first avoid training false positives, then pass independent,
  document-disjoint validation with precision >= 0.90, recall >= 0.70,
  prediction coverage >= 0.01, and false-acceptance rate <= 0.02. Test and OOD
  labels are not used for promotion.
- OOD reporting separately measures grammatical argument-role assignment and
  the fraction of annotated relation pairs aligned to a shared predicate.

These revisions reduce combinatorial search and make participant alignment
measurable. They do not guarantee transfer; a rule that fails any validation
gate remains unpromoted.


## Predicate-grounded participant pairing (revision)

The natural-language relation learner requires \`frame:shared_predicate\` for
prediction. It is emitted only when two distinct aligned mention arguments
attach to the same predicate head. Subject/object, subject/oblique,
object/oblique, and reverse ordered role pairs are represented separately;
copular complement predicates use the complement lemma rather than the
generic copula.

Argument roles are projected per ordered mention pair instead of copying
sentence-wide roles into every pair containing the same mention. Exact
mention-head alignment takes precedence over span-overlap fallback. Words
merely occurring between two mentions, including nearby verbs and prepositions
from another clause, do not produce relation-learning cues. Proximity is
retained only as a diagnostic.

The bounded selector preserves the shared-frame requirement, role pair,
syntactic pattern, predicate and licensed predicate-marker paths. Raw cue
words are accepted only when they match a marker attached to one of the two
participants in that same frame. The natural-language benchmark abstains when
shared-predicate evidence is missing.

New report fields count ordered mention pairs with and without a shared
predicate, plus annotated relations that could not be grounded to one. An
annotated relation without a shared frame remains an uncovered positive in
evaluation; it is not removed to inflate accuracy.
