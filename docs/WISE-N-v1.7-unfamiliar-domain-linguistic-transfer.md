# WISE-N v1.7: linguistic transfer for unfamiliar English domains

## Objective

Test whether lightweight linguistic structure improves transfer to domain-held-out
English utterances. The experiment combines:

1. Morphological inflection rules learned from word-visible UD English Web Treebank
   FORM, LEMMA and FEATS observations.
2. Lexical grammar: UPOS lexicons and dependency-pattern counts learned from UD.
3. Argument analysis: conservative subject, object and oblique hypotheses derived
   from token order and UPOS evidence. Low-confidence order-only hypotheses are
   rejected; UD pattern support and confidence remain explicit. These are not a
   full dependency parse.
4. Lexical semantics: contextual Open English WordNet sense candidates, synonyms
   and bounded three-hop hypernym members. Unresolved ambiguity is preserved.
5. Unfamiliar-domain evaluation: CLINC150 auto_and_commute and travel are kept
   entirely out of intent-model training.
6. Predicate–argument reasoning: reusable relation/POS frames, predicate-role
   abstractions, preposition cues, confidence and evidence provenance, plus
   bounded three-hop WordNet participant-hypernym evidence. This remains bounded reasoning
   over argument hypotheses, not a full dependency parser or semantic parser.

No neural parameters, pretrained language model, embeddings or external inference
service is used.

## Pinned inputs

- CLINC150: clinc/oos-eval, commit
  828f8093932c8fe6ca7936c3d2e52903b1c523de, CC BY 3.0.
- UD English Web Treebank: revision
  491be069d36e378f67c29f183699eea88308ea42, CC BY-SA 4.0. Only its training
  partition fits linguistic resources; its test partition is reserved for
  unseen-lemma morphology transfer diagnostics.
- Open English WordNet: release 2026, CC BY 4.0 plus underlying Princeton WordNet
  license terms. The gzip inventory is checksum-verified in CI.

All external inputs are downloaded transiently by CI. Reports contain aggregate
metrics only.

## Typed linguistic features and ablations

The first benchmark pass appended readable feature labels directly to sentence
text. That allowed fragments of implementation labels such as arg, upos and
synonym to enter the ordinary character n-gram vocabulary. The corrected route
encodes every linguistic feature as a deterministic SHA-256 marker, retained by
the sparse learner as one atomic feature. It does not derive character n-grams or
natural-word bigrams from those markers.

The benchmark compares morphology/POS, argument structure, the separate
predicate–argument reasoning family, semantic roles, lexical semantics and all
families together. Argument reasoning features include reusable relation/POS
frames, predicate-plus-relation abstractions, prepositional marking, confidence
bands and evidence provenance. OEWN participant matching includes direct and up to three-hop hypernym
candidates, with the shortest path retained as an explicit evidence depth;
contextual grounding remains a separate signal.
 A family is selected only on
seen-domain validation accuracy, after its unknown threshold is calibrated on
the dedicated OOS validation split. Held-out-domain validation and test examples
never choose features or thresholds. Results for all test ablations are
descriptive; no test-set winner is selected after the fact.

## Comparison protocol

The baseline and linguistic-transfer systems receive the same CLINC150 seen-domain
intent examples. The second system additionally receives linguistic features
learned from the pinned UD training corpus and lexical relations from OEWN 2026.
Neither system receives training examples or labels from the two held-out domains.

Each system's score threshold is calibrated using the dedicated CLINC150
oos_val split and a separate leave-one-domain-out proxy validation drawn only
from the CLINC150 training partition. Every CLINC150 domain that remains in the training partition after
removing the true held-out domains becomes a proxy domain. For each proxy
domain, a fold model is trained on all other seen training domains, and that
domain's rows are split per intent into disjoint calibration and validation
halves. The shared score threshold is set by the hardest per-domain calibration
distribution; a minimum top-score margin is also calibrated per domain.
Variant selection minimizes worst-case proxy-domain validation false acceptance,
then average proxy-domain false acceptance, then prefers seen-domain accuracy. The real `auto_and_commute` and `travel` domains remain entirely
unseen by feature, threshold, and margin selection. The final report measures
seen-domain accuracy, proxy-domain validation rejection, held-out-domain
false-accept rate and separate out-of-scope false-accept rate.

## Predeclared adoption criteria

The linguistic route is eligible for adoption only when every gate passes:

| Gate | Requirement |
|---|---:|
| POS coverage on held-out-domain test tokens | at least 70% |
| POS accuracy on covered tokens in held-out UD test | at least 85% |
| Argument relation micro-F1 on held-out UD test | at least 70% |
| UD token-alignment coverage | at least 70% |
| Argument-reasoning feature sentence coverage on held-out domains | at least 50% |
| Seen-domain raw-accuracy regression | no worse than 1 percentage point |
| Held-out-domain false-accept rate | at most 5% |
| OOS test false-accept rate | at most 5% |
| Measurable uplift | at least 1 percentage point lower held-out false-accept rate, or 1 percentage point higher seen-domain accuracy |

The benchmark also compares POS predictions and subject/object/oblique hypotheses
against gold dependency annotations in the held-out UD EWT test partition.
Only sentences whose reconstructed token sequence aligns exactly are scored;
alignment coverage is reported. POS accuracy is reported both on covered tokens
and across all aligned tokens. Argument precision, recall and micro-F1 are
reported overall and by relation.

The unfamiliar-domain report also publishes argument-reasoning feature counts,
sentence coverage and semantic-role abstraction counts. The argument-reasoning
ablation must independently reduce held-out false acceptance by at least one
percentage point or improve seen-domain raw accuracy by at least one percentage
point over the baseline; it cannot be adopted solely because its representation
is richer. Its feature sentence coverage must reach 50% on held-out-domain
utterances. Both requirements are separate acceptance gates and are reported
independently from the combined linguistic variant. The argument relation F1 target is 70%, not merely the earlier
exploratory 50% floor.

The morphology report separately publishes coverage and selective accuracy for
EWT test forms whose lemmas were absent from EWT training. These diagnostics
measure linguistic-analysis quality directly rather than assuming that POS
coverage or argument counts imply correctness.

A green CI execution means the experiment completed and its report was uploaded.
It does not mean the adoption gate passed. Adoption additionally requires the
independent proxy-domain validation false-accept rate to be at most 5% in every proxy domain. The
report field `acceptance_criteria.adoption_gate_met` is authoritative.

## Boundaries

- Subject/object/oblique outputs are hypotheses, not dependency-parser arcs.
- WordNet output is evidence, not an automatically accepted word sense.
- No etymology is inferred from surface similarity.
- CLINC held-out domains measure unfamiliar-intent rejection. This is a narrow
  measure of unfamiliar-domain generalization, not proof of open-domain meaning
  understanding.
- Phonological analysis and sourced etymology are not in this first integrated
  tranche; they require independently sourced pronunciation/phoneme and
  historical-etymology evidence.
- Linguistic evidence cannot become an executable action without WISE's existing
  validation and authorization gates.


### Follow-up experiment: predicate valency and POS fallback

The next benchmark revision retains possible oblique arguments while using
predicate–adposition evidence as a confidence adjustment, rather than a hard
rejection rule. It also adds a conservative Open English WordNet POS fallback
for lexemes with a single supported part of speech. Semantic argument-composition
features are ablated separately from generic predicate-frame features, and the
held-out UD report includes aggregate distance/POS error diagnostics. Adoption
thresholds remain unchanged.


### Evaluation integrity correction (report schema v6)

Argument-edge identity includes the sentence index plus predicate token index,
participant token index and relation. Identical token-offset patterns in
different sentences therefore count as separate observations. Argument
precision/recall/F1 in the v6 report is a corrected re-baseline and must not be
compared numerically with earlier report schemas. Held-out partitions,
threshold-selection rules and adoption thresholds are unchanged.


### CI workflow ownership

The v1.7 experiment is executed by .github/workflows/wise-n-v17-unfamiliar-domain-transfer.yml. It owns the CLINC150 held-out-domain benchmark and its v1.7 aggregate report. The separate .github/workflows/wise-n-v15-linguistic-generalisation.yml workflow retains the regression gate and its UD English-ESL morphology/learner-syntax and Open English WordNet 2026 integrity audits. The two workflows are deliberately separate so the displayed workflow identity matches the benchmark family being executed. Their concurrency keys normalize push and pull-request events to the same source branch, preventing duplicate simultaneous benchmark runs for one development update.


### Clause-aware argument analyzer and role-link diagnostics (report schema v7)

The argument analyzer now segments punctuation-delimited, coordinated, subordinate
and infinitival clauses before proposing subject, object and oblique candidates.
Prepositional targets are excluded from direct-object selection. Coordinated
predicates may inherit an unexpressed subject or shared object; these hypotheses
are tagged as inferred and excluded from strict basic-UD dependency F1 while
remaining available as semantic features.

The v7 analyzer summary reports OEWN role relation counts by relation type and
source/target level, recognized and usable role links, endpoint/POS exclusions,
and matching-stage counters from argument hypotheses through sense lookup,
role-index overlap and context grounding. A zero semantic-role result must now
be explained by a measured stage instead of an uninstrumented zero.

Decimal numeric strings remain atomic during tokenization so token-alignment
coverage is not lost solely because a decimal point was split. v7 argument F1
continues to measure direct basic-UD arcs only; coordination-inherited semantic
hypotheses are reported separately.



### Role-aware contextual sense matching (report schema v8)

Participant-role matching now follows at most three upward noun-hypernym edges.
The shortest matched path is retained and emitted as a direct or generalized
role feature, so an ancestor match cannot be mistaken for an exact lexical link.
The bound limits semantic broadening and makes path depth inspectable.

Context selection expands neighboring context only from monosemous WordNet
concepts, adding their synonym and direct-hypernym vocabulary to gloss overlap.
Polysemous neighbors are not expanded. A role relation may disambiguate a
verb/participant sense pair when exactly one syntax-compatible pair is supported;
this is reported separately from gloss-context grounding. Multiple supported
pairs remain explicitly ambiguous.

The v8 matching diagnostics expose role matches by hypernym depth, uniquely
role-disambiguated arguments and unresolved competing matches. A nonzero role
feature count is not itself an adoption result: the held-out benchmark and all
predeclared false-acceptance, linguistic-quality and uplift gates remain
authoritative.



### Per-domain role-matching stage diagnostics (report schema v9)

The held-out aggregate and each held-out domain now include role-matching
stage-counter deltas measured only while analyzing that partition. The counters
separate missing verb senses, missing participant senses, syntax-incompatible
argument relations, absence of a compatible role link on the direct verb sense,
and a direct role link that has no participant-path intersection.

A two-hop verb-hypernym scan is included as a diagnostic only and does not emit
features or alter model predictions. It measures whether role inheritance from
a broader verb concept is a plausible next step without introducing that
generalization into the current benchmark. This keeps the next implementation
decision evidence-driven and preserves the existing held-out selection protocol.
