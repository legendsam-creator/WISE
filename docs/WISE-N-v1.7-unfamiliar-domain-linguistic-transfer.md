# WISE-N v1.7: linguistic transfer for unfamiliar English domains

## Objective

Test whether lightweight linguistic structure improves transfer to domain-held-out
English utterances. The experiment combines:

1. Morphological inflection rules learned from word-visible UD English Web Treebank
   FORM, LEMMA and FEATS observations.
2. Lexical grammar: UPOS lexicons and dependency-pattern counts learned from UD.
3. Argument analysis: conservative subject, object and oblique hypotheses derived
   from token order and UPOS evidence. These are not a full dependency parse.
4. Lexical semantics: contextual Open English WordNet sense candidates, synonyms
   and one-hop hypernym members. Unresolved ambiguity is preserved.
5. Unfamiliar-domain evaluation: CLINC150 auto_and_commute and travel are kept
   entirely out of intent-model training.

No neural parameters, pretrained language model, embeddings or external inference
service are used.

## Pinned inputs

- CLINC150: clinc/oos-eval, commit
  828f8093932c8fe6ca7936c3d2e52903b1c523de, CC BY 3.0.
- UD English Web Treebank: revision
  491be069d36e378f67c29f183699eea88308ea42, CC BY-SA 4.0. Only its training
  partition fits linguistic resources; the test partition is reserved for
  unseen-lemma morphology transfer diagnostics.
- Open English WordNet: release 2026, CC BY 4.0 plus underlying Princeton WordNet
  license terms. The gzip inventory is checksum-verified in CI.

All external inputs are downloaded transiently by CI. Reports contain aggregate
metrics only.

## Comparison protocol

The baseline and linguistic-transfer systems receive the same CLINC150 seen-domain
intent examples. The second system additionally receives linguistic features
learned from the pinned UD training corpus and lexical relations from OEWN 2026.
Neither system receives training examples or labels from the two held-out domains.

Each system's unknown-intent threshold is calibrated independently using only the
dedicated CLINC150 oos_val split. Held-out-domain validation utterances do not
select thresholds. The final report measures seen-domain accuracy, held-out-domain
false-accept rate and separate out-of-scope false-accept rate.

## Predeclared adoption criteria

The linguistic route is eligible for adoption only when every gate passes:

| Gate | Requirement |
|---|---:|
| POS coverage on held-out-domain test tokens | at least 70% |
| Seen-domain raw-accuracy regression | no worse than 1 percentage point |
| Held-out-domain false-accept rate | at most 5% |
| OOS test false-accept rate | at most 5% |
| Measurable uplift | at least 1 percentage point lower held-out false-accept rate, or 1 percentage point higher seen-domain accuracy |

The morphology report separately publishes coverage and selective accuracy for
EWT test forms whose lemmas were absent from EWT training. That diagnostic is not
conflated with the CLINC domain-transfer gate.

A green CI execution means that the experiment completed and its report was
uploaded. It does not mean that the adoption gate passed. The report field
acceptance_criteria.adoption_gate_met is authoritative.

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
