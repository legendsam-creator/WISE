# WISE Lenticular Semantic Engine (LSE) v1.9

**Status:** isolated research prototype on \`research/lenticular-semantic-engine\`.
It does not replace or modify the v1.8 connection learner, and it is not merged
into \`development\` or \`main\`.

## Research question

Can WISE preserve multiple coherent predicate/participant-role interpretations
over the same entity anchors, identify which evidence distinguishes those
views, request the most informative additional observation, and carry learned
view evidence to documents not present during training?

The motivating analogy is lenticular printing: one shared physical frame can
preserve several interwoven images, while the viewing conditions determine
which image becomes visible. For WISE, the shared frame is the aligned entity
and predicate evidence; each interpretation is a separate semantic view.

## Architecture

1. **Shared participant anchors.** Stable mention identities and training-only
   participant categories are shared by all candidate views. Entity IDs and
   surface labels are not used as learned view features.
2. **Separate predicate-frame views.** Each candidate has its own predicate
   anchor, ordered participant IDs, grammatical roles, markers, confidence,
   and evidence provenance. Views are not flattened into a single context bag
   or deduplicated merely because they share participants.
3. **Document-balanced evidence model.** Explicit supported/unsupported view
   labels train a smoothed Bernoulli evidence model. Counts are balanced by
   distinct source documents. Training rejects overlap with caller-supplied
   validation/test document IDs.
4. **Ambiguity-aware decision.** The engine selects a view only when its
   posterior and margin exceed configured thresholds. Otherwise it preserves
   the alternatives as ambiguous or abstains when evidence is insufficient.
5. **Expected information gain.** Given candidate observations with
   view-conditional outcome likelihoods, WISE ranks the observation expected
   to reduce view uncertainty most. Information gain is reported in nats.
6. **Linguistic adapter.** The adapter consumes v1.8 prepared mentions and WISE
   dependency argument hypotheses. It creates a case per ordered entity pair
   and predicate anchor. Only competing role/attachment hypotheses for that
   same predicate are grouped as alternative views. Different predicates are
   separate cases because they may express coexisting facts.

## Evidence and leakage policy

- A view is generated from token/dependency analysis and aligned mention spans;
  its construction does not read SciER relation labels.
- Competing views inside one case share the same predicate anchor; different
  predicates are never treated as mutually exclusive interpretations.
- Structural signatures are learned from training candidate frames without
  assigning relation labels to predicates. Support is counted by distinct
  training documents.
- Every evidence atom carries a source, confidence, and document ID.
- Entity participant features are restricted to training-grounded entity-type
  categories; argument-role features are kept within each view.
- Document IDs are checked before fitting the explicit view evidence model.
- No validation, test, or OOD label contributes to training.
- Multiple views remain separately inspectable even when their signatures are
  identical but their predicate anchors differ.
- Missing annotations are not converted into confirmed false semantic facts.

## Important distinction in the natural-language benchmark

The selected SciER format annotates relation participants, not the correct
syntactic attachment or gold interpretation among competing predicate views.
The SciER benchmark therefore measures:

- candidate participant-pair view coverage;
- number of preserved alternative views;
- document-supported structural signature recurrence on validation, test, and
  OOD documents; and
- whether a relation participant pair has at least one candidate view.

It **does not** report view-selection accuracy, precision, false acceptance,
or a promotion decision. Those would require gold attachment/view annotations.
An unseen document reusing a training-supported structural signature is
evidence of structural recurrence, not proof that the signature is correct.

The explicit view-selection and information-gain behavior is covered by
controlled labelled tests. A future natural-language view-selection release
requires a separately annotated, document-separated corpus that marks the
correct attachment and acceptable alternatives.

## Reproduction

Focused tests:

\`\`\`bash
python -m pytest -q tests/test_lenticular_semantic_v19.py
\`\`\`

Full suite:

\`\`\`bash
python -m pytest -q
\`\`\`

Natural-language SciER/UD benchmark:

\`\`\`bash
python -m benchmarks.lenticular_semantic_v19_benchmark \\
  --train data/external/scier/train.jsonl \\
  --validation data/external/scier/dev.jsonl \\
  --test data/external/scier/test.jsonl \\
  --test-ood data/external/scier/test_ood.jsonl \\
  --ud-train data/external/ewt/train.conllu \\
  --output results/wise_v19_lenticular_scier_report.json
\`\`\`

The workflow fetches the same pinned SciER and UD EWT commits as the v1.8
experiment at CI runtime. Source sentences and annotations are not committed
or uploaded; only aggregate metrics are retained.

## Promotion gates

The existing gates remain unchanged:

| Gate | Requirement |
|---|---:|
| Validation precision | >= 0.90 |
| Validation recall | >= 0.70 |
| Validation prediction coverage | >= 0.01 |
| Validation false-acceptance rate | <= 0.02 |
| Training false positives | 0 |

The current SciER experiment cannot certify these gates for view selection
because attachment labels are absent. It therefore promotes zero rules by
design. No threshold is relaxed to make the prototype appear successful.


## Benchmark refinement

The first natural-text run exposed a modelling issue: its initial adapter grouped
different predicates involving the same participant pair into one case. Those
predicates may express coexisting facts, not alternative interpretations of a
single predicate. The adapter and metrics were corrected so each case is scoped
to one predicate anchor; multiple views now mean competing hypotheses for that
same predicate only.

The initial run's multi-view counts are superseded and must not be interpreted
as ambiguity rates. The benchmark also now learns document-supported
structural signatures from training frames without assigning SciER relation
labels to those frames. A corrected document-separated run is required before
reporting final coverage, ambiguity, or transfer measurements.

## Limitations and next falsification steps

- SciER is specialist scientific writing, not general English.
- Its OOD split contains new documents and entities but shares relation labels
  with training.
- Gold NER spans isolate participant grounding from entity recognition.
- The current adapter sees one dependency analysis per sentence. It preserves
  alternative shared-predicate frames, but it does not yet generate every
  linguistically possible parse or PP attachment.
- The evidence model needs trusted view-level annotations. Relation-participant
  labels cannot substitute for those annotations.
- The information-gain API receives outcome likelihoods; automatically
  learning calibrated likelihoods for proposed observations is a later gate.
- Structural signature recurrence is not semantic correctness.
- No inference is upgraded to an observed fact and no production WISE route is
  changed by this branch.
