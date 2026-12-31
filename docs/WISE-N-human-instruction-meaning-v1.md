# WISE human-instruction meaning v1

**Status:** first end-to-end research gate; not unrestricted English understanding.

## Objective

Measure whether WISE can turn previously unseen, human-written English assistant requests into complete, source-grounded meaning graphs, reason about missing or unresolved information, and abstain rather than force an interpretation.

## Data and separation

The first gate uses AmazonScience MASSIVE 1.1, pinned to revision
`94958ebe4ab780f71b185b8be505c1ef8e60dbd2` (CC BY 4.0). The English
`en-US` official train split fits the intent and token-level slot models.
The official validation split selects confidence and margin thresholds.
The official test split is not used for fitting or threshold calibration.
However, it has been queried in several development iterations, so its
reported results are developmental diagnostics rather than a fresh blind
holdout. The report contains aggregate
metrics, hashes and domain counts only; raw corpus text is not exported.

MASSIVE contains 18 assistant-command domains, 60 intent labels and 55 slot
types. Its utterances are independently authored/localized assistant requests,
not unrestricted multi-turn discourse.

## Interpretation route

1. A sparse non-neural intent learner predicts an open-label assistant intent.
2. A two-stage sparse tagger first detects contiguous value spans, then
   classifies each complete span's slot type from its value and surrounding
   context. Gold `annot_utt` spans are used only for training labels and
   validation/test scoring; they are never passed to inference. Each stage has
   an independent validation precision gate.
3. The predictions are projected into the existing
   `WISE.UtteranceMeaning.v1` graph. Intent and slot values remain candidate
   interpretations with source offsets and evidence IDs.
4. `InstructionMeaningReasoner` checks source evidence, unresolved spans and
   high-support slot patterns observed in training. It emits a structured
   explanation or abstains. It does not select lexical senses, infer general
   world facts, create executable TaskIR, or authorize actions.

The BIO span decoder permits a slot to cover multiple tokens. It preserves
character offsets from the original utterance and resolves overlapping tags by
sequence order rather than guessing from entity names.

## Metrics

The report records:
- intent candidate accuracy, evidence-threshold coverage and selective accuracy;
- exact slot-span precision, recall and F1 (boundary plus slot type);
- exact meaning-frame accuracy (intent plus the complete set of slot spans);
- reasoner coverage and selective exact-frame accuracy;
- incorrect frames on which the reasoner abstained;
- all results broken down by MASSIVE domain;
- calibration thresholds chosen on validation only.

Thresholds are not treated as calibrated probabilities. The report states
whether the requested validation selective-accuracy/precision targets were met.

## Safeguards and limitations

- The generated meaning graph is never executable.
- An intent label is represented as an unresolved predicate candidate, not as a
  verified lexical sense or proof of user intent.
- Slot roles are retained as dataset-defined `slot:<type>` labels. They are
  not converted into universal agent/patient/recipient roles.
- A completeness profile is required for every intent before the reasoner can
  mark a meaning complete. Empty profiles are supported only when at least 85%
  of 20 or more training examples are explicitly slotless. Missing or
  inconsistent profiles cause abstention.
- Uncertain candidate tokens remain explicit unresolved spans.
- If either boundary precision or slot-type selective accuracy fails its
  validation gate, the reasoner abstains rather than treating the slot layer
  as complete.
- This is a single-turn, task-oriented English evaluation. It does not test
  open-domain conversation, full semantic-role interpretation, coreference,
  discourse, causal reasoning, or execution safety.

**Promotion rule:** all future model and policy changes must be selected using
training/validation only. A new independent human-authored test set is required
before a final generalization claim; the reused MASSIVE test split remains
diagnostic and must not be described as untouched. Success on MASSIVE is a
measured milestone, not a claim of unrestricted English understanding.
