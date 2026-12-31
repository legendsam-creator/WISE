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
2. A constrained linear-chain BIO perceptron detects contiguous value spans
   from sentence-context features. A separate sparse classifier assigns the
   type of each whole span using its value and surrounding context. Gold
   `annot_utt` spans are used only for training labels and validation/test
   scoring; they are never passed to inference. Each stage has an independent
   validation gate.
3. The predictions are projected into the existing
   `WISE.UtteranceMeaning.v1` graph. Intent and slot values remain candidate
   interpretations with source offsets and evidence IDs.
4. `InstructionMeaningReasoner` checks source evidence, unresolved spans and
   per-intent completeness profiles learned from training. A profile is
   supported only when the intent has at least 20 training examples and either
   a slot type appears in at least 85% of them (with at least 20 examples), or
   at least 85% of them are explicitly slotless. Missing or unsupported
   profiles cause abstention. It does not select lexical senses, infer general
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

## Development results — 2026-12-31

The end-to-end workflow and full repository regression suite passed on research
commit `402a80de438e1f3e7e73cdf81beec86ac742b910` (run
[52994892511](https://github.com/legendsam-creator/WISE/actions/runs/52994892511)).
This means the code and benchmark execute successfully; it does not mean the
understanding gate passed.

| Measurement | Result |
|---|---:|
| Training examples | 11,514 |
| Supported completeness profiles | 5 of 60 intents |
| Supported slotless profiles | 4 |
| Validation BIO boundary precision | 82.95% |
| Validation BIO boundary recall | 18.14% |
| Validation BIO boundary F1 | 29.77% |
| Validation slot-type selective accuracy | 84.78% (46/2,012 spans accepted) |
| Test intent coverage | 44.62% |
| Test intent selective accuracy | 82.22% |
| Test slot-span precision | 38.46% (5/13) |
| Test slot-span recall | 0.18% |
| Test slot-span F1 | 0.35% |
| Test exact meaning-frame accuracy | 11.74% |
| Reasoner complete-meaning coverage | 2.49% (74/2,974) |
| Reasoner exact-frame accuracy when it accepted | 55.41% (41/74) |

The precision gate was met on validation only by taking a very conservative
boundary threshold. That operating point did not transfer: test slot recall
fell to 0.18%. The reasoner consequently accepted only 74 test frames, and 33
of those accepted frames were not exact. This is not reliable structured
understanding. The reasoner abstained on 2,900 test utterances.

Only five of 60 intents obtained a supported completeness profile from the
training split. This is an important coverage limitation, not a solved
completeness problem. A high-confidence intent prediction alone is not enough
to infer that all required information has been understood.

**Test-data caveat:** the official MASSIVE test split was run in multiple
development iterations. It was not used for model fitting or threshold
selection, but it is no longer a fresh blind holdout. These numbers are
developmental diagnostics only. A new, untouched, human-authored test set is
required before making an independent generalization claim.

**Gate decision:** failed. WISE now has a reproducible raw-text-to-meaning-graph
pipeline with evidence-linked candidates and explicit abstention. It has not
demonstrated reliable end-to-end understanding even within MASSIVE's
single-turn assistant-request domain, and it has not demonstrated unrestricted
English understanding.
