# WISE-N v1.4 — unfamiliar concepts and validated reasoning operators

**Status:** validated within the exact scope and limitations recorded in [v1.4 results](WISE-N-v1.4-results.md).

## Research question

Can WISE learn a concept from labeled examples in an unfamiliar domain, propose a reusable reasoning operator from demonstrations, reject counterexamples, and generalise to independently authored natural-language instructions?

## New concept learning

`ExampleConceptLearner` wraps the existing bounded relational path inducer in a strict train/validation/test protocol:

1. Propose a concept from labeled positive and negative graph examples.
2. Discover typed paths from observed graph structure rather than selecting a domain-specific vocabulary entry.
3. Validate the proposed rule on a separate balanced validation split.
4. Promote only when validation covers positives and rejects counterexamples. The default gate requires zero false positives and zero false negatives.
5. Evaluate the promoted concept on an untouched held-out split.

The tests introduce symbols absent from earlier WISE vocabularies, including `aerostat`, `flightworthy`, `serviced_through`, and `certified_team`. The concept definition is not supplied to the learner.

This is bounded symbolic induction over typed graph paths. It does not yet learn unrestricted word meanings from raw prose, and it still relies on labeled examples.

## Candidate reasoning-operator discovery

`ReasoningOperatorDiscovery` receives source-target demonstrations and contrastive negative examples. It mines common typed paths from positive demonstrations, excludes paths that also explain training counterexamples, and returns a non-executable `OperatorHypothesis`.

A separate validation set must contain positive and negative examples. The operator is promoted only when it covers validation positives and rejects every validation counterexample. Its final held-out score is measured separately. A failed candidate remains non-executable.

The first operator family is deliberately constrained to typed graph-path transformations. It is not arbitrary program synthesis, but it supplies a reproducible proposal-and-falsification loop.

## Boolean reasoning

`LogicQueryInterpreter` adds `WISE.LogicQuery.v1`, with explicit `all`, `any`, and `none` predicate groups for AND, OR, and NOT. The planner verifies that each execution step matches the semantic frame; stale or tampered plans are rejected. A separate reference evaluator independently computes expected answers. Unknown content words and ambiguous operator precedence must be rejected, not guessed.

A 400-task project-authored benchmark covers held-out Boolean compositions in campus-infrastructure and aviation-maintenance graph environments. This tests compositional symbolic generalisation, not independently authored language understanding.

## Independent human-authored language evaluation

The workflow downloads a pinned CLINC150 dataset revision and evaluates the existing sparse intent learner. Two entire domains, `auto_and_commute` and `travel`, are excluded from classifier training. The abstention threshold is calibrated only on the dedicated out-of-scope validation split; held-out-domain validation rows are not used to select it. The held-out domain test examples and independent out-of-scope test examples then measure false acceptance.

The source repository and pinned dataset revision are (the repository LICENSE specifies CC BY 3.0):

https://github.com/clinc/oos-eval/tree/828f8093932c8fe6ca7936c3d2e52903b1c523de/data

This measures intent-level generalisation and rejection only. It is not a full semantic parser, a planning benchmark, or a test of external action execution.

## Compute and parallelism

The complete test suite and benchmark shards run under a 2 GiB per-process virtual-memory cap. The synthetic benchmark has 20 shards; the workflow allows up to 19 shard jobs plus one independent CLINC150 job to request the 20 standard GitHub-hosted runner slots available on eligible Free plans. Actual simultaneous starts remain subject to account-wide usage and other running workflows.

The virtual-memory cap is not a physical RAM test of the target laptop.

## Limitations and next gates

- Collect independently authored, multi-domain instructions and evaluate full instruction-to-semantic-plan structure, not just intent labels.
- Learn from noisy, incomplete, and contradictory examples without silently overfitting.
- Extend operator discovery beyond paths to composable transformations with formal preconditions and predicted effects.
- Test concepts and operators on unseen relation types and genuinely new graph schemas.
- Add a read-only real-world environment adapter and independently check postconditions.
- Measure resident memory, start-up cost, and continual-learning retention on the actual low-memory target device.

No result in this milestone establishes unrestricted language understanding or general intelligence. Claims must stay within the tested grammar, examples, domains, and operators.


## Validation-promotion integrity

The v1.4 concept and operator promotion APIs require a validation certificate recorded by the same learner/discovery instance that issued it. A manually constructed report, or a valid report issued by a different instance, is rejected. Promoted objects carry an internal in-process seal and refuse execution when constructed without it. This protects the normal API workflow; it is not a security boundary against arbitrary code already running inside the Python process.
