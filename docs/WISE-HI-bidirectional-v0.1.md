# WISE-HI v0.1 — bidirectional semantic reasoning

**Status:** research prototype on `research/wise-hi-bidirectional-v0.1`, stacked on the evidence-preserving rulebook integration branch.

## Research question

Can a bounded symbolic reasoner send useful, evidence-grounded feedback back to a semantic analyzer, improving candidate interpretation without converting hypotheses into facts or weakening WISE's abstention contract?

This milestone implements a bidirectional interface, not a neural model and not a claim of general intelligence.

## Data flow

1. A validated `WISE.UtteranceMeaning.v1` graph is supplied.
2. `UtteranceRuleReasoner` projects only policy-approved, evidence-backed claims into its bounded rule engine.
3. The rule engine derives conclusions and preserves proof/evidence provenance.
4. `HybridReasoningEngine` compares relation candidates with those derived conclusions.
5. It returns one of four feedback dispositions:
   - `corroborated`: an independent evidence path entails the candidate;
   - `contradicted`: an opposite-polarity derived fact exists;
   - `conflicted`: both positive and negative support exist;
   - `unresolved`: there is no validated independent support.
6. An optional semantic refiner may consume the feedback and return a new validated meaning graph. The engine re-runs reasoning for at most eight rounds.

## Trust boundaries

- The input meaning graph is immutable.
- Feedback is advisory and is never automatically promoted into asserted or inferred truth.
- Corroboration requires evidence IDs disjoint from the candidate's own evidence IDs.
- The refiner must preserve the original utterance identity, exact source text and all existing evidence records.
- Existing truth-bearing relations and accepted event frames cannot be changed.
- New truth-bearing relations or accepted event frames cannot be introduced by feedback.
- The reasoner cannot manufacture evidence.
- Every reasoning result remains non-executable.
- Repeated graph fingerprints stop the loop; the maximum number of rounds is eight.

This deliberately prevents circular self-confirmation: a candidate cannot corroborate itself merely because its own evidence was used to derive the same fact.

## API

```python
from wise_n.hybrid_reasoning_v1 import HybridReasoningEngine

result = HybridReasoningEngine().run(meaning)
for signal in result.feedback:
    print(signal.disposition, signal.reason, signal.evidence_ids)
```

An upstream analyzer can optionally consume feedback:

```python
result = HybridReasoningEngine().run(
    meaning,
    refiner=my_semantic_refiner,
    max_rounds=3,
)
```

The refiner must return a new validated `UtteranceMeaning` with the same utterance ID and source text. It may revise candidate-level information, but cannot use this feedback channel to create accepted truth.

## Validation

Run:

```bash
python -m pytest -q tests/test_utterance_rulebook_v1.py tests/test_hybrid_reasoning_v1.py
python -m pytest -q
```

The focused tests cover independent corroboration, opposite-polarity contradiction, explicit conflict, unsupported relations, no automatic promotion, bounded multi-round refinement, evidence preservation, source identity and iteration limits.

## Limits and next gates

- Only relation types already supported by the English rulebook receive feedback classification.
- Lexical sense selection, semantic-role selection, coreference resolution, causal reasoning and scope resolution remain outside this milestone.
- The refiner is an interface; this milestone does not train a neural semantic analyzer.
- The current relation fixtures are controlled tests, not independent human-authored validation.
- Next gate: connect the feedback interface to the existing contextual grounding and meaning adapter through a separate experimental adapter, then evaluate on document-disjoint human-authored contrastive examples. Require improvements in candidate precision and selective risk without reducing coverage through indiscriminate abstention.
- The compact runtime and zero-large-model constraint remain unchanged. GPU/TPU acceleration is not required for this symbolic integration milestone.
