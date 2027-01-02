# WISE-N Adaptive Reasoning Controller v1

## Purpose
Select a compatible reasoning engine for a validated WISE SemanticFrame using
evidence sufficiency and estimated compute, memory and latency. This is a
routing policy, not a parser or execution engine.

## Existing contracts reused
- WISE.SemanticFrame.v1 remains the typed executable-task envelope.
- WISE.UtteranceMeaning.v1 remains explicitly non-executable. It must pass
  through a separate validated meaning-to-task adapter before routing.
- Existing LogicQueryAgent and EndToEndWISE execution/verification contracts
  remain authoritative. This controller does not duplicate their planners.

## Routing policy
1. Reject non-SemanticFrame input.
2. Abstain on non-executable classification/evidence frames.
3. Enforce global semantic-confidence and unresolved-evidence limits.
4. Estimate task complexity from typed predicates and rule-path lengths.
5. Consider only engines declaring support for the frame task schema.
6. Reject engine estimates exceeding operation, memory or latency budgets.
7. Rank feasible engines by a deterministic normalized cost, then priority
   and engine name.

## Important limitations
- Estimates are advisory; they are not hard runtime enforcement.
- No engine is executed by this module.
- No result is accepted without the selected engine's independent verification.
- The first version does not infer capability from natural-language text.
- An empty route is an explicit abstention, not a fallback to an unvalidated LLM.

## Next
Implement adapters for existing WISE logic-query and concept-query agents, then
add multiple equivalent engine profiles (symbolic, vector-symbolic retrieval,
and compact neural-symbolic) only when they implement the same task contract.
Benchmark routing quality, actual cost and verified answer quality on matched
held-out tasks before enabling automatic execution.
