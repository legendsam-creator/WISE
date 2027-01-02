# WISE-N Adaptive Reasoning Controller v1

## Purpose
Select and dispatch a compatible reasoning engine for a validated WISE
SemanticFrame using evidence sufficiency and estimated compute, memory and
latency. The controller does not parse language or change task meaning.

## Existing contracts reused
- WISE.SemanticFrame.v1 remains the typed executable-task envelope.
- WISE.UtteranceMeaning.v1 remains explicitly non-executable. It must pass
  through a separate validated meaning-to-task adapter before routing.
- Existing LogicQueryPlanner, QueryPlanner and WorldTaskExecutor remain the
  authoritative planners/executors. The adapter layer wraps them rather than
  duplicating their algorithms.

## Routing policy
1. Reject non-SemanticFrame input.
2. Abstain on non-executable classification/evidence frames.
3. Enforce global semantic-confidence and unresolved-evidence limits.
4. Estimate task complexity from typed predicates and rule-path lengths.
5. Consider only engines declaring support for the frame task schema.
6. Reject estimates exceeding operation, memory or latency budgets.
7. Rank feasible engines by deterministic normalized cost, then priority
   and engine name.

## Existing-engine adapters
Module: wise_n/reasoning_engine_adapters_v1.py

- LogicQueryPlanner v1.4 adapter for WISE.LogicQuery.v1.
- QueryPlanner v1.3 adapter for WISE.ConceptQuery.v1.
- WorldTaskExecutor adapter for WISE.SymbolicRule.v1.

The adapters consume an already validated frame and a World. They do not
interpret raw text or persist verified memory. Each computes an answer and an
independent reference result. The controller performs a second equality check,
returns an accepted answer only when both verification signals agree, and
records actual adapter latency. Failed or inconsistent results are blocked.
The registry is built for a specific World snapshot; rebuild it when that
world changes so resource estimates remain relevant.

## Important limitations
- Cost estimates are advisory; they are not hard runtime enforcement.
- The first adapter set contains one existing engine per task schema; it does
  not yet compare multiple independent engines for the same task.
- No fallback is attempted after an unverified result.
- The adapters are read-only and do not persist memory.
- Actual latency is measured; the initial cost model is heuristic and needs
  calibration against repeated benchmark runs.
- No claim of frontier-level reasoning or Raspberry Pi performance follows
  from these adapters.

## Reproduction
    python -m pytest -q tests/test_adaptive_reasoning_controller_v1.py tests/test_reasoning_engine_adapters_v1.py
