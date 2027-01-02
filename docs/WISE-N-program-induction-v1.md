# WISE-N Program Induction v1

## Purpose
A bounded, non-neural program-synthesis baseline testing whether WISE can infer
reusable transformations from input/output examples without adding neural
parameters or executing generated source code.

## Current DSL
- Inputs and explicit scalar constants.
- Numeric: addition, subtraction, multiplication, negation and absolute value.
- Strings: concatenation, lower/upper casing, stripping and reversal.
- Structural: length and sequence reversal.
- Boolean: negation, equality and numeric less-than.

Expressions are immutable data structures interpreted by a closed evaluator.
No Python eval/exec, dynamic imports or generated source execution is used.

## Search controls
The enumerator has explicit maximum expression depth, candidate count, number
of returned solutions and equivalent-signature retention. Search is
deterministic. Constants are supplied explicitly; target outputs are not
automatically added to the constant vocabulary.

## Counterexample-guided refinement

The module also exposes a bounded CEGIS loop. A caller-supplied verifier either
accepts a candidate by returning None or supplies a new input/output
counterexample. The loop adds that example and resynthesizes under a shared
candidate budget and a maximum round count. Repeated counterexample inputs are
rejected to prevent non-progress loops.

CEGIS is only as strong as its verifier. A test oracle is not a formal proof;
the result is labeled verified only relative to the supplied verifier.

## Scientific limitations
This is not general program synthesis, an autonomous coding agent, or evidence
of general intelligence. It currently handles a small scalar DSL and finite
demonstrations. It does not synthesize loops, recursion, stateful programs,
relational rules, probabilistic procedures or natural-language instructions.

A discovered expression must be evaluated on held-out examples and tested
against counterexamples before it can become a reusable WISE procedure.
Search-budget exhaustion is reported explicitly and is not proof that no
solution exists.

## Next experiments
1. Compare against lookup-table memorization and simple statistical baselines.
2. Add typed list/tuple construction and safe projection.
3. Add counterexample-guided inductive synthesis (CEGIS).
4. Add relational Datalog-style rule induction as a separate engine.
5. Measure candidate growth, solve rate, generalization and runtime.
6. Integrate through existing WISE meaning/execution contracts only after
   independent validation.
