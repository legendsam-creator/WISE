# WISE-N — structured intelligence, practical judgment and mathematics v0.1

**Status:** experimental research implementation on
`research/wisdom-mathematical-reasoning-v0.1`, based on `development`.

This milestone adds three bounded reasoning services and one versioned semantic
contract. It does not establish general intelligence, human-level judgment,
unrestricted mathematics, or unrestricted English understanding.

## Why this is a separate layer

WISE already has a language/meaning research path, a shared
`WISE.SemanticFrame.v1`, Boolean and relational reasoning, bounded concept
induction, candidate operator discovery, and an independent evaluator for its
read-only relational World. This milestone does not replace those components.

The new services sit beside interpretation and task execution:

- language systems identify what an utterance might mean;
- mathematics transforms a structured mathematical problem using explicit
  symbolic rules;
- judgment compares structured alternatives against declared values, evidence,
  constraints and scenarios;
- metacognitive auditing inspects the provenance and epistemic structure of a
  reasoning trace;
- the existing task executor remains responsible only for its already
  supported, independently verified world-query operations.

The math and decision problem schemas are not executable world actions. The
`SemanticFrame.executable` whitelist is unchanged, and
`WorldTaskExecutor` must reject `WISE.MathProblem.v1` and
`WISE.DecisionProblem.v1`.

## Components

### 1. Exact mathematics — `wise_n/mathematics.py`

Public types:

- `MathProblem(operation, expression, variable=None, bindings={})`
- `MathReasoner.solve(problem)` and `solve_frame(frame)`
- `MathResult`, with exact result text, transformation notes, verification
  status and verification method
- `binomial_probability(trials, successes, probability)`

The first supported operations are:

- exact rational evaluation;
- polynomial simplification and collection of like terms;
- linear equation solving;
- quadratic equation solving;
- polynomial differentiation;
- polynomial integration with an integration constant;
- exact binomial probability as a reusable calculation primitive.

The expression parser accepts a strict subset of arithmetic AST nodes. It does
not call Python `eval`, import user expressions, or execute arbitrary code.
Expression length, AST size/depth, integer exponents and polynomial expansion
are bounded. Unsupported functions and operators fail explicitly.

Verification paths differ by operation:

- evaluation uses a second exact expression evaluator;
- linear and rational quadratic roots are substituted into the exact
  equation-difference polynomial;
- irrational and complex quadratic roots are represented by the quadratic
  formula identity rather than rounded decimals;
- simplification is cross-checked against the original expression on a
  deterministic rational sample grid;
- differentiation uses a second expression-tree derivative path;
- integration is checked by differentiating the proposed antiderivative and
  recovering the exact polynomial input.

A sample-grid check is a useful regression check, not a formal proof of
polynomial identity. Later releases should use canonical polynomial equality
and independent proof objects wherever possible.

Not yet implemented: a natural-language mathematical word-problem parser,
geometry, trigonometry, matrices, numerical methods, arbitrary symbolic
functions, limits, series, formal theorem proving, or unrestricted
multivariable calculus. The current engine is a bounded foundation, not a
complete computer algebra system.

### 2. Practical judgment — `wise_n/wisdom.py`

Public types:

- `Criterion`: name, weight, bounds, higher/lower preference and optional
  hard acceptance threshold;
- `Scenario`: an explicitly supplied outcome scenario and probability;
- `Evidence`: a claim, source, user-supplied reliability assessment and
  optional alternative scope;
- `Alternative`: scenario-by-criterion outcomes and reversibility;
- `DecisionProblem`: the complete structured decision;
- `JudgmentProfile`: risk aversion, uncertainty penalty and abstention
  thresholds;
- `JudgmentEngine.assess(problem)`: returns a `JudgmentReport`.

The engine reports expected utility, worst-case utility, outcome dispersion,
criterion-level expected utility, Pareto dominance, evidence summaries, and a
sensitivity check over five risk-aversion settings. It enforces hard criterion
thresholds before recommending anything.

It may return:

- `provisional_recommendation`;
- `needs_more_information`;
- `no_clear_winner`;
- `risk_sensitive`;
- `no_feasible_option`.

It does not force a winner when evidence is weak, the leading options are too
close, or the winner changes under the risk sensitivity check.

**Values are inputs, not hidden truths.** WISE does not decide what a person
should value. The user or a separately governed policy must provide goals,
criterion weights, value bounds, scenario probabilities, hard constraints,
acceptable risk and what counts as reliable evidence. These declared
probabilities are assumptions supplied to the model, not probabilities
discovered by WISE.

The reported evidence confidence is the mean of the reliability annotations
provided for an alternative. It is a transparent heuristic, not a calibrated
probability, and it does not establish that evidence sources are independent.
A later version should model source dependence, contradictory evidence,
distributional fairness, affected stakeholders, option value, and uncertainty
in the scenario probabilities directly.

This engine provides decision support, not automatic authority to make
high-impact decisions or perform external actions.

### 3. Metacognitive audit — `wise_n/cognition.py`

A `WISE.ReasoningTrace.v1` records:

- observed and derived claims;
- evidence records, source and reliability annotations;
- ordered inference steps;
- inference type: deduction, induction, abduction, analogy, calculation or
  decision;
- explicit assumptions, competing explanations, support counts,
  counterexamples, relation mappings, known limitations and falsification
  tests.

`ReasoningAuditor.audit(trace)` checks structural reachability, provenance
references, ordered premises, rule validation flags, and confidence discipline.
It flags induction without counterexamples or falsification tests, abduction
without competing explanations, analogies without relationship mappings and
known differences, and conclusions more confident than their premises or
inference steps.

The auditor cannot determine whether arbitrary claims are true or whether a
domain rule is sound. A structurally consistent trace is not proof. Independent
evidence checking, executable proof kernels, calibrated confidence and
empirical falsification remain separate requirements.

### 4. Shared entry point — `wise_n/intelligence.py`

`WISEIntelligence` exposes:

- `solve_math(MathProblem | SemanticFrame)`;
- `assess_decision(DecisionProblem | SemanticFrame, profile=None)`;
- `audit_reasoning(ReasoningTrace)`.

The individual modules remain directly usable. The façade coordinates access;
it is not a new general-purpose language model.

## Architecture and safety invariants

1. Preserve the existing `WISE.SemanticFrame.v1` envelope and version the
   new task schemas as `WISE.MathProblem.v1` and
   `WISE.DecisionProblem.v1`.
2. Math and decision frames are non-executable through the existing
   `WorldTaskExecutor`.
3. Classification, hypotheses and evidence-only records do not become actions
   merely because they have a high score.
4. Reject malformed, unsupported, oversized or internally inconsistent input.
5. Retain exact values where possible; do not silently round symbolic results.
6. Keep assumptions, evidence sources, uncertainty and verification methods
   visible in outputs.
7. A failed verification must never be represented as a verified result.
8. Do not silently promote a weighted score into a moral truth or universal
   recommendation.
9. Preserve all legacy language, semantic-frame and executor regression tests.

## Run

```bash
python -m pip install -r requirements.txt
python -m pytest -q tests/test_mathematics.py
python -m pytest -q tests/test_wisdom.py
python -m pytest -q tests/test_cognition.py
python -m pytest -q
```

GitHub Actions workflow:
`.github/workflows/wise-n-wisdom-math-v01.yml`.

## Research gates before broader claims

### Mathematics
- Add independently generated arithmetic/algebra test sets and compare against
  exact reference implementations.
- Add inequalities, rational functions, systems of equations, geometry and
  probability/statistics in separate versioned modules.
- Introduce property-based tests, mutation tests and symbolic identity checks.
- Add independently checked proof certificates for operations that claim
  symbolic equivalence.
- Add a natural-language math-to-TaskIR parser and test it on held-out,
  independently authored word problems. Never conflate a correct parser with
  a correct solver.

### Practical wisdom
- Evaluate decisions against held-out expert and stakeholder assessments.
- Add conflicting sources, correlated evidence, missing evidence and changing
  probabilities.
- Test whether the engine recognises irreversible decisions and the value of
  delaying action to gather information.
- Include distributional/fairness impacts only when the affected parties,
  measures and constraints are explicitly represented.
- Measure decision quality, calibration, abstention and regret, not merely
  agreement with an answer key.
- Do not use a single universal weight profile for every person or situation.

### General reasoning
- Connect language to the structured APIs only through a validated meaning
  representation and explicit mappings. Do not add keyword-to-decision shortcuts.
- Teach the system to construct traces from actual inference steps instead of
  asking it to generate a post-hoc explanation.
- Let falsification tests update candidate hypotheses, while keeping the
  training, validation and final test sets separate.
- Add multi-step planning with explicit preconditions, predicted effects,
  resource limits, approval gates and postcondition verification.
- Compare on unfamiliar tasks and domains with strong baselines, publish
  negative results, and report coverage alongside accuracy.

The appropriate long-term goal is not a declaration that WISE is wise or
intelligent. It is a growing set of independently tested, bounded capabilities
whose assumptions, evidence, limits and failures are visible.
