"""Bounded enumerative program-synthesis baseline for WISE.

The synthesizer searches a deliberately small expression DSL. It never
evaluates generated Python, imports generated modules, or executes arbitrary
source. A discovered expression is a hypothesis, not a trusted procedure.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
from typing import Callable, Mapping, Sequence

Scalar = str | int | float | bool | None

@dataclass(frozen=True)
class SynthesisExample:
    inputs: Mapping[str, Scalar]
    output: Scalar

@dataclass(frozen=True)
class Expression:
    op: str
    args: tuple["Expression", ...] = ()
    value: Scalar = None

    def __post_init__(self) -> None:
        arities = {
            "input": 0, "const": 0,
            "abs": 1, "len": 1, "lower": 1, "neg": 1,
            "not": 1, "reverse": 1, "strip": 1, "upper": 1,
            "add": 2, "concat": 2, "eq": 2, "lt": 2,
            "mul": 2, "sub": 2,
        }
        if self.op not in arities:
            raise ValueError(f"unsupported expression operation: {self.op}")
        if not isinstance(self.args, tuple) or len(self.args) != arities[self.op]:
            raise ValueError(f"{self.op} expects {arities[self.op]} expression arguments")
        if any(not isinstance(arg, Expression) for arg in self.args):
            raise TypeError("expression arguments must be Expression instances")
        if self.op == "input":
            if not isinstance(self.value, str) or not self.value:
                raise ValueError("input expressions require a non-empty string name")
        elif self.op == "const":
            if not _is_hashable_scalar(self.value):
                raise TypeError("constant expressions require a finite scalar value")
        elif self.value is not None:
            raise ValueError("operation expressions cannot carry a literal value")

    @property
    def depth(self) -> int:
        return 0 if not self.args else 1 + max(arg.depth for arg in self.args)

    @property
    def size(self) -> int:
        return 1 + sum(arg.size for arg in self.args)

    def evaluate(self, inputs: Mapping[str, Scalar]) -> Scalar:
        if self.op == "input":
            name = self.value
            if name not in inputs:
                raise KeyError(name)
            return inputs[name]
        if self.op == "const":
            return self.value
        values = tuple(arg.evaluate(inputs) for arg in self.args)
        if self.op == "neg": return -_number(values[0])
        if self.op == "abs": return abs(_number(values[0]))
        if self.op == "len":
            if not isinstance(values[0], (str, tuple, list)):
                raise TypeError("len expects a string or sequence")
            return len(values[0])
        if self.op == "lower": return _string(values[0]).lower()
        if self.op == "upper": return _string(values[0]).upper()
        if self.op == "strip": return _string(values[0]).strip()
        if self.op == "reverse":
            value = values[0]
            if isinstance(value, str): return value[::-1]
            if isinstance(value, (tuple, list)): return tuple(reversed(value))
            raise TypeError("reverse expects a string or sequence")
        if self.op == "not":
            if not isinstance(values[0], bool):
                raise TypeError("not expects a boolean")
            return not values[0]
        if self.op == "add": return _number(values[0]) + _number(values[1])
        if self.op == "sub": return _number(values[0]) - _number(values[1])
        if self.op == "mul": return _number(values[0]) * _number(values[1])
        if self.op == "concat": return _string(values[0]) + _string(values[1])
        if self.op == "eq": return values[0] == values[1]
        if self.op == "lt": return _number(values[0]) < _number(values[1])
        raise ValueError(f"unsupported expression operation: {self.op}")

@dataclass(frozen=True)
class SynthesisResult:
    solutions: tuple[Expression, ...]
    explored_candidates: int
    truncated: bool
    max_depth: int

    @property
    def found(self) -> bool:
        return bool(self.solutions)

def _number(value: Scalar) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("expected a numeric value")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("non-finite numeric value")
    return value

def _string(value: Scalar) -> str:
    if not isinstance(value, str):
        raise TypeError("expected a string")
    return value

def _signature(expression: Expression, examples: Sequence[SynthesisExample]):
    values = []
    for example in examples:
        try:
            value = expression.evaluate(example.inputs)
        except (ArithmeticError, KeyError, TypeError, ValueError, OverflowError):
            return None
        if not _is_hashable_scalar(value):
            return None
        # Python considers True == 1 and 1.0 == 1. Keep output types distinct.
        values.append((type(value).__name__, value))
    return tuple(values)

def synthesize(
    examples: Sequence[SynthesisExample], *,
    constants: Sequence[Scalar] = (0, 1, -1, ""),
    max_depth: int = 3, max_candidates: int = 20_000,
    max_solutions: int = 3, max_per_signature: int = 6,
) -> SynthesisResult:
    """Find small expressions matching every supplied input/output example.

    Search is deterministic and bounded. Target outputs are never automatically
    inserted as constants, preventing one-example output lookup from posing as
    a learned transformation.
    """
    if not examples:
        raise ValueError("at least one synthesis example is required")
    limits = (max_depth, max_candidates, max_solutions, max_per_signature)
    if any(isinstance(value, bool) or not isinstance(value, int) for value in limits):
        raise ValueError("search limits must be integers")
    if (max_depth < 0 or max_candidates < 1 or max_solutions < 1
            or max_per_signature < 1):
        raise ValueError("search limits must be positive (max_depth may be zero)")
    if any(not isinstance(example.inputs, Mapping) for example in examples):
        raise TypeError("each example inputs value must be a mapping")
    for example in examples:
        if any(not _is_hashable_scalar(value) for value in example.inputs.values()):
            raise TypeError("input values must be finite hashable scalars")
    all_names = [name for example in examples for name in example.inputs]
    if any(not isinstance(name, str) or not name for name in all_names):
        raise ValueError("input names must be non-empty strings")
    names = sorted(set(all_names))
    if any(not _is_hashable_scalar(value) for value in constants):
        raise TypeError("constants must be hashable scalar values")
    target_values = tuple(example.output for example in examples)
    if any(not _is_hashable_scalar(value) for value in target_values):
        raise TypeError("outputs must be hashable scalar values")
    # Match the typed signature used by candidate evaluation.
    target = tuple((type(value).__name__, value) for value in target_values)

    pool: list[Expression] = []
    signatures: dict[tuple[Scalar, ...], int] = {}
    explored = 0
    truncated = False
    solutions: list[Expression] = []

    def consider(expression: Expression) -> bool:
        nonlocal explored, truncated
        if explored >= max_candidates:
            truncated = True
            return False
        explored += 1
        signature = _signature(expression, examples)
        if signature is None:
            return True
        if signature == target:
            solutions.append(expression)
            return len(solutions) < max_solutions
        count = signatures.get(signature, 0)
        if count < max_per_signature:
            signatures[signature] = count + 1
            pool.append(expression)
        return True

    bases = [Expression("input", value=name) for name in names]
    bases.extend(Expression("const", value=value) for value in constants)
    bases.sort(key=_render)
    for expression in bases:
        if not consider(expression): break
    if solutions:
        return SynthesisResult(tuple(solutions), explored, truncated, max_depth)

    unary_ops = ("abs", "len", "lower", "neg", "not", "reverse", "strip", "upper")
    binary_ops = ("add", "concat", "eq", "lt", "mul", "sub")
    for depth in range(1, max_depth + 1):
        previous = tuple(pool)
        # Generate lazily: the candidate budget must also bound temporary
        # search memory, not merely the number of expressions evaluated.
        exhausted = False
        for op in unary_ops:
            for child in previous:
                if child.depth + 1 != depth:
                    continue
                if not consider(Expression(op, (child,))):
                    exhausted = True
                    break
            if exhausted or len(solutions) >= max_solutions:
                break
        if not exhausted and len(solutions) < max_solutions:
            for op in binary_ops:
                for left in previous:
                    for right in previous:
                        if max(left.depth, right.depth) + 1 != depth:
                            continue
                        if not consider(Expression(op, (left, right))):
                            exhausted = True
                            break
                    if exhausted or len(solutions) >= max_solutions:
                        break
                if exhausted or len(solutions) >= max_solutions:
                    break
        if solutions or truncated: break

    solutions.sort(key=lambda item: (item.size, item.depth, _render(item)))
    return SynthesisResult(tuple(solutions[:max_solutions]), explored, truncated, max_depth)


@dataclass(frozen=True)
class CEGISResult:
    """Counterexample-guided synthesis outcome; verified means verifier returned no counterexample."""

    solution: Expression | None
    counterexamples: tuple[SynthesisExample, ...]
    rounds: int
    explored_candidates: int
    truncated: bool
    verified: bool
    reason: str


def _validate_synthesis_example(example: SynthesisExample) -> None:
    if not isinstance(example, SynthesisExample):
        raise TypeError("examples must be SynthesisExample instances")
    if not isinstance(example.inputs, Mapping):
        raise TypeError("each example inputs value must be a mapping")
    if any(not isinstance(name, str) or not name for name in example.inputs):
        raise ValueError("input names must be non-empty strings")
    if any(not _is_hashable_scalar(value) for value in example.inputs.values()):
        raise TypeError("input values must be finite hashable scalars")
    if not _is_hashable_scalar(example.output):
        raise TypeError("outputs must be hashable scalar values")


def _input_key(inputs: Mapping[str, Scalar]) -> tuple[tuple[str, str, Scalar], ...]:
    return tuple(sorted(
        (name, type(value).__name__, value) for name, value in inputs.items()
    ))


def synthesize_with_counterexamples(
    examples: Sequence[SynthesisExample],
    verifier: Callable[[Expression], SynthesisExample | None],
    *,
    constants: Sequence[Scalar] = (0, 1, -1, ""),
    max_depth: int = 3,
    max_total_candidates: int = 20_000,
    max_rounds: int = 8,
) -> CEGISResult:
    """Run bounded counterexample-guided inductive synthesis (CEGIS).

    The verifier returns None when the candidate passes, or one new
    input/output example that disproves it. This is only as strong as the
    supplied verifier; it is not a formal proof unless the verifier is one.
    Candidate search and counterexample rounds share a total candidate budget.
    """
    if not callable(verifier):
        raise TypeError("verifier must be callable")
    if (isinstance(max_rounds, bool) or not isinstance(max_rounds, int)
            or max_rounds < 0):
        raise ValueError("max_rounds must be a non-negative integer")
    if (isinstance(max_total_candidates, bool)
            or not isinstance(max_total_candidates, int)
            or max_total_candidates < 1):
        raise ValueError("max_total_candidates must be a positive integer")
    current = list(examples)
    if not current:
        raise ValueError("at least one synthesis example is required")
    for example in current:
        _validate_synthesis_example(example)
    seen_inputs = {_input_key(example.inputs) for example in current}
    counterexamples: list[SynthesisExample] = []
    explored_total = 0
    any_truncated = False

    for round_index in range(max_rounds + 1):
        remaining = max_total_candidates - explored_total
        if remaining <= 0:
            return CEGISResult(
                None, tuple(counterexamples), round_index, explored_total,
                True, False, "total candidate budget exhausted",
            )
        result = synthesize(
            current, constants=constants, max_depth=max_depth,
            max_candidates=remaining, max_solutions=1,
        )
        explored_total += result.explored_candidates
        any_truncated = any_truncated or result.truncated
        if not result.found:
            reason = ("candidate search budget exhausted" if result.truncated
                      else "no candidate found within the declared DSL and depth")
            return CEGISResult(
                None, tuple(counterexamples), round_index, explored_total,
                any_truncated, False, reason,
            )

        candidate = result.solutions[0]
        counterexample = verifier(candidate)
        if counterexample is None:
            return CEGISResult(
                candidate, tuple(counterexamples), round_index + 1,
                explored_total, any_truncated, True,
                "candidate passed the supplied verifier",
            )
        if not isinstance(counterexample, SynthesisExample):
            raise TypeError("verifier must return SynthesisExample or None")
        # Validate the new example before using it to constrain the next search.
        _validate_synthesis_example(counterexample)
        key = _input_key(counterexample.inputs)
        if key in seen_inputs:
            raise ValueError("verifier returned an input already present in the example set")
        seen_inputs.add(key)
        counterexamples.append(counterexample)
        current.append(counterexample)
        if round_index >= max_rounds:
            return CEGISResult(
                None, tuple(counterexamples), round_index + 1,
                explored_total, any_truncated, False,
                "maximum counterexample rounds reached",
            )

    raise AssertionError("unreachable CEGIS state")

def _is_hashable_scalar(value: object) -> bool:
    if value is None or isinstance(value, (str, int, bool)):
        return True
    return isinstance(value, float) and math.isfinite(value)

def _render(expression: Expression) -> str:
    if expression.op == "input": return "$" + str(expression.value)
    if expression.op == "const": return repr(expression.value)
    return expression.op + "(" + ",".join(_render(arg) for arg in expression.args) + ")"
