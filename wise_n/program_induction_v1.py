"""Bounded enumerative program-synthesis baseline for WISE.

The synthesizer searches a deliberately small expression DSL. It never
evaluates generated Python, imports generated modules, or executes arbitrary
source. A discovered expression is a hypothesis, not a trusted procedure.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
from typing import Mapping, Sequence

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

    @property
    def depth(self) -> int:
        return 0 if not self.args else 1 + max(arg.depth for arg in self.args)

    @property
    def size(self) -> int:
        return 1 + sum(arg.size for arg in self.args)

    def evaluate(self, inputs: Mapping[str, Scalar]) -> Scalar:
        if self.op == "input":
            name = str(self.value)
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

def _is_hashable_scalar(value: object) -> bool:
    if value is None or isinstance(value, (str, int, bool)):
        return True
    return isinstance(value, float) and math.isfinite(value)

def _render(expression: Expression) -> str:
    if expression.op == "input": return "$" + str(expression.value)
    if expression.op == "const": return repr(expression.value)
    return expression.op + "(" + ",".join(_render(arg) for arg in expression.args) + ")"
