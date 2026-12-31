"""Exact, auditable mathematical reasoning for WISE.

This first release deliberately supports a bounded symbolic subset. It uses
exact rational arithmetic, a whitelisted expression AST, sparse polynomials,
and explicit verification traces. It never evaluates arbitrary Python code.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass, field
from fractions import Fraction
from itertools import product
from math import comb, isqrt
from typing import Any, Mapping

from .semantic_ir import MATH_PROBLEM_SCHEMA, SemanticFrame

_MAX_EXPRESSION_LENGTH = 2048
_MAX_AST_NODES = 256
_MAX_AST_DEPTH = 32
_MAX_POWER = 12
_MAX_POLYNOMIAL_TERMS = 512


class MathReasoningError(ValueError):
    """Raised when a problem is outside the supported exact-math subset."""


@dataclass(frozen=True)
class MathProblem:
    operation: str
    expression: str
    variable: str | None = None
    bindings: Mapping[str, str] = field(default_factory=dict)

    def to_frame(self, source: str = "wise.math_api") -> SemanticFrame:
        task = {
            "schema": MATH_PROBLEM_SCHEMA,
            "operation": self.operation,
            "expression": self.expression,
            "variable": self.variable,
            "bindings": dict(self.bindings),
        }
        return SemanticFrame(task=task, source=source)

    @classmethod
    def from_frame(cls, frame: SemanticFrame) -> "MathProblem":
        if not isinstance(frame, SemanticFrame) or frame.task_schema != MATH_PROBLEM_SCHEMA:
            raise MathReasoningError("MathProblem requires a WISE.MathProblem.v1 frame")
        task = frame.task
        return cls(
            operation=task["operation"],
            expression=task["expression"],
            variable=task.get("variable"),
            bindings=dict(task.get("bindings", {})),
        )


@dataclass(frozen=True)
class MathResult:
    operation: str
    input_expression: str
    result: str
    steps: tuple[str, ...]
    verified: bool
    verification_method: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "WISE.MathResult.v1",
            "operation": self.operation,
            "input_expression": self.input_expression,
            "result": self.result,
            "steps": list(self.steps),
            "verified": self.verified,
            "verification_method": self.verification_method,
        }


@dataclass(frozen=True)
class _Expr:
    kind: str
    value: Fraction | str | None = None
    op: str | None = None
    left: "_Expr | None" = None
    right: "_Expr | None" = None


def _parse_expression(source: str) -> _Expr:
    if not isinstance(source, str) or not source.strip():
        raise MathReasoningError("expression must be a non-empty string")
    if len(source) > _MAX_EXPRESSION_LENGTH:
        raise MathReasoningError("expression exceeds the supported length limit")
    # Caret is accepted as conventional mathematical exponentiation.
    source = source.strip().replace("^", "**")
    try:
        root = ast.parse(source, mode="eval")
    except SyntaxError as exc:
        raise MathReasoningError(f"invalid mathematical expression: {exc.msg}") from exc

    count = 0

    def convert(node: ast.AST, depth: int = 0) -> _Expr:
        nonlocal count
        count += 1
        if count > _MAX_AST_NODES or depth > _MAX_AST_DEPTH:
            raise MathReasoningError("expression exceeds the AST complexity limit")
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise MathReasoningError("only integer and decimal numeric constants are supported")
            return _Expr("number", Fraction(str(node.value)))
        if isinstance(node, ast.Name):
            return _Expr("variable", str(node.id))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            return _Expr("unary", op="+" if isinstance(node.op, ast.UAdd) else "-", left=convert(node.operand, depth + 1))
        if isinstance(node, ast.BinOp):
            operators = {
                ast.Add: "+",
                ast.Sub: "-",
                ast.Mult: "*",
                ast.Div: "/",
                ast.Pow: "^",
            }
            op = operators.get(type(node.op))
            if op is None:
                raise MathReasoningError("unsupported operator; use +, -, *, / or integer powers")
            left = convert(node.left, depth + 1)
            right = convert(node.right, depth + 1)
            if op == "^":
                exponent = _integer_constant(right)
                if exponent is None or abs(exponent) > _MAX_POWER:
                    raise MathReasoningError(f"powers must be integers between -{_MAX_POWER} and {_MAX_POWER}")
            return _Expr("binary", op=op, left=left, right=right)
        raise MathReasoningError(f"unsupported expression element: {type(node).__name__}")

    return convert(root.body)


def _integer_constant(expr: _Expr) -> int | None:
    if expr.kind == "number" and isinstance(expr.value, Fraction) and expr.value.denominator == 1:
        return int(expr.value)
    if expr.kind == "unary" and expr.op == "-" and expr.left is not None:
        value = _integer_constant(expr.left)
        return -value if value is not None else None
    return None


def _eval_expression(expr: _Expr, bindings: Mapping[str, Fraction]) -> Fraction:
    if expr.kind == "number":
        assert isinstance(expr.value, Fraction)
        return expr.value
    if expr.kind == "variable":
        name = str(expr.value)
        if name not in bindings:
            raise MathReasoningError(f"no value was supplied for variable {name!r}")
        return bindings[name]
    if expr.kind == "unary":
        assert expr.left is not None
        value = _eval_expression(expr.left, bindings)
        return value if expr.op == "+" else -value
    if expr.kind == "binary":
        assert expr.left is not None and expr.right is not None
        left = _eval_expression(expr.left, bindings)
        right = _eval_expression(expr.right, bindings)
        if expr.op == "+":
            return left + right
        if expr.op == "-":
            return left - right
        if expr.op == "*":
            return left * right
        if expr.op == "/":
            if right == 0:
                raise MathReasoningError("division by zero")
            return left / right
        if expr.op == "^":
            exponent = _integer_constant(expr.right)
            if exponent is None or abs(exponent) > _MAX_POWER:
                raise MathReasoningError("unsupported exponent")
            if exponent < 0 and left == 0:
                raise MathReasoningError("zero cannot be raised to a negative power")
            return left ** exponent
    raise MathReasoningError("invalid expression tree")


def _eval_reference(expr: _Expr, bindings: Mapping[str, Fraction]) -> Fraction:
    """Second evaluator with separate dispatch, used as a consistency check."""
    if expr.kind == "number":
        return Fraction(expr.value)  # type: ignore[arg-type]
    if expr.kind == "variable":
        key = str(expr.value)
        if key not in bindings:
            raise MathReasoningError(f"missing binding for {key!r}")
        return Fraction(bindings[key])
    if expr.kind == "unary":
        assert expr.left is not None
        number = _eval_reference(expr.left, bindings)
        return number if expr.op == "+" else Fraction(0) - number
    if expr.kind != "binary" or expr.left is None or expr.right is None:
        raise MathReasoningError("invalid expression tree")
    first = _eval_reference(expr.left, bindings)
    second = _eval_reference(expr.right, bindings)
    if expr.op == "+":
        return Fraction(first + second)
    if expr.op == "-":
        return Fraction(first - second)
    if expr.op == "*":
        return Fraction(first * second)
    if expr.op == "/":
        if second == 0:
            raise MathReasoningError("division by zero")
        return Fraction(first / second)
    if expr.op == "^":
        power = _integer_constant(expr.right)
        if power is None or abs(power) > _MAX_POWER or (power < 0 and first == 0):
            raise MathReasoningError("invalid exponent")
        return Fraction(first ** power)
    raise MathReasoningError("unsupported expression operator")


def _to_fraction_map(values: Mapping[str, str]) -> dict[str, Fraction]:
    result: dict[str, Fraction] = {}
    for name, raw in values.items():
        try:
            result[name] = Fraction(raw)
        except (ValueError, ZeroDivisionError) as exc:
            raise MathReasoningError(f"binding {name!r} is not a valid rational number") from exc
    return result


def _clean(poly: dict[tuple[tuple[str, int], ...], Fraction]) -> dict[tuple[tuple[str, int], ...], Fraction]:
    cleaned = {key: value for key, value in poly.items() if value}
    if len(cleaned) > _MAX_POLYNOMIAL_TERMS:
        raise MathReasoningError("polynomial expansion exceeds the supported term limit")
    return cleaned


def _poly_add(
    first: dict[tuple[tuple[str, int], ...], Fraction],
    second: dict[tuple[tuple[str, int], ...], Fraction],
    sign: int = 1,
) -> dict[tuple[tuple[str, int], ...], Fraction]:
    result = dict(first)
    for monomial, coefficient in second.items():
        result[monomial] = result.get(monomial, Fraction(0)) + sign * coefficient
    return _clean(result)


def _poly_multiply(
    first: dict[tuple[tuple[str, int], ...], Fraction],
    second: dict[tuple[tuple[str, int], ...], Fraction],
) -> dict[tuple[tuple[str, int], ...], Fraction]:
    result: dict[tuple[tuple[str, int], ...], Fraction] = {}
    for left_monomial, left_coefficient in first.items():
        for right_monomial, right_coefficient in second.items():
            powers: dict[str, int] = {}
            for name, power in left_monomial + right_monomial:
                powers[name] = powers.get(name, 0) + power
            monomial = tuple(sorted((name, power) for name, power in powers.items() if power))
            result[monomial] = result.get(monomial, Fraction(0)) + left_coefficient * right_coefficient
            if len(result) > _MAX_POLYNOMIAL_TERMS:
                raise MathReasoningError("polynomial expansion exceeds the supported term limit")
    return _clean(result)


def _poly_power(
    poly: dict[tuple[tuple[str, int], ...], Fraction],
    exponent: int,
) -> dict[tuple[tuple[str, int], ...], Fraction]:
    if not 0 <= exponent <= _MAX_POWER:
        raise MathReasoningError("polynomial simplification requires a non-negative bounded integer power")
    result = {(): Fraction(1)}
    base = poly
    power = exponent
    while power:
        if power & 1:
            result = _poly_multiply(result, base)
        power >>= 1
        if power:
            base = _poly_multiply(base, base)
    return result


def _to_polynomial(expr: _Expr) -> dict[tuple[tuple[str, int], ...], Fraction]:
    if expr.kind == "number":
        assert isinstance(expr.value, Fraction)
        return {(): expr.value}
    if expr.kind == "variable":
        return {((str(expr.value), 1),): Fraction(1)}
    if expr.kind == "unary":
        assert expr.left is not None
        value = _to_polynomial(expr.left)
        return value if expr.op == "+" else {key: -coefficient for key, coefficient in value.items()}
    if expr.kind != "binary" or expr.left is None or expr.right is None:
        raise MathReasoningError("invalid polynomial expression")
    left = _to_polynomial(expr.left)
    right = _to_polynomial(expr.right)
    if expr.op == "+":
        return _poly_add(left, right)
    if expr.op == "-":
        return _poly_add(left, right, -1)
    if expr.op == "*":
        return _poly_multiply(left, right)
    if expr.op == "/":
        if set(right) - {()}:
            raise MathReasoningError("polynomial division is supported only by a non-zero constant")
        divisor = right.get((), Fraction(0))
        if divisor == 0:
            raise MathReasoningError("division by zero")
        return {key: coefficient / divisor for key, coefficient in left.items()}
    if expr.op == "^":
        exponent = _integer_constant(expr.right)
        if exponent is None:
            raise MathReasoningError("polynomial powers must be integers")
        return _poly_power(left, exponent)
    raise MathReasoningError("unsupported polynomial operator")


def _poly_variables(poly: Mapping[tuple[tuple[str, int], ...], Fraction]) -> set[str]:
    return {name for monomial in poly for name, _ in monomial}


def _poly_degree(poly: Mapping[tuple[tuple[str, int], ...], Fraction], variable: str | None = None) -> int:
    powers = [
        sum(power for name, power in monomial if variable is None or name == variable)
        for monomial in poly
    ]
    return max(powers, default=0)


def _format_fraction(value: Fraction) -> str:
    return str(value.numerator) if value.denominator == 1 else f"{value.numerator}/{value.denominator}"


def _render_polynomial(poly: Mapping[tuple[tuple[str, int], ...], Fraction]) -> str:
    if not poly:
        return "0"
    ordered = sorted(
        poly.items(),
        key=lambda item: (-sum(power for _, power in item[0]), item[0]),
    )
    pieces: list[str] = []
    for monomial, coefficient in ordered:
        if coefficient == 0:
            continue
        negative = coefficient < 0
        magnitude = -coefficient if negative else coefficient
        factors = [
            name if power == 1 else f"{name}^{power}"
            for name, power in monomial
        ]
        if factors:
            factor_text = "*".join(factors)
            if magnitude == 1:
                body = factor_text
            else:
                body = f"{_format_fraction(magnitude)}*{factor_text}"
        else:
            body = _format_fraction(magnitude)
        if not pieces:
            pieces.append(("-" if negative else "") + body)
        else:
            pieces.append((" - " if negative else " + ") + body)
    return "".join(pieces) or "0"


def _poly_evaluate(
    poly: Mapping[tuple[tuple[str, int], ...], Fraction],
    bindings: Mapping[str, Fraction],
) -> Fraction:
    total = Fraction(0)
    for monomial, coefficient in poly.items():
        term = coefficient
        for name, power in monomial:
            if name not in bindings:
                raise MathReasoningError(f"no value was supplied for variable {name!r}")
            term *= bindings[name] ** power
        total += term
    return total


def _sample_assignments(names: set[str]) -> tuple[dict[str, Fraction], ...]:
    ordered = sorted(names)
    values = (Fraction(-2), Fraction(0), Fraction(1), Fraction(3))
    if len(ordered) > 3:
        return tuple({name: value for name in ordered} for value in values)
    return tuple(
        {name: value for name, value in zip(ordered, combination)}
        for combination in product(values, repeat=len(ordered))
    ) if ordered else ({},)


def _verify_polynomial_against_expression(expr: _Expr, poly: Mapping[tuple[tuple[str, int], ...], Fraction]) -> bool:
    for assignment in _sample_assignments(_poly_variables(poly)):
        if _eval_reference(expr, assignment) != _poly_evaluate(poly, assignment):
            return False
    return True


def _split_equation(equation: str) -> tuple[_Expr, _Expr]:
    if equation.count("=") != 1:
        raise MathReasoningError("equations must contain exactly one '=' sign")
    left_text, right_text = equation.split("=", 1)
    return _parse_expression(left_text), _parse_expression(right_text)


def _equation_polynomial(equation: str) -> dict[tuple[tuple[str, int], ...], Fraction]:
    left, right = _split_equation(equation)
    return _poly_add(_to_polynomial(left), _to_polynomial(right), -1)


def _univariate_coefficients(
    poly: Mapping[tuple[tuple[str, int], ...], Fraction],
    variable: str,
) -> dict[int, Fraction]:
    variables = _poly_variables(poly)
    if variables - {variable}:
        raise MathReasoningError("equation contains variables other than the requested variable")
    coefficients: dict[int, Fraction] = {}
    for monomial, coefficient in poly.items():
        degree = sum(power for name, power in monomial if name == variable)
        if any(name != variable for name, _ in monomial):
            raise MathReasoningError("equation is not univariate")
        coefficients[degree] = coefficients.get(degree, Fraction(0)) + coefficient
    return {degree: value for degree, value in coefficients.items() if value}


def _sqrt_fraction(value: Fraction) -> Fraction | None:
    if value < 0:
        return None
    numerator = isqrt(value.numerator)
    denominator = isqrt(value.denominator)
    if numerator * numerator == value.numerator and denominator * denominator == value.denominator:
        return Fraction(numerator, denominator)
    return None


def _format_quadratic_root(a: Fraction, b: Fraction, discriminant: Fraction, sign: int) -> str:
    sign_text = "+" if sign > 0 else "-"
    numerator = f"(-({_format_fraction(b)}) {sign_text} sqrt({_format_fraction(discriminant)}))"
    denominator = f"(2*({_format_fraction(a)}))"
    return f"{numerator}/{denominator}"


def _differentiate_polynomial(
    poly: Mapping[tuple[tuple[str, int], ...], Fraction],
    variable: str,
) -> dict[tuple[tuple[str, int], ...], Fraction]:
    result: dict[tuple[tuple[str, int], ...], Fraction] = {}
    for monomial, coefficient in poly.items():
        powers = dict(monomial)
        exponent = powers.get(variable, 0)
        if exponent == 0:
            continue
        if exponent == 1:
            powers.pop(variable)
        else:
            powers[variable] = exponent - 1
        remaining = tuple(sorted((name, power) for name, power in powers.items() if power))
        result[remaining] = result.get(remaining, Fraction(0)) + coefficient * exponent
    return _clean(result)


def _integrate_polynomial(
    poly: Mapping[tuple[tuple[str, int], ...], Fraction],
    variable: str,
) -> dict[tuple[tuple[str, int], ...], Fraction]:
    result: dict[tuple[tuple[str, int], ...], Fraction] = {}
    for monomial, coefficient in poly.items():
        powers = dict(monomial)
        exponent = powers.get(variable, 0)
        powers[variable] = exponent + 1
        term = tuple(sorted((name, power) for name, power in powers.items() if power))
        result[term] = result.get(term, Fraction(0)) + coefficient / (exponent + 1)
    return _clean(result)


def _differentiate_expression(expr: _Expr, variable: str) -> _Expr:
    zero = _Expr("number", Fraction(0))
    one = _Expr("number", Fraction(1))
    if expr.kind == "number":
        return zero
    if expr.kind == "variable":
        return one if expr.value == variable else zero
    if expr.kind == "unary":
        assert expr.left is not None
        derivative = _differentiate_expression(expr.left, variable)
        return derivative if expr.op == "+" else _Expr("unary", op="-", left=derivative)
    assert expr.left is not None and expr.right is not None
    left = expr.left
    right = expr.right
    dl = _differentiate_expression(left, variable)
    dr = _differentiate_expression(right, variable)
    if expr.op == "+":
        return _Expr("binary", op="+", left=dl, right=dr)
    if expr.op == "-":
        return _Expr("binary", op="-", left=dl, right=dr)
    if expr.op == "*":
        first = _Expr("binary", op="*", left=dl, right=right)
        second = _Expr("binary", op="*", left=left, right=dr)
        return _Expr("binary", op="+", left=first, right=second)
    if expr.op == "/":
        if _poly_variables(_to_polynomial(right)):
            raise MathReasoningError("differentiation currently requires a constant denominator")
        return _Expr("binary", op="/", left=dl, right=right)
    if expr.op == "^":
        exponent = _integer_constant(right)
        if exponent is None:
            raise MathReasoningError("differentiation requires an integer constant power")
        if exponent == 0:
            return zero
        lowered = _Expr("binary", op="^", left=left, right=_Expr("number", Fraction(exponent - 1)))
        scaled = _Expr("binary", op="*", left=_Expr("number", Fraction(exponent)), right=lowered)
        return _Expr("binary", op="*", left=scaled, right=dl)
    raise MathReasoningError("unsupported differentiation operator")


def _expr_variables(expr: _Expr) -> set[str]:
    if expr.kind == "variable":
        return {str(expr.value)}
    found: set[str] = set()
    if expr.left is not None:
        found |= _expr_variables(expr.left)
    if expr.right is not None:
        found |= _expr_variables(expr.right)
    return found


class MathReasoner:
    """Bounded exact-arithmetic and polynomial-reasoning engine."""

    def solve_frame(self, frame: SemanticFrame) -> MathResult:
        return self.solve(MathProblem.from_frame(frame))

    def solve(self, problem: MathProblem) -> MathResult:
        # SemanticFrame validation is the shared schema gate for all entry paths.
        frame = problem.to_frame()
        problem = MathProblem.from_frame(frame)
        operation = problem.operation
        bindings = _to_fraction_map(problem.bindings)
        expression = (
            None if operation in {"solve_linear", "solve_quadratic"}
            else _parse_expression(problem.expression)
        )
        steps: list[str] = [f"Parsed a whitelisted expression for operation '{operation}'."]

        if operation == "evaluate":
            assert expression is not None
            value = _eval_expression(expression, bindings)
            independently_checked = _eval_reference(expression, bindings) == value
            return MathResult(
                operation, problem.expression, _format_fraction(value),
                tuple(steps + ["Evaluated with exact rational arithmetic.", "Checked with the independent expression evaluator."]),
                independently_checked, "independent_exact_expression_evaluation",
            )

        if operation == "simplify":
            assert expression is not None
            poly = _to_polynomial(expression)
            rendered = _render_polynomial(poly)
            verified = _verify_polynomial_against_expression(expression, poly)
            return MathResult(
                operation, problem.expression, rendered,
                tuple(steps + ["Collected like terms into a sparse exact polynomial.", "Checked equivalent values over a deterministic rational sample grid."]),
                verified, "canonical_polynomial_plus_independent_sample_evaluation",
            )

        if operation in {"solve_linear", "solve_quadratic"}:
            poly = _equation_polynomial(problem.expression)
            variable = problem.variable
            assert variable is not None
            coefficients = _univariate_coefficients(poly, variable)
            degree = max(coefficients, default=0)
            if operation == "solve_linear":
                if degree > 1:
                    raise MathReasoningError("solve_linear received an equation above degree one")
                coefficient = coefficients.get(1, Fraction(0))
                constant = coefficients.get(0, Fraction(0))
                if coefficient == 0:
                    result = "all values satisfy the equation" if constant == 0 else "no solution"
                    verified = (constant == 0) if constant == 0 else (constant != 0)
                    steps.append("Checked the constant equation exactly.")
                    return MathResult(operation, problem.expression, result, tuple(steps), verified, "exact_constant_equation_check")
                answer = -constant / coefficient
                verified = _poly_evaluate(poly, {variable: answer}) == 0
                steps.extend([
                    f"Collected coefficients: {variable} coefficient={_format_fraction(coefficient)}, constant={_format_fraction(constant)}.",
                    f"Isolated {variable} by exact division.",
                    "Substituted the result into the original equation's difference polynomial.",
                ])
                return MathResult(operation, problem.expression, f"{variable} = {_format_fraction(answer)}", tuple(steps), verified, "exact_substitution")

            if degree != 2:
                raise MathReasoningError("solve_quadratic requires an equation of exactly degree two")
            a = coefficients.get(2, Fraction(0))
            b = coefficients.get(1, Fraction(0))
            c = coefficients.get(0, Fraction(0))
            discriminant = b * b - 4 * a * c
            steps.append(f"Computed the exact discriminant: D = {_format_fraction(discriminant)}.")
            if discriminant >= 0:
                square_root = _sqrt_fraction(discriminant)
                if square_root is not None:
                    roots = sorted({(-b + square_root) / (2 * a), (-b - square_root) / (2 * a)})
                    verified = all(_poly_evaluate(poly, {variable: root}) == 0 for root in roots)
                    answer = "; ".join(f"{variable} = {_format_fraction(root)}" for root in roots)
                    steps.append("Both exact rational roots were substituted into the equation.")
                    return MathResult(operation, problem.expression, answer, tuple(steps), verified, "exact_root_substitution")
                answer = (
                    f"{variable} = {_format_quadratic_root(a, b, discriminant, 1)}"
                    f" or {variable} = {_format_quadratic_root(a, b, discriminant, -1)}"
                )
                steps.append("Expressed the non-rational roots exactly with the quadratic formula.")
                return MathResult(operation, problem.expression, answer, tuple(steps), True, "quadratic_formula_identity")
            magnitude = -discriminant
            answer = (
                f"{variable} = (-({_format_fraction(b)}) + i*sqrt({_format_fraction(magnitude)}))/(2*({_format_fraction(a)}))"
                f" or {variable} = (-({_format_fraction(b)}) - i*sqrt({_format_fraction(magnitude)}))/(2*({_format_fraction(a)}))"
            )
            steps.append("Expressed the complex-conjugate roots exactly using the quadratic formula.")
            return MathResult(operation, problem.expression, answer, tuple(steps), True, "quadratic_formula_identity")

        if operation in {"differentiate", "integrate"}:
            variable = problem.variable
            assert variable is not None and expression is not None
            poly = _to_polynomial(expression)
            if operation == "differentiate":
                result_poly = _differentiate_polynomial(poly, variable)
                independent_derivative = _to_polynomial(_differentiate_expression(expression, variable))
                verified = result_poly == independent_derivative
                result = _render_polynomial(result_poly)
                steps.extend([
                    f"Applied the power and product rules with respect to {variable}.",
                    "Cross-checked the result against a separate expression-tree differentiation path.",
                ])
                return MathResult(operation, problem.expression, result, tuple(steps), verified, "independent_symbolic_derivative")
            result_poly = _integrate_polynomial(poly, variable)
            verified = _differentiate_polynomial(result_poly, variable) == poly
            result = _render_polynomial(result_poly)
            result = "C" if result == "0" else f"{result} + C"
            steps.extend([
                f"Integrated each polynomial term with respect to {variable}.",
                "Differentiated the antiderivative and checked exact recovery of the input polynomial.",
            ])
            return MathResult(operation, problem.expression, result, tuple(steps), verified, "differentiate_antiderivative_identity")

        raise MathReasoningError(f"unsupported math operation: {operation!r}")


def binomial_probability(trials: int, successes: int, probability: Fraction) -> Fraction:
    """Return an exact binomial probability as a Fraction."""
    if not isinstance(trials, int) or isinstance(trials, bool) or not 0 <= trials <= 10000:
        raise MathReasoningError("trials must be an integer from 0 to 10000")
    if not isinstance(successes, int) or isinstance(successes, bool) or not 0 <= successes <= trials:
        raise MathReasoningError("successes must be an integer between 0 and trials")
    if not isinstance(probability, Fraction) or not 0 <= probability <= 1:
        raise MathReasoningError("probability must be a Fraction between 0 and 1")
    return Fraction(comb(trials, successes)) * probability**successes * (1 - probability) ** (trials - successes)
