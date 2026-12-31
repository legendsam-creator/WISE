from fractions import Fraction

import pytest

from wise_n.intelligence import WISEIntelligence
from wise_n.mathematics import (
    MathProblem,
    MathReasoner,
    MathReasoningError,
    binomial_probability,
)
from wise_n.semantic_ir import SemanticFrame
from wise_n.unified import UnsupportedTaskError, WorldTaskExecutor


def test_exact_rational_evaluation_and_frame_round_trip():
    problem = MathProblem("evaluate", "(1/3 + 1/6) * 2")
    frame = problem.to_frame()
    assert frame.to_dict()["task"]["schema"] == "WISE.MathProblem.v1"
    result = MathReasoner().solve_frame(SemanticFrame.from_dict(frame.to_dict()))
    assert result.result == "1"
    assert result.verified


def test_decimal_and_fraction_bindings_are_exact():
    result = MathReasoner().solve(
        MathProblem("evaluate", "x / 3 + 0.1", bindings={"x": "3/2"})
    )
    assert result.result == "3/5"
    assert result.verified


def test_simplify_collects_like_terms_exactly():
    result = MathReasoner().solve(MathProblem("simplify", "2*x + 3*x - 4"))
    assert result.result == "5*x - 4"
    assert result.verified


def test_linear_equation_solution_is_substituted_back():
    result = MathReasoner().solve(
        MathProblem("solve_linear", "2*x + 3 = 11", variable="x")
    )
    assert result.result == "x = 4"
    assert result.verified
    assert result.verification_method == "exact_substitution"


def test_linear_equation_can_have_rational_solution():
    result = MathReasoner().solve(
        MathProblem("solve_linear", "x/2 = 3/4", variable="x")
    )
    assert result.result == "x = 3/2"
    assert result.verified


def test_linear_identity_and_contradiction_are_distinguished():
    solver = MathReasoner()
    identity = solver.solve(MathProblem("solve_linear", "0*x = 0", variable="x"))
    contradiction = solver.solve(MathProblem("solve_linear", "0*x = 5", variable="x"))
    assert identity.result == "all values satisfy the equation"
    assert contradiction.result == "no solution"
    assert identity.verified and contradiction.verified


def test_quadratic_rational_roots_are_verified():
    result = MathReasoner().solve(
        MathProblem("solve_quadratic", "x^2 - 5*x + 6 = 0", variable="x")
    )
    assert result.result == "x = 2; x = 3"
    assert result.verified


def test_quadratic_irrational_roots_remain_exact_symbolic_roots():
    result = MathReasoner().solve(
        MathProblem("solve_quadratic", "x^2 - 2 = 0", variable="x")
    )
    assert "sqrt(8)" in result.result
    assert " or " in result.result
    assert result.verified
    assert result.verification_method == "quadratic_formula_identity"


def test_quadratic_complex_roots_are_preserved():
    result = MathReasoner().solve(
        MathProblem("solve_quadratic", "x^2 + 1 = 0", variable="x")
    )
    assert "i*sqrt(4)" in result.result
    assert result.verified


def test_polynomial_differentiation_uses_second_expression_path():
    result = MathReasoner().solve(
        MathProblem("differentiate", "3*x^3 + 2*x^2 - 7*x + 5", variable="x")
    )
    assert result.result == "9*x^2 + 4*x - 7"
    assert result.verified
    assert result.verification_method == "independent_symbolic_derivative"


def test_polynomial_integration_is_checked_by_differentiation():
    result = MathReasoner().solve(
        MathProblem("integrate", "6*x^2 + 4*x + 2", variable="x")
    )
    assert result.result == "2*x^3 + 2*x^2 + 2*x + C"
    assert result.verified


def test_binomial_probability_returns_exact_fraction():
    assert binomial_probability(4, 2, Fraction(1, 2)) == Fraction(3, 8)


def test_math_frame_is_not_a_world_action():
    frame = MathProblem("evaluate", "4*7").to_frame()
    assert not frame.executable
    with pytest.raises(UnsupportedTaskError):
        WorldTaskExecutor().execute(frame, object())


def test_math_entry_point_is_available_from_reasoning_suite():
    suite = WISEIntelligence()
    result = suite.solve_math(MathProblem("evaluate", "6*7"))
    assert result.result == "42"
    assert result.verified


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os').system('echo unsafe')",
        "x**100",
        "1/0",
        "x // 2",
    ],
)
def test_unsupported_or_unsafe_expressions_are_rejected(expression):
    with pytest.raises(MathReasoningError):
        MathReasoner().solve(MathProblem("evaluate", expression, bindings={"x": "2"}))


def test_polynomial_simplification_rejects_variable_denominator():
    with pytest.raises(MathReasoningError):
        MathReasoner().solve(MathProblem("simplify", "1/x"))
