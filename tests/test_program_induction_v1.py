from wise_n.program_induction_v1 import Expression, SynthesisExample, synthesize


def test_synthesizes_identity_from_multiple_examples():
    examples = [SynthesisExample({"x": 2}, 2), SynthesisExample({"x": -4}, -4), SynthesisExample({"x": 11}, 11)]
    result = synthesize(examples, max_depth=2)
    assert result.found
    assert any(expr.op == "input" and expr.value == "x" for expr in result.solutions)


def test_synthesizes_increment_without_copying_outputs_as_constants():
    examples = [SynthesisExample({"x": 2}, 3), SynthesisExample({"x": 7}, 8), SynthesisExample({"x": -3}, -2)]
    result = synthesize(examples, max_depth=1)
    assert result.found
    assert any(expr.op == "add" for expr in result.solutions)
    assert all(expr.evaluate({"x": 20}) == 21 for expr in result.solutions)


def test_synthesizes_string_normalization():
    examples = [SynthesisExample({"word": "Pilot"}, "pilot"), SynthesisExample({"word": "WISE"}, "wise")]
    result = synthesize(examples, max_depth=1)
    assert result.found
    assert any(expr.op == "lower" for expr in result.solutions)


def test_search_is_deterministic_and_bounded():
    examples = [SynthesisExample({"x": 2}, 3), SynthesisExample({"x": 5}, 6)]
    first = synthesize(examples, max_depth=2, max_candidates=500)
    second = synthesize(examples, max_depth=2, max_candidates=500)
    assert first == second
    assert first.explored_candidates <= 500


def test_candidate_budget_reports_truncation():
    examples = [SynthesisExample({"x": 2}, 3)]
    result = synthesize(examples, max_depth=3, max_candidates=1)
    assert result.truncated
    assert result.explored_candidates == 1


def test_no_solution_is_reported_when_examples_conflict():
    examples = [SynthesisExample({"x": 2}, 3), SynthesisExample({"x": 2}, 4)]
    result = synthesize(examples, max_depth=2)
    assert not result.found


def test_expression_evaluator_has_no_dynamic_code_execution():
    expression = Expression("add", (Expression("input", value="x"), Expression("const", value=1)))
    assert expression.evaluate({"x": 8}) == 9



def test_output_types_are_not_collapsed_by_python_numeric_equality():
    examples = [
        SynthesisExample({"x": 1}, True),
        SynthesisExample({"x": 2}, False),
    ]
    result = synthesize(examples, max_depth=1)
    assert not result.found


def test_rejects_non_finite_values_and_non_integer_limits():
    import math
    import pytest
    with pytest.raises(TypeError, match="finite hashable scalars"):
        synthesize([SynthesisExample({"x": math.nan}, 1)])
    with pytest.raises(ValueError, match="limits must be integers"):
        synthesize([SynthesisExample({"x": 1}, 1)], max_depth=1.5)


def test_rejects_non_scalar_constants():
    import pytest
    with pytest.raises(TypeError, match="constants must be hashable scalar"):
        synthesize([SynthesisExample({"x": 1}, 2)], constants=([1],))
