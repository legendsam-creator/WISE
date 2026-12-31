import pytest

from wise_n.intelligence import WISEIntelligence
from wise_n.semantic_ir import SemanticFrame
from wise_n.unified import UnsupportedTaskError, WorldTaskExecutor
from wise_n.wisdom import (
    Alternative,
    Criterion,
    DecisionProblem,
    Evidence,
    JudgmentEngine,
    JudgmentProfile,
    JudgmentError,
    Scenario,
)


def _stable_problem(evidence_reliability=0.95):
    criteria = (
        Criterion("cost", 0.4, 0, 100, preference="lower"),
        Criterion("benefit", 0.6, 0, 100, preference="higher"),
    )
    scenarios = (
        Scenario("normal", 0.7),
        Scenario("stress", 0.3),
    )
    alternatives = (
        Alternative(
            "option_a",
            {
                "normal": {"cost": 40, "benefit": 85},
                "stress": {"cost": 60, "benefit": 60},
            },
            reversibility=0.8,
        ),
        Alternative(
            "option_b",
            {
                "normal": {"cost": 60, "benefit": 75},
                "stress": {"cost": 65, "benefit": 70},
            },
            reversibility=0.5,
        ),
    )
    evidence = (
        Evidence("independent_review", "Option A has verified performance evidence.", evidence_reliability, ("option_a",)),
        Evidence("cost_records", "Option B cost estimates are independently checked.", 0.9, ("option_b",)),
    )
    return DecisionProblem("Choose a project option", criteria, scenarios, alternatives, evidence)


def test_judgment_engine_returns_a_provisional_recommendation_with_evidence():
    report = JudgmentEngine().assess(_stable_problem())
    assert report.status == "provisional_recommendation"
    assert report.recommended_alternative == "option_a"
    assert all(item.feasible for item in report.ranked)
    assert report.ranked[0].name == "option_a"
    assert report.ranked[0].pareto_optimal
    assert len(report.sensitivity_winners) == 5
    assert set(report.sensitivity_winners) == {"option_a"}


def test_frame_round_trip_preserves_decision_data():
    frame = _stable_problem().to_frame()
    restored = SemanticFrame.from_dict(frame.to_dict())
    report = JudgmentEngine().assess_frame(restored)
    assert report.recommended_alternative == "option_a"
    assert not restored.executable


def test_decision_analysis_cannot_be_sent_to_world_executor():
    frame = _stable_problem().to_frame()
    with pytest.raises(UnsupportedTaskError):
        WorldTaskExecutor().execute(frame, object())


def test_low_evidence_causes_abstention_not_a_recommendation():
    report = JudgmentEngine().assess(_stable_problem(evidence_reliability=0.2))
    assert report.status == "needs_more_information"
    assert report.recommended_alternative is None
    assert report.additional_information


def test_risk_sensitivity_is_reported_instead_of_hidden():
    criteria = (Criterion("outcome", 1.0, 0, 100),)
    scenarios = (Scenario("good", 0.6), Scenario("bad", 0.4))
    alternatives = (
        Alternative("swingy", {"good": {"outcome": 100}, "bad": {"outcome": 0}}),
        Alternative("steady", {"good": {"outcome": 55}, "bad": {"outcome": 55}}),
    )
    evidence = (
        Evidence("source_a", "Evidence for swingy outcomes.", 1.0, ("swingy",)),
        Evidence("source_b", "Evidence for steady outcomes.", 1.0, ("steady",)),
    )
    problem = DecisionProblem("Risk preference test", criteria, scenarios, alternatives, evidence)
    report = JudgmentEngine().assess(problem)
    assert report.status == "risk_sensitive"
    assert report.recommended_alternative is None
    assert len(set(report.sensitivity_winners)) > 1


def test_hard_constraints_can_make_all_options_infeasible():
    criteria = (Criterion("safety", 1.0, 0, 100, required_threshold=0.8),)
    scenarios = (Scenario("normal", 1.0),)
    alternatives = (
        Alternative("a", {"normal": {"safety": 50}}),
        Alternative("b", {"normal": {"safety": 60}}),
    )
    evidence = (
        Evidence("review_a", "Review A", 0.9, ("a",)),
        Evidence("review_b", "Review B", 0.9, ("b",)),
    )
    report = JudgmentEngine().assess(
        DecisionProblem("Safety gate", criteria, scenarios, alternatives, evidence)
    )
    assert report.status == "no_feasible_option"
    assert report.recommended_alternative is None
    assert all(not item.feasible for item in report.ranked)


def test_near_equal_alternatives_are_not_forced_into_a_winner():
    criteria = (Criterion("quality", 1.0, 0, 100),)
    scenarios = (Scenario("normal", 1.0),)
    alternatives = (
        Alternative("a", {"normal": {"quality": 70}}),
        Alternative("b", {"normal": {"quality": 70}}),
    )
    evidence = (
        Evidence("review_a", "Review A", 0.95, ("a",)),
        Evidence("review_b", "Review B", 0.95, ("b",)),
    )
    report = JudgmentEngine().assess(
        DecisionProblem("Tie test", criteria, scenarios, alternatives, evidence)
    )
    assert report.status == "no_clear_winner"
    assert report.recommended_alternative is None


def test_lower_is_better_criterion_is_normalised_in_the_correct_direction():
    criterion = Criterion("cost", 1.0, 0, 100, preference="lower")
    assert criterion.utility(20) == pytest.approx(0.8)
    assert criterion.utility(80) == pytest.approx(0.2)


def test_decision_scenarios_must_sum_to_one():
    criteria = (Criterion("value", 1.0, 0, 10),)
    scenarios = (Scenario("s1", 0.4), Scenario("s2", 0.4))
    alternatives = (
        Alternative("a", {"s1": {"value": 2}, "s2": {"value": 3}}),
        Alternative("b", {"s1": {"value": 5}, "s2": {"value": 6}}),
    )
    with pytest.raises(JudgmentError):
        DecisionProblem("Invalid probabilities", criteria, scenarios, alternatives)


def test_reasoning_suite_exposes_decision_analysis():
    report = WISEIntelligence().assess_decision(_stable_problem())
    assert report.status == "provisional_recommendation"
