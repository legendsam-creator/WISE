"""Evidence-aware, risk-sensitive decision analysis for WISE.

This module operationalises parts of practical judgment. It does not encode a
universal moral system: users must supply the goals, criteria, bounds and
non-negotiable thresholds that define an acceptable decision.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite, sqrt
from typing import Any, Mapping

from .semantic_ir import DECISION_PROBLEM_SCHEMA, SemanticFrame


class JudgmentError(ValueError):
    """Raised when a decision model is incomplete or internally inconsistent."""


def _bounded_number(value: float, field_name: str, low: float = 0.0, high: float = 1.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(float(value)):
        raise JudgmentError(f"{field_name} must be a finite number")
    number = float(value)
    if number < low or number > high:
        raise JudgmentError(f"{field_name} must be between {low} and {high}")
    return number


@dataclass(frozen=True)
class Criterion:
    name: str
    weight: float
    minimum: float
    maximum: float
    preference: str = "higher"
    required_threshold: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise JudgmentError("criterion name cannot be empty")
        _bounded_number(self.weight, f"{self.name}.weight")
        if not isfinite(float(self.minimum)) or not isfinite(float(self.maximum)):
            raise JudgmentError(f"{self.name} bounds must be finite")
        if self.maximum <= self.minimum:
            raise JudgmentError(f"{self.name}.maximum must be greater than minimum")
        if self.preference not in {"higher", "lower"}:
            raise JudgmentError(f"{self.name}.preference must be higher or lower")
        if self.required_threshold is not None:
            _bounded_number(self.required_threshold, f"{self.name}.required_threshold")

    def utility(self, value: float) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(float(value)):
            raise JudgmentError(f"value for {self.name!r} must be finite")
        number = float(value)
        if not self.minimum <= number <= self.maximum:
            raise JudgmentError(f"value for {self.name!r} is outside the declared bounds")
        normalized = (number - self.minimum) / (self.maximum - self.minimum)
        return normalized if self.preference == "higher" else 1.0 - normalized

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "weight": float(self.weight),
            "minimum": float(self.minimum),
            "maximum": float(self.maximum),
            "preference": self.preference,
            "required_threshold": self.required_threshold,
        }


@dataclass(frozen=True)
class Scenario:
    name: str
    probability: float

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise JudgmentError("scenario name cannot be empty")
        _bounded_number(self.probability, f"{self.name}.probability", 0.0, 1.0)
        if self.probability == 0:
            raise JudgmentError("scenario probability must be greater than zero")

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "probability": float(self.probability)}


@dataclass(frozen=True)
class Evidence:
    source: str
    claim: str
    reliability: float
    alternatives: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.source, str) or not self.source.strip():
            raise JudgmentError("evidence source cannot be empty")
        if not isinstance(self.claim, str) or not self.claim.strip():
            raise JudgmentError("evidence claim cannot be empty")
        _bounded_number(self.reliability, "evidence.reliability")
        if self.alternatives is not None:
            if not self.alternatives or any(not isinstance(item, str) or not item.strip() for item in self.alternatives):
                raise JudgmentError("evidence alternatives must contain non-empty names")

    def applies_to(self, alternative: str) -> bool:
        return self.alternatives is None or alternative in self.alternatives

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "claim": self.claim,
            "reliability": float(self.reliability),
            "alternatives": None if self.alternatives is None else list(self.alternatives),
        }


@dataclass(frozen=True)
class Alternative:
    name: str
    outcomes: Mapping[str, Mapping[str, float]]
    reversibility: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise JudgmentError("alternative name cannot be empty")
        _bounded_number(self.reversibility, f"{self.name}.reversibility")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "outcomes": {
                scenario: {criterion: float(value) for criterion, value in values.items()}
                for scenario, values in self.outcomes.items()
            },
            "reversibility": float(self.reversibility),
        }


@dataclass(frozen=True)
class DecisionProblem:
    title: str
    criteria: tuple[Criterion, ...]
    scenarios: tuple[Scenario, ...]
    alternatives: tuple[Alternative, ...]
    evidence: tuple[Evidence, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.title, str) or not self.title.strip():
            raise JudgmentError("decision title cannot be empty")
        if not self.criteria:
            raise JudgmentError("at least one criterion is required")
        if not self.scenarios:
            raise JudgmentError("at least one scenario is required")
        if len(self.alternatives) < 2:
            raise JudgmentError("at least two alternatives are required")
        criterion_names = [item.name for item in self.criteria]
        scenario_names = [item.name for item in self.scenarios]
        alternative_names = [item.name for item in self.alternatives]
        if len(set(criterion_names)) != len(criterion_names):
            raise JudgmentError("criterion names must be unique")
        if len(set(scenario_names)) != len(scenario_names):
            raise JudgmentError("scenario names must be unique")
        if len(set(alternative_names)) != len(alternative_names):
            raise JudgmentError("alternative names must be unique")
        if abs(sum(item.weight for item in self.criteria) - 1.0) > 1e-9:
            raise JudgmentError("criterion weights must sum to 1")
        if abs(sum(item.probability for item in self.scenarios) - 1.0) > 1e-9:
            raise JudgmentError("scenario probabilities must sum to 1")
        criterion_by_name = {item.name: item for item in self.criteria}
        expected_scenarios = set(scenario_names)
        expected_criteria = set(criterion_names)
        for alternative in self.alternatives:
            if set(alternative.outcomes) != expected_scenarios:
                raise JudgmentError(f"{alternative.name!r} must define each scenario exactly once")
            for scenario_name, values in alternative.outcomes.items():
                if set(values) != expected_criteria:
                    raise JudgmentError(
                        f"{alternative.name!r}/{scenario_name!r} must define each criterion exactly once"
                    )
                for criterion_name, value in values.items():
                    criterion_by_name[criterion_name].utility(value)
        known_alternatives = set(alternative_names)
        for evidence in self.evidence:
            if evidence.alternatives is not None and not set(evidence.alternatives).issubset(known_alternatives):
                raise JudgmentError("evidence references an unknown alternative")

    def to_frame(self, source: str = "wise.decision_api") -> SemanticFrame:
        task = {
            "schema": DECISION_PROBLEM_SCHEMA,
            "title": self.title,
            "criteria": [item.to_dict() for item in self.criteria],
            "scenarios": [item.to_dict() for item in self.scenarios],
            "alternatives": [item.to_dict() for item in self.alternatives],
            "evidence": [item.to_dict() for item in self.evidence],
        }
        return SemanticFrame(task=task, source=source)

    @classmethod
    def from_frame(cls, frame: SemanticFrame) -> "DecisionProblem":
        if not isinstance(frame, SemanticFrame) or frame.task_schema != DECISION_PROBLEM_SCHEMA:
            raise JudgmentError("decision analysis requires a WISE.DecisionProblem.v1 frame")
        task = frame.task
        criteria = tuple(Criterion(**item) for item in task["criteria"])
        scenarios = tuple(Scenario(**item) for item in task["scenarios"])
        alternatives = tuple(
            Alternative(
                name=item["name"],
                outcomes=item["outcomes"],
                reversibility=item.get("reversibility", 0.0),
            )
            for item in task["alternatives"]
        )
        evidence = tuple(
            Evidence(
                source=item["source"],
                claim=item["claim"],
                reliability=item["reliability"],
                alternatives=None if item.get("alternatives") is None else tuple(item["alternatives"]),
            )
            for item in task.get("evidence", [])
        )
        return cls(task["title"], criteria, scenarios, alternatives, evidence)


@dataclass(frozen=True)
class JudgmentProfile:
    risk_aversion: float = 0.5
    uncertainty_penalty: float = 0.2
    minimum_evidence_confidence: float = 0.6
    minimum_score_margin: float = 0.04
    reversibility_weight: float = 0.0

    def __post_init__(self) -> None:
        _bounded_number(self.risk_aversion, "risk_aversion")
        _bounded_number(self.uncertainty_penalty, "uncertainty_penalty")
        _bounded_number(self.minimum_evidence_confidence, "minimum_evidence_confidence")
        _bounded_number(self.minimum_score_margin, "minimum_score_margin")
        _bounded_number(self.reversibility_weight, "reversibility_weight")


@dataclass(frozen=True)
class AlternativeAssessment:
    name: str
    expected_utility: float
    worst_case_utility: float
    standard_deviation: float
    evidence_confidence: float
    reversibility: float
    risk_adjusted_score: float
    feasible: bool
    pareto_optimal: bool
    scenario_utilities: Mapping[str, float]
    criterion_expected_utility: Mapping[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "expected_utility": self.expected_utility,
            "worst_case_utility": self.worst_case_utility,
            "standard_deviation": self.standard_deviation,
            "evidence_confidence": self.evidence_confidence,
            "reversibility": self.reversibility,
            "risk_adjusted_score": self.risk_adjusted_score,
            "feasible": self.feasible,
            "pareto_optimal": self.pareto_optimal,
            "scenario_utilities": dict(self.scenario_utilities),
            "criterion_expected_utility": dict(self.criterion_expected_utility),
        }


@dataclass(frozen=True)
class JudgmentReport:
    status: str
    recommended_alternative: str | None
    ranked: tuple[AlternativeAssessment, ...]
    sensitivity_winners: tuple[str, ...]
    reasoning: tuple[str, ...]
    additional_information: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "WISE.JudgmentReport.v1",
            "status": self.status,
            "recommended_alternative": self.recommended_alternative,
            "ranked": [item.to_dict() for item in self.ranked],
            "sensitivity_winners": list(self.sensitivity_winners),
            "reasoning": list(self.reasoning),
            "additional_information": list(self.additional_information),
        }


class JudgmentEngine:
    """Transparent multi-criteria, scenario-aware decision analysis."""

    _SENSITIVITY_RISK_LEVELS = (0.0, 0.25, 0.5, 0.75, 1.0)

    def assess_frame(
        self,
        frame: SemanticFrame,
        profile: JudgmentProfile | None = None,
    ) -> JudgmentReport:
        return self.assess(DecisionProblem.from_frame(frame), profile)

    def _evidence_confidence(self, problem: DecisionProblem, alternative: str) -> float:
        relevant = [item.reliability for item in problem.evidence if item.applies_to(alternative)]
        # No evidence is not interpreted as evidence of safety or success.
        return sum(relevant) / len(relevant) if relevant else 0.0

    def _scenario_values(
        self,
        problem: DecisionProblem,
        alternative: Alternative,
    ) -> tuple[dict[str, float], dict[str, float], bool]:
        criterion_map = {item.name: item for item in problem.criteria}
        scenario_utilities: dict[str, float] = {}
        criterion_totals = {item.name: 0.0 for item in problem.criteria}
        feasible = True
        for scenario in problem.scenarios:
            raw_values = alternative.outcomes[scenario.name]
            utilities = {
                name: criterion_map[name].utility(raw_values[name])
                for name in criterion_map
            }
            for name, value in utilities.items():
                criterion_totals[name] += scenario.probability * value
                threshold = criterion_map[name].required_threshold
                if threshold is not None and value + 1e-12 < threshold:
                    feasible = False
            scenario_utilities[scenario.name] = sum(
                criterion_map[name].weight * value
                for name, value in utilities.items()
            )
        return scenario_utilities, criterion_totals, feasible

    @staticmethod
    def _risk_adjusted(
        expected: float,
        worst: float,
        evidence_confidence: float,
        reversibility: float,
        profile: JudgmentProfile,
        risk_aversion: float | None = None,
    ) -> float:
        risk = profile.risk_aversion if risk_aversion is None else risk_aversion
        downside_gap = max(0.0, expected - worst)
        return (
            expected
            - risk * downside_gap
            - profile.uncertainty_penalty * (1.0 - evidence_confidence)
            + profile.reversibility_weight * reversibility
        )

    def assess(
        self,
        problem: DecisionProblem,
        profile: JudgmentProfile | None = None,
    ) -> JudgmentReport:
        profile = profile or JudgmentProfile()
        # Route all external representations through the versioned schema gate.
        problem = DecisionProblem.from_frame(problem.to_frame())
        raw: dict[str, dict[str, Any]] = {}
        for alternative in problem.alternatives:
            scenario_utilities, criterion_means, feasible = self._scenario_values(problem, alternative)
            expected = sum(
                scenario.probability * scenario_utilities[scenario.name]
                for scenario in problem.scenarios
            )
            variance = sum(
                scenario.probability * (scenario_utilities[scenario.name] - expected) ** 2
                for scenario in problem.scenarios
            )
            worst = min(scenario_utilities.values())
            evidence_confidence = self._evidence_confidence(problem, alternative.name)
            score = self._risk_adjusted(
                expected, worst, evidence_confidence, alternative.reversibility, profile
            )
            raw[alternative.name] = {
                "scenario_utilities": scenario_utilities,
                "criterion_means": criterion_means,
                "feasible": feasible,
                "expected": expected,
                "variance": variance,
                "worst": worst,
                "evidence_confidence": evidence_confidence,
                "score": score,
                "reversibility": alternative.reversibility,
            }

        # Pareto comparison keeps trade-offs visible instead of hiding them in
        # a single weighted score.
        pareto: dict[str, bool] = {}
        for candidate in problem.alternatives:
            candidate_values = raw[candidate.name]["criterion_means"]
            dominated = False
            for challenger in problem.alternatives:
                if challenger.name == candidate.name:
                    continue
                challenger_values = raw[challenger.name]["criterion_means"]
                no_worse = all(
                    challenger_values[name] >= candidate_values[name] - 1e-12
                    for name in candidate_values
                )
                strictly_better = any(
                    challenger_values[name] > candidate_values[name] + 1e-12
                    for name in candidate_values
                )
                if no_worse and strictly_better:
                    dominated = True
                    break
            pareto[candidate.name] = not dominated

        assessments = [
            AlternativeAssessment(
                name=name,
                expected_utility=data["expected"],
                worst_case_utility=data["worst"],
                standard_deviation=sqrt(max(0.0, data["variance"])),
                evidence_confidence=data["evidence_confidence"],
                reversibility=data["reversibility"],
                risk_adjusted_score=data["score"],
                feasible=data["feasible"],
                pareto_optimal=pareto[name],
                scenario_utilities=dict(data["scenario_utilities"]),
                criterion_expected_utility=dict(data["criterion_means"]),
            )
            for name, data in raw.items()
        ]
        assessments.sort(key=lambda item: (-item.feasible, -item.risk_adjusted_score, item.name))
        feasible = [item for item in assessments if item.feasible]
        sensitivity_winners: list[str] = []
        for risk in self._SENSITIVITY_RISK_LEVELS:
            if not feasible:
                break
            winner = max(
                feasible,
                key=lambda item: (
                    self._risk_adjusted(
                        item.expected_utility,
                        item.worst_case_utility,
                        item.evidence_confidence,
                        item.reversibility,
                        profile,
                        risk_aversion=risk,
                    ),
                    item.name,
                ),
            )
            sensitivity_winners.append(winner.name)

        recommended: str | None = None
        additional: list[str] = []
        reasoning = [
            "Utilities are normalised using the declared criterion bounds and preferences.",
            "Expected utility uses the supplied scenario probabilities; those probabilities are assumptions, not discovered facts.",
            "Risk adjustment moves the expected score toward the worst-case scenario and penalises weak evidence.",
            "Pareto status shows whether another option is at least as good on every declared criterion.",
        ]
        if not feasible:
            status = "no_feasible_option"
            additional.append("Revisit the hard thresholds or gather alternatives that can satisfy them.")
        else:
            top = feasible[0]
            second_score = feasible[1].risk_adjusted_score if len(feasible) > 1 else float("-inf")
            margin = top.risk_adjusted_score - second_score
            robust = bool(sensitivity_winners) and all(item == top.name for item in sensitivity_winners)
            if top.evidence_confidence < profile.minimum_evidence_confidence:
                status = "needs_more_information"
                additional.append(
                    f"Obtain stronger, preferably independent evidence for {top.name!r}; current evidence confidence is {top.evidence_confidence:.3f}."
                )
            elif margin < profile.minimum_score_margin:
                status = "no_clear_winner"
                additional.append("Collect better evidence on the criteria that distinguish the leading alternatives.")
            elif not robust:
                status = "risk_sensitive"
                additional.append("Clarify acceptable downside risk; the leading option changes across the risk-aversion sensitivity test.")
            else:
                status = "provisional_recommendation"
                recommended = top.name
                reasoning.append(
                    f"{top.name!r} leads under the declared profile and remains first across the risk-aversion sensitivity grid."
                )
            if top.worst_case_utility < top.expected_utility - 0.25:
                additional.append("Review the low-outcome scenario before treating the leading option as a settled choice.")
            if top.reversibility < 0.25:
                additional.append("The leading option is difficult to reverse; consider a small, reversible trial where practical.")

        return JudgmentReport(
            status=status,
            recommended_alternative=recommended,
            ranked=tuple(assessments),
            sensitivity_winners=tuple(sensitivity_winners),
            reasoning=tuple(reasoning),
            additional_information=tuple(additional),
        )
