"""Structured reasoning traces and metacognitive auditing for WISE.

The auditor checks trace structure and epistemic hygiene. It does not prove that
arbitrary premises are true or that a domain-specific inference rule is sound.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Any


class ReasoningTraceError(ValueError):
    """Raised when a reasoning trace is malformed."""


def _confidence(value: float, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(float(value)):
        raise ReasoningTraceError(f"{field_name} must be finite")
    number = float(value)
    if not 0.0 <= number <= 1.0:
        raise ReasoningTraceError(f"{field_name} must be between 0 and 1")
    return number


@dataclass(frozen=True)
class EvidenceRecord:
    evidence_id: str
    statement: str
    source: str
    reliability: float
    evidence_type: str = "source"

    def __post_init__(self) -> None:
        for field_name in ("evidence_id", "statement", "source", "evidence_type"):
            if not isinstance(getattr(self, field_name), str) or not getattr(self, field_name).strip():
                raise ReasoningTraceError(f"{field_name} cannot be empty")
        _confidence(self.reliability, "evidence reliability")

    def to_dict(self) -> dict[str, Any]:
        return {
            "evidence_id": self.evidence_id,
            "statement": self.statement,
            "source": self.source,
            "reliability": float(self.reliability),
            "evidence_type": self.evidence_type,
        }


@dataclass(frozen=True)
class Claim:
    claim_id: str
    statement: str
    status: str = "unknown"
    confidence: float = 0.0
    origin: str = "observed"
    evidence_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for field_name in ("claim_id", "statement"):
            if not isinstance(getattr(self, field_name), str) or not getattr(self, field_name).strip():
                raise ReasoningTraceError(f"{field_name} cannot be empty")
        if self.status not in {"supported", "refuted", "unknown"}:
            raise ReasoningTraceError("claim status must be supported, refuted or unknown")
        if self.origin not in {"observed", "derived"}:
            raise ReasoningTraceError("claim origin must be observed or derived")
        _confidence(self.confidence, "claim confidence")

    def to_dict(self) -> dict[str, Any]:
        return {
            "claim_id": self.claim_id,
            "statement": self.statement,
            "status": self.status,
            "confidence": float(self.confidence),
            "origin": self.origin,
            "evidence_ids": list(self.evidence_ids),
        }


@dataclass(frozen=True)
class InferenceStep:
    step_id: str
    kind: str
    premise_ids: tuple[str, ...]
    conclusion_id: str
    confidence: float
    rule: str
    evidence_ids: tuple[str, ...] = ()
    assumptions: tuple[str, ...] = ()
    alternatives: tuple[str, ...] = ()
    support_count: int | None = None
    counterexample_count: int | None = None
    mapped_relations: tuple[str, ...] = ()
    known_limitations: tuple[str, ...] = ()
    falsification_tests: tuple[str, ...] = ()
    rule_validated: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.step_id, str) or not self.step_id.strip():
            raise ReasoningTraceError("step_id cannot be empty")
        if self.kind not in {"deduction", "induction", "abduction", "analogy", "calculation", "decision"}:
            raise ReasoningTraceError("unsupported inference kind")
        if not isinstance(self.conclusion_id, str) or not self.conclusion_id.strip():
            raise ReasoningTraceError("conclusion_id cannot be empty")
        if not isinstance(self.rule, str) or not self.rule.strip():
            raise ReasoningTraceError("every inference step needs a named method or rule")
        _confidence(self.confidence, "step confidence")
        for field_name in (
            "premise_ids", "evidence_ids", "assumptions", "alternatives",
            "mapped_relations", "known_limitations", "falsification_tests",
        ):
            values = getattr(self, field_name)
            if any(not isinstance(value, str) or not value.strip() for value in values):
                raise ReasoningTraceError(f"{field_name} cannot contain empty values")
        for field_name in ("support_count", "counterexample_count"):
            value = getattr(self, field_name)
            if value is not None and (
                not isinstance(value, int) or isinstance(value, bool) or value < 0
            ):
                raise ReasoningTraceError(f"{field_name} must be a non-negative integer")

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_id": self.step_id,
            "kind": self.kind,
            "premise_ids": list(self.premise_ids),
            "conclusion_id": self.conclusion_id,
            "confidence": float(self.confidence),
            "rule": self.rule,
            "evidence_ids": list(self.evidence_ids),
            "assumptions": list(self.assumptions),
            "alternatives": list(self.alternatives),
            "support_count": self.support_count,
            "counterexample_count": self.counterexample_count,
            "mapped_relations": list(self.mapped_relations),
            "known_limitations": list(self.known_limitations),
            "falsification_tests": list(self.falsification_tests),
            "rule_validated": self.rule_validated,
        }


@dataclass(frozen=True)
class ReasoningTrace:
    trace_id: str
    task: str
    claims: tuple[Claim, ...]
    evidence: tuple[EvidenceRecord, ...]
    steps: tuple[InferenceStep, ...]
    final_claim_id: str

    def __post_init__(self) -> None:
        if not isinstance(self.trace_id, str) or not self.trace_id.strip():
            raise ReasoningTraceError("trace_id cannot be empty")
        if not isinstance(self.task, str) or not self.task.strip():
            raise ReasoningTraceError("task cannot be empty")
        if not isinstance(self.final_claim_id, str) or not self.final_claim_id.strip():
            raise ReasoningTraceError("final_claim_id cannot be empty")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "WISE.ReasoningTrace.v1",
            "trace_id": self.trace_id,
            "task": self.task,
            "claims": [item.to_dict() for item in self.claims],
            "evidence": [item.to_dict() for item in self.evidence],
            "steps": [item.to_dict() for item in self.steps],
            "final_claim_id": self.final_claim_id,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ReasoningTrace":
        if not isinstance(value, dict) or value.get("schema") != "WISE.ReasoningTrace.v1":
            raise ReasoningTraceError("unsupported reasoning-trace schema")
        claims = tuple(
            Claim(
                claim_id=item["claim_id"],
                statement=item["statement"],
                status=item.get("status", "unknown"),
                confidence=item.get("confidence", 0.0),
                origin=item.get("origin", "observed"),
                evidence_ids=tuple(item.get("evidence_ids", [])),
            )
            for item in value.get("claims", [])
        )
        evidence = tuple(EvidenceRecord(**item) for item in value.get("evidence", []))
        steps = tuple(
            InferenceStep(
                step_id=item["step_id"],
                kind=item["kind"],
                premise_ids=tuple(item.get("premise_ids", [])),
                conclusion_id=item["conclusion_id"],
                confidence=item["confidence"],
                rule=item["rule"],
                evidence_ids=tuple(item.get("evidence_ids", [])),
                assumptions=tuple(item.get("assumptions", [])),
                alternatives=tuple(item.get("alternatives", [])),
                support_count=item.get("support_count"),
                counterexample_count=item.get("counterexample_count"),
                mapped_relations=tuple(item.get("mapped_relations", [])),
                known_limitations=tuple(item.get("known_limitations", [])),
                falsification_tests=tuple(item.get("falsification_tests", [])),
                rule_validated=item.get("rule_validated", False),
            )
            for item in value.get("steps", [])
        )
        return cls(
            trace_id=value["trace_id"],
            task=value["task"],
            claims=claims,
            evidence=evidence,
            steps=steps,
            final_claim_id=value["final_claim_id"],
        )


@dataclass(frozen=True)
class AuditFinding:
    code: str
    severity: str
    message: str
    step_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
            "step_id": self.step_id,
        }


@dataclass(frozen=True)
class AuditReport:
    status: str
    structurally_valid: bool
    findings: tuple[AuditFinding, ...]
    final_claim_status: str
    final_claim_confidence: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "WISE.ReasoningAudit.v1",
            "status": self.status,
            "structurally_valid": self.structurally_valid,
            "findings": [item.to_dict() for item in self.findings],
            "final_claim_status": self.final_claim_status,
            "final_claim_confidence": self.final_claim_confidence,
            "truth_validation_note": (
                "Structural and epistemic checks do not independently establish that premises or conclusions are true."
            ),
        }


class ReasoningAuditor:
    """Audit provenance, inference structure and confidence discipline."""

    def audit(self, trace: ReasoningTrace) -> AuditReport:
        if not isinstance(trace, ReasoningTrace):
            raise TypeError("audit requires a ReasoningTrace")
        findings: list[AuditFinding] = []

        claim_map = {item.claim_id: item for item in trace.claims}
        evidence_map = {item.evidence_id: item for item in trace.evidence}
        step_ids = [item.step_id for item in trace.steps]
        claim_ids = [item.claim_id for item in trace.claims]
        evidence_ids = [item.evidence_id for item in trace.evidence]

        if len(claim_map) != len(claim_ids):
            findings.append(AuditFinding("duplicate_claim_id", "error", "Claim identifiers must be unique."))
        if len(evidence_map) != len(evidence_ids):
            findings.append(AuditFinding("duplicate_evidence_id", "error", "Evidence identifiers must be unique."))
        if len(set(step_ids)) != len(step_ids):
            findings.append(AuditFinding("duplicate_step_id", "error", "Inference-step identifiers must be unique."))

        if trace.final_claim_id not in claim_map:
            findings.append(AuditFinding("missing_final_claim", "error", "The final claim does not exist in the trace."))
            return AuditReport("invalid", False, tuple(findings), "unknown", 0.0)

        for claim in trace.claims:
            for evidence_id in claim.evidence_ids:
                if evidence_id not in evidence_map:
                    findings.append(AuditFinding(
                        "missing_claim_evidence", "error",
                        f"Claim {claim.claim_id!r} references unknown evidence {evidence_id!r}.",
                    ))
            if claim.origin == "observed" and claim.status == "supported" and not claim.evidence_ids:
                findings.append(AuditFinding(
                    "unsupported_observed_claim", "warning",
                    f"Observed claim {claim.claim_id!r} is marked supported without linked evidence.",
                ))

        available = {item.claim_id for item in trace.claims if item.origin == "observed"}
        produced: set[str] = set()
        for step in trace.steps:
            for premise_id in step.premise_ids:
                if premise_id not in claim_map:
                    findings.append(AuditFinding(
                        "missing_premise", "error",
                        f"Step {step.step_id!r} references unknown premise {premise_id!r}.", step.step_id,
                    ))
                elif premise_id not in available:
                    findings.append(AuditFinding(
                        "premise_not_yet_established", "error",
                        f"Premise {premise_id!r} is derived later or has no earlier producing step.", step.step_id,
                    ))
            for evidence_id in step.evidence_ids:
                if evidence_id not in evidence_map:
                    findings.append(AuditFinding(
                        "missing_step_evidence", "error",
                        f"Step {step.step_id!r} references unknown evidence {evidence_id!r}.", step.step_id,
                    ))
            conclusion = claim_map.get(step.conclusion_id)
            if conclusion is None:
                findings.append(AuditFinding(
                    "missing_conclusion", "error",
                    f"Step {step.step_id!r} references unknown conclusion {step.conclusion_id!r}.", step.step_id,
                ))
            elif conclusion.confidence > step.confidence + 1e-12:
                findings.append(AuditFinding(
                    "claim_overstates_inference_confidence", "warning",
                    "The derived claim is more confident than the inference step that produced it.", step.step_id,
                ))
            if conclusion is not None and conclusion.origin != "derived":
                findings.append(AuditFinding(
                    "conclusion_not_marked_derived", "error",
                    f"Conclusion {step.conclusion_id!r} must have origin='derived'.", step.step_id,
                ))
            elif conclusion is not None and step.conclusion_id in produced:
                findings.append(AuditFinding(
                    "duplicate_conclusion", "error",
                    f"Claim {step.conclusion_id!r} is produced by more than one inference step.", step.step_id,
                ))
            elif conclusion is not None:
                produced.add(step.conclusion_id)
                available.add(step.conclusion_id)

            premise_claims = [claim_map[item] for item in step.premise_ids if item in claim_map]
            if not premise_claims:
                findings.append(AuditFinding(
                    "inference_without_premises", "warning",
                    f"Step {step.step_id!r} has no explicit premises.", step.step_id,
                ))
            if not step.evidence_ids and not any(item.evidence_ids for item in premise_claims):
                findings.append(AuditFinding(
                    "inference_without_evidence", "warning",
                    f"Step {step.step_id!r} has no directly linked or inherited evidence.", step.step_id,
                ))

            if step.kind == "deduction":
                if not step.rule_validated:
                    findings.append(AuditFinding(
                        "unvalidated_deduction_rule", "warning",
                        "The deduction cites a rule that has not been independently validated.", step.step_id,
                    ))
                if any(item.status != "supported" for item in premise_claims):
                    findings.append(AuditFinding(
                        "deduction_uses_uncertain_premise", "warning",
                        "Deduction depends on a premise that is not marked supported.", step.step_id,
                    ))
                if premise_claims and step.confidence > min(item.confidence for item in premise_claims) + 1e-12:
                    findings.append(AuditFinding(
                        "deduction_overconfidence", "warning",
                        "Deductive confidence exceeds the weakest premise confidence.", step.step_id,
                    ))
            elif step.kind == "induction":
                if step.support_count is None or step.counterexample_count is None:
                    findings.append(AuditFinding(
                        "induction_counts_missing", "warning",
                        "Induction should record both supporting examples and counterexamples.", step.step_id,
                    ))
                elif step.support_count + step.counterexample_count == 0:
                    findings.append(AuditFinding(
                        "induction_has_no_observations", "warning",
                        "Inductive confidence cannot be assessed without observations.", step.step_id,
                    ))
                else:
                    empirical_support = step.support_count / (step.support_count + step.counterexample_count)
                    if step.confidence > empirical_support + 1e-12:
                        findings.append(AuditFinding(
                            "induction_overconfidence", "warning",
                            "Inductive confidence exceeds the observed support ratio; explain any additional evidence.", step.step_id,
                        ))
                if not step.falsification_tests:
                    findings.append(AuditFinding(
                        "induction_no_falsification_tests", "warning",
                        "Inductive generalisation should specify tests that could disconfirm it.", step.step_id,
                    ))
            elif step.kind == "abduction":
                if len(step.alternatives) < 2:
                    findings.append(AuditFinding(
                        "abduction_alternatives_missing", "warning",
                        "Abduction should preserve competing explanations instead of presenting one cause as certain.", step.step_id,
                    ))
                if not step.falsification_tests:
                    findings.append(AuditFinding(
                        "abduction_no_falsification_tests", "warning",
                        "Abductive hypotheses should include observations that could rule them out.", step.step_id,
                    ))
            elif step.kind == "analogy":
                if not step.mapped_relations or not step.known_limitations:
                    findings.append(AuditFinding(
                        "analogy_mapping_incomplete", "warning",
                        "Analogy should record both mapped relationships and known differences.", step.step_id,
                    ))

        for claim in trace.claims:
            if claim.origin == "derived" and claim.claim_id not in produced:
                findings.append(AuditFinding(
                    "unproduced_derived_claim", "error",
                    f"Derived claim {claim.claim_id!r} has no producing inference step.",
                ))
        if trace.final_claim_id not in available:
            findings.append(AuditFinding(
                "final_claim_not_reached", "error",
                "The final claim is not reachable from the initial claims and ordered inference steps.",
            ))

        errors = any(item.severity == "error" for item in findings)
        warnings = any(item.severity == "warning" for item in findings)
        status = "invalid" if errors else "needs_review" if warnings else "structurally_consistent"
        final = claim_map[trace.final_claim_id]
        return AuditReport(
            status=status,
            structurally_valid=not errors,
            findings=tuple(findings),
            final_claim_status=final.status,
            final_claim_confidence=final.confidence,
        )
