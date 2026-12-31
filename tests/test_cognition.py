from wise_n.cognition import (
    Claim,
    EvidenceRecord,
    InferenceStep,
    ReasoningAuditor,
    ReasoningTrace,
)
from wise_n.intelligence import WISEIntelligence


def _valid_deduction():
    evidence = EvidenceRecord("e1", "The sensor log records a value.", "sensor-log", 0.95, "observation")
    premise = Claim("p1", "The sensor reading is above the threshold.", "supported", 0.9, "observed", ("e1",))
    conclusion = Claim("c1", "The alert condition is met.", "supported", 0.85, "derived")
    step = InferenceStep(
        step_id="s1",
        kind="deduction",
        premise_ids=("p1",),
        conclusion_id="c1",
        confidence=0.85,
        rule="validated_threshold_rule_v1",
        rule_validated=True,
    )
    return ReasoningTrace("trace-1", "Check the alert", (premise, conclusion), (evidence,), (step,), "c1")


def test_valid_deduction_trace_passes_structural_and_epistemic_checks():
    report = ReasoningAuditor().audit(_valid_deduction())
    assert report.status == "structurally_consistent"
    assert report.structurally_valid
    assert not report.findings
    assert report.final_claim_confidence == 0.85


def test_induction_requires_examples_and_falsification_tests():
    evidence = EvidenceRecord("e1", "Ten observed cases.", "reviewed-sample", 0.8, "observation")
    premise = Claim("p1", "The sample contains repeated examples.", "supported", 0.8, "observed", ("e1",))
    conclusion = Claim("c1", "The pattern may generalise.", "unknown", 0.75, "derived")
    step = InferenceStep(
        step_id="s1",
        kind="induction",
        premise_ids=("p1",),
        conclusion_id="c1",
        confidence=0.75,
        rule="enumerative_induction",
        support_count=8,
        counterexample_count=2,
        falsification_tests=("Test on a different population.",),
    )
    trace = ReasoningTrace("trace-2", "Test a pattern", (premise, conclusion), (evidence,), (step,), "c1")
    report = ReasoningAuditor().audit(trace)
    assert report.status == "structurally_consistent"


def test_abduction_without_competing_explanations_needs_review():
    evidence = EvidenceRecord("e1", "The system stopped unexpectedly.", "event-log", 0.9, "observation")
    premise = Claim("p1", "The system stopped.", "supported", 0.9, "observed", ("e1",))
    conclusion = Claim("c1", "A power interruption caused the stop.", "unknown", 0.55, "derived")
    step = InferenceStep(
        step_id="s1",
        kind="abduction",
        premise_ids=("p1",),
        conclusion_id="c1",
        confidence=0.55,
        rule="best_explanation_hypothesis",
    )
    report = ReasoningAuditor().audit(
        ReasoningTrace("trace-3", "Explain a stop", (premise, conclusion), (evidence,), (step,), "c1")
    )
    assert report.status == "needs_review"
    codes = {item.code for item in report.findings}
    assert "abduction_alternatives_missing" in codes
    assert "abduction_no_falsification_tests" in codes


def test_deduction_cannot_claim_more_confidence_than_its_premise():
    evidence = EvidenceRecord("e1", "A weakly supported observation.", "partial-log", 0.4, "observation")
    premise = Claim("p1", "The premise is uncertain.", "unknown", 0.4, "observed", ("e1",))
    conclusion = Claim("c1", "The conclusion is certain.", "supported", 0.95, "derived")
    step = InferenceStep(
        step_id="s1",
        kind="deduction",
        premise_ids=("p1",),
        conclusion_id="c1",
        confidence=0.9,
        rule="unreviewed_rule",
        rule_validated=False,
    )
    report = ReasoningAuditor().audit(
        ReasoningTrace("trace-4", "Check confidence", (premise, conclusion), (evidence,), (step,), "c1")
    )
    codes = {item.code for item in report.findings}
    assert "deduction_uses_uncertain_premise" in codes
    assert "deduction_overconfidence" in codes
    assert "claim_overstates_inference_confidence" in codes
    assert "unvalidated_deduction_rule" in codes


def test_analogy_must_record_mapping_and_known_differences():
    premise = Claim("p1", "A and B share an observed relationship.", "supported", 0.7, "observed")
    conclusion = Claim("c1", "The same mechanism may apply to C.", "unknown", 0.5, "derived")
    step = InferenceStep(
        step_id="s1",
        kind="analogy",
        premise_ids=("p1",),
        conclusion_id="c1",
        confidence=0.5,
        rule="structural_analogy",
    )
    report = ReasoningAuditor().audit(
        ReasoningTrace("trace-5", "Compare systems", (premise, conclusion), (), (step,), "c1")
    )
    assert "analogy_mapping_incomplete" in {item.code for item in report.findings}


def test_missing_premise_makes_trace_invalid():
    conclusion = Claim("c1", "A derived conclusion.", "unknown", 0.3, "derived")
    step = InferenceStep(
        step_id="s1",
        kind="abduction",
        premise_ids=("missing",),
        conclusion_id="c1",
        confidence=0.3,
        rule="hypothesis",
        alternatives=("cause A", "cause B"),
        falsification_tests=("Check cause A directly.",),
    )
    trace = ReasoningTrace("trace-6", "Trace integrity", (conclusion,), (), (step,), "c1")
    report = ReasoningAuditor().audit(trace)
    assert report.status == "invalid"
    assert not report.structurally_valid
    assert "missing_premise" in {item.code for item in report.findings}


def test_trace_serialization_round_trip():
    trace = _valid_deduction()
    restored = ReasoningTrace.from_dict(trace.to_dict())
    assert restored == trace
    assert ReasoningAuditor().audit(restored).status == "structurally_consistent"


def test_reasoning_suite_exposes_metacognitive_audit():
    report = WISEIntelligence().audit_reasoning(_valid_deduction())
    assert report.status == "structurally_consistent"
    assert "truth_validation_note" in report.to_dict()


def test_audit_does_not_claim_to_prove_truth():
    report = ReasoningAuditor().audit(_valid_deduction()).to_dict()
    assert "do not independently establish" in report["truth_validation_note"]
