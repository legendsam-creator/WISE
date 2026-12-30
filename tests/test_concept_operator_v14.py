from __future__ import annotations

import pytest

from wise_n.concept_operator_v14 import (
    ExampleConceptLearner,
    OperatorExample,
    PromotedConcept,
    PromotedOperator,
    ReasoningOperatorDiscovery,
)
from wise_n.robust_induction_v06 import LabeledGraphExample
from wise_n.world import Edge, Node, World


def _concept_case(index: int, positive: bool) -> LabeledGraphExample:
    root = f"airframe-{index}"
    crew = f"maintenance-team-{index}"
    crew_attribute = "licensed" if positive else "trainee"
    world = World(
        nodes=(
            Node(root, "aerostat", frozenset({"flightworthy"})),
            Node(crew, "certified_team", frozenset({crew_attribute})),
        ),
        edges=(Edge(root, "serviced_through", crew),),
    )
    return LabeledGraphExample(world, root, positive)


def _concept_split(offset: int):
    return [
        _concept_case(offset, True),
        _concept_case(offset + 1, True),
        _concept_case(offset + 2, False),
        _concept_case(offset + 3, False),
    ]


def _operator_case(index: int, positive: bool) -> OperatorExample:
    source = f"vehicle-{index}"
    target = f"crew-{index}"
    decoy = f"other-crew-{index}"
    nodes = (
        Node(source, "aerostat", frozenset({"flightworthy"})),
        Node(target, "certified_team", frozenset({"licensed"})),
        Node(decoy, "certified_team", frozenset({"licensed"})),
    )
    edges = (
        (Edge(source, "serviced_through", target),)
        if positive else
        (Edge(source, "observed_near", target),)
    )
    return OperatorExample(World(nodes, edges), source, target, positive)


def _operator_split(offset: int):
    return [
        _operator_case(offset, True),
        _operator_case(offset + 1, True),
        _operator_case(offset + 2, False),
        _operator_case(offset + 3, False),
    ]


def test_new_concept_is_induced_from_examples_in_an_unseen_vocabulary():
    learner = ExampleConceptLearner(max_depth=2)
    proposal = learner.propose("airworthy_aerostat", _concept_split(0))
    assert proposal.rule.root_type == "aerostat"
    assert proposal.rule.root_attribute == "flightworthy"
    assert proposal.rule.predicates[0].pattern.steps[0].relation == "serviced_through"
    assert proposal.rule.predicates[0].pattern.steps[0].target_type == "certified_team"
    assert proposal.rule.predicates[0].pattern.steps[0].target_attribute == "licensed"
    assert proposal.train_metrics.accuracy == 1.0
    assert proposal.fingerprint


def test_concept_must_pass_separate_validation_before_promotion():
    learner = ExampleConceptLearner(max_depth=2)
    proposal = learner.propose("airworthy_aerostat", _concept_split(0))
    validation = learner.validate(proposal, _concept_split(100))
    assert validation.accepted
    promoted = learner.promote(proposal, validation)
    heldout = learner.evaluate_heldout(promoted, _concept_split(200))
    assert heldout.accuracy == 1.0
    assert heldout.false_positive == 0
    assert heldout.false_negative == 0


def test_concept_validation_counterexample_blocks_promotion():
    learner = ExampleConceptLearner(max_depth=2)
    proposal = learner.propose("airworthy_aerostat", _concept_split(0))
    validation = _concept_split(100)
    false_negative = _concept_case(104, True)
    validation.append(false_negative)
    # Add a labeled negative that is structurally indistinguishable from a
    # positive; no deterministic candidate should be promoted on this split.
    ambiguous_world = false_negative.world
    validation.append(LabeledGraphExample(ambiguous_world, false_negative.node_id, False))
    report = learner.validate(proposal, validation)
    assert not report.accepted
    assert report.metrics.false_positive == 1
    with pytest.raises(ValueError, match="cannot be promoted"):
        learner.promote(proposal, report)


def test_operator_is_discovered_from_demonstrations_but_not_executable_yet():
    discovery = ReasoningOperatorDiscovery(max_depth=2)
    hypothesis = discovery.propose("service_to_licensed_team", _operator_split(0))
    assert hypothesis.path.steps[0].relation == "serviced_through"
    assert hypothesis.path.steps[0].target_type == "certified_team"
    assert hypothesis.path.steps[0].target_attribute == "licensed"
    assert hypothesis.executable is False
    assert hypothesis.training_metrics.false_positive == 0


def test_operator_requires_validation_counterexamples_before_it_can_execute():
    discovery = ReasoningOperatorDiscovery(max_depth=2)
    hypothesis = discovery.propose("service_to_licensed_team", _operator_split(0))
    validation = discovery.validate(hypothesis, _operator_split(100))
    assert validation.accepted
    operator = discovery.promote(hypothesis, validation)
    assert operator.executable
    positive = _operator_case(200, True)
    negative = _operator_case(201, False)
    assert operator.apply(positive.world, positive.source_id, positive.target_id)
    assert not operator.apply(negative.world, negative.source_id, negative.target_id)
    heldout = discovery.evaluate_heldout(operator, _operator_split(300))
    assert heldout.accuracy == 1.0
    assert heldout.counterexamples_accepted == 0


def test_operator_validation_counterexample_blocks_promotion():
    discovery = ReasoningOperatorDiscovery(max_depth=2)
    hypothesis = discovery.propose("service_to_licensed_team", _operator_split(0))
    validation = _operator_split(100)
    # Label an actual matching path as negative: this is a real counterexample.
    matching = _operator_case(104, True)
    validation.append(OperatorExample(
        matching.world, matching.source_id, matching.target_id, False
    ))
    report = discovery.validate(hypothesis, validation)
    assert not report.accepted
    assert report.metrics.false_positive == 1
    with pytest.raises(ValueError, match="cannot execute"):
        discovery.promote(hypothesis, report)


def test_operator_hypothesis_cannot_be_forged_or_marked_executable():
    discovery = ReasoningOperatorDiscovery(max_depth=2)
    hypothesis = discovery.propose("service_to_licensed_team", _operator_split(0))
    from dataclasses import replace
    forged = replace(hypothesis, executable=True)
    with pytest.raises(ValueError, match="integrity or execution status"):
        discovery.validate(forged, _operator_split(100))


def test_learning_requires_both_positive_and_negative_examples():
    learner = ExampleConceptLearner(max_depth=2)
    with pytest.raises(ValueError, match="positive and negative"):
        learner.propose("underspecified", [_concept_case(0, True), _concept_case(1, True)])
    discovery = ReasoningOperatorDiscovery(max_depth=2)
    with pytest.raises(ValueError, match="demonstrations and negative"):
        discovery.propose("underspecified", [_operator_case(0, True), _operator_case(1, True)])



def test_promotion_certificates_cannot_be_reused_or_manually_forged():
    learner = ExampleConceptLearner(max_depth=2)
    proposal = learner.propose("airworthy_aerostat", _concept_split(0))
    outside_validator = ExampleConceptLearner(max_depth=2)
    accepted = outside_validator.validate(proposal, _concept_split(100))
    with pytest.raises(ValueError, match="not issued by this learner"):
        learner.promote(proposal, accepted)

    forged_concept = PromotedConcept(
        proposal.name, proposal.rule, accepted
    )
    assert not forged_concept.executable
    with pytest.raises(PermissionError, match="validation promotion gate"):
        forged_concept.matches(_concept_split(200)[0].world, _concept_split(200)[0].node_id)

    discovery = ReasoningOperatorDiscovery(max_depth=2)
    hypothesis = discovery.propose("service_to_licensed_team", _operator_split(0))
    external_discovery = ReasoningOperatorDiscovery(max_depth=2)
    forged_report = external_discovery.validate(hypothesis, _operator_split(100))
    with pytest.raises(ValueError, match="not issued by this discovery instance"):
        discovery.promote(hypothesis, forged_report)

    forged_operator = PromotedOperator(
        hypothesis.name, hypothesis.path, forged_report
    )
    assert not forged_operator.executable
    positive = _operator_case(300, True)
    with pytest.raises(PermissionError, match="validation promotion gate"):
        forged_operator.apply(positive.world, positive.source_id, positive.target_id)
