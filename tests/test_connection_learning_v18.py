from __future__ import annotations

from dataclasses import replace

import pytest

from wise_n.connection_learning_v18 import (
    ConceptProfile, ConnectionExample, ConnectionPatternLearner,
    CompositionExample, RelationCompositionLearner, RelationPath,
    PromotedConnectionRule,
)


def profile(concept_id: str, label: str, *categories: str) -> ConceptProfile:
    return ConceptProfile(concept_id, label, frozenset(categories), ("curated_test_ontology",))


def relation_case(prefix: str, index: int, positive: bool) -> ConnectionExample:
    if positive:
        subject = profile(f"{prefix}-s-{index}", f"unseen worker {index}",
                          "person", "worker", f"specialist_{index}")
        target = profile(f"{prefix}-o-{index}", f"unseen machine {index}",
                         "equipment", "machine", f"instrument_{index}")
    else:
        subject = profile(f"{prefix}-s-{index}", f"unrelated source {index}",
                          "vehicle" if index % 2 else "animal", "non_worker")
        target = profile(f"{prefix}-o-{index}", f"unrelated target {index}",
                         "person" if index % 2 else "equipment", "unrelated")
    return ConnectionExample(
        "maintains", subject, target, positive, f"{prefix}-document-{index}",
        f"{prefix}-evidence-{index}",
    )


def relation_split(prefix: str, count: int = 4) -> list[ConnectionExample]:
    return [
        *(relation_case(prefix, i, True) for i in range(count)),
        *(relation_case(prefix, i + count, False) for i in range(count)),
    ]


def path_case(prefix: str, index: int, positive: bool) -> CompositionExample:
    if positive:
        source = profile(f"{prefix}-s-{index}", f"employee {index}", "person", "worker")
        middle = profile(f"{prefix}-m-{index}", f"team {index}", "team", "group")
        target = profile(f"{prefix}-t-{index}", f"facility {index}", "facility", "workplace")
    else:
        source = profile(f"{prefix}-s-{index}", f"decoy source {index}", "animal", "pet")
        middle = profile(f"{prefix}-m-{index}", f"decoy middle {index}", "team", "group")
        target = profile(f"{prefix}-t-{index}", f"decoy target {index}", "facility", "workplace")
    path = RelationPath(
        path_id=f"{prefix}-path-{index}",
        source_id=source.concept_id,
        middle_id=middle.concept_id,
        target_id=target.concept_id,
        first_relation="assigned_to",
        second_relation="located_at",
        source=source,
        middle=middle,
        target=target,
        evidence_ids=(f"{prefix}-premise-a-{index}", f"{prefix}-premise-b-{index}"),
    )
    return CompositionExample(path, "works_at", positive, f"{prefix}-document-{index}")


def composition_split(prefix: str, count: int = 4) -> list[CompositionExample]:
    return [
        *(path_case(prefix, i, True) for i in range(count)),
        *(path_case(prefix, i + count, False) for i in range(count)),
    ]


def test_relation_learner_generalizes_across_unseen_names_and_entity_ids():
    learner = ConnectionPatternLearner()
    proposal = learner.propose("maintains", relation_split("train"))
    assert proposal.training_metrics.accuracy == 1.0
    assert proposal.patterns
    assert any(
        item.subject_category == "person" and item.object_category == "equipment"
        for item in proposal.patterns
    )
    validation = learner.validate(proposal, relation_split("validation"))
    assert validation.accepted
    promoted = learner.promote(proposal, validation)
    metrics = learner.evaluate_heldout(promoted, relation_split("heldout"))
    assert (metrics.accuracy, metrics.precision, metrics.recall) == (1.0, 1.0, 1.0)

    novel = profile("never-seen-1", "cryogenic systems specialist", "person", "worker")
    machine = profile("never-seen-2", "orbital pressure regulator", "equipment", "machine")
    prediction = promoted.predict(novel, machine)
    assert prediction.supported
    assert prediction.disposition == "hypothesis"
    assert prediction.validation_precision == 1.0
    assert prediction.support_evidence_ids


def test_relation_rule_ignores_entity_names_and_abstains_without_matching_categories():
    learner = ConnectionPatternLearner()
    proposal = learner.propose("maintains", relation_split("train"))
    promoted = learner.promote(proposal, learner.validate(proposal, relation_split("validation")))
    source = profile("brand-new-id", "completely unrelated surface words", "person", "worker")
    target = profile("brand-new-target", "unseen target label", "machine", "equipment")
    assert promoted.predict(source, target).supported
    unknown = profile("unknown-id", "unmapped concept", "unknown_category")
    prediction = promoted.predict(unknown, target)
    assert not prediction.supported
    assert prediction.disposition == "abstain_no_matching_role_pattern"


def test_relation_proposal_is_not_predictive_before_validation_promotion():
    learner = ConnectionPatternLearner()
    proposal = learner.propose("maintains", relation_split("train"))
    validation = learner.validate(proposal, relation_split("validation"))
    forged = PromotedConnectionRule(
        proposal.relation, proposal.patterns, validation,
        proposal.fingerprint, proposal.training_document_ids,
    )
    assert not forged.validated
    sample = relation_case("new", 1, True)
    with pytest.raises(PermissionError, match="has not passed validation"):
        forged.predict(sample.subject, sample.object)


def test_relation_training_and_validation_documents_must_be_disjoint():
    learner = ConnectionPatternLearner()
    proposal = learner.propose("maintains", relation_split("train"))
    with pytest.raises(ValueError, match="document leakage"):
        learner.validate(proposal, relation_split("train"))


def test_false_positive_validation_blocks_relation_promotion():
    learner = ConnectionPatternLearner()
    proposal = learner.propose("maintains", relation_split("train"))
    validation = relation_split("validation")
    validation.append(replace(relation_case("validation-extra", 1, True), positive=False))
    report = learner.validate(proposal, validation)
    assert not report.accepted
    assert report.metrics.false_positive == 1
    with pytest.raises(ValueError, match="cannot be promoted"):
        learner.promote(proposal, report)


def test_validation_certificate_is_local_to_issuing_learner():
    first = ConnectionPatternLearner()
    second = ConnectionPatternLearner()
    proposal = first.propose("maintains", relation_split("train"))
    outside_certificate = second.validate(proposal, relation_split("validation"))
    with pytest.raises(ValueError, match="not issued by this learner"):
        first.promote(proposal, outside_certificate)


def test_two_step_composition_is_learned_validated_and_kept_as_hypothesis():
    learner = RelationCompositionLearner()
    proposal = learner.propose("works_at", composition_split("train"))
    assert proposal.training_metrics.accuracy == 1.0
    assert proposal.patterns
    validation = learner.validate(proposal, composition_split("validation"))
    assert validation.accepted
    assert proposal.to_dict()["training_metrics"]["accuracy"] == 1.0
    assert validation.to_dict()["metrics"]["accuracy"] == 1.0
    promoted = learner.promote(proposal, validation)
    metrics = learner.evaluate_heldout(promoted, composition_split("heldout"))
    assert (metrics.accuracy, metrics.precision, metrics.recall) == (1.0, 1.0, 1.0)

    path = path_case("new-domain", 1, True).path
    derived = promoted.derive([path])
    assert len(derived) == 1
    assert derived[0].relation == "works_at"
    assert derived[0].subject_id == path.source_id
    assert derived[0].object_id == path.target_id
    assert derived[0].premise_evidence_ids == path.evidence_ids
    assert derived[0].disposition == "hypothesis_not_asserted_fact"
    assert derived[0].rule_support_evidence_ids


def test_composition_rule_rejects_wrong_intermediate_or_endpoint_roles():
    learner = RelationCompositionLearner()
    proposal = learner.propose("works_at", composition_split("train"))
    promoted = learner.promote(proposal, learner.validate(proposal, composition_split("validation")))
    assert promoted.derive([path_case("new-domain", 1, False).path]) == ()


def test_composition_validation_must_reject_counterexamples():
    learner = RelationCompositionLearner()
    proposal = learner.propose("works_at", composition_split("train"))
    validation = composition_split("validation")
    validation.append(replace(path_case("validation-extra", 1, True), positive=False))
    report = learner.validate(proposal, validation)
    assert not report.accepted
    assert report.metrics.false_positive == 1
    with pytest.raises(ValueError, match="cannot be promoted"):
        learner.promote(proposal, report)


def test_composition_train_validation_and_heldout_are_document_disjoint():
    learner = RelationCompositionLearner()
    proposal = learner.propose("works_at", composition_split("train"))
    with pytest.raises(ValueError, match="document leakage"):
        learner.validate(proposal, composition_split("train"))
    promoted = learner.promote(proposal, learner.validate(proposal, composition_split("validation")))
    with pytest.raises(ValueError, match="document leakage"):
        learner.evaluate_heldout(promoted, composition_split("validation"))


def test_two_edge_paths_require_two_premise_evidence_references():
    source = profile("s", "employee", "person")
    middle = profile("m", "team", "team")
    target = profile("t", "office", "facility")
    with pytest.raises(ValueError, match="exactly two"):
        RelationPath(
            "p", "s", "m", "t", "assigned_to", "located_at",
            source, middle, target, ("only-one",),
        )


def test_relation_path_profile_ids_must_match_path_endpoints():
    source = profile("source", "employee", "person")
    middle = profile("middle", "team", "team")
    target = profile("target", "office", "facility")
    with pytest.raises(ValueError, match="source profile ID"):
        RelationPath(
            "p", "wrong-source", "middle", "target", "assigned_to", "located_at",
            source, middle, target, ("premise-a", "premise-b"),
        )


def test_profiles_need_grounded_categories_but_surface_labels_are_not_features():
    with pytest.raises(ValueError, match="at least one grounded category"):
        ConceptProfile("empty", "unmapped", frozenset())
    a = profile("a", "same words", "Person")
    b = profile("b", "different words", "person")
    assert a.categories == b.categories



def test_relation_learner_can_require_linguistic_context_when_entity_types_are_identical():
    learner = ConnectionPatternLearner()
    training = []
    for index in range(4):
        subj = profile(f"train-s-{index}", f"method {index}", "entity_type:method")
        obj = profile(f"train-o-{index}", f"task {index}", "entity_type:task")
        training.append(ConnectionExample(
            "used-for", subj, obj, True, f"train-positive-doc-{index}",
            f"train-positive-edge-{index}", frozenset({"syntax:svo", "cue:apply"}),
        ))
    for index in range(4):
        subj = profile(f"train-ns-{index}", f"method negative {index}", "entity_type:method")
        obj = profile(f"train-no-{index}", f"task negative {index}", "entity_type:task")
        training.append(ConnectionExample(
            "used-for", subj, obj, False, f"train-negative-doc-{index}",
            f"train-negative-edge-{index}", frozenset({"syntax:other", "cue:contain"}),
        ))

    proposal = learner.propose("used-for", training)
    assert any(pattern.context_category == "cue:apply" for pattern in proposal.patterns)
    assert all(pattern.context_category for pattern in proposal.patterns)
    validation = []
    for index in range(3):
        validation.append(ConnectionExample(
            "used-for",
            profile(f"val-s-{index}", f"new method {index}", "entity_type:method"),
            profile(f"val-o-{index}", f"new task {index}", "entity_type:task"),
            True, f"validation-positive-doc-{index}", f"validation-positive-{index}",
            frozenset({"syntax:svo", "cue:apply"}),
        ))
        validation.append(ConnectionExample(
            "used-for",
            profile(f"val-ns-{index}", f"negative method {index}", "entity_type:method"),
            profile(f"val-no-{index}", f"negative task {index}", "entity_type:task"),
            False, f"validation-negative-doc-{index}", f"validation-negative-{index}",
            frozenset({"syntax:other", "cue:contain"}),
        ))
    validation_report = learner.validate(proposal, validation)
    assert validation_report.accepted
    promoted = learner.promote(proposal, validation_report)
    positive = promoted.predict(
        profile("new-s", "previously unseen method", "entity_type:method"),
        profile("new-o", "previously unseen task", "entity_type:task"),
        {"syntax:svo", "cue:apply"},
    )
    negative = promoted.predict(
        profile("new-ns", "another method", "entity_type:method"),
        profile("new-no", "another task", "entity_type:task"),
        {"syntax:other", "cue:contain"},
    )
    assert positive.supported
    assert not negative.supported


def test_relation_learner_bounds_pattern_count_and_reports_partial_training_coverage():
    examples = []
    for index in range(2):
        examples.append(ConnectionExample(
            "supports",
            profile(f"train-a-s-{index}", f"source a {index}", "type_a"),
            profile(f"train-a-o-{index}", f"target a {index}", "type_b"),
            True, f"positive-a-{index}", f"positive-a-evidence-{index}",
        ))
        examples.append(ConnectionExample(
            "supports",
            profile(f"train-b-s-{index}", f"source b {index}", "type_c"),
            profile(f"train-b-o-{index}", f"target b {index}", "type_d"),
            True, f"positive-b-{index}", f"positive-b-evidence-{index}",
        ))
    examples.extend([
        ConnectionExample(
            "supports", profile("negative-s-1", "animal", "animal"),
            profile("negative-o-1", "tool", "tool"), False,
            "negative-doc-1", "negative-evidence-1",
        ),
        ConnectionExample(
            "supports", profile("negative-s-2", "vehicle", "vehicle"),
            profile("negative-o-2", "place", "place"), False,
            "negative-doc-2", "negative-evidence-2",
        ),
    ])
    learner = ConnectionPatternLearner(max_patterns=1)
    proposal = learner.propose("supports", examples)
    assert len(proposal.patterns) == 1
    assert proposal.candidate_pattern_count >= 2
    assert proposal.training_metrics.false_positive == 0
    assert proposal.training_metrics.false_negative > 0
    assert proposal.training_metrics.recall == 0.5


def test_connection_validation_rejects_insufficient_prediction_coverage():
    learner = ConnectionPatternLearner(
        min_validation_precision=0.9,
        min_validation_recall=0.7,
        min_validation_coverage=0.75,
        max_validation_false_acceptance_rate=0.02,
    )
    proposal = learner.propose("maintains", relation_split("train"))
    validation = learner.validate(proposal, relation_split("validation"))
    assert validation.metrics.precision == 1.0
    assert validation.metrics.recall == 1.0
    assert validation.metrics.prediction_coverage == 0.5
    assert validation.metrics.false_acceptance_rate == 0.0
    assert not validation.accepted
    assert "coverage" in validation.reason


def test_connection_validation_rejects_false_acceptance_even_when_precision_gate_passes():
    learner = ConnectionPatternLearner(
        min_validation_precision=0.5,
        min_validation_recall=0.5,
        min_validation_coverage=0.01,
        max_validation_false_acceptance_rate=0.10,
    )
    proposal = learner.propose("maintains", relation_split("train"))
    validation_examples = relation_split("validation")
    validation_examples.append(ConnectionExample(
        "maintains",
        profile("hard-negative-source", "new person", "person", "worker"),
        profile("hard-negative-target", "new machine", "equipment", "machine"),
        False, "validation-hard-negative-document", "validation-hard-negative-evidence",
    ))
    validation = learner.validate(proposal, validation_examples)
    assert validation.metrics.precision >= 0.5
    assert validation.metrics.false_acceptance_rate > 0.10
    assert not validation.accepted
    assert "false-acceptance" in validation.reason


def test_connection_learner_requires_shared_predicate_and_abstains_on_proximity_only_pairs():
    learner = ConnectionPatternLearner(min_pattern_support_documents=2, required_context_category="frame:shared_predicate")
    training = []
    for index in range(4):
        training.append(ConnectionExample(
            "used-for",
            profile(f"frame-train-s-{index}", f"method {index}", "entity_type:method", "argument_role:nsubj"),
            profile(f"frame-train-o-{index}", f"task {index}", "entity_type:task", "argument_role:obj"),
            True, f"frame-train-positive-doc-{index}", f"frame-train-positive-edge-{index}",
            frozenset({"frame:shared_predicate", "argpair:nsubj_obj"}),
        ))
        training.append(ConnectionExample(
            "used-for",
            profile(f"near-train-s-{index}", f"near method {index}", "entity_type:method"),
            profile(f"near-train-o-{index}", f"near task {index}", "entity_type:task"),
            False, f"near-train-negative-doc-{index}", f"near-train-negative-edge-{index}",
            frozenset({"proximity:near"}),
        ))
    proposal = learner.propose("used-for", training)
    assert proposal.patterns
    assert proposal.training_metrics.false_positive == 0
    validation = []
    for index in range(3):
        validation.append(ConnectionExample(
            "used-for",
            profile(f"frame-val-s-{index}", f"unseen method {index}", "entity_type:method", "argument_role:nsubj"),
            profile(f"frame-val-o-{index}", f"unseen task {index}", "entity_type:task", "argument_role:obj"),
            True, f"frame-validation-positive-doc-{index}", f"frame-validation-positive-edge-{index}",
            frozenset({"frame:shared_predicate", "argpair:nsubj_obj"}),
        ))
        validation.append(ConnectionExample(
            "used-for",
            profile(f"near-val-s-{index}", f"near method {index}", "entity_type:method"),
            profile(f"near-val-o-{index}", f"near task {index}", "entity_type:task"),
            False, f"near-validation-negative-doc-{index}", f"near-validation-negative-edge-{index}",
            frozenset({"proximity:near"}),
        ))
    report = learner.validate(proposal, validation)
    assert report.accepted
    promoted = learner.promote(proposal, report)
    no_frame = promoted.predict(
        profile("ood-no-frame-s", "new method", "entity_type:method", "argument_role:nsubj"),
        profile("ood-no-frame-o", "new task", "entity_type:task", "argument_role:obj"),
        {"proximity:near", "cue:near"},
    )
    with_frame = promoted.predict(
        profile("ood-frame-s", "new method", "entity_type:method", "argument_role:nsubj"),
        profile("ood-frame-o", "new task", "entity_type:task", "argument_role:obj"),
        {"frame:shared_predicate", "argpair:nsubj_obj"},
    )
    assert not no_frame.supported
    assert no_frame.disposition == "abstain_missing_required_context"
    assert with_frame.supported
