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
