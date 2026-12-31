from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import pytest

from wise_n.learning_memory_v1 import LearningEvidence, LearningExperience, LearningStore
from wise_n.shared_learning_v1 import (
    LearningRun, SharedLearningCoordinator, ValidationPolicy,
)


def experience(
    example_id: str, objective: str, split: str, document_id: str,
    inputs: dict, target: Any, *, source_ref: str | None = None,
) -> LearningExperience:
    return LearningExperience(
        example_id=example_id,
        objective=objective,
        inputs=inputs,
        target=target,
        source="human-authored-fixture",
        source_ref=source_ref or f"{document_id}/{example_id}",
        document_id=document_id,
        split=split,
        evidence=(LearningEvidence(
            evidence_id=f"evidence-{example_id}",
            kind="human_label",
            source="human_annotation_fixture",
            source_ref=f"{document_id}/{example_id}",
            confidence=1.0,
        ),),
    )


class ExactLookupAdapter:
    name = "exact-lookup-test-v1"
    objective = "demo_lookup"

    def fit(self, examples: tuple[LearningExperience, ...]) -> dict:
        result = {}
        for item in examples:
            result[str(item.inputs["key"])] = item.target
        return result

    @staticmethod
    def predict(model: dict, inputs: Mapping[str, Any]) -> Any | None:
        return model.get(str(inputs["key"]))

    @staticmethod
    def fingerprint(model: dict) -> dict:
        return model


def populate_lookup_store(store: LearningStore, *, wrong_dev: bool = False) -> None:
    rows = [
        experience("tr-1", "demo_lookup", "train", "train-doc-1",
                   {"key": "alpha"}, {"value": "A"}),
        experience("tr-2", "demo_lookup", "train", "train-doc-2",
                   {"key": "beta"}, {"value": "B"}),
        experience("dv-1", "demo_lookup", "dev", "dev-doc-1",
                   {"key": "alpha"}, {"value": "wrong" if wrong_dev else "A"}),
        experience("dv-2", "demo_lookup", "dev", "dev-doc-2",
                   {"key": "beta"}, {"value": "B"}),
        experience("te-1", "demo_lookup", "test", "test-doc-1",
                   {"key": "alpha"}, {"value": "A"}),
        experience("te-2", "demo_lookup", "test", "test-doc-2",
                   {"key": "beta"}, {"value": "B"}),
    ]
    store.add_many(rows)


def test_store_is_idempotent_and_rejects_changed_replay(tmp_path: Path):
    store = LearningStore(tmp_path / "memory.sqlite3")
    row = experience("one", "demo", "train", "doc-one", {"x": 1}, {"y": 2})
    assert store.add_experience(row) is True
    assert store.add_experience(row) is False
    changed = experience(
        "one", "demo", "train", "doc-one", {"x": 1}, {"y": 3},
        source_ref="doc-one/changed",
    )
    with pytest.raises(ValueError, match="different content"):
        store.add_experience(changed)
    assert len(store.experiences("demo", "train")) == 1
    store.close()


def test_one_source_document_cannot_cross_splits(tmp_path: Path):
    store = LearningStore(tmp_path / "memory.sqlite3")
    store.add_experience(experience(
        "train-one", "demo", "train", "same-doc", {"x": 1}, {"y": 1},
    ))
    with pytest.raises(ValueError, match="split conflict"):
        store.add_experience(experience(
            "dev-one", "demo", "dev", "same-doc", {"x": 2}, {"y": 2},
        ))
    store.close()


def test_shared_lifecycle_persists_promoted_knowledge_and_freezes_test(tmp_path: Path):
    path = tmp_path / "shared-learning.sqlite3"
    store = LearningStore(path)
    populate_lookup_store(store)
    coordinator = SharedLearningCoordinator(store, adapters=[ExactLookupAdapter()])

    run = coordinator.fit("exact-lookup-test-v1")
    assert run.training_experience_ids == ("tr-1", "tr-2")
    assert len(run.training_document_keys) == 2
    assert store.get_run(run.run_id).status == "fitted"

    validation = coordinator.validate(
        run,
        policy=ValidationPolicy(
            min_examples=2, min_documents=2,
            min_accuracy=1.0, min_coverage=1.0,
            min_selective_accuracy=1.0,
        ),
    )
    assert validation.accepted
    assert validation.metrics["accuracy"] == 1.0
    assert store.get_run(run.run_id).status == "validated"

    promotion = coordinator.promote(run, validation)
    assert promotion.version == 1
    assert store.get_run(run.run_id).status == "promoted"

    test_result = coordinator.evaluate_test(run, promotion)
    assert test_result["frozen"] is True
    assert test_result["metrics"]["accuracy"] == 1.0
    with pytest.raises(ValueError, match="already exists"):
        coordinator.evaluate_test(run, promotion)

    store.close()

    # Reopening the SQLite memory and refitting the exact train IDs reconstructs the model.
    reopened = LearningStore(path)
    restored = SharedLearningCoordinator(reopened, adapters=[ExactLookupAdapter()])
    rebuilt = restored.load_promoted("exact-lookup-test-v1")
    assert rebuilt.run_id == run.run_id
    assert rebuilt.model == {"alpha": {"value": "A"}, "beta": {"value": "B"}}
    assert reopened.summary()["promoted_models"] == 1
    assert any(item["event_kind"] == "knowledge_promoted" for item in reopened.audit_events())
    reopened.close()


def test_failed_development_gate_cannot_be_promoted(tmp_path: Path):
    store = LearningStore(tmp_path / "rejected.sqlite3")
    populate_lookup_store(store, wrong_dev=True)
    coordinator = SharedLearningCoordinator(store, adapters=[ExactLookupAdapter()])
    run = coordinator.fit("exact-lookup-test-v1")
    validation = coordinator.validate(
        run,
        policy=ValidationPolicy(
            min_examples=2, min_documents=2,
            min_accuracy=1.0, min_coverage=1.0,
            min_selective_accuracy=1.0,
        ),
    )
    assert not validation.accepted
    with pytest.raises(ValueError, match="accepted validation"):
        coordinator.promote(run, validation)
    assert store.get_run(run.run_id).status == "rejected"
    store.close()


def test_test_examples_never_enter_a_training_run(tmp_path: Path):
    store = LearningStore(tmp_path / "split.sqlite3")
    populate_lookup_store(store)
    coordinator = SharedLearningCoordinator(store, adapters=[ExactLookupAdapter()])
    run = coordinator.fit("exact-lookup-test-v1")
    assert set(run.training_experience_ids) == {"tr-1", "tr-2"}
    assert not any(item.split != "train" for item in store.training_experiences_by_id(
        run.training_experience_ids, "demo_lookup"
    ))
    store.close()


def test_built_in_learners_share_the_same_registration_contract(tmp_path: Path):
    store = LearningStore(tmp_path / "builtins.sqlite3")
    coordinator = SharedLearningCoordinator(store)
    registered = dict(coordinator.adapters())
    assert registered["contextual-lexicon-v1"] == "lexical_grounding"
    assert registered["morpheme-rules-v1"] == "morphology"
    assert registered["predicate-role-frames-v1"] == "predicate_role"
    store.close()


def test_validation_policy_rejects_invalid_thresholds():
    with pytest.raises(ValueError, match="min_coverage"):
        ValidationPolicy(min_coverage=1.2)


def test_training_document_projection_avoids_rehydrating_feature_and_evidence_json():
    store = LearningStore(":memory:")
    try:
        rows = [
            experience("projection-1", "demo_lookup", "train", "source-doc-a",
                       {"key": "alpha"}, {"value": "A"}),
            experience("projection-2", "demo_lookup", "train", "source-doc-b",
                       {"key": "beta"}, {"value": "B"}),
        ]
        store.add_many(rows)

        def forbidden_full_reconstruction(*args, **kwargs):
            raise AssertionError("run registration reloaded full training JSON payloads")

        store.training_experiences_by_id = forbidden_full_reconstruction
        keys = store.training_document_keys_by_id(
            ["projection-1", "projection-2"], "demo_lookup", query_batch_size=1,
        )
        assert keys == (
            "human-authored-fixture\x1fsource-doc-a",
            "human-authored-fixture\x1fsource-doc-b",
        )
        stored = store.record_run(
            run_id="projection-run",
            objective="demo_lookup",
            adapter_name="projection-adapter",
            training_ids=["projection-1", "projection-2"],
            model_fingerprint="fixture-fingerprint",
        )
        assert stored.training_document_keys == keys
    finally:
        store.close()


def test_training_document_projection_rejects_dev_examples_and_missing_ids():
    store = LearningStore(":memory:")
    try:
        store.add_many([
            experience("projection-train", "demo_lookup", "train", "train-doc",
                       {"key": "alpha"}, {"value": "A"}),
            experience("projection-dev", "demo_lookup", "dev", "dev-doc",
                       {"key": "beta"}, {"value": "B"}),
        ])
        with pytest.raises(ValueError, match="train examples"):
            store.training_document_keys_by_id(["projection-dev"], "demo_lookup")
        with pytest.raises(ValueError, match="missing"):
            store.training_document_keys_by_id(["not-stored"], "demo_lookup")
    finally:
        store.close()
