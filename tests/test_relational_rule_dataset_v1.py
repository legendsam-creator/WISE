import json

import pytest

from benchmarks.evaluate_relational_rule_dataset_v1 import (
    evaluate_dataset, validate_dataset,
)


def dataset_fixture():
    def world(prefix):
        return {
            "nodes": [
                {"id": f"{prefix}-lab-positive", "kind": "lab", "attributes": ["secure"]},
                {"id": f"{prefix}-lab-negative", "kind": "lab", "attributes": ["secure"]},
                {"id": f"{prefix}-sensor-positive", "kind": "sensor", "attributes": ["active"]},
                {"id": f"{prefix}-sensor-negative", "kind": "sensor", "attributes": ["offline"]},
            ],
            "edges": [
                {"source": f"{prefix}-lab-positive", "relation": "connected_to", "target": f"{prefix}-sensor-positive"},
                {"source": f"{prefix}-lab-negative", "relation": "connected_to", "target": f"{prefix}-sensor-negative"},
            ],
        }

    return {
        "schema": "WISE.RelationalRuleDataset.v1",
        "dataset_id": "curated-lab-sensor-test",
        "source": {
            "name": "independent fixture",
            "version": "1",
            "license": "CC0-1.0",
            "url": "https://example.invalid/dataset",
        },
        "tasks": [{
            "task_id": "active-sensor-labs",
            "train_world": world("train"),
            "train_labels": {
                "train-lab-positive": True,
                "train-lab-negative": False,
            },
            "test_world": world("test"),
            "test_labels": {
                "test-lab-positive": True,
                "test-lab-negative": False,
            },
        }],
    }


def test_external_dataset_evaluation_reports_provenance_coverage_and_metrics():
    result = evaluate_dataset(dataset_fixture(), max_path_depth=1)
    assert result["dataset_id"] == "curated-lab-sensor-test"
    assert result["source"]["license"] == "CC0-1.0"
    assert result["tasks"] == result["learned_tasks"] == 1
    assert result["task_coverage"] == result["record_coverage"] == 1.0
    assert result["test_records"] == result["scored_test_records"] == 2
    assert result["accuracy"] == result["precision"] == result["recall"] == 1.0


def test_dataset_loader_rejects_train_test_entity_overlap():
    value = dataset_fixture()
    value["tasks"][0]["test_world"]["nodes"][0]["id"] = "train-lab-positive"
    value["tasks"][0]["test_world"]["edges"][0]["source"] = "train-lab-positive"
    with pytest.raises(ValueError, match="IDs overlap"):
        validate_dataset(value)


def test_dataset_loader_rejects_unresolved_edge_references():
    value = dataset_fixture()
    value["tasks"][0]["train_world"]["edges"][0]["target"] = "not-in-world"
    with pytest.raises(ValueError, match="within the same split"):
        validate_dataset(value)


def test_dataset_loader_requires_source_license_and_both_train_classes():
    value = dataset_fixture()
    del value["source"]["license"]
    with pytest.raises(ValueError, match="source.license"):
        validate_dataset(value)
    value = dataset_fixture()
    value["tasks"][0]["train_labels"] = {"train-lab-positive": True}
    with pytest.raises(ValueError, match="both positive and negative"):
        validate_dataset(value)


def test_dataset_loader_rejects_non_boolean_labels():
    value = dataset_fixture()
    value["tasks"][0]["test_labels"]["test-lab-negative"] = 0
    with pytest.raises(TypeError, match="JSON booleans"):
        validate_dataset(value)
