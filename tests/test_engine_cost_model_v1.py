import pytest

from wise_n.adaptive_reasoning_controller_v1 import CostEstimate
from wise_n.engine_cost_model_v1 import SQLiteEngineCostModel


SCHEMA = "WISE.LogicQuery.v1"


def test_cost_model_uses_fallback_until_minimum_observations(tmp_path):
    with SQLiteEngineCostModel(str(tmp_path / "cost.sqlite"), min_samples=3) as model:
        fallback = CostEstimate(100, 10_000, 50.0)
        model.observe("logic", SCHEMA, 2, operations=10, memory_bytes=1000, latency_ms=2.0)
        model.observe("logic", SCHEMA, 2, operations=12, memory_bytes=1200, latency_ms=3.0)
        assert model.estimate("logic", SCHEMA, 2, fallback) == fallback


def test_cost_model_calibrates_all_three_resources_conservatively(tmp_path):
    with SQLiteEngineCostModel(
        str(tmp_path / "cost.sqlite"), min_samples=3, safety_factor=1.2
    ) as model:
        for operations, memory, latency in (
            (10, 1000, 2.0), (12, 1200, 3.0), (11, 1100, 2.5),
        ):
            model.observe(
                "logic", SCHEMA, 2, operations=operations,
                memory_bytes=memory, latency_ms=latency,
            )
        estimate = model.estimate("logic", SCHEMA, 2, CostEstimate(999, 99999, 99.0))
        assert estimate.operations == 14
        assert estimate.memory_bytes == 1320
        assert estimate.latency_ms >= 3.0
        assert estimate.latency_ms < 5.0


def test_cost_model_persists_and_buckets_complexity(tmp_path):
    path = str(tmp_path / "persistent.sqlite")
    with SQLiteEngineCostModel(path, min_samples=1, complexity_bucket_width=4) as model:
        model.observe("engine", SCHEMA, 3, operations=4, memory_bytes=512, latency_ms=1.0)
    with SQLiteEngineCostModel(path, min_samples=1, complexity_bucket_width=4) as reopened:
        assert reopened.stats("engine", SCHEMA, 2).sample_count == 1
        assert reopened.stats("engine", SCHEMA, 4) is None


@pytest.mark.parametrize("value", [True, -1, 1.5])
def test_cost_model_rejects_invalid_resource_counts(tmp_path, value):
    with SQLiteEngineCostModel(str(tmp_path / "invalid.sqlite")) as model:
        with pytest.raises(ValueError):
            model.observe(
                "engine", SCHEMA, 0, operations=value,
                memory_bytes=10, latency_ms=1.0,
            )


def test_cost_model_rejects_nonfinite_latency_and_invalid_safety_factor(tmp_path):
    with pytest.raises(ValueError, match="safety_factor"):
        SQLiteEngineCostModel(str(tmp_path / "bad.sqlite"), safety_factor=0.9)
    with SQLiteEngineCostModel(str(tmp_path / "valid.sqlite")) as model:
        with pytest.raises(ValueError, match="latency_ms"):
            model.observe(
                "engine", SCHEMA, 0, operations=1,
                memory_bytes=1, latency_ms=float("inf"),
            )


def test_cost_model_keeps_engine_and_schema_statistics_separate(tmp_path):
    with SQLiteEngineCostModel(str(tmp_path / "separate.sqlite"), min_samples=1) as model:
        model.observe("logic", SCHEMA, 1, operations=2, memory_bytes=100, latency_ms=1.0)
        model.observe("concept", "WISE.ConceptQuery.v1", 1, operations=9, memory_bytes=900, latency_ms=9.0)
        assert model.stats("logic", SCHEMA, 1).mean_operations == 2
        assert model.stats("concept", "WISE.ConceptQuery.v1", 1).mean_operations == 9
