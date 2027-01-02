import pytest

from wise_n.adaptive_reasoning_controller_v1 import (
    AdaptiveReasoningController, EngineExecutionResult, EngineProfile,
    EngineRegistry, ResourceBudget, CostEstimate,
)
from wise_n.reasoning_engine_adapters_v1 import build_reasoning_engine_registry
from wise_n.engine_cost_model_v1 import SQLiteEngineCostModel
from wise_n.semantic_ir import (
    CONCEPT_QUERY_SCHEMA, LOGIC_QUERY_SCHEMA, SYMBOLIC_RULE_SCHEMA, SemanticFrame,
)
from wise_n.world import Edge, Node, World


def sample_world():
    return World(
        nodes=(
            Node("lab-1", "lab", frozenset({"secure"})),
            Node("lab-2", "lab", frozenset({"secure"})),
            Node("sensor-1", "sensor", frozenset({"active"})),
            Node("sensor-2", "sensor", frozenset({"offline"})),
        ),
        edges=(
            Edge("lab-1", "connected_to", "sensor-1"),
            Edge("lab-2", "connected_to", "sensor-2"),
        ),
    )


def frame_for(schema):
    predicate = {
        "relation": "connected_to",
        "target_type": "sensor",
        "target_attribute": "active",
    }
    if schema == CONCEPT_QUERY_SCHEMA:
        task = {
            "schema": schema,
            "action": "count",
            "select": {"type": "lab", "attribute": "secure"},
            "where_all": [predicate],
        }
    elif schema == LOGIC_QUERY_SCHEMA:
        task = {
            "schema": schema,
            "action": "count",
            "select": {"type": "lab", "attribute": "secure"},
            "where": {"all": [predicate], "any": [], "none": []},
        }
    else:
        task = {
            "schema": schema,
            "name": "secure-labs-connected-to-active-sensors",
            "root_type": "lab",
            "root_attribute": "secure",
            "predicates": [{"path": [predicate], "negated": False}],
        }
    return SemanticFrame(task=task, source="adapter-test", confidence=0.95)


@pytest.mark.parametrize(
    ("schema", "expected", "engine_name", "plan_schema"),
    [
        (CONCEPT_QUERY_SCHEMA, 1, "concept_query_planner_v13", "WISE.ExecutionPlan.v1"),
        (LOGIC_QUERY_SCHEMA, 1, "logic_query_planner_v14", "WISE.LogicExecutionPlan.v1"),
        (SYMBOLIC_RULE_SCHEMA, ["lab-1"], "symbolic_rule_executor_v1", SYMBOLIC_RULE_SCHEMA),
    ],
)
def test_existing_engine_adapters_route_execute_and_verify(schema, expected, engine_name, plan_schema):
    world = sample_world()
    registry = build_reasoning_engine_registry(world)
    result = AdaptiveReasoningController().execute(
        frame_for(schema), registry, ResourceBudget(), world
    )
    assert result.status == "verified"
    assert result.engine_name == engine_name
    assert result.answer == result.expected == expected
    assert result.verified
    assert result.plan_schema == plan_schema
    assert result.actual_latency_ms >= 0


def test_controller_blocks_unverified_adapter_answer():
    frame = frame_for(LOGIC_QUERY_SCHEMA)
    engine = EngineProfile(
        name="untrusted",
        task_schemas=frozenset({LOGIC_QUERY_SCHEMA}),
        estimate=lambda frame, complexity: CostEstimate(1, 1, 1),
        execute=lambda frame, context: EngineExecutionResult(99, 1, False, "test-plan"),
    )
    result = AdaptiveReasoningController().execute(
        frame, EngineRegistry((engine,)), ResourceBudget(), sample_world()
    )
    assert result.status == "verification_failed"
    assert result.answer is None
    assert result.candidate_answer == 99
    assert not result.verified


def test_controller_reports_missing_executor_without_claiming_success():
    frame = frame_for(LOGIC_QUERY_SCHEMA)
    engine = EngineProfile(
        name="routing-only",
        task_schemas=frozenset({LOGIC_QUERY_SCHEMA}),
        estimate=lambda frame, complexity: CostEstimate(1, 1, 1),
    )
    result = AdaptiveReasoningController().execute(
        frame, EngineRegistry((engine,)), ResourceBudget(), sample_world()
    )
    assert result.status == "no_executor"
    assert result.answer is None
    assert not result.verified


def test_non_executable_frame_is_abstained_before_any_adapter_runs():
    frame = SemanticFrame(
        task={
            "schema": "WISE.IntentClassification.v1",
            "candidate": "query",
            "label": "query",
            "score": 0.9,
            "margin": 0.5,
            "status": "accepted",
        },
        source="test",
    )
    registry = build_reasoning_engine_registry(sample_world())
    result = AdaptiveReasoningController().execute(
        frame, registry, ResourceBudget(), sample_world()
    )
    assert result.status == "abstained"
    assert result.answer is None



def test_adapters_reject_world_snapshot_mismatch():
    registered_world = sample_world()
    registry = build_reasoning_engine_registry(registered_world)
    changed_world = World(
        nodes=registered_world.nodes + (Node("lab-3", "lab", frozenset({"secure"})),),
        edges=registered_world.edges,
    )
    with pytest.raises(ValueError, match="differs from the World snapshot"):
        AdaptiveReasoningController().execute(
            frame_for(CONCEPT_QUERY_SCHEMA), registry, ResourceBudget(), changed_world
        )



def test_adapters_use_persisted_cost_calibration_and_record_execution():
    frame = frame_for(LOGIC_QUERY_SCHEMA)
    world = sample_world()
    controller = AdaptiveReasoningController()
    with SQLiteEngineCostModel(
        ":memory:", min_samples=1, safety_factor=1.25
    ) as model:
        registry = build_reasoning_engine_registry(world, cost_model=model)
        result = controller.execute(frame, registry, ResourceBudget(), world)
        assert result.status == "verified"
        model.observe_execution(
            frame, result, operations=3, memory_bytes=2048
        )
        route = controller.route(frame, registry, ResourceBudget())
        assert route.selected_engine == "logic_query_planner_v14"
        assert route.selected_estimate.operations == 4
        assert route.selected_estimate.memory_bytes == 2560
        assert route.selected_estimate.latency_ms >= result.actual_latency_ms
        stats = model.stats("logic_query_planner_v14", LOGIC_QUERY_SCHEMA, 1)
        assert stats.sample_count == 1
