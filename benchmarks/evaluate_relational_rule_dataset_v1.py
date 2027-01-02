"""Evaluation harness for externally curated relational-rule datasets.

Dataset files are supplied by the researcher; this module does not download,
invent or silently synthesize benchmark examples. Train and test worlds are
separate to prevent entity/graph leakage into the learner's feature vocabulary.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from wise_n.relational_rule_induction_v1 import learn_conjunction
from wise_n.world import Edge, Node, World


SCHEMA = "WISE.RelationalRuleDataset.v1"


def _required_text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value.strip()


def _world_from_dict(value: Any, field: str) -> World:
    if not isinstance(value, dict):
        raise ValueError(f"{field} must be an object")
    nodes_raw, edges_raw = value.get("nodes"), value.get("edges")
    if not isinstance(nodes_raw, list) or not isinstance(edges_raw, list):
        raise ValueError(f"{field}.nodes and {field}.edges must be arrays")
    nodes = []
    for index, row in enumerate(nodes_raw):
        if not isinstance(row, dict):
            raise ValueError(f"{field}.nodes[{index}] must be an object")
        node_id = _required_text(row.get("id"), f"{field}.nodes[{index}].id")
        kind = _required_text(row.get("kind"), f"{field}.nodes[{index}].kind")
        attributes = row.get("attributes")
        if (not isinstance(attributes, list)
                or any(not isinstance(item, str) or not item.strip() for item in attributes)):
            raise ValueError(f"{field}.nodes[{index}].attributes must be an array of non-empty strings")
        nodes.append(Node(node_id, kind, frozenset(attributes)))
    edges = []
    for index, row in enumerate(edges_raw):
        if not isinstance(row, dict):
            raise ValueError(f"{field}.edges[{index}] must be an object")
        edges.append(Edge(
            _required_text(row.get("source"), f"{field}.edges[{index}].source"),
            _required_text(row.get("relation"), f"{field}.edges[{index}].relation"),
            _required_text(row.get("target"), f"{field}.edges[{index}].target"),
        ))
    world = World(tuple(nodes), tuple(edges))
    node_ids = [node.node_id for node in world.nodes]
    if len(node_ids) != len(set(node_ids)):
        raise ValueError(f"{field} contains duplicate node IDs")
    known = set(node_ids)
    if any(edge.source not in known or edge.target not in known for edge in world.edges):
        raise ValueError(f"{field} edges must reference nodes within the same split")
    return world


def _labels_from_dict(value: Any, world: World, field: str) -> dict[str, bool]:
    if not isinstance(value, dict) or not value:
        raise ValueError(f"{field} must be a non-empty object")
    known = {node.node_id for node in world.nodes}
    labels: dict[str, bool] = {}
    for node_id, label in value.items():
        if not isinstance(node_id, str) or node_id not in known:
            raise ValueError(f"{field} contains an unknown node ID: {node_id!r}")
        if type(label) is not bool:
            raise TypeError(f"{field} labels must be JSON booleans")
        labels[node_id] = label
    if set(labels.values()) != {False, True}:
        raise ValueError(f"{field} must contain both positive and negative examples")
    return labels


def validate_dataset(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict) or value.get("schema") != SCHEMA:
        raise ValueError(f"dataset schema must be {SCHEMA}")
    dataset_id = _required_text(value.get("dataset_id"), "dataset_id")
    source = value.get("source")
    if not isinstance(source, dict):
        raise ValueError("source provenance must be an object")
    provenance = {
        "name": _required_text(source.get("name"), "source.name"),
        "version": _required_text(source.get("version"), "source.version"),
        "license": _required_text(source.get("license"), "source.license"),
    }
    if source.get("url") is not None:
        provenance["url"] = _required_text(source.get("url"), "source.url")
    tasks_raw = value.get("tasks")
    if not isinstance(tasks_raw, list) or not tasks_raw:
        raise ValueError("tasks must be a non-empty array")
    tasks = []
    seen_task_ids = set()
    for index, row in enumerate(tasks_raw):
        field = f"tasks[{index}]"
        if not isinstance(row, dict):
            raise ValueError(f"{field} must be an object")
        task_id = _required_text(row.get("task_id"), f"{field}.task_id")
        if task_id in seen_task_ids:
            raise ValueError(f"duplicate task_id: {task_id}")
        seen_task_ids.add(task_id)
        train_world = _world_from_dict(row.get("train_world"), f"{field}.train_world")
        test_world = _world_from_dict(row.get("test_world"), f"{field}.test_world")
        train_ids = {node.node_id for node in train_world.nodes}
        test_ids = {node.node_id for node in test_world.nodes}
        if train_ids & test_ids:
            raise ValueError(f"{field} train/test node IDs overlap; use disjoint entities")
        train_labels = _labels_from_dict(row.get("train_labels"), train_world, f"{field}.train_labels")
        test_labels = _labels_from_dict(row.get("test_labels"), test_world, f"{field}.test_labels")
        tasks.append({
            "task_id": task_id,
            "train_world": train_world,
            "test_world": test_world,
            "train_labels": train_labels,
            "test_labels": test_labels,
        })
    return {"dataset_id": dataset_id, "source": provenance, "tasks": tuple(tasks)}


def evaluate_dataset(
    value: Any,
    *,
    max_path_depth: int = 2,
    max_features: int = 20_000,
    max_candidates: int = 100_000,
) -> dict[str, Any]:
    dataset = validate_dataset(value)
    reports = []
    aggregate = {"tp": 0, "tn": 0, "fp": 0, "fn": 0}
    learned_tasks = 0
    for task in dataset["tasks"]:
        learned = learn_conjunction(
            task["train_world"], task["train_labels"],
            max_path_depth=max_path_depth,
            max_features=max_features,
            max_candidates=max_candidates,
        )
        report: dict[str, Any] = {
            "task_id": task["task_id"],
            "learning_status": learned.status,
            "reason": learned.reason,
            "explored_candidates": learned.explored_candidates,
            "eligible_features": learned.eligible_features,
            "truncated": learned.truncated,
            "test_records": len(task["test_labels"]),
        }
        if learned.status != "found" or learned.rule is None:
            report.update({"coverage": 0.0, "accuracy": None, "precision": None, "recall": None})
            reports.append(report)
            continue
        learned_tasks += 1
        predictions = {
            node_id: learned.rule.matches(task["test_world"], node_id)
            for node_id in task["test_labels"]
        }
        labels = task["test_labels"]
        tp = sum(predictions[key] and label for key, label in labels.items())
        tn = sum(not predictions[key] and not label for key, label in labels.items())
        fp = sum(predictions[key] and not label for key, label in labels.items())
        fn = sum(not predictions[key] and label for key, label in labels.items())
        for key, amount in (("tp", tp), ("tn", tn), ("fp", fp), ("fn", fn)):
            aggregate[key] += amount
        total = len(labels)
        report.update({
            "coverage": 1.0,
            "root_type": learned.rule.root_type,
            "root_attribute": learned.rule.root_attribute,
            "rule_length": len(learned.rule.features),
            "accuracy": (tp + tn) / total,
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0,
            "confusion": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
        })
        reports.append(report)
    total_test = sum(item["test_records"] for item in reports)
    scored = sum(item["test_records"] for item in reports if item["coverage"] == 1.0)
    tp, tn, fp, fn = (aggregate[key] for key in ("tp", "tn", "fp", "fn"))
    return {
        "schema": "WISE.RelationalRuleDatasetEvaluation.v1",
        "dataset_id": dataset["dataset_id"],
        "source": dataset["source"],
        "tasks": len(reports),
        "learned_tasks": learned_tasks,
        "task_coverage": learned_tasks / len(reports),
        "test_records": total_test,
        "scored_test_records": scored,
        "record_coverage": scored / total_test if total_test else 0.0,
        "accuracy": (tp + tn) / scored if scored else None,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "confusion": aggregate,
        "task_reports": reports,
        "interpretation": (
            "Evaluation on externally supplied, provenance-declared graph tasks. "
            "Scores describe this dataset only and do not imply open-domain intelligence."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--max-path-depth", type=int, default=2)
    parser.add_argument("--max-features", type=int, default=20_000)
    parser.add_argument("--max-candidates", type=int, default=100_000)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    with args.dataset.open("r", encoding="utf-8") as handle:
        source = json.load(handle)
    result = evaluate_dataset(
        source,
        max_path_depth=args.max_path_depth,
        max_features=args.max_features,
        max_candidates=args.max_candidates,
    )
    rendered = json.dumps(result, indent=2, sort_keys=True)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
