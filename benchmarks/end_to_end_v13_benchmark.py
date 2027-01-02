from __future__ import annotations

import argparse
import json
import random
import resource
import time
from pathlib import Path

from wise_n.agent_v13 import EndToEndWISE, VerifiedMemory
from wise_n.contextual_grounding_v10 import ContextualLexicon
from wise_n.learner_adapters import ContextualLexiconAdapter
from wise_n.world import Edge, Node, World

ALIASES = {
    "attr:blue": ("blue", "cobalt", "azure", "cerulean"),
    "attr:red": ("red", "crimson", "scarlet", "ruby"),
    "attr:green": ("green", "emerald", "jade", "verdant"),
    "attr:silver": ("silver", "chrome", "metallic", "argent"),
    "attr:amber": ("amber", "golden", "yellow", "honey"),
    "type:stone": ("stone", "stones", "rock", "boulder"),
    "type:tree": ("tree", "trees", "oak", "cedar"),
    "type:device": ("device", "devices", "machine", "instrument"),
    "type:guardian": ("guardian", "guardians", "sentinel", "watchman"),
    "type:tower": ("tower", "towers", "spire", "beacon"),
    "rel:connected_to": ("touching", "linked", "joined", "connected"),
    "rel:protected_by": ("guarded", "shielded", "protected", "defended"),
    "rel:adjacent_to": ("beside", "adjacent", "neighboring", "nearby"),
}


def build_interpreter() -> ContextualLexiconAdapter:
    examples = []
    for label, words in ALIASES.items():
        for word in words:
            examples.extend([
                (word, label, f"dictionary example for {word}"),
                (word, label, f"another dictionary example for {word}"),
            ])
    return ContextualLexiconAdapter(ContextualLexicon(examples, min_support=2))


def make_world(
    rng: random.Random,
    base_attribute: str,
    constraints: list[tuple[str, str, str]],
    case_index: int,
) -> World:
    nodes: list[Node] = []
    edges: list[Edge] = []
    roots: list[str] = []
    attributes = ("blue", "red", "green", "silver", "amber")
    for index in range(48):
        node_id = f"case{case_index}-root-{index}"
        attribute = base_attribute if rng.random() < 0.75 else rng.choice(
            [item for item in attributes if item != base_attribute]
        )
        nodes.append(Node(node_id, "stone", frozenset({attribute})))
        if attribute == base_attribute:
            roots.append(node_id)

    for root_id in roots:
        for constraint_index, (relation, target_type, target_attribute) in enumerate(constraints):
            has_match = rng.random() < 0.42
            actual_attribute = target_attribute if has_match else rng.choice(
                [item for item in attributes if item != target_attribute]
            )
            target_id = f"{root_id}-{constraint_index}-{relation}-{target_type}-{target_attribute}"
            nodes.append(Node(target_id, target_type, frozenset({actual_attribute})))
            edges.append(Edge(root_id, relation, target_id))
            decoy_id = target_id + "-decoy"
            nodes.append(Node(decoy_id, target_type, frozenset({actual_attribute})))
            if rng.random() < 0.18:
                edges.append(Edge(root_id, relation, decoy_id))

    for index in range(12):
        nodes.append(Node(
            f"case{case_index}-noise-{index}",
            rng.choice(("tree", "device", "guardian", "tower")),
            frozenset({rng.choice(attributes)}),
        ))
    return World(tuple(nodes), tuple(edges))


def _peak_rss_mib() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 1024.0  # Linux reports KiB; workflow uses ubuntu-latest.


def run_benchmark(count: int, seed: int, shard: int, shard_count: int) -> dict:
    if count != 20:
        raise ValueError("the v1.3 matrix protocol requires exactly 20 tasks per shard")
    if shard_count < 1 or not 0 <= shard < shard_count:
        raise ValueError("shard must be within the configured shard range")
    rng = random.Random(seed + shard * 100_003)
    agent = EndToEndWISE(build_interpreter(), memory=VerifiedMemory(max_entries=count + 8))

    attr_labels = ("blue", "red", "green", "silver", "amber")
    relation_labels = ("connected_to", "protected_by", "adjacent_to")
    target_types = ("tree", "device", "guardian", "tower")
    candidates = [
        (relation, target_type, target_attribute)
        for relation in relation_labels
        for target_type in target_types
        for target_attribute in attr_labels
    ]
    rows = []
    signatures: set[str] = set()
    frame_exact = answer_exact = verified = 0
    started = time.perf_counter()

    for index in range(count):
        base_attribute = rng.choice(attr_labels)
        constraints = rng.sample(candidates, rng.choice((2, 3)))
        base_surface = rng.choice(ALIASES[f"attr:{base_attribute}"])
        root_surface = rng.choice(ALIASES["type:stone"])
        clauses = []
        for relation, target_type, target_attribute in constraints:
            relation_surface = rng.choice(ALIASES[f"rel:{relation}"])
            attribute_surface = rng.choice(ALIASES[f"attr:{target_attribute}"])
            type_surface = rng.choice(ALIASES[f"type:{target_type}"])
            clauses.append(f"{relation_surface} {attribute_surface} {type_surface}")
        instruction = f"Count {base_surface} {root_surface} " + " and ".join(clauses) + "."
        world = make_world(rng, base_attribute, constraints, shard * count + index)
        result = agent.solve(instruction, world)
        expected_ir = {
            "schema": "WISE.ConceptQuery.v1",
            "action": "count",
            "select": {"type": "stone", "attribute": base_attribute},
            "where_all": [
                {"relation": relation, "target_type": target_type,
                 "target_attribute": target_attribute}
                for relation, target_type, target_attribute in constraints
            ],
        }
        frame_ok = result.frame.task == expected_ir
        answer_ok = result.answer == result.expected
        frame_exact += int(frame_ok)
        answer_exact += int(answer_ok)
        verified += int(result.verified)
        signatures.add(json.dumps(expected_ir, sort_keys=True, separators=(",", ":")))
        rows.append({
            "case": shard * count + index,
            "instruction": instruction,
            "constraint_count": len(constraints),
            "semantic_frame_exact": frame_ok,
            "answer_match_independent_reference": answer_ok,
            "verified": result.verified,
            "memory_hit": result.memory_hit,
            "total_ms": result.total_ms,
        })

    replay_rng = random.Random(seed + shard * 100_003 + 900_001)
    replay_world = make_world(
        replay_rng, "blue",
        [("connected_to", "tree", "red"), ("protected_by", "guardian", "silver")],
        9_000_000 + shard,
    )
    replay_text = "Count cobalt stones linked to crimson trees and guarded by silver sentinels."
    agent.solve(replay_text, replay_world)
    replay = agent.solve(replay_text, replay_world)
    replay_verified = replay.verified and replay.memory_hit

    unknown_refused = False
    try:
        agent.solve("Count mauve stones touching red trees.", replay_world)
    except ValueError:
        unknown_refused = True

    return {
        "schema": "WISE.EndToEndBenchmarkShard.v1",
        "version": "WISE-N-v1.3",
        "seed": seed,
        "shard": shard,
        "shard_count": shard_count,
        "held_out_task_count": count,
        "complete_query_training_examples": 0,
        "lexical_training_examples": sum(len(words) * 2 for words in ALIASES.values()),
        "unique_semantic_task_compositions": len(signatures),
        "task_signatures": sorted(signatures),
        "task_scope": (
            "Previously unseen compositions of learned lexical primitives over fresh randomized "
            "relational Worlds. The grammar and primitive inventory are bounded; this does not test "
            "unseen primitive meanings or open-domain instruction understanding."
        ),
        "metrics": {
            "semantic_frame_exact": frame_exact / count,
            "answer_match_independent_reference": answer_exact / count,
            "verified_execution": verified / count,
            "memory_cache_replay_verified": replay_verified,
            "unknown_content_abstained": unknown_refused,
            "memory_entries": agent.memory.entry_count,
            "memory_serialized_bytes": agent.memory.serialized_size_bytes,
            "peak_process_rss_mib": _peak_rss_mib(),
            "mean_total_ms": sum(row["total_ms"] for row in rows) / len(rows),
            "elapsed_seconds": time.perf_counter() - started,
        },
        "cases": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1301)
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--shards", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run_benchmark(args.count, args.seed, args.shard, args.shards)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"shard": args.shard, "metrics": report["metrics"]}, indent=2))


if __name__ == "__main__":
    main()
