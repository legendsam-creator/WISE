from __future__ import annotations

import argparse
import json
import random
import resource
import time
from collections import defaultdict
from pathlib import Path

from wise_n.contextual_grounding_v10 import ContextualLexicon
from wise_n.logic_query_v14 import LogicQueryAgent, LogicQueryInterpreter
from wise_n.world import Edge, Node, World
from wise_n.agent_v13 import VerifiedMemory

ROWS = {
    "attr:secure": ("secure", "protected"),
    "attr:active": ("active", "online"),
    "attr:available": ("available", "ready"),
    "attr:offline": ("offline", "disconnected"),
    "attr:powered": ("powered", "energized"),
    "attr:accessible": ("accessible", "reachable"),
    "attr:serviceable": ("serviceable", "maintained"),
    "attr:certified": ("certified", "approved"),
    "type:lab": ("lab", "laboratory", "laboratories"),
    "type:device": ("device", "devices", "machine", "machines"),
    "type:sensor": ("sensor", "sensors"),
    "type:gateway": ("gateway", "gateways"),
    "type:technician": ("technician", "technicians", "engineer", "engineers"),
    "type:classroom": ("classroom", "classrooms"),
    "type:aircraft": ("aircraft", "plane", "planes"),
    "type:engine": ("engine", "engines"),
    "type:hangar": ("hangar", "hangars"),
    "type:runway": ("runway", "runways"),
    "rel:connected_to": ("connected", "linked", "attached"),
    "rel:monitored_by": ("monitored", "observed"),
    "rel:maintained_by": ("serviced",),
    "rel:located_in": ("located", "housed"),
    "rel:powered_by": ("supplied", "driven"),
    "rel:inspected_by": ("inspected", "checked"),
    "rel:adjacent_to": ("adjacent", "neighboring"),
}

RELATION_SURFACE = {
    "connected_to": "linked",
    "monitored_by": "monitored",
    "maintained_by": "serviced",
    "located_in": "housed",
    "powered_by": "supplied",
    "inspected_by": "inspected",
    "adjacent_to": "adjacent",
}
ATTR_SURFACE = {label.removeprefix("attr:"): values[0] for label, values in ROWS.items() if label.startswith("attr:")}
TYPE_SURFACE = {label.removeprefix("type:"): values[0] for label, values in ROWS.items() if label.startswith("type:")}

DOMAINS = {
    "campus": {
        "root_type": ("lab", "device", "classroom"),
        "root_attr": {"lab": "secure", "device": "powered", "classroom": "accessible"},
        "relations": {
            "connected_to": ("sensor", "gateway"),
            "monitored_by": ("technician",),
            "maintained_by": ("technician",),
            "located_in": ("classroom", "lab"),
            "adjacent_to": ("classroom", "lab"),
        },
    },
    "aviation": {
        "root_type": ("aircraft",),
        "root_attr": {"aircraft": "serviceable"},
        "relations": {
            "powered_by": ("engine",),
            "inspected_by": ("technician",),
            "located_in": ("hangar", "runway"),
            "connected_to": ("sensor",),
            "adjacent_to": ("hangar", "runway"),
        },
    },
}
TARGET_ATTRS = ("secure", "active", "available", "offline", "powered", "accessible", "serviceable", "certified")


def build_agent(shard_capacity: int = 64) -> LogicQueryAgent:
    examples = []
    for label, surfaces in ROWS.items():
        for surface in surfaces:
            examples.extend([
                (surface, label, f"technical glossary entry for {surface}"),
                (surface, label, f"independent technical definition of {surface}"),
            ])
    lexicon = ContextualLexicon(examples, min_support=2)
    return LogicQueryAgent(
        LogicQueryInterpreter(lexicon),
        memory=VerifiedMemory(max_entries=shard_capacity),
    )


def choose_predicates(domain: str, rng: random.Random):
    relation_types = DOMAINS[domain]["relations"]
    relations = rng.sample(list(relation_types), 2)
    predicates = []
    for relation in relations:
        target_type = rng.choice(relation_types[relation])
        predicates.append({
            "relation": relation,
            "target_type": target_type,
            "target_attribute": rng.choice(TARGET_ATTRS),
        })
    return predicates


def make_instruction(domain: str, action: str, root_attr: str, root_type: str,
                     predicates: list[dict], mode: str, style: str) -> str:
    phrases = [
        f"{RELATION_SURFACE[pred['relation']]} {ATTR_SURFACE[pred['target_attribute']]} {TYPE_SURFACE[pred['target_type']]}"
        for pred in predicates
    ]
    if mode == "and":
        connector = " and "
    elif mode == "or":
        connector = " or "
    else:
        connector = " and not "
    body = f"{ATTR_SURFACE[root_attr]} {TYPE_SURFACE[root_type]} {phrases[0]}{connector}{phrases[1]}"
    if action == "count":
        prefix = {"direct": "Count", "question": "How many", "number": "What number of"}[style]
    elif action == "list":
        prefix = {"direct": "List", "question": "Show me", "number": "Return"}[style]
    else:
        prefix = {"direct": "Are there any", "question": "Is there a", "number": "Check if there are"}[style]
    return f"{prefix} {body}."


def make_world(rng: random.Random, domain: str, root_type: str, root_attr: str,
               predicates: list[dict], case_id: int) -> World:
    nodes: list[Node] = []
    edges: list[Edge] = []
    other_attrs = [item for item in TARGET_ATTRS if item != root_attr]
    root_ids = []
    for idx in range(26):
        node_id = f"{domain}-{case_id}-root-{idx}"
        selected_attr = root_attr if rng.random() < 0.78 else rng.choice(other_attrs)
        nodes.append(Node(node_id, root_type, frozenset({selected_attr})))
        if selected_attr == root_attr:
            root_ids.append(node_id)

    for root_id in root_ids:
        for position, predicate in enumerate(predicates):
            correct = rng.random() < 0.48
            target_attr = (
                predicate["target_attribute"] if correct
                else rng.choice([item for item in TARGET_ATTRS if item != predicate["target_attribute"]])
            )
            target_id = f"{root_id}-target-{position}"
            nodes.append(Node(target_id, predicate["target_type"], frozenset({target_attr})))
            edges.append(Edge(root_id, predicate["relation"], target_id))
            distractor_id = f"{target_id}-decoy"
            distractor_attr = rng.choice(TARGET_ATTRS)
            nodes.append(Node(distractor_id, predicate["target_type"], frozenset({distractor_attr})))
    for idx in range(10):
        kind = rng.choice(tuple(TYPE_SURFACE))
        attr = rng.choice(TARGET_ATTRS)
        nodes.append(Node(f"{domain}-{case_id}-noise-{idx}", kind, frozenset({attr})))
    return World(tuple(nodes), tuple(edges))


def _peak_rss_mib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def run_shard(count: int, seed: int, shard: int, shard_count: int) -> dict:
    if count != 20 or shard_count < 1 or not 0 <= shard < shard_count:
        raise ValueError("v1.4 requires 20 tasks per valid shard")
    rng = random.Random(seed + shard * 1_000_003)
    agent = build_agent(count + 8)
    per_domain = defaultdict(lambda: {"count": 0, "frame_exact": 0, "verified": 0, "reference_match": 0})
    cases = []
    signatures = set()
    frame_exact = verified = reference_match = 0
    mode_correct = defaultdict(lambda: {"count": 0, "verified": 0})
    started = time.perf_counter()

    for index in range(count):
        global_index = shard * count + index
        domain = "campus" if global_index % 2 == 0 else "aviation"
        config = DOMAINS[domain]
        root_type = rng.choice(config["root_type"])
        root_attr = config["root_attr"][root_type]
        predicates = choose_predicates(domain, rng)
        mode = ("and", "or", "none")[global_index % 3]
        action = ("count", "list", "exists")[global_index % 3]
        style = ("direct", "question", "number")[rng.randrange(3)]
        instruction = make_instruction(domain, action, root_attr, root_type, predicates, mode, style)
        world = make_world(rng, domain, root_type, root_attr, predicates, global_index)
        result = agent.solve(instruction, world)

        where = {
            "all": predicates if mode == "and" else ([predicates[0]] if mode == "none" else []),
            "any": predicates if mode == "or" else [],
            "none": [predicates[1]] if mode == "none" else [],
        }
        expected_task = {
            "schema": "WISE.LogicQuery.v1",
            "action": action,
            "select": {"type": root_type, "attribute": root_attr},
            "where": where,
        }
        exact = result.frame.task == expected_task
        matches = result.answer == result.expected
        frame_exact += int(exact)
        reference_match += int(matches)
        verified += int(result.verified)
        per_domain[domain]["count"] += 1
        per_domain[domain]["frame_exact"] += int(exact)
        per_domain[domain]["verified"] += int(result.verified)
        per_domain[domain]["reference_match"] += int(matches)
        mode_correct[mode]["count"] += 1
        mode_correct[mode]["verified"] += int(result.verified)
        signatures.add(json.dumps(expected_task, sort_keys=True, separators=(",", ":")))
        cases.append({
            "case": global_index,
            "domain": domain,
            "mode": mode,
            "action": action,
            "instruction": instruction,
            "semantic_frame_exact": exact,
            "reference_match": matches,
            "verified": result.verified,
            "memory_hit": result.memory_hit,
            "total_ms": result.total_ms,
        })

    unknown_abstained = False
    try:
        agent.solve(
            "Count secure microreactors linked to active sensors.",
            make_world(rng, "campus", "lab", "secure",
                       [{"relation":"connected_to","target_type":"sensor","target_attribute":"active"}],
                       99_000_000 + shard),
        )
    except ValueError:
        unknown_abstained = True

    return {
        "schema": "WISE.LogicGeneralisationShard.v1",
        "version": "WISE-N-v1.4",
        "seed": seed,
        "shard": shard,
        "shard_count": shard_count,
        "held_out_task_count": count,
        "complete_query_training_examples": 0,
        "lexical_training_examples": sum(len(values) * 2 for values in ROWS.values()),
        "distinct_semantic_compositions": len(signatures),
        "task_scope": (
            "Held-out boolean combinations and instruction styles in campus-infrastructure and "
            "aviation-maintenance graph domains. The primitive lexical associations are supervised; "
            "complete instructions are not used for training. The task generator is project-authored."
        ),
        "metrics": {
            "semantic_frame_exact": frame_exact / count,
            "reference_answer_match": reference_match / count,
            "verified_execution": verified / count,
            "unknown_concept_abstained": unknown_abstained,
            "memory_entries": agent.memory.entry_count,
            "memory_serialized_bytes": agent.memory.serialized_size_bytes,
            "peak_process_rss_mib": _peak_rss_mib(),
            "mean_total_ms": sum(case["total_ms"] for case in cases) / count,
            "elapsed_seconds": time.perf_counter() - started,
            "per_domain": dict(per_domain),
            "per_logic_mode": dict(mode_correct),
        },
        "cases": cases,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1401)
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--shards", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run_shard(args.count, args.seed, args.shard, args.shards)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"shard": args.shard, "metrics": report["metrics"]}, indent=2))


if __name__ == "__main__":
    main()
