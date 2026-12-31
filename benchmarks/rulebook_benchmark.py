"""Accuracy, coverage gaps and search cost of the saved rulebook."""

from __future__ import annotations

import json
import random
import resource
import time
from pathlib import Path

from wise_n.data import make_random_query, make_world
from wise_n.robust_data_v06 import make_heldout_composition_dataset
from wise_n.rules_bridge import answer_with_rules, world_facts
from wise_n.rules_engine import Rulebook, parse_facts
from wise_n.world import reference_evaluate


def house(items: int) -> set:
    """Carry every parcel from the hall to the study."""
    text = "agent(robot). at(robot, hall). hand_free(robot). joins(d1, hall, study)."
    text += "".join(f"at(p{i}, hall). portable(p{i})." for i in range(items))
    return parse_facts(text)


def main() -> None:
    rng = random.Random(11)
    agree = 0
    for _ in range(1000):
        query, world = make_random_query(rng, 1, 4), make_world(rng)
        agree += answer_with_rules(world, query) == reference_evaluate(world, query)

    concepts = Rulebook.load("wise_concepts")
    held_out = make_heldout_composition_dataset(repetitions_per_state=320)
    started = time.perf_counter()
    correct = sum(
        (("accepted", x.node_id) in concepts.infer(world_facts(x.world)).facts) == x.positive
        for x in held_out
    )
    concept_ms = (time.perf_counter() - started) * 1000 / len(held_out)

    book = Rulebook.load()
    search = []
    for items in (1, 2, 3, 4, 6, 8):
        goal = ", ".join(f"at(p{i}, study)" for i in range(items))
        for shortest in (True, False):
            started = time.perf_counter()
            plan = book.plan(goal, house(items), max_states=3000, shortest=shortest)
            search.append({
                "parcels": items, "mode": "shortest" if shortest else "goal_directed",
                "status": plan.status, "steps": len(plan.steps),
                "states": plan.states_expanded,
                "seconds": round(time.perf_counter() - started, 2),
            })

    report = {
        "rulebook": {"rules": len(book.rules), "actions": len(book.actions)},
        "query_agreement": {"correct": agree, "total": 1000},
        "saved_concepts": {"correct": correct, "total": len(held_out), "mean_ms": concept_ms,
                           "training_examples": 0},
        "search_cost": search,
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "note": "The rules and these tasks have the same author; this is not an independent test.",
    }
    out = Path("results/rulebook_report.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
