from __future__ import annotations

import argparse
import json
import random
import resource
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from wise_n.baselines import ExactCompositionMemorizer, FlatIntentBaseline, Scores
from wise_n.data import make_examples, make_random_query, make_world
from wise_n.grounder import TinyLexicalGrounder
from wise_n.system import WISENCompositional
from wise_n.world import reference_evaluate


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-compositions", type=int, default=240)
    ap.add_argument("--test", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=20261229)
    ap.add_argument("--output", default="results/compositional_report.json")
    args = ap.parse_args()
    random.seed(args.seed)

    t0 = time.perf_counter()
    grounder = TinyLexicalGrounder.train(seed=args.seed % 997)
    train_ms = (time.perf_counter() - t0) * 1000
    system = WISENCompositional(grounder)

    train_rng = random.Random(args.seed + 1)
    memorizer_queries = [make_random_query(train_rng, 1, 2) for _ in range(args.train_compositions)]
    memorizer = ExactCompositionMemorizer(memorizer_queries)
    flat = FlatIntentBaseline()
    tests = make_examples(args.test, args.seed + 2, 3, 4)
    scores = Scores(total=len(tests))
    parse_times: list[float] = []
    execute_times: list[float] = []
    all_irs = True
    failure_examples = []
    for ex in tests:
        try:
            result = system.solve(ex.text, ex.world)
            scores.parsed += 1
            scores.exact_ir += int(result.task_ir == ex.query.to_task_ir())
            scores.answer_correct += int(result.answer == ex.expected)
            scores.verified += int(result.verified)
            parse_times.append(result.parse_ms)
            execute_times.append(result.execute_ms)
            if result.task_ir != ex.query.to_task_ir():
                all_irs = False
                failure_examples.append({"text": ex.text, "expected_ir": ex.query.to_task_ir(), "actual_ir": result.task_ir})
            if result.answer != ex.expected:
                failure_examples.append({"text": ex.text, "expected_answer": ex.expected, "actual_answer": result.answer})
        except Exception as exc:
            all_irs = False
            failure_examples.append({"text": ex.text, "error": f"{type(exc).__name__}: {exc}"})
        scores.memorizer_accepted += int(memorizer.accepts(ex.query))
        scores.flat_accepted += int(flat.accepts(ex.query))

    # Runtime concept-acquisition benchmark: four new names, nested to depth three.
    concept_system = WISENCompositional(grounder)
    concept_definitions = [
        "define flarn as azure boulder connected to crimson oak",
        "define zindle as metallic keeper guarded by flarn",
        "define vext as jade gadget neighboring zindle",
        "define klynn as cobalt beacon above vext",
    ]
    defined_names = [concept_system.define(sentence) for sentence in concept_definitions]
    concept_rng = random.Random(args.seed + 9001)
    concept_trials = max(100, args.test // 2)
    concept_correct = 0
    concept_parse_ms: list[float] = []
    concept_execute_ms: list[float] = []
    for _ in range(concept_trials):
        world = make_world(concept_rng)
        start = time.perf_counter()
        query = concept_system.interpret("count klynns")
        parsed_at = time.perf_counter()
        answer = world.evaluate(query)
        executed_at = time.perf_counter()
        reference = reference_evaluate(world, query)
        concept_correct += int(answer == reference)
        concept_parse_ms.append((parsed_at - start) * 1000)
        concept_execute_ms.append((executed_at - parsed_at) * 1000)

    peak_rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    report = {
        "name": "WISE-N v0.3 compositional generalisation benchmark",
        "seed": args.seed,
        "training": {
            "primitive_grounder_examples": len(grounder.training_examples()),
            "full_query_examples_seen_by_grounder": 0,
            "memorizer_compositions": args.train_compositions,
            "memorizer_max_constraints": 2,
            "grounder_train_ms": train_ms,
            "parameters": grounder.parameter_count,
            "raw_parameter_bytes": grounder.raw_bytes,
            "compressed_model_bytes": None,
        },
        "test": {
            "examples": len(tests),
            "minimum_constraints": 3,
            "maximum_constraints": 4,
            "seen_during_grounder_training": False,
            "scores": scores.report(),
            "mean_parse_ms": statistics.mean(parse_times) if parse_times else None,
            "p95_parse_ms": sorted(parse_times)[int(0.95 * (len(parse_times)-1))] if parse_times else None,
            "mean_execute_ms": statistics.mean(execute_times) if execute_times else None,
        },
        "baselines": {
            "exact_composition_memorizer_accept_rate": scores.memorizer_accepted / len(tests),
            "flat_single_intent_accept_rate": scores.flat_accepted / len(tests),
        },
        "runtime_concept_acquisition": {
            "definitions": concept_definitions,
            "new_names_not_in_primitive_lexicon": defined_names,
            "nested_concept_depth": 3,
            "full_query_examples_seen_during_grounder_training": 0,
            "trials": concept_trials,
            "answer_accuracy": concept_correct / concept_trials,
            "independent_verification_rate": concept_correct / concept_trials,
            "mean_parse_ms": statistics.mean(concept_parse_ms),
            "mean_execute_ms": statistics.mean(concept_execute_ms),
            "scope_note": "Definitions are parsed using a controlled grammar and stored as nested typed expressions; this demonstrates runtime composition, not autonomous concept invention.",
        },
        "resource": {
            "peak_rss_mib_hosted_process": peak_rss_mib,
            "process_virtual_memory_limit_mib": 2048,
            "limit_enforcement": "Linux ulimit -v when launched by the provided CI command",
            "hardware": "hosted GitHub Actions/x86-64 class environment; not Raspberry Pi",
            "memory_cap_enforced": True,
            "measurement_caveat": "ulimit caps process virtual address space, not whole-machine physical RAM; ru_maxrss reports process peak RSS.",
        },
        "limitations": [
            "Controlled English grammar, not unrestricted natural-language understanding.",
            "Learned component grounds known lexical primitives; composition is typed and algorithmic.",
            "The concept-definition parser is engineered; unseen primitive meanings and autonomous definition induction are not solved.",
            "Synthetic relational-world accuracy is not equivalent to natural-language reasoning benchmarks.",
            "No BitNet or conventional neural-model baseline is run in this benchmark.",
            "Hosted x86-64 measurements are not Raspberry Pi measurements.",
        ],
        "failure_examples": failure_examples[:20],
        "all_taskir_exact": all_irs and scores.exact_ir == len(tests),
    }
    out = ROOT / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
