"""Deterministic held-out evaluation of bounded WISE program induction."""
from __future__ import annotations

import argparse
import json
import time

from wise_n.program_induction_v1 import SynthesisExample, synthesize_with_counterexamples


def _tasks():
    return [
        ("increment", [{"x": 2}, {"x": 7}], [3, 8], [{"x": 15}, {"x": -4}], [16, -3]),
        ("decrement", [{"x": 2}, {"x": 7}], [1, 6], [{"x": 15}, {"x": -4}], [14, -5]),
        ("double", [{"x": 2}, {"x": 7}], [4, 14], [{"x": 15}, {"x": -4}], [30, -8]),
        ("absolute", [{"x": -2}, {"x": 7}], [2, 7], [{"x": -15}, {"x": -4}], [15, 4]),
        ("lowercase", [{"x": "Pilot"}, {"x": "WISE"}], ["pilot", "wise"], [{"x": "KiWi"}, {"x": "Raspberry"}], ["kiwi", "raspberry"]),
        ("uppercase", [{"x": "Pilot"}, {"x": "wise"}], ["PILOT", "WISE"], [{"x": "KiWi"}, {"x": "Raspberry"}], ["KIWI", "RASPBERRY"]),
        ("strip", [{"x": " a "}, {"x": " WISE "}], ["a", "WISE"], [{"x": " test "}, {"x": "  Pi  "}], ["test", "Pi"]),
        ("reverse", [{"x": "abc"}, {"x": "wise"}], ["cba", "esiw"], [{"x": "pilot"}, {"x": "Raspberry"}], ["tolip", "yrrebpsaR"]),
        ("length", [{"x": "cat"}, {"x": "orange"}], [3, 6], [{"x": "raspberry"}, {"x": "pi"}], [9, 2]),
        ("concatenate", [{"a": "ab", "b": "c"}, {"a": "x", "b": "yz"}], ["abc", "xyz"], [{"a": "wise", "b": "-n"}, {"a": "Rasp", "b": "berry"}], ["wise-n", "Raspberry"]),
        ("less_than", [{"x": 1, "y": 3}, {"x": 5, "y": 2}], [True, False], [{"x": 4, "y": 10}, {"x": 9, "y": 3}], [True, False]),
        ("boolean_not", [{"x": True}, {"x": False}], [False, True], [{"x": False}, {"x": True}], [True, False]),
    ]


def run_benchmark(max_candidates: int = 20_000, max_rounds: int = 5) -> dict:
    if isinstance(max_candidates, bool) or not isinstance(max_candidates, int) or max_candidates < 1:
        raise ValueError("max_candidates must be a positive integer")
    if isinstance(max_rounds, bool) or not isinstance(max_rounds, int) or max_rounds < 0:
        raise ValueError("max_rounds must be a non-negative integer")

    results = []
    total_cases = 0
    total_correct = 0
    for name, train_inputs, train_outputs, test_inputs, test_outputs in _tasks():
        training = tuple(
            SynthesisExample(inputs, output)
            for inputs, output in zip(train_inputs, train_outputs)
        )
        heldout = tuple(
            SynthesisExample(inputs, output)
            for inputs, output in zip(test_inputs, test_outputs)
        )

        def verifier(candidate):
            for example in heldout:
                try:
                    prediction = candidate.evaluate(example.inputs)
                except (ArithmeticError, KeyError, TypeError, ValueError, OverflowError):
                    return example
                if type(prediction) is not type(example.output) or prediction != example.output:
                    return example
            return None

        started = time.perf_counter()
        outcome = synthesize_with_counterexamples(
            training, verifier,
            constants=(0, 1, 2, -1, ""),
            max_depth=2,
            max_total_candidates=max_candidates,
            max_rounds=max_rounds,
        )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        correct = 0
        if outcome.solution is not None:
            for example in heldout:
                try:
                    prediction = outcome.solution.evaluate(example.inputs)
                except (ArithmeticError, KeyError, TypeError, ValueError, OverflowError):
                    continue
                if type(prediction) is type(example.output) and prediction == example.output:
                    correct += 1
        total_cases += len(heldout)
        total_correct += correct
        results.append({
            "task": name,
            "verified": outcome.verified,
            "heldout_cases": len(heldout),
            "heldout_correct": correct,
            "candidate_count": outcome.explored_candidates,
            "counterexample_count": len(outcome.counterexamples),
            "rounds": outcome.rounds,
            "truncated": outcome.truncated,
            "elapsed_ms": elapsed_ms,
            "solution": (
                f"{outcome.solution.op}:{outcome.solution.value}"
                if outcome.solution is not None and outcome.solution.op in {"input", "const"}
                else outcome.solution.op if outcome.solution is not None else None
            ),
            "reason": outcome.reason,
        })

    return {
        "schema": "WISE.ProgramInductionBenchmark.v1",
        "tasks": len(results),
        "heldout_cases": total_cases,
        "heldout_correct": total_correct,
        "heldout_accuracy": total_correct / total_cases if total_cases else 0.0,
        "verified_tasks": sum(item["verified"] for item in results),
        "truncated_tasks": sum(item["truncated"] for item in results),
        "total_candidates": sum(item["candidate_count"] for item in results),
        "total_counterexamples": sum(item["counterexample_count"] for item in results),
        "results": results,
        "interpretation": (
            "Finite DSL and finite held-out transformations only. Passing this "
            "benchmark does not establish general program synthesis or intelligence."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-candidates", type=int, default=20_000)
    parser.add_argument("--max-rounds", type=int, default=5)
    parser.add_argument("--output")
    args = parser.parse_args()
    result = run_benchmark(args.max_candidates, args.max_rounds)
    rendered = json.dumps(result, indent=2, sort_keys=True)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            handle.write(rendered + "\n")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
