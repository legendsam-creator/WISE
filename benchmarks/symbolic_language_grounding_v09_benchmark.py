from __future__ import annotations

import json
import random
import resource
import statistics
import sys
import time
from pathlib import Path

from wise_n.data import make_examples
from wise_n.symbolic_grounding_v09 import SymbolicGrounder
from wise_n.system_v09 import WISENSymbolic


def query_signature(query) -> tuple:
    return (
        query.action,
        query.base_type,
        query.base_attribute,
        tuple(
            (c.relation, c.target_type, c.target_attribute)
            for c in query.constraints
        ),
    )


def main() -> None:
    seed = 20261230
    t0 = time.perf_counter()
    lexical_examples = SymbolicGrounder.default_training_examples(repeats=2)
    grounder = SymbolicGrounder.from_examples(lexical_examples, min_support=2)
    system = WISENSymbolic(grounder)
    fit_ms = (time.perf_counter() - t0) * 1000

    # Memorizer sees a small set of complete one/two-constraint queries. The
    # symbolic lexicon sees only individual word-to-primitive supervision.
    memo_examples = make_examples(
        240, seed=seed + 1, min_constraints=1, max_constraints=2
    )
    memorized = {query_signature(row.query) for row in memo_examples}
    tests = make_examples(
        1200, seed=seed + 2, min_constraints=3, max_constraints=4
    )

    parse_times: list[float] = []
    execute_times: list[float] = []
    exact_ir = 0
    answer_correct = 0
    verified = 0
    memorizer_accepts = 0
    failures: list[dict] = []
    for example in tests:
        try:
            result = system.solve(example.text, example.world)
            exact_ir += int(result.task_ir == example.query.to_task_ir())
            answer_correct += int(result.answer == example.expected)
            verified += int(result.verified)
            parse_times.append(result.parse_ms)
            execute_times.append(result.execute_ms)
            memorizer_accepts += int(query_signature(system.interpret(example.text)) in memorized)
            if result.task_ir != example.query.to_task_ir():
                failures.append({"text": example.text, "error": "TaskIR mismatch"})
            elif result.answer != example.expected:
                failures.append({"text": example.text, "error": "answer mismatch"})
        except Exception as exc:
            failures.append({
                "text": example.text,
                "error": f"{type(exc).__name__}: {exc}",
            })

    refusal_cases = [
        "explain quantum entanglement",
        "count mauve stone connected to red tree",
        "count blue stone connected to red tree through quantum",
    ]
    refusals = 0
    for text in refusal_cases:
        try:
            system.interpret(text)
        except ValueError:
            refusals += 1

    report = {
        "name": "WISE-N v0.9 symbolic language-to-TaskIR grounding",
        "seed": seed,
        "training": {
            "lexical_examples": len(lexical_examples),
            "primitive_word_labels": grounder.vocabulary_size,
            "full_query_examples_seen_by_lexicon": 0,
            "trainable_parameter_count": 0,
            "stored_lexicon_entries": grounder.storage_entries,
            "lexicon_fit_ms": fit_ms,
        },
        "test": {
            "examples": len(tests),
            "minimum_constraints": 3,
            "maximum_constraints": 4,
            "exact_taskir": exact_ir,
            "taskir_accuracy": exact_ir / len(tests),
            "answer_correct": answer_correct,
            "answer_accuracy": answer_correct / len(tests),
            "independently_verified": verified,
            "verification_rate": verified / len(tests),
            "mean_parse_ms": statistics.mean(parse_times) if parse_times else None,
            "p95_parse_ms": sorted(parse_times)[int(0.95 * (len(parse_times) - 1))] if parse_times else None,
            "mean_execute_ms": statistics.mean(execute_times) if execute_times else None,
            "failure_examples": failures[:10],
        },
        "baseline": {
            "memorized_full_query_signatures": len(memorized),
            "memorizer_test_accepts": memorizer_accepts,
            "memorizer_accept_rate": memorizer_accepts / len(tests),
            "note": "The exact-signature memorizer sees 1-2-constraint queries; v0.9 is tested on 3-4-constraint compositions.",
        },
        "safety_and_uncertainty": {
            "unsupported_or_malformed_requests": len(refusal_cases),
            "refused": refusals,
            "ambiguous_tokens_are_quarantined": True,
            "unknown_content_words_are_rejected": True,
            "unattached_recognised_primitives_are_rejected": True,
        },
        "resource": {
            "peak_process_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            "process_vmem_limit_mib": 2048,
            "numpy_loaded": "numpy" in sys.modules,
            "hardware": "hosted Linux x86-64 process; not physical Raspberry Pi",
            "measurement_caveat": "The CI virtual-memory cap is per-process and does not cap whole-device physical RAM.",
        },
        "limitations": [
            "This is supervised exact lexical association plus a controlled compositional grammar, not unrestricted natural-language understanding.",
            "The lexicon is trained from a fixed synthetic ontology with one-token aliases; it does not infer unseen word meanings from unlabelled context.",
            "The benchmark uses synthetic relational worlds and generated controlled-English templates.",
            "The exact-signature memorizer is a narrow composition baseline, not a strong semantic parser baseline.",
            "No neural model, embeddings, tokenizer model, or external LLM is used in this v0.9 execution path.",
            "Hosted process RSS and a per-process virtual-memory cap are not physical Raspberry Pi measurements.",
        ],
    }

    if exact_ir != len(tests) or answer_correct != len(tests) or verified != len(tests):
        raise AssertionError("v0.9 language grounding failed exact TaskIR or answer verification")
    if refusals != len(refusal_cases):
        raise AssertionError("v0.9 did not reject every unsupported request")
    if report["resource"]["numpy_loaded"]:
        raise AssertionError("symbolic v0.9 unexpectedly imported NumPy")

    output = Path("results/symbolic_language_grounding_v09_report.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
