"""Loom v0.1 benchmark: run the nine design-doc checks and write a report.

This is a prototype on small synthetic tasks. It does not claim general
intelligence. Break conditions are recorded in the report, never hidden.
"""
from __future__ import annotations

import json
import resource
import sys
from pathlib import Path

from wise_n.loom_v01_checks import run_all


def main() -> None:
    results = run_all()
    failures = [item["name"] for item in results if not item["pass"]]
    breaks = [item["name"] for item in results if item["break"]]
    summary = {
        "total": len(results),
        "passed": sum(1 for item in results if item["pass"]),
        "failed": failures,
        "broken": breaks,
    }
    report = {
        "name": "WISE-N Loom v0.1 prototype checks",
        "status": "prototype on synthetic tasks; not general intelligence",
        "summary": summary,
        "resource": {
            "peak_process_rss_mib": round(
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 2
            ),
            "hardware": "hosted Linux x86-64 process; not a physical 2 GiB device",
        },
        "checks": results,
        "limitations": [
            "All worlds are small synthetic graphs with a fixed three-kind, four-attribute, three-relation ontology; only words, worlds and concept specs are randomized.",
            "Flat-memory growth is measured in fresh x86-64 Linux processes, not on a physical 2 GiB device.",
            "The isolation check applies RLIMIT_AS=2 GiB to one process, not a whole-device memory cap.",
            "The colony operates on a lexical decision-list language, not arbitrary programs.",
            "The fuzzy layer has no large memory-mapped corpus; it stays small on purpose.",
            "A compact prebuilt neural model baseline was not run: no local checkpoint is available offline.",
            "WISE v1.0 is recorded as not applicable for labeled-graph concept, forgetting, transfer and surprise tests because it has no graph concept learner.",
            "No neural language front end or real corpus was added.",
            "Passing these checks is evidence for a prototype, not evidence of general intelligence.",
        ],
    }
    output = Path("results/loom_v01_report.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "summary": summary,
        "report": str(output),
        "peak_process_rss_mib": report["resource"]["peak_process_rss_mib"],
    }, indent=2))
    if failures or breaks:
        raise AssertionError(f"Loom checks failed={failures} broken={breaks}")


if __name__ == "__main__":
    main()
