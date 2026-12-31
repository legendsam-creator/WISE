"""Component-level memory smoke for WISE's MRS/DRS projections.

This intentionally measures only the derived projection layer over small,
already-built meaning graphs. It is not a full WISE runtime acceptance test.
"""
from __future__ import annotations

import argparse
import json
import resource
import tracemalloc

from wise_n.document_meaning_v1 import compose_document
from wise_n.mrs_drs_v1 import build_drs, build_mrs
from wise_n.utterance_meaning_v1 import (
    EventFrame,
    MeaningEvidence,
    MeaningMention,
    PredicateNode,
    RoleAssignment,
    UtteranceMeaning,
)


def _utterance(uid: str, text: str, subject: str, predicate: str) -> UtteranceMeaning:
    subject_start = text.index(subject)
    predicate_start = text.index(predicate)
    subject_id = f"{uid}-subject"
    predicate_mention_id = f"{uid}-predicate-mention"
    predicate_id = f"{uid}-predicate"
    event_id = f"{uid}-event"
    evidence = (
        MeaningEvidence(
            f"{uid}-subject-evidence", "token_analysis", f"surface={subject}",
            "MRS/DRS component smoke", confidence=None,
            start=subject_start, end=subject_start + len(subject),
        ),
        MeaningEvidence(
            f"{uid}-predicate-evidence", "token_analysis", f"surface={predicate}",
            "MRS/DRS component smoke", confidence=None,
            start=predicate_start, end=predicate_start + len(predicate),
        ),
        MeaningEvidence(
            f"{uid}-role-evidence", "grammatical_argument", "relation=nsubj",
            "MRS/DRS component smoke", confidence=None,
            start=subject_start, end=subject_start + len(subject),
        ),
        MeaningEvidence(
            f"{uid}-event-evidence", "event_candidate", f"predicate={predicate}",
            "MRS/DRS component smoke", confidence=None,
            start=predicate_start, end=predicate_start + len(predicate),
        ),
    )
    return UtteranceMeaning(
        utterance_id=uid,
        text=text,
        mentions=(
            MeaningMention(
                subject_id, subject, subject_start, subject_start + len(subject),
                mention_type="entity", grounding_status="unresolved",
                evidence_ids=(f"{uid}-subject-evidence",),
            ),
            MeaningMention(
                predicate_mention_id, predicate, predicate_start,
                predicate_start + len(predicate), mention_type="predicate",
                grounding_status="not_required",
                evidence_ids=(f"{uid}-predicate-evidence",),
            ),
        ),
        predicates=(
            PredicateNode(
                predicate_id, predicate.casefold(),
                mention_id=predicate_mention_id,
                status="unresolved",
                evidence_ids=(f"{uid}-predicate-evidence",),
            ),
        ),
        events=(
            EventFrame(
                event_id, predicate_id,
                (RoleAssignment(
                    subject_id, "unresolved", "nsubj",
                    evidence_ids=(f"{uid}-role-evidence",),
                ),),
                claim_status="hypothesized",
                status="candidate",
                evidence_ids=(f"{uid}-event-evidence",),
            ),
        ),
        evidence=evidence,
    )


def run(iterations: int, rss_cap_mib: float) -> dict:
    first = _utterance("u1", "Ruth arrived.", "Ruth", "arrived")
    second = _utterance("u2", "She waited.", "She", "waited")
    document = compose_document((first, second), document_id="mrs-drs-smoke")

    tracemalloc.start()
    mrs_predications = 0
    drs_conditions = 0
    for _ in range(iterations):
        first_mrs = build_mrs(first)
        second_mrs = build_mrs(second)
        drs = build_drs(document)
        if first_mrs.executable or second_mrs.executable or drs.executable:
            raise RuntimeError("meaning projections must remain non-executable")
        if any(link.status != "candidate" for link in document.discourse_references):
            raise RuntimeError("discourse references must remain candidates")
        mrs_predications += len(first_mrs.predications) + len(second_mrs.predications)
        drs_conditions += len(drs.conditions)
    _current, allocation_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # Linux reports ru_maxrss in KiB.
    peak_rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    report = {
        "schema": "WISE.MRS_DRS.ComponentSmoke.v1",
        "iterations": iterations,
        "mrs_predications_total": mrs_predications,
        "drs_conditions_total": drs_conditions,
        "candidate_discourse_links": len(document.discourse_references),
        "automatic_identity_merges": 0,
        "executable_outputs": 0,
        "python_tracemalloc_peak_mib": round(allocation_peak / (1024.0 * 1024.0), 3),
        "process_peak_rss_mib": round(peak_rss_mib, 3),
        "rss_cap_mib": rss_cap_mib,
        "component_smoke_only": True,
        "full_runtime_2gib_acceptance": False,
    }
    if peak_rss_mib > rss_cap_mib:
        raise RuntimeError(
            f"MRS/DRS component peak RSS {peak_rss_mib:.2f} MiB "
            f"exceeds {rss_cap_mib:.2f} MiB cap"
        )
    if mrs_predications <= 0 or drs_conditions <= 0:
        raise RuntimeError("projection smoke generated no semantic structures")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=250)
    parser.add_argument("--rss-cap-mib", type=float, default=512.0)
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error("--iterations must be positive")
    if args.rss_cap_mib <= 0:
        parser.error("--rss-cap-mib must be positive")
    print(json.dumps(run(args.iterations, args.rss_cap_mib), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
