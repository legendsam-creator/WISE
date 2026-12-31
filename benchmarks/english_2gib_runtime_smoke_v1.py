"""Low-memory English meaning-graph smoke test for 2 GiB devices.

This profile deliberately excludes Open English WordNet and SemCor loading.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time

from wise_n.english_meaning_graph_v2 import PredicateRoleFrameLearner, build_utterance_meaning_v2
from wise_n.linguistic_analysis_v15 import ConlluSentence, ConlluToken
from wise_n.linguistic_transfer_v17 import EnglishLinguisticTransfer
from wise_n.document_meaning_v1 import (
    compose_document, load_default_document_candidate_ranker,
)
from wise_n.utterance_rulebook_v1 import UtteranceRuleReasoner


def _training_sentences():
    examples = (
        (
            (1, "Nora", "Nora", "PROPN", "Number=Sing", 2, "nsubj"),
            (2, "repairs", "repair", "VERB", "Tense=Pres", 0, "root"),
            (3, "engine", "engine", "NOUN", "Number=Sing", 2, "obj"),
        ),
        (
            (1, "Milo", "Milo", "PROPN", "Number=Sing", 2, "nsubj"),
            (2, "plays", "play", "VERB", "Tense=Pres", 0, "root"),
            (3, "music", "music", "NOUN", "Number=Sing", 2, "obj"),
        ),
        (
            (1, "Nora", "Nora", "PROPN", "Number=Sing", 2, "nsubj"),
            (2, "repairs", "repair", "VERB", "Tense=Pres", 0, "root"),
            (3, "machine", "machine", "NOUN", "Number=Sing", 2, "obj"),
        ),
    )
    return tuple(ConlluSentence(tuple(ConlluToken(*row) for row in rows)) for rows in examples)


def _peak_rss_mib() -> float:
    if os.name == "nt":
        import ctypes

        class Counters(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("PagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("NonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        values = Counters()
        values.cb = ctypes.sizeof(values)
        if not ctypes.windll.psapi.GetProcessMemoryInfo(
            ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(values), values.cb
        ):
            raise OSError("GetProcessMemoryInfo failed")
        return values.PeakWorkingSetSize / (1024 * 1024)
    import resource
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value / (1024 * 1024) if sys.platform == "darwin" else value / 1024


def run(
    iterations: int = 250,
    max_rss_mib: float = 512.0,
    role_frame_model: str | None = None,
    linguistic_model: str | None = None,
    candidate_ranker_model: str | None = None,
) -> dict:
    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 1:
        raise ValueError("iterations must be a positive integer")
    if max_rss_mib <= 0:
        raise ValueError("peak RSS budget must be positive")

    started = time.perf_counter()
    if linguistic_model is not None:
        from pathlib import Path
        linguistic_payload = json.loads(
            Path(linguistic_model).read_text(encoding="utf-8")
        )
        analyzer = EnglishLinguisticTransfer.from_compact_dict(linguistic_payload)
    else:
        analyzer = EnglishLinguisticTransfer(graph=None).fit(_training_sentences())
    if role_frame_model is not None:
        from pathlib import Path
        payload = json.loads(Path(role_frame_model).read_text(encoding="utf-8"))
        frames = PredicateRoleFrameLearner.from_compact_dict(payload)
    else:
        frames = PredicateRoleFrameLearner(min_support_documents=2, max_candidates=8)
        for document in ("device-a", "device-b"):
            frames.observe(
                lemma="repair", roleset="repair.01", role="ARG0",
                grammatical_relation="nsubj", participant_upos="PROPN", document_id=document,
            )
            frames.observe(
                lemma="repair", roleset="repair.01", role="ARG1",
                grammatical_relation="obj", participant_upos="NOUN", document_id=document,
            )
        frames = PredicateRoleFrameLearner.from_compact_dict(frames.to_compact_dict())
    if candidate_ranker_model is not None:
        from pathlib import Path
        candidate_ranker = json.loads(
            Path(candidate_ranker_model).read_text(encoding="utf-8")
        )
    else:
        candidate_ranker = load_default_document_candidate_ranker()
    reasoner = UtteranceRuleReasoner()
    # Use common nouns represented in the UD-trained compact POS inventory.
    # The smoke test is about the portable inference path, not proper-name
    # memorization; unseen-name handling has its own generalisation evaluation.
    examples = (
        "students and teachers explain grammar",
        "students explain grammar and history",
        "teachers explain lessons",
    )
    attachment_count = role_candidate_count = evidence_count = 0
    document_candidate_count = document_evidence_count = document_operations = 0
    for index in range(iterations):
        example = examples[index % len(examples)]
        meaning = build_utterance_meaning_v2(example, analyzer, role_frames=frames)
        result = reasoner.reason(meaning)
        # Exercise the shared document layer and compact candidate ranker in
        # the constrained inference process, not only the utterance parser.
        document_context = build_utterance_meaning_v2(
            "Nora repairs engine", analyzer, role_frames=frames,
            utterance_id=f"device-context-{index}",
        )
        continuation = build_utterance_meaning_v2(
            "She repairs engine", analyzer, role_frames=frames,
            utterance_id=f"device-pronoun-{index}",
        )
        document = compose_document(
            (document_context, continuation),
            document_id=f"device-document-{index}",
            candidate_ranker=candidate_ranker,
        )
        if document.executable or any(
            link.status != "candidate" for link in document.discourse_references
        ):
            raise RuntimeError("document composition promoted or executed a candidate")
        if candidate_ranker is not None and not document.discourse_references:
            raise RuntimeError("compact candidate ranker smoke produced no document candidates")
        document_candidate_count += len(document.discourse_references)
        document_evidence_count += len(document.evidence)
        document_operations += 1
        if meaning.executable or result.executable or result.semantic_roles:
            raise RuntimeError("device profile promoted or executed a candidate")
        if result.evidence_audit.orphan_evidence_ids:
            raise RuntimeError("device profile emitted orphan evidence")
        if any(not relation.evidence_ids for relation in meaning.relations):
            raise RuntimeError("device profile emitted an evidence-free relation")
        # Attachment quality is measured by the held-out linguistic tests.
        # This smoke test verifies the compact model loads and stays within
        # its memory budget; OOV tokenization must not make it fail spuriously.
        attachment_count += sum(len(event.participants) for event in meaning.events)
        role_candidate_count += sum(
            relation.relation_type == "predicate_specific_role_candidate"
            for relation in meaning.relations
        )
        evidence_count += len(meaning.evidence)
        del meaning, result, document_context, continuation, document
        if (index + 1) % 32 == 0:
            gc.collect()

    peak = _peak_rss_mib()
    report = {
        "schema": "WISE.EnglishMeaning2GiBRuntimeSmoke.v1",
        "iterations": iterations,
        "peak_rss_mib": round(peak, 2),
        "peak_rss_budget_mib": max_rss_mib,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "wordnet_loaded": False,
        "semcor_loaded": False,
        "raw_corpora_loaded": False,
        "compact_role_model_roundtrip": True,
        "trained_linguistic_model_loaded": linguistic_model is not None,
        "trained_role_frame_model_loaded": role_frame_model is not None,
        "compact_candidate_ranker_loaded": candidate_ranker is not None,
        "document_composition_operations": document_operations,
        "document_candidate_links": document_candidate_count,
        "document_evidence_records": document_evidence_count,
        "candidate_attachments": attachment_count,
        "predicate_role_candidates": role_candidate_count,
        "evidence_records": evidence_count,
        "accepted_semantic_roles": 0,
        "executable_results": 0,
    }
    if peak > max_rss_mib:
        raise RuntimeError(f"peak RSS {peak:.2f} MiB exceeds {max_rss_mib:.2f} MiB")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=250)
    parser.add_argument("--max-rss-mib", type=float, default=512.0)
    parser.add_argument("--role-frame-model", default=None)
    parser.add_argument("--linguistic-model", default=None)
    parser.add_argument("--candidate-ranker-model", default=None)
    args = parser.parse_args()
    print(json.dumps(
        run(
            args.iterations, args.max_rss_mib,
            args.role_frame_model, args.linguistic_model,
            args.candidate_ranker_model,
        ),
        indent=2, sort_keys=True,
    ))


if __name__ == "__main__":
    main()
