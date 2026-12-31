"""End-to-end human-written instruction meaning evaluation on MASSIVE 1.1.

Official train documents fit the learner, official validation calibrates selective
thresholds, and the official test split is evaluated once. No raw utterances are
written to the report or uploaded as artifacts.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

from benchmarks.massive_v11_benchmark import (
    DATASET,
    REVISION,
    load_split,
)
from wise_n.human_instruction_meaning_v1 import (
    HumanInstructionMeaningLearner,
    InstructionMeaningReasoner,
)
from wise_n.sparse_language_v11 import extract_slot_mentions

RESULT_PATH = Path("results/massive_instruction_meaning_v1.json")


def _predicted_slots(meaning) -> set[tuple[int, int, str]]:
    mentions = {item.mention_id: item for item in meaning.mentions}
    output = set()
    for event in meaning.events:
        for participant in event.participants:
            if not participant.semantic_role.startswith("slot:"):
                continue
            mention = mentions[participant.mention_id]
            output.add((
                mention.start,
                mention.end,
                participant.semantic_role.removeprefix("slot:"),
            ))
    return output


def _metrics(predicted: set, gold: set) -> dict:
    true_positive = len(predicted & gold)
    precision = true_positive / len(predicted) if predicted else 0.0
    recall = true_positive / len(gold) if gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "true_positive": true_positive,
        "predicted": len(predicted),
        "gold": len(gold),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def _evaluate(rows, learner, reasoner) -> dict:
    total = intent_correct_count = intent_accepted_count = exact_frames = 0
    accepted_intent_correct = 0
    reasoner_complete = reasoner_correct = 0
    abstained_wrong_frames = 0
    reasoner_status_counts: Counter[str] = Counter()
    predicted_slots: set[tuple] = set()
    gold_slots: set[tuple] = set()
    per_domain: dict[str, dict] = defaultdict(lambda: {
        "examples": 0, "intent_correct": 0, "intent_accepted": 0,
        "exact_frames": 0, "reasoner_complete": 0, "reasoner_correct": 0,
    })
    for index, row in enumerate(rows):
        total += 1
        domain = str(row.scenario)
        domain_stats = per_domain[domain]
        domain_stats["examples"] += 1
        meaning = learner.interpret(
            str(row.text), utterance_id=f"massive-test-{index}"
        )
        intent = meaning.predicates[0].lemma if meaning.predicates else None
        gold_intent = str(row.intent)
        was_intent_accepted = intent is not None
        is_intent_correct = intent == gold_intent
        intent_accepted_count += int(was_intent_accepted)
        intent_correct_count += int(is_intent_correct)
        if was_intent_accepted:
            accepted_intent_correct += int(is_intent_correct)
        domain_stats["intent_correct"] += int(is_intent_correct)
        domain_stats["intent_accepted"] += int(was_intent_accepted)

        predicted = _predicted_slots(meaning)
        gold = {
            (item.start, item.end, item.label)
            for item in extract_slot_mentions(str(row.text), str(row.annotated_text))
        }
        predicted_slots.update((index, *item) for item in predicted)
        gold_slots.update((index, *item) for item in gold)
        exact = is_intent_correct and predicted == gold
        exact_frames += int(exact)
        domain_stats["exact_frames"] += int(exact)

        assessment = reasoner.reason(meaning)
        reasoner_status_counts[assessment.status] += 1
        complete = assessment.status == "candidate_meaning_complete"
        reasoner_complete += int(complete)
        reasoner_correct += int(complete and exact)
        abstained_wrong_frames += int((not exact) and not complete)
        domain_stats["reasoner_complete"] += int(complete)
        domain_stats["reasoner_correct"] += int(complete and exact)

    slot_metrics = _metrics(predicted_slots, gold_slots)
    return {
        "examples": total,
        "intent": {
            "candidate_accuracy": intent_correct_count / total if total else 0.0,
            "coverage": intent_accepted_count / total if total else 0.0,
            "selective_accuracy": (
                accepted_intent_correct / intent_accepted_count
                if intent_accepted_count else 0.0
            ),
        },
        "slot_spans": slot_metrics,
        "exact_meaning_frame_accuracy": exact_frames / total if total else 0.0,
        "reasoner": {
            "candidate_complete_coverage": reasoner_complete / total if total else 0.0,
            "selective_exact_frame_accuracy": (
                reasoner_correct / reasoner_complete if reasoner_complete else 0.0
            ),
            "incorrect_frames_abstained": abstained_wrong_frames,
            "status_counts": dict(sorted(reasoner_status_counts.items())),
            "policy": "candidate-only; checks evidence and training-supported expected slot patterns; never executes",
        },
        "per_domain": {
            domain: {
                **values,
                "intent_accuracy": (
                    values["intent_correct"] / values["examples"]
                    if values["examples"] else 0.0
                ),
                "exact_meaning_frame_accuracy": (
                    values["exact_frames"] / values["examples"]
                    if values["examples"] else 0.0
                ),
                "reasoner_coverage": (
                    values["reasoner_complete"] / values["examples"]
                    if values["examples"] else 0.0
                ),
                "reasoner_selective_accuracy": (
                    values["reasoner_correct"] / values["reasoner_complete"]
                    if values["reasoner_complete"] else 0.0
                ),
            }
            for domain, values in sorted(per_domain.items())
        },
        "raw_text_exported": False,
    }


def run(cache_dir: Path, output: Path = RESULT_PATH) -> dict:
    loaded = {
        split: load_split("en-US", split, cache_dir)
        for split in ("train", "validation", "test")
    }
    train = loaded["train"].rows
    validation = loaded["validation"].rows
    test = loaded["test"].rows

    learner = HumanInstructionMeaningLearner().fit(train)
    calibration = learner.calibrate(validation)
    reasoner = InstructionMeaningReasoner(
        learner.expected_slots_by_intent,
        slot_model_validated=learner.slot_tagger.validation_gate_passed,
        slot_profile_supported_by_intent=learner.slot_profile_supported_by_intent,
    )
    test_metrics = _evaluate(test, learner, reasoner)

    report = {
        "schema": "WISE.MASSIVEEndToEndInstructionMeaning.v1",
        "dataset": DATASET,
        "dataset_revision": REVISION,
        "locale": "en-US",
        "license": "CC BY 4.0",
        "split_integrity": {
            split: {
                "examples": len(artifact.rows),
                "sha256": artifact.sha256,
                "bytes": artifact.bytes_downloaded,
                "domains": len({str(row.scenario) for row in artifact.rows}),
            }
            for split, artifact in loaded.items()
        },
        "training": {
            "examples": learner.training_examples,
            "slot_token_examples": learner.training_slot_tokens,
            "gold_slot_spans": learner.slot_tagger.training_gold_spans,
            "intent_classes": len(learner.intent_model.labels),
            "boundary_classes": len(learner.slot_tagger.boundary_model.labels),
            "slot_type_classes": len(learner.slot_tagger.type_model.labels),
            "expected_slot_intents": sum(bool(values) for values in learner.expected_slots_by_intent.values()),
            "supported_slot_profiles": sum(learner.slot_profile_supported_by_intent.values()),
            "supported_slotless_profiles": sum(
                supported and not learner.expected_slots_by_intent[intent]
                for intent, supported in learner.slot_profile_supported_by_intent.items()
            ),
            "intent_memory_bytes": learner.intent_model.serialized_size_bytes,
            "slot_memory_bytes": learner.slot_tagger.serialized_size_bytes,
            "slot_validation_gate_passed": learner.slot_tagger.validation_gate_passed,
            "trainable_neural_parameters": 0,
        },
        "validation_calibration": calibration,
        "test": test_metrics,
        "integrity": {
            "test_used_for_fitting": False,
            "test_used_for_threshold_selection": False,
            "test_split_is_fresh_blind_holdout": False,
            "test_split_reused_for_developmental_diagnostics": True,
            "gold_slot_spans_used_during_inference": False,
            "meaning_graph_is_executable": False,
            "raw_text_exported": False,
        },
        "claim_boundary": (
            "This is an end-to-end single-turn assistant-instruction benchmark on "
            "human-written MASSIVE utterances. It measures intent and slot-span "
            "meaning recovery plus a conservative evidence/completeness reasoner. "
            "The MASSIVE test split has been queried in several development runs and "
            "is therefore diagnostic, not a fresh blind holdout. It does not establish "
            "open-domain conversation, unrestricted English, general world reasoning, "
            "or execution safety."
        ),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main() -> None:
    import argparse
    import os

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=Path(
        os.environ.get("WISE_MASSIVE_CACHE", "~/.cache/wise/massive-v11")
    ).expanduser())
    parser.add_argument("--output", type=Path, default=RESULT_PATH)
    args = parser.parse_args()
    report = run(args.cache_dir, args.output)
    print(json.dumps({
        "schema": report["schema"],
        "test_examples": report["test"]["examples"],
        "test_intent": report["test"]["intent"],
        "test_slot_spans": report["test"]["slot_spans"],
        "test_exact_meaning_frame_accuracy": report["test"]["exact_meaning_frame_accuracy"],
        "test_reasoner": report["test"]["reasoner"],
        "raw_text_exported": False,
    }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
