from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path

from wise_n.sparse_language_v11 import SparseLabelMemory


DATASET_COMMIT = "828f8093932c8fe6ca7936c3d2e52903b1c523de"
DATASET_SOURCE = "https://github.com/clinc/oos-eval/tree/" + DATASET_COMMIT + "/data"
HELD_OUT_DOMAINS = ("auto_and_commute", "travel")


def _rows(payload, key):
    value = payload.get(key)
    if not isinstance(value, list):
        raise ValueError(f"CLINC150 dataset is missing list {key!r}")
    rows = []
    for row in value:
        if not isinstance(row, list) or len(row) != 2:
            raise ValueError(f"invalid row in CLINC150 split {key!r}")
        text, label = row
        if not isinstance(text, str) or not isinstance(label, str):
            raise ValueError(f"invalid text/label in CLINC150 split {key!r}")
        rows.append((text, label))
    return rows


def _choose_threshold(unknown_scores, max_false_accept_rate: float) -> float:
    if not unknown_scores:
        raise ValueError("unknown validation set must not be empty")
    if not 0.0 <= max_false_accept_rate < 1.0:
        raise ValueError("false-accept target must be in [0, 1)")
    for threshold in sorted(set(float(score) for score in unknown_scores)):
        accepted = sum(score >= threshold for score in unknown_scores)
        if accepted / len(unknown_scores) <= max_false_accept_rate:
            return threshold
    return math.nextafter(max(unknown_scores), math.inf)


def _metrics(memory, rows, threshold):
    predictions = [memory.predict(text) for text, _ in rows]
    accepted = [
        prediction.candidate is not None and prediction.score >= threshold
        for prediction in predictions
    ]
    accepted_count = sum(accepted)
    correct = sum(
        int(predictions[i].candidate == rows[i][1])
        for i in range(len(rows))
    )
    accepted_correct = sum(
        int(accepted[i] and predictions[i].candidate == rows[i][1])
        for i in range(len(rows))
    )
    return {
        "count": len(rows),
        "raw_candidate_accuracy": correct / len(rows) if rows else 0.0,
        "coverage": accepted_count / len(rows) if rows else 0.0,
        "selective_accuracy": accepted_correct / accepted_count if accepted_count else 0.0,
        "accepted": accepted_count,
    }


def _unknown_metrics(memory, rows, threshold):
    predictions = [memory.predict(text) for text, _ in rows]
    accepted = [
        prediction.candidate is not None and prediction.score >= threshold
        for prediction in predictions
    ]
    count = len(rows)
    accepted_count = sum(accepted)
    return {
        "count": count,
        "false_accept_rate": accepted_count / count if count else 0.0,
        "rejection_rate": 1.0 - accepted_count / count if count else 0.0,
        "accepted": accepted_count,
    }


def run(dataset_path: Path, domains_path: Path, target_unknown_far: float = 0.05) -> dict:
    started = time.perf_counter()
    payload = json.loads(dataset_path.read_text(encoding="utf-8"))
    domains = json.loads(domains_path.read_text(encoding="utf-8"))
    train_all = _rows(payload, "train")
    validation_all = _rows(payload, "val")
    test_all = _rows(payload, "test")
    oos_validation = _rows(payload, "oos_val")
    oos_test = _rows(payload, "oos_test")
    if not all((train_all, validation_all, test_all, oos_validation, oos_test)):
        raise ValueError("CLINC150 splits must all be non-empty")

    label_to_domain = {
        label: domain
        for domain, labels in domains.items()
        for label in labels
    }
    if set(HELD_OUT_DOMAINS) - set(domains):
        raise ValueError("configured held-out CLINC150 domains are absent from domain metadata")

    def is_held_out(row):
        domain = label_to_domain.get(row[1])
        if domain is None:
            raise ValueError(f"CLINC150 intent has no domain mapping: {row[1]}")
        return domain in HELD_OUT_DOMAINS

    # The model receives no examples from these two entire domains.
    train = [row for row in train_all if not is_held_out(row)]
    seen_validation = [row for row in validation_all if not is_held_out(row)]
    heldout_validation = [row for row in validation_all if is_held_out(row)]
    seen_test = [row for row in test_all if not is_held_out(row)]
    heldout_test = [row for row in test_all if is_held_out(row)]
    if not all((train, seen_validation, heldout_validation, seen_test, heldout_test)):
        raise ValueError("domain-held-out evaluation splits must all be non-empty")

    memory = SparseLabelMemory(min_score=0.0, min_margin=0.0).fit(train)
    majority_label, majority_count = Counter(label for _, label in train).most_common(1)[0]

    # Calibrate the unknown-request threshold only on the dedicated OOS
    # validation split. Do not inspect held-out-domain validation utterances
    # before the final test; this preserves a clean unseen-domain evaluation.
    unknown_validation_scores = [
        memory.predict(text).score
        for text, _ in oos_validation
    ]
    threshold = _choose_threshold(unknown_validation_scores, target_unknown_far)

    known_metrics = _metrics(memory, seen_test, threshold)
    heldout_metrics = _unknown_metrics(memory, heldout_test, threshold)
    oos_metrics = _unknown_metrics(memory, oos_test, threshold)

    domain_rows = defaultdict(list)
    for row in seen_test:
        domain_rows[label_to_domain[row[1]]].append(row)
    per_domain = {
        domain: _metrics(memory, rows, threshold)
        for domain, rows in sorted(domain_rows.items())
    }
    macro_domain_accuracy = (
        sum(item["raw_candidate_accuracy"] for item in per_domain.values()) / len(per_domain)
        if per_domain else 0.0
    )

    return {
        "schema": "WISE.CLINC150ExternalAudit.v1",
        "dataset": {
            "name": "CLINC150",
            "pinned_repository_commit": DATASET_COMMIT,
            "source": DATASET_SOURCE,
            "license": "CC BY 3.0",
            "total_train_examples": len(train_all),
            "model_training_examples": len(train),
            "seen_validation_examples": len(seen_validation),
            "heldout_domain_validation_examples": len(heldout_validation),
            "oos_validation_examples": len(oos_validation),
            "seen_test_examples": len(seen_test),
            "heldout_domain_test_examples": len(heldout_test),
            "oos_test_examples": len(oos_test),
            "trained_intent_classes": len({label for _, label in train}),
            "heldout_domains": list(HELD_OUT_DOMAINS),
            "all_domains": len(domains),
        },
        "method": {
            "learner": "SparseLabelMemory v2",
            "pretrained_model": False,
            "neural_parameters": 0,
            "threshold_calibrated_on": "dedicated OOS validation split only",
            "target_unknown_false_accept_rate": target_unknown_far,
            "acceptance_threshold": threshold,
            "majority_label": majority_label,
            "majority_label_train_count": majority_count,
        },
        "metrics": {
            "seen_domain_test": known_metrics,
            "unseen_domain_test": heldout_metrics,
            "oos_test": oos_metrics,
            "macro_seen_domain_raw_candidate_accuracy": macro_domain_accuracy,
            "seen_domain_results": per_domain,
            "majority_baseline_accuracy": majority_count / len(train),
            "serialized_memory_bytes": memory.serialized_size_bytes,
            "elapsed_seconds": time.perf_counter() - started,
        },
        "interpretation": (
            "Independent human-authored natural-language utterance evaluation. Entire auto_and_commute "
            "and travel intent domains are excluded from training, then tested as unknown domains; "
            "the separate OOS test split is also evaluated. This measures intent generalisation and "
            "abstention, not full semantic parsing, planning, or tool execution."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--domains", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target-unknown-far", type=float, default=0.05)
    args = parser.parse_args()
    report = run(args.dataset, args.domains, args.target_unknown_far)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"dataset": report["dataset"], "metrics": report["metrics"]}, indent=2))


if __name__ == "__main__":
    main()
