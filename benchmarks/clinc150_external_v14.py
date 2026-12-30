from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path

from wise_n.sparse_language_v11 import SparseLabelMemory


DATASET_COMMIT = "828f8093932c8fe6ca7936c3d2e52903b1c523de"
DATASET_SOURCE = (
    "https://github.com/clinc/oos-eval/tree/" + DATASET_COMMIT + "/data"
)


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


def _choose_threshold(oos_scores, max_false_accept_rate: float) -> float:
    if not oos_scores:
        raise ValueError("out-of-scope validation must not be empty")
    if not 0.0 <= max_false_accept_rate < 1.0:
        raise ValueError("false-accept target must be in [0, 1)")
    # Choose the lowest strict threshold whose observed OOS validation
    # acceptance rate is within the configured budget.
    candidates = sorted(set(float(score) for score in oos_scores))
    for threshold in candidates:
        accepted = sum(score >= threshold for score in oos_scores)
        if accepted / len(oos_scores) <= max_false_accept_rate:
            return threshold
    return math.nextafter(max(candidates), math.inf)


def _metrics(memory, rows, threshold):
    predictions = []
    accepted = []
    correct = 0
    for text, expected in rows:
        prediction = memory.predict(text)
        is_accepted = prediction.candidate is not None and prediction.score >= threshold
        predictions.append(prediction)
        accepted.append(is_accepted)
        correct += int(prediction.candidate == expected)
    accepted_count = sum(accepted)
    accepted_correct = sum(
        int(accepted[index] and predictions[index].candidate == rows[index][1])
        for index in range(len(rows))
    )
    return {
        "count": len(rows),
        "raw_candidate_accuracy": correct / len(rows) if rows else 0.0,
        "coverage": accepted_count / len(rows) if rows else 0.0,
        "selective_accuracy": accepted_correct / accepted_count if accepted_count else 0.0,
        "accepted": accepted_count,
    }


def run(dataset_path: Path, domains_path: Path, target_oos_far: float = 0.05) -> dict:
    started = time.perf_counter()
    payload = json.loads(dataset_path.read_text(encoding="utf-8"))
    domains = json.loads(domains_path.read_text(encoding="utf-8"))
    train = _rows(payload, "train")
    validation = _rows(payload, "val")
    test = _rows(payload, "test")
    oos_validation = _rows(payload, "oos_val")
    oos_test = _rows(payload, "oos_test")
    if not train or not validation or not test or not oos_validation or not oos_test:
        raise ValueError("CLINC150 splits must all be non-empty")

    memory = SparseLabelMemory(min_score=0.0, min_margin=0.0).fit(train)
    majority_label, majority_count = Counter(label for _, label in train).most_common(1)[0]

    in_validation_scores = [
        memory.predict(text).score for text, _ in validation
    ]
    oos_validation_scores = [
        memory.predict(text).score for text, _ in oos_validation
    ]
    threshold = _choose_threshold(oos_validation_scores, target_oos_far)

    in_test = _metrics(memory, test, threshold)
    oos_predictions = [memory.predict(text) for text, _ in oos_test]
    oos_accepted = [
        prediction.candidate is not None and prediction.score >= threshold
        for prediction in oos_predictions
    ]
    false_accept_rate = sum(oos_accepted) / len(oos_test)

    by_label_domain = {
        label: domain
        for domain, labels in domains.items()
        for label in labels
    }
    domain_rows = defaultdict(list)
    for row in test:
        domain_rows[by_label_domain.get(row[1], "unmapped")].append(row)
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
            "license": "CC BY 4.0",
            "train_examples": len(train),
            "validation_examples": len(validation),
            "test_examples": len(test),
            "oos_validation_examples": len(oos_validation),
            "oos_test_examples": len(oos_test),
            "intent_classes": len({label for _, label in train}),
            "domains": len(domains),
        },
        "method": {
            "learner": "SparseLabelMemory v2",
            "pretrained_model": False,
            "neural_parameters": 0,
            "threshold_calibrated_on": "OOS validation split only",
            "target_oos_false_accept_rate": target_oos_far,
            "acceptance_threshold": threshold,
            "majority_label": majority_label,
            "majority_label_train_count": majority_count,
        },
        "metrics": {
            "in_scope_test": in_test,
            "oos_test_false_accept_rate": false_accept_rate,
            "oos_test_rejected_rate": 1.0 - false_accept_rate,
            "oos_test_examples_accepted": sum(oos_accepted),
            "majority_baseline_accuracy": majority_count / len(train),
            "macro_domain_raw_candidate_accuracy": macro_domain_accuracy,
            "domain_results": per_domain,
            "mean_validation_in_scope_score": (
                sum(in_validation_scores) / len(in_validation_scores)
            ),
            "mean_validation_oos_score": (
                sum(oos_validation_scores) / len(oos_validation_scores)
            ),
            "serialized_memory_bytes": memory.serialized_size_bytes,
            "elapsed_seconds": time.perf_counter() - started,
        },
        "interpretation": (
            "External human-authored natural-language utterance and out-of-scope diagnostic. "
            "It measures intent-level generalisation and abstention only; it does not test "
            "full semantic parsing, planning, or tool execution."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--domains", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target-oos-far", type=float, default=0.05)
    args = parser.parse_args()
    report = run(args.dataset, args.domains, args.target_oos_far)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"dataset": report["dataset"], "metrics": report["metrics"]}, indent=2))


if __name__ == "__main__":
    main()
