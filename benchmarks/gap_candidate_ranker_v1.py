"""Fit a compact symbolic candidate-ranking rule from GAP development only.

This is a small supervised linear ranker over explicit linguistic features,
not a neural network. It only orders evidence-backed candidate links; it cannot
create mentions, bypass candidate-generation gates, or resolve antecedents.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from benchmarks.gap_coref_eval_v1 import _model_candidate_links, read_gap_tsv
from wise_n.document_meaning_v1 import (
    CANDIDATE_RANKER_FEATURES,
    CANDIDATE_RANKER_SCHEMA,
)
from wise_n.linguistic_transfer_v17 import EnglishLinguisticTransfer

GAP_REVISION = "83135f26025cdd705c04f77e940d0c9201116b80"


def _overlaps(left: tuple[int, int], right: tuple[int, int]) -> bool:
    return left[0] < right[1] and right[0] < left[1]


def collect_training_pairs(records, analyzer):
    rows, labels = [], []
    skipped_gold = skipped_negative = 0
    for record in records:
        output = _model_candidate_links(
            record["text"], analyzer, str(record["id"]), candidate_budget=512
        )
        source = tuple(record["pronoun_span"])
        candidate_features = []
        for start, end, target_start, target_end, features in output["link_features"]:
            if (start, end) == source:
                candidate_features.append(((target_start, target_end), features))

        for span_key, label in (
            (tuple(record["a_span"]), bool(record["a_coref"])),
            (tuple(record["b_span"]), bool(record["b_coref"])),
        ):
            matches = [
                features for target_span, features in candidate_features
                if _overlaps(span_key, target_span)
            ]
            if not matches:
                if label:
                    skipped_gold += 1
                else:
                    skipped_negative += 1
                continue
            # A span can map to more than one mention candidate. Keep the
            # strongest matching evidence deterministically.
            features = max(
                matches,
                key=lambda item: sum(
                    item[name] for name in CANDIDATE_RANKER_FEATURES
                ),
            )
            rows.append([features[name] for name in CANDIDATE_RANKER_FEATURES])
            labels.append(float(label))
    return np.asarray(rows, dtype=np.float64), np.asarray(labels, dtype=np.float64), {
        "training_pair_examples": len(labels),
        "positive_pair_examples": int(labels.sum()) if len(labels) else 0,
        "negative_pair_examples": int(len(labels) - labels.sum()) if len(labels) else 0,
        "skipped_gold_pairs_without_candidate_features": skipped_gold,
        "skipped_negative_pairs_without_candidate_features": skipped_negative,
    }


def fit_ranker(features: np.ndarray, labels: np.ndarray, *,
               iterations: int = 3000, learning_rate: float = 0.15,
               l2: float = 0.08) -> np.ndarray:
    if features.ndim != 2 or features.shape[1] != len(CANDIDATE_RANKER_FEATURES):
        raise ValueError("candidate training matrix has the wrong feature shape")
    if labels.ndim != 1 or len(labels) != len(features) or len(labels) < 100:
        raise ValueError("candidate ranker requires at least 100 aligned training pairs")
    if len(set(labels.tolist())) != 2:
        raise ValueError("candidate ranker training requires positive and negative examples")
    weights = np.zeros(features.shape[1], dtype=np.float64)
    penalty = np.ones_like(weights)
    penalty[0] = 0.0  # do not regularize the intercept
    for _ in range(iterations):
        logits = np.clip(features @ weights, -20.0, 20.0)
        probabilities = 1.0 / (1.0 + np.exp(-logits))
        gradient = (features.T @ (probabilities - labels)) / len(labels)
        gradient += l2 * penalty * weights
        weights -= learning_rate * gradient
    if not np.all(np.isfinite(weights)) or np.max(np.abs(weights)) > 20:
        raise ValueError("fitted candidate ranker weights are invalid")
    return weights


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gap-tsv", type=Path, required=True)
    parser.add_argument("--compact-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    records = read_gap_tsv(args.gap_tsv, "development")
    analyzer_payload = json.loads(args.compact_model.read_text(encoding="utf-8"))
    analyzer = EnglishLinguisticTransfer.from_compact_dict(analyzer_payload)
    matrix, labels, diagnostics = collect_training_pairs(records, analyzer)
    weights = fit_ranker(matrix, labels)
    logits = np.clip(matrix @ weights, -20.0, 20.0)
    probabilities = 1.0 / (1.0 + np.exp(-logits))
    accuracy = float(np.mean((probabilities >= 0.5) == (labels >= 0.5)))

    payload = {
        "schema": CANDIDATE_RANKER_SCHEMA,
        "feature_names": list(CANDIDATE_RANKER_FEATURES),
        "weights": {
            name: round(float(weights[index]), 8)
            for index, name in enumerate(CANDIDATE_RANKER_FEATURES)
        },
        "training_source": "GAP development candidate-pair labels only",
        "training_split": "development",
        "training_revision": GAP_REVISION,
        "training_examples": int(len(labels)),
        "training_pair_accuracy": round(accuracy, 6),
        "diagnostics": diagnostics,
        "inference_policy": {
            "candidate_budget": 7,
            "candidate_only": True,
            "automatic_antecedent_selection": False,
            "scores_are_calibrated_probabilities": False,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "output": str(args.output),
        "model_bytes": args.output.stat().st_size,
        "training_pair_accuracy": payload["training_pair_accuracy"],
        "diagnostics": diagnostics,
        "weights": payload["weights"],
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
