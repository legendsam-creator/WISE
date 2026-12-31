"""Fit a compact symbolic candidate-ranking rule from GAP development only.

This is a small supervised linear ranker over explicit linguistic features,
not a neural network. It only orders evidence-backed candidate links; it cannot
create mentions, bypass candidate-generation gates, or resolve antecedents.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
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
    differences = []
    skipped_gold = skipped_negative = 0
    skipped_ambiguous = 0
    rejection_reasons = Counter()
    for record in records:
        output = _model_candidate_links(
            record["text"], analyzer, str(record["id"]), candidate_budget=512,
            candidate_ranker=False,
        )
        source = tuple(record["pronoun_span"])
        candidate_features = []
        for start, end, target_start, target_end, features in output["link_features"]:
            if (start, end) == source:
                candidate_features.append(((target_start, target_end), features))
        mention_details = output.get("mention_details", ())
        source_detail = next(
            (item for item in mention_details if _overlaps(source, tuple(item["span"]))),
            None,
        )

        spans = []
        for span_key, label in (
            (tuple(record["a_span"]), bool(record["a_coref"])),
            (tuple(record["b_span"]), bool(record["b_coref"])),
        ):
            matches = [
                features for target_span, features in candidate_features
                if _overlaps(span_key, target_span)
            ]
            # GAP candidate spans are human-annotated. Do not invent feature
            # rows for a pair the grammar did not generate.
            features = max(
                matches,
                key=lambda item: sum(item[name] for name in CANDIDATE_RANKER_FEATURES),
            ) if matches else None
            if features is None:
                target_detail = next(
                    (item for item in mention_details
                     if _overlaps(span_key, tuple(item["span"]))),
                    None,
                )
                if source_detail is None:
                    reason = "pronoun_source_not_detected"
                elif target_detail is None:
                    reason = "candidate_name_not_detected"
                elif target_detail["mention_type"] == "predicate":
                    reason = "candidate_name_classified_as_predicate"
                elif tuple(target_detail["span"])[0] >= source[1]:
                    gap = record["text"][source[1]:tuple(target_detail["span"])[0]]
                    if not re.search(r"[,;:—–]", gap):
                        reason = "future_clause_boundary_not_detected"
                    elif float(target_detail["role_score"]) < 0.14:
                        reason = "future_target_subject_evidence_missing"
                    else:
                        reason = "future_candidate_other_rejection"
                elif tuple(target_detail["span"])[1] <= source[0]:
                    reason = "prior_candidate_other_rejection"
                else:
                    reason = "overlapping_candidate_span"
                rejection_reasons[("gold_" if label else "negative_") + reason] += 1
            spans.append((features, label))

        if spans[0][1] == spans[1][1]:
            skipped_ambiguous += 1
            continue
        positive = spans[0][0] if spans[0][1] else spans[1][0]
        negative = spans[1][0] if spans[0][1] else spans[0][0]
        if positive is None:
            skipped_gold += 1
        if negative is None:
            skipped_negative += 1
        if positive is None or negative is None:
            continue
        differences.append([
            positive[name] - negative[name]
            for name in CANDIDATE_RANKER_FEATURES
        ])

    matrix = np.asarray(differences, dtype=np.float64)
    return matrix, {
        "pairwise_training_examples": int(len(matrix)),
        "skipped_gold_pairs_without_candidate_features": skipped_gold,
        "skipped_negative_pairs_without_candidate_features": skipped_negative,
        "examples_without_a_unique_gold_choice": skipped_ambiguous,
        "candidate_generation_rejection_reasons": dict(sorted(rejection_reasons.items())),
    }


def fit_ranker(differences: np.ndarray, *,
               iterations: int = 3000, learning_rate: float = 0.15,
               l2: float = 0.08) -> np.ndarray:
    if differences.ndim != 2 or differences.shape[1] != len(CANDIDATE_RANKER_FEATURES):
        raise ValueError("candidate training matrix has the wrong feature shape")
    if len(differences) < 100:
        raise ValueError("candidate ranker requires at least 100 pairwise training examples")
    if not np.all(np.isfinite(differences)):
        raise ValueError("candidate pairwise features must be finite")
    weights = np.zeros(differences.shape[1], dtype=np.float64)
    penalty = np.ones_like(weights)
    # The intercept cancels in pairwise differences and must remain zero.
    penalty[0] = 0.0
    for _ in range(iterations):
        logits = np.clip(differences @ weights, -20.0, 20.0)
        probabilities = 1.0 / (1.0 + np.exp(-logits))
        # Every row is positive-minus-negative, so the desired margin is > 0.
        gradient = (differences.T @ (probabilities - 1.0)) / len(differences)
        gradient += l2 * penalty * weights
        weights -= learning_rate * gradient
        weights[0] = 0.0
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
    differences, diagnostics = collect_training_pairs(records, analyzer)
    weights = fit_ranker(differences)
    margins = differences @ weights
    accuracy = float(np.mean(margins > 0))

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
        "training_examples": int(len(differences)),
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
