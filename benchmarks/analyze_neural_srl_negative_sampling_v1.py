"""Validation-only diagnostic for correcting negative-span downsampling.

The trainer retains only a sampled subset of NO_ROLE spans. At inference,
all candidate spans are scored. This script tests the corresponding prior
correction on validation only; it never reads or evaluates the reserved test
partition for threshold selection.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

from benchmarks.evaluate_grammar_chart_parser_v1 import load_archive
from wise_n.neural_semantic_role_span_v1 import (
    NO_ROLE, PredicateConditionedSpanScorer, candidate_spans,
)


def score_rows(model, tokenizer, rows, device, max_span_tokens, max_length, negative_ratio):
    no_role_id = model.role_labels.index(NO_ROLE)
    records = []
    raw_predicted = set()
    corrected_predicted = set()
    gold = set()
    confusion_raw = Counter()
    confusion_corrected = Counter()
    with torch.no_grad():
        for row in rows:
            try:
                encoded = tokenizer(
                    list(row.tokens), is_split_into_words=True, return_tensors="pt",
                    truncation=True, max_length=max_length, add_special_tokens=True,
                )
                word_ids = encoded.word_ids(batch_index=0)
                inputs = {k: v.to(device) for k, v in encoded.items()}
                hidden = model.encoder(**inputs).last_hidden_state[0]
                represented = {x for x in word_ids if x is not None}
                if len(represented) != len(row.tokens):
                    continue
                states = torch.stack([
                    hidden[[i for i, value in enumerate(word_ids) if value == wi]].mean(dim=0)
                    for wi in range(len(row.tokens))
                ])
            except (ValueError, IndexError):
                continue

            for predicate in row.predicates:
                spans = list(candidate_spans(len(row.tokens), predicate.token_index, max_span_tokens))
                if not spans:
                    continue
                logits = model.score_spans(states, predicate.token_index, spans)
                raw_ids = logits.argmax(dim=-1).tolist()
                labels = {
                    (int(a.start_token), int(a.end_token)): str(a.role)
                    for a in predicate.arguments
                    if int(a.end_token) - int(a.start_token) + 1 <= max_span_tokens
                }
                positive_count = sum(1 for span in spans if span in labels)
                negative_count = len(spans) - positive_count
                kept_negatives = min(negative_count, max(16, positive_count * negative_ratio))
                q = (kept_negatives / negative_count) if negative_count else 1.0
                corrected = logits.clone()
                if q < 1.0:
                    # Undo the negative-class downsampling prior shift.
                    corrected[:, no_role_id] -= math.log(q)
                corrected_ids = corrected.argmax(dim=-1).tolist()
                for span, raw_id, corr_id in zip(spans, raw_ids, corrected_ids):
                    target = labels.get(span, NO_ROLE)
                    raw_role = model.role_labels[raw_id]
                    corr_role = model.role_labels[corr_id]
                    confusion_raw[(target, raw_role)] += 1
                    confusion_corrected[(target, corr_role)] += 1
                    if raw_role != NO_ROLE:
                        raw_predicted.add((row.document_id, predicate.token_index, raw_role, *span))
                    if corr_role != NO_ROLE:
                        corrected_predicted.add((row.document_id, predicate.token_index, corr_role, *span))
                for span, row_logits in zip(spans, corrected):
                    target = labels.get(span, NO_ROLE)
                    best_non_no = max(
                        (i for i, label in enumerate(model.role_labels) if label != NO_ROLE),
                        key=lambda i: float(row_logits[i]),
                        default=no_role_id,
                    )
                    margin = float(row_logits[best_non_no] - row_logits[no_role_id])
                    records.append({
                        "key": (row.document_id, predicate.token_index, model.role_labels[best_non_no], *span),
                        "margin": margin,
                        "target": target,
                    })
                for span, role in labels.items():
                    gold.add((row.document_id, predicate.token_index, role, *span))

    return records, gold, raw_predicted, corrected_predicted, confusion_raw, confusion_corrected


def metrics(predicted, gold):
    correct = len(predicted & gold)
    precision = correct / len(predicted) if predicted else 0.0
    recall = correct / len(gold) if gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "correct": correct, "predicted": len(predicted), "gold": len(gold),
        "precision": precision, "recall": recall, "f1": f1,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--archive", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--report", required=True)
    p.add_argument("--negative-ratio", type=int, default=5)
    p.add_argument("--threshold-min", type=float, default=-2.0)
    p.add_argument("--threshold-max", type=float, default=4.0)
    p.add_argument("--threshold-step", type=float, default=0.1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint["base_model"], use_fast=True)
    encoder = AutoModel.from_pretrained(checkpoint["base_model"])
    model = PredicateConditionedSpanScorer(
        encoder, int(encoder.config.hidden_size), checkpoint["role_labels"]
    )
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()

    rows, parse_failures = load_archive(Path(args.archive))
    validation = [r for r in rows if r.split == "validation"]
    train_docs = {r.document_id for r in rows if r.split == "train"}
    validation_docs = {r.document_id for r in validation}
    if train_docs & validation_docs:
        raise RuntimeError("document overlap between train and validation")

    records, gold, raw_predicted, corrected_predicted, confusion_raw, confusion_corrected = score_rows(
        model, tokenizer, validation, device,
        int(checkpoint["max_span_tokens"]), int(checkpoint["max_length"]),
        args.negative_ratio,
    )
    thresholds = []
    threshold = args.threshold_min
    while threshold <= args.threshold_max + 1e-9:
        predicted = {
            record["key"] for record in records
            if record["margin"] >= threshold
        }
        thresholds.append({"threshold": round(threshold, 6), **metrics(predicted, gold)})
        threshold += args.threshold_step
    best = max(thresholds, key=lambda item: (item["f1"], item["precision"], -item["predicted"]))
    report = {
        "schema": "WISE.NeuralSRLNegativeSamplingCorrection.v1",
        "device": str(device),
        "checkpoint_base_model": checkpoint["base_model"],
        "validation_sentences": len(validation),
        "validation_documents": len(validation_docs),
        "train_validation_document_overlap": 0,
        "source_parse_failures": parse_failures,
        "correction": "NO_ROLE logit adjusted by -log(negative_keep_probability)",
        "negative_sampling_ratio": args.negative_ratio,
        "raw_argmax_metrics": metrics(raw_predicted, gold),
        "prior_corrected_argmax_metrics": metrics(corrected_predicted, gold),
        "raw_argmax_confusion": {f"{a}->{b}": n for (a, b), n in sorted(confusion_raw.items())},
        "prior_corrected_argmax_confusion": {
            f"{a}->{b}": n for (a, b), n in sorted(confusion_corrected.items())
        },
        "margin_threshold_sweep": thresholds,
        "best_validation_threshold": best,
        "selection_scope": "validation_only; reserved_test_not_loaded_for_selection",
        "warning": "Threshold is a validation-selected research setting, not calibrated confidence or production acceptance.",
    }
    Path(args.report).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
