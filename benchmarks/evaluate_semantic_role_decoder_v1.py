"""Compare independent semantic-role classification with predicate-level decoding.

Both systems use the same gold-predicate and gold-argument-head candidate
boundary. Only training documents fit either model; validation documents
select neither hyperparameters nor thresholds. The reserved test split is
never scored or used.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.evaluate_grammar_chart_parser_v1 import load_archive
from wise_n.semantic_role_labeler_v1 import NO_ROLE, SemanticRoleLabeler
from wise_n.semantic_role_decoder_v1 import PredicateRoleDecoder, _candidate_groups


def _metrics(confusion, candidate_count, correct_count):
    per_role = defaultdict(Counter)
    for gold, predictions in confusion.items():
        for predicted, count in predictions.items():
            if gold != NO_ROLE:
                per_role[gold]["gold"] += count
            if predicted != NO_ROLE:
                per_role[predicted]["predicted"] += count
            if gold == predicted and gold != NO_ROLE:
                per_role[gold]["correct"] += count
    role_metrics = {}
    for role in sorted(per_role):
        counts = per_role[role]
        precision = counts["correct"] / counts["predicted"] if counts["predicted"] else 0.0
        recall = counts["correct"] / counts["gold"] if counts["gold"] else 0.0
        role_metrics[role] = {
            "correct": counts["correct"], "predicted": counts["predicted"],
            "gold": counts["gold"], "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall)
            if precision + recall else 0.0,
        }
    macro = sum(row["f1"] for row in role_metrics.values()) / max(1, len(role_metrics))
    return {
        "candidate_accuracy_including_no_role": correct_count / max(1, candidate_count),
        "candidate_count": candidate_count,
        "correct_candidates": correct_count,
        "macro_role_f1_excluding_no_role": macro,
        "per_role": role_metrics,
        "confusion_matrix": {
            gold: dict(sorted(predictions.items()))
            for gold, predictions in sorted(confusion.items())
        },
    }


def evaluate(base_model, decoder, rows):
    independent_confusion = defaultdict(Counter)
    structured_confusion = defaultdict(Counter)
    independent_correct = structured_correct = candidate_count = 0
    predicate_groups = 0
    for candidates, gold_labels in _candidate_groups(rows):
        predictions = [base_model.predict(candidate) for candidate in candidates]
        independent = [prediction.top_role or NO_ROLE for prediction in predictions]
        structured = decoder.decode(predictions)
        predicate_groups += 1
        for gold, baseline, decoded in zip(gold_labels, independent, structured):
            independent_confusion[gold][baseline] += 1
            structured_confusion[gold][decoded] += 1
            independent_correct += int(gold == baseline)
            structured_correct += int(gold == decoded)
            candidate_count += 1
    return {
        "predicate_groups": predicate_groups,
        "independent_baseline": _metrics(
            independent_confusion, candidate_count, independent_correct
        ),
        "predicate_level_structured": _metrics(
            structured_confusion, candidate_count, structured_correct
        ),
    }


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--archive", required=True)
    cli.add_argument("--report", required=True)
    args = cli.parse_args()
    rows, parse_failures = load_archive(Path(args.archive))
    train = [row for row in rows if row.split == "train"]
    validation = [row for row in rows if row.split == "validation"]
    test = [row for row in rows if row.split == "test"]
    train_docs = {row.document_id for row in train}
    validation_docs = {row.document_id for row in validation}
    overlap = train_docs & validation_docs
    if overlap:
        raise RuntimeError("document overlap between training and validation")

    base_model = SemanticRoleLabeler().fit(train)
    decoder = PredicateRoleDecoder().fit(train)
    comparison = evaluate(base_model, decoder, validation)
    report = {
        "schema": "WISE.PredicateRoleDecoderEvaluation.v1",
        "source": "MASC-CONLL / CoNLL-2008 PropBank-NomBank annotations",
        "evaluation_scope": "conditional_on_gold_predicate_and_gold_argument_span_heads",
        "not_measured": [
            "predicate detection", "argument boundary discovery",
            "semantic-role calibration", "end-to-end meaning accuracy",
            "transfer to unrelated domains",
        ],
        "split": {
            "training_sentences": len(train),
            "validation_sentences": len(validation),
            "reserved_test_sentences": len(test),
            "training_documents": len(train_docs),
            "validation_documents": len(validation_docs),
            "document_overlap": len(overlap),
        },
        "independent_model": base_model.summary(),
        "structured_decoder": decoder.summary(),
        "validation": comparison,
        "source_parse_failures": parse_failures,
        "raw_text_in_report": False,
        "test_documents_used_for_training_or_selection": False,
        "gold_roleset_used_as_feature": False,
    }
    Path(args.report).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
