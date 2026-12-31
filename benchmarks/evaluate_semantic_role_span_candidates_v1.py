"""End-to-end candidate-generation evaluation for semantic argument spans.

Predicate proposals come from POS tags. Argument proposals are all contiguous
spans up to a fixed length. Gold predicate annotations and gold spans are used
only as evaluation targets, never to create candidate boundaries or features.
The reserved test documents are counted but not evaluated.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.evaluate_grammar_chart_parser_v1 import load_archive
from wise_n.semantic_role_labeler_v1 import NO_ROLE
from wise_n.semantic_role_span_candidates_v1 import (
    DiscoveredSpanRoleLabeler, predicate_candidates, span_candidates,
)


def _f1(correct, predicted, gold):
    precision = correct / predicted if predicted else 0.0
    recall = correct / gold if gold else 0.0
    return {
        "correct": correct, "predicted": predicted, "gold": gold,
        "precision": precision, "recall": recall,
        "f1": 2 * precision * recall / (precision + recall)
        if precision + recall else 0.0,
    }


def evaluate(model, rows):
    predicate_counts = Counter()
    candidate_counts = Counter()
    role_candidate_counts = defaultdict(Counter)
    confusion = defaultdict(Counter)
    skipped = Counter()
    generated_span_total = 0
    gold_span_total = 0
    gold_spans_outside_limit = 0
    gold_spans_containing_predicate = 0
    predicted_span_records = set()
    gold_span_records = set()
    eligible_gold_records = set()

    for sentence in rows:
        gold_by_index = {pred.token_index: pred for pred in sentence.predicates}
        detected = predicate_candidates(sentence)
        detected_set = set(detected)
        gold_set = set(gold_by_index)
        predicate_counts["gold"] += len(gold_set)
        predicate_counts["predicted"] += len(detected_set)
        predicate_counts["correct"] += len(detected_set & gold_set)

        for gold_predicate in sentence.predicates:
            for argument in gold_predicate.arguments:
                gold_span_total += 1
                if argument.end_token - argument.start_token + 1 > model.max_span_tokens:
                    gold_spans_outside_limit += 1
                    skipped["gold_span_exceeds_max_span_tokens"] += 1
                elif argument.start_token <= gold_predicate.token_index <= argument.end_token:
                    gold_spans_containing_predicate += 1
                    skipped["gold_span_contains_predicate"] += 1
                else:
                    gold_span_records.add((
                        gold_predicate.token_index, argument.role,
                        argument.start_token, argument.end_token,
                    ))

        for predicate_index in detected:
            gold_predicate = gold_by_index.get(predicate_index)
            labels_by_span = defaultdict(set)
            if gold_predicate is not None:
                for argument in gold_predicate.arguments:
                    if (argument.end_token - argument.start_token + 1 <= model.max_span_tokens
                            and not (argument.start_token <= predicate_index <= argument.end_token)):
                        labels_by_span[(argument.start_token, argument.end_token)].add(argument.role)
                        eligible_gold_records.add((
                            predicate_index, argument.role,
                            argument.start_token, argument.end_token,
                        ))

            for start, end, candidate in span_candidates(
                sentence, predicate_index, max_span_tokens=model.max_span_tokens
            ):
                generated_span_total += 1
                labels = labels_by_span.get((start, end), set())
                if len(labels) > 1:
                    skipped["conflicting_gold_span_labels"] += 1
                    continue
                gold = next(iter(labels)) if labels else NO_ROLE
                prediction = model.predict(candidate).top_role or NO_ROLE
                confusion[gold][prediction] += 1
                candidate_counts["total"] += 1
                candidate_counts["correct"] += int(gold == prediction)
                if gold != NO_ROLE:
                    role_candidate_counts[gold]["gold"] += 1
                if prediction != NO_ROLE:
                    role_candidate_counts[prediction]["predicted"] += 1
                    predicted_span_records.add((
                        predicate_index, prediction, start, end,
                    ))
                if gold == prediction and gold != NO_ROLE:
                    role_candidate_counts[gold]["correct"] += 1

    exact_correct = len(predicted_span_records & eligible_gold_records)
    exact_predicted = len(predicted_span_records)
    exact_gold = len(gold_span_records)
    exact = _f1(exact_correct, exact_predicted, exact_gold)

    per_role_exact = {}
    for role in sorted(set(item[1] for item in gold_span_records) |
                       set(item[1] for item in predicted_span_records)):
        role_gold = sum(item[1] == role for item in gold_span_records)
        role_predicted = sum(item[1] == role for item in predicted_span_records)
        role_correct = sum(
            item in eligible_gold_records
            for item in predicted_span_records if item[1] == role
        )
        per_role_exact[role] = _f1(role_correct, role_predicted, role_gold)

    per_role_candidate = {}
    for role in sorted(role_candidate_counts):
        counts = role_candidate_counts[role]
        per_role_candidate[role] = _f1(
            counts["correct"], counts["predicted"], counts["gold"]
        )
    macro_candidate_f1 = (
        sum(value["f1"] for value in per_role_candidate.values())
        / max(1, len(per_role_candidate))
    )
    macro_exact_f1 = (
        sum(value["f1"] for value in per_role_exact.values())
        / max(1, len(per_role_exact))
    )
    predicate_metric = _f1(
        predicate_counts["correct"], predicate_counts["predicted"],
        predicate_counts["gold"],
    )
    eligible_count = len(gold_span_records)
    return {
        "predicate_detection": predicate_metric,
        "candidate_generation": {
            "predicate_candidates": predicate_counts["predicted"],
            "gold_predicates": predicate_counts["gold"],
            "correct_predicate_candidates": predicate_counts["correct"],
            "generated_argument_span_candidates": generated_span_total,
            "gold_argument_spans": gold_span_total,
            "gold_spans_exceeding_max_span_tokens": gold_spans_outside_limit,
            "gold_spans_containing_predicate": gold_spans_containing_predicate,
            "gold_spans_within_candidate_generator": eligible_count,
            "candidate_coverage_upper_bound": eligible_count / gold_span_total
                if gold_span_total else 0.0,
        },
        "candidate_classification_conditional_on_detected_predicates": {
            "candidate_accuracy_including_no_role": (
                candidate_counts["correct"] / max(1, candidate_counts["total"])
            ),
            "candidate_count": candidate_counts["total"],
            "macro_role_f1_excluding_no_role": macro_candidate_f1,
            "per_role": per_role_candidate,
            "confusion_matrix": {
                gold: dict(sorted(pred.items()))
                for gold, pred in sorted(confusion.items())
            },
        },
        "exact_predicate_role_span": {
            **exact,
            "macro_role_f1": macro_exact_f1,
            "per_role": per_role_exact,
        },
        "gold_arguments_on_missed_predicates": sum(
            len(pred.arguments) for row in rows for pred in row.predicates
            if pred.token_index not in set(predicate_candidates(row))
        ),
        "skipped": dict(skipped),
        "raw_text_in_report": False,
    }


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--archive", required=True)
    cli.add_argument("--report", required=True)
    cli.add_argument("--max-span-tokens", type=int, default=5)
    args = cli.parse_args()
    rows, parse_failures = load_archive(Path(args.archive))
    train = [row for row in rows if row.split == "train"]
    validation = [row for row in rows if row.split == "validation"]
    test = [row for row in rows if row.split == "test"]
    train_docs = {row.document_id for row in train}
    validation_docs = {row.document_id for row in validation}
    overlap = train_docs & validation_docs
    if overlap:
        raise RuntimeError("document overlap between span training and validation")

    model = DiscoveredSpanRoleLabeler(max_span_tokens=args.max_span_tokens).fit(train)
    metrics = evaluate(model, validation)
    report = {
        "schema": "WISE.DiscoveredSemanticRoleSpanEvaluation.v1",
        "source": "MASC-CONLL / CoNLL-2008 human predicate-argument annotations",
        "evaluation_scope": (
            "POS_proposed_predicates_and_input_generated_contiguous_argument_spans; "
            "no gold argument boundaries, gold argument heads, or dependency features"
        ),
        "not_measured": [
            "raw_text_pos_tagging", "dependency_parsing",
            "argument spans longer than the candidate length limit",
            "calibrated semantic confidence", "transfer beyond MASC",
        ],
        "split": {
            "training_sentences": len(train),
            "validation_sentences": len(validation),
            "reserved_test_sentences": len(test),
            "training_documents": len(train_docs),
            "validation_documents": len(validation_docs),
            "document_overlap": len(overlap),
        },
        "model": model.summary(),
        "validation": metrics,
        "source_parse_failures": parse_failures,
        "test_documents_used_for_training_or_selection": False,
    }
    Path(args.report).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
