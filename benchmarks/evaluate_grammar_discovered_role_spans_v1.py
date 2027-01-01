"""Evaluate semantic-role spans proposed by WISE's learned chart parser.

The chart parser is induced on training documents only. Predicate candidates
come from its lexical POS proposals; argument candidates come from its phrase
spans. Gold predicate/argument annotations are targets only, never candidate
generation or inference features.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.evaluate_grammar_chart_parser_v1 import load_archive
from wise_n.grammar_chart_parser_v1 import GrammarChartParser
from wise_n.semantic_role_labeler_v1 import NO_ROLE
from wise_n.semantic_role_span_candidates_v1 import (
    GrammarSpanRoleLabeler, _forest_predicate_candidates, grammar_span_candidates,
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


class ViterbiParserAdapter:
    """Expose exact best-derivation parsing through the evaluator interface."""

    def __init__(self, parser):
        self.parser = parser

    def parse(self, tokens):
        return self.parser.parse_viterbi(tokens)

    def summary(self):
        result = self.parser.summary()
        result["evaluation_parse_mode"] = "exact_viterbi_best_derivations"
        return result


def select_training_documents(rows, max_documents=None):
    """Select a stable, document-disjoint training subset for bounded experiments."""
    documents = sorted({str(row.document_id) for row in rows})
    if max_documents is None:
        return list(rows), documents
    if max_documents < 1:
        raise ValueError("max training documents must be positive")
    selected = set(sorted(
        documents,
        key=lambda value: (hashlib.sha256(value.encode("utf-8")).hexdigest(), value),
    )[:max_documents])
    subset = [row for row in rows if str(row.document_id) in selected]
    return subset, sorted(selected)


def evaluate(model, parser, rows):
    predicate_counts = Counter()
    candidate_counts = Counter()
    role_candidate_counts = defaultdict(Counter)
    confusion = defaultdict(Counter)
    parse_counts = Counter()
    gold_records = set()
    eligible_gold_records = set()
    predicted_records = set()
    gold_argument_count = 0
    generated_candidate_count = 0
    missed_predicate_arguments = 0
    parse_durations = []

    for sentence in rows:
        parse_counts["sentences"] += 1
        gold_by_index = {pred.token_index: pred for pred in sentence.predicates}
        parse_started = time.perf_counter()
        try:
            forest = parser.parse(sentence.tokens)
        except ValueError as exc:
            if "sentence exceeds chart token limit" not in str(exc):
                raise
            parse_counts["token_limit_skips"] += 1
            predicate_counts["gold"] += len(gold_by_index)
            missed_predicate_arguments += sum(len(pred.arguments) for pred in gold_by_index.values())
            gold_argument_count += sum(len(pred.arguments) for pred in gold_by_index.values())
            for pred in gold_by_index.values():
                for argument in pred.arguments:
                    gold_records.add((
                        pred.token_index, argument.role,
                        argument.start_token, argument.end_token,
                    ))
            continue
        parse_elapsed = time.perf_counter() - parse_started
        parse_durations.append(parse_elapsed)
        if parse_counts["sentences"] % 10 == 0:
            print(
                "[parser-progress] "
                f"sentences={parse_counts['sentences']} "
                f"parsed={len(parse_durations)} "
                f"elapsed={sum(parse_durations):.1f}s "
                f"mean={sum(parse_durations) / len(parse_durations):.2f}s "
                f"max={max(parse_durations):.2f}s",
                file=sys.stderr,
                flush=True,
            )
        parse_counts["complete"] += int(forest.complete)
        parse_counts["truncated"] += int(forest.truncated)
        parse_counts["budget_exhausted"] += int(forest.budget_exhausted)
        detected = _forest_predicate_candidates(forest, len(sentence.tokens))
        detected_set = set(detected)
        gold_set = set(gold_by_index)
        predicate_counts["gold"] += len(gold_set)
        predicate_counts["predicted"] += len(detected_set)
        predicate_counts["correct"] += len(detected_set & gold_set)

        for gold_predicate in sentence.predicates:
            for argument in gold_predicate.arguments:
                gold_argument_count += 1
                gold_records.add((
                    gold_predicate.token_index, argument.role,
                    argument.start_token, argument.end_token,
                ))
                if gold_predicate.token_index not in detected_set:
                    missed_predicate_arguments += 1

        for predicate_index in detected:
            gold_predicate = gold_by_index.get(predicate_index)
            proposed = list(grammar_span_candidates(sentence, predicate_index, forest))
            proposed_keys = {(start, end) for start, end, _candidate in proposed}
            labels_by_span = defaultdict(set)
            if gold_predicate is not None:
                for argument in gold_predicate.arguments:
                    key = (argument.start_token, argument.end_token)
                    if key in proposed_keys:
                        labels_by_span[key].add(argument.role)
                        eligible_gold_records.add((
                            predicate_index, argument.role, argument.start_token,
                            argument.end_token,
                        ))

            for start, end, candidate in proposed:
                generated_candidate_count += 1
                labels = labels_by_span.get((start, end), set())
                if len(labels) > 1:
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
                    predicted_records.add((predicate_index, prediction, start, end))
                if gold == prediction and gold != NO_ROLE:
                    role_candidate_counts[gold]["correct"] += 1

    exact_correct = len(predicted_records & eligible_gold_records)
    exact = _f1(exact_correct, len(predicted_records), len(gold_records))
    exact_per_role = {}
    for role in sorted({item[1] for item in gold_records} |
                       {item[1] for item in predicted_records}):
        role_gold = sum(item[1] == role for item in gold_records)
        role_predicted = sum(item[1] == role for item in predicted_records)
        role_correct = sum(
            item in eligible_gold_records
            for item in predicted_records if item[1] == role
        )
        exact_per_role[role] = _f1(role_correct, role_predicted, role_gold)

    candidate_per_role = {
        role: _f1(counts["correct"], counts["predicted"], counts["gold"])
        for role, counts in sorted(role_candidate_counts.items())
    }
    macro_candidate = sum(x["f1"] for x in candidate_per_role.values()) / max(1, len(candidate_per_role))
    macro_exact = sum(x["f1"] for x in exact_per_role.values()) / max(1, len(exact_per_role))
    predicate_metric = _f1(
        predicate_counts["correct"], predicate_counts["predicted"],
        predicate_counts["gold"],
    )
    ordered_durations = sorted(parse_durations)
    p95_index = min(
        len(ordered_durations) - 1,
        int(0.95 * len(ordered_durations)),
    ) if ordered_durations else 0
    return {
        "parser_runtime": {
            "parsed_sentence_count": len(parse_durations),
            "total_seconds": round(sum(parse_durations), 3),
            "mean_seconds": round(
                sum(parse_durations) / len(parse_durations), 3
            ) if parse_durations else 0.0,
            "p95_seconds": round(ordered_durations[p95_index], 3)
            if ordered_durations else 0.0,
            "max_seconds": round(max(parse_durations), 3)
            if parse_durations else 0.0,
        },
        "predicate_detection": predicate_metric,
        "chart_candidate_generation": {
            "sentences_parsed": parse_counts["sentences"],
            "complete_parses": parse_counts["complete"],
            "complete_parse_rate": parse_counts["complete"] / max(1, parse_counts["sentences"]),
            "truncated_parses": parse_counts["truncated"],
            "budget_exhausted_parses": parse_counts["budget_exhausted"],
            "token_limit_skipped_sentences": parse_counts["token_limit_skips"],
            "generated_phrase_span_candidates": generated_candidate_count,
            "gold_predicate_argument_spans": gold_argument_count,
            "gold_spans_proposed_by_chart_parser": len(eligible_gold_records),
            "gold_span_candidate_coverage": len(eligible_gold_records) / max(1, len(gold_records)),
            "gold_arguments_on_missed_predicates": missed_predicate_arguments,
        },
        "candidate_classification_conditional_on_proposed_spans": {
            "candidate_accuracy_including_no_role": candidate_counts["correct"] / max(1, candidate_counts["total"]),
            "candidate_count": candidate_counts["total"],
            "macro_role_f1_excluding_no_role": macro_candidate,
            "per_role": candidate_per_role,
            "confusion_matrix": {
                gold: dict(sorted(pred.items()))
                for gold, pred in sorted(confusion.items())
            },
        },
        "exact_predicate_role_span": {
            **exact,
            "macro_role_f1": macro_exact,
            "per_role": exact_per_role,
        },
        "raw_text_in_report": False,
    }


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--archive", required=True)
    cli.add_argument("--report", required=True)
    cli.add_argument("--top-k", type=int, default=4)
    cli.add_argument("--max-chart-items", type=int, default=20000)
    cli.add_argument("--max-tokens", type=int, default=80)
    cli.add_argument("--max-training-documents", type=int, default=None,
                     help="stable hash-selected document subset; exploratory only")
    cli.add_argument(
        "--parser-mode", choices=("bounded_forest", "exact_viterbi"),
        default="bounded_forest",
    )
    args = cli.parse_args()
    rows, parse_failures = load_archive(Path(args.archive))
    train = [row for row in rows if row.split == "train"]
    validation = [row for row in rows if row.split == "validation"]
    test = [row for row in rows if row.split == "test"]
    train_docs = {row.document_id for row in train}
    validation_docs = {row.document_id for row in validation}
    overlap = train_docs & validation_docs
    if overlap:
        raise RuntimeError("document overlap between grammar and role training/validation")

    selected_train, selected_train_docs = select_training_documents(
        train, args.max_training_documents
    )
    if args.parser_mode == "exact_viterbi":
        base_parser = GrammarChartParser(
            top_k=None, max_chart_items=None, max_tokens=args.max_tokens,
        ).fit(selected_train)
        parser = ViterbiParserAdapter(base_parser)
    else:
        parser = GrammarChartParser(
            top_k=args.top_k,
            max_chart_items=args.max_chart_items,
            max_tokens=args.max_tokens,
        ).fit(selected_train)
    model = GrammarSpanRoleLabeler().fit(selected_train, parser)
    metrics = evaluate(model, parser, validation)
    report = {
        "schema": "WISE.GrammarDiscoveredSemanticRoleSpanEvaluation.v1",
        "source": "MASC-CONLL / CoNLL-2008 human syntax and predicate-argument annotations",
        "evaluation_scope": (
            "training-induced_WISE_chart_parser_phrase_candidates_and_lexical_POS_predicates; "
            "no gold argument spans, gold argument heads, gold dependency features, or gold POS at inference"
        ),
        "not_measured": [
            "raw_text_tokenization", "raw_text_pos_tagging_quality",
            "discontinuous_argument discovery", "calibrated confidence",
            "transfer beyond MASC",
        ],
        "split": {
            "training_sentences": len(selected_train),
            "full_available_training_sentences": len(train),
            "validation_sentences": len(validation),
            "reserved_test_sentences": len(test),
            "training_documents": len(selected_train_docs),
            "full_available_training_documents": len(train_docs),
            "selected_training_document_ids": selected_train_docs,
            "training_subset_selection": (
                "ascending_sha256_document_id_with_id_tiebreak"
                if args.max_training_documents is not None else "all_training_documents"
            ),
            "max_training_documents": args.max_training_documents,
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
