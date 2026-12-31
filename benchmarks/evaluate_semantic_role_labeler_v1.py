"""Document-held-out MASC-CONLL evaluation for semantic-role ranking.

This first gate uses gold predicate anchors and gold dependency-attached
argument candidates. It measures role classification conditional on those
boundaries, not end-to-end predicate/argument discovery. The reserved test
documents are loaded only to report their count and are never used for fitting
or scoring.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.evaluate_grammar_chart_parser_v1 import load_archive
from wise_n.semantic_role_labeler_v1 import (
    NO_ROLE, RoleCandidate, SemanticRoleLabeler, _dependency_path,
)


def _argument_head(start, end, heads):
    roots = [
        index for index in range(start, end + 1)
        if heads[index] < start or heads[index] > end
    ]
    return roots[0] if len(roots) == 1 else None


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
    confusion = defaultdict(Counter)
    counts = Counter()
    per_role = defaultdict(Counter)
    skipped = Counter()
    for sentence in rows:
        for predicate in sentence.predicates:
            gold_by_child = defaultdict(set)
            for argument in predicate.arguments:
                child = _argument_head(argument.start_token, argument.end_token, sentence.heads)
                if child is None:
                    skipped["gold_argument_without_unique_dependency_head"] += 1
                    continue
                gold_by_child[child].add(argument.role)
            candidate_children = set(gold_by_child)
            candidate_children.update(
                child for child, head in enumerate(sentence.heads)
                if head == predicate.token_index
            )
            for child in sorted(candidate_children):
                labels = gold_by_child.get(child, set())
                if len(labels) > 1:
                    skipped["conflicting_gold_labels"] += 1
                    continue
                gold = next(iter(labels)) if labels else NO_ROLE
                path = _dependency_path(
                    predicate.token_index, child, sentence.heads,
                    sentence.dependency_relations,
                )
                candidate = RoleCandidate(
                    predicate_lemma=predicate.lemma,
                    predicate_pos=sentence.pos[predicate.token_index],
                    argument_lemma=sentence.tokens[child].casefold(),
                    argument_pos=sentence.pos[child],
                    grammatical_relation=sentence.dependency_relations[child],
                    token_distance=child - predicate.token_index,
                    direction="left" if child < predicate.token_index else "right",
                    dependency_path=path,
                )
                prediction = model.predict(candidate).top_role
                confusion[gold][prediction] += 1
                counts["candidates"] += 1
                counts["correct"] += int(gold == prediction)
                if gold != NO_ROLE:
                    per_role[gold]["gold"] += 1
                if prediction != NO_ROLE:
                    per_role[prediction]["predicted"] += 1
                if gold == prediction and gold != NO_ROLE:
                    per_role[gold]["correct"] += 1
    classes = sorted(set(per_role) | {
        label for label in confusion if label != NO_ROLE
    })
    role_metrics = {}
    for role in classes:
        role_metrics[role] = _f1(
            per_role[role]["correct"],
            per_role[role]["predicted"],
            per_role[role]["gold"],
        )
    macro_f1 = sum(item["f1"] for item in role_metrics.values()) / max(1, len(role_metrics))
    return {
        "candidate_accuracy_including_no_role": counts["correct"] / max(1, counts["candidates"]),
        "candidate_count": counts["candidates"],
        "correct_candidates": counts["correct"],
        "macro_role_f1_excluding_no_role": macro_f1,
        "per_role": role_metrics,
        "confusion_matrix": {
            gold: dict(sorted(pred.items()))
            for gold, pred in sorted(confusion.items())
        },
        "skipped": dict(skipped),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", required=True)
    parser.add_argument("--report", required=True)
    args = parser.parse_args()
    rows, parse_failures = load_archive(Path(args.archive))
    train = [row for row in rows if row.split == "train"]
    validation = [row for row in rows if row.split == "validation"]
    test = [row for row in rows if row.split == "test"]
    train_docs = {row.document_id for row in train}
    validation_docs = {row.document_id for row in validation}
    overlap = train_docs & validation_docs
    if overlap:
        raise RuntimeError("document overlap between role training and validation")
    model = SemanticRoleLabeler().fit(train)
    metrics = evaluate(model, validation)
    report = {
        "schema": "WISE.SemanticRoleEvaluation.v1",
        "source": "MASC-CONLL / CoNLL-2008 PropBank-NomBank predicate-argument annotations",
        "evaluation_scope": "conditional_on_gold_predicate_and_gold_argument_span_heads",
        "not_measured": [
            "predicate detection", "argument boundary discovery",
            "semantic-role calibration", "end-to-end sentence meaning accuracy",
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
        "raw_text_in_report": False,
        "test_documents_used_for_training_or_selection": False,
    }
    Path(args.report).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
