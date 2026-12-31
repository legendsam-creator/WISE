"""Validation-only diagnostics grouping semantic-role errors by predicate sense."""
from __future__ import annotations
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.evaluate_grammar_chart_parser_v1 import load_archive
from wise_n.semantic_role_labeler_v1 import (
    NO_ROLE, RoleCandidate, SemanticRoleLabeler, _argument_head, _dependency_path,
)



def _sense_features(row, predicate):
    index = predicate.token_index
    features = {
        f"lemma={predicate.lemma.casefold()}",
        f"pos={row.pos[index].upper()}",
    }
    for offset in (-2, -1, 1, 2):
        j = index + offset
        if 0 <= j < len(row.tokens):
            features.add(f"ctx{offset}:word={row.tokens[j].casefold()}")
            features.add(f"ctx{offset}:pos={row.pos[j].upper()}")
            features.add(
                f"ctx{offset}:rel={row.dependency_relations[j].casefold()}"
            )
    for child, head in enumerate(row.heads):
        if head == index:
            features.add(
                f"child={row.dependency_relations[child].casefold()}|"
                f"{row.pos[child].upper()}|{row.tokens[child].casefold()}"
            )
    head = row.heads[index]
    if 0 <= head < len(row.tokens):
        features.add(f"parent={row.dependency_relations[index].casefold()}|"
                     f"{row.pos[head].upper()}|{row.tokens[head].casefold()}")
    return features


class _PredicateSenseNB:
    def __init__(self, smoothing=0.5):
        self.smoothing = smoothing
        self.classes = Counter()
        self.features = defaultdict(Counter)
        self.totals = Counter()
        self.vocab = set()

    def fit(self, rows):
        for row in rows:
            for predicate in row.predicates:
                label = f"{predicate.lemma.casefold()}.{predicate.roleset}"
                values = _sense_features(row, predicate)
                self.classes[label] += 1
                for value in values:
                    self.features[label][value] += 1
                    self.totals[label] += 1
                    self.vocab.add(value)
        return self

    def predict(self, row, predicate):
        values = _sense_features(row, predicate)
        size = max(1, len(self.vocab))
        total = sum(self.classes.values())
        scores = {}
        for label, count in self.classes.items():
            score = __import__("math").log(count / total)
            denominator = self.totals[label] + self.smoothing * size
            for value in values:
                score += __import__("math").log(
                    (self.features[label][value] + self.smoothing) /
                    denominator
                )
            scores[label] = score
        return max(scores, key=scores.get)

def _sense_metrics(train, validation):
    model = _PredicateSenseNB().fit(train)
    gold_counts = Counter()
    predicted_counts = Counter()
    correct_counts = Counter()
    total = correct = 0
    seen_total = seen_correct = 0
    unseen_total = unseen_correct = 0
    for row in validation:
        for predicate in row.predicates:
            gold = f"{predicate.lemma.casefold()}.{predicate.roleset}"
            predicted = model.predict(row, predicate)
            gold_counts[gold] += 1
            predicted_counts[predicted] += 1
            total += 1
            matched = gold == predicted
            correct += int(matched)
            if matched:
                correct_counts[gold] += 1
            if model.classes[gold]:
                seen_total += 1
                seen_correct += int(matched)
            else:
                unseen_total += 1
                unseen_correct += int(matched)
    labels = set(gold_counts) | set(predicted_counts)
    f1s = []
    for label in labels:
        tp = correct_counts[label]
        precision = tp / predicted_counts[label] if predicted_counts[label] else 0
        recall = tp / gold_counts[label] if gold_counts[label] else 0
        f1s.append(2 * precision * recall / (precision + recall)
                   if precision + recall else 0)
    return {
        "accuracy": correct / max(1, total),
        "macro_f1": sum(f1s) / max(1, len(f1s)),
        "predicate_instances": total,
        "seen_sense_accuracy": seen_correct / max(1, seen_total),
        "seen_sense_instances": seen_total,
        "unseen_sense_accuracy": unseen_correct / max(1, unseen_total),
        "unseen_sense_instances": unseen_total,
        "classes": len(model.classes),
        "model": "multinomial_naive_bayes_lemma_context",
    }

def diagnose(train, validation):
    model = SemanticRoleLabeler().fit(train)
    train_senses = Counter(
        (p.lemma.casefold(), p.roleset)
        for row in train for p in row.predicates
    )
    validation_senses = Counter(
        (p.lemma.casefold(), p.roleset)
        for row in validation for p in row.predicates
    )
    role_confusion = defaultdict(Counter)
    by_roleset = defaultdict(Counter)
    by_lemma = defaultdict(Counter)
    by_path = defaultdict(Counter)
    counts = Counter()
    for row in validation:
        for pred in row.predicates:
            labels_by_head = defaultdict(set)
            for arg in pred.arguments:
                head = _argument_head(arg.start_token, arg.end_token, row.heads)
                if head is not None:
                    labels_by_head[head].add(arg.role)
            candidates = set(labels_by_head)
            candidates.update(i for i, head in enumerate(row.heads)
                              if head == pred.token_index)
            for child in sorted(candidates):
                labels = labels_by_head[child]
                if len(labels) > 1:
                    counts["conflicting_candidates_skipped"] += 1
                    continue
                gold = next(iter(labels)) if labels else NO_ROLE
                path = _dependency_path(pred.token_index, child, row.heads,
                                         row.dependency_relations)
                candidate = RoleCandidate(
                    predicate_lemma=pred.lemma,
                    predicate_pos=row.pos[pred.token_index],
                    argument_lemma=row.tokens[child].casefold(),
                    argument_pos=row.pos[child],
                    grammatical_relation=row.dependency_relations[child],
                    token_distance=child - pred.token_index,
                    direction="left" if child < pred.token_index else "right",
                    dependency_path=path,
                )
                predicted = model.predict(candidate).top_role
                pair = f"{gold}->{predicted}"
                role_confusion[gold][predicted] += 1
                by_roleset[f"{pred.lemma.casefold()}.{pred.roleset}"][pair] += 1
                by_lemma[pred.lemma.casefold()][pair] += 1
                by_path[">".join(path) if path else "UNCONNECTED"][pair] += 1
                counts["candidates"] += 1
                counts["correct"] += int(gold == predicted)
                counts["errors"] += int(gold != predicted)

    swaps = ("A0->A1", "A1->A0", "ARG0->ARG1", "ARG1->ARG0")
    def top_errors(groups, limit=25):
        ranked = []
        for key, matrix in groups.items():
            errors = sum(n for pair, n in matrix.items()
                         if pair.split("->")[0] != pair.split("->")[1])
            if errors:
                ranked.append((key, errors, matrix))
        ranked.sort(key=lambda item: (-item[1], str(item[0])))
        return [
            {"key": key, "errors": errors,
             "a0_a1_swaps": sum(matrix[p] for p in swaps)}
            for key, errors, matrix in ranked[:limit]
        ]

    sense_instances = sum(validation_senses.values())
    seen_instances = sum(n for sense, n in validation_senses.items()
                         if train_senses[sense])
    ambiguous_lemmas = {
        lemma for lemma, _sense in train_senses
        if sum(1 for l, _s in train_senses if l == lemma) > 1
    }
    ambiguous_instances = sum(
        n for (lemma, _sense), n in validation_senses.items()
        if lemma in ambiguous_lemmas
    )
    swap_totals = Counter()
    for gold, predicted_counts in role_confusion.items():
        for predicted, n in predicted_counts.items():
            pair = f"{gold}->{predicted}"
            if pair in swaps:
                swap_totals[pair] += n

    return {
        "schema": "WISE.SemanticRoleSenseDiagnostics.v1",
        "scope": "validation_only_conditional_on_gold_predicates_and_argument_heads",
        "training": {
            "sentences": len(train),
            "documents": len({r.document_id for r in train}),
            "predicate_sense_pairs": len(train_senses),
        },
        "predicate_sense_prediction": _sense_metrics(train, validation),
        "validation": {
            "sentences": len(validation),
            "documents": len({r.document_id for r in validation}),
            "predicate_instances": sense_instances,
            "predicate_sense_instances_seen_in_training": seen_instances,
            "predicate_sense_training_coverage": seen_instances / max(1, sense_instances),
            "instances_with_lemma_having_multiple_train_senses": ambiguous_instances,
            "candidate_count": counts["candidates"],
            "candidate_accuracy": counts["correct"] / max(1, counts["candidates"]),
            "candidate_errors": counts["errors"],
            "a0_a1_swap_counts": {
                pair: swap_totals[pair] for pair in swaps
            },
            "largest_roleset_error_buckets": top_errors(by_roleset),
            "largest_predicate_lemma_error_buckets": top_errors(by_lemma),
            "largest_dependency_path_error_buckets": top_errors(by_path),
        },
        "controls": {
            "test_split_used": False,
            "raw_text_emitted": False,
            "gold_roleset_used_as_model_feature": False,
            "gold_roleset_used_only_for_posthoc_grouping": True,
        },
    }

def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--archive", required=True)
    cli.add_argument("--report", required=True)
    args = cli.parse_args()
    rows, _failures = load_archive(Path(args.archive))
    train = [r for r in rows if r.split == "train"]
    validation = [r for r in rows if r.split == "validation"]
    if {r.document_id for r in train} & {r.document_id for r in validation}:
        raise RuntimeError("document overlap between train and validation")
    report = diagnose(train, validation)
    Path(args.report).write_text(json.dumps(report, indent=2) + "\n",
                                 encoding="utf-8")
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
