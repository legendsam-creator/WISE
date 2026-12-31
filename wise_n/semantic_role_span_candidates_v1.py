"""Input-derived predicate and argument-span candidates for WISE.

Predicate candidates are proposed from POS tags. For each proposed
predicate, every contiguous token span up to a fixed maximum length is
generated without reading semantic annotations or dependency heads.
Annotations are used only to assign supervised labels during fitting/evaluation.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Sequence

from wise_n.semantic_role_labeler_v1 import (
    NO_ROLE, RoleCandidate, SemanticRoleLabeler, candidate_features,
)


def is_predicate_pos(tag: str) -> bool:
    value = str(tag or "").strip().upper()
    return value in {"V", "VERB", "AUX"} or value.startswith("VB")


def predicate_candidates(sentence) -> tuple[int, ...]:
    return tuple(
        index for index, tag in enumerate(sentence.pos)
        if is_predicate_pos(tag)
    )


def _punctuation_pos(tag: str) -> bool:
    value = str(tag or "").strip().upper()
    return value in {".", ",", ":", "-LRB-", "-RRB-", "PUNCT"}


def span_candidates(sentence, predicate_index: int, *, max_span_tokens: int = 5):
    """Yield all input-derived spans; no gold argument spans/heads are read."""
    if max_span_tokens < 1:
        raise ValueError("max_span_tokens must be positive")
    size = len(sentence.tokens)
    for start in range(size):
        for end in range(start, min(size, start + max_span_tokens)):
            if start <= predicate_index <= end:
                continue
            if all(_punctuation_pos(sentence.pos[i]) for i in range(start, end + 1)):
                continue
            surface = " ".join(sentence.tokens[start:end + 1])
            pos_signature = "+".join(str(x).upper() for x in sentence.pos[start:end + 1])
            midpoint = (start + end) / 2.0
            distance = int(round(midpoint - predicate_index))
            yield (
                start, end,
                RoleCandidate(
                    predicate_lemma=sentence.tokens[predicate_index].casefold(),
                    predicate_pos=str(sentence.pos[predicate_index]),
                    argument_lemma=surface.casefold(),
                    argument_pos=pos_signature,
                    grammatical_relation="span_candidate",
                    token_distance=distance,
                    direction="left" if midpoint < predicate_index else "right",
                    dependency_path=(),
                ),
            )



def grammar_span_candidates(sentence, predicate_index: int, forest):
    """Yield one candidate per chart-derived phrase span."""
    categories_by_span = defaultdict(set)
    for start, end_exclusive, category in forest.spans():
        end = end_exclusive - 1
        if start < 0 or end < start or end >= len(sentence.tokens):
            continue
        if start <= predicate_index <= end:
            continue
        categories_by_span[(start, end)].add(str(category).upper())

    for (start, end), categories in sorted(categories_by_span.items()):
        surface = " ".join(sentence.tokens[start:end + 1])
        category_signature = "+".join(sorted(categories))
        midpoint = (start + end) / 2.0
        distance = int(round(midpoint - predicate_index))
        yield (
            start, end,
            RoleCandidate(
                predicate_lemma=sentence.tokens[predicate_index].casefold(),
                predicate_pos="VERB",
                argument_lemma=surface.casefold(),
                argument_pos=category_signature,
                grammatical_relation=f"phrase_{category_signature.casefold()}",
                token_distance=distance,
                direction="left" if midpoint < predicate_index else "right",
                dependency_path=(),
            ),
        )


def _forest_predicate_candidates(forest, token_count: int) -> tuple[int, ...]:
    """Detect verb candidates from the chart parser's own lexical POS proposals."""
    best = {}
    for item in forest.alternatives:
        if item.rule_id != "LEX" or item.end != item.start + 1:
            continue
        previous = best.get(item.start)
        if previous is None or item.score > previous[0]:
            best[item.start] = (item.score, item.symbol)
    return tuple(
        index for index in range(token_count)
        if index in best and is_predicate_pos(best[index][1])
    )



class DiscoveredSpanRoleLabeler(SemanticRoleLabeler):
    """Naive Bayes trained on input-generated spans, not gold argument heads."""

    schema = "WISE.DiscoveredSpanRoleLabeler.v1"

    def __init__(self, *, smoothing: float = 0.5, max_span_tokens: int = 5):
        super().__init__(smoothing=smoothing)
        if max_span_tokens < 1:
            raise ValueError("max_span_tokens must be positive")
        self.max_span_tokens = int(max_span_tokens)
        self.training_predicate_candidates = 0
        self.training_gold_predicates_found = 0
        self.training_gold_predicates_missed = 0
        self.training_span_candidates = 0
        self.training_gold_spans_outside_candidate_limit = 0
        self.training_conflicting_spans = 0

    def fit(self, sentences: Sequence[object]) -> "DiscoveredSpanRoleLabeler":
        if not sentences:
            raise ValueError("training sentences are required")
        if any(getattr(row, "split", None) != "train" for row in sentences):
            raise ValueError("fit accepts training-split sentences only")
        if any(not getattr(row, "document_id", None) for row in sentences):
            raise ValueError("every training sentence needs a document_id")

        self.class_counts.clear()
        self.feature_counts.clear()
        self.feature_totals.clear()
        self.vocabulary.clear()
        self.training_documents = frozenset(str(row.document_id) for row in sentences)
        self.training_sentences = len(sentences)
        self.training_candidates = 0
        self.unaligned_gold_arguments = 0
        self.conflicting_gold_candidates = 0
        self.training_predicate_candidates = 0
        self.training_gold_predicates_found = 0
        self.training_gold_predicates_missed = 0
        self.training_span_candidates = 0
        self.training_gold_spans_outside_candidate_limit = 0
        self.training_conflicting_spans = 0

        for sentence in sentences:
            gold_by_index = {pred.token_index: pred for pred in sentence.predicates}
            detected = predicate_candidates(sentence)
            self.training_predicate_candidates += len(detected)
            self.training_gold_predicates_found += sum(i in gold_by_index for i in detected)
            self.training_gold_predicates_missed += len(set(gold_by_index) - set(detected))

            for predicate_index in detected:
                gold_predicate = gold_by_index.get(predicate_index)
                labels_by_span = defaultdict(set)
                if gold_predicate is not None:
                    for argument in gold_predicate.arguments:
                        if argument.end_token - argument.start_token + 1 > self.max_span_tokens:
                            self.training_gold_spans_outside_candidate_limit += 1
                            continue
                        if argument.start_token <= predicate_index <= argument.end_token:
                            self.training_gold_spans_outside_candidate_limit += 1
                            continue
                        labels_by_span[(argument.start_token, argument.end_token)].add(argument.role)

                for start, end, candidate in span_candidates(
                    sentence, predicate_index, max_span_tokens=self.max_span_tokens
                ):
                    labels = labels_by_span.get((start, end), set())
                    if len(labels) > 1:
                        self.training_conflicting_spans += 1
                        continue
                    label = next(iter(labels)) if labels else NO_ROLE
                    self._observe(label, candidate_features(candidate))
                    self.training_span_candidates += 1
                    self.training_candidates += 1

        if not self.class_counts:
            raise ValueError("no input-generated predicate/span candidates found")
        return self

    def predict(self, candidate):
        """Use a fixed uniform class prior to counter generated-span imbalance."""
        from math import exp, log
        from wise_n.semantic_role_labeler_v1 import RolePrediction, candidate_features

        if not self.class_counts:
            raise RuntimeError("fit the discovered-span labeler before prediction")
        feature_values = set(candidate_features(candidate))
        vocab_size = max(1, len(self.vocabulary))
        class_total = max(1, len(self.class_counts))
        log_scores = {}
        for label in self.class_counts:
            score = -log(class_total)
            denominator = self.feature_totals[label] + self.smoothing * vocab_size
            for feature in feature_values:
                count = self.feature_counts[label].get(feature, 0)
                score += log((count + self.smoothing) / denominator)
            log_scores[label] = score
        maximum = max(log_scores.values())
        weights = {label: exp(value - maximum) for label, value in log_scores.items()}
        total = sum(weights.values())
        ranked = tuple(sorted(
            ((label, weight / total) for label, weight in weights.items()),
            key=lambda item: (-item[1], item[0]),
        ))
        top = ranked[0][0]
        status = "no_role_candidate" if top == NO_ROLE else "role_candidate"
        return RolePrediction(ranked_roles=ranked, status=status)

    def summary(self) -> dict:
        result = super().summary()
        result.update({
            "schema": self.schema,
            "candidate_generation": "POS_predicates_x_all_contiguous_spans",
            "max_span_tokens": self.max_span_tokens,
            "uses_gold_argument_boundaries_for_candidate_generation": False,
            "uses_gold_argument_heads_for_candidate_generation": False,
            "uses_dependency_tree_features": False,
            "predicate_candidates_in_training": self.training_predicate_candidates,
            "gold_predicates_found_by_pos_detector": self.training_gold_predicates_found,
            "gold_predicates_missed_by_pos_detector": self.training_gold_predicates_missed,
            "input_generated_span_candidates": self.training_span_candidates,
            "gold_spans_outside_candidate_generator": self.training_gold_spans_outside_candidate_limit,
            "conflicting_span_labels": self.training_conflicting_spans,
            "class_prior": "uniform_balanced",
            "training_class_counts": dict(sorted(self.class_counts.items())),
        })
        return result


class GrammarSpanRoleLabeler(DiscoveredSpanRoleLabeler):
    """Semantic role model trained on WISE chart-parser phrase proposals."""

    schema = "WISE.GrammarSpanRoleLabeler.v1"

    def fit(self, sentences: Sequence[object], parser) -> "GrammarSpanRoleLabeler":
        if not sentences:
            raise ValueError("training sentences are required")
        if any(getattr(row, "split", None) != "train" for row in sentences):
            raise ValueError("fit accepts training-split sentences only")
        if any(not getattr(row, "document_id", None) for row in sentences):
            raise ValueError("every training sentence needs a document_id")

        self.class_counts.clear()
        self.feature_counts.clear()
        self.feature_totals.clear()
        self.vocabulary.clear()
        self.training_documents = frozenset(str(row.document_id) for row in sentences)
        self.training_sentences = len(sentences)
        self.training_candidates = 0
        self.unaligned_gold_arguments = 0
        self.conflicting_gold_candidates = 0
        self.training_predicate_candidates = 0
        self.training_gold_predicates_found = 0
        self.training_gold_predicates_missed = 0
        self.training_span_candidates = 0
        self.training_gold_spans_outside_candidate_limit = 0
        self.training_conflicting_spans = 0
        self.training_parse_failures = 0
        self.training_complete_parses = 0
        self.training_token_limit_skips = 0

        for sentence in sentences:
            try:
                forest = parser.parse(sentence.tokens)
            except ValueError as exc:
                if "sentence exceeds chart token limit" not in str(exc):
                    raise
                self.training_parse_failures += 1
                self.training_token_limit_skips += 1
                gold_by_index = {pred.token_index: pred for pred in sentence.predicates}
                self.training_gold_predicates_missed += len(gold_by_index)
                continue
            self.training_complete_parses += int(forest.complete)
            self.training_parse_failures += int(not forest.complete)
            detected = _forest_predicate_candidates(forest, len(sentence.tokens))
            gold_by_index = {pred.token_index: pred for pred in sentence.predicates}
            self.training_predicate_candidates += len(detected)
            self.training_gold_predicates_found += sum(i in gold_by_index for i in detected)
            self.training_gold_predicates_missed += len(set(gold_by_index) - set(detected))

            for predicate_index in detected:
                gold_predicate = gold_by_index.get(predicate_index)
                proposed = list(grammar_span_candidates(sentence, predicate_index, forest))
                proposed_keys = {(start, end) for start, end, _candidate in proposed}
                labels_by_span = defaultdict(set)
                if gold_predicate is not None:
                    for argument in gold_predicate.arguments:
                        key = (argument.start_token, argument.end_token)
                        if key not in proposed_keys:
                            self.training_gold_spans_outside_candidate_limit += 1
                            continue
                        labels_by_span[key].add(argument.role)

                for start, end, candidate in proposed:
                    labels = labels_by_span.get((start, end), set())
                    if len(labels) > 1:
                        self.training_conflicting_spans += 1
                        continue
                    label = next(iter(labels)) if labels else NO_ROLE
                    self._observe(label, candidate_features(candidate))
                    self.training_span_candidates += 1
                    self.training_candidates += 1

        if not self.class_counts:
            raise ValueError("chart parser produced no predicate/span candidates")
        self.parser_summary = parser.summary()
        return self

    def summary(self) -> dict:
        result = super().summary()
        result.update({
            "schema": self.schema,
            "candidate_generation": "WISE_grammar_chart_phrase_spans",
            "uses_gold_argument_boundaries_for_candidate_generation": False,
            "uses_gold_argument_heads_for_candidate_generation": False,
            "uses_gold_dependency_tree_for_candidate_generation": False,
            "uses_gold_pos_for_predicate_detection": False,
            "class_prior": "uniform_balanced",
            "training_class_counts": dict(sorted(self.class_counts.items())),
            "training_parse_failures": self.training_parse_failures,
            "training_token_limit_skips": self.training_token_limit_skips,
            "training_complete_parses": self.training_complete_parses,
            "grammar_parser": self.parser_summary,
        })
        return result

