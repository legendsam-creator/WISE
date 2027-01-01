from dataclasses import dataclass

from wise_n.neural_semantic_role_span_v1 import (
    NO_ROLE, candidate_spans, labels_for_predicate, sentence_training_examples,
)


@dataclass(frozen=True)
class Argument:
    role: str
    start_token: int
    end_token: int


@dataclass(frozen=True)
class Predicate:
    token_index: int
    arguments: tuple[Argument, ...]


@dataclass(frozen=True)
class Sentence:
    document_id: str
    sentence_id: str
    tokens: tuple[str, ...]
    predicates: tuple[Predicate, ...]


def _row():
    return Sentence(
        "doc-1", "sent-1",
        ("Ruth", "gave", "the", "book", "yesterday"),
        (Predicate(1, (Argument("A0", 0, 0), Argument("A1", 2, 3))),),
    )


def test_span_candidates_exclude_predicate_and_obey_width():
    spans = list(candidate_spans(5, 1, max_span_tokens=2))
    assert (1, 1) not in spans
    assert (0, 1) not in spans
    assert all(end - start + 1 <= 2 for start, end in spans)


def test_gold_role_labels_are_attached_after_candidate_generation():
    labels = labels_for_predicate(_row().predicates[0], 5)
    assert labels[(0, 0)] == {"A0"}
    assert labels[(2, 3)] == {"A1"}
    assert NO_ROLE not in {role for roles in labels.values() for role in roles}


def test_negative_sampling_is_deterministic_and_keeps_all_positive_spans():
    row = _row()
    first = sentence_training_examples(row, max_span_tokens=2, seed=41)
    second = sentence_training_examples(row, max_span_tokens=2, seed=41)
    assert first == second
    assert (1, (0, 0), "A0") in first
    assert (1, (2, 3), "A1") in first
    assert any(label == NO_ROLE for _, _, label in first)
