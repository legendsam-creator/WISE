from dataclasses import dataclass

from wise_n.neural_semantic_role_span_v1 import (
    NO_ROLE, PredicateConditionedSpanScorer, candidate_spans, labels_for_predicate, make_role_vocabulary, sentence_training_examples,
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



def test_predicate_overlapping_gold_span_is_explicitly_rejected():
    row = Sentence(
        "doc-overlap", "sent-overlap",
        ("Ruth", "gave", "the", "book"),
        (Predicate(1, (
            Argument("PREDICATE_OVERLAP", 1, 2),
            Argument("A0", 0, 0),
        )),),
    )
    assert "PREDICATE_OVERLAP" not in make_role_vocabulary([row])
    assert "A0" in make_role_vocabulary([row])
    import pytest
    with pytest.raises(ValueError, match="not representable"):
        sentence_training_examples(row, max_span_tokens=3)


def test_every_training_gold_span_is_in_the_shared_candidate_set():
    row = _row()
    for predicate in row.predicates:
        candidates = set(candidate_spans(
            len(row.tokens), predicate.token_index, max_span_tokens=5
        ))
        labels = labels_for_predicate(predicate, max_span_tokens=5)
        assert set(labels).issubset(candidates)
    examples = sentence_training_examples(row, max_span_tokens=5)
    assert all(span in set(candidate_spans(
        len(row.tokens), predicate_index, max_span_tokens=5
    )) for predicate_index, span, _label in examples)



def test_vectorized_span_pooling_matches_reference_and_backpropagates():
    import pytest
    torch = pytest.importorskip("torch")

    class ReturnFeatures(torch.nn.Module):
        def forward(self, values):
            return values

    scorer = PredicateConditionedSpanScorer(
        torch.nn.Linear(4, 4), hidden_size=4,
        role_labels=("A0",), width_dim=3,
    )
    scorer.classifier = ReturnFeatures()
    states = torch.arange(20, dtype=torch.float32).reshape(5, 4).requires_grad_()
    spans = [(0, 0), (2, 3), (0, 4)]

    features = scorer.score_spans(states, predicate_index=1, spans=spans)
    pooled = features[:, 12:16]
    expected = torch.stack([
        states[start:end + 1].mean(dim=0) for start, end in spans
    ])
    torch.testing.assert_close(pooled, expected)
    features.sum().backward()
    assert states.grad is not None
    assert torch.isfinite(states.grad).all()


def test_checkpoint_rejects_role_label_reordering_before_loading_weights():
    import pytest
    torch = pytest.importorskip("torch")

    source = PredicateConditionedSpanScorer(
        torch.nn.Linear(4, 4), hidden_size=4,
        role_labels=("A0", NO_ROLE),
    )
    target = PredicateConditionedSpanScorer(
        torch.nn.Linear(4, 4), hidden_size=4,
        role_labels=(NO_ROLE, "A0"),
    )
    before = {
        key: value.detach().clone()
        for key, value in target.classifier.state_dict().items()
    }
    with pytest.raises(ValueError, match="role-label ordering"):
        target.load_state_dict(source.state_dict())
    after = target.classifier.state_dict()
    for key in before:
        torch.testing.assert_close(after[key], before[key])
