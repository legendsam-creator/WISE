from dataclasses import dataclass

import pytest

from wise_n.semantic_role_span_candidates_v1 import (
    DiscoveredSpanRoleLabeler, predicate_candidates, span_candidates,
)


@dataclass(frozen=True)
class Argument:
    role: str
    start_token: int
    end_token: int


@dataclass(frozen=True)
class Predicate:
    token_index: int
    lemma: str
    arguments: tuple[Argument, ...]


@dataclass(frozen=True)
class Sentence:
    document_id: str
    split: str
    tokens: tuple[str, ...]
    pos: tuple[str, ...]
    heads: tuple[int, ...]
    dependency_relations: tuple[str, ...]
    predicates: tuple[Predicate, ...]


def _sentence(doc, split, args):
    tokens = ("Ruth", "gave", "the", "old", "book", "yesterday")
    pos = ("PROPN", "VERB", "DET", "ADJ", "NOUN", "ADV")
    heads = (1, -1, 4, 4, 1, 1)
    rels = ("nsubj", "ROOT", "det", "amod", "obj", "advmod")
    return Sentence(doc, split, tokens, pos, heads, rels, (
        Predicate(1, "give", tuple(Argument(*item) for item in args)),
    ))


def test_span_candidates_are_generated_without_gold_argument_boundaries():
    row = _sentence("doc-a", "train", [("A1", 2, 4)])
    candidates = list(span_candidates(row, 1, max_span_tokens=3))
    assert (2, 4) in {(start, end) for start, end, _ in candidates}
    assert all(not (start <= 1 <= end) for start, end, _ in candidates)


def test_predicate_detection_uses_pos_not_gold_predicate_list():
    row = _sentence("doc-b", "validation", [])
    assert predicate_candidates(row) == (1,)


def test_discovered_span_model_trains_on_generated_spans():
    train = [
        _sentence(f"train-{index}", "train", [("A1", 2, 4)])
        for index in range(3)
    ]
    model = DiscoveredSpanRoleLabeler(max_span_tokens=3).fit(train)
    summary = model.summary()
    assert summary["uses_gold_argument_boundaries_for_candidate_generation"] is False
    assert summary["uses_gold_argument_heads_for_candidate_generation"] is False
    assert summary["input_generated_span_candidates"] > 0
    candidate = next(
        candidate for start, end, candidate in span_candidates(
            train[0], 1, max_span_tokens=3
        ) if (start, end) == (2, 4)
    )
    assert model.predict(candidate).top_role == "A1"
    assert model.summary()["class_prior"] == "uniform_balanced"


def test_discovered_span_model_rejects_validation_training_data():
    with pytest.raises(ValueError, match="training-split"):
        DiscoveredSpanRoleLabeler().fit([
            _sentence("validation-doc", "validation", [("A1", 2, 4)])
        ])
