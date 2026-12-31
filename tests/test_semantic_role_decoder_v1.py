from dataclasses import dataclass

import pytest

from wise_n.semantic_role_labeler_v1 import NO_ROLE, RoleCandidate, RolePrediction
from wise_n.semantic_role_decoder_v1 import PredicateRoleDecoder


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


def _row(doc, split, args):
    tokens = ("Ruth", "gave", "Ben", "book")
    return Sentence(
        doc, split, tokens, ("PROPN", "VERB", "PROPN", "NOUN"),
        (1, -1, 1, 1), ("nsubj", "ROOT", "iobj", "obj"),
        (Predicate(1, "give", tuple(Argument(role, index, index)
                                    for role, index in args)),),
    )


def _prediction(first, second):
    return [
        RolePrediction(((first, 0.51), ("A1" if first == "A0" else "A0", 0.49)), "role_candidate"),
        RolePrediction(((second, 0.51), ("A1" if second == "A0" else "A0", 0.49)), "role_candidate"),
    ]


def test_decoder_learns_predicate_level_role_cooccurrence():
    paired = [
        _row(f"paired-{index}", "train", [("A0", 0), ("A1", 3)])
        for index in range(12)
    ]
    no_role = [
        _row(f"no-role-{index}", "train", [])
        for index in range(12)
    ]
    train = paired + no_role
    decoder = PredicateRoleDecoder().fit(train)
    result = decoder.decode(_prediction("A0", "A0"))
    assert set(result) == {"A0", "A1"}
    assert decoder.summary()["uses_predicate_roleset"] is False


def test_decoder_rejects_non_training_sentences():
    with pytest.raises(ValueError, match="training-split"):
        PredicateRoleDecoder().fit([
            _row("validation-doc", "validation", [("A0", 0), ("A1", 3)])
        ])


def test_no_role_candidates_do_not_receive_pairwise_role_bonus():
    train = [
        _row(f"train-{index}", "train", [("A0", 0), ("A1", 3)])
        for index in range(4)
    ]
    decoder = PredicateRoleDecoder().fit(train)
    prediction = RolePrediction(((NO_ROLE, 0.8), ("A0", 0.2)), "no_role_candidate")
    assert decoder.decode([prediction]) == (NO_ROLE,)
