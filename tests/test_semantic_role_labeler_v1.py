from dataclasses import dataclass

import pytest

from wise_n.semantic_role_labeler_v1 import (
    NO_ROLE, RoleCandidate, SemanticRoleLabeler, candidate_features,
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


def _row(doc, split, tokens, pos, heads, rels, pred, args):
    # Fixtures specify one relation per non-root token; insert the root edge.
    relation_values = list(rels)
    if len(relation_values) == len(tokens) - 1:
        relation_values.insert(pred, "ROOT")
    return Sentence(
        doc, split, tuple(tokens), tuple(pos), tuple(heads), tuple(relation_values),
        (Predicate(pred, tokens[pred].casefold(), tuple(
            Argument(role, start, end) for role, start, end in args
        )),),
    )


def test_role_labeler_learns_role_contrasts_and_no_role_candidates():
    train = [
        _row("train-a", "train", ["Ruth", "gave", "Ben", "book", "yesterday"],
             ["PROPN", "VERB", "PROPN", "NOUN", "ADV"], (1, -1, 1, 1, 1),
             ("nsubj", "iobj", "obj", "advmod"), 1,
             [("ARG0", 0, 0), ("ARG2", 2, 2), ("ARG1", 3, 3)]),
        _row("train-b", "train", ["Maya", "gave", "Lee", "parcel"],
             ["PROPN", "VERB", "PROPN", "NOUN"], (1, -1, 1, 1),
             ("nsubj", "iobj", "obj"), 1,
             [("ARG0", 0, 0), ("ARG2", 2, 2), ("ARG1", 3, 3)]),
    ]
    model = SemanticRoleLabeler().fit(train)

    assert model.predict(RoleCandidate("give", "VERB", "ruth", "PROPN", "nsubj", -1, "left")).top_role == "ARG0"
    assert model.predict(RoleCandidate("give", "VERB", "ben", "PROPN", "iobj", 1, "right")).top_role == "ARG2"
    assert model.predict(RoleCandidate("give", "VERB", "book", "NOUN", "obj", 2, "right")).top_role == "ARG1"
    assert model.summary()["includes_no_role_class"] is True
    assert model.summary()["predictions_auto_accepted"] is False


def test_role_labeler_rejects_validation_or_test_training_rows():
    with pytest.raises(ValueError, match="training-split"):
        SemanticRoleLabeler().fit([
            _row("validation-a", "validation", ["Ruth", "gave", "Ben"],
                 ["PROPN", "VERB", "PROPN"], (1, -1, 1),
                 ("nsubj", "iobj"), 1, [("ARG0", 0, 0), ("ARG2", 2, 2)])
        ])


def test_prediction_is_ranked_and_explicitly_uncalibrated():
    train = [
        _row("train-a", "train", ["Ruth", "gave", "Ben"],
             ["PROPN", "VERB", "PROPN"], (1, -1, 1),
             ("nsubj", "iobj"), 1, [("ARG0", 0, 0), ("ARG2", 2, 2)])
    ]
    prediction = SemanticRoleLabeler().fit(train).predict(
        RoleCandidate("give", "VERB", "ruth", "PROPN", "nsubj", -1, "left")
    )
    assert prediction.ranked_roles
    assert prediction.score_kind == "uncalibrated_softmax"
    assert prediction.status == "role_candidate"
    assert 0.0 <= prediction.score <= 1.0


def test_candidate_features_encode_nominal_governor_context():
    candidate = RoleCandidate(
        predicate_lemma="support",
        predicate_pos="VERB",
        argument_lemma="programme",
        argument_pos="NOUN",
        grammatical_relation="nmod",
        dependency_path=("DOWN:NMOD",),
        argument_parent_pos="NOUN",
        argument_parent_relation="nsubj",
        argument_grandparent_relation="root",
        argument_parent_children=("object|NOUN", "subject|PROPN"),
    )
    features = set(candidate_features(candidate))
    assert "argument_parent_pos=NOUN" in features
    assert "argument_parent_relation=subject" in features
    assert "argument_grandparent_relation=root" in features
    assert "path_parent=DOWN:NMOD|NOUN|subject" in features
    assert "argument_parent_sibling=object|NOUN" in features
    assert "argument_parent_sibling=subject|PROPN" in features
    assert "governor_frame=NOUN|subject|object|NOUN,subject|PROPN" in features
