from types import SimpleNamespace

import numpy as np
import pytest

from wise_n.feedback_reliability_v1 import (
    FEATURE_NAMES,
    candidate_feature_rows,
    document_fold,
    fit_logistic_reliability_model,
)


def candidate(name, synset=None):
    return SimpleNamespace(candidate_id=name, synset_id=synset or f"oewn-{name}")


def relation(candidate_id, synset_id, feature, kind, docs):
    return SimpleNamespace(
        candidate_id=candidate_id,
        synset_id=synset_id,
        feature=feature,
        relation=kind,
        document_count=docs,
    )


def test_document_fold_is_stable_and_groups_same_source_document():
    assert document_fold("news", "doc-1") == document_fold("news", "doc-1")
    assert 0 <= document_fold("news", "doc-1", n_splits=7) < 7
    assert document_fold("news", "doc-1") != document_fold("fiction", "doc-1")


@pytest.mark.parametrize("n_splits", [0, 1, True, 2.5])
def test_document_fold_rejects_invalid_fold_count(n_splits):
    with pytest.raises(ValueError):
        document_fold("news", "doc", n_splits=n_splits)


def test_candidate_features_are_numeric_and_separate_evidence_families():
    candidates = (candidate("a"), candidate("b"))
    rows = candidate_feature_rows(
        candidates,
        {"a": 0.7, "b": 0.3},
        (
            relation("b", "oewn-b", "syn:frame:n:N:V", "contradicts", 5),
            relation("b", "oewn-b", "vrel:subj:pilot", "contradicts", 4),
            relation("b", "oewn-b", "p:n:pilot", "supports", 3),
        ),
    )
    assert len(rows) == 2
    assert len(rows[0].features) == len(FEATURE_NAMES)
    assert rows[0].features[6] == 1.0
    assert rows[1].features[8] == 2.0
    # Family counts are split by relation polarity: these two are contradictions.
    assert rows[1].features[14] == 1.0  # syntax_contradiction_count
    assert rows[1].features[16] == 1.0  # verb_relation_contradiction_count
    assert rows[1].features[17] == 1.0  # phrase_support_count
    assert all(np.isfinite(row.features).all() for row in rows)


def test_candidate_features_reject_unknown_or_invalid_scores():
    candidates = (candidate("a"),)
    with pytest.raises(ValueError):
        candidate_feature_rows(candidates, {"other": 1.0}, ())
    with pytest.raises(ValueError):
        candidate_feature_rows(candidates, {"a": float("nan")}, ())


def test_logistic_reliability_model_learns_separable_signal():
    x = [
        [0.9] + [0.0] * (len(FEATURE_NAMES) - 1),
        [0.8] + [0.1] * (len(FEATURE_NAMES) - 1),
        [0.2] + [0.8] * (len(FEATURE_NAMES) - 1),
        [0.1] + [0.9] * (len(FEATURE_NAMES) - 1),
    ] * 20
    y = [1, 1, 0, 0] * 20
    model = fit_logistic_reliability_model(x, y)
    probabilities = model.predict_proba(x)
    assert probabilities[0] > probabilities[2]
    assert probabilities[1] > probabilities[3]
    assert probabilities.min() >= 0.0
    assert probabilities.max() <= 1.0


def test_logistic_model_rejects_single_class_and_bad_shapes():
    with pytest.raises(ValueError):
        fit_logistic_reliability_model([[0.0] * len(FEATURE_NAMES)] * 2, [1, 1])
    with pytest.raises(ValueError):
        fit_logistic_reliability_model([[0.0, 1.0]], [0])
