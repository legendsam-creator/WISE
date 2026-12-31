import numpy as np

from benchmarks.gap_candidate_ranker_v1 import fit_ranker
from wise_n.document_meaning_v1 import CANDIDATE_RANKER_FEATURES


def test_candidate_ranker_learns_supported_pairwise_feature_weights():
    index = {name: position for position, name in enumerate(CANDIDATE_RANKER_FEATURES)}
    features = np.zeros((200, len(index)), dtype=np.float64)
    labels = np.zeros(200, dtype=np.float64)
    for row in range(100):
        features[row, index["bias"]] = 1.0
        features[row, index["object_role"]] = 1.0
        features[row + 100, index["bias"]] = 1.0
        features[row + 100, index["subject_role"]] = 1.0
        labels[row] = 1.0

    weights = fit_ranker(features, labels, iterations=1200)
    assert weights[index["object_role"]] > 0
    assert weights[index["subject_role"]] < 0
    assert np.all(np.isfinite(weights))


def test_candidate_ranker_refuses_tiny_or_single_class_training_data():
    features = np.zeros((20, len(CANDIDATE_RANKER_FEATURES)), dtype=np.float64)
    labels = np.zeros(20, dtype=np.float64)
    try:
        fit_ranker(features, labels)
    except ValueError as error:
        assert "at least 100" in str(error)
    else:
        raise AssertionError("tiny candidate-ranker training data was accepted")
