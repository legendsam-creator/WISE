import pytest

from wise_n.checkpoint_selection_v1 import BestCheckpointTracker


def test_tracker_selects_highest_validation_score():
    tracker = BestCheckpointTracker("exact_f1")
    assert tracker.consider(1, 0.31)
    assert tracker.consider(2, 0.42)
    assert tracker.best_epoch == 2
    assert tracker.best_score == 0.42


def test_tracker_keeps_earlier_epoch_on_tie():
    tracker = BestCheckpointTracker("exact_f1")
    assert tracker.consider(1, 0.5)
    assert not tracker.consider(2, 0.5)
    assert tracker.best_epoch == 1


def test_tracker_does_not_replace_best_with_lower_score():
    tracker = BestCheckpointTracker()
    tracker.consider(1, 0.8)
    assert not tracker.consider(2, 0.7)
    assert tracker.best_epoch == 1


@pytest.mark.parametrize("epoch", [0, -1, True, 1.5])
def test_tracker_rejects_invalid_epoch(epoch):
    with pytest.raises(ValueError, match="positive integer"):
        BestCheckpointTracker().consider(epoch, 0.5)


@pytest.mark.parametrize("score", [float("nan"), float("inf"), -0.1, 1.1, True])
def test_tracker_rejects_invalid_validation_score(score):
    with pytest.raises(ValueError, match="finite and between 0 and 1"):
        BestCheckpointTracker().consider(1, score)
