"""Deterministic validation-metric selection for WISE training runs."""
from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass
class BestCheckpointTracker:
    """Track the earliest epoch achieving the highest finite validation score."""

    metric_name: str = "validation_score"
    best_epoch: int = 0
    best_score: float = -math.inf

    def consider(self, epoch: int, score: float) -> bool:
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 1:
            raise ValueError("epoch must be a positive integer")
        if (isinstance(score, bool) or not isinstance(score, (int, float))
                or not math.isfinite(float(score)) or not 0.0 <= score <= 1.0):
            raise ValueError("validation score must be finite and between 0 and 1")
        if score > self.best_score:
            self.best_epoch = epoch
            self.best_score = float(score)
            return True
        return False
