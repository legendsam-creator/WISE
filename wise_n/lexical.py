"""Shared token representation; intentionally independent of numerical libraries."""

from __future__ import annotations

import re
from dataclasses import dataclass

TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?", re.IGNORECASE)


@dataclass(frozen=True)
class GroundedToken:
    token: str
    start: int
    end: int
    label: str
    confidence: float
