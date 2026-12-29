from __future__ import annotations

import json
import math
import zlib
from collections import Counter
from pathlib import Path
from typing import Iterable

import numpy as np

from .lexical import GroundedToken, TOKEN_RE
from .ontology import LABELS, OTHER_WORDS, PRIMITIVES

LABEL_TO_ID = {name: i for i, name in enumerate(LABELS)}


def _features(token: str, dim: int) -> tuple[np.ndarray, np.ndarray]:
    token = token.lower().strip("'-")
    counts: Counter[int] = Counter()
    counts[zlib.crc32(("w:" + token).encode()) % dim] += 2.0
    padded = f"^{token}$"
    for n in (2, 3, 4):
        for i in range(max(0, len(padded) - n + 1)):
            counts[zlib.crc32((f"c{n}:" + padded[i:i+n]).encode()) % dim] += 0.35
    norm = math.sqrt(sum(v * v for v in counts.values())) or 1.0
    ids = np.fromiter(counts.keys(), dtype=np.int32)
    vals = np.fromiter((v / norm for v in counts.values()), dtype=np.float32)
    return ids, vals


class TinyLexicalGrounder:
    """Small supervised lexical grounding model; it predicts primitives, not tasks."""

    def __init__(self, weights: np.ndarray, bias: np.ndarray, dimension: int = 1024):
        if weights.shape != (len(LABELS), dimension):
            raise ValueError("invalid semantic-grounder weight shape")
        self.weights = weights.astype(np.float32, copy=False)
        self.bias = bias.astype(np.float32, copy=False)
        self.dimension = int(dimension)

    @classmethod
    def training_examples(cls, repeats: int = 8) -> list[tuple[str, str]]:
        examples: list[tuple[str, str]] = []
        for label, aliases in PRIMITIVES.items():
            for alias in aliases:
                for _ in range(repeats):
                    examples.append((alias, label))
        for word in OTHER_WORDS:
            for _ in range(max(2, repeats // 2)):
                examples.append((word, "OTHER"))
        return examples

    @classmethod
    def train(
        cls,
        examples: Iterable[tuple[str, str]] | None = None,
        dimension: int = 1024,
        epochs: int = 90,
        learning_rate: float = 0.45,
        l2: float = 0.0002,
        seed: int = 23,
    ) -> "TinyLexicalGrounder":
        rng = np.random.default_rng(seed)
        rows = list(examples if examples is not None else cls.training_examples())
        if not rows:
            raise ValueError("grounder needs training examples")
        prepared: list[tuple[np.ndarray, np.ndarray, int]] = []
        for token, label in rows:
            if label not in LABEL_TO_ID:
                raise ValueError(f"unknown semantic label: {label}")
            ids, vals = _features(token, dimension)
            prepared.append((ids, vals, LABEL_TO_ID[label]))
        weights = np.zeros((len(LABELS), dimension), dtype=np.float32)
        bias = np.zeros(len(LABELS), dtype=np.float32)
        for epoch in range(epochs):
            order = rng.permutation(len(prepared))
            rate = learning_rate * (1.0 - 0.25 * epoch / max(1, epochs - 1))
            for ix in order:
                ids, vals, target = prepared[int(ix)]
                logits = weights[:, ids] @ vals + bias
                logits -= np.max(logits)
                probs = np.exp(logits)
                probs /= probs.sum()
                probs[target] -= 1.0
                grad = probs.astype(np.float32)
                weights[:, ids] -= rate * (grad[:, None] * vals[None, :] + l2 * weights[:, ids])
                bias -= rate * grad
        return cls(weights, bias, dimension)

    def predict_token(self, token: str) -> tuple[str, float, dict[str, float]]:
        ids, vals = _features(token, self.dimension)
        logits = self.weights[:, ids] @ vals + self.bias
        logits -= np.max(logits)
        probs = np.exp(logits)
        probs /= probs.sum()
        ix = int(np.argmax(probs))
        return LABELS[ix], float(probs[ix]), {k: float(probs[i]) for i, k in enumerate(LABELS)}

    def ground(self, text: str, threshold: float = 0.55) -> list[GroundedToken]:
        found: list[GroundedToken] = []
        for match in TOKEN_RE.finditer(text.lower()):
            token = match.group(0)
            label, confidence, _ = self.predict_token(token)
            if label != "OTHER" and confidence >= threshold:
                found.append(GroundedToken(token, match.start(), match.end(), label, confidence))
        return found

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path, weights=self.weights, bias=self.bias,
            dimension=np.array([self.dimension], dtype=np.int32),
            labels=np.array(LABELS),
        )

    @classmethod
    def load(cls, path: str | Path) -> "TinyLexicalGrounder":
        data = np.load(path, allow_pickle=False)
        labels = tuple(str(x) for x in data["labels"])
        if labels != LABELS:
            raise ValueError("semantic ontology schema mismatch")
        return cls(data["weights"], data["bias"], int(data["dimension"][0]))

    @property
    def parameter_count(self) -> int:
        return int(self.weights.size + self.bias.size)

    @property
    def raw_bytes(self) -> int:
        return int(self.weights.nbytes + self.bias.nbytes)


def write_training_manifest(path: str | Path) -> None:
    payload = {
        "objective": "map lexical forms to reusable semantic primitives",
        "training_scope": "individual primitive words and OTHER/filler words only",
        "query_compositions_seen_during_grounder_training": 0,
        "primitive_classes": {k: list(v) for k, v in PRIMITIVES.items()},
        "other_words": list(OTHER_WORDS),
        "labels": list(LABELS),
    }
    Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
