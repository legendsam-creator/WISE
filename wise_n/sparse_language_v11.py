from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

TOKEN_RE = re.compile(r"[^\W_]+(?:['’][^\W_]+)?", re.UNICODE)
WISE_FEATURE_RE = re.compile(r"^wisefeat([0-9a-f]{64})$")
SLOT_RE = re.compile(r"\[([A-Za-z][A-Za-z0-9_]*)\s*:\s*(.*?)\]", re.DOTALL)


@dataclass(frozen=True)
class SparsePrediction:
    candidate: str | None
    label: str | None
    score: float
    margin: float
    status: str


@dataclass(frozen=True)
class SlotMention:
    label: str
    value: str
    start: int
    end: int
    left_context: str
    right_context: str


def sparse_features(text: str) -> Counter[str]:
    """Natural-language n-grams plus opaque atomic WISE linguistic features.

    Reserved wisefeat<sha256> markers retain exact identity and are excluded
    from character n-grams and natural-word bigrams. This prevents feature-name
    fragments (for example, "arg", "upos" or "synonym") becoming lexical evidence.
    """
    words = [match.group(0).casefold() for match in TOKEN_RE.finditer(text)]
    features: Counter[str] = Counter()
    previous_was_feature = False
    previous_natural_word: str | None = None
    for word in words:
        marker = WISE_FEATURE_RE.fullmatch(word)
        if marker:
            features["lf:" + marker.group(1)] += 1
            previous_was_feature = True
            continue
        features["w:" + word] += 1
        padded = "^" + word + "$"
        for size in (3, 4):
            if len(padded) >= size:
                for index in range(len(padded) - size + 1):
                    features[f"c{size}:" + padded[index:index + size]] += 1
        if previous_natural_word is not None and not previous_was_feature:
            features["b:" + previous_natural_word + "_" + word] += 1
        previous_natural_word = word
        previous_was_feature = False
    return features


def slot_context_text(mention: SlotMention) -> str:
    """Present the value and its left/right context without exposing its gold label."""
    return (
        "value " + mention.value
        + " left_context " + mention.left_context
        + " right_context " + mention.right_context
    )


def extract_slot_mentions(
    utterance: str,
    annotated_utterance: str,
    context_window: int = 72,
) -> list[SlotMention]:
    """Parse MASSIVE [slot : value] markers and recover context from raw text.

    Gold spans are used only to isolate phrase boundaries. The slot learner sees
    phrase/context text, never the annotated slot label as an input feature.
    """
    if context_window < 0:
        raise ValueError("context_window must be non-negative")
    mentions: list[SlotMention] = []
    cursor = 0
    for match in SLOT_RE.finditer(annotated_utterance or ""):
        label = match.group(1).strip().casefold()
        value = match.group(2).strip()
        if not label or not value:
            continue
        located = re.search(re.escape(value), utterance[cursor:], re.IGNORECASE)
        if located is None:
            located = re.search(re.escape(value), utterance, re.IGNORECASE)
            if located is None:
                continue
            start = located.start()
        else:
            start = cursor + located.start()
        end = start + len(located.group(0))
        left = utterance[max(0, start - context_window):start].strip()
        right = utterance[end:min(len(utterance), end + context_window)].strip()
        mentions.append(SlotMention(label, utterance[start:end], start, end, left, right))
        cursor = end
    return mentions


class SparseLabelMemory:
    """Incremental non-neural label learner using sparse TF-IDF class prototypes.

    Each label stores inspectable feature counts. Labels are learned from examples,
    not selected from a fixed ontology. Incremental observations update existing
    counters. A cosine-score and margin gate lets the model abstain on weak evidence.
    """

    FORMAT_VERSION = 2

    def __init__(self, min_score: float = 0.035, min_margin: float = 0.004) -> None:
        if not 0.0 <= min_score <= 1.0:
            raise ValueError("min_score must be between 0 and 1")
        if not 0.0 <= min_margin <= 1.0:
            raise ValueError("min_margin must be between 0 and 1")
        self.min_score = min_score
        self.min_margin = min_margin
        self.class_counts: Counter[str] = Counter()
        self.feature_counts: dict[str, Counter[str]] = defaultdict(Counter)
        self.feature_document_counts: Counter[str] = Counter()
        self.example_count = 0
        self._prediction_index_dirty = True
        self._feature_class_weights: dict[str, tuple[tuple[str, float], ...]] = {}
        self._class_norms: dict[str, float] = {}

    def _invalidate_prediction_index(self) -> None:
        self._prediction_index_dirty = True
        self._feature_class_weights.clear()
        self._class_norms.clear()

    def _build_prediction_index(self) -> None:
        """Precompute class TF-IDF weights and norms as an inverted feature index."""
        if not self._prediction_index_dirty:
            return
        pending: dict[str, list[tuple[str, float]]] = defaultdict(list)
        squared_norms: dict[str, float] = {}
        for label, counts in self.feature_counts.items():
            squared_norm = 0.0
            for feature, amount in counts.items():
                weight = self._tf(amount) * self._idf(feature)
                squared_norm += weight * weight
                pending[feature].append((label, weight))
            squared_norms[label] = squared_norm
        self._feature_class_weights = {
            feature: tuple(entries) for feature, entries in pending.items()
        }
        self._class_norms = {
            label: math.sqrt(value) for label, value in squared_norms.items()
        }
        self._prediction_index_dirty = False

    def observe(self, text: str, label: str) -> None:
        name = str(label).strip()
        if not name:
            raise ValueError("label must be a non-empty string")
        features = sparse_features(text)
        if not features:
            raise ValueError("text must contain at least one letter or digit")
        self.class_counts[name] += 1
        self.example_count += 1
        # Count each distinct feature once for every training example.
        self.feature_document_counts.update(features.keys())
        self.feature_counts[name].update(features)
        self._invalidate_prediction_index()

    def fit(self, examples: Iterable[tuple[str, str]]) -> "SparseLabelMemory":
        for text, label in examples:
            self.observe(text, label)
        return self

    @property
    def labels(self) -> tuple[str, ...]:
        return tuple(sorted(self.class_counts))

    @property
    def vocabulary_size(self) -> int:
        return len(self.feature_document_counts)

    @property
    def stored_feature_values(self) -> int:
        return sum(len(features) for features in self.feature_counts.values())

    @property
    def trainable_neural_parameter_count(self) -> int:
        return 0

    def _idf(self, feature: str) -> float:
        document_count = max(1, self.example_count)
        present = self.feature_document_counts.get(feature, 0)
        return math.log(1.0 + document_count / (1.0 + present)) + 1.0

    @staticmethod
    def _tf(value: int) -> float:
        return 1.0 + math.log(value)

    def predict(self, text: str) -> SparsePrediction:
        features = sparse_features(text)
        if not features:
            return SparsePrediction(None, None, 0.0, 0.0, "empty_input")
        if not self.class_counts:
            return SparsePrediction(None, None, 0.0, 0.0, "untrained")

        self._build_prediction_index()
        query = {
            feature: self._tf(amount) * self._idf(feature)
            for feature, amount in features.items()
            if feature in self.feature_document_counts
        }
        query_norm = math.sqrt(sum(value * value for value in query.values()))
        if query_norm == 0.0:
            return SparsePrediction(None, None, 0.0, 0.0, "no_known_features")

        dot_products: dict[str, float] = defaultdict(float)
        for feature, query_weight in query.items():
            for label, class_weight in self._feature_class_weights.get(feature, ()):
                dot_products[label] += query_weight * class_weight

        scores: list[tuple[str, float]] = []
        for label in self.class_counts:
            class_norm = self._class_norms[label]
            score = (
                dot_products.get(label, 0.0) / (query_norm * class_norm)
                if class_norm else 0.0
            )
            scores.append((label, score))
        scores.sort(key=lambda item: (-item[1], item[0]))
        candidate, top_score = scores[0]
        runner_up = scores[1][1] if len(scores) > 1 else 0.0
        margin = top_score - runner_up
        if top_score < self.min_score:
            return SparsePrediction(candidate, None, top_score, margin, "low_evidence")
        if margin < self.min_margin:
            return SparsePrediction(candidate, None, top_score, margin, "ambiguous")
        return SparsePrediction(candidate, candidate, top_score, margin, "accepted")

    def to_dict(self) -> dict:
        return {
            "format_version": self.FORMAT_VERSION,
            "min_score": self.min_score,
            "min_margin": self.min_margin,
            "example_count": self.example_count,
            "class_counts": dict(sorted(self.class_counts.items())),
            "feature_counts": {
                label: dict(sorted(features.items()))
                for label, features in sorted(self.feature_counts.items())
            },
            "feature_document_counts": dict(sorted(self.feature_document_counts.items())),
            "trainable_neural_parameter_count": 0,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "SparseLabelMemory":
        if payload.get("format_version") != cls.FORMAT_VERSION:
            raise ValueError("unsupported sparse-memory format version")
        model = cls(
            min_score=float(payload["min_score"]),
            min_margin=float(payload["min_margin"]),
        )
        for label, count in payload["class_counts"].items():
            if int(count) < 0:
                raise ValueError("class counts cannot be negative")
            model.class_counts[str(label)] = int(count)
        for label, features in payload["feature_counts"].items():
            for feature, count in features.items():
                amount = int(count)
                if amount <= 0:
                    raise ValueError("feature counts must be positive")
                model.feature_counts[str(label)][str(feature)] = amount
        for feature, count in payload["feature_document_counts"].items():
            amount = int(count)
            if amount <= 0:
                raise ValueError("document feature counts must be positive")
            model.feature_document_counts[str(feature)] = amount
        model.example_count = int(payload["example_count"])
        if model.example_count != sum(model.class_counts.values()):
            raise ValueError("example count does not match class counts")
        if set(model.feature_counts) != set(model.class_counts):
            raise ValueError("class feature inventory does not match class counts")
        if any(count > model.example_count for count in model.feature_document_counts.values()):
            raise ValueError("feature document frequency cannot exceed example count")
        expected_features = {
            feature
            for class_features in model.feature_counts.values()
            for feature in class_features
        }
        if set(model.feature_document_counts) != expected_features:
            raise ValueError("feature document-frequency inventory does not match class features")
        return model

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "SparseLabelMemory":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("sparse-memory file must contain a JSON object")
        return cls.from_dict(payload)

    @property
    def serialized_size_bytes(self) -> int:
        return len(json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True).encode("utf-8"))
