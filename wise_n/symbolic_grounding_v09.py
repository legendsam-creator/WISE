from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Iterable

from .lexical import GroundedToken, TOKEN_RE
from .ontology import OTHER_WORDS, PRIMITIVES


@dataclass(frozen=True)
class LexicalObservation:
    token: str
    label: str


class SymbolicGrounder:
    """Exact supervised word-to-symbol lexicon with conservative conflict handling.

    This is a finite lookup table, not a statistical model. A surface token is
    grounded only when its observed training labels agree and meet min_support.
    Conflicting or unsupported terms are left unresolved so the parser can
    refuse the whole instruction instead of guessing.
    """

    def __init__(
        self,
        observations: Iterable[tuple[str, str]] = (),
        min_support: int = 1,
    ) -> None:
        if min_support < 1:
            raise ValueError("min_support must be at least one")
        self.min_support = min_support
        self._counts: dict[str, Counter[str]] = defaultdict(Counter)
        self.fit(observations)

    @classmethod
    def from_examples(
        cls,
        examples: Iterable[tuple[str, str]],
        min_support: int = 1,
    ) -> "SymbolicGrounder":
        return cls(examples, min_support=min_support)

    @classmethod
    def default_training_examples(cls, repeats: int = 2) -> list[tuple[str, str]]:
        if repeats < 1:
            raise ValueError("repeats must be at least one")
        return [
            (alias, label)
            for label, aliases in PRIMITIVES.items()
            for alias in aliases
            for _ in range(repeats)
        ]

    @staticmethod
    def _normalize(token: str) -> str:
        value = token.strip().casefold()
        if not value or TOKEN_RE.fullmatch(value) is None:
            raise ValueError(f"expected one alphabetic word token, got {token!r}")
        return value

    def fit(self, examples: Iterable[tuple[str, str]]) -> "SymbolicGrounder":
        allowed_labels = set(PRIMITIVES)
        for token, label in examples:
            normalized = self._normalize(token)
            if label not in allowed_labels:
                raise ValueError(f"unknown primitive label: {label!r}")
            self._counts[normalized][label] += 1
        return self

    @property
    def vocabulary_size(self) -> int:
        return sum(
            1 for token, labels in self._counts.items()
            if len(labels) == 1 and next(iter(labels.values())) >= self.min_support
        )

    @property
    def ambiguous_tokens(self) -> tuple[str, ...]:
        return tuple(sorted(token for token, labels in self._counts.items() if len(labels) > 1))

    @property
    def parameter_count(self) -> int:
        """A symbolic dictionary has no trainable numeric parameters."""
        return 0

    @property
    def storage_entries(self) -> int:
        return sum(len(labels) for labels in self._counts.values())

    def _candidate(self, token: str) -> str:
        normalized = token.casefold()
        if normalized in self._counts:
            return normalized
        # A single conservative plural rule covers the generated query forms.
        if normalized.endswith("s") and normalized[:-1] in self._counts:
            return normalized[:-1]
        return normalized

    def ambiguous_tokens_in(self, text: str) -> list[str]:
        found: list[str] = []
        for match in TOKEN_RE.finditer(text):
            candidate = self._candidate(match.group(0))
            if candidate in self._counts and len(self._counts[candidate]) > 1:
                found.append(match.group(0))
        return found

    def unsupported_tokens_in(self, text: str) -> list[str]:
        filler = set(OTHER_WORDS)
        unsupported: list[str] = []
        for match in TOKEN_RE.finditer(text):
            token = match.group(0).casefold()
            candidate = self._candidate(token)
            if token in filler:
                continue
            labels = self._counts.get(candidate)
            if labels is None:
                unsupported.append(token)
            elif len(labels) == 1 and next(iter(labels.values())) >= self.min_support:
                continue
            elif len(labels) > 1:
                continue  # reported separately as ambiguous
            else:
                unsupported.append(token)  # insufficient support is not a guess
        return unsupported

    def ground(self, text: str, threshold: float = 0.0) -> list[GroundedToken]:
        """Return only exact, unambiguous lexical matches; threshold is unused."""
        del threshold  # protocol compatibility with the existing compositional parser
        found: list[GroundedToken] = []
        for match in TOKEN_RE.finditer(text):
            token = match.group(0).casefold()
            candidate = self._candidate(token)
            labels = self._counts.get(candidate)
            if not labels or len(labels) != 1:
                continue
            label, support = next(iter(labels.items()))
            if support < self.min_support:
                continue
            found.append(GroundedToken(token, match.start(), match.end(), label, 1.0))
        return found

    def to_dict(self) -> dict:
        return {
            "mode": "exact_symbolic_lexicon",
            "vocabulary_size": self.vocabulary_size,
            "ambiguous_tokens": list(self.ambiguous_tokens),
            "storage_entries": self.storage_entries,
            "parameter_count": 0,
            "min_support": self.min_support,
        }
