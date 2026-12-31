from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Iterable

from .lexical import GroundedToken, TOKEN_RE

LABEL_RE = re.compile(r"^(?:attr|type|rel):[a-z][a-z0-9_]*$")
CONTEXT_STOP_WORDS = set(
    "a an the and or but if then than of to in on at by for from with without "
    "is are was were be been being do does did has have had can could would should "
    "will shall may might must this that these those it its they them their he she "
    "we you i me my your our as not very more most all any each every some such "
    "please tell show find count list identify return give number many much total "
    "what which who whose how there here are".split()
)
# The shallow parser cannot express these, and dropping them reverses the meaning.
UNSUPPORTED_LOGIC = frozenset("not no never neither nor without except or".split())
ACTION_PATTERNS = (
    (re.compile(r"^(?:how many|count|number of|give the number of|what is the number of|what number of|total)\b", re.I), "count"),
    (re.compile(r"^(?:list|show|find|identify|name|return|give me)\b", re.I), "list"),
    (re.compile(r"^(?:does there exist|is there|are there|do any|does any|check whether|check if|whether any)\b", re.I), "exists"),
)


@dataclass(frozen=True)
class LexicalEvidence:
    surface: str
    label: str
    context: str


@dataclass(frozen=True)
class LexicalDecision:
    label: str | None
    confidence: float
    status: str


def _context_features(context: str, surface: str) -> Counter[str]:
    words = [
        match.group(0).casefold()
        for match in TOKEN_RE.finditer(context)
        if match.group(0).casefold() != surface.casefold()
        and match.group(0).casefold() not in CONTEXT_STOP_WORDS
    ]
    features: Counter[str] = Counter("w:" + word for word in words)
    features.update(
        "b:" + left + "_" + right
        for left, right in zip(words, words[1:])
    )
    return features


class ContextualLexicon:
    """Incremental, open-label lexical learner with context-conditioned word senses.

    Labels are learned strings such as attr:blue, type:stone, and rel:connected_to;
    there is no imported primitive ontology or fixed allowed-label inventory.
    One-sense words use explicit supervised association. Ambiguous words use a
    sparse multinomial Naive Bayes model over nearby context features.
    """

    def __init__(
        self,
        examples: Iterable[tuple[str, str, str] | LexicalEvidence] = (),
        min_support: int = 2,
        confidence_threshold: float = 0.60,
        margin_threshold: float = 0.12,
    ) -> None:
        if min_support < 1:
            raise ValueError("min_support must be positive")
        if not 0.5 < confidence_threshold < 1.0:
            raise ValueError("confidence_threshold must be between 0.5 and 1")
        if not 0.0 <= margin_threshold < 1.0:
            raise ValueError("margin_threshold must be between 0 and 1")
        self.min_support = min_support
        self.confidence_threshold = confidence_threshold
        self.margin_threshold = margin_threshold
        self._label_counts: dict[str, Counter[str]] = defaultdict(Counter)
        self._context_counts: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
        self._examples: Counter[str] = Counter()
        self.fit(examples)

    @staticmethod
    def _normalize_surface(surface: str) -> str:
        value = surface.strip().casefold()
        if TOKEN_RE.fullmatch(value) is None:
            raise ValueError("surface must be one word made of letters")
        return value

    @staticmethod
    def _validate_label(label: str) -> str:
        value = label.strip().casefold()
        if LABEL_RE.fullmatch(value) is None:
            raise ValueError("label must use attr:, type:, or rel: followed by a new concept name")
        return value

    def add_example(self, surface: str, label: str, context: str = "") -> None:
        token = self._normalize_surface(surface)
        meaning = self._validate_label(label)
        features = _context_features(context, token)
        self._label_counts[token][meaning] += 1
        self._context_counts[(token, meaning)].update(features)
        self._examples[token] += 1

    def fit(
        self,
        examples: Iterable[tuple[str, str, str] | LexicalEvidence],
    ) -> "ContextualLexicon":
        for example in examples:
            if isinstance(example, LexicalEvidence):
                self.add_example(example.surface, example.label, example.context)
            else:
                surface, label, context = example
                self.add_example(surface, label, context)
        return self

    def _candidate(self, surface: str) -> str:
        token = surface.casefold()
        if token in self._label_counts:
            return token
        if token.endswith("s") and token[:-1] in self._label_counts:
            return token[:-1]
        return token

    def resolve(self, surface: str, context: str = "") -> LexicalDecision:
        token = self._candidate(self._normalize_surface(surface))
        counts = self._label_counts.get(token)
        if not counts:
            return LexicalDecision(None, 0.0, "unknown")
        viable = {
            label: count for label, count in counts.items()
            if count >= self.min_support
        }
        if not viable:
            return LexicalDecision(None, 0.0, "insufficient_support")
        if len(viable) == 1:
            label = next(iter(viable))
            return LexicalDecision(label, 1.0, "unambiguous")

        features = _context_features(context, token)
        vocabulary = set()
        for label in viable:
            vocabulary.update(self._context_counts[(token, label)])
        informative = {
            feature: amount for feature, amount in features.items()
            if feature in vocabulary
        }
        if not informative:
            return LexicalDecision(None, 0.0, "ambiguous_without_context")

        total_examples = sum(viable.values())
        feature_space = max(1, len(vocabulary))
        scores: list[tuple[str, float]] = []
        alpha = 0.5
        for label, prior_count in viable.items():
            observed = self._context_counts[(token, label)]
            total_features = sum(observed.values())
            score = math.log(prior_count / total_examples)
            denominator = total_features + alpha * (feature_space + 1)
            for feature, amount in informative.items():
                probability = (observed[feature] + alpha) / denominator
                score += min(amount, 2) * math.log(probability)
            scores.append((label, score))

        scores.sort(key=lambda item: item[1], reverse=True)
        maximum = scores[0][1]
        exps = [math.exp(score - maximum) for _, score in scores]
        normalizer = sum(exps)
        confidence = exps[0] / normalizer
        second = exps[1] / normalizer
        margin = confidence - second
        if confidence < self.confidence_threshold or margin < self.margin_threshold:
            return LexicalDecision(None, confidence, "ambiguous_context")
        return LexicalDecision(scores[0][0], confidence, "context_resolved")

    def is_context_feature(self, surface: str) -> bool:
        token = surface.casefold()
        return any(counts.get("w:" + token, 0) > 0 for counts in self._context_counts.values())

    def ground_with_status(
        self, text: str
    ) -> tuple[list[GroundedToken], list[tuple[str, str]]]:
        grounded: list[GroundedToken] = []
        unresolved: list[tuple[str, str]] = []
        for match in TOKEN_RE.finditer(text):
            token = match.group(0).casefold()
            decision = self.resolve(token, text)
            if decision.label is None:
                unresolved.append((token, decision.status))
            else:
                grounded.append(
                    GroundedToken(token, match.start(), match.end(),
                                  decision.label, decision.confidence)
                )
        return grounded, unresolved

    def ground(self, text: str) -> list[GroundedToken]:
        grounded, _ = self.ground_with_status(text)
        return grounded

    @property
    def vocabulary_size(self) -> int:
        return sum(
            1 for counts in self._label_counts.values()
            if any(value >= self.min_support for value in counts.values())
        )

    @property
    def ambiguous_vocabulary(self) -> tuple[str, ...]:
        return tuple(sorted(
            token for token, counts in self._label_counts.items()
            if sum(value >= self.min_support for value in counts.values()) > 1
        ))

    @property
    def example_count(self) -> int:
        return sum(self._examples.values())

    @property
    def trainable_neural_parameter_count(self) -> int:
        return 0

    @property
    def stored_count_values(self) -> int:
        lexical = sum(sum(counts.values()) for counts in self._label_counts.values())
        contextual = sum(sum(counts.values()) for counts in self._context_counts.values())
        return lexical + contextual

    def to_dict(self) -> dict:
        return {
            "mode": "incremental_contextual_lexicon",
            "vocabulary_size": self.vocabulary_size,
            "ambiguous_vocabulary": list(self.ambiguous_vocabulary),
            "example_count": self.example_count,
            "label_count": sum(len(rows) for rows in self._label_counts.values()),
            "trainable_neural_parameter_count": 0,
            "stored_count_values": self.stored_count_values,
            "min_support": self.min_support,
            "confidence_threshold": self.confidence_threshold,
            "margin_threshold": self.margin_threshold,
        }


def _select_entity_pair(tokens: list[GroundedToken]) -> tuple[GroundedToken, GroundedToken]:
    attrs = [token for token in tokens if token.label.startswith("attr:")]
    types = [token for token in tokens if token.label.startswith("type:")]
    if not attrs or not types:
        raise ParseError("each entity needs one learned attribute and one learned type")
    pairs = sorted(
        ((abs(attr.start - typ.start), attr.start, typ.start, attr, typ)
         for attr in attrs for typ in types if attr.start != typ.start),
        key=lambda item: (item[0], item[1], item[2]),
    )
    if not pairs:
        raise ParseError("could not pair an attribute with an entity type")
    return pairs[0][3], pairs[0][4]


class ParseError(ValueError):
    pass


def parse_contextual_query(text: str, lexicon: ContextualLexicon):
    from .composition import ConceptQuery, RelationConstraint

    stripped = text.strip()
    if not stripped:
        raise ParseError("empty instruction")
    action = next((candidate for pattern, candidate in ACTION_PATTERNS
                   if pattern.search(stripped)), None)
    if action is None:
        raise ParseError("instruction needs a recognizable count, list, or existence action")

    logic = [
        match.group(0).casefold() for match in TOKEN_RE.finditer(stripped.replace("\u2019", "'"))
        if match.group(0).casefold() in UNSUPPORTED_LOGIC
        or match.group(0).casefold().endswith(("n't", "cannot"))
    ]
    if logic:
        raise ParseError("negation and alternatives are not supported: " + ", ".join(logic))

    grounded, unresolved = lexicon.ground_with_status(stripped)
    filler = CONTEXT_STOP_WORDS
    unknown = [(word, status) for word, status in unresolved
               if word not in filler and not lexicon.is_context_feature(word)]
    if unknown:
        ambiguous = [word for word, status in unknown if status.startswith("ambiguous")]
        if ambiguous:
            raise ParseError("context does not resolve ambiguous word(s): " + ", ".join(ambiguous))
        insufficient = [word for word, status in unknown if status == "insufficient_support"]
        if insufficient:
            raise ParseError("insufficient learning evidence for: " + ", ".join(insufficient))
        raise ParseError("unlearned content word(s): " + ", ".join(word for word, _ in unknown))

    semantic = [token for token in grounded
                if token.label.startswith(("attr:", "type:", "rel:"))]
    relations = sorted((token for token in semantic if token.label.startswith("rel:")),
                       key=lambda token: token.start)
    first_relation = relations[0].start if relations else len(stripped)
    base_tokens = [token for token in semantic
                   if token.start < first_relation and not token.label.startswith("rel:")]
    base_attr, base_type = _select_entity_pair(base_tokens)
    consumed = {base_attr.start, base_type.start}

    constraints = []
    for index, relation in enumerate(relations):
        end = relations[index + 1].start if index + 1 < len(relations) else len(stripped)
        segment = [token for token in semantic
                   if relation.end <= token.start < end
                   and not token.label.startswith("rel:")]
        target_attr, target_type = _select_entity_pair(segment)
        consumed.update((relation.start, target_attr.start, target_type.start))
        constraints.append(RelationConstraint(
            relation=relation.label.removeprefix("rel:"),
            target_type=target_type.label.removeprefix("type:"),
            target_attribute=target_attr.label.removeprefix("attr:"),
        ))

    unattached = [token.token for token in semantic if token.start not in consumed]
    if unattached:
        raise ParseError("unattached learned concept(s): " + ", ".join(unattached))
    return ConceptQuery(
        action=action,
        base_type=base_type.label.removeprefix("type:"),
        base_attribute=base_attr.label.removeprefix("attr:"),
        constraints=tuple(constraints),
    )
