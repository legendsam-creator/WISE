"""Evidence-backed English morphology and lexical structure (WISE-N v1.5).

The module learns inflectional suffix transformations from annotated form/lemma
pairs. It does not infer synonymy, derivation, pronunciation, or etymology from
spelling similarity. Those relations require their own evidence.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from .contextual_grounding_v10 import ContextualLexicon, LexicalDecision
from .lexical import GroundedToken, TOKEN_RE
from .semantic_ir import SemanticEvidence, SemanticFrame

LINGUISTIC_ANALYSIS_SCHEMA = "WISE.LinguisticAnalysis.v1"
_WORD_RE = re.compile(r"^[a-z]+$")
_FEATURE_FAMILIES = (
    ("Number=Plur", "plural"),
    ("Degree=Cmp", "comparative"),
    ("Degree=Sup", "superlative"),
    ("VerbForm=Inf", "infinitive"),
    ("VerbForm=Ger", "gerund"),
    ("VerbForm=Part", "participle"),
    ("Tense=Past", "past"),
    ("Number=Sing|Person=3|Tense=Pres", "third_person_singular"),
)
_ALLOWED_LEXICAL_RELATIONS = {
    "inflection_of", "derivation_of", "synonym", "antonym",
    "hypernym", "hyponym", "meronym", "holonym", "etymological_origin",
}


def _feature_family(features: str) -> str:
    values = set(item for item in features.split("|") if item and item != "_")
    for signature, family in _FEATURE_FAMILIES:
        if set(signature.split("|")).issubset(values):
            return family
    return "other" if values else "unspecified"


@dataclass(frozen=True)
class ConlluToken:
    token_id: int
    form: str
    lemma: str
    upos: str
    features: str
    head: int
    deprel: str


@dataclass(frozen=True)
class ConlluSentence:
    tokens: tuple[ConlluToken, ...]


def parse_conllu(text: str) -> tuple[ConlluSentence, ...]:
    """Parse standard CoNLL-U, excluding multiword and empty-node rows."""
    sentences: list[ConlluSentence] = []
    current: list[ConlluToken] = []
    for line in text.splitlines() + [""]:
        if not line.strip():
            if current:
                sentences.append(ConlluSentence(tuple(current)))
                current = []
            continue
        if line.startswith("#"):
            continue
        fields = line.split("\t")
        if len(fields) != 10:
            raise ValueError("malformed CoNLL-U row: expected 10 tab-separated fields")
        if not fields[0].isdigit():
            continue
        # Some learner corpora intentionally redact FORM and LEMMA as "_"
        # while retaining UPOS, FEATS and dependency annotations. Preserve those
        # rows for syntax learning; the morphology learner independently filters
        # placeholders with _WORD_RE.
        form, lemma = fields[1], fields[2]
        if not form or not lemma:
            continue
        try:
            head = int(fields[6]) if fields[6] != "_" else 0
        except ValueError as exc:
            raise ValueError("CoNLL-U HEAD must be an integer") from exc
        current.append(ConlluToken(
            token_id=int(fields[0]),
            form=form,
            lemma=lemma,
            upos=fields[3],
            features=fields[5],
            head=head,
            deprel=fields[7],
        ))
    return tuple(sentences)


def read_conllu(path: str | Path) -> tuple[ConlluSentence, ...]:
    return parse_conllu(Path(path).read_text(encoding="utf-8"))


@dataclass(frozen=True)
class MorphologyRule:
    surface_suffix: str
    lemma_suffix: str
    feature_family: str
    support: int


@dataclass(frozen=True)
class MorphologyCandidate:
    surface: str
    lemma: str
    confidence: float
    support: int
    surface_suffix: str
    lemma_suffix: str
    feature_family: str


class MorphemeRuleLearner:
    """Learn reusable suffix rewrites from annotated surface-form/lemma pairs.

    A rule is retained only when its transformation is observed repeatedly.
    Prediction abstains when competing rewrites do not yield a decisive result.
    This learner covers suffixal inflection, not every English morphological
    process (for example, suppletion such as went -> go).
    """

    def __init__(
        self,
        observations=(),
        min_support: int = 2,
        min_confidence: float = 0.72,
        min_margin: float = 0.18,
    ) -> None:
        if min_support < 1:
            raise ValueError("min_support must be positive")
        if not 0.5 < min_confidence <= 1.0:
            raise ValueError("min_confidence must be in (0.5, 1]")
        if not 0.0 <= min_margin < 1.0:
            raise ValueError("min_margin must be in [0, 1)")
        self.min_support = min_support
        self.min_confidence = min_confidence
        self.min_margin = min_margin
        self._pairs: dict[tuple[str, str, str], set[tuple[str, str]]] = defaultdict(set)
        self._exact_lemmas: dict[str, Counter[tuple[str, str]]] = defaultdict(Counter)
        self._training_forms: set[str] = set()
        self._training_lemmas: set[str] = set()
        self.fit(observations)

    @staticmethod
    def _word(value: str, field: str) -> str:
        normalized = value.strip().casefold()
        if not _WORD_RE.fullmatch(normalized):
            raise ValueError(f"{field} must be one alphabetic English word")
        return normalized

    @staticmethod
    def _suffix_edit(form: str, lemma: str) -> tuple[str, str] | None:
        if form == lemma:
            return None
        common = 0
        for left, right in zip(form, lemma):
            if left != right:
                break
            common += 1
        if common < 2:
            return None
        surface_suffix = form[common:]
        lemma_suffix = lemma[common:]
        if not 1 <= len(surface_suffix) <= 5 or len(lemma_suffix) > 3:
            return None
        if len(form) - len(surface_suffix) < 2:
            return None
        if not surface_suffix.isalpha() or (lemma_suffix and not lemma_suffix.isalpha()):
            return None
        return surface_suffix, lemma_suffix

    def observe(self, form: str, lemma: str, features: str = "") -> None:
        surface = self._word(form, "form")
        base = self._word(lemma, "lemma")
        self._training_forms.add(surface)
        self._training_lemmas.add(base)
        family = _feature_family(features)

        # Exact unchanged forms are always safe to retain. A changed lemma is
        # retained only when CoNLL-U explicitly labels an inflectional family;
        # arbitrary form/lemma differences (including malformed rows or
        # derivational changes) must not become productive suffix rules.
        if surface == base or family not in {"other", "unspecified"}:
            self._exact_lemmas[surface][(base, family)] += 1
        else:
            return

        if surface == base:
            return
        edit = self._suffix_edit(surface, base)
        if edit is None:
            return
        surface_suffix, lemma_suffix = edit
        self._pairs[(surface_suffix, lemma_suffix, family)].add((surface, base))

    def fit(self, observations) -> "MorphemeRuleLearner":
        for form, lemma, features in observations:
            self.observe(form, lemma, features)
        return self

    def fit_sentences(self, sentences: Sequence[ConlluSentence]) -> "MorphemeRuleLearner":
        for sentence in sentences:
            for token in sentence.tokens:
                if not _WORD_RE.fullmatch(token.form.casefold()):
                    continue
                if not _WORD_RE.fullmatch(token.lemma.casefold()):
                    continue
                self.observe(token.form, token.lemma, token.features)
        return self

    @property
    def training_lemmas(self) -> frozenset[str]:
        return frozenset(self._training_lemmas)

    @property
    def training_forms(self) -> frozenset[str]:
        return frozenset(self._training_forms)

    @property
    def rules(self) -> tuple[MorphologyRule, ...]:
        values = []
        for (surface_suffix, lemma_suffix, family), pairs in self._pairs.items():
            if len(pairs) >= self.min_support:
                values.append(MorphologyRule(
                    surface_suffix, lemma_suffix, family, len(pairs)
                ))
        return tuple(sorted(
            values,
            key=lambda item: (
                -item.support, item.surface_suffix, item.lemma_suffix, item.feature_family
            ),
        ))

    def candidates(self, form: str, limit: int = 8) -> tuple[MorphologyCandidate, ...]:
        surface = self._word(form, "form")
        if not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be a positive integer")
        aggregate: dict[str, int] = Counter()
        representative: dict[str, MorphologyRule] = {}
        for rule in self.rules:
            if not surface.endswith(rule.surface_suffix):
                continue
            stem = surface[:-len(rule.surface_suffix)]
            lemma = stem + rule.lemma_suffix
            if len(lemma) < 2 or not _WORD_RE.fullmatch(lemma) or lemma == surface:
                continue
            # Longer, more specific endings are less likely to be accidental matches.
            weight = rule.support * (len(rule.surface_suffix) ** 3)
            aggregate[lemma] += weight
            existing = representative.get(lemma)
            if existing is None or rule.support > existing.support:
                representative[lemma] = rule
        total = sum(aggregate.values())
        ranked = sorted(aggregate.items(), key=lambda item: (-item[1], item[0]))[:limit]
        return tuple(
            MorphologyCandidate(
                surface=surface,
                lemma=lemma,
                confidence=support / total if total else 0.0,
                support=representative[lemma].support,
                surface_suffix=representative[lemma].surface_suffix,
                lemma_suffix=representative[lemma].lemma_suffix,
                feature_family=representative[lemma].feature_family,
            )
            for lemma, support in ranked
        )

    def predict(self, form: str) -> MorphologyCandidate | None:
        surface = self._word(form, "form")
        exact = self._exact_lemmas.get(surface)
        if exact:
            lemma_counts: Counter[str] = Counter()
            family_counts: dict[str, Counter[str]] = defaultdict(Counter)
            for (lemma, family), count in exact.items():
                lemma_counts[lemma] += count
                family_counts[lemma][family] += count
            ranked_exact = lemma_counts.most_common()
            first_lemma, first_count = ranked_exact[0]
            total_exact = sum(lemma_counts.values())
            confidence = first_count / total_exact if total_exact else 0.0
            second_confidence = (
                ranked_exact[1][1] / total_exact if len(ranked_exact) > 1 and total_exact else 0.0
            )
            if (
                confidence < self.min_confidence
                or confidence - second_confidence < self.min_margin
            ):
                return None
            family = family_counts[first_lemma].most_common(1)[0][0]
            # Exact annotated forms take precedence over general suffix rules.
            # Empty rewrite suffixes mark this as a lexical lookup, not a new
            # productive morphology rule.
            return MorphologyCandidate(
                surface=surface,
                lemma=first_lemma,
                confidence=confidence,
                support=first_count,
                surface_suffix="",
                lemma_suffix="",
                feature_family=family,
            )

        candidates = self.candidates(surface)
        if not candidates:
            return None
        first = candidates[0]
        second_confidence = candidates[1].confidence if len(candidates) > 1 else 0.0
        if first.confidence < self.min_confidence:
            return None
        if first.confidence - second_confidence < self.min_margin:
            return None
        return first

    @property
    def rule_count(self) -> int:
        return len(self.rules)

    @property
    def observation_count(self) -> int:
        return sum(len(pairs) for pairs in self._pairs.values())

    def summary(self) -> dict:
        return {
            "rule_count": self.rule_count,
            "observation_count": self.observation_count,
            "training_form_count": len(self._training_forms),
            "training_lemma_count": len(self._training_lemmas),
            "min_support": self.min_support,
        }


@dataclass(frozen=True)
class LexicalRelation:
    source: str
    target: str
    relation: str
    provenance: str
    confidence: float
    source_reference: str | None = None


class LexicalRelationGraph:
    """Evidence-labelled word graph; it never equates form similarity with meaning."""

    def __init__(self) -> None:
        self._edges: dict[tuple[str, str, str], LexicalRelation] = {}

    def add(
        self,
        source: str,
        target: str,
        relation: str,
        provenance: str,
        confidence: float = 1.0,
        source_reference: str | None = None,
    ) -> LexicalRelation:
        left = MorphemeRuleLearner._word(source, "source")
        right = MorphemeRuleLearner._word(target, "target")
        if left == right:
            raise ValueError("lexical relation must connect distinct forms")
        if relation not in _ALLOWED_LEXICAL_RELATIONS:
            raise ValueError("unsupported lexical relation")
        if not isinstance(provenance, str) or not provenance.strip():
            raise ValueError("lexical relation requires provenance")
        if not 0.0 <= float(confidence) <= 1.0:
            raise ValueError("confidence must be between 0 and 1")
        if relation == "etymological_origin" and not (
            isinstance(source_reference, str)
            and source_reference.startswith(("https://", "http://"))
        ):
            raise ValueError("etymology requires an explicit source reference")
        edge = LexicalRelation(
            left, right, relation, provenance.strip(), float(confidence), source_reference
        )
        self._edges[(left, right, relation)] = edge
        return edge

    def related(self, word: str, relation: str | None = None) -> tuple[LexicalRelation, ...]:
        normalized = MorphemeRuleLearner._word(word, "word")
        return tuple(sorted(
            (
                edge for edge in self._edges.values()
                if (edge.source == normalized or edge.target == normalized)
                and (relation is None or edge.relation == relation)
            ),
            key=lambda edge: (edge.relation, edge.source, edge.target),
        ))

    @property
    def edges(self) -> tuple[LexicalRelation, ...]:
        return tuple(sorted(
            self._edges.values(),
            key=lambda edge: (edge.source, edge.relation, edge.target),
        ))


class SyntacticConstructionMemory:
    """Learn counts for observed Universal Dependencies head/POS/relation patterns."""

    def __init__(self) -> None:
        self._counts: Counter[tuple[str, str, str]] = Counter()

    def observe(self, head_upos: str, relation: str, child_upos: str) -> None:
        if not all(isinstance(item, str) and item.strip() for item in (
            head_upos, relation, child_upos
        )):
            raise ValueError("syntactic construction fields must be non-empty")
        self._counts[(head_upos, relation, child_upos)] += 1

    def fit_sentences(self, sentences: Sequence[ConlluSentence]) -> "SyntacticConstructionMemory":
        for sentence in sentences:
            by_id = {token.token_id: token for token in sentence.tokens}
            for token in sentence.tokens:
                head = by_id.get(token.head)
                if head is not None:
                    self.observe(head.upos, token.deprel, token.upos)
        return self

    def support(self, head_upos: str, relation: str, child_upos: str) -> int:
        return self._counts[(head_upos, relation, child_upos)]

    @property
    def construction_count(self) -> int:
        return len(self._counts)

    @property
    def observation_count(self) -> int:
        return sum(self._counts.values())


@dataclass(frozen=True)
class MorphemeSegment:
    surface: str
    kind: str
    normalized: str
    feature_family: str | None = None


@dataclass(frozen=True)
class LinguisticTokenAnalysis:
    surface: str
    normalized: str
    start: int
    end: int
    lemma: str | None
    confidence: float
    segments: tuple[MorphemeSegment, ...]
    candidate_lemmas: tuple[str, ...] = ()


@dataclass(frozen=True)
class LinguisticAnalysis:
    schema: str
    text: str
    tokens: tuple[LinguisticTokenAnalysis, ...]

    def __post_init__(self) -> None:
        if self.schema != LINGUISTIC_ANALYSIS_SCHEMA:
            raise ValueError("unsupported linguistic analysis schema")

    def to_dict(self) -> dict:
        return {
            "schema": self.schema,
            "text": self.text,
            "tokens": [
                {
                    "surface": token.surface,
                    "normalized": token.normalized,
                    "start": token.start,
                    "end": token.end,
                    "lemma": token.lemma,
                    "confidence": token.confidence,
                    "segments": [
                        {
                            "surface": part.surface,
                            "kind": part.kind,
                            "normalized": part.normalized,
                            "feature_family": part.feature_family,
                        }
                        for part in token.segments
                    ],
                    "candidate_lemmas": list(token.candidate_lemmas),
                }
                for token in self.tokens
            ],
        }


class EnglishLinguisticAnalyzer:
    """Produce conservative word-form, lemma, and morpheme analyses."""

    def __init__(self, morphology: MorphemeRuleLearner, lexicon=None) -> None:
        self.morphology = morphology
        self.lexicon = lexicon

    def analyze(self, text: str) -> LinguisticAnalysis:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        analysed: list[LinguisticTokenAnalysis] = []
        for match in TOKEN_RE.finditer(text):
            surface = match.group(0)
            normalized = surface.casefold()
            if not _WORD_RE.fullmatch(normalized):
                analysed.append(LinguisticTokenAnalysis(
                    surface, normalized, match.start(), match.end(),
                    None, 0.0, (), (),
                ))
                continue
            candidates = self.morphology.candidates(normalized)
            predicted = self.morphology.predict(normalized)
            if self.lexicon is not None:
                decision, selected_lemma = self.lexicon.resolve_with_lemma(normalized, text)
                if decision.label is not None:
                    if selected_lemma is None:
                        # Exact lexical forms are not also re-annotated as inflections.
                        predicted = None
                    else:
                        predicted = next(
                            (item for item in candidates if item.lemma == selected_lemma),
                            predicted,
                        )
            if predicted is None:
                lemma = normalized if not candidates else None
                confidence = 1.0 if not candidates else 0.0
                segments = (
                    (MorphemeSegment(normalized, "unsegmented_form", normalized),)
                    if not candidates else ()
                )
                candidate_lemmas = tuple(item.lemma for item in candidates)
            else:
                lemma = predicted.lemma
                confidence = predicted.confidence
                segments = (
                    MorphemeSegment(predicted.lemma, "lemma", predicted.lemma),
                    MorphemeSegment(
                        "-" + predicted.surface_suffix,
                        "inflectional_morpheme",
                        "-" + predicted.lemma_suffix if predicted.lemma_suffix else "",
                        predicted.feature_family,
                    ),
                )
                candidate_lemmas = (predicted.lemma,)
            analysed.append(LinguisticTokenAnalysis(
                surface, normalized, match.start(), match.end(),
                lemma, confidence, segments, candidate_lemmas,
            ))
        return LinguisticAnalysis(LINGUISTIC_ANALYSIS_SCHEMA, text, tuple(analysed))


class MorphologyAwareLexicon:
    """Resolve unseen inflected forms through learned lemmas, not guessed synonyms."""

    def __init__(self, lexicon: ContextualLexicon, morphology: MorphemeRuleLearner) -> None:
        self.lexicon = lexicon
        self.morphology = morphology

    def is_context_feature(self, surface: str) -> bool:
        return self.lexicon.is_context_feature(surface)

    def resolve_with_lemma(
        self, surface: str, context: str = ""
    ) -> tuple[LexicalDecision, str | None]:
        normalized = surface.strip().casefold()
        exact_entries = getattr(self.lexicon, "_label_counts", {})
        direct = self.lexicon.resolve(surface, context)
        if normalized in exact_entries and direct.label is not None:
            return direct, None
        candidates = self.morphology.candidates(surface)
        resolved: dict[str, tuple[LexicalDecision, MorphologyCandidate]] = {}
        for candidate in candidates:
            decision = self.lexicon.resolve(candidate.lemma, context)
            if decision.label is not None:
                previous = resolved.get(decision.label)
                if previous is None or candidate.support > previous[1].support:
                    resolved[decision.label] = (decision, candidate)
        if len(resolved) == 1:
            decision, candidate = next(iter(resolved.values()))
            confidence = min(
                0.99, max(0.0, decision.confidence * (0.75 + 0.24 * candidate.confidence))
            )
            return LexicalDecision(decision.label, confidence, "morphology_resolved"), candidate.lemma
        if len(resolved) > 1:
            confidence = max(item[0].confidence for item in resolved.values())
            return LexicalDecision(None, confidence, "ambiguous_morphology"), None
        if candidates:
            if direct.label is not None or direct.status == "unknown":
                return LexicalDecision(None, direct.confidence, "unresolved_morphology"), None
        return direct, None

    def resolve(self, surface: str, context: str = "") -> LexicalDecision:
        return self.resolve_with_lemma(surface, context)[0]

    def ground_with_status(
        self, text: str
    ) -> tuple[list[GroundedToken], list[tuple[str, str]]]:
        grounded: list[GroundedToken] = []
        unresolved: list[tuple[str, str]] = []
        for match in TOKEN_RE.finditer(text):
            surface = match.group(0).casefold()
            if not _WORD_RE.fullmatch(surface):
                unresolved.append((surface, "unsupported_token_form"))
                continue
            decision = self.resolve(surface, text)
            if decision.label is None:
                unresolved.append((surface, decision.status))
            else:
                grounded.append(GroundedToken(
                    surface, match.start(), match.end(), decision.label, decision.confidence
                ))
        return grounded, unresolved

    def ground(self, text: str) -> list[GroundedToken]:
        return self.ground_with_status(text)[0]


class LinguisticLogicInterpreter:
    """v1.5 morphology-aware adapter for the existing verified logic pipeline."""

    def __init__(
        self,
        lexicon: ContextualLexicon,
        morphology: MorphemeRuleLearner,
        source: str = "linguistic_logic_interpreter_v15",
        wordnet_graph: Any | None = None,
    ) -> None:
        from .logic_query_v14 import LogicQueryInterpreter
        from .wordnet_semantics_v15 import WordNetSemanticBridge

        self.morphology = morphology
        self.adapter = MorphologyAwareLexicon(lexicon, morphology)
        self.analyzer = EnglishLinguisticAnalyzer(morphology, self.adapter)
        self.interpreter = LogicQueryInterpreter(self.adapter, source=source)
        self.source = source
        self.wordnet_bridge = (
            WordNetSemanticBridge(wordnet_graph) if wordnet_graph is not None else None
        )

    def analyse(self, text: str) -> LinguisticAnalysis:
        return self.analyzer.analyze(text)

    def wordnet_sense_candidates(
        self,
        surface: str,
        context: str = "",
        part_of_speech: str | None = None,
    ):
        """Return a ranked candidate list, never an unverified forced sense."""
        if self.wordnet_bridge is None:
            return None
        prediction = self.morphology.predict(surface)
        lemma = prediction.lemma if prediction is not None else surface
        return self.wordnet_bridge.graph.rank_senses_by_context(
            lemma, context, part_of_speech
        )

    def interpret(self, text: str) -> SemanticFrame:
        analysis = self.analyse(text)
        frame = self.interpreter.interpret(text)
        extra = []
        for token in analysis.tokens:
            if token.lemma and token.lemma != token.normalized and token.candidate_lemmas:
                extra.append(SemanticEvidence(
                    surface=token.surface,
                    label="morph:lemma:" + token.lemma,
                    start=token.start,
                    end=token.end,
                    confidence=token.confidence,
                    source="annotated_form_lemma_suffix_rule",
                ))
            if self.wordnet_bridge is not None:
                lemma = token.lemma or token.normalized
                extra.extend(self.wordnet_bridge.evidence_for_token(
                    surface=token.surface,
                    lemma=lemma,
                    start=token.start,
                    end=token.end,
                ))
        return SemanticFrame(
            task=frame.task,
            source=self.source,
            evidence=tuple(frame.evidence) + tuple(extra),
            unresolved=frame.unresolved,
            confidence=frame.confidence,
        )
