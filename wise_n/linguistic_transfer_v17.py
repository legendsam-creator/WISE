"""Lightweight linguistic transfer for unfamiliar English domains.

The analyzer combines evidence from a word-visible UD treebank, conservative
inflection rules, bounded argument hypotheses, and contextual Open English
WordNet links. It is not a full dependency parser and never invents etymology.
"""
from __future__ import annotations

import re
from hashlib import sha256
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from math import log
from typing import Iterable, Sequence

from .linguistic_analysis_v15 import ConlluSentence, MorphemeRuleLearner
from .wordnet_semantics_v15 import WordNetLexicalGraph, normalize_lemma

LINGUISTIC_TRANSFER_SCHEMA = "WISE.LinguisticTransfer.v1"
_TOKEN_RE = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?|[0-9]+(?:[.,][0-9]+)*|[^\w\s]", re.UNICODE)
_WORD_RE = re.compile(r"^[a-z]+$")
_WORDNET_POS = {
    "NOUN": "n", "PROPN": "n", "VERB": "v", "ADJ": "a", "ADV": "r",
}
_STOP = frozenset(
    "a an the and or but if then of to in on at by for from with without "
    "is are was were be been being do does did has have had can could would "
    "should will shall may might must this that these those it its they them "
    "their he she we you i me my your our as not very more most all any each "
    "every some such than so too also".split()
)
_FUNCTION_POS = {
    **{word: "PRON" for word in (
        "i me my mine we us our ours you your yours he him his she her hers "
        "it its they them their theirs who whom whose what which myself "
        "yourself himself herself itself ourselves themselves"
    ).split()},
    **{word: "DET" for word in (
        "a an the this that these those each every some any no all both "
        "another such what which my your his her its our their"
    ).split()},
    **{word: "ADP" for word in (
        "about above across after against along among around as at before "
        "behind below beneath beside between beyond by despite down during "
        "for from in inside into near of off on onto opposite out outside "
        "over past through throughout to toward towards under underneath "
        "until up upon with within without"
    ).split()},
    **{word: "CCONJ" for word in "and but or nor yet so".split()},
    **{word: "SCONJ" for word in "although because if once since than that unless when whenever where whereas while".split()},
    **{word: "AUX" for word in (
        "am is are was were be been being do does did have has had "
        "can could may might must shall should will would"
    ).split()},
}


@dataclass(frozen=True)
class TransferToken:
    index: int
    surface: str
    lemma: str
    upos: str
    start: int
    end: int
    morphology: str
    lemma_confidence: float
    pos_confidence: float


@dataclass(frozen=True)
class ArgumentHypothesis:
    head_index: int
    child_index: int
    relation: str
    confidence: float
    source: str
    marker: str | None = None


@dataclass(frozen=True)
class LinguisticTransferAnalysis:
    schema: str
    text: str
    tokens: tuple[TransferToken, ...]
    arguments: tuple[ArgumentHypothesis, ...]
    features: tuple[str, ...]
    morphology_coverage: float
    pos_coverage: float
    semantic_grounding_coverage: float

    def __post_init__(self) -> None:
        if self.schema != LINGUISTIC_TRANSFER_SCHEMA:
            raise ValueError("unsupported linguistic transfer schema")

    @staticmethod
    def feature_family(feature: str) -> str:
        if feature.startswith((
            "reason_predicate_concept_",
            "reason_argument_concept_",
            "reason_semantic_frame_",
        )):
            return "semantic_argument_composition"
        if feature.startswith("reason_"):
            return "argument_reasoning"
        if feature.startswith(("lemma_", "morph_", "upos_", "upos_pair_")):
            return "morphology_pos"
        if feature.startswith(("gram_", "arg_")):
            return "argument_structure"
        if feature.startswith("role_"):
            return "semantic_roles"
        if feature.startswith("wn_"):
            return "lexical_semantics"
        return "other"

    def feature_text(
        self,
        feature_families: set[str] | frozenset[str] | None = None,
    ) -> str:
        """Append stable opaque feature IDs, optionally restricted to one ablation.

        The source sentence remains readable. Typed analysis features become
        deterministic SHA-256 markers so the sparse word/character learner treats
        each as atomic rather than splitting implementation labels into n-grams.
        """
        selected = [
            feature for feature in self.features
            if feature_families is None
            or self.feature_family(feature) in feature_families
        ]
        markers = (
            "wisefeat" + sha256(feature.encode("utf-8")).hexdigest()
            for feature in selected
        )
        return self.text + " " + " ".join(markers)


class EnglishLinguisticTransfer:
    """Learn compact linguistic evidence from annotated English sentences."""

    def __init__(
        self,
        *,
        min_morphology_support: int = 2,
        graph: WordNetLexicalGraph | None = None,
    ) -> None:
        self.morphology = MorphemeRuleLearner(
            min_support=min_morphology_support,
            min_confidence=0.72,
            min_margin=0.12,
        )
        self.graph = graph
        self.form_pos: dict[str, Counter[str]] = defaultdict(Counter)
        self.lemma_pos: dict[str, Counter[str]] = defaultdict(Counter)
        self.edge_counts: Counter[tuple[str, str, str, str]] = Counter()
        self.edge_totals: Counter[tuple[str, str, str]] = Counter()
        self.root_pos: Counter[str] = Counter()
        self.training_sentences = 0
        self.training_tokens = 0
        self._gloss_cache: dict[str, frozenset[str]] = {}
        self._hypernym_cache: dict[str, tuple[str, ...]] = {}
        self._synonym_cache: dict[str, tuple[str, ...]] = {}
        self._role_index_cache: dict[str, dict[str, frozenset[str]]] | None = None
        self._role_index_diagnostics: dict | None = None
        self._role_match_counts: Counter[str] = Counter()
        self._participant_lineage_cache: dict[str, dict[str, int]] = {}
        self._verb_lineage_cache: dict[str, dict[str, int]] = {}
        # Predicate-specific valency learned only from explicit UD dependencies.
        self.verb_occurrences: Counter[str] = Counter()
        self.verb_relation_counts: Counter[tuple[str, str]] = Counter()
        self.verb_relation_child_pos_counts: Counter[tuple[str, str, str]] = Counter()
        self.verb_oblique_marker_counts: Counter[tuple[str, str]] = Counter()
        self.verb_oblique_marker_totals: Counter[str] = Counter()

    def to_compact_dict(self) -> dict:
        """Export the fitted, graph-free transfer model without corpus sentences."""
        if self.graph is not None:
            raise ValueError("compact device export excludes an attached WordNet graph")

        morphology = self.morphology

        def counter_rows(counter):
            return [
                [*key, count] if isinstance(key, tuple) else [key, count]
                for key, count in sorted(counter.items(), key=lambda item: repr(item[0]))
            ]

        return {
            "schema": "WISE.EnglishLinguisticTransferModel.v1",
            "training_sentences": self.training_sentences,
            "training_tokens": self.training_tokens,
            "morphology": {
                "min_support": morphology.min_support,
                "min_confidence": morphology.min_confidence,
                "min_margin": morphology.min_margin,
                "training_forms": sorted(morphology._training_forms),
                "training_lemmas": sorted(morphology._training_lemmas),
                "exact_lemmas": [
                    [form, lemma, family, count]
                    for form in sorted(morphology._exact_lemmas)
                    for (lemma, family), count in sorted(
                        morphology._exact_lemmas[form].items()
                    )
                ],
            },
            "form_pos": [
                [form, [[pos, count] for pos, count in sorted(counter.items())]]
                for form, counter in sorted(self.form_pos.items())
            ],
            "lemma_pos": [
                [lemma, [[pos, count] for pos, count in sorted(counter.items())]]
                for lemma, counter in sorted(self.lemma_pos.items())
            ],
            "edge_counts": counter_rows(self.edge_counts),
            "edge_totals": counter_rows(self.edge_totals),
            "root_pos": counter_rows(self.root_pos),
            "verb_occurrences": counter_rows(self.verb_occurrences),
            "verb_relation_counts": counter_rows(self.verb_relation_counts),
            "verb_relation_child_pos_counts": counter_rows(
                self.verb_relation_child_pos_counts
            ),
            "verb_oblique_marker_counts": counter_rows(
                self.verb_oblique_marker_counts
            ),
            "verb_oblique_marker_totals": counter_rows(
                self.verb_oblique_marker_totals
            ),
        }

    @classmethod
    def from_compact_dict(cls, payload: dict) -> "EnglishLinguisticTransfer":
        """Load a bounded graph-free analyzer model, rejecting malformed tables."""
        if (
            not isinstance(payload, dict)
            or payload.get("schema") != "WISE.EnglishLinguisticTransferModel.v1"
        ):
            raise ValueError("unsupported English linguistic transfer model schema")

        morphology_payload = payload.get("morphology")
        if not isinstance(morphology_payload, dict):
            raise ValueError("missing morphology model")
        min_support = morphology_payload.get("min_support")
        min_confidence = morphology_payload.get("min_confidence")
        min_margin = morphology_payload.get("min_margin")
        if isinstance(min_support, bool) or not isinstance(min_support, int):
            raise ValueError("invalid morphology support threshold")
        if not isinstance(min_confidence, (int, float)) or isinstance(min_confidence, bool):
            raise ValueError("invalid morphology confidence threshold")
        if not isinstance(min_margin, (int, float)) or isinstance(min_margin, bool):
            raise ValueError("invalid morphology margin threshold")

        analyzer = cls(
            min_morphology_support=min_support,
            graph=None,
        )
        analyzer.morphology = MorphemeRuleLearner(
            min_support=min_support,
            min_confidence=float(min_confidence),
            min_margin=float(min_margin),
        )

        max_rows = 500_000
        max_count = 1_000_000_000

        def read_counter_rows(name: str, width: int) -> Counter:
            rows = payload.get(name)
            if not isinstance(rows, list) or len(rows) > max_rows:
                raise ValueError(f"invalid or oversized {name} table")
            counter = Counter()
            for row in rows:
                if not isinstance(row, list) or len(row) != width + 1:
                    raise ValueError(f"malformed {name} row")
                keys, count = row[:width], row[width]
                if (
                    any(not isinstance(value, str) or not value for value in keys)
                    or isinstance(count, bool) or not isinstance(count, int)
                    or not 1 <= count <= max_count
                ):
                    raise ValueError(f"invalid {name} row values")
                key = keys[0] if width == 1 else tuple(keys)
                if key in counter:
                    raise ValueError(f"duplicate key in {name}")
                counter[key] = count
            return counter

        def read_nested_pos(name: str) -> dict:
            rows = payload.get(name)
            if not isinstance(rows, list) or len(rows) > max_rows:
                raise ValueError(f"invalid or oversized {name} table")
            values = defaultdict(Counter)
            for row in rows:
                if not isinstance(row, list) or len(row) != 2:
                    raise ValueError(f"malformed {name} row")
                key, entries = row
                if not isinstance(key, str) or not key or not isinstance(entries, list):
                    raise ValueError(f"invalid {name} key or values")
                if key in values:
                    raise ValueError(f"duplicate key in {name}")
                for entry in entries:
                    if (
                        not isinstance(entry, list) or len(entry) != 2
                        or not isinstance(entry[0], str) or not entry[0]
                        or isinstance(entry[1], bool) or not isinstance(entry[1], int)
                        or not 1 <= entry[1] <= max_count
                        or entry[0] in values[key]
                    ):
                        raise ValueError(f"invalid {name} POS count")
                    values[key][entry[0]] = entry[1]
            return values

        morph = analyzer.morphology
        forms = morphology_payload.get("training_forms")
        lemmas = morphology_payload.get("training_lemmas")
        exact_rows = morphology_payload.get("exact_lemmas")
        if (
            not isinstance(forms, list) or len(forms) > max_rows
            or not isinstance(lemmas, list) or len(lemmas) > max_rows
            or not isinstance(exact_rows, list) or len(exact_rows) > max_rows
        ):
            raise ValueError("invalid or oversized morphology vocabulary")
        morph._training_forms = {
            MorphemeRuleLearner._word(value, "training form") for value in forms
        }
        morph._training_lemmas = {
            MorphemeRuleLearner._word(value, "training lemma") for value in lemmas
        }
        if len(morph._training_forms) != len(forms) or len(morph._training_lemmas) != len(lemmas):
            raise ValueError("duplicate morphology vocabulary item")

        for row in exact_rows:
            if (
                not isinstance(row, list) or len(row) != 4
                or not isinstance(row[2], str) or not row[2]
                or isinstance(row[3], bool) or not isinstance(row[3], int)
                or not 1 <= row[3] <= max_count
            ):
                raise ValueError("invalid exact morphology entry")
            form = MorphemeRuleLearner._word(row[0], "surface form")
            lemma = MorphemeRuleLearner._word(row[1], "lemma")
            family, count = row[2], row[3]
            if form not in morph._training_forms or lemma not in morph._training_lemmas:
                raise ValueError("exact morphology entry is absent from vocabulary")
            if (lemma, family) in morph._exact_lemmas[form]:
                raise ValueError("duplicate exact morphology entry")
            morph._exact_lemmas[form][(lemma, family)] = count
            if form != lemma:
                edit = MorphemeRuleLearner._suffix_edit(form, lemma)
                if edit is not None:
                    morph._pairs[(*edit, family)].add((form, lemma))

        analyzer.form_pos = read_nested_pos("form_pos")
        analyzer.lemma_pos = read_nested_pos("lemma_pos")
        analyzer.edge_counts = read_counter_rows("edge_counts", 4)
        analyzer.edge_totals = read_counter_rows("edge_totals", 3)
        analyzer.root_pos = read_counter_rows("root_pos", 1)
        analyzer.verb_occurrences = read_counter_rows("verb_occurrences", 1)
        analyzer.verb_relation_counts = read_counter_rows("verb_relation_counts", 2)
        analyzer.verb_relation_child_pos_counts = read_counter_rows(
            "verb_relation_child_pos_counts", 3
        )
        analyzer.verb_oblique_marker_counts = read_counter_rows(
            "verb_oblique_marker_counts", 2
        )
        analyzer.verb_oblique_marker_totals = read_counter_rows(
            "verb_oblique_marker_totals", 1
        )
        for name in ("training_sentences", "training_tokens"):
            value = payload.get(name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"invalid {name}")
            setattr(analyzer, name, value)
        return analyzer

    def fit(self, sentences: Sequence[ConlluSentence]) -> "EnglishLinguisticTransfer":
        # The meaning-graph layer fingerprints the fitted model lazily. A new
        # fit invalidates that evidence snapshot before learned counts change.
        if hasattr(self, "_wise_english_meaning_snapshot_v1"):
            delattr(self, "_wise_english_meaning_snapshot_v1")
        if not sentences:
            raise ValueError("at least one training sentence is required")
        self.morphology.fit_sentences(sentences)
        self.training_sentences += len(sentences)
        for sentence in sentences:
            by_id = {token.token_id: token for token in sentence.tokens}
            children_by_head: dict[int, list] = defaultdict(list)
            for child in sentence.tokens:
                if child.head:
                    children_by_head[child.head].append(child)
            for head in sentence.tokens:
                if head.upos != "VERB":
                    continue
                verb_lemma = normalize_lemma(head.lemma)
                self.verb_occurrences[verb_lemma] += 1
                for child in children_by_head.get(head.token_id, ()):
                    relation = child.deprel.split(":", 1)[0]
                    if relation not in {"nsubj", "obj", "iobj", "obl", "xcomp", "ccomp", "advcl"}:
                        continue
                    self.verb_relation_counts[(verb_lemma, relation)] += 1
                    self.verb_relation_child_pos_counts[
                        (verb_lemma, relation, child.upos)
                    ] += 1
                    if relation == "obl":
                        self.verb_oblique_marker_totals[verb_lemma] += 1
                        for marker in children_by_head.get(child.token_id, ()):
                            if marker.deprel.split(":", 1)[0] == "case":
                                self.verb_oblique_marker_counts[
                                    (verb_lemma, normalize_lemma(marker.lemma))
                                ] += 1
            for token in sentence.tokens:
                form = token.form.casefold()
                lemma = normalize_lemma(token.lemma)
                if _WORD_RE.fullmatch(form):
                    self.form_pos[form][token.upos] += 1
                    # Some UD rows carry placeholder/non-lexical lemmas. Keep
                    # their usable surface-form POS count, but never serialize
                    # an empty or non-word lemma key into the portable model.
                    if _WORD_RE.fullmatch(lemma):
                        self.lemma_pos[lemma][token.upos] += 1
                    self.training_tokens += 1
                if token.head == 0:
                    self.root_pos[token.upos] += 1
                    continue
                head = by_id.get(token.head)
                if head is None:
                    continue
                direction = "left" if token.token_id < head.token_id else "right"
                key = (head.upos, token.upos, direction)
                self.edge_counts[(*key, token.deprel)] += 1
                self.edge_totals[key] += 1
        return self

    def _pos(self, form: str, lemma: str, morphology: str) -> tuple[str, float]:
        exact = self.form_pos.get(form)
        if exact:
            total = sum(exact.values())
            tag, count = exact.most_common(1)[0]
            return tag, count / total
        if form in _FUNCTION_POS:
            return _FUNCTION_POS[form], 0.96
        known_lemma = self.lemma_pos.get(lemma)
        if known_lemma:
            total = sum(known_lemma.values())
            tag, count = known_lemma.most_common(1)[0]
            return tag, min(0.88, count / total * 0.88)
        family_map = {
            "plural": "NOUN",
            "past": "VERB",
            "gerund": "VERB",
            "participle": "VERB",
            "third_person_singular": "VERB",
            "comparative": "ADJ",
            "superlative": "ADJ",
        }
        if morphology in family_map:
            return family_map[morphology], 0.58
        if form.endswith("ly") and len(form) > 3:
            return "ADV", 0.48
        if form.endswith(("tion", "sion", "ment", "ness", "ity", "ship", "er", "or")):
            return "NOUN", 0.42
        if form.endswith(("able", "ible", "ous", "ful", "less", "ive", "al", "ic")):
            return "ADJ", 0.42
        if form.endswith(("ing", "ed")):
            return "VERB", 0.38
        if self.graph is not None:
            wordnet_pos_to_upos = {
                "n": "NOUN", "v": "VERB", "a": "ADJ", "s": "ADJ", "r": "ADV",
            }
            lexical_pos = {
                sense.part_of_speech
                for sense in self.graph.senses_for(lemma)
                if sense.part_of_speech in wordnet_pos_to_upos
            }
            if len(lexical_pos) == 1:
                tag = wordnet_pos_to_upos[next(iter(lexical_pos))]
                return tag, 0.52
        return "X", 0.0

    def _edge_confidence(
        self,
        head_upos: str,
        child_upos: str,
        relation: str,
        direction: str,
        fallback: float,
    ) -> tuple[float, str]:
        key = (head_upos, child_upos, direction)
        count = self.edge_counts.get((*key, relation), 0)
        total = self.edge_totals.get(key, 0)
        if not count or not total:
            return fallback, "bounded_order_heuristic"
        reliability = count / total
        support = min(0.18, log(1.0 + count) / 30.0)
        return min(0.92, fallback + 0.18 * reliability + support), "ud_pattern_plus_order"

    def _verb_frame_adjustment(self, lemma: str, relation: str) -> float:
        """Return bounded predicate-specific support learned from UD dependencies."""
        normalized = normalize_lemma(lemma)
        observations = self.verb_occurrences.get(normalized, 0)
        count = self.verb_relation_counts.get((normalized, relation), 0)
        if observations < 2 or count < 2:
            return 0.0
        prevalence = min(1.0, count / observations)
        return min(0.12, 0.025 + 0.07 * prevalence + min(0.025, log(1.0 + count) / 100.0))

    def _ud_argument_adjustment(
        self, lemma: str, relation: str, child_upos: str,
        marker: str | None = None,
    ) -> tuple[float, str]:
        """Score argument candidates using predicate-specific UD frame evidence."""
        verb = normalize_lemma(lemma)
        observations = self.verb_relation_counts.get((verb, relation), 0)
        if observations < 2:
            return 0.0, "bounded_order_heuristic"
        pos_count = self.verb_relation_child_pos_counts.get(
            (verb, relation, child_upos), 0
        )
        pos_reliability = pos_count / observations
        # Shrink sparse observations; the cap prevents a frequent treebank
        # frame from overpowering local syntax.
        adjustment = min(0.14, 0.14 * pos_reliability * observations / (observations + 5))
        source = "ud_predicate_frame"
        if relation == "obl" and marker:
            marker = normalize_lemma(marker)
            marker_count = self.verb_oblique_marker_counts.get((verb, marker), 0)
            marker_total = self.verb_oblique_marker_totals.get(verb, 0)
            if marker_count >= 2 and marker_total:
                marker_reliability = marker_count / marker_total
                adjustment += min(0.10, 0.10 * marker_reliability)
                source = "ud_verb_frame_plus_order"
        return min(0.20, adjustment), source if adjustment else "bounded_order_heuristic"

    def _arguments(
        self,
        tokens: Sequence[TransferToken],
        *,
        expand_candidate_arguments: bool = False,
        max_candidates_per_relation: int | None = None,
        generate_indirect_object_candidates: bool = False,
        generate_adverbial_candidates: bool = False,
        generate_bare_xcomp_candidates: bool = False,
        require_clause_frame_support: bool = False,
    ) -> tuple[ArgumentHypothesis, ...]:
        """Infer arguments within bounded clause spans, not a flat token window.

        Clause segmentation prevents arguments crossing punctuation, subordinate
        markers and coordinated predicates. Shared arguments in coordination are
        explicit inferred hypotheses, distinct from direct basic-UD attachments.
        """
        if not isinstance(expand_candidate_arguments, bool):
            raise TypeError("expand_candidate_arguments must be a boolean")
        if not isinstance(generate_indirect_object_candidates, bool):
            raise TypeError("generate_indirect_object_candidates must be a boolean")
        if not isinstance(generate_adverbial_candidates, bool):
            raise TypeError("generate_adverbial_candidates must be a boolean")
        if not isinstance(generate_bare_xcomp_candidates, bool):
            raise TypeError("generate_bare_xcomp_candidates must be a boolean")
        if not isinstance(require_clause_frame_support, bool):
            raise TypeError("require_clause_frame_support must be a boolean")
        if max_candidates_per_relation is not None and (
            isinstance(max_candidates_per_relation, bool)
            or not isinstance(max_candidates_per_relation, int)
            or not 1 <= max_candidates_per_relation <= 8
        ):
            raise ValueError("max_candidates_per_relation must be an integer from 1 to 8")
        candidate_limit = (
            max_candidates_per_relation if max_candidates_per_relation is not None
            else 4 if expand_candidate_arguments else 1
        )
        if not tokens:
            return ()

        nominal = {"NOUN", "PROPN", "PRON"}
        hard_punctuation = {".", "!", "?", ";", ":"}

        def nearest_verb(start: int, end: int, reverse: bool = False) -> int | None:
            indices = range(end - 1, start - 1, -1) if reverse else range(start, end)
            for index in indices:
                if tokens[index].upos == "VERB":
                    return index
            return None

        # Each separator stores the last token in the left clause and the first
        # token in the right clause. Connector tokens themselves are not candidates.
        separators: list[tuple[int, int, str, int | None, int | None]] = []
        initial_clause_edges: list[tuple[int, int, str, str, str]] = []
        sentence_start = 0
        for index, token in enumerate(tokens):
            surface = token.surface.casefold()
            if token.upos == "PUNCT" and surface in hard_punctuation:
                if surface in {";", ":"}:
                    left = nearest_verb(sentence_start, index, reverse=True)
                    next_hard = next(
                        (
                            j for j in range(index + 1, len(tokens))
                            if tokens[j].upos == "PUNCT"
                            and tokens[j].surface.casefold() in hard_punctuation
                        ),
                        len(tokens),
                    )
                    right = nearest_verb(index + 1, next_hard)
                    separators.append((index, index + 1, "parataxis", left, right))
                else:
                    separators.append((index, index + 1, "sentence", None, None))
                sentence_start = index + 1
                continue

            if token.upos == "PUNCT" and surface == ",":
                left = nearest_verb(sentence_start, index, reverse=True)
                next_hard = next(
                    (
                        j for j in range(index + 1, len(tokens))
                        if tokens[j].upos == "PUNCT"
                        and tokens[j].surface.casefold() in hard_punctuation
                    ),
                    len(tokens),
                )
                right = nearest_verb(index + 1, next_hard)
                if left is not None and right is not None:
                    separators.append((index, index + 1, "comma_clause", left, right))
                continue

            is_connector = token.upos in {"CCONJ", "SCONJ"}
            is_relative = surface in {"who", "whom", "whose", "which", "that"}
            is_infinitive = (
                token.upos == "ADP"
                and surface == "to"
                and index + 1 < len(tokens)
                and tokens[index + 1].upos == "VERB"
            )
            if not (is_connector or is_relative or is_infinitive):
                continue

            right_bound = next(
                (
                    j for j in range(index + 1, len(tokens))
                    if tokens[j].upos == "PUNCT"
                    and tokens[j].surface.casefold() in hard_punctuation
                ),
                len(tokens),
            )
            left = nearest_verb(sentence_start, index, reverse=True)
            right = nearest_verb(index + 1, right_bound)

            # A relative clause can follow a nominal antecedent before any
            # matrix verb (The device that failed...). Keep its pronoun inside
            # the subordinate clause and do not require a left-side predicate.
            relative_antecedent = None
            candidate_index = index - 1
            # A preposition immediately before the relative pronoun belongs
            # to the relative clause ("the engine to which..."). A preposition
            # before the candidate nominal instead marks a PP object, which
            # must not steal the antecedent ("the pilot from Nairobi who...").
            if candidate_index >= sentence_start and tokens[candidate_index].upos == "ADP":
                candidate_index -= 1
                if (
                    candidate_index >= sentence_start
                    and tokens[candidate_index].upos == "PUNCT"
                    and tokens[candidate_index].surface == ","
                ):
                    candidate_index -= 1
                if (
                    candidate_index >= sentence_start
                    and tokens[candidate_index].upos in nominal
                ):
                    relative_antecedent = candidate_index
            else:
                if (
                    candidate_index >= sentence_start
                    and tokens[candidate_index].upos == "PUNCT"
                    and tokens[candidate_index].surface == ","
                ):
                    candidate_index -= 1
                if (
                    candidate_index >= sentence_start
                    and tokens[candidate_index].upos in nominal
                    and not (
                        candidate_index > sentence_start
                        and tokens[candidate_index - 1].upos == "ADP"
                    )
                ):
                    relative_antecedent = candidate_index
            prior_is_nominal = relative_antecedent is not None
            has_overt_subject = (
                right is not None
                and any(
                    tokens[j].upos in nominal
                    for j in range(index + 1, right)
                )
            )
            right_clause_end = next(
                (
                    j for j in range(right + 1, right_bound)
                    if tokens[j].upos in {"SCONJ", "CCONJ"}
                ),
                right_bound,
            ) if right is not None else right_bound
            has_postverbal_nominal = (
                right is not None
                and any(
                    tokens[j].upos in nominal
                    for j in range(right + 1, right_clause_end)
                )
            )
            right_lemma = (
                normalize_lemma(tokens[right].lemma)
                if right is not None else ""
            )
            learned_transitive_frame = (
                self.verb_relation_counts.get((right_lemma, "obj"), 0) >= 2
            )
            # "the device that technicians repaired" has a relative-clause
            # object gap, while "believe that technicians repaired devices"
            # is a content complement. A nominal immediately before "that"
            # changes the analysis: if the subordinate predicate has its
            # learned object filled, do not attach it to the distant matrix
            # verb as ccomp. If its learned object is missing, the pronoun
            # can represent the relative gap. Unresolved nominal complements
            # remain unlinked rather than being forced into either class.
            # The regression fixture records token/frame diagnostics if this
            # evidence-gated relative-gap hypothesis does not fire.
            that_relative_gap = (
                surface == "that"
                and prior_is_nominal
                and has_overt_subject
                and learned_transitive_frame
                and not has_postverbal_nominal
            )
            is_relative_clause = (
                is_relative and right is not None and prior_is_nominal
                and (
                    surface != "that"
                    or not has_overt_subject
                    or that_relative_gap
                )
            )
            if is_relative_clause:
                separators.append((index, index, "relative_clause", relative_antecedent, right))
                continue

            if left is None and token.upos == "SCONJ" and right is not None:
                # Initial subordinate/subject clauses need a matrix predicate
                # to the right. Without one, leave the marker unresolved.
                comma = next(
                    (
                        j for j in range(right + 1, right_bound)
                        if tokens[j].upos == "PUNCT"
                        and tokens[j].surface == ","
                    ),
                    None,
                )
                main = (
                    nearest_verb(comma + 1, right_bound)
                    if comma is not None
                    else nearest_verb(right + 1, right_bound)
                )
                if main is not None and not prior_is_nominal:
                    relation = "csubj" if surface in {"that", "whether"} else "advcl"
                    initial_clause_edges.append((main, right, relation, surface, "left"))
                continue

            if left is None or right is None:
                continue

            right_start = index if is_infinitive else index + 1
            kind = (
                "coordination" if token.upos == "CCONJ"
                else "subordination" if is_connector or is_relative
                else "infinitive"
            )
            separators.append((index, right_start, kind, left, right))

        separators.sort(key=lambda item: (item[0], item[1]))
        spans: list[tuple[int, int]] = []
        coordination_pairs: list[tuple[int, int]] = []
        cursor = 0
        for left_end, right_start, kind, left_verb, right_verb in separators:
            left_end = max(cursor, left_end)
            right_start = max(left_end, right_start)
            if left_end > cursor:
                spans.append((cursor, left_end))
            if kind == "coordination" and left_verb is not None and right_verb is not None:
                coordination_pairs.append((left_verb, right_verb))
            cursor = max(cursor, right_start)
        if cursor < len(tokens):
            spans.append((cursor, len(tokens)))
        if not spans:
            spans = [(0, len(tokens))]

        arguments: dict[tuple[int, int, str], ArgumentHypothesis] = {}
        for span_start, span_end in spans:
            predicates = [
                index for index in range(span_start, span_end)
                if tokens[index].upos == "VERB"
            ]

            # Mark every nominal inside a PP, not just its head. Otherwise
            # "for image classification" can incorrectly yield "image" as a
            # direct object while also yielding "classification" as an oblique.
            pp_targets: set[int] = set()
            pp_by_marker: dict[int, int] = {}
            for prep_index in range(span_start, span_end):
                prep = tokens[prep_index]
                if prep.upos != "ADP":
                    continue
                if (
                    prep.surface.casefold() == "to"
                    and prep_index + 1 < span_end
                    and tokens[prep_index + 1].upos == "VERB"
                ):
                    continue
                nominal_positions = []
                for candidate_index in range(prep_index + 1, span_end):
                    candidate = tokens[candidate_index]
                    if candidate.upos in {
                        "PUNCT", "CCONJ", "SCONJ", "ADP", "VERB"
                    }:
                        break
                    if candidate.upos in nominal:
                        nominal_positions.append(candidate_index)
                if nominal_positions:
                    target_index = nominal_positions[-1]
                    pp_targets.update(nominal_positions)
                    pp_by_marker[prep_index] = target_index

            # English copular clauses commonly place the semantic predicate
            # in a noun/adjective ("A is part of B", "A is similar to B"),
            # while the AUX copula is absent from ordinary VERB-only frames.
            # Build explicit, provenance-tagged hypotheses on the copula so
            # subject, complement and PP participant can share one predicate.
            for copula_index in range(span_start, span_end):
                copula = tokens[copula_index]
                if not (
                    copula.upos == "AUX"
                    and (
                        normalize_lemma(copula.lemma) == "be"
                        or copula.surface.casefold() in {
                            "am", "is", "are", "was", "were", "been", "being"
                        }
                    )
                ):
                    continue

                next_verb = next((
                    index for index in range(copula_index + 1, span_end)
                    if tokens[index].upos == "VERB"
                    or tokens[index].upos in {"PUNCT", "CCONJ", "SCONJ"}
                ), span_end)
                complement_candidates = [
                    index for index in range(copula_index + 1, next_verb)
                    if tokens[index].upos in {"NOUN", "PROPN", "ADJ"}
                    and index not in pp_targets
                ]
                if not complement_candidates:
                    continue
                noun_complements = [
                    index for index in complement_candidates
                    if tokens[index].upos in {"NOUN", "PROPN"}
                ]
                complement_index = (
                    noun_complements[-1] if noun_complements
                    else complement_candidates[0]
                )
                complement = tokens[complement_index]

                subject_candidates = []
                for candidate_index in range(copula_index - 1, span_start - 1, -1):
                    candidate = tokens[candidate_index]
                    if candidate.upos in {"PUNCT", "CCONJ", "SCONJ", "VERB"}:
                        break
                    if candidate.upos not in nominal or candidate_index in pp_targets:
                        continue
                    score, _source = self._edge_confidence(
                        complement.upos, candidate.upos, "nsubj", "left", 0.48
                    )
                    subject_candidates.append((score, candidate))
                subject = max(
                    subject_candidates,
                    key=lambda item: (item[0], item[1].index),
                    default=None,
                )
                if subject is None:
                    continue

                arguments[(copula_index, subject[1].index, "nsubj")] = ArgumentHypothesis(
                    copula_index, subject[1].index, "nsubj",
                    min(0.90, max(0.48, subject[0])),
                    "copular_predicate_frame",
                )
                complement_relation = (
                    "attr" if complement.upos in {"NOUN", "PROPN"} else "acomp"
                )
                arguments[(copula_index, complement_index, complement_relation)] = ArgumentHypothesis(
                    copula_index, complement_index, complement_relation,
                    0.72, "copular_predicate_frame",
                )

                # Project a PP attached to the nominal/adjectival complement
                # onto the same copular frame, but never cross a following
                # lexical verb into its own argument structure.
                for prep_index, target_index in pp_by_marker.items():
                    if not (complement_index < prep_index < next_verb):
                        continue
                    prep = tokens[prep_index]
                    target = tokens[target_index]
                    relation = (
                        "nmod" if complement.upos in {"NOUN", "PROPN"} else "obl"
                    )
                    confidence, _source = self._edge_confidence(
                        complement.upos, target.upos, relation, "right", 0.46
                    )
                    if confidence >= 0.42:
                        arguments[(copula_index, target_index, "obl")] = ArgumentHypothesis(
                            copula_index, target_index, "obl",
                            min(0.90, confidence),
                            "copular_predicate_frame",
                            prep.lemma,
                        )

            if not predicates:
                continue

            for predicate_offset, verb_index in enumerate(predicates):
                verb = tokens[verb_index]
                left_start = (
                    predicates[predicate_offset - 1] + 1
                    if predicate_offset > 0 else span_start
                )
                right_end = (
                    predicates[predicate_offset + 1]
                    if predicate_offset + 1 < len(predicates) else span_end
                )

                subject_candidates = []
                for candidate_index in range(verb_index - 1, left_start - 1, -1):
                    candidate = tokens[candidate_index]
                    if candidate.upos in {"PUNCT", "CCONJ", "SCONJ", "VERB"}:
                        break
                    relative_that = (
                        candidate.surface.casefold() == "that"
                        and candidate_index + 1 < verb_index
                        and tokens[candidate_index + 1].upos == "VERB"
                    )
                    if (candidate.upos in nominal or relative_that) and candidate_index not in pp_targets:
                        base, base_source = self._edge_confidence(
                            verb.upos, candidate.upos, "nsubj", "left", 0.38
                        )
                        learned, learned_source = self._ud_argument_adjustment(
                            verb.lemma, "nsubj", candidate.upos
                        )
                        subject_candidates.append((
                            base + learned, candidate, learned_source if learned else base_source
                        ))
                subject_candidates.sort(key=lambda item: (-item[0], -item[1].index))
                selected_subjects = (
                    subject_candidates[:candidate_limit]
                )
                for subject_score, subject_token, subject_source in selected_subjects:
                    confidence = min(
                        0.95,
                        subject_score + self._verb_frame_adjustment(verb.lemma, "nsubj"),
                    )
                    if confidence >= 0.42:
                        arguments[(verb_index, subject_token.index, "nsubj")] = ArgumentHypothesis(
                            verb_index, subject_token.index, "nsubj",
                            confidence, subject_source,
                        )

                object_candidates = []
                for candidate_index in range(verb_index + 1, right_end):
                    candidate = tokens[candidate_index]
                    if candidate.upos in {"PUNCT", "CCONJ", "SCONJ", "VERB"}:
                        break
                    if candidate.upos in nominal and candidate_index not in pp_targets:
                        base, base_source = self._edge_confidence(
                            verb.upos, candidate.upos, "obj", "right", 0.35
                        )
                        learned, learned_source = self._ud_argument_adjustment(
                            verb.lemma, "obj", candidate.upos
                        )
                        object_candidates.append((
                            base + learned, candidate, learned_source if learned else base_source
                        ))
                object_candidates.sort(key=lambda item: (-item[0], item[1].index))
                selected_objects = (
                    object_candidates[:candidate_limit]
                )
                if generate_indirect_object_candidates and len(object_candidates) >= 2:
                    # Keep a recipient-like first nominal only when UD training
                    # independently supports this predicate's iobj frame.
                    iobj_support = self.verb_relation_counts.get(
                        (normalize_lemma(verb.lemma), "iobj"), 0
                    )
                    if iobj_support >= 2:
                        first_object = min(object_candidates, key=lambda item: item[1].index)
                        iobj_score, iobj_source = self._ud_argument_adjustment(
                            verb.lemma, "iobj", first_object[1].upos
                        )
                        confidence = min(
                            0.95, first_object[0] + iobj_score
                            + self._verb_frame_adjustment(verb.lemma, "iobj"),
                        )
                        if confidence >= 0.42:
                            arguments[(verb_index, first_object[1].index, "iobj")] = ArgumentHypothesis(
                                verb_index, first_object[1].index, "iobj", confidence,
                                iobj_source if iobj_score else "ud_double_object_frame",
                            )
                for object_score, object_token, object_source in selected_objects:
                    confidence = min(
                        0.95,
                        object_score + self._verb_frame_adjustment(verb.lemma, "obj"),
                    )
                    if confidence >= 0.42:
                        arguments[(verb_index, object_token.index, "obj")] = ArgumentHypothesis(
                            verb_index, object_token.index, "obj",
                            confidence, object_source,
                        )

                if generate_adverbial_candidates:
                    degree_or_polarity = {
                        "almost", "barely", "enough", "extremely", "hardly",
                        "just", "less", "least", "more", "most", "nearly",
                        "never", "not", "quite", "rather", "so", "too", "very",
                    }
                    for candidate_index in range(left_start, right_end):
                        candidate = tokens[candidate_index]
                        if (
                            candidate.upos != "ADV"
                            or candidate_index in pp_targets
                            or candidate.surface.casefold() in degree_or_polarity
                        ):
                            continue
                        if (
                            candidate_index + 1 < right_end
                            and tokens[candidate_index + 1].upos == "ADJ"
                        ) or (
                            candidate_index > left_start
                            and tokens[candidate_index - 1].upos == "ADJ"
                        ):
                            continue
                        nearest = min(
                            (abs(candidate_index - other) for other in predicates),
                            default=None,
                        )
                        own_distance = abs(candidate_index - verb_index)
                        if nearest is None or own_distance != nearest:
                            continue
                        if sum(abs(candidate_index - other) == nearest for other in predicates) != 1:
                            continue
                        direction = "left" if candidate_index < verb_index else "right"
                        confidence, source = self._edge_confidence(
                            verb.upos, candidate.upos, "advmod", direction, 0.28
                        )
                        if confidence >= 0.42:
                            arguments[(verb_index, candidate_index, "advmod")] = ArgumentHypothesis(
                                verb_index, candidate_index, "advmod", confidence, source,
                            )

                for prep_index, target_index in pp_by_marker.items():
                    if prep_index <= verb_index or target_index >= right_end:
                        continue
                    prep = tokens[prep_index]
                    target = tokens[target_index]
                    verb_lemma = normalize_lemma(verb.lemma)
                    marker = normalize_lemma(prep.lemma)
                    marker_support = self.verb_oblique_marker_counts.get(
                        (verb_lemma, marker), 0
                    )
                    confidence, source = self._edge_confidence(
                        verb.upos, target.upos, "obl", "right", 0.28
                    )
                    learned, learned_source = self._ud_argument_adjustment(
                        verb.lemma, "obl", target.upos, prep.lemma
                    )
                    adjustment = self._verb_frame_adjustment(verb.lemma, "obl")
                    if marker_support >= 2:
                        adjustment += min(
                            0.08, 0.02 + log(1.0 + marker_support) / 60.0
                        )
                    elif selected_objects:
                        confidence -= 0.05
                    confidence = min(0.95, confidence + adjustment + learned)
                    if learned:
                        source = learned_source
                    elif adjustment:
                        source = "ud_verb_frame_plus_order"
                    if confidence >= 0.42:
                        arguments[(verb_index, target.index, "obl")] = ArgumentHypothesis(
                            verb_index, target.index, "obl", confidence, source, prep.lemma
                        )

        # Coordinated predicates can share an unexpressed subject or object.
        # Inferred arcs remain available as semantic evidence and are tagged so
        # strict basic-UD dependency evaluation can exclude them.
        for left_verb, right_verb in coordination_pairs:
            left_subjects = [
                item for item in arguments.values()
                if item.head_index == left_verb and item.relation == "nsubj"
            ]
            right_subjects = [
                item for item in arguments.values()
                if item.head_index == right_verb and item.relation == "nsubj"
            ]
            if left_subjects and not right_subjects:
                source = max(left_subjects, key=lambda item: item.confidence)
                arguments[(right_verb, source.child_index, "nsubj")] = ArgumentHypothesis(
                    right_verb, source.child_index, "nsubj",
                    max(0.42, source.confidence * 0.90),
                    "clause_coordination_inheritance",
                )
            elif right_subjects and not left_subjects:
                source = max(right_subjects, key=lambda item: item.confidence)
                arguments[(left_verb, source.child_index, "nsubj")] = ArgumentHypothesis(
                    left_verb, source.child_index, "nsubj",
                    max(0.42, source.confidence * 0.90),
                    "clause_coordination_inheritance",
                )

            left_objects = [
                item for item in arguments.values()
                if item.head_index == left_verb and item.relation == "obj"
            ]
            right_objects = [
                item for item in arguments.values()
                if item.head_index == right_verb and item.relation == "obj"
            ]
            if left_objects and not right_objects:
                source = max(left_objects, key=lambda item: item.confidence)
                arguments[(right_verb, source.child_index, "obj")] = ArgumentHypothesis(
                    right_verb, source.child_index, "obj",
                    max(0.42, source.confidence * 0.85),
                    "clause_coordination_inheritance",
                )
            elif right_objects and not left_objects:
                source = max(right_objects, key=lambda item: item.confidence)
                arguments[(left_verb, source.child_index, "obj")] = ArgumentHypothesis(
                    left_verb, source.child_index, "obj",
                    max(0.42, source.confidence * 0.85),
                    "clause_coordination_inheritance",
                )

        # Add explicit clause-dependency hypotheses from clause markers and
        # punctuation. These remain hypotheses (with bounded confidence), not
        # asserted parses; the meaning composer preserves their evidence.
        complement_verbs = {
            "ask", "believe", "check", "decide", "determine", "expect",
            "explain", "guess", "hear", "hope", "know", "learn", "notice",
            "observe", "realize", "report", "say", "see", "show", "tell",
            "think", "understand", "wonder",
        }

        def add_clause_edge(
            head_index: int,
            child_index: int,
            relation: str,
            marker: str | None,
            direction: str,
        ) -> None:
            if (
                head_index == child_index
                or head_index < 0 or child_index < 0
                or head_index >= len(tokens) or child_index >= len(tokens)
            ):
                return
            head_token = tokens[head_index]
            child_token = tokens[child_index]
            if (
                require_clause_frame_support
                and relation in {"ccomp", "advcl"}
                and (
                    head_token.upos != "VERB"
                    or self.verb_relation_counts.get(
                        (normalize_lemma(head_token.lemma), relation), 0
                    ) < 2
                )
            ):
                return
            confidence, source = self._edge_confidence(
                head_token.upos, child_token.upos, relation, direction, 0.55
            )
            if source == "bounded_order_heuristic":
                source = "clause_marker_rule"
            else:
                source = "ud_pattern_plus_clause_marker"
            if head_token.upos == "VERB" and relation != "acl:relcl":
                confidence = min(
                    0.92,
                    confidence + self._verb_frame_adjustment(head_token.lemma, relation),
                )
            if confidence >= 0.42:
                arguments[(head_index, child_index, relation)] = ArgumentHypothesis(
                    head_index, child_index, relation, confidence, source, marker
                )

        initial_pairs = {(child, head) for head, child, _rel, _mark, _direction
                         in initial_clause_edges}
        for head, child, relation, marker, direction in initial_clause_edges:
            add_clause_edge(head, child, relation, marker, direction)

        for marker_index, _right_start, kind, left_verb, right_verb in separators:
            marker = tokens[marker_index].surface.casefold() if marker_index < len(tokens) else None
            if kind == "relative_clause":
                antecedent_index = left_verb
                if (
                    right_verb is not None
                    and antecedent_index >= 0
                    and tokens[antecedent_index].upos in nominal
                ):
                    add_clause_edge(
                        antecedent_index, right_verb, "acl:relcl",
                        marker, "right",
                    )
                continue
            if left_verb is None or right_verb is None:
                continue
            if kind == "comma_clause" and (left_verb, right_verb) in initial_pairs:
                continue
            if kind == "coordination":
                add_clause_edge(left_verb, right_verb, "conj", marker, "right")
                continue
            if kind == "infinitive":
                add_clause_edge(left_verb, right_verb, "xcomp", marker, "right")
                continue
            if kind == "subordination":
                governor_lemma = normalize_lemma(tokens[left_verb].lemma)
                if marker in {"that", "whether"}:
                    relation = "ccomp"
                elif marker == "if" and governor_lemma in complement_verbs:
                    relation = "ccomp"
                elif marker in {"who", "whom", "whose", "which"}:
                    # Relative/interrogative pronouns are not adverbial markers.
                    # If a clear nominal antecedent was not found above, only
                    # emit a complement hypothesis for a predicate that can
                    # select an interrogative complement; otherwise abstain.
                    if governor_lemma not in complement_verbs:
                        continue
                    relation = "ccomp"
                else:
                    relation = "advcl"
                add_clause_edge(left_verb, right_verb, relation, marker, "right")
                continue
            if kind in {"comma_clause", "parataxis"}:
                add_clause_edge(left_verb, right_verb, "parataxis", marker, "right")

        # Optional markerless xcomp recovery. Only adjacent lexical verbs are
        # considered, and only when the governor's own training documents
        # contain repeated xcomp evidence. This avoids treating arbitrary
        # verb sequences as complements; the result remains a hypothesis.
        if generate_bare_xcomp_candidates:
            for span_start, span_end in spans:
                for governor_index in range(span_start, span_end - 1):
                    governor = tokens[governor_index]
                    if governor.upos != "VERB":
                        continue
                    for complement_index in range(
                        governor_index + 1, min(span_end, governor_index + 3)
                    ):
                        complement = tokens[complement_index]
                        between = tokens[governor_index + 1:complement_index]
                        if (
                            complement.upos != "VERB"
                            or complement.morphology != "infinitive"
                            or len(between) > 1
                            or any(token.upos not in nominal for token in between)
                        ):
                            continue
                        if self.verb_relation_counts.get(
                            (normalize_lemma(governor.lemma), "xcomp"), 0
                        ) < 2:
                            continue
                        if between and not any(
                            item.head_index == governor_index
                            and item.child_index == between[0].index
                            and item.relation == "obj"
                            for item in arguments.values()
                        ):
                            continue
                        add_clause_edge(
                            governor_index, complement_index, "xcomp", None, "right"
                        )

        # A coordinated nominal subject may contain two separate
        # participant mentions even when the lightweight clause segmenter
        # produces only one direct subject edge. Preserve the second member
        # as an explicitly inferred attachment candidate; do not resolve
        # semantic roles or collapse the coordinated mentions.
        for connector_index, connector in enumerate(tokens):
            if connector.upos != "CCONJ" or connector.surface.casefold() not in {
                "and", "or", "nor",
            }:
                continue

            left_nominal = None
            for candidate_index in range(connector_index - 1, -1, -1):
                candidate = tokens[candidate_index]
                if candidate.upos in nominal:
                    left_nominal = candidate_index
                    break
                if candidate.upos in {"PUNCT", "CCONJ", "SCONJ", "VERB", "ADP"}:
                    break
            right_nominal = None
            for candidate_index in range(connector_index + 1, len(tokens)):
                candidate = tokens[candidate_index]
                if candidate.upos in nominal:
                    right_nominal = candidate_index
                    break
                if candidate.upos in {"PUNCT", "CCONJ", "SCONJ", "VERB", "ADP"}:
                    break
            if left_nominal is None or right_nominal is None:
                continue
            if any(
                tokens[index].upos == "VERB"
                for index in range(left_nominal + 1, right_nominal)
            ):
                continue

            sentence_start = 0
            for index in range(connector_index - 1, -1, -1):
                if tokens[index].upos == "PUNCT" and tokens[index].surface in hard_punctuation:
                    sentence_start = index + 1
                    break
            sentence_end = next(
                (
                    index for index in range(right_nominal + 1, len(tokens))
                    if tokens[index].upos == "PUNCT"
                    and tokens[index].surface in hard_punctuation
                ),
                len(tokens),
            )
            preceding_verb = nearest_verb(
                sentence_start, left_nominal, reverse=True
            )
            if preceding_verb is not None:
                # A postverbal nominal pair can share an object relation,
                # provided the second conjunct is not the subject of another
                # predicate (for example, "Nora repairs engine and machine").
                if nearest_verb(right_nominal + 1, sentence_end) is not None:
                    continue
                direct = arguments.get((preceding_verb, left_nominal, "obj"))
                if direct is not None:
                    arguments[(preceding_verb, right_nominal, "obj")] = ArgumentHypothesis(
                        preceding_verb,
                        right_nominal,
                        "obj",
                        max(0.42, direct.confidence * 0.90),
                        "nominal_coordination_shared_argument",
                    )
                continue

            shared_verb = nearest_verb(right_nominal + 1, sentence_end)
            if shared_verb is None:
                continue
            direct = arguments.get((shared_verb, right_nominal, "nsubj"))
            if direct is None:
                continue
            arguments[(shared_verb, left_nominal, "nsubj")] = ArgumentHypothesis(
                shared_verb,
                left_nominal,
                "nsubj",
                max(0.42, direct.confidence * 0.90),
                "nominal_coordination_shared_argument",
            )

        return tuple(sorted(
            arguments.values(),
            key=lambda item: (item.head_index, item.child_index, item.relation),
        ))

    def _gloss_terms(self, synset_id: str) -> frozenset[str]:
        cached = self._gloss_cache.get(synset_id)
        if cached is not None:
            return cached
        if self.graph is None:
            return frozenset()
        synset = self.graph.synsets.get(synset_id)
        if synset is None:
            return frozenset()
        description = " ".join(synset.definitions + synset.examples).casefold()
        terms = set(re.findall(r"[a-z]+", description))
        for entry_id in synset.member_entry_ids:
            entry = self.graph.entries.get(entry_id)
            if entry is not None:
                terms.update(normalize_lemma(entry.lemma).split())
        result = frozenset(term for term in terms if term not in _STOP and len(term) > 1)
        if len(self._gloss_cache) < 32768:
            self._gloss_cache[synset_id] = result
        return result

    def _synonyms(self, sense_id: str) -> tuple[str, ...]:
        cached = self._synonym_cache.get(sense_id)
        if cached is not None:
            return cached
        if self.graph is None:
            return ()
        values = self.graph.synonyms_for_sense(sense_id)
        result = tuple(value for value in values if value)
        if len(self._synonym_cache) < 32768:
            self._synonym_cache[sense_id] = result
        return result

    def _hypernym_members(self, sense_id: str) -> tuple[str, ...]:
        cached = self._hypernym_cache.get(sense_id)
        if cached is not None:
            return cached
        if self.graph is None:
            return ()
        members: set[str] = set()
        for related, depth in self.graph.related_synsets(
            sense_id, relation="hypernym", max_hops=1
        ):
            if depth != 1:
                continue
            for entry_id in related.member_entry_ids:
                entry = self.graph.entries.get(entry_id)
                if entry is not None:
                    lemma = normalize_lemma(entry.lemma)
                    if lemma and lemma not in _STOP:
                        members.add(lemma)
        result = tuple(sorted(members))
        if len(self._hypernym_cache) < 32768:
            self._hypernym_cache[sense_id] = result
        return result

    def _semantic_features(
        self, tokens: Sequence[TransferToken]
    ) -> tuple[set[str], int]:
        if self.graph is None:
            return set(), 0
        features: set[str] = set()
        grounded = 0
        lemmas = [token.lemma for token in tokens if token.upos != "PUNCT"]
        for token in tokens:
            pos = _WORDNET_POS.get(token.upos)
            if pos is None and token.upos == "X":
                unknown_pos = {sense.part_of_speech for sense in self.graph.senses_for(token.lemma)}
                pos = next(iter(unknown_pos)) if len(unknown_pos) == 1 else None
            if pos is None or not _WORD_RE.fullmatch(token.lemma):
                continue
            senses = self.graph.senses_for(token.lemma, pos)
            by_synset = {sense.synset_id: sense for sense in senses}
            if not by_synset:
                continue
            context = {
                lemma for lemma in lemmas
                if lemma != token.lemma and lemma not in _STOP
            }
            scored = []
            for synset_id, sense in by_synset.items():
                overlap = len(context & self._gloss_terms(synset_id))
                scored.append((overlap, synset_id, sense))
            scored.sort(key=lambda row: (-row[0], row[1]))
            best = scored[0]
            second = scored[1][0] if len(scored) > 1 else -1
            # A single-sense lemma is grounded directly. Polysemous lemmas
            # require at least one context overlap and a strict margin.
            resolved = len(scored) == 1 or (best[0] >= 1 and best[0] > second)
            if not resolved:
                features.add(f"wn_ambiguous_{pos}_{min(9, len(scored))}")
                continue
            grounded += 1
            features.add(f"wn_sense_{token.lemma}_{pos}")
            for synonym in self._synonyms(best[2].sense_id)[:4]:
                if synonym != token.lemma:
                    features.add(f"wn_synonym_{synonym}")
            for hypernym in self._hypernym_members(best[2].sense_id)[:4]:
                features.add(f"wn_hypernym_{hypernym}")
        return features, grounded



    def _argument_reasoning_features(
        self,
        tokens: Sequence[TransferToken],
        arguments: Sequence[ArgumentHypothesis],
    ) -> set[str]:
        """Emit reusable predicate-argument frames with explicit evidence quality."""
        features: set[str] = set()
        for argument in arguments:
            head = tokens[argument.head_index]
            child = tokens[argument.child_index]
            distance = abs(child.index - head.index)
            distance_band = (
                "adjacent" if distance <= 2
                else "near" if distance <= 5
                else "far"
            )
            confidence_band = (
                "high" if argument.confidence >= 0.70
                else "medium" if argument.confidence >= 0.50
                else "low"
            )
            features.add(
                f"reason_frame_{argument.relation}_{head.upos.lower()}_{child.upos.lower()}"
            )
            features.add(f"reason_predicate_{head.lemma}_{argument.relation}")
            features.add(
                f"reason_evidence_{argument.source}_{argument.relation}"
            )
            features.add(
                f"reason_confidence_{argument.relation}_{confidence_band}"
            )
            features.add(
                f"reason_distance_{argument.relation}_{distance_band}"
            )
            if argument.marker:
                features.add(
                    f"reason_marker_{argument.marker}_{argument.relation}_{child.upos.lower()}"
                )
        return features

    def _argument_semantic_features(
        self,
        tokens: Sequence[TransferToken],
        arguments: Sequence[ArgumentHypothesis],
    ) -> set[str]:
        """Compose grounded WordNet concepts with grammatical argument relations.

        Syntax remains a grammatical relation; semantic classes are added only
        when local context selects a lexical sense with sufficient evidence.
        """
        if self.graph is None or not arguments:
            return set()

        def selected_sense_id(token: TransferToken) -> str | None:
            pos = _WORDNET_POS.get(token.upos)
            if pos is None:
                return None
            synset_id = self._context_selected_synset(token, tokens)
            if synset_id is None:
                return None
            for sense in self.graph.senses_for(token.lemma, pos):
                if sense.synset_id == synset_id:
                    return sense.sense_id
            return None

        features: set[str] = set()
        for argument in arguments:
            predicate = tokens[argument.head_index]
            participant = tokens[argument.child_index]
            predicate_sense = selected_sense_id(predicate)
            participant_sense = selected_sense_id(participant)
            predicate_concepts = (
                self._hypernym_members(predicate_sense)[:4]
                if predicate_sense else ()
            )
            participant_concepts = (
                self._hypernym_members(participant_sense)[:4]
                if participant_sense else ()
            )
            for concept in predicate_concepts:
                features.add(
                    f"reason_predicate_concept_{argument.relation}_{concept}"
                )
            for concept in participant_concepts:
                features.add(
                    f"reason_argument_concept_{argument.relation}_{concept}"
                )
            for predicate_concept in predicate_concepts:
                for participant_concept in participant_concepts:
                    features.add(
                        "reason_semantic_frame_"
                        f"{predicate_concept}_{argument.relation}_{participant_concept}"
                    )
        return features

    def _participant_synset_lineage(self, synset_id: str) -> dict[str, int]:
        """Return a bounded noun-synset hypernym closure with shortest path depths."""
        cached = self._participant_lineage_cache.get(synset_id)
        if cached is not None:
            return cached

        # Role links often name a broad participant class (for example, person),
        # while a sentence uses a more specific noun (for example, mechanic).
        # Follow only upward hypernym edges and retain the shortest path so
        # generalization is measurable rather than silently treated as an exact link.
        max_hops = 3
        lineage = {synset_id: 0}
        queue = deque([(synset_id, 0)])
        if self.graph is not None:
            while queue:
                current, depth = queue.popleft()
                if depth >= max_hops:
                    continue
                for edge in self.graph.relations_for_synset(current, "hypernym"):
                    target_id = edge.target_id
                    if target_id not in self.graph.synsets or target_id in lineage:
                        continue
                    next_depth = depth + 1
                    lineage[target_id] = next_depth
                    queue.append((target_id, next_depth))

        if len(self._participant_lineage_cache) < 65536:
            self._participant_lineage_cache[synset_id] = lineage
        return lineage


    def _verb_synset_lineage(self, synset_id: str) -> dict[str, int]:
        """Return a bounded verb-hypernym closure for diagnostics only."""
        cached = self._verb_lineage_cache.get(synset_id)
        if cached is not None:
            return cached
        max_hops = 2
        lineage = {synset_id: 0}
        queue = deque([(synset_id, 0)])
        if self.graph is not None:
            while queue:
                current, depth = queue.popleft()
                if depth >= max_hops:
                    continue
                for edge in self.graph.relations_for_synset(current, "hypernym"):
                    target_id = edge.target_id
                    if target_id not in self.graph.synsets or target_id in lineage:
                        continue
                    next_depth = depth + 1
                    lineage[target_id] = next_depth
                    queue.append((target_id, next_depth))
        if len(self._verb_lineage_cache) < 65536:
            self._verb_lineage_cache[synset_id] = lineage
        return lineage


    def _role_relation_index(self) -> dict[str, dict[str, frozenset[str]]]:
        """Index OEWN sense- and synset-level participant-role relations with diagnostics."""
        if self._role_index_cache is not None:
            return self._role_index_cache

        if self.graph is None:
            self._role_index_diagnostics = {
                "graph_available": False,
                "relation_count": 0,
                "relation_type_counts": {},
                "recognized_role_relation_counts": {},
                "recognized_role_edges": 0,
                "usable_verb_participant_links": 0,
                "indexed_verb_synsets": 0,
                "indexed_participant_synsets": 0,
                "missing_endpoints": 0,
                "non_verb_noun_endpoints": 0,
                "source_target_level_counts": {},
            }
            self._role_index_cache = {}
            return self._role_index_cache

        aliases = {
            "agent": "agent",
            "patient": "patient",
            "undergoer": "patient",
            "instrument": "instrument",
            "by_means_of": "instrument",
            "result": "result",
            "location": "location",
            "destination": "destination",
            "direction": "destination",
            "target_direction": "destination",
            "source_direction": "source",
        }
        relation_types: Counter[str] = Counter()
        recognized_types: Counter[str] = Counter()
        level_pairs: Counter[str] = Counter()
        grouped: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
        recognized_edges = missing_endpoints = wrong_pos = 0

        for edge in self.graph.relations:
            raw = str(edge.relation).casefold()
            relation_types[raw] += 1
            relation = raw[len("involved_"):] if raw.startswith("involved_") else raw
            role = aliases.get(relation)
            if role is None:
                continue
            recognized_types[raw] += 1
            recognized_edges += 1
            source_level = edge.level
            target_level = edge.target_level or edge.level
            level_pairs[f"{source_level}->{target_level}"] += 1
            source = (
                self.graph.senses.get(edge.source_id)
                if source_level == "sense"
                else self.graph.synsets.get(edge.source_id)
            )
            target = (
                self.graph.senses.get(edge.target_id)
                if target_level == "sense"
                else self.graph.synsets.get(edge.target_id)
            )
            if source is None or target is None:
                missing_endpoints += 1
                continue

            source_pos = source.part_of_speech
            target_pos = target.part_of_speech
            if source_pos == "v" and target_pos == "n":
                verb, participant = source, target
            elif source_pos == "n" and target_pos == "v":
                verb, participant = target, source
            else:
                wrong_pos += 1
                continue

            verb_synset = getattr(verb, "synset_id", None)
            participant_synset = getattr(participant, "synset_id", None)
            if verb_synset and participant_synset:
                grouped[str(verb_synset)][role].add(str(participant_synset))

        self._role_index_cache = {
            verb: {role: frozenset(participants) for role, participants in roles.items()}
            for verb, roles in grouped.items()
        }
        participant_synsets = {
            participant
            for roles in self._role_index_cache.values()
            for participants in roles.values()
            for participant in participants
        }
        self._role_index_diagnostics = {
            "graph_available": True,
            "relation_count": len(self.graph.relations),
            "relation_type_counts": dict(sorted(relation_types.items())),
            "recognized_role_relation_counts": dict(sorted(recognized_types.items())),
            "recognized_role_edges": recognized_edges,
            "usable_verb_participant_links": sum(
                len(participants)
                for roles in self._role_index_cache.values()
                for participants in roles.values()
            ),
            "indexed_verb_synsets": len(self._role_index_cache),
            "indexed_participant_synsets": len(participant_synsets),
            "missing_endpoints": missing_endpoints,
            "non_verb_noun_endpoints": wrong_pos,
            "source_target_level_counts": dict(sorted(level_pairs.items())),
        }
        return self._role_index_cache

    def _context_selected_synset(
        self, token: TransferToken, tokens: Sequence[TransferToken]
    ) -> str | None:
        """Select a sense only when lexical context provides a strict distinction.

        Context includes normalized surface/lemma forms and synonym or direct
        hypernym vocabulary from monosemous neighboring terms. Polysemous context
        words are not expanded, preventing unresolved senses from contaminating
        another token's ranking.
        """
        if self.graph is None:
            return None
        pos = _WORDNET_POS.get(token.upos)
        senses = self.graph.senses_for(token.lemma, pos) if pos else ()
        if not senses and token.upos == "X":
            all_senses = self.graph.senses_for(token.lemma)
            pos_values = {sense.part_of_speech for sense in all_senses}
            if len(pos_values) == 1:
                senses = all_senses
        by_synset = {sense.synset_id: sense for sense in senses}
        if not by_synset:
            return None

        context: set[str] = set()
        for item in tokens:
            if item.index == token.index:
                continue
            for value in (item.lemma, item.surface):
                normalized = normalize_lemma(value)
                context.update(
                    term for term in normalized.split()
                    if term not in _STOP and len(term) > 1
                )

            other_pos = _WORDNET_POS.get(item.upos)
            other_senses = (
                self.graph.senses_for(item.lemma, other_pos)
                if other_pos else ()
            )
            other_synsets = {sense.synset_id for sense in other_senses}
            # Expand only a uniquely represented neighboring concept. This
            # supplies synonym-level evidence without choosing among ambiguity.
            if len(other_synsets) == 1:
                only_sense = other_senses[0]
                for synonym in self._synonyms(only_sense.sense_id):
                    context.update(
                        term for term in normalize_lemma(synonym).split()
                        if term not in _STOP and len(term) > 1
                    )
                context.update(self._hypernym_members(only_sense.sense_id))

        context.difference_update(normalize_lemma(token.lemma).split())
        ranked = sorted(
            (
                (len(context & self._gloss_terms(synset_id)), synset_id)
                for synset_id in by_synset
            ),
            key=lambda item: (-item[0], item[1]),
        )
        if len(ranked) == 1:
            return ranked[0][1]
        if ranked[0][0] >= 1 and ranked[0][0] > ranked[1][0]:
            return ranked[0][1]
        return None



    def _argument_role_features(
        self,
        tokens: Sequence[TransferToken],
        arguments: Sequence[ArgumentHypothesis],
    ) -> set[str]:
        """Match syntax-compatible roles and expose sense/path ambiguity."""
        if self.graph is None or not arguments:
            self._role_match_counts["arguments_without_graph_or_arguments"] += len(arguments)
            return set()

        role_index = self._role_relation_index()
        features: set[str] = set()
        for argument in arguments:
            self._role_match_counts["arguments_considered"] += 1
            verb = tokens[argument.head_index]
            participant = tokens[argument.child_index]
            verb_senses = self.graph.senses_for(verb.lemma, "v")
            noun_senses = self.graph.senses_for(participant.lemma, "n")
            if verb_senses:
                self._role_match_counts["arguments_with_verb_sense"] += 1
            else:
                self._role_match_counts["arguments_missing_verb_sense"] += 1
            if noun_senses:
                self._role_match_counts["arguments_with_participant_sense"] += 1
            else:
                self._role_match_counts["arguments_missing_participant_sense"] += 1
            if not verb_senses and not noun_senses:
                self._role_match_counts["arguments_missing_both_senses"] += 1
            if not verb_senses or not noun_senses:
                continue
            self._role_match_counts["arguments_with_both_sense_types"] += 1

            if argument.relation == "nsubj":
                allowed_roles = {"agent", "patient"}
            elif argument.relation == "obj":
                allowed_roles = {"patient", "result"}
            else:
                allowed_roles = {
                    "with": {"instrument"},
                    "by": {"agent", "instrument"},
                    "from": {"source"},
                    "to": {"destination"},
                    "into": {"destination"},
                    "onto": {"destination"},
                    "in": {"location"},
                    "at": {"location"},
                    "on": {"location"},
                    "under": {"location"},
                    "near": {"location"},
                }.get(normalize_lemma(argument.marker or ""), set())
            if not allowed_roles:
                self._role_match_counts["arguments_without_syntax_compatible_role"] += 1
                continue
            self._role_match_counts["arguments_with_syntax_compatible_role"] += 1

            # Measure direct and inherited role-link availability without
            # allowing ancestor links to change predictions.
            unique_verb_synsets = {sense.synset_id for sense in verb_senses}
            direct_compatible_link = False
            inherited_compatible_link = False
            for verb_synset in unique_verb_synsets:
                for candidate_synset, depth in self._verb_synset_lineage(verb_synset).items():
                    candidate_roles = role_index.get(candidate_synset, {})
                    has_role = any(
                        candidate_roles.get(role, frozenset())
                        for role in allowed_roles
                    )
                    if not has_role:
                        continue
                    if depth == 0:
                        direct_compatible_link = True
                    else:
                        inherited_compatible_link = True
            if direct_compatible_link:
                self._role_match_counts["arguments_with_compatible_verb_role_link"] += 1
            else:
                self._role_match_counts["arguments_without_compatible_verb_role_link"] += 1
            if inherited_compatible_link:
                self._role_match_counts["arguments_with_verb_hypernym_role_link"] += 1
                if not direct_compatible_link:
                    self._role_match_counts["arguments_with_only_verb_hypernym_role_link"] += 1

            # Keep the participant's separate lexical senses while expanding
            # each one through a bounded hypernym closure. This lets a specific
            # participant match a role linked to a broader semantic class.
            noun_lineages: dict[str, dict[str, int]] = {}
            for noun_sense in noun_senses:
                lineage = self._participant_synset_lineage(noun_sense.synset_id)
                current = noun_lineages.setdefault(noun_sense.synset_id, {})
                for synset_id, depth in lineage.items():
                    previous = current.get(synset_id)
                    if previous is None or depth < previous:
                        current[synset_id] = depth
            noun_candidates = {
                synset_id: min(
                    lineage[synset_id]
                    for lineage in noun_lineages.values()
                    if synset_id in lineage
                )
                for synset_id in {
                    candidate
                    for lineage in noun_lineages.values()
                    for candidate in lineage
                }
            }
            self._role_match_counts["participant_candidate_synsets"] += len(noun_candidates)

            selected_verb = self._context_selected_synset(verb, tokens)
            selected_noun = self._context_selected_synset(participant, tokens)
            if selected_verb is not None:
                self._role_match_counts["context_selected_verb_sense"] += 1
            if selected_noun is not None:
                self._role_match_counts["context_selected_participant_sense"] += 1
            selected_noun_lineage = (
                self._participant_synset_lineage(selected_noun)
                if selected_noun is not None else {}
            )

            matches: list[tuple[str, str, str, int]] = []
            unique_verb_synsets = {sense.synset_id for sense in verb_senses}
            for verb_synset in sorted(unique_verb_synsets):
                candidate_roles = role_index.get(verb_synset, {})
                if candidate_roles:
                    self._role_match_counts["verb_senses_with_role_links"] += 1
                for role in sorted(allowed_roles):
                    linked = candidate_roles.get(role, frozenset())
                    if not linked:
                        continue
                    for noun_synset, lineage in noun_lineages.items():
                        intersections = set(lineage) & linked
                        if not intersections:
                            continue
                        best_depth = min(lineage[item] for item in intersections)
                        matches.append((verb_synset, noun_synset, role, best_depth))
                        self._role_match_counts["role_synset_intersections"] += len(intersections)
                        self._role_match_counts[f"role_matches_depth_{best_depth}"] += 1

            if not matches:
                if direct_compatible_link:
                    self._role_match_counts[
                        "arguments_with_direct_role_link_no_participant_intersection"
                    ] += 1
                continue
            self._role_match_counts["arguments_with_participant_role_intersection"] += 1

            for verb_synset, noun_synset, role, best_depth in matches:
                features.add(f"role_candidate_{role}")
                features.add(f"role_pair_{role}_{verb.lemma}_{participant.lemma}")
                features.add(
                    f"reason_role_{role}_{argument.relation}_{participant.upos.lower()}"
                )
                features.add(f"reason_role_predicate_{verb.lemma}_{role}")
                features.add(f"reason_role_depth_{role}_{best_depth}")
                if best_depth == 0:
                    features.add(f"role_direct_{role}")
                else:
                    features.add(f"role_hypernym_generalized_{role}_{best_depth}")

                selected_pair = (
                    selected_verb == verb_synset
                    and selected_noun is not None
                    and selected_noun in noun_lineages.get(noun_synset, {})
                    and bool(set(selected_noun_lineage) & role_index.get(
                        verb_synset, {}
                    ).get(role, frozenset()))
                )
                if selected_pair:
                    self._role_match_counts["context_grounded_role_matches"] += 1
                    features.add(f"role_context_grounded_{role}")
                    features.add(
                        f"reason_role_context_grounded_{role}_{argument.relation}"
                    )

            # A role relation can resolve a polysemous verb/participant pair
            # when it leaves exactly one compatible pair. Keep this distinct
            # from gloss-context grounding so the evidence source is explicit.
            matched_pairs = {(verb_synset, noun_synset) for verb_synset, noun_synset, _, _ in matches}
            if len(matched_pairs) == 1:
                only_pair = next(iter(matched_pairs))
                matched_roles = {
                    role for verb_synset, noun_synset, role, _ in matches
                    if (verb_synset, noun_synset) == only_pair
                }
                if len(matched_roles) == 1:
                    role = next(iter(matched_roles))
                    self._role_match_counts["arguments_with_role_relation_disambiguation"] += 1
                    features.add("role_relation_disambiguated")
                    features.add(f"role_relation_disambiguated_{role}")
                    features.add(
                        f"reason_role_relation_disambiguated_{role}_{argument.relation}"
                    )
            elif not any(
                selected_verb == verb_synset
                and selected_noun is not None
                and selected_noun in noun_lineages.get(noun_synset, {})
                for verb_synset, noun_synset, _, _ in matches
            ):
                self._role_match_counts["arguments_with_ambiguous_role_matches"] += 1

            self._role_match_counts["arguments_with_role_match"] += 1

        self._role_match_counts["role_features_emitted"] += len(features)
        return features



    def analyze(
        self,
        text: str,
        *,
        expand_argument_candidates: bool = False,
        max_argument_candidates_per_relation: int | None = None,
        generate_indirect_object_candidates: bool = False,
        generate_adverbial_candidates: bool = False,
        generate_bare_xcomp_candidates: bool = False,
        require_clause_frame_support: bool = False,
    ) -> LinguisticTransferAnalysis:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        raw_tokens = list(_TOKEN_RE.finditer(text))
        tokens: list[TransferToken] = []
        for match in raw_tokens:
            surface = match.group(0)
            form = surface.casefold().replace("’", "'")
            index = len(tokens)
            if not _WORD_RE.fullmatch(form):
                upos = "PUNCT" if not any(char.isalnum() for char in form) else "X"
                tokens.append(TransferToken(
                    index, surface, form, upos, match.start(), match.end(),
                    "unspecified", 0.0, 0.0,
                ))
                continue
            candidates = self.morphology.candidates(form)
            predicted = self.morphology.predict(form)
            lemma = predicted.lemma if predicted is not None else form
            morphology = predicted.feature_family if predicted is not None else "unspecified"
            upos, pos_confidence = self._pos(form, lemma, morphology)
            lemma_confidence = predicted.confidence if predicted is not None else (
                1.0 if form in self.form_pos or form in self.lemma_pos else 0.0
            )
            # Preserve the surface form whenever morphology is ambiguous.
            if candidates and predicted is None:
                lemma = form
                morphology = "ambiguous"
            tokens.append(TransferToken(
                index, surface, lemma, upos, match.start(), match.end(),
                morphology, lemma_confidence, pos_confidence,
            ))

        arguments = self._arguments(
            tokens,
            expand_candidate_arguments=expand_argument_candidates,
            max_candidates_per_relation=max_argument_candidates_per_relation,
            generate_indirect_object_candidates=generate_indirect_object_candidates,
            generate_adverbial_candidates=generate_adverbial_candidates,
            generate_bare_xcomp_candidates=generate_bare_xcomp_candidates,
            require_clause_frame_support=require_clause_frame_support,
        )
        features: set[str] = set()
        word_tokens = [token for token in tokens if token.upos != "PUNCT"]
        for token in word_tokens:
            features.add(f"lemma_{token.lemma}")
            if token.upos != "X":
                features.add(f"upos_{token.upos.lower()}")
            if token.morphology not in {"unspecified", "ambiguous"}:
                features.add(f"morph_{token.morphology}")
        for left, right in zip(word_tokens, word_tokens[1:]):
            features.add(f"upos_pair_{left.upos.lower()}_{right.upos.lower()}")
        for argument in arguments:
            head = tokens[argument.head_index]
            child = tokens[argument.child_index]
            features.add(f"gram_{argument.relation}")
            features.add(f"arg_{argument.relation}_{head.lemma}_{child.lemma}")
        features.update(self._argument_reasoning_features(tokens, arguments))
        features.update(self._argument_semantic_features(tokens, arguments))
        semantic_features, grounded = self._semantic_features(tokens)
        features.update(semantic_features)
        features.update(self._argument_role_features(tokens, arguments))
        morphology_count = sum(
            token.morphology not in {"unspecified", "ambiguous"}
            for token in word_tokens
        )
        pos_count = sum(token.upos != "X" for token in word_tokens)
        denominator = len(word_tokens)
        return LinguisticTransferAnalysis(
            LINGUISTIC_TRANSFER_SCHEMA,
            text,
            tuple(tokens),
            arguments,
            tuple(sorted(features)),
            morphology_count / denominator if denominator else 0.0,
            pos_count / denominator if denominator else 0.0,
            grounded / denominator if denominator else 0.0,
        )

    def summary(self) -> dict:
        if self.graph is not None:
            self._role_relation_index()
        return {
            "schema": LINGUISTIC_TRANSFER_SCHEMA,
            "training_sentences": self.training_sentences,
            "training_tokens": self.training_tokens,
            "morphology": self.morphology.summary(),
            "pos_surface_forms": len(self.form_pos),
            "pos_lemmas": len(self.lemma_pos),
            "ud_dependency_patterns": len(self.edge_counts),
            "ud_dependency_observations": sum(self.edge_counts.values()),
            "learned_verb_frame_lemmas": len(self.verb_occurrences),
            "learned_verb_relation_observations": sum(self.verb_relation_counts.values()),
            "learned_verb_oblique_marker_observations": sum(self.verb_oblique_marker_counts.values()),
            "learned_verb_relation_child_pos_patterns": len(self.verb_relation_child_pos_counts),
            "root_pos_counts": dict(self.root_pos),
            "semantic_graph_release": self.graph.version if self.graph else None,
            "argument_parser": {
                "version": "clause-aware-v2",
                "clause_scoped_candidates": True,
                "coordination_argument_inheritance": True,
                "preposition_attachment_uses_verb_frame_evidence": True,
                "full_dependency_parser": False,
            },
            "semantic_role_index_diagnostics": self._role_index_diagnostics or {
                "graph_available": self.graph is not None,
                "index_built": False,
            },
            "semantic_role_matching_policy": {"participant_hypernym_max_hops": 3, "verb_hypernym_diagnostic_max_hops": 2, "verb_hypernym_role_matching_enabled": False, "role_context_expansion": "monosemous_neighbor_synonyms_and_hypernyms", "ambiguous_senses_preserved": True},
            "semantic_role_matching_diagnostics": dict(self._role_match_counts),
            "neural_parameters": 0,
            "full_dependency_parser": False,
        }

