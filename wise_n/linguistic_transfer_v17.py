"""Lightweight linguistic transfer for unfamiliar English domains.

The analyzer combines evidence from a word-visible UD treebank, conservative
inflection rules, bounded argument hypotheses, and contextual Open English
WordNet links. It is not a full dependency parser and never invents etymology.
"""
from __future__ import annotations

import re
from hashlib import sha256
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import log
from typing import Iterable, Sequence

from .linguistic_analysis_v15 import ConlluSentence, MorphemeRuleLearner
from .wordnet_semantics_v15 import WordNetLexicalGraph, normalize_lemma

LINGUISTIC_TRANSFER_SCHEMA = "WISE.LinguisticTransfer.v1"
_TOKEN_RE = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?|[0-9]+|[^\w\s]", re.UNICODE)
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
        self._participant_lineage_cache: dict[str, dict[str, int]] = {}
        # Predicate-specific valency learned only from explicit UD dependencies.
        self.verb_occurrences: Counter[str] = Counter()
        self.verb_relation_counts: Counter[tuple[str, str]] = Counter()
        self.verb_oblique_marker_counts: Counter[tuple[str, str]] = Counter()

    def fit(self, sentences: Sequence[ConlluSentence]) -> "EnglishLinguisticTransfer":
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
                    if relation not in {"nsubj", "obj", "obl"}:
                        continue
                    self.verb_relation_counts[(verb_lemma, relation)] += 1
                    if relation == "obl":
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

    def _arguments(
        self, tokens: Sequence[TransferToken]
    ) -> tuple[ArgumentHypothesis, ...]:
        """Infer bounded predicate arguments using UD-learned frames and PP attachment.

        Word order proposes candidates; observed predicate valency and
        predicate–adposition evidence adjust confidence. A PP following an
        object is not attached to the verb merely because it is nearby.
        """
        arguments: dict[tuple[int, int, str], ArgumentHypothesis] = {}
        nominal = {"NOUN", "PROPN", "PRON"}
        for verb in tokens:
            if verb.upos != "VERB":
                continue

            subject = None
            for candidate in reversed(tokens[max(0, verb.index - 8):verb.index]):
                if candidate.upos in {"PUNCT", "CCONJ", "SCONJ", "VERB"}:
                    break
                if candidate.upos == "ADP":
                    break
                if candidate.upos in nominal:
                    subject = candidate
                    break
            if subject is not None:
                confidence, source = self._edge_confidence(
                    verb.upos, subject.upos, "nsubj", "left", 0.38
                )
                adjustment = self._verb_frame_adjustment(verb.lemma, "nsubj")
                confidence = min(0.95, confidence + adjustment)
                if adjustment:
                    source = "ud_verb_frame_plus_order"
                if confidence >= 0.42:
                    arguments[(verb.index, subject.index, "nsubj")] = ArgumentHypothesis(
                        verb.index, subject.index, "nsubj", confidence, source
                    )

            obj = None
            for candidate in tokens[verb.index + 1:verb.index + 8]:
                if candidate.upos in {"PUNCT", "CCONJ", "SCONJ", "VERB", "ADP"}:
                    break
                if candidate.upos in nominal:
                    obj = candidate
                    break
            if obj is not None:
                confidence, source = self._edge_confidence(
                    verb.upos, obj.upos, "obj", "right", 0.35
                )
                adjustment = self._verb_frame_adjustment(verb.lemma, "obj")
                confidence = min(0.95, confidence + adjustment)
                if adjustment:
                    source = "ud_verb_frame_plus_order"
                if confidence >= 0.42:
                    arguments[(verb.index, obj.index, "obj")] = ArgumentHypothesis(
                        verb.index, obj.index, "obj", confidence, source
                    )

            for prep in tokens[verb.index + 1:verb.index + 10]:
                if prep.upos in {"PUNCT", "CCONJ", "SCONJ", "VERB"}:
                    break
                if prep.upos != "ADP":
                    continue
                target = None
                for candidate in tokens[prep.index + 1:prep.index + 5]:
                    if candidate.upos in {"PUNCT", "CCONJ", "SCONJ", "ADP", "VERB"}:
                        break
                    if candidate.upos in nominal:
                        target = candidate
                        break
                if target is None:
                    continue

                verb_lemma = normalize_lemma(verb.lemma)
                marker_support = self.verb_oblique_marker_counts.get(
                    (verb_lemma, normalize_lemma(prep.lemma)), 0
                )
                confidence, source = self._edge_confidence(
                    verb.upos, target.upos, "obl", "right", 0.28
                )
                adjustment = self._verb_frame_adjustment(verb.lemma, "obl")
                if marker_support >= 2:
                    adjustment += min(0.08, 0.02 + log(1.0 + marker_support) / 60.0)
                confidence = min(0.95, confidence + adjustment)
                if adjustment:
                    source = "ud_verb_frame_plus_order"
                if confidence >= 0.42:
                    arguments[(verb.index, target.index, "obl")] = ArgumentHypothesis(
                        verb.index, target.index, "obl", confidence, source, prep.lemma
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
        """Return the direct noun synset and its one-hop hypernyms with depth."""
        cached = self._participant_lineage_cache.get(synset_id)
        if cached is not None:
            return cached
        lineage = {synset_id: 0}
        if self.graph is not None:
            for edge in self.graph.relations_for_synset(synset_id, "hypernym"):
                if edge.target_id in self.graph.synsets:
                    lineage.setdefault(edge.target_id, 1)
        if len(self._participant_lineage_cache) < 65536:
            self._participant_lineage_cache[synset_id] = lineage
        return lineage

    def _role_relation_index(self) -> dict[str, dict[str, frozenset[str]]]:
        """Index explicit OEWN verb-participant links without conflating syntax and roles."""
        if self._role_index_cache is not None:
            return self._role_index_cache
        if self.graph is None:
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
        grouped: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
        for edge in self.graph.relations:
            raw = str(edge.relation).casefold()
            relation = raw[len("involved_"):] if raw.startswith("involved_") else raw
            role = aliases.get(relation)
            if role is None:
                continue
            source_level = edge.level
            target_level = edge.target_level or edge.level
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
                continue
            source_pos = source.part_of_speech
            target_pos = target.part_of_speech
            if source_pos == "v" and target_pos == "n":
                verb, participant = source, target
            elif source_pos == "n" and target_pos == "v":
                verb, participant = target, source
            else:
                continue
            verb_synset = getattr(verb, "synset_id", None)
            participant_synset = getattr(participant, "synset_id", None)
            if verb_synset and participant_synset:
                grouped[str(verb_synset)][role].add(str(participant_synset))
        self._role_index_cache = {
            verb: {role: frozenset(participants) for role, participants in roles.items()}
            for verb, roles in grouped.items()
        }
        return self._role_index_cache

    def _context_selected_synset(
        self, token: TransferToken, tokens: Sequence[TransferToken]
    ) -> str | None:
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
        context = {
            item.lemma for item in tokens
            if item.index != token.index and item.lemma not in _STOP
        }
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
        """Emit relation-backed role candidates, never assert a semantic role from syntax alone."""
        if self.graph is None or not arguments:
            return set()
        role_index = self._role_relation_index()
        features: set[str] = set()
        for argument in arguments:
            verb = tokens[argument.head_index]
            participant = tokens[argument.child_index]
            verb_senses = self.graph.senses_for(verb.lemma, "v")
            noun_senses = self.graph.senses_for(participant.lemma, "n")
            if not verb_senses or not noun_senses:
                continue
            noun_candidates: dict[str, int] = {}
            for noun_sense in noun_senses:
                for synset_id, depth in self._participant_synset_lineage(
                    noun_sense.synset_id
                ).items():
                    current_depth = noun_candidates.get(synset_id)
                    if current_depth is None or depth < current_depth:
                        noun_candidates[synset_id] = depth
            selected_verb = self._context_selected_synset(verb, tokens)
            selected_noun = self._context_selected_synset(participant, tokens)
            selected_noun_lineage = (
                self._participant_synset_lineage(selected_noun)
                if selected_noun is not None else {}
            )

            allowed_roles: set[str]
            if argument.relation == "nsubj":
                # A grammatical subject can be an agent or an affected participant.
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
                }.get(argument.marker or "", set())
            if not allowed_roles:
                continue

            for verb_sense in verb_senses:
                candidate_roles = role_index.get(verb_sense.synset_id, {})
                for role in sorted(allowed_roles):
                    linked = set(noun_candidates) & candidate_roles.get(role, frozenset())
                    if not linked:
                        continue
                    best_depth = min(noun_candidates[synset_id] for synset_id in linked)
                    features.add(f"role_candidate_{role}")
                    features.add(f"role_pair_{role}_{verb.lemma}_{participant.lemma}")
                    features.add(
                        f"reason_role_{role}_{argument.relation}_{participant.upos.lower()}"
                    )
                    features.add(f"reason_role_predicate_{verb.lemma}_{role}")
                    features.add(f"reason_role_depth_{role}_{best_depth}")
                    if (
                        selected_verb == verb_sense.synset_id
                        and bool(set(selected_noun_lineage) & linked)
                    ):
                        features.add(f"role_context_grounded_{role}")
                        features.add(
                            f"reason_role_context_grounded_{role}_{argument.relation}"
                        )
        return features


    def analyze(self, text: str) -> LinguisticTransferAnalysis:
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

        arguments = self._arguments(tokens)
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
            "root_pos_counts": dict(self.root_pos),
            "semantic_graph_release": self.graph.version if self.graph else None,
            "neural_parameters": 0,
            "full_dependency_parser": False,
        }
