"""Compositional morphology and context-sensitive meaning for WISE v1.9.

This module connects three evidence sources:
- UD-derived inflectional rules (surface form -> lemma),
- OEWN lexical/morphosemantic structure (senses, synonyms and derivation),
- SemCor-style contextual observations scored by the v1.9 Lenticular engine.

Morphology proposes meanings; it does not prove them. Contextual selection preserves
competing views and abstains when evidence is weak. Multiword expressions are looked
up as lexical units before any word-by-word composition is attempted.
"""
from __future__ import annotations

import re
from math import log
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, Sequence

from .lenticular_semantic_v19 import (
    EvidenceAtom,
    EvidenceProbe,
    InterpretationView,
    LenticularCase,
    LenticularDecision,
    LenticularEvidenceModel,
    LenticularSemanticEngine,
    ParticipantAnchor,
    ViewTrainingExample,
)
from .linguistic_analysis_v15 import MorphemeRuleLearner
from .word_sense_v16 import WordSenseExample, candidate_synset_ids
from .wordnet_semantics_v15 import WordNetLexicalGraph, normalize_lemma

COMPOSITIONAL_MEANING_SCHEMA = "WISE.CompositionalMeaning.v1"

_TOKEN = re.compile(r"[^\W_]+(?:['’][^\W_]+)?", re.UNICODE)
_STOP = frozenset(
    "a an the and or but if then of to in on at by for from with is are was were "
    "be been being do does did has have had can could would should will shall may "
    "might must this that these those it its they them their he she we you i me "
    "my your our as very more most all any each every some such than so too also "
    "there here".split()
)
_NEGATION = frozenset({"not", "no", "never", "without", "neither", "none", "n't"})

_RELATION_OPERATORS = {
    "agent": ("agent", "person or thing that performs the action"),
    "instrument": ("instrument", "tool or means used to perform the action"),
    "by_means_of": ("instrument", "means used to perform the action"),
    "undergoer": ("patient", "person or thing undergoing the action"),
    "result": ("result", "result produced by the action"),
    "location": ("location", "place associated with the action"),
    "destination": ("destination", "destination of the action"),
    "source": ("source", "source of the action"),
    "state": ("state", "state or condition associated with the base"),
    "property": ("property", "property associated with the base"),
    "event": ("event", "event or process associated with the base"),
    "manner": ("manner", "manner associated with the base"),
}

# These are productive English-language priors, not claims that every matching
# spelling is a morpheme. A candidate is emitted only when the remaining stem
# has lexical evidence in OEWN. Context must still validate the proposal.
_PREFIX_RULES = (
    ("inter", "between", "between or among", ("n", "v", "a"), ("n", "v", "a")),
    ("trans", "across", "across or through", ("n", "v", "a"), ("n", "v", "a")),
    ("anti", "opposition", "against or opposed to", ("n", "a"), ("n", "a")),
    ("multi", "plurality", "having many", ("n", "a"), ("n", "a")),
    ("under", "insufficient_degree", "below or not enough", ("n", "v", "a"), ("n", "v", "a")),
    ("over", "excess_degree", "too much or excessively", ("n", "v", "a"), ("n", "v", "a")),
    ("post", "after", "after or subsequent to", ("n", "v", "a"), ("n", "v", "a")),
    ("pre", "before", "before or in advance of", ("n", "v", "a"), ("n", "v", "a")),
    ("sub", "below", "under or subordinate to", ("n", "v", "a"), ("n", "v", "a")),
    ("non", "negation", "not or absence of", ("n", "a"), ("n", "a")),
    ("mis", "incorrect_action", "wrongly or badly", ("v", "n"), ("v", "n")),
    ("dis", "reversal_or_negation", "opposite, reversal or removal", ("v", "n", "a"), ("v", "n", "a")),
    ("un", "negation", "not or opposite of", ("a", "v"), ("a", "v")),
    ("re", "repetition", "again or back", ("v", "n"), ("v", "n")),
    ("co", "together", "jointly or together", ("n", "v", "a"), ("n", "v", "a")),
    ("bi", "two", "two or twice", ("n", "a"), ("n", "a")),
)

_SUFFIX_RULES = (
    ("ness", "state", "state or quality of being", ("a",), ("n",)),
    ("less", "absence", "without or lacking", ("n",), ("a",)),
    ("ful", "characterized_by", "full of or characterized by", ("n",), ("a",)),
    ("able", "capability", "capable of or able to be", ("v",), ("a",)),
    ("ible", "capability", "capable of or able to be", ("v",), ("a",)),
    ("er", "agent", "person or thing that performs the action", ("v",), ("n",)),
    ("or", "agent", "person or thing that performs the action", ("v",), ("n",)),
    ("ee", "undergoer", "person affected by the action", ("v",), ("n",)),
    ("ment", "event_or_result", "action, process or result of", ("v",), ("n",)),
    ("ation", "event_or_result", "action, process or result of", ("v",), ("n",)),
    ("ion", "event_or_result", "action, process or result of", ("v",), ("n",)),
    ("tion", "event_or_result", "action, process or result of", ("v",), ("n",)),
    ("sion", "event_or_result", "action, process or result of", ("v",), ("n",)),
    ("ly", "manner", "in a manner that is", ("a",), ("r",)),
    ("ize", "cause_or_become", "cause to become or make", ("n", "a"), ("v",)),
    ("ise", "cause_or_become", "cause to become or make", ("n", "a"), ("v",)),
    ("ish", "approximation", "somewhat or having qualities of", ("n", "a"), ("a",)),
    ("ist", "practitioner", "person associated with or practising", ("n",), ("n",)),
    ("ism", "system_or_doctrine", "system, practice or doctrine of", ("n", "a"), ("n",)),
    ("ship", "state_or_relation", "state, status or relationship of", ("n",), ("n",)),
    ("hood", "state_or_group", "state, condition or group associated with", ("n",), ("n",)),
)

_OPERATION_TEXT = {
    "repetition": "again: ",
    "negation": "not: ",
    "opposition": "against: ",
    "reversal_or_negation": "reverse or remove: ",
    "incorrect_action": "do incorrectly: ",
    "before": "before: ",
    "after": "after: ",
    "between": "between: ",
    "across": "across: ",
    "below": "below or subordinate to: ",
    "insufficient_degree": "not enough or below: ",
    "excess_degree": "excessively: ",
    "together": "jointly: ",
    "two": "two or twice: ",
    "plurality": "many: ",
    "agent": "agent that performs: ",
    "instrument": "instrument used for: ",
    "patient": "participant affected by: ",
    "result": "result of: ",
    "location": "place associated with: ",
    "destination": "destination of: ",
    "source": "source of: ",
    "state": "state or quality of: ",
    "property": "property of: ",
    "event": "event or process of: ",
    "manner": "in the manner of: ",
    "absence": "without: ",
    "characterized_by": "characterized by: ",
    "capability": "capable of: ",
    "event_or_result": "event, process or result of: ",
    "cause_or_become": "cause to become: ",
    "approximation": "somewhat like: ",
    "practitioner": "person practising or associated with: ",
    "system_or_doctrine": "system or doctrine of: ",
    "state_or_relation": "state or relation of: ",
    "state_or_group": "state or group of: ",
    "agent_or_instrument": "agent or instrument for: ",
    "undergoer": "participant affected by: ",
}

@dataclass(frozen=True)
class DerivationalRule:
    affix: str
    relation: str
    base_pos: str
    derived_pos: str
    support: int
    confidence: float
    source: str = "oewn_morphosemantic_relation"
    spelling_change: str = "direct"


class DerivationalAffixLearner:
    """Learn typed suffix relations from attested, whitelist-bounded boundaries."""

    _SUFFIXES = tuple(sorted({item[0] for item in _SUFFIX_RULES}, key=lambda value: (-len(value), value)))

    def __init__(
        self, *, min_support: int = 2, minimum_relation_frequency: float = 0.60
    ) -> None:
        if min_support < 1:
            raise ValueError("min_support must be positive")
        if not 0.0 < minimum_relation_frequency <= 1.0:
            raise ValueError("minimum_relation_frequency must be in (0, 1]")
        self.min_support = int(min_support)
        self.minimum_relation_frequency = float(minimum_relation_frequency)
        self._pairs: dict[tuple[str, str, str, str, str], set[tuple[str, str]]] = defaultdict(set)
        self._pair_totals: dict[tuple[str, str, str, str], set[tuple[str, str]]] = defaultdict(set)

    @classmethod
    def _suffix_pair_details(
        cls, left: str, right: str
    ) -> tuple[str, str, str, str] | None:
        a, b = normalize_lemma(left), normalize_lemma(right)
        if " " in a or " " in b or a == b:
            return None
        if len(a) < len(b):
            base, derived = a, b
        else:
            base, derived = b, a
        if len(base) < 3 or len(derived) <= len(base):
            return None
        for affix in cls._SUFFIXES:
            if not derived.endswith(affix):
                continue
            stem = derived[:-len(affix)]
            if stem == base:
                return base, derived, affix, "direct"
            if stem + "e" == base:
                return base, derived, affix, "silent_e_drop"
            if base.endswith("y") and stem == base[:-1] + "i":
                return base, derived, affix, "y_to_i"
            if (
                len(stem) >= 4 and stem[-1] == stem[-2]
                and stem[-1].isalpha() and stem[-1] not in "aeiou"
                and stem[:-1] == base
            ):
                return base, derived, affix, "consonant_doubling"
        return None

    @classmethod
    def _suffix_pair(cls, left: str, right: str) -> tuple[str, str, str] | None:
        details = cls._suffix_pair_details(left, right)
        return details[:3] if details is not None else None

    def fit(self, graph: WordNetLexicalGraph) -> "DerivationalAffixLearner":
        for source in graph.senses.values():
            for edge in graph.relations_for_sense(source.sense_id):
                target = graph.senses.get(edge.target_id) if edge.target_level == "sense" else None
                relation = edge.relation.casefold().replace("-", "_")
                if target is None or relation not in _RELATION_OPERATORS:
                    continue
                details = self._suffix_pair_details(source.lemma, target.lemma)
                if details is None:
                    continue
                base, derived, affix, spelling_change = details
                base_senses = graph.senses_for(base)
                derived_senses = graph.senses_for(derived)
                base_pos = next((item.part_of_speech for item in base_senses if item.lemma == base), None)
                derived_pos = next((item.part_of_speech for item in derived_senses if item.lemma == derived), None)
                if base_pos is None or derived_pos is None:
                    base_pos = source.part_of_speech if source.lemma == base else target.part_of_speech
                    derived_pos = target.part_of_speech if target.lemma == derived else source.part_of_speech
                pair = (base, derived)
                self._pairs[(affix, relation, base_pos, derived_pos, spelling_change)].add(pair)
                self._pair_totals[(affix, base_pos, derived_pos, spelling_change)].add(pair)
        return self

    @property
    def rules(self) -> tuple[DerivationalRule, ...]:
        output = []
        for (affix, relation, base_pos, derived_pos, spelling_change), pairs in self._pairs.items():
            support = len(pairs)
            total = len(self._pair_totals[(affix, base_pos, derived_pos, spelling_change)])
            if support < self.min_support or total < support:
                continue
            relation_frequency = (support + 1.0) / (total + 2.0)
            if relation_frequency < self.minimum_relation_frequency:
                continue
            output.append(DerivationalRule(
                affix=affix, relation=relation, base_pos=base_pos,
                derived_pos=derived_pos, support=support,
                confidence=relation_frequency, spelling_change=spelling_change,
            ))
        return tuple(sorted(
            output,
            key=lambda item: (
                -item.support, item.affix, item.relation,
                item.base_pos, item.derived_pos, item.spelling_change,
            ),
        ))

    def summary(self) -> dict:
        return {
            "observed_affix_relation_pairs": sum(len(value) for value in self._pairs.values()),
            "promoted_rules": len(self.rules),
            "minimum_distinct_lexical_pairs": self.min_support,
            "minimum_relation_frequency": self.minimum_relation_frequency,
            "confidence_semantics": "Beta(1,1)-smoothed relation frequency among attested lexical pairs; not a calibrated probability",
            "rules": [
                {
                    "affix": item.affix, "relation": item.relation,
                    "base_pos": item.base_pos, "derived_pos": item.derived_pos,
                    "spelling_change": item.spelling_change,
                    "support": item.support,
                    "confidence": round(item.confidence, 4),
                    "empirical_relation_frequency": round(item.confidence, 4),
                }
                for item in self.rules
            ],
        }


@dataclass(frozen=True)
class MeaningCandidate:
    view_id: str
    lemma: str
    part_of_speech: str
    gloss: str
    source: str
    synset_id: str | None
    sense_id: str | None = None
    morphology_confidence: float = 0.0
    morphemes: tuple[str, ...] = ()
    operation: str | None = None
    spelling_change: str = "direct"
    matched_context_terms: tuple[str, ...] = ()


@dataclass(frozen=True)
class MeaningAnalysis:
    schema: str
    expression: str
    normalized_expression: str
    inflectional_lemma: str | None
    inflectional_rule: str | None
    candidates: tuple[MeaningCandidate, ...]
    decision: LenticularDecision
    next_observation: str | None
    status: str
    minimum_posterior: float = 0.75
    minimum_margin: float = 0.20
    minimum_support_probability: float = 0.50
    threshold_source: str = "fixed_v19_default"

    def to_semantic_frame(
        self,
        *,
        source: str = "WISE-N v1.9 compositional meaning",
        surface: str | None = None,
        start: int | None = None,
        end: int | None = None,
    ):
        """Convert this analysis into shared, non-executable SemanticFrame evidence."""
        from .semantic_ir import SemanticFrame
        return SemanticFrame.from_compositional_meaning(
            self, source, surface=surface, start=start, end=end
        )

    def to_dict(self) -> dict:
        return {
            "schema": self.schema,
            "expression": self.expression,
            "normalized_expression": self.normalized_expression,
            "inflectional_lemma": self.inflectional_lemma,
            "inflectional_rule": self.inflectional_rule,
            "status": self.status,
            "selected_candidate_id": self.decision.selected_view_id,
            "next_observation": self.next_observation,
            "candidates": [
                {
                    "candidate_id": item.view_id,
                    "lemma": item.lemma,
                    "part_of_speech": item.part_of_speech,
                    "gloss": item.gloss,
                    "source": item.source,
                    "synset_id": item.synset_id,
                    "morphology_confidence": item.morphology_confidence,
                    "morphemes": list(item.morphemes),
                    "operation": item.operation,
                    "spelling_change": item.spelling_change,
                    "matched_context_terms": list(item.matched_context_terms),
                }
                for item in self.candidates
            ],
            "ranking": [
                {
                    "candidate_id": item.view_id,
                    "support_probability": item.support_probability,
                    "posterior_probability": item.posterior_probability,
                    "signature": item.signature_key,
                }
                for item in self.decision.ranked_views
            ],
        }


def _tokens(value: str) -> frozenset[str]:
    return frozenset(
        match.group(0).casefold().replace("’", "'")
        for match in _TOKEN.finditer(value)
        if match.group(0).casefold() not in _STOP
    )


def _candidate_terms(graph: WordNetLexicalGraph, synset_id: str, gloss: str, sense_id: str | None) -> frozenset[str]:
    cache = getattr(graph, "_wise_meaning_term_cache", None)
    if cache is None:
        cache = {}
        setattr(graph, "_wise_meaning_term_cache", cache)
    key = (sense_id or "", synset_id, gloss)
    cached = cache.get(key)
    if cached is not None:
        return cached
    terms = set(_tokens(gloss))
    if sense_id:
        for synonym in graph.synonyms_for_sense(sense_id):
            terms.update(_tokens(synonym))
        for parent, _depth in graph.related_synsets(sense_id, relation="hypernym", max_hops=1):
            for definition in parent.definitions:
                terms.update(_tokens(definition))
    result = frozenset(terms)
    if len(cache) < 65_536:
        cache[key] = result
    return result


def transferable_gloss_scores(
    graph: WordNetLexicalGraph,
    candidates: Sequence[MeaningCandidate],
    context_terms: frozenset[str],
) -> dict[str, float]:
    """Compute cross-lemma IDF-weighted gloss/context F1 scores, not probabilities."""
    if not candidates or not context_terms:
        return {item.view_id: 0.0 for item in candidates}
    target_terms = set().union(*(
        _tokens(item.lemma.replace("_", " ")) for item in candidates
    ))
    terms_by_view = {
        item.view_id: (
            _candidate_terms(graph, item.synset_id or "", item.gloss, item.sense_id)
            - target_terms
        )
        for item in candidates
    }
    document_frequency: dict[str, int] = defaultdict(int)
    for terms in terms_by_view.values():
        for term in terms:
            document_frequency[term] += 1
    candidate_count = max(1, len(terms_by_view))

    def weight(term: str) -> float:
        return 1.0 + log(
            (candidate_count + 1.0) / (document_frequency.get(term, 0) + 1.0)
        )

    context_mass = sum(weight(term) for term in context_terms)
    scores: dict[str, float] = {}
    for view_id, candidate_terms in terms_by_view.items():
        candidate_mass = sum(weight(term) for term in candidate_terms)
        overlap_mass = sum(weight(term) for term in candidate_terms & context_terms)
        if overlap_mass <= 0.0 or context_mass <= 0.0 or candidate_mass <= 0.0:
            scores[view_id] = 0.0
            continue
        precision = overlap_mass / candidate_mass
        recall = overlap_mass / context_mass
        scores[view_id] = (
            2.0 * precision * recall / (precision + recall)
            if precision + recall > 0.0 else 0.0
        )
    return scores



def _global_sense_gloss_idf(graph: WordNetLexicalGraph) -> tuple[int, dict[str, int]]:
    """Return graph-wide synset document frequencies for transferable semantic terms."""
    cached = getattr(graph, "_wise_global_sense_gloss_idf", None)
    if cached is not None:
        return cached
    frequencies: dict[str, int] = defaultdict(int)
    for synset_id, synset in graph.synsets.items():
        terms = set(_tokens(" ".join(synset.definitions + synset.examples)))
        for sense_id in graph._synset_senses.get(synset_id, ()):
            sense = graph.senses.get(sense_id)
            if sense is not None:
                terms.update(_tokens(sense.lemma.replace("_", " ")))
        for term in terms:
            frequencies[term] += 1
    result = (max(1, len(graph.synsets)), dict(frequencies))
    setattr(graph, "_wise_global_sense_gloss_idf", result)
    return result


def _context_anchor_weights(
    context_terms: frozenset[str],
    context_features: Sequence[str],
) -> tuple[dict[str, float], dict[str, str]]:
    """Build bounded lexical anchors from local terms and POS/role/wide features."""
    weights = {
        normalize_lemma(term): 1.0
        for term in context_terms
        if normalize_lemma(term) and normalize_lemma(term) not in _STOP
    }
    pos_by_term: dict[str, str] = {}
    role_prefixes = (
        ("syn:verb_subject:", 0.80),
        ("syn:verb_object:", 0.80),
        ("syn:verb_oblique:", 0.65),
        ("syn:prep_object:", 0.65),
        ("syn:subject_of_verb:", 0.70),
        ("syn:object_of_verb:", 0.70),
        ("syn:noun_compound_modifier:", 0.70),
        ("syn:adjective_noun:", 0.65),
        ("syn:adjective_predicate:", 0.55),
        ("syn:adverb_modifier:", 0.55),
        ("vrel:subj:", 0.80),
        ("vrel:obj:", 0.80),
        ("vrel:obl:", 0.65),
        ("vrel:agent:", 0.80),
    )
    for feature in context_features:
        value = str(feature)
        if value.startswith("p:"):
            parts = value.split(":", 2)
            if len(parts) == 3 and parts[1] in {"n", "v", "a", "r"}:
                term = normalize_lemma(parts[2])
                if term:
                    pos_by_term[term] = parts[1]
        elif value.startswith("wide:w:"):
            term = normalize_lemma(value.removeprefix("wide:w:"))
            if term and term not in _STOP:
                weights[term] = max(weights.get(term, 0.0), 0.45)
        else:
            for prefix, strength in role_prefixes:
                if not value.startswith(prefix):
                    continue
                term = normalize_lemma(value.removeprefix(prefix).rsplit(":", 1)[-1])
                if term and term not in _STOP:
                    weights[term] = max(weights.get(term, 0.0), strength)
                break
    return weights, pos_by_term


def _expanded_context_terms(
    graph: WordNetLexicalGraph,
    anchors: dict[str, float],
    pos_by_term: dict[str, str],
    excluded_terms: set[str],
) -> dict[str, float]:
    """Expand only monosemous context anchors; ambiguous context words stay literal."""
    cache = getattr(graph, "_wise_context_synset_expansion_cache", None)
    if cache is None:
        cache = {}
        setattr(graph, "_wise_context_synset_expansion_cache", cache)

    expanded: dict[str, float] = {}
    for term, anchor_weight in anchors.items():
        if term not in excluded_terms:
            expanded[term] = max(expanded.get(term, 0.0), anchor_weight)
        senses = graph.senses_for(term, pos_by_term.get(term))
        unique_synsets = {sense.synset_id: sense for sense in senses}
        if len(unique_synsets) != 1:
            continue
        sense = next(iter(unique_synsets.values()))
        expansion = cache.get(sense.synset_id)
        if expansion is None:
            synset = graph.synsets.get(sense.synset_id)
            if synset is None:
                continue
            terms: dict[str, float] = {}
            for synonym in graph.synonyms_for_sense(sense.sense_id):
                for token in _tokens(synonym.replace("_", " ")):
                    terms[token] = max(terms.get(token, 0.0), 0.65)
            for token in _tokens(" ".join(synset.definitions + synset.examples)):
                terms[token] = max(terms.get(token, 0.0), 0.45)
            for parent, _depth in graph.related_synsets(
                sense.sense_id, relation="hypernym", max_hops=1
            ):
                for token in _tokens(" ".join(parent.definitions + parent.examples)):
                    terms[token] = max(terms.get(token, 0.0), 0.25)
            expansion = tuple(sorted(
                terms.items(), key=lambda item: (-item[1], item[0])
            )[:48])
            if len(cache) < 65_536:
                cache[sense.synset_id] = expansion
        for token, relative_weight in expansion:
            if token in excluded_terms:
                continue
            expanded[token] = max(
                expanded.get(token, 0.0),
                anchor_weight * relative_weight,
            )
    return expanded


def transferable_context_scores(
    graph: WordNetLexicalGraph,
    candidates: Sequence[MeaningCandidate],
    context_terms: frozenset[str],
    context_features: Sequence[str] = (),
) -> dict[str, float]:
    """Rank senses with POS-aware, monosemous context expansion and global IDF.

    Scores are lexical compatibility signals, not probabilities. Ambiguous
    context anchors are never expanded; the caller's selection thresholds remain
    the only authority for accepting a meaning.
    """
    if not candidates or (not context_terms and not context_features):
        return {item.view_id: 0.0 for item in candidates}
    target_terms = set().union(*(
        _tokens(item.lemma.replace("_", " ")) for item in candidates
    ))
    anchors, pos_by_term = _context_anchor_weights(context_terms, context_features)
    context_profile = _expanded_context_terms(
        graph, anchors, pos_by_term, target_terms
    )
    if not context_profile:
        return {item.view_id: 0.0 for item in candidates}

    document_count, document_frequency = _global_sense_gloss_idf(graph)

    def idf(term: str) -> float:
        return 1.0 + log(
            (document_count + 1.0) / (document_frequency.get(term, 0) + 1.0)
        )

    context_mass = sum(
        idf(term) * min(1.0, weight)
        for term, weight in context_profile.items()
    )
    terms_by_view = {
        item.view_id: (
            _candidate_terms(graph, item.synset_id or "", item.gloss, item.sense_id)
            - target_terms
        )
        for item in candidates
    }
    scores: dict[str, float] = {}
    for view_id, candidate_terms in terms_by_view.items():
        candidate_mass = sum(idf(term) for term in candidate_terms)
        overlap_mass = sum(
            idf(term) * min(1.0, context_profile[term])
            for term in candidate_terms
            if term in context_profile
        )
        if overlap_mass <= 0.0 or context_mass <= 0.0 or candidate_mass <= 0.0:
            scores[view_id] = 0.0
            continue
        precision = overlap_mass / candidate_mass
        recall = overlap_mass / context_mass
        scores[view_id] = (
            2.0 * precision * recall / (precision + recall)
            if precision + recall > 0.0 else 0.0
        )
    return scores


def unique_transfer_winner(scores: dict[str, float]) -> str | None:
    """Return a uniquely best view only when positive contextual evidence exists."""
    if not scores:
        return None
    best = max(scores.values())
    if best <= 0.0:
        return None
    winners = [
        view_id for view_id, score in scores.items()
        if abs(score - best) <= 1e-12
    ]
    return winners[0] if len(winners) == 1 else None



def _weighted_candidate_semantic_terms(
    graph: WordNetLexicalGraph,
    sense_id: str | None,
    fallback_gloss: str,
) -> dict[str, float]:
    """Build weighted semantic terms, discounting relations to neighbouring synsets."""
    cache = getattr(graph, "_wise_weighted_candidate_term_cache", None)
    if cache is None:
        cache = {}
        setattr(graph, "_wise_weighted_candidate_term_cache", cache)
    key = (sense_id or "", fallback_gloss)
    cached = cache.get(key)
    if cached is not None:
        return dict(cached)

    terms: dict[str, float] = {}
    sense = graph.senses.get(sense_id) if sense_id else None
    synset = graph.synsets.get(sense.synset_id) if sense is not None else None
    if synset is None:
        for token in _tokens(fallback_gloss):
            terms[token] = 1.0
    else:
        for token in _tokens(" ".join(synset.definitions)):
            terms[token] = max(terms.get(token, 0.0), 1.0)
        for token in _tokens(" ".join(synset.examples)):
            terms[token] = max(terms.get(token, 0.0), 0.90)
        for synonym in graph.synonyms_for_sense(sense.sense_id):
            for token in _tokens(synonym.replace("_", " ")):
                terms[token] = max(terms.get(token, 0.0), 0.80)

        # Neighbouring concepts add recall, but must not dominate the
        # candidate's own definition or lexical synonyms.
        relation_weights = (
            ("hypernym", 0.20),
            ("instance_hypernym", 0.24),
            ("hyponym", 0.16),
            ("instance_hyponym", 0.16),
        )
        for relation, weight in relation_weights:
            for related, _depth in graph.related_synsets(
                sense.sense_id, relation=relation, max_hops=1
            ):
                for token in _tokens(" ".join(related.definitions + related.examples)):
                    terms[token] = max(terms.get(token, 0.0), weight)
                for entry_id in related.member_entry_ids:
                    entry = graph.entries.get(entry_id)
                    if entry is not None:
                        for token in _tokens(entry.lemma.replace("_", " ")):
                            terms[token] = max(terms.get(token, 0.0), weight)

    result = tuple(sorted(terms.items()))
    if len(cache) < 65_536:
        cache[key] = result
    return terms


def weighted_transferable_context_scores(
    graph: WordNetLexicalGraph,
    candidates: Sequence[MeaningCandidate],
    context_terms: frozenset[str],
    context_features: Sequence[str] = (),
) -> dict[str, float]:
    """Score direct candidate semantics above discounted related-synset evidence.

    This remains a ranking-only signal. Direct definitions, examples and
    synonyms are strongest; one-hop hypernym and hyponym evidence is discounted.
    """
    if not candidates or (not context_terms and not context_features):
        return {item.view_id: 0.0 for item in candidates}
    target_terms = set().union(*(
        _tokens(item.lemma.replace("_", " ")) for item in candidates
    ))
    anchors, pos_by_term = _context_anchor_weights(context_terms, context_features)
    context_profile = _expanded_context_terms(
        graph, anchors, pos_by_term, target_terms
    )
    if not context_profile:
        return {item.view_id: 0.0 for item in candidates}

    document_count, document_frequency = _global_sense_gloss_idf(graph)

    def idf(term: str) -> float:
        return 1.0 + log(
            (document_count + 1.0) / (document_frequency.get(term, 0) + 1.0)
        )

    context_mass = sum(
        idf(term) * min(1.0, weight)
        for term, weight in context_profile.items()
    )
    scores: dict[str, float] = {}
    for candidate in candidates:
        candidate_profile = _weighted_candidate_semantic_terms(
            graph, candidate.sense_id, candidate.gloss
        )
        for token in target_terms:
            candidate_profile.pop(token, None)
        candidate_mass = sum(
            idf(term) * weight for term, weight in candidate_profile.items()
        )
        overlap_mass = sum(
            idf(term) * min(weight, context_profile[term])
            for term, weight in candidate_profile.items()
            if term in context_profile
        )
        if overlap_mass <= 0.0 or context_mass <= 0.0 or candidate_mass <= 0.0:
            scores[candidate.view_id] = 0.0
            continue
        precision = overlap_mass / candidate_mass
        recall = overlap_mass / context_mass
        scores[candidate.view_id] = (
            2.0 * precision * recall / (precision + recall)
            if precision + recall > 0.0 else 0.0
        )
    return scores


def _transfer_feature_values(
    scores: dict[str, float], view_id: str
) -> tuple[str, str, str]:
    """Encode ranking evidence without treating a tie or zero score as a leader."""
    score = scores.get(view_id, 0.0)
    best = max(scores.values(), default=0.0)
    if score <= 0.0 or best <= 0.0:
        return "none", "no_match", "no_evidence"
    band = "weak" if score < 0.05 else "moderate" if score < 0.15 else "strong"
    other_best = max(
        (value for candidate_id, value in scores.items() if candidate_id != view_id),
        default=0.0,
    )
    gap = score - other_best
    if abs(score - best) <= 1e-12:
        tied_top = sum(abs(value - best) <= 1e-12 for value in scores.values()) > 1
        rank = "tied_top" if tied_top else "top"
    elif abs(score - other_best) <= 1e-12 and other_best > 0.0:
        rank = "tied_second"
    else:
        rank = "lower"
    margin = (
        "clear_leader" if gap >= 0.05
        else "narrow_leader" if gap > 1e-12
        else "tied" if abs(gap) <= 1e-12
        else "not_leader"
    )
    return band, rank, margin


def _wordnet_candidates(
    graph: WordNetLexicalGraph,
    expression: str,
    part_of_speech: str | None,
    context_terms: frozenset[str],
) -> list[MeaningCandidate]:
    senses = graph.senses_for(expression)
    allowed_pos = {"a", "s"} if part_of_speech == "a" else (
        {part_of_speech} if part_of_speech else None
    )
    by_synset: dict[str, object] = {}
    for sense in senses:
        if allowed_pos is not None and sense.part_of_speech not in allowed_pos:
            continue
        by_synset.setdefault(sense.synset_id, sense)
    candidates = []
    target_terms = _tokens(expression.replace("_", " "))
    for synset_id, sense in sorted(by_synset.items()):
        synset = graph.synsets.get(synset_id)
        if synset is None:
            continue
        gloss = " ".join(synset.definitions + synset.examples)
        terms = _candidate_terms(graph, synset_id, gloss, sense.sense_id) - target_terms
        overlap = tuple(sorted(terms & context_terms))
        candidates.append(MeaningCandidate(
            view_id=f"sense:{synset_id}",
            lemma=normalize_lemma(expression),
            part_of_speech=sense.part_of_speech,
            gloss=gloss,
            source="open_english_wordnet",
            synset_id=synset_id,
            sense_id=sense.sense_id,
            matched_context_terms=overlap,
        ))
    return candidates


def _suffix_base_candidates(
    expression: str, affix: str
) -> tuple[tuple[str, str], ...]:
    """Generate possible bases for one known suffix, preserving spelling changes."""
    if not affix or not expression.endswith(affix):
        return ()
    stem = expression[:-len(affix)]
    proposals = [
        (stem, "direct"),
        (stem + "e", "silent_e_drop"),
    ]
    if stem.endswith("i") and len(stem) > 1:
        proposals.append((stem[:-1] + "y", "y_to_i"))
    if (
        len(stem) >= 4 and stem[-1] == stem[-2]
        and stem[-1] not in "aeiou"
    ):
        proposals.append((stem[:-1], "consonant_doubling"))
    unique: dict[tuple[str, str], None] = {}
    for base, change in proposals:
        if len(base) >= 3:
            unique[(base, change)] = None
    return tuple(unique)


class CompositionalMeaningEngine:
    """Generate word/phrase meaning candidates and rank them with LSE v1.9."""

    def __init__(
        self,
        graph: WordNetLexicalGraph,
        *,
        inflectional_morphology: MorphemeRuleLearner | None = None,
        evidence_model: LenticularEvidenceModel | None = None,
        minimum_posterior: float = 0.75,
        minimum_margin: float = 0.20,
        max_candidates: int = 32,
        threshold_source: str = "fixed_v19_default",
    ) -> None:
        if max_candidates < 1:
            raise ValueError("max_candidates must be positive")
        self.graph = graph
        self.inflectional_morphology = inflectional_morphology
        self.derivational_morphology = DerivationalAffixLearner().fit(graph)
        self.evidence_model = evidence_model
        self.minimum_posterior = minimum_posterior
        self.minimum_margin = minimum_margin
        self.minimum_support_probability = 0.50
        self.threshold_source = str(threshold_source)
        if not self.threshold_source.strip():
            raise ValueError("threshold_source must be non-empty")
        self.max_candidates = max_candidates

    def _inflect(self, expression: str) -> tuple[str, str | None, str | None]:
        if self.inflectional_morphology is None or " " in expression or not expression.isalpha():
            return expression, None, None
        predicted = self.inflectional_morphology.predict(expression)
        if predicted is None or predicted.lemma == expression:
            return expression, None, None
        rule = (
            f"{predicted.surface_suffix}->{predicted.lemma_suffix}"
            if predicted.surface_suffix else "exact_annotated_lemma"
        )
        return predicted.lemma, predicted.feature_family, rule

    def _derivational_candidates(
        self,
        expression: str,
        part_of_speech: str | None,
        context_terms: frozenset[str],
    ) -> list[MeaningCandidate]:
        if " " in expression or not expression.isalpha():
            return []
        allowed_exact_pos = {"a", "s"} if part_of_speech == "a" else (
            {part_of_speech} if part_of_speech else None
        )
        if any(
            allowed_exact_pos is None or sense.part_of_speech in allowed_exact_pos
            for sense in self.graph.senses_for(expression)
        ):
            # A lexicalized known form wins over speculative re-segmentation.
            return []
        proposals: list[
            tuple[str, str, str, tuple[str, ...], tuple[str, ...], float, int, str, str]
        ] = []

        for affix, operation, _description, base_pos, derived_pos in _PREFIX_RULES:
            if not expression.startswith(affix):
                continue
            stem = expression[len(affix):]
            if len(stem) < 3:
                continue
            for pos in base_pos:
                if pos not in derived_pos:
                    continue
                if part_of_speech and part_of_speech not in derived_pos:
                    continue
                if self.graph.senses_for(stem, pos):
                    proposals.append((
                        stem, affix, operation, (pos,), (pos,), 0.62, 0,
                        "prefix_prior", "direct",
                    ))

        # Data-backed suffix rules take precedence over broad suffix priors.
        for affix, operation, _description, base_pos, derived_pos in _SUFFIX_RULES:
            for stem, spelling_change in _suffix_base_candidates(expression, affix):
                for pos in base_pos:
                    if part_of_speech and part_of_speech not in derived_pos and not (
                        part_of_speech == "a" and "s" in derived_pos
                    ):
                        continue
                    if not self.graph.senses_for(stem, pos):
                        continue
                    learned = tuple(
                        rule for rule in self.derivational_morphology.rules
                        if rule.affix == affix and rule.base_pos == pos
                        and rule.spelling_change == spelling_change
                        and (
                            not part_of_speech or rule.derived_pos == part_of_speech
                            or (part_of_speech == "a" and rule.derived_pos == "s")
                        )
                    )
                    if learned:
                        for rule in learned:
                            learned_operation = _RELATION_OPERATORS[rule.relation][0]
                            output_pos = "a" if rule.derived_pos == "s" else rule.derived_pos
                            proposals.append((
                                stem, affix, learned_operation, (pos,), (output_pos,),
                                rule.confidence, rule.support,
                                "oewn_morphosemantic_relation", spelling_change,
                            ))
                    else:
                        proposals.append((
                            stem, affix, operation, base_pos, derived_pos,
                            0.60, 0, "productive_suffix_prior", spelling_change,
                        ))

        results: dict[str, MeaningCandidate] = {}
        for (
            stem, affix, operation, _base_pos, derived_pos,
            confidence, support, source, spelling_change,
        ) in proposals:
            for base_pos in _base_pos:
                if part_of_speech and part_of_speech not in derived_pos:
                    continue
                for sense in self.graph.senses_for(stem, base_pos):
                    synset = self.graph.synsets.get(sense.synset_id)
                    if synset is None:
                        continue
                    base_gloss = " ".join(synset.definitions + synset.examples)
                    paraphrase = _OPERATION_TEXT.get(operation, "derived meaning of: ")
                    gloss = paraphrase + base_gloss
                    candidate_id = (
                        f"morph:{affix}:{operation}:{sense.synset_id}"
                        if spelling_change == "direct"
                        else f"morph:{affix}:{spelling_change}:{operation}:{sense.synset_id}"
                    )
                    terms = _candidate_terms(self.graph, sense.synset_id, gloss, sense.sense_id)
                    overlap = tuple(sorted(terms & context_terms))
                    results.setdefault(candidate_id, MeaningCandidate(
                        view_id=candidate_id,
                        lemma=normalize_lemma(expression),
                        part_of_speech=derived_pos[0],
                        gloss=gloss,
                        source=source,
                        synset_id=sense.synset_id,
                        sense_id=sense.sense_id,
                        morphology_confidence=confidence,
                        morphemes=(expression[:len(expression)-len(stem)], stem)
                        if expression.startswith(affix) else (stem, affix),
                        operation=operation,
                        spelling_change=spelling_change,
                        matched_context_terms=overlap,
                    ))
        return list(results.values())

    def _case(
        self,
        expression: str,
        candidates: Sequence[MeaningCandidate],
        context_terms: frozenset[str],
        context_features: Sequence[str],
        *,
        document_id: str,
        sentence_id: str,
        target_id: str,
    ) -> LenticularCase:
        case_id = f"{document_id}:{sentence_id}:{target_id}:{normalize_lemma(expression)}"
        predicate_id = f"meaning:{case_id}"
        left_id, right_id = f"target:{case_id}", f"context:{case_id}"
        participants = (
            ParticipantAnchor(left_id, expression, frozenset({"lexical_target"})),
            ParticipantAnchor(right_id, "context", frozenset({"context_evidence"})),
        )
        views = []
        transfer_scores = transferable_gloss_scores(
            self.graph, candidates, context_terms
        )
        context_transfer_scores = transferable_context_scores(
            self.graph, candidates, context_terms, context_features
        )
        for candidate in candidates:
            evidence = []
            def add(kind: str, value: str, source: str, confidence: float = 1.0) -> None:
                evidence.append(EvidenceAtom(kind, value, source, confidence, document_id))

            add("candidate_pos", candidate.part_of_speech, "oewn_lexical_entry", 0.95)
            add("candidate_source", candidate.source, "candidate_provenance", 0.8)
            terms = _candidate_terms(
                self.graph, candidate.synset_id or "", candidate.gloss, candidate.sense_id
            ) if candidate.synset_id else _tokens(candidate.gloss)
            for term in sorted(terms)[:32]:
                add("candidate_semantic_term", term, "oewn_gloss_or_synonym", 0.65)
            for term in candidate.matched_context_terms:
                add("semantic_overlap", term, "context_gloss_overlap", 1.0)
            for term in sorted(context_terms)[:32]:
                add("context_term", term, "observed_context", 0.35)
            for feature in sorted(set(context_features))[:48]:
                add("context_structure", feature, "ud_or_local_context", 0.5)
            transfer_band, transfer_rank, transfer_gap = _transfer_feature_values(
                transfer_scores, candidate.view_id
            )
            add("transfer_gloss_strength", transfer_band, "cross_lemma_gloss_context", 0.75)
            add("transfer_gloss_rank", transfer_rank, "cross_lemma_gloss_context", 0.75)
            add("transfer_gloss_margin", transfer_gap, "cross_lemma_gloss_context", 0.75)
            context_band, context_rank, context_gap = _transfer_feature_values(
                context_transfer_scores, candidate.view_id
            )
            add("transfer_context_strength", context_band, "cross_lemma_semantic_context", 0.75)
            add("transfer_context_rank", context_rank, "cross_lemma_semantic_context", 0.75)
            add("transfer_context_margin", context_gap, "cross_lemma_semantic_context", 0.75)
            if candidate.spelling_change != "direct":
                add("morph_spelling_change", candidate.spelling_change,
                    "whitelisted_derivational_boundary", 0.75)
            if candidate.operation:
                candidate_confidence = max(0.10, min(0.80, candidate.morphology_confidence))
                add("morph_operation", candidate.operation, "morphological_composition", candidate_confidence)
                for morpheme in candidate.morphemes:
                    add("morpheme", morpheme, "morphological_composition", candidate_confidence)
            views.append(InterpretationView(
                view_id=candidate.view_id,
                predicate_id=predicate_id,
                predicate_lemma=normalize_lemma(expression).replace(" ", "_"),
                participant_ids=(left_id, right_id),
                roles=("lexical_target", "candidate_meaning"),
                evidence=tuple(evidence),
            ))
        return LenticularCase(case_id, document_id, participants, tuple(views))

    @staticmethod
    def _probes(candidates: Sequence[MeaningCandidate]) -> tuple[EvidenceProbe, ...]:
        terms_by_view = {
            item.view_id: _tokens(item.gloss) | frozenset(item.matched_context_terms)
            for item in candidates
        }
        vocabulary = set().union(*terms_by_view.values()) if terms_by_view else set()
        probes = []
        for term in sorted(vocabulary):
            present = [view_id for view_id, terms in terms_by_view.items() if term in terms]
            absent = len(terms_by_view) - len(present)
            if not present or not absent:
                continue
            likelihoods = tuple(
                (view_id, 0.80 if term in terms else 0.20)
                for view_id, terms in sorted(terms_by_view.items())
            )
            probes.append(EvidenceProbe(f"context-term:{term}", likelihoods))
        return tuple(probes[:12])

    def analyse(
        self,
        expression: str,
        context: str = "",
        part_of_speech: str | None = None,
        *,
        context_features: Sequence[str] = (),
        document_id: str = "interactive",
        sentence_id: str = "sentence-0",
        target_id: str = "target-0",
    ) -> MeaningAnalysis:
        if not isinstance(expression, str) or not expression.strip():
            raise ValueError("expression must be non-empty text")
        if not isinstance(context, str):
            raise TypeError("context must be text")
        normalized = normalize_lemma(expression)
        inflected_lemma, morphology_family, morphology_rule = self._inflect(normalized)
        context_terms = _tokens(context) - _tokens(expression)
        candidates = _wordnet_candidates(
            self.graph, inflected_lemma, part_of_speech, context_terms
        )
        candidates.extend(self._derivational_candidates(
            inflected_lemma, part_of_speech, context_terms
        ))
        # Stable de-duplication and a hard candidate bound keep inference small.
        unique = {item.view_id: item for item in candidates}
        candidates = list(unique.values())[:self.max_candidates]
        if morphology_family:
            context_features = tuple(context_features) + (f"morph:inflection:{morphology_family}",)
        case = self._case(
            inflected_lemma,
            candidates,
            context_terms,
            context_features,
            document_id=document_id,
            sentence_id=sentence_id,
            target_id=target_id,
        )
        probes = self._probes(candidates)
        decision = LenticularSemanticEngine(
            self.evidence_model,
            minimum_posterior=self.minimum_posterior,
            minimum_margin=self.minimum_margin,
        ).evaluate(case, probes=probes)
        selected = decision.selected_view_id
        status = decision.status if candidates else "no_lexical_or_compositional_candidate"
        next_observation = (
            decision.next_probe.probe_id.removeprefix("context-term:")
            if decision.next_probe else None
        )
        return MeaningAnalysis(
            COMPOSITIONAL_MEANING_SCHEMA,
            expression,
            normalized,
            inflected_lemma if inflected_lemma != normalized else None,
            morphology_rule,
            tuple(candidates),
            decision,
            next_observation,
            status,
            self.minimum_posterior,
            self.minimum_margin,
            self.minimum_support_probability,
            self.threshold_source,
        )


def build_meaning_case(
    example: WordSenseExample,
    graph: WordNetLexicalGraph,
    *,
    engine: CompositionalMeaningEngine | None = None,
) -> LenticularCase | None:
    """Convert one annotated SemCor token into same-target competing sense views."""
    candidate_ids = candidate_synset_ids(graph, example.lemma, example.part_of_speech)
    if len(candidate_ids) < 2 or example.gold_synset_id not in candidate_ids:
        return None
    engine = engine or CompositionalMeaningEngine(graph)
    context_terms = frozenset(example.context_terms) - _tokens(example.lemma)
    candidates = _wordnet_candidates(
        graph, example.lemma, example.part_of_speech, context_terms
    )
    if len(candidates) < 2:
        return None
    return engine._case(
        example.lemma,
        candidates,
        context_terms,
        example.context_features,
        document_id=example.document_id,
        sentence_id=example.sentence_id,
        target_id=str(example.token_index),
    )


def build_meaning_training_examples(
    examples: Iterable[WordSenseExample],
    graph: WordNetLexicalGraph,
) -> tuple[tuple[ViewTrainingExample, ...], dict[str, int]]:
    """Create positive/negative candidate-view labels from gold SemCor senses."""
    output: list[ViewTrainingExample] = []
    stats = defaultdict(int)
    engine = CompositionalMeaningEngine(graph)
    for example in examples:
        stats["annotations_seen"] += 1
        case = build_meaning_case(example, graph, engine=engine)
        if case is None:
            stats["skipped_no_ambiguous_candidate_set"] += 1
            continue
        gold_view = f"sense:{example.gold_synset_id}"
        if gold_view not in {view.view_id for view in case.views}:
            stats["skipped_gold_not_candidate"] += 1
            continue
        for view in case.views:
            output.append(ViewTrainingExample(
                document_id=example.document_id,
                view=view,
                supported=view.view_id == gold_view,
            ))
        stats["ambiguous_examples_used"] += 1
        stats["candidate_views"] += len(case.views)
    stats["positive_view_examples"] = sum(item.supported for item in output)
    stats["negative_view_examples"] = sum(not item.supported for item in output)
    return tuple(output), dict(stats)


def fit_meaning_evidence_model(
    examples: Iterable[WordSenseExample],
    graph: WordNetLexicalGraph,
    *,
    forbidden_document_ids: Iterable[str] = (),
) -> tuple[LenticularEvidenceModel, dict[str, int]]:
    """Fit LSE from a lazy stream of candidate views rather than retaining them all."""
    stats = defaultdict(int)
    engine = CompositionalMeaningEngine(graph)

    def training_rows():
        for example in examples:
            stats["annotations_seen"] += 1
            case = build_meaning_case(example, graph, engine=engine)
            if case is None:
                stats["skipped_no_ambiguous_candidate_set"] += 1
                continue
            gold_view = f"sense:{example.gold_synset_id}"
            if gold_view not in {view.view_id for view in case.views}:
                stats["skipped_gold_not_candidate"] += 1
                continue
            stats["ambiguous_examples_used"] += 1
            stats["candidate_views"] += len(case.views)
            for view in case.views:
                supported = view.view_id == gold_view
                stats["positive_view_examples" if supported else "negative_view_examples"] += 1
                yield ViewTrainingExample(example.document_id, view, supported)

    model = LenticularEvidenceModel(alpha=1.0, min_documents_per_class=2)
    model.fit(training_rows(), forbidden_document_ids=forbidden_document_ids)
    stats["training_documents"] = len(model.training_documents)
    return model, dict(stats)


def _new_transfer_rank_stats() -> dict:
    def bucket() -> dict:
        return {"eligible": 0, "ranked": 0, "correct": 0, "no_evidence": 0, "tied": 0}
    return {"all": bucket(), "unseen": bucket()}


def _record_transfer_rank(
    stats: dict, scores: dict[str, float], gold_view: str, unseen: bool
) -> None:
    buckets = [stats["all"]]
    if unseen:
        buckets.append(stats["unseen"])
    best = max(scores.values(), default=0.0)
    if best <= 0.0:
        for bucket in buckets:
            bucket["eligible"] += 1
            bucket["no_evidence"] += 1
        return
    winners = [
        view_id for view_id, score in scores.items()
        if abs(score - best) <= 1e-12
    ]
    for bucket in buckets:
        bucket["eligible"] += 1
        if len(winners) != 1:
            bucket["tied"] += 1
        else:
            bucket["ranked"] += 1
            bucket["correct"] += int(winners[0] == gold_view)


def _transfer_rank_metrics(bucket: dict) -> dict:
    eligible = bucket["eligible"]
    ranked = bucket["ranked"]
    return {
        "eligible_examples": eligible,
        "ranked_examples": ranked,
        "ranking_coverage": ranked / eligible if eligible else 0.0,
        "ranked_top1_accuracy": bucket["correct"] / ranked if ranked else None,
        "abstained_no_evidence": bucket["no_evidence"],
        "abstained_tied": bucket["tied"],
    }


def _transfer_rank_report(stats: dict, score_semantics: str) -> dict:
    return {
        **_transfer_rank_metrics(stats["all"]),
        "unseen_lemma": _transfer_rank_metrics(stats["unseen"]),
        "score_semantics": score_semantics,
        "selection_authority": "none; ranking-only signal, not an accepted meaning",
    }


def evaluate_meaning_examples(
    examples: Sequence[WordSenseExample],
    graph: WordNetLexicalGraph,
    model: LenticularEvidenceModel,
    *,
    minimum_posterior: float = 0.75,
    minimum_margin: float = 0.20,
    training_lemma_pos: frozenset[tuple[str, str]] = frozenset(),
    threshold_grid: Sequence[tuple[float, float]] = (),
    threshold_source: str = "fixed_v19_default",
) -> dict:
    """Evaluate once and optionally report a development-only threshold sweep."""
    engine = CompositionalMeaningEngine(
        graph,
        evidence_model=model,
        minimum_posterior=minimum_posterior,
        minimum_margin=minimum_margin,
        threshold_source=threshold_source,
    )
    ranking_engine = LenticularSemanticEngine(model, minimum_posterior=0.01, minimum_margin=0.0)
    considered = candidate_covered = ambiguous = top1_correct = 0
    unseen_considered = unseen_candidate_covered = unseen_ambiguous = unseen_top1_correct = 0
    rows: list[tuple[float, float, float, bool, bool]] = []
    gloss_rank_stats = _new_transfer_rank_stats()
    context_rank_stats = _new_transfer_rank_stats()
    weighted_context_rank_stats = _new_transfer_rank_stats()
    for example in examples:
        considered += 1
        is_unseen = example.lemma_key not in training_lemma_pos
        unseen_considered += int(is_unseen)
        candidate_ids = candidate_synset_ids(graph, example.lemma, example.part_of_speech)
        if example.gold_synset_id not in candidate_ids:
            continue
        candidate_covered += 1
        unseen_candidate_covered += int(is_unseen)
        if len(candidate_ids) < 2:
            continue
        case = build_meaning_case(example, graph, engine=engine)
        if case is None:
            continue
        ambiguous += 1
        unseen_ambiguous += int(is_unseen)
        context_terms = frozenset(example.context_terms) - _tokens(example.lemma)
        transfer_candidates = _wordnet_candidates(
            graph, example.lemma, example.part_of_speech, context_terms
        )
        gold_view = f"sense:{example.gold_synset_id}"
        transfer_scores = transferable_gloss_scores(
            graph, transfer_candidates, context_terms
        )
        _record_transfer_rank(gloss_rank_stats, transfer_scores, gold_view, is_unseen)
        context_scores = transferable_context_scores(
            graph, transfer_candidates, context_terms, example.context_features
        )
        _record_transfer_rank(context_rank_stats, context_scores, gold_view, is_unseen)
        weighted_context_scores = weighted_transferable_context_scores(
            graph, transfer_candidates, context_terms, example.context_features
        )
        _record_transfer_rank(
            weighted_context_rank_stats, weighted_context_scores, gold_view, is_unseen
        )
        ranked = ranking_engine.evaluate(case)
        if not ranked.ranked_views:
            continue
        best = ranked.ranked_views[0]
        second = ranked.ranked_views[1].posterior_probability if len(ranked.ranked_views) > 1 else 0.0
        correct = best.view_id == f"sense:{example.gold_synset_id}"
        top1_correct += int(correct)
        unseen_top1_correct += int(correct and is_unseen)
        rows.append((
            best.support_probability,
            best.posterior_probability,
            best.posterior_probability - second,
            correct,
            is_unseen,
        ))

    def metrics_for(posterior_threshold: float, margin_threshold: float) -> dict:
        selected_rows = [
            row for row in rows
            if row[0] >= 0.5 and row[1] >= posterior_threshold and row[2] >= margin_threshold
        ]
        correct_count = sum(row[3] for row in selected_rows)
        unseen_rows = [row for row in rows if row[4]]
        unseen_selected_rows = [
            row for row in unseen_rows
            if row[0] >= 0.5 and row[1] >= posterior_threshold and row[2] >= margin_threshold
        ]
        unseen_correct_count = sum(row[3] for row in unseen_selected_rows)
        count = len(selected_rows)
        unseen_count = len(unseen_selected_rows)
        return {
            "minimum_posterior": posterior_threshold,
            "minimum_margin": margin_threshold,
            "selected_predictions": count,
            "selected_coverage": count / ambiguous if ambiguous else 0.0,
            "selective_precision": correct_count / count if count else None,
            "selective_recall": correct_count / ambiguous if ambiguous else 0.0,
            "false_selection_rate": (count - correct_count) / ambiguous if ambiguous else 0.0,
            "unseen_lemma": {
                "ambiguous_examples": unseen_ambiguous,
                "selected_predictions": unseen_count,
                "selected_coverage": unseen_count / unseen_ambiguous if unseen_ambiguous else 0.0,
                "selective_precision": unseen_correct_count / unseen_count if unseen_count else None,
                "selective_recall": unseen_correct_count / unseen_ambiguous if unseen_ambiguous else 0.0,
            },
        }

    primary = metrics_for(minimum_posterior, minimum_margin)
    sweep = [metrics_for(posterior, margin) for posterior, margin in threshold_grid]
    return {
        "annotated_examples": considered,
        "gold_candidate_coverage": candidate_covered / considered if considered else 0.0,
        "ambiguous_candidate_examples": ambiguous,
        "ranked_top1_accuracy": top1_correct / ambiguous if ambiguous else None,
        **primary,
        "threshold_sweep": sweep,
        "transferable_gloss_ranker": _transfer_rank_report(
            gloss_rank_stats,
            "candidate-local IDF-weighted gloss/context F1; ranking score, not a probability",
        ),
        "transferable_context_ranker": _transfer_rank_report(
            context_rank_stats,
            "global-WordNet-IDF weighted context/gloss compatibility with monosemous anchor expansion; ranking score, not a probability",
        ),
        "weighted_transferable_context_ranker": _transfer_rank_report(
            weighted_context_rank_stats,
            "direct definitions/examples/synonyms with discounted one-hop hypernym/hyponym evidence and global WordNet IDF; ranking score, not a probability",
        ),
        "unseen_lemma": {
            "annotated_examples": unseen_considered,
            "gold_candidate_coverage": unseen_candidate_covered / unseen_considered if unseen_considered else 0.0,
            "ambiguous_examples": unseen_ambiguous,
            "ranked_top1_accuracy": unseen_top1_correct / unseen_ambiguous if unseen_ambiguous else None,
            **primary["unseen_lemma"],
        },
    }
