"""Non-neural contextual word-sense selection for WISE-N v1.6.

This module keeps candidate senses, ranked predictions and accepted selections
separate. It never turns a sense prediction into executable TaskIR.
"""
from __future__ import annotations

import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from hashlib import sha256
from math import ceil, exp, log
from time import perf_counter
from typing import Any, Iterable

from .wordnet_semantics_v15 import WordNetLexicalGraph, normalize_lemma

SEMANTIC_WSD_SCHEMA = "WISE.WordSensePrediction.v1"
SEM_COR_SOURCE = "https://github.com/globalwordnet/semcor"
SEM_COR_COMMIT = "8512d600358e22e383a777d22872b42f4487bcaf"

_PENN_POS = {"N": "n", "V": "v", "J": "a", "R": "r"}
_POS_ALLOWED = {
    "n": frozenset({"n"}),
    "v": frozenset({"v"}),
    "a": frozenset({"a", "s"}),
    "r": frozenset({"r"}),
}
_STOP = frozenset(
    "a an the and or but if then of to in on at by for from with without "
    "is are was were be been being do does did has have had can could would "
    "should will shall may might must this that these those it its they them "
    "their he she we you i me my your our as not very more most all any each "
    "every some such than so too also".split()
)


def penn_to_wordnet_pos(tag: str) -> str | None:
    """Map a Penn Treebank tag to an OEWN POS; unsupported tags abstain."""
    if not isinstance(tag, str) or not tag:
        return None
    return _PENN_POS.get(tag[0].upper())


def _penn_class(tag: str) -> str:
    """Coarsen Penn tags for transparent shallow syntactic-frame templates."""
    if tag.startswith(("NN", "PRP", "WP")):
        return "N"
    if tag.startswith("VB"):
        return "V"
    if tag.startswith("JJ"):
        return "ADJ"
    if tag.startswith("RB"):
        return "ADV"
    if tag in {"IN", "TO"}:
        return "PREP"
    if tag.startswith("DT"):
        return "DET"
    if tag.startswith("MD"):
        return "AUX"
    if tag == "RP":
        return "PART"
    if tag == "CC":
        return "CONJ"
    if tag in {".", ",", ":", ";", "!", "?"}:
        return "PUNCT"
    return "OTHER"



def _verb_frame_features(
    lemmas: list[str],
    pos_tags: list[str],
    target_index: int,
) -> tuple[str, ...]:
    """Extract bounded POS-sequence argument/voice hypotheses for a verb.

    This is deliberately not a dependency parser. The left scan skips nominal
    complements of prepositions before choosing a likely subject head, reducing
    common PP-attachment errors such as treating "bank" as the subject in
    "the manager of the bank approved ...".
    """
    target_tag = pos_tags[target_index].upper()
    features: list[str] = []
    auxiliary_lemmas = {"be", "have", "do", "get", "will", "shall", "can", "could",
                        "would", "should", "may", "might", "must"}

    def left_nominal_head(maximum: int = 9) -> str | None:
        candidate: str | None = None
        for distance in range(1, maximum + 1):
            index = target_index - distance
            if index < 0:
                break
            category = _penn_class(pos_tags[index])
            lemma = normalize_lemma(str(lemmas[index]))
            if category in {"PUNCT", "CONJ"}:
                return candidate
            if category == "PREP":
                # Any noun to the right of this preposition is its complement,
                # not the head of the subject NP.
                candidate = None
                continue
            if category == "V":
                if lemma in auxiliary_lemmas:
                    continue
                return candidate
            if category == "N" and lemma and any(char.isalpha() for char in lemma):
                if candidate is not None:
                    return candidate
                candidate = lemma
        return candidate

    def right_direct_object(maximum: int = 6) -> str | None:
        for distance in range(1, maximum + 1):
            index = target_index + distance
            if index >= len(lemmas):
                break
            category = _penn_class(pos_tags[index])
            lemma = normalize_lemma(str(lemmas[index]))
            if category in {"PUNCT", "CONJ", "PREP", "V"}:
                break
            if category == "N" and lemma and any(char.isalpha() for char in lemma):
                return lemma
        return None

    subject = left_nominal_head()
    auxiliaries: list[str] = []
    for distance in range(1, 6):
        index = target_index - distance
        if index < 0:
            break
        category = _penn_class(pos_tags[index])
        lemma = normalize_lemma(str(lemmas[index]))
        if category in {"PUNCT", "CONJ", "PREP"}:
            break
        if category in {"AUX", "ADV", "DET", "ADJ", "OTHER"}:
            if category == "AUX" and lemma:
                auxiliaries.append(lemma)
            continue
        if category == "V" and lemma in auxiliary_lemmas:
            auxiliaries.append(lemma)
            continue
        if category in {"V", "N"}:
            break

    passive = target_tag == "VBN" and any(
        auxiliary in {"be", "get"} for auxiliary in auxiliaries
    )
    direct_object = None if passive else right_direct_object()
    if subject:
        features.append(f"syn:verb_subject:{subject}")
        features.append(f"vrel:{'patient' if passive else 'subj'}:{subject}")
    if direct_object:
        features.append(f"syn:verb_object:{direct_object}")
        features.append(f"vrel:obj:{direct_object}")

    # Collect a bounded number of prepositional complements/adjuncts. They are
    # grammatical-role hypotheses; semantic role mapping is handled separately.
    scan_index = target_index + 1
    scan_limit = min(len(lemmas), target_index + 10)
    obliques_emitted = 0
    while scan_index < scan_limit and obliques_emitted < 3:
        prep_category = _penn_class(pos_tags[scan_index])
        if prep_category in {"PUNCT", "CONJ", "V"}:
            break
        if prep_category != "PREP":
            scan_index += 1
            continue
        prep_index = scan_index
        prep = normalize_lemma(str(lemmas[prep_index]))
        object_lemma = None
        object_index = None
        for offset in range(1, 5):
            candidate_index = prep_index + offset
            if candidate_index >= scan_limit:
                break
            category = _penn_class(pos_tags[candidate_index])
            if category in {"PUNCT", "CONJ", "PREP", "V"}:
                break
            if category == "N":
                object_lemma = normalize_lemma(str(lemmas[candidate_index]))
                object_index = candidate_index
                break
        if object_lemma:
            features.append(f"syn:verb_oblique:{prep}:{object_lemma}")
            features.append(f"vrel:obl:{prep}:{object_lemma}")
            if passive and prep == "by":
                features.append(f"vrel:agent:{object_lemma}")
            obliques_emitted += 1
            scan_index = (object_index or prep_index) + 1
        else:
            scan_index = prep_index + 1

    features.append("vrel:voice:passive" if passive else "vrel:voice:active_or_unknown")
    form = (
        "past" if target_tag == "VBD"
        else "present_3sg" if target_tag == "VBZ"
        else "present" if target_tag == "VBP"
        else "gerund" if target_tag == "VBG"
        else "participle" if target_tag == "VBN"
        else "base"
    )
    features.append(f"vrel:form:{form}")
    if "have" in auxiliaries:
        features.append("vrel:aspect:perfect")
    if "be" in auxiliaries and target_tag == "VBG":
        features.append("vrel:aspect:progressive")

    for distance in range(1, 5):
        found_negative = False
        for index in (target_index - distance, target_index + distance):
            if 0 <= index < len(lemmas):
                marker = normalize_lemma(str(lemmas[index]))
                if marker in {"not", "never", "n't"}:
                    features.append("vrel:polarity:negative")
                    found_negative = True
                    break
        if found_negative:
            break

    for index in range(max(0, target_index - 5), target_index):
        if _penn_class(pos_tags[index]) == "AUX":
            modal = normalize_lemma(str(lemmas[index]))
            if modal:
                features.append(f"vrel:modal:{modal}")
                break

    for index in range(target_index + 1, min(len(lemmas), target_index + 3)):
        if _penn_class(pos_tags[index]) == "PART":
            particle = normalize_lemma(str(lemmas[index]))
            if particle:
                features.append(f"vrel:particle:{particle}")
                break
    return tuple(features)


def _syntactic_frame_features(
    lemmas: list[str],
    pos_tags: list[str],
    target_index: int,
) -> tuple[str, ...]:
    """Emit transparent POS-derived relation hypotheses, not parser output."""
    target_pos = penn_to_wordnet_pos(pos_tags[target_index]) or "x"
    previous = _penn_class(pos_tags[target_index - 1]) if target_index > 0 else "BOS"
    following = (
        _penn_class(pos_tags[target_index + 1])
        if target_index + 1 < len(pos_tags) else "EOS"
    )
    features = [f"syn:frame:{target_pos}:{previous}:{following}"]

    def nearest(direction: int, accepted: set[str], maximum: int = 3):
        for distance in range(1, maximum + 1):
            index = target_index + direction * distance
            if index < 0 or index >= len(lemmas):
                break
            category = _penn_class(pos_tags[index])
            if category in {"PUNCT", "CONJ"}:
                break
            if category in accepted:
                lemma = normalize_lemma(str(lemmas[index]))
                if lemma and lemma not in _STOP:
                    return lemma, category
        return None

    if target_pos == "n":
        left_prep = nearest(-1, {"PREP"}, maximum=2)
        if left_prep:
            features.append(f"syn:prep_object:{left_prep[0]}")
        right_verb = nearest(1, {"V"}, maximum=3)
        if right_verb:
            features.append(f"syn:subject_of_verb:{right_verb[0]}")
        left_verb = nearest(-1, {"V"}, maximum=3)
        if left_verb:
            features.append(f"syn:object_of_verb:{left_verb[0]}")
        right_noun = nearest(1, {"N"}, maximum=2)
        if right_noun:
            features.append(f"syn:noun_compound_modifier:{right_noun[0]}")
    elif target_pos == "v":
        features.extend(_verb_frame_features(lemmas, pos_tags, target_index))
    elif target_pos == "a":
        modified_noun = nearest(1, {"N"}, maximum=2) or nearest(-1, {"N"}, maximum=2)
        if modified_noun:
            features.append(f"syn:adjective_noun:{modified_noun[0]}")
        left_copula = nearest(-1, {"V"}, maximum=2)
        if left_copula and left_copula[0] in {"be", "become", "seem", "feel", "look"}:
            features.append(f"syn:adjective_predicate:{left_copula[0]}")
    elif target_pos == "r":
        modified = nearest(1, {"V", "ADJ"}, maximum=2) or nearest(-1, {"V", "ADJ"}, maximum=2)
        if modified:
            features.append(f"syn:adverb_modifier:{modified[1]}:{modified[0]}")
    return tuple(features)


def _context_for_token(
    lemmas: list[str],
    pos_tags: list[str],
    target_index: int,
    window: int,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    terms: list[str] = []
    features: list[str] = []
    left_context: list[tuple[int, str, str | None]] = []
    right_context: list[tuple[int, str, str | None]] = []
    for index in range(max(0, target_index - window), min(len(lemmas), target_index + window + 1)):
        if index == target_index:
            continue
        lemma = normalize_lemma(lemmas[index])
        if not lemma or lemma in _STOP or not any(char.isalpha() for char in lemma):
            continue
        terms.append(lemma)
        tag = penn_to_wordnet_pos(pos_tags[index])
        side = "L" if index < target_index else "R"
        distance = abs(index - target_index)
        features.append("w:" + lemma)
        features.append(f"{side}{distance}:{lemma}")
        if tag is not None:
            features.append(f"p:{tag}:{lemma}")
        record = (distance, lemma, tag)
        (left_context if side == "L" else right_context).append(record)

    # Local skip-bigrams preserve the order of the nearest usable words on
    # each side; cross-window pairs capture constructions around the target.
    left_context.sort(key=lambda item: item[0])
    right_context.sort(key=lambda item: item[0])
    if len(left_context) >= 2:
        first, second = left_context[:2]
        features.append(f"LPAIR:{first[1]}|{second[1]}")
        if first[2] is not None and second[2] is not None:
            features.append(f"LPOSPAIR:{first[2]}|{second[2]}")
    if len(right_context) >= 2:
        first, second = right_context[:2]
        features.append(f"RPAIR:{first[1]}|{second[1]}")
        if first[2] is not None and second[2] is not None:
            features.append(f"RPOSPAIR:{first[2]}|{second[2]}")
    if left_context and right_context:
        left_near, right_near = left_context[0], right_context[0]
        features.append(f"XLR:{left_near[1]}|{right_near[1]}")
        if left_near[2] is not None and right_near[2] is not None:
            features.append(f"XPOS:{left_near[2]}|{right_near[2]}")

    # Keep a separate, lower-priority context band outside the original local
    # window. Baseline scoring ignores it unless development selects a weight.
    for index in range(
        max(0, target_index - max(window, 10)),
        min(len(lemmas), target_index + max(window, 10) + 1),
    ):
        if index == target_index or abs(index - target_index) <= window:
            continue
        lemma = normalize_lemma(lemmas[index])
        if not lemma or lemma in _STOP or not any(char.isalpha() for char in lemma):
            continue
        side = "L" if index < target_index else "R"
        distance = abs(index - target_index)
        features.append(f"wide:{side}{distance}:{lemma}")
        features.append(f"wide:w:{lemma}")

    features.extend(_syntactic_frame_features(lemmas, pos_tags, target_index))
    return tuple(terms), tuple(features)


@dataclass(frozen=True)
class WordSenseExample:
    document_id: str
    genre: str
    sentence_id: str
    token_index: int
    lemma: str
    part_of_speech: str
    gold_synset_id: str
    context_terms: tuple[str, ...]
    context_features: tuple[str, ...]

    @property
    def lemma_key(self) -> tuple[str, str]:
        return self.lemma, self.part_of_speech


def examples_from_semcor_document(
    document: dict[str, Any],
    *,
    document_id: str,
    genre: str,
    window: int = 5,
) -> tuple[list[WordSenseExample], dict[str, int]]:
    """Convert one Teanga SemCor document mapping into WSD examples."""
    if not isinstance(document, dict):
        raise ValueError("SemCor document must be a YAML mapping")
    examples: list[WordSenseExample] = []
    stats = Counter()
    # SemCor repeats the same lemmas/POS tags/context features in many
    # annotations. Intern these immutable feature strings so examples and the
    # sparse model share one copy rather than retaining duplicates.
    document_key = sys.intern(str(document_id))
    genre_key = sys.intern(str(genre))
    for sentence_id, sentence in document.items():
        if sentence_id == "_meta":
            continue
        stats["sentences"] += 1
        if not isinstance(sentence, dict):
            stats["malformed_sentences"] += 1
            continue
        lemmas = sentence.get("lemmas")
        pos_tags = sentence.get("pos")
        annotations = sentence.get("oewn_key", [])
        # Token offsets and raw text are intentionally omitted by the
        # evaluation-only selective YAML loader; WSD only needs aligned lemma
        # and POS sequences plus the sparse sense annotation layer.
        if not isinstance(lemmas, list) or not isinstance(pos_tags, list):
            stats["malformed_sentences"] += 1
            continue
        if len(lemmas) != len(pos_tags):
            stats["malformed_sentences"] += 1
            continue
        if not isinstance(annotations, list):
            stats["malformed_annotations"] += 1
            continue
        clean_lemmas = [sys.intern(str(value)) for value in lemmas]
        clean_pos = [sys.intern(str(value)) for value in pos_tags]
        for annotation in annotations:
            stats["annotations"] += 1
            if not isinstance(annotation, (list, tuple)) or len(annotation) != 2:
                stats["malformed_annotations"] += 1
                continue
            try:
                index = int(annotation[0])
            except (TypeError, ValueError):
                stats["malformed_annotations"] += 1
                continue
            synset_id = annotation[1]
            if index < 0 or index >= len(lemmas) or not isinstance(synset_id, str) or not synset_id:
                stats["malformed_annotations"] += 1
                continue
            lemma = sys.intern(normalize_lemma(clean_lemmas[index]))
            part_of_speech = penn_to_wordnet_pos(clean_pos[index])
            if not lemma or part_of_speech is None:
                stats["unsupported_pos_or_lemma"] += 1
                continue
            context_terms, context_features = _context_for_token(
                clean_lemmas, clean_pos, index, window
            )
            examples.append(WordSenseExample(
                document_id=document_key,
                genre=genre_key,
                sentence_id=sys.intern(str(sentence_id)),
                token_index=index,
                lemma=lemma,
                part_of_speech=sys.intern(part_of_speech),
                gold_synset_id=sys.intern(synset_id),
                context_terms=tuple(sys.intern(item) for item in context_terms),
                context_features=tuple(sys.intern(item) for item in context_features),
            ))
    return examples, dict(stats)


def document_split(document_id: str, genre: str) -> str:
    """Stable source-document split: 70% train, 15% dev, 15% test."""
    key = f"{genre}/{document_id}"
    bucket = int.from_bytes(
        sha256(("WISE-SemCor-v1.6:" + key).encode("utf-8")).digest()[:4],
        "big",
    ) % 100
    if bucket < 15:
        return "test"
    if bucket < 30:
        return "dev"
    return "train"


def split_examples_by_document(
    examples: Iterable[WordSenseExample],
) -> dict[str, list[WordSenseExample]]:
    splits: dict[str, list[WordSenseExample]] = {
        "train": [], "dev": [], "test": []
    }
    for example in examples:
        splits[document_split(example.document_id, example.genre)].append(example)
    return splits


def candidate_synset_ids(
    graph: WordNetLexicalGraph,
    lemma: str,
    part_of_speech: str,
) -> tuple[str, ...]:
    key = (normalize_lemma(lemma), part_of_speech)
    cached = graph._candidate_synset_cache.get(key)
    if cached is not None:
        return cached
    allowed = _POS_ALLOWED.get(part_of_speech, frozenset())
    candidates = tuple(sorted({
        sense.synset_id
        for sense in graph.senses_for(lemma)
        if sense.part_of_speech in allowed and sense.synset_id in graph.synsets
    }))
    if len(graph._candidate_synset_cache) < 32_768:
        graph._candidate_synset_cache[key] = candidates
    return candidates


@dataclass(frozen=True)
class SensePrediction:
    method: str
    lemma: str
    part_of_speech: str
    top_synset_id: str | None
    ranked_synsets: tuple[tuple[str, float], ...]
    confidence: float | None
    status: str


def _wordnet_synset_context_terms(
    graph: WordNetLexicalGraph,
    synset_id: str,
) -> frozenset[str]:
    """Return cached definition/example/member terms for one WordNet synset."""
    cache = getattr(graph, "_wise_symbolic_synset_terms_cache", None)
    if cache is None:
        cache = {}
        setattr(graph, "_wise_symbolic_synset_terms_cache", cache)
    if synset_id in cache:
        return cache[synset_id]

    synset = graph.synsets.get(synset_id)
    if synset is None:
        return frozenset()
    description = " ".join(synset.definitions + synset.examples).casefold()
    terms = {
        token for token in re.findall(r"[^\W_]+", description, flags=re.UNICODE)
        if token not in _STOP
    }
    for entry_id in synset.member_entry_ids:
        entry = graph.entries.get(entry_id)
        if entry is not None:
            terms.update(
                token for token in normalize_lemma(entry.lemma).split()
                if token not in _STOP
            )
    result = frozenset(terms)
    if len(cache) < 32_768:
        cache[synset_id] = result
    return result


def _symbolic_semantic_scores(
    graph: WordNetLexicalGraph,
    example: WordSenseExample,
) -> dict[str, float]:
    """Score candidates with weighted gloss evidence and verb relation semantics."""
    context_terms = set(example.context_terms)
    context_terms.update(
        feature[len("wide:w:"):]
        for feature in example.context_features
        if feature.startswith("wide:w:")
    )
    if not context_terms:
        return {}

    senses = graph.senses_for(example.lemma, example.part_of_speech)
    if not senses:
        return {}

    term_weights = {term: 1.0 for term in context_terms}
    if example.part_of_speech == "v":
        role_multipliers = {
            "subj": 1.4, "obj": 2.0, "patient": 1.8,
            "agent": 1.8, "obl": 1.35,
        }
        for feature in example.context_features:
            parts = feature.split(":")
            if len(parts) >= 3 and parts[0] == "vrel" and parts[1] in role_multipliers:
                role_term = parts[-1]
                if role_term in term_weights:
                    term_weights[role_term] = max(
                        term_weights[role_term], role_multipliers[parts[1]]
                    )

        candidate_glosses = {
            sense.synset_id: _wordnet_synset_context_terms(graph, sense.synset_id)
            for sense in senses
        }
        document_frequency = Counter(
            term for terms in candidate_glosses.values() for term in terms
        )
        candidate_count = max(1, len(candidate_glosses))
        for term in term_weights:
            term_weights[term] *= 1.0 + log(
                (candidate_count + 1.0) / (1.0 + document_frequency.get(term, 0))
            )

    denominator = max(1e-9, sum(term_weights.values()))

    def weighted_overlap(terms: frozenset[str]) -> float:
        return sum(weight for term, weight in term_weights.items() if term in terms) / denominator

    related_cache = getattr(graph, "_wise_symbolic_related_synsets_cache", None)
    if related_cache is None:
        related_cache = {}
        setattr(graph, "_wise_symbolic_related_synsets_cache", related_cache)

    scores: dict[str, float] = {}
    for sense in senses:
        direct_score = weighted_overlap(
            _wordnet_synset_context_terms(graph, sense.synset_id)
        )
        hypernym_one = 0.0
        hypernym_two = 0.0
        for relation in ("hypernym", "instance_hypernym"):
            cache_key = (sense.sense_id, relation, 2)
            related = related_cache.get(cache_key)
            if related is None:
                related = tuple(
                    (item.synset_id, depth)
                    for item, depth in graph.related_synsets(
                        sense.sense_id, relation=relation, max_hops=2
                    )
                )
                if len(related_cache) < 65_536:
                    related_cache[cache_key] = related
            for related_id, depth in related:
                overlap = weighted_overlap(_wordnet_synset_context_terms(graph, related_id))
                if depth == 1:
                    hypernym_one = max(hypernym_one, overlap)
                elif depth == 2:
                    hypernym_two = max(hypernym_two, overlap)

        semantic_score = direct_score + 0.35 * hypernym_one + 0.15 * hypernym_two
        if example.part_of_speech == "v":
            for relation, relation_weight in (
                ("entails", 0.30), ("causes", 0.25), ("verb_group", 0.15),
            ):
                cache_key = (sense.sense_id, relation, 1)
                related = related_cache.get(cache_key)
                if related is None:
                    related = tuple(
                        (item.synset_id, depth)
                        for item, depth in graph.related_synsets(
                            sense.sense_id, relation=relation, max_hops=1
                        )
                    )
                    if len(related_cache) < 65_536:
                        related_cache[cache_key] = related
                relation_overlap = max(
                    (
                        weighted_overlap(_wordnet_synset_context_terms(graph, related_id))
                        for related_id, depth in related if depth == 1
                    ),
                    default=0.0,
                )
                semantic_score += relation_weight * relation_overlap

        scores[sense.synset_id] = max(
            scores.get(sense.synset_id, 0.0), semantic_score
        )
    return scores



_ROLE_RELATION_ALIASES = {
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


def _wordnet_relation_endpoint(graph: WordNetLexicalGraph, node_id: str, level: str):
    if level == "sense":
        return graph.senses.get(node_id)
    if level == "synset":
        return graph.synsets.get(node_id)
    return None


def _verb_role_relation_index(
    graph: WordNetLexicalGraph,
) -> dict[str, dict[str, frozenset[str]]]:
    """Index noun-participant synsets by linked verb synset and semantic role.

    OEWN role information can arrive as sense-level relations while the
    Global WordNet relation vocabulary also defines synset-level edges.
    Inverse ``involved_*`` labels are normalized to the same role. Both edge
    directions are resolved from endpoint POS rather than assumed from ID
    shape, and the final index is sparse: verb synset -> role -> noun synsets.
    """
    cached = getattr(graph, "_wise_verb_role_relation_index", None)
    if cached is not None:
        return cached

    grouped: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    stats = {
        "edges_scanned": len(graph.relations),
        "recognized_role_edges": 0,
        "indexed_edges": 0,
        "unresolved_role_edges": 0,
        "by_level": Counter(),
        "by_relation": Counter(),
        "by_direction": Counter(),
    }

    for edge in graph.relations:
        raw_relation = str(edge.relation).casefold()
        inverse_name = raw_relation.startswith("involved_")
        relation_name = raw_relation[len("involved_"):] if inverse_name else raw_relation
        canonical_role = _ROLE_RELATION_ALIASES.get(relation_name)
        if canonical_role is None:
            continue
        stats["recognized_role_edges"] += 1
        stats["by_relation"][raw_relation] += 1

        source_level = edge.level
        target_level = edge.target_level or edge.level
        source = _wordnet_relation_endpoint(graph, edge.source_id, source_level)
        target = _wordnet_relation_endpoint(graph, edge.target_id, target_level)
        if source is None or target is None:
            stats["unresolved_role_edges"] += 1
            continue

        source_pos = str(source.part_of_speech).casefold()
        target_pos = str(target.part_of_speech).casefold()
        if source_pos == "n" and target_pos == "v":
            participant, verb = source, target
            direction = "noun_to_verb"
        elif source_pos == "v" and target_pos == "n":
            participant, verb = target, source
            direction = "verb_to_noun"
        else:
            stats["unresolved_role_edges"] += 1
            continue

        participant_synset = getattr(participant, "synset_id", None)
        verb_synset = getattr(verb, "synset_id", None)
        if not participant_synset or not verb_synset:
            stats["unresolved_role_edges"] += 1
            continue

        grouped[str(verb_synset)][canonical_role].add(str(participant_synset))
        stats["indexed_edges"] += 1
        stats["by_level"][str(edge.level)] += 1
        stats["by_direction"][direction] += 1

    index = {
        verb_synset: {
            role: frozenset(participant_synsets)
            for role, participant_synsets in role_map.items()
        }
        for verb_synset, role_map in grouped.items()
    }
    setattr(graph, "_wise_verb_role_relation_index", index)
    setattr(graph, "_wise_verb_role_relation_stats", {
        "edges_scanned": stats["edges_scanned"],
        "recognized_role_edges": stats["recognized_role_edges"],
        "indexed_edges": stats["indexed_edges"],
        "unresolved_role_edges": stats["unresolved_role_edges"],
        "verb_synsets_indexed": len(index),
        "by_level": dict(stats["by_level"]),
        "by_relation": dict(stats["by_relation"]),
        "by_direction": dict(stats["by_direction"]),
    })
    return index




def _verb_role_relation_score_details(
    graph: WordNetLexicalGraph,
    example: WordSenseExample,
) -> tuple[dict[str, float], dict[str, bool]]:
    """Score verbs with direct participant senses and discounted one/two-hop hypernyms."""
    if example.part_of_speech != "v":
        return {}, {
            "direct_match": False,
            "hypernym_match": False,
            "second_hop_match": False,
        }

    passive = "vrel:voice:passive" in example.context_features
    observed: dict[tuple[str, tuple[tuple[str, float], ...]], None] = {}

    def add_observation(lemma: str, roles: tuple[tuple[str, float], ...]) -> None:
        normalized = normalize_lemma(lemma)
        if normalized and roles:
            observed[(normalized, roles)] = None

    for feature in set(example.context_features):
        parts = feature.split(":")
        if len(parts) < 3 or parts[0] != "vrel":
            continue
        kind, participant_lemma = parts[1], parts[-1]
        if kind == "subj" and not passive:
            add_observation(participant_lemma, (("agent", 0.75),))
        elif kind == "agent":
            add_observation(participant_lemma, (("agent", 1.0),))
        elif kind == "patient":
            add_observation(participant_lemma, (("patient", 1.0),))
        elif kind == "obj":
            add_observation(participant_lemma, (("patient", 0.90), ("result", 0.55)))
        elif kind == "obl" and len(parts) >= 4:
            prep = parts[2]
            if prep == "with":
                add_observation(participant_lemma, (("instrument", 0.90),))
            elif prep == "by" and not passive:
                add_observation(participant_lemma, (("instrument", 0.65),))
            elif prep in {"in", "at", "on", "inside", "outside", "under", "near", "within"}:
                add_observation(participant_lemma, (("location", 0.80),))
            elif prep in {"to", "into", "onto", "toward", "towards"}:
                add_observation(participant_lemma, (("destination", 0.80),))
            elif prep == "from":
                add_observation(participant_lemma, (("source", 0.80),))

    if not observed:
        return {}, {
            "direct_match": False,
            "hypernym_match": False,
            "second_hop_match": False,
        }

    role_index = _verb_role_relation_index(graph)
    verb_sense_cache = getattr(graph, "_wise_verb_role_candidate_cache", None)
    if verb_sense_cache is None:
        verb_sense_cache = {}
        setattr(graph, "_wise_verb_role_candidate_cache", verb_sense_cache)
    candidate_senses = verb_sense_cache.get(example.lemma)
    if candidate_senses is None:
        candidate_senses = tuple(graph.senses_for(example.lemma, "v"))
        verb_sense_cache[example.lemma] = candidate_senses
    candidate_roles_by_synset = {
        sense.synset_id: role_index.get(sense.synset_id, {})
        for sense in candidate_senses
    }

    noun_sense_cache = getattr(graph, "_wise_verb_role_noun_cache", None)
    if noun_sense_cache is None:
        noun_sense_cache = {}
        setattr(graph, "_wise_verb_role_noun_cache", noun_sense_cache)

    # Map each observed noun to direct synsets (1.0), one-hop hypernyms
    # (0.35), and second-hop hypernyms (0.18). The traversal is strictly
    # bounded to two edges to avoid generic, distant ancestors dominating.
    observations: list[
        tuple[dict[str, float], tuple[tuple[str, float], ...], float]
    ] = []
    possible_total = 0.0
    for participant_lemma, role_options in observed:
        cached = noun_sense_cache.get(participant_lemma)
        if cached is None:
            participant_weights: dict[str, float] = {}
            direct_synsets: set[str] = set()
            for sense in graph.senses_for(participant_lemma, "n"):
                if sense.synset_id not in graph.synsets:
                    continue
                direct_synsets.add(sense.synset_id)
                participant_weights[sense.synset_id] = 1.0
                for related, depth in graph.related_synsets(
                    sense.sense_id, relation="hypernym", max_hops=2
                ):
                    if related.part_of_speech == "n":
                        hop_weight = 0.35 if depth == 1 else 0.18 if depth == 2 else 0.0
                        if hop_weight > 0.0:
                            participant_weights[related.synset_id] = max(
                                participant_weights.get(related.synset_id, 0.0),
                                hop_weight,
                            )
            cached = (participant_weights, len(direct_synsets))
            noun_sense_cache[participant_lemma] = cached

        participant_weights, direct_sense_count = cached
        if not participant_weights:
            continue

        # A missing role edge is neutral. Keep an observation only if at least
        # one candidate verb sense links to one of its direct/hypernym concepts.
        linked = any(
            participant_weights.keys() & candidate_roles.get(role, set())
            for candidate_roles in candidate_roles_by_synset.values()
            for role, _ in role_options
        )
        if not linked:
            continue

        ambiguity_discount = max(
            0.35, 1.0 / (max(1, direct_sense_count) ** 0.5)
        )
        observations.append((participant_weights, role_options, ambiguity_discount))
        possible_total += max(weight for _, weight in role_options)

    if not observations or possible_total <= 0.0:
        return {}, {
            "direct_match": False,
            "hypernym_match": False,
            "second_hop_match": False,
        }

    scores: dict[str, float] = {}
    direct_match = False
    hypernym_match = False
    second_hop_match = False
    for synset_id, candidate_roles in candidate_roles_by_synset.items():
        matched = 0.0
        for participant_weights, role_options, ambiguity_discount in observations:
            best_match = 0.0
            for role, role_weight in role_options:
                linked_participants = participant_weights.keys() & candidate_roles.get(role, set())
                for participant_synset in linked_participants:
                    support_weight = participant_weights[participant_synset]
                    best_match = max(best_match, role_weight * support_weight)
                    if support_weight >= 0.999:
                        direct_match = True
                    else:
                        hypernym_match = True
                        if support_weight < 0.20:
                            second_hop_match = True
            matched += best_match * ambiguity_discount
        score = matched / possible_total
        scores[synset_id] = max(scores.get(synset_id, 0.0), score)

    return scores, {
        "direct_match": direct_match,
        "hypernym_match": hypernym_match,
        "second_hop_match": second_hop_match,
    }


def _verb_role_relation_scores(
    graph: WordNetLexicalGraph,
    example: WordSenseExample,
) -> dict[str, float]:
    """Compatibility wrapper returning only candidate role scores."""
    return _verb_role_relation_score_details(graph, example)[0]



def _mean_reciprocal_rank(
    examples: list[WordSenseExample],
    predictions: list[SensePrediction],
) -> float | None:
    if len(examples) != len(predictions):
        raise ValueError("examples and predictions must have equal length")
    reciprocal_total = 0.0
    answered = 0
    for example, prediction in zip(examples, predictions):
        if prediction.top_synset_id is None:
            continue
        answered += 1
        for rank, (synset_id, _) in enumerate(prediction.ranked_synsets, start=1):
            if synset_id == example.gold_synset_id:
                reciprocal_total += 1.0 / rank
                break
    return reciprocal_total / answered if answered else None


def _verb_role_relation_diagnostics(
    graph: WordNetLexicalGraph,
    examples: list[WordSenseExample],
    model: "SparseSenseDisambiguator",
    base_parameters: dict[str, Any],
) -> dict[str, Any]:
    """Measure role coverage and ranking effects on development examples only."""
    stats = {
        "development_selection_only": True,
        "verb_examples": 0,
        "verb_examples_with_role_features": 0,
        "examples_with_candidate_role_match": 0,
        "examples_with_direct_role_match": 0,
        "examples_with_hypernym_role_match": 0,
        "examples_with_second_hop_role_match": 0,
        "examples_with_discriminative_candidate_scores": 0,
        "candidate_sense_scores": 0,
        "nonzero_candidate_sense_scores": 0,
        "examples_with_role_weighted_top1_change": 0,
        "top1_changes_to_gold": 0,
        "top1_changes_from_gold": 0,
        "ranking_examples_evaluated": 0,
        "base_mean_reciprocal_rank": 0.0,
        "role_mean_reciprocal_rank": 0.0,
        "mean_role_mrr_delta": 0.0,
        "mean_max_candidate_role_score": 0.0,
        "max_candidate_role_score": 0.0,
        "observed_role_feature_types": Counter(),
    }
    max_score_total = 0.0
    base_rr_total = 0.0
    role_rr_total = 0.0

    for example in examples:
        if example.part_of_speech != "v":
            continue
        stats["verb_examples"] += 1
        role_features = [
            feature for feature in set(example.context_features)
            if feature.startswith((
                "vrel:subj:", "vrel:patient:", "vrel:obj:",
                "vrel:agent:", "vrel:obl:",
            ))
        ]
        if not role_features:
            continue
        stats["verb_examples_with_role_features"] += 1
        for feature in role_features:
            parts = feature.split(":")
            if len(parts) > 1:
                stats["observed_role_feature_types"][parts[1]] += 1

        scores, match_modes = _verb_role_relation_score_details(graph, example)
        if match_modes["direct_match"]:
            stats["examples_with_direct_role_match"] += 1
        if match_modes["hypernym_match"]:
            stats["examples_with_hypernym_role_match"] += 1
        if match_modes["second_hop_match"]:
            stats["examples_with_second_hop_role_match"] += 1

        known = sorted(model.sense_counts.get((example.lemma, "v"), {}).keys())
        if not known:
            continue
        values = [scores.get(synset_id, 0.0) for synset_id in known]
        stats["candidate_sense_scores"] += len(values)
        stats["nonzero_candidate_sense_scores"] += sum(value > 1e-12 for value in values)
        maximum = max(values, default=0.0)
        minimum = min(values, default=0.0)
        max_score_total += maximum
        stats["max_candidate_role_score"] = max(
            stats["max_candidate_role_score"], maximum
        )
        if maximum > 1e-12:
            stats["examples_with_candidate_role_match"] += 1
        if maximum - minimum <= 1e-9:
            continue

        stats["examples_with_discriminative_candidate_scores"] += 1
        base_prediction = model.predict(
            example,
            graph,
            method="contextual_log_odds",
            **{**base_parameters, "role_relation_weight": 0.0},
        )
        role_prediction = model.predict(
            example,
            graph,
            method="contextual_log_odds",
            **{**base_parameters, "role_relation_weight": 1.0},
        )
        base_rank = next((
            rank for rank, (synset_id, _) in enumerate(base_prediction.ranked_synsets, start=1)
            if synset_id == example.gold_synset_id
        ), None)
        role_rank = next((
            rank for rank, (synset_id, _) in enumerate(role_prediction.ranked_synsets, start=1)
            if synset_id == example.gold_synset_id
        ), None)
        base_rr = 1.0 / base_rank if base_rank is not None else 0.0
        role_rr = 1.0 / role_rank if role_rank is not None else 0.0
        base_rr_total += base_rr
        role_rr_total += role_rr
        stats["ranking_examples_evaluated"] += 1

        if base_prediction.top_synset_id != role_prediction.top_synset_id:
            stats["examples_with_role_weighted_top1_change"] += 1
            base_correct = base_prediction.top_synset_id == example.gold_synset_id
            role_correct = role_prediction.top_synset_id == example.gold_synset_id
            if role_correct and not base_correct:
                stats["top1_changes_to_gold"] += 1
            elif base_correct and not role_correct:
                stats["top1_changes_from_gold"] += 1

    matched_examples = stats["examples_with_candidate_role_match"]
    stats["mean_max_candidate_role_score"] = (
        max_score_total / matched_examples if matched_examples else 0.0
    )
    ranking_examples = stats["ranking_examples_evaluated"]
    if ranking_examples:
        stats["base_mean_reciprocal_rank"] = base_rr_total / ranking_examples
        stats["role_mean_reciprocal_rank"] = role_rr_total / ranking_examples
        stats["mean_role_mrr_delta"] = (
            role_rr_total - base_rr_total
        ) / ranking_examples
    stats["observed_role_feature_types"] = dict(stats["observed_role_feature_types"])
    return stats


class SparseSenseDisambiguator:
    """Per-lemma sparse Naive Bayes with an explicit MFS baseline.

    It learns discrete counts from annotated contexts. No embeddings, pretrained
    models or neural parameters are used. Only WordNet candidate synsets for the
    current lemma/POS can be returned.
    """

    def __init__(self, alpha: float = 0.25) -> None:
        if not 0.0 < alpha <= 10.0:
            raise ValueError("alpha must be in (0, 10]")
        self.alpha = float(alpha)
        self.sense_counts: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
        self.feature_counts: dict[tuple[str, str, str], Counter[str]] = defaultdict(Counter)
        self.feature_totals: Counter[tuple[str, str, str]] = Counter()
        # Per-example document frequencies support a complementary log-odds
        # classifier without changing the existing multinomial NB baseline.
        self.document_feature_counts: dict[tuple[str, str, str], Counter[str]] = defaultdict(Counter)
        self.document_feature_totals: Counter[tuple[str, str, str]] = Counter()
        self.global_document_feature_counts: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
        self.global_document_totals: Counter[tuple[str, str]] = Counter()
        # Genre-conditioned counts help distinguish reliable sense/context
        # combinations from genre-specific distribution shifts.
        self.genre_sense_counts: dict[tuple[str, str, str], Counter[str]] = defaultdict(Counter)
        self.genre_document_totals: Counter[tuple[str, str, str]] = Counter()
        self.genre_feature_counts: dict[tuple[str, str, str], Counter[str]] = defaultdict(Counter)
        self.genre_sense_feature_counts: dict[tuple[str, str, str, str], Counter[str]] = defaultdict(Counter)
        self.vocabularies: dict[tuple[str, str], set[str]] = defaultdict(set)
        self.training_keys: set[tuple[str, str]] = set()
        self.fit_stats: dict[str, int] = {}

    def fit(
        self,
        examples: Iterable[WordSenseExample],
        graph: WordNetLexicalGraph,
    ) -> dict[str, int]:
        # A model may be refitted with additional training evidence. Drop the
        # graph-builder snapshot so the next utterance records the new state.
        if hasattr(self, "_wise_sense_model_snapshot_v1"):
            delattr(self, "_wise_sense_model_snapshot_v1")
        stats = Counter()
        for example in examples:
            stats["training_annotations_seen"] += 1
            candidates = candidate_synset_ids(graph, example.lemma, example.part_of_speech)
            if example.gold_synset_id not in candidates:
                stats["training_labels_not_in_wordnet_candidates"] += 1
                continue
            key = example.lemma_key
            self.sense_counts[key][example.gold_synset_id] += 1
            self.training_keys.add(key)
            feature_key = (example.lemma, example.part_of_speech, example.gold_synset_id)
            self.feature_counts[feature_key].update(example.context_features)
            self.feature_totals[feature_key] += len(example.context_features)
            # Bernoulli/document-frequency counts prevent repeated context words
            # in a sentence from being mistaken for independent evidence.
            unique_features = set(example.context_features)
            self.document_feature_counts[feature_key].update(unique_features)
            self.document_feature_totals[feature_key] += 1
            self.global_document_feature_counts[key].update(unique_features)
            self.global_document_totals[key] += 1
            genre_key = (example.lemma, example.part_of_speech, example.genre)
            self.genre_sense_counts[genre_key][example.gold_synset_id] += 1
            self.genre_document_totals[genre_key] += 1
            self.genre_feature_counts[genre_key].update(unique_features)
            self.genre_sense_feature_counts[
                (*genre_key, example.gold_synset_id)
            ].update(unique_features)
            self.vocabularies[key].update(example.context_features)
            stats["training_annotations_used"] += 1
        stats["trained_lemma_pos_pairs"] = len(self.training_keys)
        self.fit_stats = dict(stats)
        return self.fit_stats

    def to_compact_dict(self) -> dict[str, Any]:
        """Export fitted aggregate counts without source text or document IDs."""
        def nested_counter_rows(mapping, key_size):
            rows = []
            for key in sorted(mapping):
                values = mapping[key]
                rows.append([*key, [[name, int(count)] for name, count in sorted(values.items())]])
            return rows

        def scalar_counter_rows(mapping):
            return [[*key, int(value)] for key, value in sorted(mapping.items())]

        return {
            "schema": "WISE.SparseSenseDisambiguator.v1",
            "alpha": self.alpha,
            "sense_counts": nested_counter_rows(self.sense_counts, 2),
            "feature_counts": nested_counter_rows(self.feature_counts, 3),
            "feature_totals": scalar_counter_rows(self.feature_totals),
            "document_feature_counts": nested_counter_rows(self.document_feature_counts, 3),
            "document_feature_totals": scalar_counter_rows(self.document_feature_totals),
            "global_document_feature_counts": nested_counter_rows(self.global_document_feature_counts, 2),
            "global_document_totals": scalar_counter_rows(self.global_document_totals),
            "genre_sense_counts": nested_counter_rows(self.genre_sense_counts, 3),
            "genre_document_totals": scalar_counter_rows(self.genre_document_totals),
            "genre_feature_counts": nested_counter_rows(self.genre_feature_counts, 3),
            "genre_sense_feature_counts": nested_counter_rows(self.genre_sense_feature_counts, 4),
            "vocabularies": [[*key, sorted(values)] for key, values in sorted(self.vocabularies.items())],
            "training_keys": [list(key) for key in sorted(self.training_keys)],
            "fit_stats": {key: int(value) for key, value in sorted(self.fit_stats.items())},
        }

    @classmethod
    def from_compact_dict(cls, payload: dict) -> "SparseSenseDisambiguator":
        """Load bounded aggregate counts after strict schema and shape validation."""
        if not isinstance(payload, dict) or payload.get("schema") != "WISE.SparseSenseDisambiguator.v1":
            raise ValueError("unsupported sparse sense model schema")
        alpha = payload.get("alpha")
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
            raise ValueError("invalid sparse sense model alpha")
        model = cls(float(alpha))

        def read_nested(name, key_size, destination):
            rows = payload.get(name)
            if not isinstance(rows, list) or len(rows) > 2_000_000:
                raise ValueError(f"invalid or oversized {name} inventory")
            seen = set()
            for row in rows:
                if not isinstance(row, list) or len(row) != key_size + 1:
                    raise ValueError(f"invalid {name} row")
                key = tuple(row[:key_size])
                values = row[-1]
                if (not all(isinstance(part, str) and part for part in key)
                        or key in seen or not isinstance(values, list)):
                    raise ValueError(f"invalid or duplicate {name} key")
                seen.add(key)
                counter = Counter()
                for pair in values:
                    if (not isinstance(pair, list) or len(pair) != 2
                            or not isinstance(pair[0], str) or not pair[0]
                            or isinstance(pair[1], bool) or not isinstance(pair[1], int)
                            or pair[1] < 1 or pair[0] in counter):
                        raise ValueError(f"invalid {name} count entry")
                    counter[pair[0]] = pair[1]
                destination[key] = counter

        def read_scalars(name, destination):
            rows = payload.get(name)
            if not isinstance(rows, list) or len(rows) > 2_000_000:
                raise ValueError(f"invalid or oversized {name} inventory")
            seen = set()
            for row in rows:
                if not isinstance(row, list) or len(row) < 2:
                    raise ValueError(f"invalid {name} row")
                key, value = tuple(row[:-1]), row[-1]
                if (not all(isinstance(part, str) and part for part in key)
                        or key in seen or isinstance(value, bool)
                        or not isinstance(value, int) or value < 1):
                    raise ValueError(f"invalid or duplicate {name} count")
                seen.add(key)
                destination[key] = value

        read_nested("sense_counts", 2, model.sense_counts)
        read_nested("feature_counts", 3, model.feature_counts)
        read_scalars("feature_totals", model.feature_totals)
        read_nested("document_feature_counts", 3, model.document_feature_counts)
        read_scalars("document_feature_totals", model.document_feature_totals)
        read_nested("global_document_feature_counts", 2, model.global_document_feature_counts)
        read_scalars("global_document_totals", model.global_document_totals)
        read_nested("genre_sense_counts", 3, model.genre_sense_counts)
        read_scalars("genre_document_totals", model.genre_document_totals)
        read_nested("genre_feature_counts", 3, model.genre_feature_counts)
        read_nested("genre_sense_feature_counts", 4, model.genre_sense_feature_counts)

        vocabularies = payload.get("vocabularies")
        if not isinstance(vocabularies, list) or len(vocabularies) > 2_000_000:
            raise ValueError("invalid or oversized vocabulary inventory")
        for row in vocabularies:
            if (not isinstance(row, list) or len(row) != 3
                    or not all(isinstance(part, str) and part for part in row[:2])
                    or not isinstance(row[2], list)
                    or any(not isinstance(value, str) or not value for value in row[2])):
                raise ValueError("invalid sparse sense vocabulary row")
            key = tuple(row[:2])
            if key in model.vocabularies or len(set(row[2])) != len(row[2]):
                raise ValueError("duplicate sparse sense vocabulary")
            model.vocabularies[key] = set(row[2])

        training_keys = payload.get("training_keys")
        if (not isinstance(training_keys, list)
                or any(not isinstance(row, list) or len(row) != 2
                       or not all(isinstance(value, str) and value for value in row)
                       for row in training_keys)):
            raise ValueError("invalid sparse sense training-key inventory")
        model.training_keys = {tuple(row) for row in training_keys}
        if len(model.training_keys) != len(training_keys):
            raise ValueError("duplicate sparse sense training key")
        if model.training_keys != set(model.sense_counts):
            raise ValueError("sparse sense training keys do not match sense counts")

        fit_stats = payload.get("fit_stats")
        if (not isinstance(fit_stats, dict)
                or any(not isinstance(key, str) or not key
                       or isinstance(value, bool) or not isinstance(value, int) or value < 0
                       for key, value in fit_stats.items())):
            raise ValueError("invalid sparse sense fit statistics")
        model.fit_stats = dict(fit_stats)
        return model

    def _empty(
        self,
        example: WordSenseExample,
        method: str,
        status: str,
    ) -> SensePrediction:
        return SensePrediction(
            method, example.lemma, example.part_of_speech, None, (), None, status
        )

    @staticmethod
    def _softmax(scored: list[tuple[str, float]]) -> tuple[tuple[str, float], ...]:
        if not scored:
            return ()
        maximum = max(score for _, score in scored)
        values = [
            (synset, exp(max(-700.0, min(0.0, score - maximum))))
            for synset, score in scored
        ]
        total = sum(value for _, value in values)
        normalized = ((synset, value / total) for synset, value in values)
        # The first item is the chosen sense, so rank by posterior probability
        # rather than preserving the lexical candidate order.
        return tuple(sorted(
            normalized,
            key=lambda item: (-item[1], item[0]),
        ))

    def predict(
        self,
        example: WordSenseExample,
        graph: WordNetLexicalGraph,
        *,
        method: str = "contextual_nb",
        feature_alpha: float = 0.5,
        prior_weight: float = 0.35,
        context_scale: float = 1.0,
        word_weight: float = 0.65,
        position_weight: float = 1.25,
        pos_weight: float = 0.75,
        wide_context_weight: float = 0.0,
        syntactic_weight: float = 0.0,
        semantic_weight: float = 0.0,
        role_relation_weight: float = 0.0,
    ) -> SensePrediction:
        candidates = candidate_synset_ids(graph, example.lemma, example.part_of_speech)
        if not candidates:
            return self._empty(example, method, "no_wordnet_candidate")
        key = example.lemma_key

        if method == "gloss_overlap":
            ranking = graph.rank_senses_by_context(
                example.lemma,
                " ".join(example.context_terms),
                example.part_of_speech,
            )
            scores: dict[str, float] = {}
            for item in ranking.candidates:
                synset_id = item.sense.synset_id
                if synset_id in candidates:
                    scores[synset_id] = max(scores.get(synset_id, 0.0), item.score)
            ranked = tuple(sorted(scores.items(), key=lambda item: (-item[1], item[0])))
            if not ranked:
                return self._empty(example, method, "no_gloss_candidates")
            return SensePrediction(
                method, example.lemma, example.part_of_speech,
                ranked[0][0], ranked, None, ranking.status,
            )

        counts = self.sense_counts.get(key)
        if not counts:
            return self._empty(example, method, "no_training_examples")
        known = [synset_id for synset_id in candidates if counts.get(synset_id, 0) > 0]
        if not known:
            return self._empty(example, method, "no_trained_candidate_sense")

        total_senses = sum(counts[synset_id] for synset_id in known)
        if method == "mfs":
            total = sum(counts[synset_id] for synset_id in known)
            ranked = tuple(sorted(
                ((synset_id, counts[synset_id] / total) for synset_id in known),
                key=lambda item: (-item[1], item[0]),
            ))
            return SensePrediction(
                method, example.lemma, example.part_of_speech,
                ranked[0][0], ranked, ranked[0][1], "most_frequent_sense",
            )

        if method == "contextual_log_odds":
            if not 0.0 < feature_alpha <= 10.0:
                raise ValueError("feature_alpha must be in (0, 10]")
            if (
                prior_weight < 0.0
                or context_scale < 0.0
                or min(
                    word_weight, position_weight, pos_weight,
                    wide_context_weight, syntactic_weight, semantic_weight,
                    role_relation_weight,
                ) < 0.0
            ):
                raise ValueError("log-odds weights must be non-negative")
            global_counts = self.global_document_feature_counts.get(key, Counter())
            global_total = self.global_document_totals.get(key, total_senses)
            semantic_scores = (
                _symbolic_semantic_scores(graph, example)
                if semantic_weight > 0.0 else {}
            )
            role_relation_scores = (
                _verb_role_relation_scores(graph, example)
                if role_relation_weight > 0.0 else {}
            )
            scored: list[tuple[str, float]] = []
            for synset_id in known:
                feature_key = (example.lemma, example.part_of_speech, synset_id)
                sense_counts = self.document_feature_counts.get(feature_key, Counter())
                sense_total = self.document_feature_totals.get(
                    feature_key, counts[synset_id]
                )
                other_total = max(0, global_total - sense_total)
                prior = log(
                    (counts[synset_id] + feature_alpha)
                    / (total_senses + feature_alpha * len(known))
                ) if total_senses else 0.0
                context_score = 0.0
                context_weight_total = 0.0
                for feature in set(example.context_features):
                    if feature.startswith(("syn:", "vrel:")):
                        weight = syntactic_weight
                    elif feature.startswith("wide:"):
                        weight = wide_context_weight
                    elif feature.startswith("w:"):
                        weight = word_weight
                    elif feature.startswith(("p:", "LPOSPAIR:", "RPOSPAIR:", "XPOS:")):
                        weight = pos_weight
                    elif feature.startswith(("L1:", "R1:")):
                        weight = position_weight
                    elif feature.startswith(("L2:", "R2:")):
                        weight = position_weight * 0.8
                    elif feature.startswith(("LPAIR:", "RPAIR:", "XLR:")):
                        weight = position_weight * 0.9
                    elif feature.startswith(("L", "R")):
                        weight = position_weight * 0.6
                    else:
                        weight = word_weight
                    if weight == 0.0:
                        continue
                    in_count = sense_counts.get(feature, 0)
                    all_count = global_counts.get(feature, 0)
                    # A feature unseen in every training context contains no
                    # evidence. Smoothing it against class sizes would
                    # systematically favour rare senses.
                    if all_count == 0:
                        continue
                    out_count = max(0, all_count - in_count)
                    p_in = (in_count + feature_alpha) / (
                        sense_total + 2.0 * feature_alpha
                    )
                    p_out = (out_count + feature_alpha) / (
                        other_total + 2.0 * feature_alpha
                    )
                    context_score += weight * log(p_in / p_out)
                    context_weight_total += weight
                normalized_context = (
                    context_score / max(1.0, context_weight_total ** 0.5)
                )
                scored.append((
                    synset_id,
                    prior_weight * prior
                    + context_scale * normalized_context
                    + semantic_weight * semantic_scores.get(synset_id, 0.0)
                    + role_relation_weight * role_relation_scores.get(synset_id, 0.0),
                ))
            ranked = self._softmax(scored)
            if not ranked:
                return self._empty(example, method, "no_contextual_scores")
            return SensePrediction(
                method, example.lemma, example.part_of_speech,
                ranked[0][0], ranked, ranked[0][1], "ranked_log_odds_senses",
            )

        if method != "contextual_nb":
            raise ValueError(f"unsupported WSD method: {method!r}")

        alpha = self.alpha
        vocabulary = self.vocabularies.get(key, set())
        vocabulary_size = max(1, len(vocabulary))
        total_senses = sum(counts[synset_id] for synset_id in known)
        scored: list[tuple[str, float]] = []
        for synset_id in known:
            feature_key = (example.lemma, example.part_of_speech, synset_id)
            feature_counts = self.feature_counts.get(feature_key, Counter())
            feature_total = self.feature_totals.get(feature_key, 0)
            score = log((counts[synset_id] + alpha) / (
                total_senses + alpha * len(known)
            ))
            denominator = feature_total + alpha * vocabulary_size
            for feature in example.context_features:
                if feature in vocabulary:
                    score += log((feature_counts.get(feature, 0) + alpha) / denominator)
            scored.append((synset_id, score))

        ranked = self._softmax(scored)
        if not ranked:
            return self._empty(example, method, "no_contextual_scores")
        return SensePrediction(
            method, example.lemma, example.part_of_speech,
            ranked[0][0], ranked, ranked[0][1], "ranked_candidate_senses",
        )


def choose_precision_threshold(
    examples: list[WordSenseExample],
    predictions: list[SensePrediction],
    *,
    target_precision: float = 0.90,
    min_predictions: int = 100,
    minimum_coverage: float = 0.0,
) -> dict[str, Any]:
    """Choose a threshold on development data only, maximizing covered cases."""
    if len(examples) != len(predictions):
        raise ValueError("examples and predictions must have equal length")
    if not 0.0 <= minimum_coverage <= 1.0:
        raise ValueError("minimum_coverage must be between 0 and 1")
    required_predictions = max(min_predictions, ceil(len(examples) * minimum_coverage))
    ranked = sorted(
        (
            (
                float(prediction.confidence),
                int(prediction.top_synset_id == example.gold_synset_id),
            )
            for example, prediction in zip(examples, predictions)
            if prediction.top_synset_id is not None and prediction.confidence is not None
        ),
        key=lambda item: item[0],
        reverse=True,
    )
    # Sweep confidence groups from highest to lowest once. A threshold accepts
    # the complete group at that score, so tied scores are never split.
    best: dict[str, Any] | None = None
    best_effort: dict[str, Any] | None = None
    accepted = 0
    correct = 0
    index = 0
    while index < len(ranked):
        threshold = ranked[index][0]
        while index < len(ranked) and ranked[index][0] == threshold:
            correct += ranked[index][1]
            accepted += 1
            index += 1
        if accepted < required_predictions:
            continue
        precision = correct / accepted
        candidate = {
            "threshold": threshold,
            "accepted": accepted,
            "precision": precision,
            "coverage": accepted / len(examples) if examples else 0.0,
        }
        if (
            best_effort is None
            or precision > best_effort["precision"] + 1e-12
            or (
                abs(precision - best_effort["precision"]) <= 1e-12
                and accepted > best_effort["accepted"]
            )
        ):
            best_effort = candidate
        if precision + 1e-12 < target_precision:
            continue
        if best is None or accepted > best["accepted"]:
            best = candidate
    if best is None:
        return {
            "target_precision": target_precision,
            "min_predictions": min_predictions,
            "minimum_coverage": minimum_coverage,
            "required_predictions": required_predictions,
            "threshold": None,
            "accepted": 0,
            "precision": None,
            "coverage": 0.0,
            "best_precision_at_required_coverage": (
                best_effort["precision"] if best_effort is not None else None
            ),
            "best_effort": best_effort,
            "target_met": False,
        }
    return {
        "target_precision": target_precision,
        "min_predictions": min_predictions,
        "minimum_coverage": minimum_coverage,
        "required_predictions": required_predictions,
        **best,
        "best_precision_at_required_coverage": (
            best_effort["precision"] if best_effort is not None else None
        ),
        "best_effort": best_effort,
        "target_met": True,
    }


def _ece(
    examples: list[WordSenseExample],
    predictions: list[SensePrediction],
    bins: int = 10,
) -> float | None:
    """Compute equal-width expected calibration error with O(bins) memory."""
    if bins < 1:
        raise ValueError("bins must be positive")
    counts = [0] * bins
    confidence_totals = [0.0] * bins
    correct_totals = [0] * bins
    total = 0

    # Stream directly into equal-width bins. This is equivalent to the previous
    # bucket definition but avoids materializing rows and per-bin bucket lists.
    for example, prediction in zip(examples, predictions):
        confidence = prediction.confidence
        if prediction.top_synset_id is None or confidence is None:
            continue
        if not 0.0 <= confidence <= 1.0:
            continue
        bin_index = min(bins - 1, int(confidence * bins))
        counts[bin_index] += 1
        confidence_totals[bin_index] += confidence
        correct_totals[bin_index] += int(
            prediction.top_synset_id == example.gold_synset_id
        )
        total += 1

    if total == 0:
        return None

    error = 0.0
    for count, confidence_total, correct_total in zip(
        counts, confidence_totals, correct_totals
    ):
        if not count:
            continue
        mean_confidence = confidence_total / count
        accuracy = correct_total / count
        error += count / total * abs(mean_confidence - accuracy)
    return error


def _macro_f1_from_counts(
    gold_counts: Counter[str],
    predicted_counts: Counter[str],
    true_positive: Counter[str],
) -> float | None:
    """Compute macro-F1 without allocating a union of all sense labels."""
    score_total = 0.0
    label_count = 0
    for label, gold_count in gold_counts.items():
        tp = true_positive.get(label, 0)
        fp = predicted_counts.get(label, 0) - tp
        fn = gold_count - tp
        denominator = 2 * tp + fp + fn
        if denominator:
            score_total += (2 * tp) / denominator
        label_count += 1

    # Predicted-only labels have zero F1. Count them without constructing a
    # potentially large set union alongside the retained WordNet/model state.
    for label in predicted_counts:
        if label not in gold_counts:
            label_count += 1
    return score_total / label_count if label_count else None


def _macro_f1(rows: list[tuple[str, str]]) -> float | None:
    gold_counts: Counter[str] = Counter()
    predicted_counts: Counter[str] = Counter()
    true_positive: Counter[str] = Counter()
    for gold, predicted in rows:
        gold_counts[gold] += 1
        predicted_counts[predicted] += 1
        if gold == predicted:
            true_positive[gold] += 1
    return _macro_f1_from_counts(gold_counts, predicted_counts, true_positive)


def _top_level_metrics(
    examples: list[WordSenseExample],
    predictions: list[SensePrediction],
    graph: WordNetLexicalGraph,
    training_keys: set[tuple[str, str]],
) -> dict[str, Any]:
    total = len(examples)
    if len(examples) != len(predictions):
        raise ValueError("examples and predictions must have equal length")

    answered = 0
    correct = 0
    reciprocal_rank_total = 0.0
    gold_candidate_count = 0
    gold_label_counts: Counter[str] = Counter()
    predicted_label_counts: Counter[str] = Counter()
    true_positive_counts: Counter[str] = Counter()
    pos_counts: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    genre_counts: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    candidate_cache: dict[tuple[str, str], frozenset[str]] = {}

    # One pass over examples replaces a complete scan for every POS and genre.
    for example, prediction in zip(examples, predictions):
        key = example.lemma_key
        candidates = candidate_cache.get(key)
        if candidates is None:
            candidates = frozenset(candidate_synset_ids(
                graph, example.lemma, example.part_of_speech
            ))
            candidate_cache[key] = candidates
        gold_candidate_count += int(example.gold_synset_id in candidates)

        pos_row = pos_counts[example.part_of_speech]
        genre_row = genre_counts[example.genre]
        pos_row[0] += 1
        genre_row[0] += 1

        if prediction.top_synset_id is None:
            continue
        answered += 1
        is_correct = prediction.top_synset_id == example.gold_synset_id
        correct += int(is_correct)
        pos_row[1] += 1
        genre_row[1] += 1
        pos_row[2] += int(is_correct)
        genre_row[2] += int(is_correct)
        gold_label_counts[example.gold_synset_id] += 1
        predicted_label_counts[prediction.top_synset_id] += 1
        if is_correct:
            true_positive_counts[example.gold_synset_id] += 1

        for rank, (synset_id, _) in enumerate(prediction.ranked_synsets, start=1):
            if synset_id == example.gold_synset_id:
                reciprocal_rank_total += 1.0 / rank
                break

    def slice_metrics(counts: dict[str, list[int]]) -> dict[str, Any]:
        return {
            key: {
                "examples": values[0],
                "answered": values[1],
                "coverage": values[1] / values[0] if values[0] else 0.0,
                "top1_accuracy": values[2] / values[1] if values[1] else None,
            }
            for key, values in sorted(counts.items())
        }

    return {
        "examples": total,
        "answered": answered,
        "coverage": answered / total if total else 0.0,
        "top1_accuracy": correct / answered if answered else None,
        "accuracy_over_all_annotations": correct / total if total else 0.0,
        "candidate_sense_coverage": gold_candidate_count / total if total else 0.0,
        "candidate_sense_examples": gold_candidate_count,
        "seen_lemma_pos_examples": sum(example.lemma_key in training_keys for example in examples),
        "unseen_lemma_pos_examples": sum(example.lemma_key not in training_keys for example in examples),
        "mean_reciprocal_rank": reciprocal_rank_total / answered if answered else None,
        "macro_f1": _macro_f1_from_counts(
            gold_label_counts, predicted_label_counts, true_positive_counts
        ),
        "expected_calibration_error": _ece(examples, predictions),
        "by_pos": slice_metrics(pos_counts),
        "by_genre": slice_metrics(genre_counts),
    }


def _development_calibration_folds(
    examples: list[WordSenseExample],
) -> dict[tuple[str, str], int]:
    """Assign stable, genre-stratified source-document folds."""
    documents_by_genre: dict[str, set[str]] = defaultdict(set)
    for example in examples:
        documents_by_genre[example.genre].add(example.document_id)

    assignments: dict[tuple[str, str], int] = {}
    for genre, documents in documents_by_genre.items():
        ordered = sorted(
            documents,
            key=lambda document_id: sha256(
                ("WISE-SemCor-Cal-v2:" + genre + "/" + document_id).encode("utf-8")
            ).digest(),
        )
        for index, document_id in enumerate(ordered):
            assignments[(genre, document_id)] = index % 4
    return assignments


_QUALITY_FEATURE_NAMES = (
    "context_top_probability",
    "context_probability_margin",
    "context_log_probability_margin",
    "mfs_probability",
    "context_agrees_with_mfs",
    "nb_probability",
    "context_agrees_with_nb",
    "predicted_sense_training_share",
    "log_lemma_training_examples",
    "log_predicted_sense_examples",
    "log_context_feature_count",
    "context_seen_in_training_fraction",
    "context_seen_for_predicted_sense_fraction",
    "log_candidate_sense_count",
    "predicted_sense_gloss_overlap",
    "gloss_overlap_margin",
    "predicted_sense_gloss_match_count",
    "predicted_sense_gloss_match_fraction",
    "gloss_best_sense_agreement",
    "best_candidate_gloss_overlap",
    "genre_predicted_sense_share",
    "log_genre_training_examples",
    "log_genre_predicted_sense_examples",
    "genre_context_feature_coverage",
    "genre_predicted_sense_context_coverage",
    "genre_belles_lettres",
    "genre_fiction_adventure",
    "genre_fiction_general",
    "genre_fiction_mystery",
    "genre_fiction_romance",
    "genre_fiction_science",
    "genre_humor",
    "genre_learned",
    "genre_miscellaneous",
    "genre_popular_lore",
    "genre_press_editorial",
    "genre_press_reportage",
    "genre_press_reviews",
    "genre_religion",
    "genre_skill_and_hobbies",
    "pos_noun",
    "pos_verb",
    "pos_adjective",
    "pos_adverb",
    "mfs_agrees_with_nb",
    "all_three_models_agree",
    "context_agrees_with_mfs_only",
    "context_agrees_with_nb_only",
    "context_probability_when_all_agree",
    "mfs_probability_when_context_agrees",
    "nb_probability_when_context_agrees",
    "predicted_sense_share_when_all_agree",
    "context_margin_when_all_agree",
)


def _prediction_quality_features(
    example: WordSenseExample,
    prediction: SensePrediction,
    mfs_prediction: SensePrediction,
    nb_prediction: SensePrediction,
    model: SparseSenseDisambiguator,
    graph: WordNetLexicalGraph,
) -> tuple[float, ...]:
    """Build small, auditable features for estimating prediction correctness."""
    ranked = prediction.ranked_synsets
    top_id = prediction.top_synset_id
    top_probability = ranked[0][1] if ranked else 0.0
    second_probability = ranked[1][1] if len(ranked) > 1 else 0.0
    probability_margin = top_probability - second_probability
    log_probability_margin = min(
        20.0,
        max(-20.0, log(top_probability + 1e-9) - log(second_probability + 1e-9)),
    )

    mfs_probability = float(mfs_prediction.confidence or 0.0)
    nb_probability = float(nb_prediction.confidence or 0.0)
    mfs_agreement = float(
        top_id is not None and top_id == mfs_prediction.top_synset_id
    )
    nb_agreement = float(
        top_id is not None and top_id == nb_prediction.top_synset_id
    )
    mfs_nb_agreement = float(
        mfs_prediction.top_synset_id is not None
        and mfs_prediction.top_synset_id == nb_prediction.top_synset_id
    )
    all_three_agree = float(mfs_agreement and nb_agreement)
    context_mfs_only = float(mfs_agreement and not nb_agreement)
    context_nb_only = float(nb_agreement and not mfs_agreement)

    counts = model.sense_counts.get(example.lemma_key, Counter())
    lemma_total = sum(counts.values())
    top_count = counts.get(top_id, 0) if top_id is not None else 0
    top_share = top_count / lemma_total if lemma_total else 0.0
    sense_context_counts = (
        model.document_feature_counts.get(
            (example.lemma, example.part_of_speech, top_id), Counter()
        )
        if top_id is not None else Counter()
    )
    global_context_counts = model.global_document_feature_counts.get(
        example.lemma_key, Counter()
    )
    context_features = set(example.context_features)
    known_features = sum(global_context_counts.get(feature, 0) > 0 for feature in context_features)
    top_sense_features = sum(
        sense_context_counts.get(feature, 0) > 0 for feature in context_features
    )
    context_count = len(context_features)

    # WordNet gloss evidence is kept as a confidence feature only; it does not
    # replace the trained contextual scorer or make a stand-alone decision.
    gloss_ranking = graph.rank_senses_by_context(
        example.lemma,
        " ".join(example.context_terms),
        example.part_of_speech,
    )
    gloss_scores_by_synset: dict[str, float] = {}
    gloss_matches_by_synset: dict[str, set[str]] = defaultdict(set)
    for candidate in gloss_ranking.candidates:
        synset_id = candidate.sense.synset_id
        gloss_scores_by_synset[synset_id] = max(
            gloss_scores_by_synset.get(synset_id, 0.0),
            candidate.score,
        )
        gloss_matches_by_synset[synset_id].update(candidate.matched_terms)
    gloss_order = sorted(
        gloss_scores_by_synset.items(),
        key=lambda item: (-item[1], item[0]),
    )
    best_gloss_score = gloss_order[0][1] if gloss_order else 0.0
    best_other_gloss_score = max(
        (
            score for synset_id, score in gloss_order
            if synset_id != top_id
        ),
        default=0.0,
    )
    top_gloss_score = gloss_scores_by_synset.get(top_id, 0.0) if top_id else 0.0
    top_gloss_matches = gloss_matches_by_synset.get(top_id, set()) if top_id else set()
    gloss_context_terms = set(example.context_terms)
    top_gloss_match_fraction = (
        len(top_gloss_matches) / len(gloss_context_terms)
        if gloss_context_terms else 0.0
    )
    gloss_best_agreement = float(
        bool(gloss_order) and top_id == gloss_order[0][0]
    )

    genre_key = (example.lemma, example.part_of_speech, example.genre)
    genre_sense_counts = model.genre_sense_counts.get(genre_key, Counter())
    genre_total = model.genre_document_totals.get(genre_key, 0)
    genre_top_count = genre_sense_counts.get(top_id, 0) if top_id else 0
    genre_context_counts = model.genre_feature_counts.get(genre_key, Counter())
    genre_top_context_counts = (
        model.genre_sense_feature_counts.get(
            (*genre_key, top_id), Counter()
        ) if top_id else Counter()
    )
    genre_context_seen = sum(
        genre_context_counts.get(feature, 0) > 0
        for feature in context_features
    )
    genre_top_context_seen = sum(
        genre_top_context_counts.get(feature, 0) > 0
        for feature in context_features
    )
    genre_feature_coverage = (
        genre_context_seen / context_count if context_count else 0.0
    )
    genre_sense_context_coverage = (
        genre_top_context_seen / genre_context_seen
        if genre_context_seen else 0.0
    )

    return (
        float(top_probability),
        float(probability_margin),
        float(log_probability_margin),
        mfs_probability,
        mfs_agreement,
        nb_probability,
        nb_agreement,
        float(top_share),
        log(1.0 + lemma_total),
        log(1.0 + top_count),
        log(1.0 + context_count),
        known_features / context_count if context_count else 0.0,
        top_sense_features / known_features if known_features else 0.0,
        log(1.0 + len(ranked)),
        float(top_gloss_score),
        float(top_gloss_score - best_other_gloss_score),
        float(len(top_gloss_matches)),
        float(top_gloss_match_fraction),
        gloss_best_agreement,
        float(best_gloss_score),
        genre_top_count / genre_total if genre_total else 0.0,
        log(1.0 + genre_total),
        log(1.0 + genre_top_count),
        genre_feature_coverage,
        genre_sense_context_coverage,
        *(float(example.genre == genre) for genre in (
            "belles_lettres",
            "fiction_adventure",
            "fiction_general",
            "fiction_mystery",
            "fiction_romance",
            "fiction_science",
            "humor",
            "learned",
            "miscellaneous",
            "popular_lore",
            "press_editorial",
            "press_reportage",
            "press_reviews",
            "religion",
            "skill_and_hobbies",
        )),
        float(example.part_of_speech == "n"),
        float(example.part_of_speech == "v"),
        float(example.part_of_speech == "a"),
        float(example.part_of_speech == "r"),
        mfs_nb_agreement,
        all_three_agree,
        context_mfs_only,
        context_nb_only,
        top_probability * all_three_agree,
        mfs_probability * mfs_agreement,
        nb_probability * nb_agreement,
        top_share * all_three_agree,
        probability_margin * all_three_agree,
    )


@dataclass
class SelectiveCorrectnessCalibrator:
    """L2-regularized logistic model for ranking likely-correct predictions."""

    learning_rate: float = 0.15
    l2: float = 0.02
    epochs: int = 90
    means: list[float] | None = None
    scales: list[float] | None = None
    weights: list[float] | None = None
    bias: float = 0.0
    training_examples: int = 0
    positive_rate: float = 0.0

    def fit(
        self,
        features: list[tuple[float, ...]],
        labels: list[int],
    ) -> dict[str, Any]:
        if not features or len(features) != len(labels):
            raise ValueError("calibrator features and labels must be non-empty and aligned")
        width = len(features[0])
        if width == 0 or any(len(row) != width for row in features):
            raise ValueError("calibrator feature rows must have a consistent non-zero width")
        if any(label not in (0, 1) for label in labels):
            raise ValueError("calibrator labels must be binary")

        count = len(features)
        self.means = [
            sum(row[column] for row in features) / count
            for column in range(width)
        ]
        variances = [
            sum((row[column] - self.means[column]) ** 2 for row in features) / count
            for column in range(width)
        ]
        self.scales = [
            max(variances[column] ** 0.5, 1e-6)
            for column in range(width)
        ]
        standardized = [
            tuple(
                (row[column] - self.means[column]) / self.scales[column]
                for column in range(width)
            )
            for row in features
        ]

        self.positive_rate = sum(labels) / count
        bounded_rate = min(1.0 - 1e-6, max(1e-6, self.positive_rate))
        self.bias = log(bounded_rate / (1.0 - bounded_rate))
        self.weights = [0.0] * width

        for _ in range(self.epochs):
            gradients = [0.0] * width
            bias_gradient = 0.0
            for row, label in zip(standardized, labels):
                score = self.bias + sum(
                    weight * value for weight, value in zip(self.weights, row)
                )
                if score >= 0.0:
                    probability = 1.0 / (1.0 + exp(-min(score, 60.0)))
                else:
                    exp_score = exp(max(score, -60.0))
                    probability = exp_score / (1.0 + exp_score)
                error = probability - label
                bias_gradient += error
                for column, value in enumerate(row):
                    gradients[column] += error * value

            inverse_count = 1.0 / count
            self.bias -= self.learning_rate * bias_gradient * inverse_count
            for column in range(width):
                gradient = gradients[column] * inverse_count + self.l2 * self.weights[column]
                self.weights[column] -= self.learning_rate * gradient

        self.training_examples = count
        return {
            "training_examples": count,
            "positive_rate": self.positive_rate,
            "feature_count": width,
            "epochs": self.epochs,
            "learning_rate": self.learning_rate,
            "l2": self.l2,
        }

    def predict_proba(
        self,
        features: list[tuple[float, ...]],
    ) -> list[float]:
        if self.means is None or self.scales is None or self.weights is None:
            raise RuntimeError("correctness calibrator has not been fitted")
        probabilities: list[float] = []
        for row in features:
            if len(row) != len(self.weights):
                raise ValueError("prediction feature width differs from calibrator training width")
            score = self.bias + sum(
                self.weights[column]
                * ((row[column] - self.means[column]) / self.scales[column])
                for column in range(len(row))
            )
            if score >= 0.0:
                probability = 1.0 / (1.0 + exp(-min(score, 60.0)))
            else:
                exp_score = exp(max(score, -60.0))
                probability = exp_score / (1.0 + exp_score)
            probabilities.append(probability)
        return probabilities

    def report(self) -> dict[str, Any]:
        if self.weights is None:
            raise RuntimeError("correctness calibrator has not been fitted")
        return {
            "method": "L2-regularized logistic correctness estimator",
            "trained_on": "development_calibrator_partition_only",
            "training_examples": self.training_examples,
            "positive_rate": self.positive_rate,
            "feature_names": list(_QUALITY_FEATURE_NAMES),
            "weights": list(self.weights),
            "bias": self.bias,
            "learning_rate": self.learning_rate,
            "l2": self.l2,
            "epochs": self.epochs,
        }


@dataclass
class DecisionTreeCorrectnessCalibrator:
    """Small CART model for nonlinear prediction-correctness ranking."""

    max_depth: int = 4
    min_samples_leaf: int = 350
    quantile_bins: int = 7
    min_gain: float = 0.0002
    prior_strength: float = 100.0
    root: dict[str, Any] | None = None
    global_rate: float = 0.0
    training_examples: int = 0
    feature_count: int = 0
    node_count: int = 0
    leaf_count: int = 0
    achieved_depth: int = 0

    @staticmethod
    def _gini(positive: int, count: int) -> float:
        if count <= 0:
            return 0.0
        rate = positive / count
        return 2.0 * rate * (1.0 - rate)

    def fit(
        self,
        features: list[tuple[float, ...]],
        labels: list[int],
    ) -> dict[str, Any]:
        if not features or len(features) != len(labels):
            raise ValueError("tree calibrator features and labels must be non-empty and aligned")
        width = len(features[0])
        if width == 0 or any(len(row) != width for row in features):
            raise ValueError("tree calibrator feature rows must have a consistent non-zero width")
        if any(label not in (0, 1) for label in labels):
            raise ValueError("tree calibrator labels must be binary")
        if self.min_samples_leaf < 2 or self.max_depth < 1 or self.quantile_bins < 1:
            raise ValueError("tree calibrator depth, leaf support and quantile bins must be positive")

        self.training_examples = len(features)
        self.feature_count = width
        self.global_rate = sum(labels) / len(labels)
        minimum_leaf = self.min_samples_leaf
        prior_strength = self.prior_strength

        def build(indices: list[int], depth: int) -> dict[str, Any]:
            count = len(indices)
            positive = sum(labels[index] for index in indices)
            probability = (
                positive + prior_strength * self.global_rate
            ) / (count + prior_strength)
            leaf = {
                "probability": probability,
                "support": count,
                "observed_accuracy": positive / count if count else 0.0,
            }
            self.achieved_depth = max(self.achieved_depth, depth)
            if (
                depth >= self.max_depth
                or count < 2 * minimum_leaf
                or positive == 0
                or positive == count
            ):
                self.leaf_count += 1
                return leaf

            parent_impurity = self._gini(positive, count)
            best_gain = self.min_gain
            best_split: tuple[int, float, list[int], list[int]] | None = None

            for feature_index in range(width):
                ordered = sorted(
                    indices,
                    key=lambda index: (features[index][feature_index], index),
                )
                size = len(ordered)
                candidate_positions = {
                    max(minimum_leaf, min(size - minimum_leaf, size * q // (self.quantile_bins + 1)))
                    for q in range(1, self.quantile_bins + 1)
                }
                prefix_positive = 0
                candidate_position_set = candidate_positions
                for position in range(1, size):
                    prefix_positive += labels[ordered[position - 1]]
                    if position not in candidate_position_set:
                        continue
                    left_value = features[ordered[position - 1]][feature_index]
                    right_value = features[ordered[position]][feature_index]
                    if left_value >= right_value:
                        continue
                    right_count = size - position
                    left_impurity = self._gini(prefix_positive, position)
                    right_impurity = self._gini(positive - prefix_positive, right_count)
                    gain = parent_impurity - (
                        position / size * left_impurity
                        + right_count / size * right_impurity
                    )
                    if gain > best_gain:
                        threshold = (left_value + right_value) / 2.0
                        best_gain = gain
                        best_split = (feature_index, threshold, ordered[:position], ordered[position:])

            if best_split is None:
                self.leaf_count += 1
                return leaf

            feature_index, threshold, left_indices, right_indices = best_split
            self.node_count += 1
            return {
                "feature_index": feature_index,
                "threshold": threshold,
                "support": count,
                "gain": best_gain,
                "left": build(left_indices, depth + 1),
                "right": build(right_indices, depth + 1),
            }

        self.node_count = 0
        self.leaf_count = 0
        self.achieved_depth = 0
        self.root = build(list(range(len(features))), 0)
        return {
            "training_examples": self.training_examples,
            "positive_rate": self.global_rate,
            "feature_count": self.feature_count,
            "node_count": self.node_count,
            "leaf_count": self.leaf_count,
            "max_depth": self.achieved_depth,
            "min_samples_leaf": self.min_samples_leaf,
            "quantile_bins": self.quantile_bins,
            "min_gain": self.min_gain,
        }

    def predict_proba(
        self,
        features: list[tuple[float, ...]],
    ) -> list[float]:
        if self.root is None:
            raise RuntimeError("tree correctness calibrator has not been fitted")
        probabilities: list[float] = []
        for row in features:
            if len(row) != self.feature_count:
                raise ValueError("tree prediction feature width differs from calibrator training width")
            node = self.root
            while "feature_index" in node:
                feature_index = node["feature_index"]
                node = (
                    node["left"]
                    if row[feature_index] <= node["threshold"]
                    else node["right"]
                )
            probabilities.append(float(node["probability"]))
        return probabilities

    def report(self) -> dict[str, Any]:
        if self.root is None:
            raise RuntimeError("tree correctness calibrator has not been fitted")
        return {
            "method": "depth-limited CART correctness estimator",
            "trained_on": "development_calibration_population_only",
            "training_examples": self.training_examples,
            "positive_rate": self.global_rate,
            "feature_names": list(_QUALITY_FEATURE_NAMES),
            "node_count": self.node_count,
            "leaf_count": self.leaf_count,
            "max_depth": self.achieved_depth,
            "min_samples_leaf": self.min_samples_leaf,
            "quantile_bins": self.quantile_bins,
            "min_gain": self.min_gain,
            "tree": self.root,
        }


@dataclass
class HybridCorrectnessCalibrator:
    """Average logistic and shallow-tree correctness estimates."""

    logistic: SelectiveCorrectnessCalibrator = field(
        default_factory=SelectiveCorrectnessCalibrator
    )
    tree: DecisionTreeCorrectnessCalibrator = field(
        default_factory=DecisionTreeCorrectnessCalibrator
    )
    tree_weight: float = 0.5

    def fit(
        self,
        features: list[tuple[float, ...]],
        labels: list[int],
    ) -> dict[str, Any]:
        if not 0.0 <= self.tree_weight <= 1.0:
            raise ValueError("tree_weight must be between 0 and 1")
        logistic_stats = self.logistic.fit(features, labels)
        tree_stats = self.tree.fit(features, labels)
        return {
            "training_examples": len(features),
            "tree_weight": self.tree_weight,
            "logistic": logistic_stats,
            "tree": tree_stats,
        }

    def predict_proba(
        self,
        features: list[tuple[float, ...]],
    ) -> list[float]:
        logistic_probabilities = self.logistic.predict_proba(features)
        tree_probabilities = self.tree.predict_proba(features)
        return [
            (1.0 - self.tree_weight) * logistic_probability
            + self.tree_weight * tree_probability
            for logistic_probability, tree_probability in zip(
                logistic_probabilities, tree_probabilities
            )
        ]

    def report(self) -> dict[str, Any]:
        return {
            "method": "hybrid logistic and depth-limited CART correctness estimator",
            "trained_on": "development_calibration_population_only",
            "tree_weight": self.tree_weight,
            "logistic": self.logistic.report(),
            "tree": self.tree.report(),
        }


@dataclass
class PartOfSpeechCorrectnessCalibrator:
    """Fit separate correctness estimators when a POS slice has enough support.

    A pooled estimator is retained as a fallback for rare or unseen POS tags.
    The wrapper exposes separate logistic and tree probabilities so blend
    weights can be selected with document-level out-of-fold development data.
    """

    minimum_examples: int = 500
    fallback: HybridCorrectnessCalibrator = field(
        default_factory=HybridCorrectnessCalibrator
    )
    by_pos: dict[str, HybridCorrectnessCalibrator] = field(default_factory=dict)
    pos_examples: dict[str, int] = field(default_factory=dict)
    training_examples: int = 0

    def fit(
        self,
        features: list[tuple[float, ...]],
        labels: list[int],
        part_of_speech_tags: list[str],
    ) -> dict[str, Any]:
        if not features or len(features) != len(labels) or len(features) != len(part_of_speech_tags):
            raise ValueError("POS calibrator features, labels and tags must be non-empty and aligned")
        if self.minimum_examples < 2:
            raise ValueError("minimum_examples must be at least two")
        self.training_examples = len(features)
        self.fallback.fit(features, labels)
        self.by_pos = {}
        self.pos_examples = {}
        fit_stats: dict[str, Any] = {}
        for part_of_speech in ("n", "v", "a", "r"):
            indices = [
                index for index, tag in enumerate(part_of_speech_tags)
                if tag == part_of_speech
            ]
            self.pos_examples[part_of_speech] = len(indices)
            if len(indices) < self.minimum_examples:
                continue
            calibrator = HybridCorrectnessCalibrator()
            fit_stats[part_of_speech] = calibrator.fit(
                [features[index] for index in indices],
                [labels[index] for index in indices],
            )
            self.by_pos[part_of_speech] = calibrator
        return {
            "training_examples": self.training_examples,
            "minimum_examples_per_pos": self.minimum_examples,
            "pooled_fallback_fit": self.fallback.logistic.training_examples,
            "pos_examples": dict(self.pos_examples),
            "pos_fit_stats": fit_stats,
        }

    def predict_components(
        self,
        features: list[tuple[float, ...]],
        part_of_speech_tags: list[str],
    ) -> tuple[list[float], list[float]]:
        if len(features) != len(part_of_speech_tags):
            raise ValueError("POS calibrator prediction features and tags must be aligned")
        logistic_probabilities = [0.0] * len(features)
        tree_probabilities = [0.0] * len(features)
        groups: dict[str, list[int]] = defaultdict(list)
        for index, part_of_speech in enumerate(part_of_speech_tags):
            groups[part_of_speech].append(index)
        for part_of_speech, indices in groups.items():
            calibrator = self.by_pos.get(part_of_speech, self.fallback)
            rows = [features[index] for index in indices]
            logistic = calibrator.logistic.predict_proba(rows)
            tree = calibrator.tree.predict_proba(rows)
            for index, probability in zip(indices, logistic):
                logistic_probabilities[index] = probability
            for index, probability in zip(indices, tree):
                tree_probabilities[index] = probability
        return logistic_probabilities, tree_probabilities

    def predict_proba(
        self,
        features: list[tuple[float, ...]],
        part_of_speech_tags: list[str],
        *,
        tree_weight: float,
    ) -> list[float]:
        if not 0.0 <= tree_weight <= 1.0:
            raise ValueError("tree_weight must be between 0 and 1")
        logistic, tree = self.predict_components(features, part_of_speech_tags)
        return [
            (1.0 - tree_weight) * logistic_probability
            + tree_weight * tree_probability
            for logistic_probability, tree_probability in zip(logistic, tree)
        ]

    def report(self) -> dict[str, Any]:
        return {
            "method": "part-of-speech-conditioned hybrid correctness estimators",
            "trained_on": "development_calibration_population_only",
            "training_examples": self.training_examples,
            "minimum_examples_per_pos": self.minimum_examples,
            "pos_examples": dict(self.pos_examples),
            "pooled_fallback": self.fallback.report(),
            "by_pos": {
                part_of_speech: calibrator.report()
                for part_of_speech, calibrator in sorted(self.by_pos.items())
            },
        }


def _batched_pos_correctness_probabilities(
    calibrator: PartOfSpeechCorrectnessCalibrator,
    features: list[tuple[float, ...]],
    examples: list[WordSenseExample],
    *,
    tree_weight: float,
    batch_size: int = 2048,
) -> list[float]:
    """Predict POS-conditioned confidence in bounded batches."""
    if len(features) != len(examples):
        raise ValueError("calibration features and examples must be aligned")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    probabilities: list[float] = []
    for start in range(0, len(features), batch_size):
        end = min(len(features), start + batch_size)
        batch_tags = [example.part_of_speech for example in examples[start:end]]
        probabilities.extend(
            calibrator.predict_proba(
                features[start:end],
                batch_tags,
                tree_weight=tree_weight,
            )
        )
    return probabilities


def _with_confidence(
    predictions: list[SensePrediction],
    probabilities: list[float],
) -> list[SensePrediction]:
    if len(predictions) != len(probabilities):
        raise ValueError("predictions and calibrated probabilities must be aligned")
    return [
        replace(prediction, confidence=probability)
        for prediction, probability in zip(predictions, probabilities)
    ]


def evaluate_methods(
    train: list[WordSenseExample],
    dev: list[WordSenseExample],
    test: list[WordSenseExample],
    graph: WordNetLexicalGraph,
    *,
    target_precision: float = 0.90,
    target_coverage: float = 0.50,
) -> dict[str, Any]:
    """Select the scorer, fit a correctness estimator and set its threshold on separate dev documents."""
    timings: dict[str, float] = {}
    phase_started = perf_counter()
    model = SparseSenseDisambiguator()
    fit_stats = model.fit(train, graph)
    timings["training"] = perf_counter() - phase_started
    print(
        f"[semcor-wsd] model trained on {fit_stats.get('training_annotations_used', 0)} "
        f"annotations in {timings['training']:.2f}s",
        flush=True,
    )

    partitions: dict[str, list[WordSenseExample]] = {
        "selection": [],
        "calibrator_population": [],
    }
    document_folds = _development_calibration_folds(dev)
    for example in dev:
        fold = document_folds[(example.genre, example.document_id)]
        name = "selection" if fold == 0 else "calibrator_population"
        partitions[name].append(example)
    if any(not rows for rows in partitions.values()):
        raise ValueError("document-level development calibration partition is empty")

    selection_dev = partitions["selection"]
    calibrator_dev = partitions["calibrator_population"]
    calibrator_folds = sorted({
        document_folds[(example.genre, example.document_id)]
        for example in calibrator_dev
    })
    if len(calibrator_folds) < 2:
        raise ValueError("at least two development calibration folds are required")

    phase_started = perf_counter()
    mfs_selection_predictions = [
        model.predict(example, graph, method="mfs")
        for example in selection_dev
    ]
    mfs_selection_metrics = _top_level_metrics(
        selection_dev, mfs_selection_predictions, graph, model.training_keys
    )
    mfs_selection_accuracy = mfs_selection_metrics["top1_accuracy"] or 0.0
    timings["mfs_selection_scoring"] = perf_counter() - phase_started

    # The base scorer is selected only on the 60% document-level selection fold.
    configurations = [
        {
            "feature_alpha": feature_alpha,
            "prior_weight": prior_weight,
            "context_scale": context_scale,
            "word_weight": 0.65,
            "position_weight": 1.25,
            "pos_weight": 0.75,
            "wide_context_weight": wide_context_weight,
            "syntactic_weight": syntactic_weight,
            "semantic_weight": semantic_weight,
        }
        for feature_alpha in (0.25, 1.0)
        for prior_weight in (0.75, 1.25)
        for context_scale in (0.03, 0.3)
        for wide_context_weight in (0.0, 0.5)
        for syntactic_weight in (0.0, 0.75, 1.5)
        for semantic_weight in (0.0, 1.0, 2.0)
    ]
    selection_trials: list[dict[str, Any]] = []
    selected: dict[str, Any] | None = None
    selected_rank: tuple[float, float, float, float] | None = None
    phase_started = perf_counter()
    print(
        f"[semcor-wsd] tuning {len(configurations)} symbolic-context scoring configurations "
        f"on {len(selection_dev)} selection-partition examples",
        flush=True,
    )
    for parameters in configurations:
        predictions = [
            model.predict(
                example,
                graph,
                method="contextual_log_odds",
                **parameters,
            )
            for example in selection_dev
        ]
        metrics = _top_level_metrics(
            selection_dev, predictions, graph, model.training_keys
        )
        accuracy = metrics["top1_accuracy"] or 0.0
        verb_accuracy = (
            metrics.get("by_pos", {}).get("v", {}).get("top1_accuracy") or 0.0
        )
        pos_accuracies = [
            row["top1_accuracy"]
            for row in metrics.get("by_pos", {}).values()
            if row.get("top1_accuracy") is not None
        ]
        macro_pos_accuracy = (
            sum(pos_accuracies) / len(pos_accuracies) if pos_accuracies else 0.0
        )
        beats_mfs = accuracy > mfs_selection_accuracy + 1e-12
        rank = (
            float(beats_mfs), float(verb_accuracy),
            float(macro_pos_accuracy), float(accuracy),
        )
        selection_trials.append({
            "parameters": dict(parameters),
            "development_top1_accuracy": accuracy,
            "development_verb_top1_accuracy": verb_accuracy,
            "development_macro_pos_accuracy": macro_pos_accuracy,
            "development_beats_mfs": beats_mfs,
        })
        if selected_rank is None or rank > selected_rank:
            selected_rank = rank
            selected = dict(parameters)

    timings["log_odds_dev_tuning"] = perf_counter() - phase_started
    if selected is None:
        raise RuntimeError("contextual log-odds model selection produced no configuration")

    print(
        "[semcor-wsd] selected contextual_log_odds: "
        f"selection-partition top1="
        f"{max(trial['development_top1_accuracy'] for trial in selection_trials):.4f}, "
        f"MFS={mfs_selection_accuracy:.4f}",
        flush=True,
    )

    # Ablate role evidence on the held-out development selection documents only.
    role_relation_trials: list[dict[str, Any]] = []
    role_phase_started = perf_counter()
    base_role_predictions = [
        model.predict(
            example, graph, method="contextual_log_odds",
            **{**selected, "role_relation_weight": 0.0},
        )
        for example in selection_dev
    ]
    base_role_metrics = _top_level_metrics(
        selection_dev, base_role_predictions, graph, model.training_keys
    )
    base_accuracy = base_role_metrics["top1_accuracy"] or 0.0
    base_mrr = base_role_metrics.get("mean_reciprocal_rank") or 0.0
    base_verb_examples = [
        example for example in selection_dev
        if example.part_of_speech == "v"
    ]
    base_verb_predictions = [
        prediction for example, prediction in zip(selection_dev, base_role_predictions)
        if example.part_of_speech == "v"
    ]
    base_verb_mrr = _mean_reciprocal_rank(
        base_verb_examples, base_verb_predictions
    ) or 0.0
    del base_verb_examples, base_verb_predictions
    base_verb_accuracy = (
        base_role_metrics.get("by_pos", {}).get("v", {}).get("top1_accuracy") or 0.0
    )
    base_pos = [
        row["top1_accuracy"] for row in base_role_metrics.get("by_pos", {}).values()
        if row.get("top1_accuracy") is not None
    ]
    base_macro_pos = sum(base_pos) / len(base_pos) if base_pos else 0.0
    del base_role_predictions, base_role_metrics, base_pos
    selected_role_relation_weight = 0.0
    selected_role_rank = (
        float(base_accuracy > mfs_selection_accuracy + 1e-12),
        float(base_mrr), float(base_verb_mrr),
        float(base_verb_accuracy), float(base_macro_pos), float(base_accuracy),
    )
    role_relation_trials.append({
        "weight": 0.0,
        "development_top1_accuracy": base_accuracy,
        "development_mrr": base_mrr,
        "development_verb_mrr": base_verb_mrr,
        "development_verb_top1_accuracy": base_verb_accuracy,
        "development_macro_pos_accuracy": base_macro_pos,
        "beats_mfs": base_accuracy > mfs_selection_accuracy + 1e-12,
        "non_degrading_vs_base": True,
    })
    for role_weight in (0.25, 0.5, 1.0, 2.0):
        role_predictions = [
            model.predict(
                example, graph, method="contextual_log_odds",
                **{**selected, "role_relation_weight": role_weight},
            )
            for example in selection_dev
        ]
        role_metrics = _top_level_metrics(
            selection_dev, role_predictions, graph, model.training_keys
        )
        accuracy = role_metrics["top1_accuracy"] or 0.0
        mrr = role_metrics.get("mean_reciprocal_rank") or 0.0
        verb_examples = [
            example for example in selection_dev
            if example.part_of_speech == "v"
        ]
        verb_predictions = [
            prediction for example, prediction in zip(selection_dev, role_predictions)
            if example.part_of_speech == "v"
        ]
        verb_mrr = _mean_reciprocal_rank(verb_examples, verb_predictions) or 0.0
        del verb_examples, verb_predictions
        verb_accuracy = (
            role_metrics.get("by_pos", {}).get("v", {}).get("top1_accuracy") or 0.0
        )
        pos_accuracies = [
            row["top1_accuracy"] for row in role_metrics.get("by_pos", {}).values()
            if row.get("top1_accuracy") is not None
        ]
        macro_pos_accuracy = sum(pos_accuracies) / len(pos_accuracies) if pos_accuracies else 0.0
        beats_mfs = accuracy > mfs_selection_accuracy + 1e-12
        non_degrading = accuracy + 1e-12 >= base_accuracy
        rank = (
            float(beats_mfs and non_degrading), float(mrr), float(verb_mrr),
            float(verb_accuracy), float(macro_pos_accuracy), float(accuracy),
        )
        role_relation_trials.append({
            "weight": role_weight,
            "development_top1_accuracy": accuracy,
            "development_mrr": mrr,
            "development_mrr_change_vs_base": mrr - base_mrr,
            "development_verb_mrr": verb_mrr,
            "development_verb_top1_accuracy": verb_accuracy,
            "development_macro_pos_accuracy": macro_pos_accuracy,
            "beats_mfs": beats_mfs,
            "non_degrading_vs_base": non_degrading,
        })
        if beats_mfs and non_degrading and rank > selected_role_rank:
            selected_role_rank = rank
            selected_role_relation_weight = role_weight
        del role_predictions, role_metrics, pos_accuracies

    if selected_role_relation_weight == 0.0 and hasattr(
        graph, "_wise_verb_role_relation_index"
    ):
        delattr(graph, "_wise_verb_role_relation_index")
    role_evidence_diagnostics = _verb_role_relation_diagnostics(
        graph, selection_dev, model, selected
    )
    selected = {**selected, "role_relation_weight": selected_role_relation_weight}
    timings["role_relation_dev_ablation"] = perf_counter() - role_phase_started
    role_index_stats = getattr(graph, "_wise_verb_role_relation_stats", {})
    print(
        "[semcor-wsd] role index: "
        f"recognized={role_index_stats.get('recognized_role_edges', 0)} "
        f"indexed={role_index_stats.get('indexed_edges', 0)} "
        f"by_level={role_index_stats.get('by_level', {})} "
        f"by_direction={role_index_stats.get('by_direction', {})}",
        flush=True,
    )
    print(
        "[semcor-wsd] role evidence: "
        f"verb_examples={role_evidence_diagnostics['verb_examples']} "
        f"with_features={role_evidence_diagnostics['verb_examples_with_role_features']} "
        f"matched={role_evidence_diagnostics['examples_with_candidate_role_match']} "
        f"discriminative={role_evidence_diagnostics['examples_with_discriminative_candidate_scores']}",
        flush=True,
    )
    print(
        "[semcor-wsd] role-relation weight selected="
        f"{selected_role_relation_weight:.2f} using development selection only",
        flush=True,
    )

    # Build correctness features on development documents outside the model-selection fold.
    # Each threshold-validation score will be produced by a calibrator trained on
    # other calibration documents (document-level out-of-fold calibration).
    phase_started = perf_counter()
    calibrator_base_predictions = [
        model.predict(example, graph, method="contextual_log_odds", **selected)
        for example in calibrator_dev
    ]
    calibrator_mfs_predictions = [
        model.predict(example, graph, method="mfs")
        for example in calibrator_dev
    ]
    calibrator_nb_predictions = [
        model.predict(example, graph, method="contextual_nb")
        for example in calibrator_dev
    ]
    calibrator_features = [
        _prediction_quality_features(example, prediction, mfs, nb, model, graph)
        for example, prediction, mfs, nb in zip(
            calibrator_dev,
            calibrator_base_predictions,
            calibrator_mfs_predictions,
            calibrator_nb_predictions,
        )
    ]
    calibrator_labels = [
        int(prediction.top_synset_id == example.gold_synset_id)
        for example, prediction in zip(calibrator_dev, calibrator_base_predictions)
    ]
    calibrator_fold_ids = [
        document_folds[(example.genre, example.document_id)]
        for example in calibrator_dev
    ]

    oof_logistic_probabilities = [0.0] * len(calibrator_dev)
    oof_tree_probabilities = [0.0] * len(calibrator_dev)
    oof_pos_logistic_probabilities = [0.0] * len(calibrator_dev)
    oof_pos_tree_probabilities = [0.0] * len(calibrator_dev)
    crossfit_folds: list[dict[str, Any]] = []
    for heldout_fold in calibrator_folds:
        fit_indices = [
            index for index, fold in enumerate(calibrator_fold_ids)
            if fold != heldout_fold
        ]
        heldout_indices = [
            index for index, fold in enumerate(calibrator_fold_ids)
            if fold == heldout_fold
        ]
        if not fit_indices or not heldout_indices:
            continue
        fold_calibrator = HybridCorrectnessCalibrator()
        fold_fit_stats = fold_calibrator.fit(
            [calibrator_features[index] for index in fit_indices],
            [calibrator_labels[index] for index in fit_indices],
        )
        fold_pos_calibrator = PartOfSpeechCorrectnessCalibrator()
        fold_pos_fit_stats = fold_pos_calibrator.fit(
            [calibrator_features[index] for index in fit_indices],
            [calibrator_labels[index] for index in fit_indices],
            [calibrator_dev[index].part_of_speech for index in fit_indices],
        )
        heldout_features = [
            calibrator_features[index] for index in heldout_indices
        ]
        heldout_pos_tags = [
            calibrator_dev[index].part_of_speech for index in heldout_indices
        ]
        fold_logistic_probabilities = fold_calibrator.logistic.predict_proba(
            heldout_features
        )
        fold_tree_probabilities = fold_calibrator.tree.predict_proba(
            heldout_features
        )
        fold_pos_logistic_probabilities, fold_pos_tree_probabilities = (
            fold_pos_calibrator.predict_components(heldout_features, heldout_pos_tags)
        )
        for index, probability in zip(heldout_indices, fold_pos_logistic_probabilities):
            oof_pos_logistic_probabilities[index] = probability
        for index, probability in zip(heldout_indices, fold_pos_tree_probabilities):
            oof_pos_tree_probabilities[index] = probability
        for index, probability in zip(
            heldout_indices, fold_logistic_probabilities
        ):
            oof_logistic_probabilities[index] = probability
        for index, probability in zip(
            heldout_indices, fold_tree_probabilities
        ):
            oof_tree_probabilities[index] = probability
        fit_documents = {
            (calibrator_dev[index].genre, calibrator_dev[index].document_id)
            for index in fit_indices
        }
        heldout_documents = {
            (calibrator_dev[index].genre, calibrator_dev[index].document_id)
            for index in heldout_indices
        }
        crossfit_folds.append({
            "heldout_fold": heldout_fold,
            "fit_examples": len(fit_indices),
            "fit_documents": len(fit_documents),
            "heldout_examples": len(heldout_indices),
            "heldout_documents": len(heldout_documents),
            "documents_disjoint": fit_documents.isdisjoint(heldout_documents),
            "fit_stats": fold_fit_stats,
            "pos_fit_stats": fold_pos_fit_stats,
        })
        del (
            fold_calibrator, fold_pos_calibrator, fit_indices, heldout_indices,
            heldout_features, heldout_pos_tags, fold_logistic_probabilities,
            fold_tree_probabilities, fold_pos_logistic_probabilities,
            fold_pos_tree_probabilities, fit_documents, heldout_documents,
        )

    if len(crossfit_folds) < 2 or any(
        not fold["documents_disjoint"] for fold in crossfit_folds
    ):
        raise RuntimeError("development correctness cross-fitting failed document-disjoint checks")

    # Select the logistic/tree blend using only document-level OOF
    # development predictions. The frozen test documents never participate.
    blend_trials: list[dict[str, Any]] = []
    selected_tree_weight: float | None = None
    selected_calibration_mode: str | None = None
    selected_calibration: dict[str, Any] | None = None
    selected_oof_probabilities: list[float] = []
    selected_blend_rank: tuple[float, float, float, float] | None = None
    calibration_oof_components = {
        "pooled": (oof_logistic_probabilities, oof_tree_probabilities),
        "part_of_speech": (
            oof_pos_logistic_probabilities,
            oof_pos_tree_probabilities,
        ),
    }
    for calibration_mode, (logistic_oof, tree_oof) in calibration_oof_components.items():
        for tree_weight in (0.0, 0.25, 0.5, 0.75, 1.0):
            blend_probabilities = [
                (1.0 - tree_weight) * logistic_probability
                + tree_weight * tree_probability
                for logistic_probability, tree_probability in zip(
                    logistic_oof, tree_oof
                )
            ]
            blend_predictions = _with_confidence(
                calibrator_base_predictions, blend_probabilities
            )
            blend_calibration = choose_precision_threshold(
                calibrator_dev,
                blend_predictions,
                target_precision=target_precision,
                minimum_coverage=target_coverage,
            )
            best_precision = blend_calibration.get(
                "best_precision_at_required_coverage"
            )
            best_coverage = (
                blend_calibration.get("best_effort", {}).get("coverage", 0.0)
                if isinstance(blend_calibration.get("best_effort"), dict)
                else 0.0
            )
            # Prefer pooled calibration on an exact tie to avoid unnecessary
            # specialization when it provides no validation benefit.
            rank = (
                float(blend_calibration["target_met"]),
                float(best_precision if best_precision is not None else -1.0),
                -abs(best_coverage - target_coverage),
                float(calibration_mode == "pooled"),
            )
            blend_trials.append({
                "calibration_mode": calibration_mode,
                "tree_weight": tree_weight,
                "logistic_weight": 1.0 - tree_weight,
                "target_met": blend_calibration["target_met"],
                "best_precision_at_required_coverage": best_precision,
                "best_effort": blend_calibration.get("best_effort"),
            })
            if selected_blend_rank is None or rank > selected_blend_rank:
                selected_blend_rank = rank
                selected_calibration_mode = calibration_mode
                selected_tree_weight = tree_weight
                selected_calibration = blend_calibration
                selected_oof_probabilities = blend_probabilities

    if selected_tree_weight is None or selected_calibration is None:
        raise RuntimeError("no correctness-calibrator blend was selected")
    del calibration_oof_components, blend_probabilities, blend_predictions, blend_calibration

    # The deployable correctness model uses every calibration-population row;
    # its blend weight and threshold were selected using only OOF dev scores.
    if selected_calibration_mode == "part_of_speech":
        correctness_calibrator = PartOfSpeechCorrectnessCalibrator()
        calibrator_fit_stats = correctness_calibrator.fit(
            calibrator_features,
            calibrator_labels,
            [example.part_of_speech for example in calibrator_dev],
        )
    else:
        correctness_calibrator = HybridCorrectnessCalibrator(
            tree_weight=selected_tree_weight
        )
        calibrator_fit_stats = correctness_calibrator.fit(
            calibrator_features, calibrator_labels
        )
    timings["correctness_calibrator_crossfit_and_fit"] = perf_counter() - phase_started

    # Compute non-overlapping document counts for the report.
    def document_count(rows: list[WordSenseExample]) -> int:
        return len({(row.genre, row.document_id) for row in rows})

    calibrator_report = {
        **correctness_calibrator.report(),
        "trained_on": "development_calibration_population_only",
        "development_partitioning": {
            "selection_examples": len(selection_dev),
            "selection_documents": document_count(selection_dev),
            "calibrator_fit_examples": len(calibrator_dev),
            "calibrator_fit_documents": document_count(calibrator_dev),
            "threshold_validation_examples": len(calibrator_dev),
            "threshold_validation_documents": document_count(calibrator_dev),
            "document_disjoint": True,
            "fold_scheme": (
                "four folds stratified within genre; fold 0 for base model selection; "
                "folds 1-3 for correctness calibration with document-level out-of-fold "
                "threshold validation across the full calibration population"
            ),
            "test_examples_used": 0,
            "test_documents_used": 0,
        },
        "fit_stats": calibrator_fit_stats,
        "crossfit_folds": crossfit_folds,
        "blend_selection": {
            "selected_calibration_mode": selected_calibration_mode,
            "selected_tree_weight": selected_tree_weight,
            "selected_logistic_weight": 1.0 - selected_tree_weight,
            "selected_using": "document_level_out_of_fold_development_predictions",
            "candidates": ["pooled", "part_of_speech"],
            "objective": "meet precision and coverage gate, then maximize precision at required coverage",
            "trials": blend_trials,
        },
        "threshold_validation": {
            **selected_calibration,
            "method": "document_level_out_of_fold_correctness_calibration",
            "out_of_fold": True,
            "validation_examples": len(calibrator_dev),
            "validation_documents": document_count(calibrator_dev),
        },
    }

    # These full-development metrics are descriptive only. They are not used to
    # select the base model, fit the correctness estimator, or set its threshold.
    del (
        calibrator_base_predictions, calibrator_mfs_predictions,
        calibrator_nb_predictions, calibrator_features, calibrator_labels,
        calibrator_fold_ids, oof_logistic_probabilities, oof_tree_probabilities,
        oof_pos_logistic_probabilities, oof_pos_tree_probabilities,
    )
    phase_started = perf_counter()
    mfs_dev_predictions = [
        model.predict(example, graph, method="mfs") for example in dev
    ]
    nb_dev_predictions = [
        model.predict(example, graph, method="contextual_nb") for example in dev
    ]
    log_odds_dev_predictions = [
        model.predict(example, graph, method="contextual_log_odds", **selected)
        for example in dev
    ]
    log_odds_dev_features = [
        _prediction_quality_features(example, prediction, mfs, nb, model, graph)
        for example, prediction, mfs, nb in zip(
            dev, log_odds_dev_predictions, mfs_dev_predictions, nb_dev_predictions
        )
    ]
    if selected_calibration_mode == "part_of_speech":
        final_dev_confidence = _batched_pos_correctness_probabilities(
            correctness_calibrator, log_odds_dev_features, dev,
            tree_weight=selected_tree_weight,
        )
    else:
        final_dev_confidence = correctness_calibrator.predict_proba(log_odds_dev_features)
    # Use out-of-fold confidence for calibration-population documents and the
    # final calibrator for the disjoint base-selection documents.
    oof_confidence_by_key = {
        (
            example.genre,
            example.document_id,
            example.sentence_id,
            example.token_index,
        ): probability
        for example, probability in zip(calibrator_dev, selected_oof_probabilities)
    }
    dev_confidence = []
    for example, fallback_probability in zip(dev, final_dev_confidence):
        key = (
            example.genre,
            example.document_id,
            example.sentence_id,
            example.token_index,
        )
        dev_confidence.append(
            oof_confidence_by_key.get(key, fallback_probability)
        )
    calibrated_log_odds_dev_predictions = _with_confidence(
        log_odds_dev_predictions, dev_confidence
    )
    mfs_dev_metrics = _top_level_metrics(
        dev, mfs_dev_predictions, graph, model.training_keys
    )
    selected_dev_metrics = _top_level_metrics(
        dev, log_odds_dev_predictions, graph, model.training_keys
    )
    mfs_dev_accuracy = mfs_dev_metrics["top1_accuracy"] or 0.0
    selected_dev_accuracy = selected_dev_metrics["top1_accuracy"] or 0.0
    del (
        log_odds_dev_predictions, log_odds_dev_features, final_dev_confidence,
        oof_confidence_by_key, dev_confidence, selected_oof_probabilities,
        mfs_dev_metrics, selected_dev_metrics,
    )
    timings["full_development_diagnostics"] = perf_counter() - phase_started

    selection_summary = {
        "method": "contextual_log_odds_with_symbolic_context_and_role_relations",
        "parameters": selected,
        "prediction_evidence": {
            "wide_context": selected["wide_context_weight"],
            "shallow_syntactic_templates": selected["syntactic_weight"],
            "wordnet_gloss_and_hypernym_context": selected["semantic_weight"],
            "candidate_sense_role_relations": selected["role_relation_weight"],
            "syntax_policy": "bounded POS-derived subject/object/prepositional relation hypotheses; not full dependency parses",
            "semantic_policy": "direct synset gloss plus discounted one/two-hop hypernym and instance-hypernym gloss/member terms",
            "role_relation_policy": "participant noun-sense candidates matched to sense- or synset-level OEWN role links in either orientation; positive evidence only; selected by development-only ablation",
            "role_relation_index": getattr(graph, "_wise_verb_role_relation_stats", {}),
            "role_relation_diagnostics": role_evidence_diagnostics,
        },
        "development_top1_accuracy": selected_dev_accuracy,
        "mfs_development_top1_accuracy": mfs_dev_accuracy,
        "beats_mfs_on_development": selected_dev_accuracy > mfs_dev_accuracy + 1e-12,
        "selection_partition_top1_accuracy": max(
            trial["development_top1_accuracy"] for trial in selection_trials
        ),
        "mfs_selection_partition_top1_accuracy": mfs_selection_accuracy,
        "selection_policy": (
            "choose by source-document-held-out selection-partition top-1 accuracy; "
            "fit correctness calibration and select coverage threshold on separate "
            "document-disjoint development partitions"
        ),
        "trials": selection_trials,
        "role_relation_trials": role_relation_trials,
        "selected_using": "development_selection_partition_only",
    }
    print(
        "[semcor-wsd] calibrated correctness estimator: "
        f"fit={len(calibrator_dev)} out-of-fold-threshold-validation={len(calibrator_dev)} "
        f"gate={selected_calibration['target_met']}",
        flush=True,
    )

    phase_started = perf_counter()
    mfs_test_predictions = [
        model.predict(example, graph, method="mfs") for example in test
    ]
    gloss_test_predictions = [
        model.predict(example, graph, method="gloss_overlap") for example in test
    ]
    nb_test_predictions = [
        model.predict(example, graph, method="contextual_nb") for example in test
    ]
    log_odds_test_predictions = [
        model.predict(example, graph, method="contextual_log_odds", **selected)
        for example in test
    ]
    log_odds_test_features = [
        _prediction_quality_features(example, prediction, mfs, nb, model, graph)
        for example, prediction, mfs, nb in zip(
            test, log_odds_test_predictions, mfs_test_predictions, nb_test_predictions
        )
    ]
    if selected_calibration_mode == "part_of_speech":
        log_odds_test_confidence = _batched_pos_correctness_probabilities(
            correctness_calibrator, log_odds_test_features, test,
            tree_weight=selected_tree_weight,
        )
    else:
        log_odds_test_confidence = correctness_calibrator.predict_proba(log_odds_test_features)
    calibrated_log_odds_test_predictions = _with_confidence(
        log_odds_test_predictions, log_odds_test_confidence
    )
    # The calibrated predictions retain the reportable output. Release the
    # raw scorer and quality-feature buffers before metric aggregation.
    del log_odds_test_predictions, log_odds_test_features, log_odds_test_confidence
    timings["test_scoring_all_methods"] = perf_counter() - phase_started

    predictions_by_method = {
        "mfs": (mfs_dev_predictions, mfs_test_predictions),
        "gloss_overlap": ([], gloss_test_predictions),
        "contextual_nb": (nb_dev_predictions, nb_test_predictions),
        "contextual_log_odds": (
            calibrated_log_odds_dev_predictions,
            calibrated_log_odds_test_predictions,
        ),
    }
    # The method map now owns these lists; avoid keeping duplicate local refs.
    del mfs_test_predictions, gloss_test_predictions, nb_test_predictions
    del calibrated_log_odds_test_predictions, nb_dev_predictions

    results: dict[str, Any] = {}
    for method in ("mfs", "gloss_overlap", "contextual_nb", "contextual_log_odds"):
        print(f"[semcor-wsd] scoring method={method}", flush=True)
        dev_predictions, test_predictions = predictions_by_method.pop(method)
        phase_started = perf_counter()
        metrics = _top_level_metrics(
            test, test_predictions, graph, model.training_keys
        )
        metrics_seconds = perf_counter() - phase_started

        if method == "gloss_overlap":
            calibration: dict[str, Any] = {
                "status": "not_calibrated",
                "reason": "gloss-overlap scores are heuristic ranking scores, not probabilities",
                "target_precision": target_precision,
                "minimum_coverage": target_coverage,
            }
        elif method == "contextual_log_odds":
            calibration = selected_calibration
        else:
            phase_started = perf_counter()
            calibration = choose_precision_threshold(
                dev,
                dev_predictions,
                target_precision=target_precision,
                minimum_coverage=target_coverage,
            )
            timings[f"{method}_threshold_selection"] = perf_counter() - phase_started

        threshold = calibration.get("threshold")
        threshold_from_best_effort = False
        if threshold is None:
            best_effort = calibration.get("best_effort")
            if isinstance(best_effort, dict):
                threshold = best_effort.get("threshold")
                threshold_from_best_effort = threshold is not None
        accepted_count = 0
        selective_correct = 0
        if threshold is not None:
            for example, prediction in zip(test, test_predictions):
                if (
                    prediction.top_synset_id is not None
                    and prediction.confidence is not None
                    and prediction.confidence >= threshold
                ):
                    accepted_count += 1
                    selective_correct += int(
                        prediction.top_synset_id == example.gold_synset_id
                    )
        selective_coverage = accepted_count / len(test) if test else 0.0
        selective_precision = (
            selective_correct / accepted_count if accepted_count else None
        )
        metrics["selective"] = {
            "threshold": threshold,
            "threshold_from_best_effort": threshold_from_best_effort,
            "development_target_met": bool(calibration.get("target_met", False)),
            "accepted": accepted_count,
            "coverage": selective_coverage,
            "precision": selective_precision,
            "target_precision": target_precision,
            "target_coverage": target_coverage,
            "target_met_on_test": (
                selective_precision is not None
                and selective_precision + 1e-12 >= target_precision
                and selective_coverage + 1e-12 >= target_coverage
            ),
            "threshold_selected_on": (
                "document_level_out_of_fold_development_calibration"
                if method == "contextual_log_odds"
                else "development_split_only"
            ),
        }
        results[method] = {
            "metrics": metrics,
            "development_calibration": calibration,
        }
        if method == "contextual_log_odds":
            results[method]["development_model_selection"] = selection_summary
            results[method]["correctness_calibrator"] = calibrator_report
        timings[f"{method}_metrics"] = metrics_seconds
        print(
            f"[semcor-wsd] method={method} done: "
            f"test={len(test)} examples "
            f"selective={selective_precision} @ {selective_coverage:.3f}",
            flush=True,
        )
        del dev_predictions, test_predictions

    return {
        "training": fit_stats,
        "methods": results,
        "model_selection": selection_summary,
        "confidence_calibration": calibrator_report,
        "timings_seconds": {
            key: round(value, 3) for key, value in timings.items()
        },
        "workload": {
            "train_examples": len(train),
            "development_examples": len(dev),
            "test_examples": len(test),
            "development_selection_examples": len(selection_dev),
            "development_calibrator_fit_examples": len(calibrator_dev),
            "development_oof_threshold_validation_examples": len(calibrator_dev),
        },
        "acceptance_gate": {
            "target_precision": target_precision,
            "target_coverage": target_coverage,
            "test_gate_met": (
                selected_calibration["target_met"]
                and results["contextual_log_odds"]["metrics"]["selective"]["target_met_on_test"]
            ),
            "best_effort_test_precision": results["contextual_log_odds"]["metrics"]["selective"]["precision"],
            "best_effort_test_coverage": results["contextual_log_odds"]["metrics"]["selective"]["coverage"],
            "development_best_effort_precision_at_target_coverage": selected_calibration.get("best_precision_at_required_coverage"),
            "development_gate_met": selected_calibration["target_met"],
        },
    }


def corpus_split_summary(
    splits: dict[str, list[WordSenseExample]],
    document_splits: dict[str, set[str]],
) -> dict[str, Any]:
    return {
        name: {
            "documents": len(document_splits[name]),
            "sense_annotations": len(splits[name]),
            "genres": sorted({example.genre for example in splits[name]}),
        }
        for name in ("train", "dev", "test")
    }