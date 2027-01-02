"""Evidence-backed lexical senses and semantic relations from Open English WordNet.

This is deliberately separate from inflectional morphology and etymology:
- a lexical entry may have several senses;
- each sense belongs to a synset (a set of near-synonymous lexical senses);
- synset relations represent concept links such as hypernymy and meronymy;
- sense relations represent lexical links such as antonymy and derivation;
- etymological origins are not supplied by WordNet and are never inferred here.

The importer uses only the Python standard library and reads GWN-LMF XML.
"""
from __future__ import annotations

import gzip
import re
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, TextIO

WORDNET_SOURCE = "Open English WordNet"
WORDNET_RELEASE = "2026"
WORDNET_LICENSE = "CC BY 4.0 + Princeton WordNet License"

_TOKEN_RE = re.compile(r"[^\W_]+(?:['’][^\W_]+)?", re.UNICODE)
_CONTEXT_STOP = frozenset(
    "a an the and or but if then of to in on at by for from with without "
    "is are was were be been being do does did has have had can could would "
    "should will shall may might must this that these those it its they them "
    "their he she we you i me my your our as not very more most all any each "
    "every some such please tell show find count list identify return give "
    "number many much total what which who whose how there here".split()
)


def normalize_lemma(value: str) -> str:
    if not isinstance(value, str):
        raise TypeError("lemma must be text")
    return " ".join(value.replace("_", " ").strip().casefold().split())


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _dc_identifier(attributes: dict[str, str]) -> str | None:
    for key, value in attributes.items():
        if key.rsplit("}", 1)[-1] == "identifier":
            return value
    return None


@dataclass(frozen=True)
class LexicalPronunciation:
    value: str
    variety: str | None = None
    notation: str | None = None
    phonemic: bool = True
    audio: str | None = None


@dataclass(frozen=True)
class LexicalEntry:
    entry_id: str
    lemma: str
    part_of_speech: str
    forms: tuple[str, ...] = ()
    pronunciations: tuple[LexicalPronunciation, ...] = ()


@dataclass(frozen=True)
class LexicalSense:
    sense_id: str
    sense_key: str | None
    entry_id: str
    lemma: str
    part_of_speech: str
    synset_id: str


@dataclass(frozen=True)
class WordNetSynset:
    synset_id: str
    part_of_speech: str
    ili: str | None
    definitions: tuple[str, ...]
    examples: tuple[str, ...]
    member_entry_ids: tuple[str, ...]


@dataclass(frozen=True)
class WordNetRelation:
    source_id: str
    target_id: str
    relation: str
    level: str  # source node level: "synset" or "sense"
    target_level: str | None = None  # 2026 exemplifies SenseRelation targets a synset


@dataclass(frozen=True)
class ContextualSenseCandidate:
    sense: LexicalSense
    score: float
    matched_terms: tuple[str, ...]


@dataclass(frozen=True)
class ContextualSenseRanking:
    lemma: str
    candidates: tuple[ContextualSenseCandidate, ...]
    status: str


class WordNetLexicalGraph:
    """Index lexical entries, sense ambiguity, synsets and typed relations."""

    def __init__(
        self,
        *,
        version: str,
        license: str,
        entries: Iterable[LexicalEntry],
        senses: Iterable[LexicalSense],
        synsets: Iterable[WordNetSynset],
        relations: Iterable[WordNetRelation],
    ) -> None:
        self.version = str(version or WORDNET_RELEASE)
        self.license = str(license or WORDNET_LICENSE)
        self.entries = {item.entry_id: item for item in entries}
        self.senses = {item.sense_id: item for item in senses}
        self.synsets = {item.synset_id: item for item in synsets}
        self.relations = tuple(relations)

        # WordNet glosses and candidate sets are immutable for this graph.
        # Keep bounded lazy caches so repeated corpus tokens avoid rebuilding
        # identical static data without unbounded growth in constrained CI.
        self._gloss_term_cache: dict[str, frozenset[str]] = {}
        self._candidate_synset_cache: dict[tuple[str, str], tuple[str, ...]] = {}

        self._lemma_index: dict[str, list[str]] = defaultdict(list)
        self._synset_senses: dict[str, list[str]] = defaultdict(list)
        self._sense_relations: dict[str, list[WordNetRelation]] = defaultdict(list)
        self._synset_relations: dict[str, list[WordNetRelation]] = defaultdict(list)

        for sense in self.senses.values():
            self._lemma_index[normalize_lemma(sense.lemma)].append(sense.sense_id)
            self._synset_senses[sense.synset_id].append(sense.sense_id)

        for item in self.relations:
            if item.level == "sense":
                self._sense_relations[item.source_id].append(item)
            elif item.level == "synset":
                self._synset_relations[item.source_id].append(item)
            else:
                raise ValueError(f"unsupported relation level: {item.level!r}")

        for values in self._lemma_index.values():
            values.sort()
        for values in self._synset_senses.values():
            values.sort()
        for mapping in (self._sense_relations, self._synset_relations):
            for values in mapping.values():
                values.sort(key=lambda edge: (edge.relation, edge.target_id))

    @classmethod
    def from_gwn_lmf(
        cls,
        source: str | Path,
        *,
        expected_version: str = WORDNET_RELEASE,
        expected_license: str = WORDNET_LICENSE,
    ) -> "WordNetLexicalGraph":
        """Stream a .xml or .xml.gz Global WordNet LMF export.

        ElementTree ignores the external DTD declaration and parses the XML
        locally. Only one LexicalEntry or Synset subtree is retained at a time.
        """
        path = Path(source)
        opener = gzip.open if path.suffix.casefold() == ".gz" else open
        entries: list[LexicalEntry] = []
        senses: list[LexicalSense] = []
        synsets: list[WordNetSynset] = []
        relations: list[WordNetRelation] = []
        metadata: dict[str, str] = {}

        with opener(path, "rb") as handle:
            stack: list[ET.Element] = []
            for event, element in ET.iterparse(handle, events=("start", "end")):
                name = _local_name(element.tag)
                if event == "start":
                    stack.append(element)
                    if name == "Lexicon" and not metadata:
                        metadata.update(element.attrib)
                    continue

                if name == "LexicalEntry":
                    lemma_element = next(
                        (child for child in element if _local_name(child.tag) == "Lemma"),
                        None,
                    )
                    if lemma_element is not None:
                        entry_id = element.attrib.get("id", "")
                        lemma = lemma_element.attrib.get("writtenForm", "")
                        pos = lemma_element.attrib.get("partOfSpeech", "")
                        if entry_id and lemma and pos:
                            forms = tuple(
                                child.attrib.get("writtenForm", "")
                                for child in element
                                if _local_name(child.tag) == "Form"
                                and child.attrib.get("writtenForm")
                            )
                            pronunciations = tuple(
                                LexicalPronunciation(
                                    value=(pronunciation.text or "").strip(),
                                    variety=pronunciation.attrib.get("variety"),
                                    notation=pronunciation.attrib.get("notation"),
                                    phonemic=pronunciation.attrib.get("phonemic", "true").casefold() == "true",
                                    audio=pronunciation.attrib.get("audio"),
                                )
                                for pronunciation in lemma_element
                                if _local_name(pronunciation.tag) == "Pronunciation"
                                and (pronunciation.text or "").strip()
                            )
                            entries.append(LexicalEntry(
                                entry_id, lemma, pos, forms, pronunciations
                            ))
                            for child in element:
                                if _local_name(child.tag) != "Sense":
                                    continue
                                sense_id = child.attrib.get("id", "")
                                synset_id = child.attrib.get("synset", "")
                                if not sense_id or not synset_id:
                                    continue
                                senses.append(LexicalSense(
                                    sense_id=sense_id,
                                    sense_key=_dc_identifier(child.attrib),
                                    entry_id=entry_id,
                                    lemma=lemma,
                                    part_of_speech=pos,
                                    synset_id=synset_id,
                                ))
                                for relation in child:
                                    if _local_name(relation.tag) != "SenseRelation":
                                        continue
                                    target = relation.attrib.get("target", "")
                                    rel_type = relation.attrib.get("relType", "")
                                    if target and rel_type:
                                        relations.append(WordNetRelation(
                                            sense_id, target, rel_type, "sense",
                                            "synset" if rel_type == "exemplifies" else "sense",
                                        ))

                elif name == "Synset":
                    synset_id = element.attrib.get("id", "")
                    pos = element.attrib.get("partOfSpeech", "")
                    if synset_id:
                        definitions = tuple(
                            (child.text or "").strip()
                            for child in element
                            if _local_name(child.tag) == "Definition"
                            and (child.text or "").strip()
                        )
                        examples = tuple(
                            (child.text or "").strip()
                            for child in element
                            if _local_name(child.tag) == "Example"
                            and (child.text or "").strip()
                        )
                        members = tuple(element.attrib.get("members", "").split())
                        synsets.append(WordNetSynset(
                            synset_id=synset_id,
                            part_of_speech=pos,
                            ili=element.attrib.get("ili"),
                            definitions=definitions,
                            examples=examples,
                            member_entry_ids=members,
                        ))
                        for child in element:
                            if _local_name(child.tag) != "SynsetRelation":
                                continue
                            target = child.attrib.get("target", "")
                            rel_type = child.attrib.get("relType", "")
                            if target and rel_type:
                                relations.append(WordNetRelation(
                                    synset_id, target, rel_type, "synset", "synset"
                                ))

                if len(stack) > 1 and name in {"LexicalEntry", "Synset"}:
                    parent = stack[-2]
                    try:
                        parent.remove(element)
                    except ValueError:
                        pass
                    element.clear()
                elif name in {"Lexicon", "LexiconExtension"}:
                    element.clear()

                if stack:
                    stack.pop()

        actual_version = metadata.get("version")
        if expected_version and actual_version and actual_version != expected_version:
            raise ValueError(
                f"WordNet release mismatch: expected {expected_version!r}, "
                f"found {actual_version!r}"
            )

        return cls(
            version=actual_version or expected_version,
            license=metadata.get("license", expected_license),
            entries=entries,
            senses=senses,
            synsets=synsets,
            relations=relations,
        )

    def pronunciations_for(
        self,
        lemma: str,
        part_of_speech: str | None = None,
    ) -> tuple[LexicalPronunciation, ...]:
        key = normalize_lemma(lemma)
        results = []
        for entry in self.entries.values():
            if normalize_lemma(entry.lemma) != key:
                continue
            if part_of_speech is not None and entry.part_of_speech != part_of_speech:
                continue
            results.extend(entry.pronunciations)
        return tuple(results)

    def senses_for(
        self,
        lemma: str,
        part_of_speech: str | None = None,
    ) -> tuple[LexicalSense, ...]:
        key = normalize_lemma(lemma)
        candidates = (
            self.senses[sense_id]
            for sense_id in self._lemma_index.get(key, ())
        )
        if part_of_speech is not None:
            candidates = (
                item for item in candidates
                if item.part_of_speech == part_of_speech
            )
        return tuple(candidates)

    def synonyms_for_sense(self, sense_id: str) -> tuple[str, ...]:
        sense = self.senses.get(sense_id)
        if sense is None:
            return ()
        return tuple(sorted({
            self.senses[item].lemma
            for item in self._synset_senses.get(sense.synset_id, ())
            if item in self.senses
        }))

    def relations_for_sense(
        self, sense_id: str, relation: str | None = None
    ) -> tuple[WordNetRelation, ...]:
        if sense_id not in self.senses:
            return ()
        return tuple(
            edge for edge in self._sense_relations.get(sense_id, ())
            if relation is None or edge.relation == relation
        )

    def relations_for_synset(
        self, synset_id: str, relation: str | None = None
    ) -> tuple[WordNetRelation, ...]:
        if synset_id not in self.synsets:
            return ()
        return tuple(
            edge for edge in self._synset_relations.get(synset_id, ())
            if relation is None or edge.relation == relation
        )

    def related_synsets(
        self,
        sense_id: str,
        *,
        relation: str | None = None,
        max_hops: int = 1,
    ) -> tuple[tuple[WordNetSynset, int], ...]:
        sense = self.senses.get(sense_id)
        if sense is None:
            return ()
        if not isinstance(max_hops, int) or not 1 <= max_hops <= 8:
            raise ValueError("max_hops must be between one and eight")

        visited = {sense.synset_id}
        queue = deque([(sense.synset_id, 0)])
        found: list[tuple[WordNetSynset, int]] = []
        while queue:
            current, depth = queue.popleft()
            if depth >= max_hops:
                continue
            for edge in self.relations_for_synset(current, relation):
                target = self.synsets.get(edge.target_id)
                if target is None or target.synset_id in visited:
                    continue
                visited.add(target.synset_id)
                found.append((target, depth + 1))
                queue.append((target.synset_id, depth + 1))
        return tuple(found)

    def rank_senses_by_context(
        self,
        lemma: str,
        context: str,
        part_of_speech: str | None = None,
    ) -> ContextualSenseRanking:
        """Return a transparent gloss-overlap ranking, never an automatic decision."""
        senses = self.senses_for(lemma, part_of_speech)
        if not senses:
            return ContextualSenseRanking(normalize_lemma(lemma), (), "no_wordnet_entry")

        context_terms = {
            match.group(0).casefold()
            for match in _TOKEN_RE.finditer(context)
            if match.group(0).casefold() not in _CONTEXT_STOP
        }
        ranked: list[ContextualSenseCandidate] = []
        for sense in senses:
            synset = self.synsets.get(sense.synset_id)
            if synset is None:
                continue
            gloss_terms = self._gloss_term_cache.get(sense.synset_id)
            if gloss_terms is None:
                description = " ".join(synset.definitions + synset.examples)
                gloss_terms = frozenset(
                    match.group(0).casefold()
                    for match in _TOKEN_RE.finditer(description)
                    if match.group(0).casefold() not in _CONTEXT_STOP
                )
                if len(self._gloss_term_cache) < 16_384:
                    self._gloss_term_cache[sense.synset_id] = gloss_terms
            matched = tuple(sorted(context_terms & gloss_terms))
            score = len(matched) / max(1, len(context_terms))
            ranked.append(ContextualSenseCandidate(sense, score, matched))

        ranked.sort(key=lambda item: (-item.score, item.sense.sense_id))
        if len(ranked) == 1:
            status = "single_candidate_not_context_validated"
        elif not context_terms or not ranked or ranked[0].score == 0:
            status = "ambiguous_no_gloss_overlap"
        else:
            status = "ranked_candidates_not_disambiguated"
        return ContextualSenseRanking(normalize_lemma(lemma), tuple(ranked), status)

    def integrity_report(self) -> dict[str, int]:
        return {
            "entries": len(self.entries),
            "senses": len(self.senses),
            "synsets": len(self.synsets),
            "synset_relations": sum(edge.level == "synset" for edge in self.relations),
            "sense_relations": sum(edge.level == "sense" for edge in self.relations),
            "senses_missing_synset": sum(
                sense.synset_id not in self.synsets for sense in self.senses.values()
            ),
            "synset_relations_missing_target": sum(
                edge.target_id not in self.synsets
                for edge in self.relations if edge.level == "synset"
            ),
            "sense_relations_missing_target": sum(
                (
                    edge.target_id not in self.synsets
                    if edge.target_level == "synset"
                    else edge.target_id not in self.senses
                )
                for edge in self.relations if edge.level == "sense"
            ),
            "total_relations": len(self.relations),
            "multiword_lemmas": sum(
                " " in normalize_lemma(entry.lemma) for entry in self.entries.values()
            ),
            "ambiguous_lemmas": sum(
                len(sense_ids) > 1 for sense_ids in self._lemma_index.values()
            ),
            "lemma_count": len(self._lemma_index),
        }


class WordNetSemanticBridge:
    """Add WordNet *candidate-sense evidence* without selecting a meaning.

    This bridge can use the morphology output's lemma, so a surface form such
    as "crews" can look up the lexical entry "crew". It preserves all senses
    and labels each item as a candidate. It never maps a sense directly to an
    executable TaskIR field.
    """

    def __init__(self, graph: WordNetLexicalGraph) -> None:
        self.graph = graph

    def candidate_senses(self, lemma: str, part_of_speech: str | None = None):
        return self.graph.senses_for(lemma, part_of_speech)

    def evidence_for_token(
        self,
        surface: str,
        lemma: str,
        start: int,
        end: int,
        part_of_speech: str | None = None,
    ):
        from .semantic_ir import SemanticEvidence

        senses = self.graph.senses_for(lemma, part_of_speech)
        return tuple(
            SemanticEvidence(
                surface=surface,
                label="wordnet_sense_candidate:" + sense.sense_id,
                start=start,
                end=end,
                confidence=1.0,
                source=(
                    f"OpenEnglishWordNet:{self.graph.version}:candidate_membership"
                ),
                support=len(senses),
            )
            for sense in senses
        )
