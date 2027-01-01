"""Construct evidence-carrying meaning graphs from raw English text.

This is a conservative graph constructor over WISE's lightweight linguistic
transfer analyzer and Open English WordNet. It preserves candidates and never
turns grammatical labels into semantic roles or guesses unknown meanings.
"""
from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from typing import Iterable, Sequence

from .linguistic_transfer_v17 import (
    ArgumentHypothesis,
    EnglishLinguisticTransfer,
    LinguisticTransferAnalysis,
    TransferToken,
)
from .utterance_meaning_v1 import (
    EntityNode,
    EventFrame,
    MeaningCandidate,
    MeaningEvidence,
    MeaningMention,
    PredicateNode,
    RoleAssignment,
    ScopeOperator,
    SemanticRelation,
    UnresolvedSpan,
    UtteranceMeaning,
)
from .wordnet_semantics_v15 import WordNetLexicalGraph, normalize_lemma

ENGLISH_MEANING_GRAPH_SCHEMA = "WISE.EnglishMeaningGraph.v1"
_WORDNET_POS = {
    "NOUN": "n", "PROPN": "n", "VERB": "v",
    "ADJ": "a", "ADV": "r",
}
_CONTENT_POS = frozenset({"NOUN", "PROPN", "PRON", "VERB", "ADJ", "ADV"})
_ROLE_ALIASES = {
    "agent": "agent",
    "involved_agent": "agent",
    "patient": "patient",
    "involved_patient": "patient",
    "undergoer": "patient",
    "involved_undergoer": "patient",
    "instrument": "instrument",
    "involved_instrument": "instrument",
    "by_means_of": "instrument",
    "result": "result",
    "involved_result": "result",
    "location": "location",
    "involved_location": "location",
    "destination": "destination",
    "involved_destination": "destination",
    "direction": "destination",
    "source_direction": "source",
    "source": "source",
    "involved_source": "source",
}
_SYNTAX_ROLE_ALLOWLIST = {
    "nsubj": frozenset({"agent", "patient"}),
    "nsubj:pass": frozenset({"patient"}),
    "csubj": frozenset({"agent", "patient"}),
    "obj": frozenset({"patient", "result", "theme"}),
    "dobj": frozenset({"patient", "result", "theme"}),
    "iobj": frozenset({"recipient", "beneficiary", "goal"}),
    "obl:agent": frozenset({"agent"}),
}
_MARKER_ROLE_ALLOWLIST = {
    "with": frozenset({"instrument"}),
    "by": frozenset({"agent", "instrument"}),
    "from": frozenset({"source"}),
    "to": frozenset({"destination", "recipient", "goal"}),
    "into": frozenset({"destination"}),
    "onto": frozenset({"destination"}),
    "in": frozenset({"location"}),
    "at": frozenset({"location"}),
    "on": frozenset({"location"}),
    "under": frozenset({"location"}),
    "near": frozenset({"location"}),
    "for": frozenset({"beneficiary", "purpose"}),
}


def _stable_id(kind: str, *parts: object) -> str:
    payload = repr((kind, *parts)).encode("utf-8")
    return f"eg2-{kind}-{hashlib.sha256(payload).hexdigest()[:20]}"


def _base_relation(value: str) -> str:
    raw = str(value or "").strip().casefold()
    if raw in {"nsubj:pass", "csubj:pass", "obl:agent"}:
        return raw
    base = raw.split(":", 1)[0]
    aliases = {
        "sbj": "nsubj",
        "subj": "nsubj",
        "subject": "nsubj",
        "obj": "obj",
        "dobj": "obj",
        "direct_object": "obj",
        "iobj": "iobj",
        "indirect_object": "iobj",
        "obl": "obl",
        "adv": "obl",
        "advmod": "obl",
        "nmod": "obl",
        "pobj": "obl",
        "loc": "obl",
        "tmp": "obl",
        "dir": "obl",
    }
    return aliases.get(base, base)


def _upos_from_penn(tag: str) -> str:
    value = str(tag or "").upper()
    if value.startswith("NNP"):
        return "PROPN"
    if value.startswith("NN"):
        return "NOUN"
    if value.startswith(("PRP", "WP")):
        return "PRON"
    if value.startswith("VB"):
        return "VERB"
    if value.startswith("JJ"):
        return "ADJ"
    if value.startswith("RB"):
        return "ADV"
    return "X"


def _transfer_upos_to_penn(token: TransferToken) -> str:
    """Map UD-style UPOS to a useful Penn category for SemCor context features."""
    upos = str(token.upos or "").upper()
    lemma = normalize_lemma(token.lemma)
    if upos == "NOUN":
        return "NN"
    if upos == "PROPN":
        return "NNP"
    if upos == "PRON":
        return "PRP"
    if upos == "VERB":
        return "VB"
    if upos == "ADJ":
        return "JJ"
    if upos == "ADV":
        return "RB"
    if upos == "DET":
        return "DT"
    if upos == "ADP":
        return "IN"
    if upos == "CCONJ":
        return "CC"
    if upos == "SCONJ":
        return "IN"
    if upos == "AUX":
        return "MD" if lemma in {
            "can", "could", "may", "might", "must",
            "shall", "should", "will", "would",
        } else "VB"
    if upos == "PART":
        return "RP"
    if upos == "NUM":
        return "CD"
    if upos == "PUNCT":
        return token.surface if token.surface in {
            ".", ",", ":", ";", "!", "?"
        } else "."
    if upos == "INTJ":
        return "UH"
    return "FW"


def _is_passive_predicate(token: TransferToken, tokens: Sequence[TransferToken]) -> bool:
    """Recognize a passive participle only when supported by a be/get auxiliary."""
    if token.upos != "VERB":
        return False
    participle = token.morphology == "participle" or token.surface.casefold().endswith(
        ("ed", "en")
    )
    if not participle:
        return False
    for prior in tokens[max(0, token.index - 4):token.index]:
        if prior.upos == "PUNCT":
            return False
        if normalize_lemma(prior.lemma) in {
            "be", "am", "is", "are", "was", "were", "been", "being", "get", "gets", "got"
        }:
            return True
    return False


@dataclass(frozen=True)
class PredicateRoleCandidate:
    lemma: str
    roleset: str
    role: str
    grammatical_relation: str
    participant_upos: str
    support_count: int
    support_documents: int
    support_evidence_refs: tuple[str, ...] = ()
    match_level: str = "exact"
    support_participant_pos: tuple[str, ...] = ()
    marker: str | None = None


class PredicateRoleFrameLearner:
    """Learn predicate-specific PropBank role candidates from human gold frames.

    The model only proposes labels observed for the same predicate lemma and
    grammatical relation. Evidence is document-counted. It does not equate
    ARG0 with agent or ARG1 with patient, and it never auto-selects a role.
    """

    def __init__(self, min_support_documents: int = 2, max_candidates: int = 5) -> None:
        if isinstance(min_support_documents, bool) or not isinstance(min_support_documents, int) or min_support_documents < 1:
            raise ValueError("min_support_documents must be a positive integer")
        if isinstance(max_candidates, bool) or not isinstance(max_candidates, int) or not 1 <= max_candidates <= 32:
            raise ValueError("max_candidates must be between 1 and 32")
        self.min_support_documents = min_support_documents
        self.max_candidates = max_candidates
        self._counts: dict[tuple[str, str, str], Counter[tuple[str, str]]] = defaultdict(Counter)
        self._keys_by_predicate_relation: dict[tuple[str, str], set[tuple[str, str, str]]] = defaultdict(set)
        self._marker_counts: dict[tuple[str, str, str, str], Counter[tuple[str, str]]] = defaultdict(Counter)
        self._marker_documents: dict[tuple[str, str, str, str], dict[tuple[str, str], set[str]]] = defaultdict(lambda: defaultdict(set))
        self._marker_evidence_refs: dict[tuple[str, str, str, str], dict[tuple[str, str], set[str]]] = defaultdict(lambda: defaultdict(set))
        self._documents: dict[tuple[str, str, str], dict[tuple[str, str], set[str]]] = defaultdict(
            lambda: defaultdict(set)
        )
        self._evidence_refs: dict[tuple[str, str, str], dict[tuple[str, str], set[str]]] = defaultdict(
            lambda: defaultdict(set)
        )
        self.training_documents: set[str] = set()
        self.training_examples = 0

    def observe(
        self,
        *,
        lemma: str,
        roleset: str,
        role: str,
        grammatical_relation: str,
        participant_upos: str,
        document_id: str,
        marker: str | None = None,
    ) -> None:
        key = (
            normalize_lemma(lemma),
            _base_relation(grammatical_relation),
            str(participant_upos).upper(),
        )
        if not all(key) or not roleset or not role or not document_id:
            raise ValueError("role-frame observations require lemma, roleset, role and document")
        label = (str(roleset), str(role))
        if key not in self._counts:
            self._keys_by_predicate_relation[(key[0], key[1])].add(key)
        self._counts[key][label] += 1
        self._documents[key][label].add(str(document_id))
        document_fingerprint = hashlib.sha256(
            str(document_id).encode("utf-8")
        ).hexdigest()[:24]
        example_payload = "\\0".join((
            key[0], key[1], key[2], label[0], label[1], document_fingerprint,
        ))
        example_fingerprint = hashlib.sha256(
            example_payload.encode("utf-8")
        ).hexdigest()[:24]
        reference = f"{document_fingerprint}.{example_fingerprint}"
        self._evidence_refs[key][label].add(reference)
        normalized_marker = normalize_lemma(marker) if marker else ""
        if normalized_marker:
            marker_key = (key[0], key[1], key[2], normalized_marker)
            self._marker_counts[marker_key][label] += 1
            self._marker_documents[marker_key][label].add(str(document_id))
            self._marker_evidence_refs[marker_key][label].add(reference)
        self.training_documents.add(str(document_id))
        self.training_examples += 1

    @staticmethod
    def _argument_head(sentence: object, argument: object) -> int | None:
        start, end = int(argument.start_token), int(argument.end_token)
        heads = tuple(sentence.heads)
        roots = [
            index for index in range(start, end + 1)
            if heads[index] < start or heads[index] > end
        ]
        return roots[0] if len(roots) == 1 else None

    def fit_gold_sentences(self, sentences: Iterable[object]) -> "PredicateRoleFrameLearner":
        for sentence in sentences:
            document_id = str(sentence.document_id)
            case_markers = defaultdict(list)
            for token_index, relation in enumerate(sentence.dependency_relations):
                if _base_relation(relation) == "case":
                    head_index = sentence.heads[token_index]
                    if 0 <= head_index < len(sentence.tokens):
                        marker_value = normalize_lemma(sentence.tokens[token_index])
                        if marker_value:
                            case_markers[head_index].append(marker_value)
            for predicate in sentence.predicates:
                for argument in predicate.arguments:
                    head_index = self._argument_head(sentence, argument)
                    if head_index is None:
                        continue
                    relation = (
                        argument.grammatical_relation
                        or sentence.dependency_relations[head_index]
                    )
                    predicate_pos = str(sentence.pos[predicate.token_index]).upper()
                    preceding = [
                        normalize_lemma(value)
                        for value in sentence.tokens[max(0, predicate.token_index - 4):predicate.token_index]
                    ]
                    gold_passive = (
                        predicate_pos.startswith("VBN")
                        and any(value in {
                            "be", "am", "is", "are", "was", "were", "been", "being",
                            "get", "gets", "got",
                        } for value in preceding)
                    )
                    if gold_passive and _base_relation(relation) == "nsubj":
                        relation = "nsubj:pass"
                    self.observe(
                        lemma=predicate.lemma,
                        roleset=predicate.roleset,
                        role=argument.role,
                        grammatical_relation=relation,
                        participant_upos=_upos_from_penn(sentence.pos[head_index]),
                        document_id=document_id,
                        marker=(case_markers[head_index][0] if len(case_markers[head_index]) == 1 else None),
                    )
        return self

    def candidates(
        self, lemma: str, grammatical_relation: str, participant_upos: str,
        marker: str | None = None,
        roleset_filter: str | None = None,
    ) -> tuple[PredicateRoleCandidate, ...]:
        key = (
            normalize_lemma(lemma),
            _base_relation(grammatical_relation),
            str(participant_upos).upper(),
        )

        def build_rows(source_keys, match_level, matched_upos):
            counts = Counter()
            documents_by_label = defaultdict(set)
            references_by_label = defaultdict(set)
            pos_by_label = defaultdict(set)
            for source_key in source_keys:
                for label, count in self._counts.get(source_key, {}).items():
                    counts[label] += count
                    documents_by_label[label].update(self._documents[source_key][label])
                    references_by_label[label].update(self._evidence_refs[source_key][label])
                    pos_by_label[label].add(source_key[2])
            rows = []
            minimum_documents = (
                self.min_support_documents
                if match_level == "exact"
                else max(3, self.min_support_documents)
            )
            minimum_pos_tags = 1 if match_level == "exact" else 2
            for (roleset, role), count in counts.items():
                if roleset_filter is not None and roleset != roleset_filter:
                    continue
                documents = len(documents_by_label[(roleset, role)])
                participant_pos = tuple(sorted(pos_by_label[(roleset, role)]))
                if (
                    documents < minimum_documents
                    or len(participant_pos) < minimum_pos_tags
                ):
                    continue
                rows.append(PredicateRoleCandidate(
                    lemma=key[0], roleset=roleset, role=role,
                    grammatical_relation=key[1], participant_upos=matched_upos,
                    support_count=count, support_documents=documents,
                    support_evidence_refs=tuple(sorted(references_by_label[(roleset, role)])),
                    match_level=match_level,
                    support_participant_pos=participant_pos,
                ))
            rows.sort(key=lambda item: (
                -item.support_documents, -item.support_count, item.roleset, item.role
            ))
            return rows

        normalized_marker = normalize_lemma(marker) if marker else ""
        if normalized_marker:
            marker_key = (key[0], key[1], key[2], normalized_marker)
            marker_rows = []
            for (roleset, role), count in self._marker_counts.get(marker_key, {}).items():
                if roleset_filter is not None and roleset != roleset_filter:
                    continue
                documents = len(self._marker_documents[marker_key][(roleset, role)])
                if documents < self.min_support_documents:
                    continue
                marker_rows.append(PredicateRoleCandidate(
                    lemma=key[0], roleset=roleset, role=role,
                    grammatical_relation=key[1], participant_upos=key[2],
                    support_count=count, support_documents=documents,
                    support_evidence_refs=tuple(sorted(self._marker_evidence_refs[marker_key][(roleset, role)])),
                    match_level="exact_marker", support_participant_pos=(key[2],),
                    marker=normalized_marker,
                ))
            marker_rows.sort(key=lambda item: (
                -item.support_documents, -item.support_count, item.roleset, item.role
            ))
            if marker_rows:
                return tuple(marker_rows[:self.max_candidates])

        exact_rows = build_rows((key,), "exact", key[2])
        if exact_rows:
            return tuple(exact_rows[:self.max_candidates])

        # Back off only across participant POS values for this exact predicate
        # lemma and grammatical relation. Never transfer roles across verbs,
        # rolesets, or dependency relations; keep the independent-document gate.
        related_keys = tuple(sorted(
            self._keys_by_predicate_relation.get((key[0], key[1]), ())
        ))
        backed_off = build_rows(related_keys, "predicate_relation_backoff", "ANY")
        return tuple(backed_off[:self.max_candidates])

    def to_compact_dict(self) -> dict:
        """Export counts and opaque evidence references, never raw document IDs."""
        frames = []
        for key in sorted(self._counts):
            for (roleset, role), count in sorted(self._counts[key].items()):
                refs = sorted(self._evidence_refs[key][(roleset, role)])
                document_refs = {value.split(".", 1)[0] for value in refs if "." in value}
                support_documents = len(self._documents[key][(roleset, role)])
                if len(document_refs) != support_documents:
                    raise ValueError("role-frame evidence does not cover support documents")
                frames.append({
                    "lemma": key[0], "grammatical_relation": key[1],
                    "participant_upos": key[2], "roleset": roleset, "role": role,
                    "support_count": count, "support_documents": support_documents,
                    "support_evidence_refs": refs,
                })
        document_refs = sorted({
            hashlib.sha256(value.encode("utf-8")).hexdigest()[:24]
            for value in self.training_documents
        })
        return {
            "schema": "WISE.PredicateRoleFrameModel.v1",
            "min_support_documents": self.min_support_documents,
            "max_candidates": self.max_candidates,
            "training_documents": len(document_refs),
            "training_document_refs": document_refs,
            "training_examples": self.training_examples,
            "frames": frames,
            "marker_frames": [
                {
                    "lemma": key[0], "grammatical_relation": key[1],
                    "participant_upos": key[2], "marker": key[3],
                    "roleset": roleset, "role": role, "support_count": count,
                    "support_documents": len(self._marker_documents[key][(roleset, role)]),
                    "support_evidence_refs": sorted(self._marker_evidence_refs[key][(roleset, role)]),
                }
                for key in sorted(self._marker_counts)
                for (roleset, role), count in sorted(self._marker_counts[key].items())
            ],
        }

    @classmethod
    def from_compact_dict(cls, payload: dict) -> "PredicateRoleFrameLearner":
        """Load a compact model after checking schema, limits and opaque support refs."""
        if not isinstance(payload, dict) or payload.get("schema") != "WISE.PredicateRoleFrameModel.v1":
            raise ValueError("unsupported predicate role-frame model schema")
        min_support = payload.get("min_support_documents")
        max_candidates = payload.get("max_candidates")
        if (
            isinstance(min_support, bool) or not isinstance(min_support, int)
            or isinstance(max_candidates, bool) or not isinstance(max_candidates, int)
        ):
            raise ValueError("invalid predicate role-frame model limits")
        model = cls(min_support_documents=min_support, max_candidates=max_candidates)
        frames = payload.get("frames")
        raw_docs = payload.get("training_document_refs")
        examples = payload.get("training_examples")
        if not isinstance(frames, list) or len(frames) > 500_000:
            raise ValueError("invalid or oversized predicate role-frame inventory")
        if not isinstance(raw_docs, list) or len(raw_docs) > 100_000:
            raise ValueError("invalid predicate role-frame document inventory")
        if isinstance(examples, bool) or not isinstance(examples, int) or examples < 0:
            raise ValueError("invalid predicate role-frame example count")

        def valid_hash(value):
            return (
                isinstance(value, str) and len(value) == 24
                and all(character in "0123456789abcdef" for character in value)
            )

        training_docs = set(raw_docs)
        if (
            any(not valid_hash(value) for value in training_docs)
            or len(training_docs) != len(raw_docs)
            or payload.get("training_documents") != len(training_docs)
        ):
            raise ValueError("invalid opaque training document references")

        observed_examples = 0
        for frame in frames:
            if not isinstance(frame, dict):
                raise ValueError("invalid predicate role-frame entry")
            lemma = normalize_lemma(frame.get("lemma", ""))
            relation = _base_relation(frame.get("grammatical_relation", ""))
            upos = str(frame.get("participant_upos", "")).upper()
            roleset, role = str(frame.get("roleset", "")), str(frame.get("role", ""))
            count, docs, refs = (
                frame.get("support_count"), frame.get("support_documents"),
                frame.get("support_evidence_refs"),
            )
            if not all((lemma, relation, upos, roleset, role)):
                raise ValueError("predicate role-frame entry has an empty key")
            if (
                isinstance(count, bool) or not isinstance(count, int) or count < 1
                or isinstance(docs, bool) or not isinstance(docs, int)
                or docs < 1 or docs > count
            ):
                raise ValueError("invalid predicate role-frame support counts")
            if not isinstance(refs, list):
                raise ValueError("invalid predicate role-frame evidence references")
            doc_refs = set()
            for reference in refs:
                parts = reference.split(".") if isinstance(reference, str) else ()
                if len(parts) != 2 or not all(valid_hash(part) for part in parts):
                    raise ValueError("predicate role-frame evidence reference is not opaque")
                doc_refs.add(parts[0])
            if len(doc_refs) != docs or not doc_refs.issubset(training_docs):
                raise ValueError("role-frame evidence does not match its document support")
            key, label = (lemma, relation, upos), (roleset, role)
            if key not in model._counts:
                model._keys_by_predicate_relation[(key[0], key[1])].add(key)
            if label in model._counts[key]:
                raise ValueError("duplicate predicate role-frame entry")
            model._counts[key][label] = count
            model._documents[key][label].update(doc_refs)
            model._evidence_refs[key][label].update(refs)
            observed_examples += count
        marker_frames = payload.get("marker_frames", [])
        if not isinstance(marker_frames, list) or len(marker_frames) > 500_000:
            raise ValueError("invalid or oversized marker-conditioned role-frame inventory")
        for frame in marker_frames:
            if not isinstance(frame, dict):
                raise ValueError("invalid marker-conditioned role-frame entry")
            lemma = normalize_lemma(frame.get("lemma", ""))
            relation = _base_relation(frame.get("grammatical_relation", ""))
            upos = str(frame.get("participant_upos", "")).upper()
            marker = normalize_lemma(frame.get("marker", ""))
            roleset, role = str(frame.get("roleset", "")), str(frame.get("role", ""))
            count = frame.get("support_count")
            docs = frame.get("support_documents")
            refs = frame.get("support_evidence_refs")
            if not all((lemma, relation, upos, marker, roleset, role)):
                raise ValueError("marker-conditioned role-frame entry has an empty key")
            if (isinstance(count, bool) or not isinstance(count, int) or count < 1
                or isinstance(docs, bool) or not isinstance(docs, int) or docs < 1 or docs > count):
                raise ValueError("invalid marker-conditioned role-frame support counts")
            if not isinstance(refs, list):
                raise ValueError("invalid marker-conditioned role-frame evidence references")
            doc_refs = set()
            for reference in refs:
                parts = reference.split(".") if isinstance(reference, str) else ()
                if len(parts) != 2 or not all(valid_hash(part) for part in parts):
                    raise ValueError("marker-conditioned role-frame evidence reference is not opaque")
                doc_refs.add(parts[0])
            if len(doc_refs) != docs or not doc_refs.issubset(training_docs):
                raise ValueError("marker-conditioned evidence does not match document support")
            key, label = (lemma, relation, upos, marker), (roleset, role)
            if label in model._marker_counts[key]:
                raise ValueError("duplicate marker-conditioned role-frame entry")
            model._marker_counts[key][label] = count
            model._marker_documents[key][label].update(doc_refs)
            model._marker_evidence_refs[key][label].update(refs)
        if observed_examples != examples:
            raise ValueError("predicate role-frame example total does not match entries")
        model.training_documents.update(training_docs)
        model.training_examples = examples
        return model

    def summary(self) -> dict:
        return {
            "training_documents": len(self.training_documents),
            "training_examples": self.training_examples,
            "predicate_relation_patterns": len(self._counts),
            "marker_conditioned_patterns": len(self._marker_counts),
            "minimum_support_documents": self.min_support_documents,
            "pos_backoff_minimum_support_documents": max(3, self.min_support_documents),
            "pos_backoff_minimum_distinct_participant_upos": 2,
            "max_candidates": self.max_candidates,
        }


@dataclass(frozen=True)
class _RoleLink:
    verb_synset_id: str
    role: str
    participant_synset_id: str
    source_id: str
    relation: str


def _relation_endpoint_synset(
    graph: WordNetLexicalGraph, identifier: str, level: str
) -> tuple[str | None, str | None]:
    if level == "synset":
        item = graph.synsets.get(identifier)
        return (item.synset_id, item.part_of_speech) if item else (None, None)
    item = graph.senses.get(identifier)
    return (item.synset_id, item.part_of_speech) if item else (None, None)


def _wordnet_role_links(graph: WordNetLexicalGraph) -> tuple[_RoleLink, ...]:
    """Build the WordNet verb/participant role edge inventory once per graph."""
    cache_name = "_wise_english_meaning_role_links_v1"
    cached = getattr(graph, cache_name, None)
    if cached is not None:
        return cached

    output: list[_RoleLink] = []
    for edge in graph.relations:
        raw = str(edge.relation).casefold()
        role = _ROLE_ALIASES.get(raw)
        if role is None:
            continue
        source_level = edge.level
        target_level = edge.target_level or edge.level
        source_synset, source_pos = _relation_endpoint_synset(
            graph, edge.source_id, source_level
        )
        target_synset, target_pos = _relation_endpoint_synset(
            graph, edge.target_id, target_level
        )
        if not source_synset or not target_synset:
            continue
        if source_pos == "v" and target_pos == "n":
            verb_synset, participant_synset = source_synset, target_synset
        elif source_pos == "n" and target_pos == "v":
            verb_synset, participant_synset = target_synset, source_synset
        else:
            continue
        output.append(_RoleLink(
            verb_synset_id=verb_synset,
            role=role,
            participant_synset_id=participant_synset,
            source_id=f"{edge.level}:{edge.source_id}->{edge.target_id}",
            relation=raw,
        ))
    result = tuple(output)
    setattr(graph, cache_name, result)
    return result


def _wordnet_role_link_index(
    graph: WordNetLexicalGraph,
) -> dict[str, tuple[_RoleLink, ...]]:
    """Return the immutable verb-synset index, cached with the lexical graph."""
    cache_name = "_wise_english_meaning_role_link_index_v1"
    cached = getattr(graph, cache_name, None)
    if cached is not None:
        return cached
    index: dict[str, list[_RoleLink]] = defaultdict(list)
    for link in _wordnet_role_links(graph):
        index[link.verb_synset_id].append(link)
    result = {
        key: tuple(sorted(values, key=lambda item: (
            item.role, item.participant_synset_id, item.source_id
        )))
        for key, values in index.items()
    }
    setattr(graph, cache_name, result)
    return result


def _synset_lineage(
    graph: WordNetLexicalGraph, sense_id: str, max_hops: int = 2
) -> dict[str, int]:
    """Compute bounded hypernym lineage once per sense and graph."""
    cache_name = "_wise_english_meaning_lineage_v1"
    cache = getattr(graph, cache_name, None)
    if cache is None:
        cache = {}
        setattr(graph, cache_name, cache)
    key = (sense_id, max_hops)
    if key in cache:
        return cache[key]

    sense = graph.senses.get(sense_id)
    if sense is None:
        return {}
    result = {sense.synset_id: 0}
    for synset, depth in graph.related_synsets(
        sense_id, relation="hypernym", max_hops=max_hops
    ):
        previous = result.get(synset.synset_id)
        if previous is None or depth < previous:
            result[synset.synset_id] = depth
    if len(cache) < 65_536:
        cache[key] = result
    return result


def _event_features(
    token: TransferToken, tokens: Sequence[TransferToken]
) -> tuple[str, str, str, str, list[tuple[str, str]]]:
    """Return conservative tense/aspect/polarity/modality and scope operators."""
    index = token.index
    prior = [
        item for item in tokens[max(0, index - 4):index]
        if item.upos not in {"PUNCT"}
    ]
    prior_lemmas = [normalize_lemma(item.lemma) for item in prior]
    local_negators = [
        item for item in prior[-2:]
        if normalize_lemma(item.lemma) in {"not", "never", "n't"}
    ]
    polarity = "negative" if local_negators else "unknown"

    modal = next((
        normalize_lemma(item.lemma)
        for item in reversed(prior)
        if normalize_lemma(item.lemma) in {
            "may", "might", "can", "could", "must", "shall", "would"
        }
    ), None)
    if modal == "must" or modal == "shall":
        modality = "necessary"
    elif modal in {"may", "might", "can", "could"}:
        modality = "possible"
    elif modal == "would":
        modality = "counterfactual"
    else:
        modality = "unknown"

    if any(item == "will" for item in prior_lemmas):
        tense = "future"
    elif token.morphology == "past":
        tense = "past"
    elif token.morphology == "third_person_singular":
        tense = "present"
    else:
        tense = "unspecified"

    has_have = any(item in {"have", "has", "had"} for item in prior_lemmas)
    has_be = any(item in {"be", "am", "is", "are", "was", "were"} for item in prior_lemmas)
    if has_have and has_be and token.morphology == "gerund":
        aspect = "perfect_progressive"
    elif has_have:
        aspect = "perfect"
    elif has_be and token.morphology == "gerund":
        aspect = "progressive"
    else:
        aspect = "unspecified"

    scopes: list[tuple[str, str]] = []
    if local_negators:
        scopes.append(("negation", normalize_lemma(local_negators[-1].surface)))
    if modal:
        scopes.append(("modality", modal))
    return tense, aspect, polarity, modality, scopes


def build_utterance_meaning_v2(
    text: str,
    analyzer: EnglishLinguisticTransfer,
    *,
    role_frames: PredicateRoleFrameLearner | None = None,
    minimum_argument_confidence: float = 0.38,
    max_senses_per_token: int = 8,
    max_wordnet_edges_per_token: int = 12,
    max_role_candidates_per_argument: int = 8,
    utterance_id: str | None = None,
    sense_disambiguator: object | None = None,
    sense_model_parameters: dict | None = None,
    diagnostics: dict | None = None,
    expand_argument_candidates: bool = False,
    max_argument_candidates_per_relation: int | None = None,
    generate_indirect_object_candidates: bool = False,
    generate_adverbial_candidates: bool = False,
    generate_bare_xcomp_candidates: bool = False,
    require_clause_frame_support: bool = False,
    use_marker_conditioned_role_frames: bool = False,
    predicate_rolesets: dict[int, str] | None = None,
) -> UtteranceMeaning:
    """Build a provisional meaning graph from an ordinary English sentence.

    Morphology, POS and argument attachments come from the fitted lightweight
    transfer analyzer. WordNet adds ranked sense and lexical-relation candidates.
    Human-derived predicate frames add predicate-specific PropBank role candidates.
    Every inferred lexical/role edge is hypothesized; nothing is auto-selected.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if not callable(getattr(analyzer, "analyze", None)):
        raise TypeError("analyzer must expose analyze(text)")
    if not 0.0 <= minimum_argument_confidence <= 1.0:
        raise ValueError("minimum_argument_confidence must be between zero and one")
    for value, label, maximum in (
        (max_senses_per_token, "max_senses_per_token", 32),
        (max_wordnet_edges_per_token, "max_wordnet_edges_per_token", 128),
        (max_role_candidates_per_argument, "max_role_candidates_per_argument", 32),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= maximum:
            raise ValueError(f"{label} must be between 1 and {maximum}")

    if sense_disambiguator is not None and analyzer.graph is None:
        raise ValueError("a contextual sense disambiguator requires an Open English WordNet graph")
    if sense_model_parameters is not None:
        if not isinstance(sense_model_parameters, dict):
            raise TypeError("sense_model_parameters must be a mapping")
        allowed_parameters = {
            "feature_alpha", "prior_weight", "context_scale", "word_weight",
            "position_weight", "pos_weight", "wide_context_weight",
            "syntactic_weight", "semantic_weight", "role_relation_weight",
        }
        unknown_parameters = set(sense_model_parameters) - allowed_parameters
        if unknown_parameters:
            raise ValueError(f"unsupported sense model parameters: {sorted(unknown_parameters)}")
    if not isinstance(expand_argument_candidates, bool):
        raise TypeError("expand_argument_candidates must be a boolean")
    if not isinstance(generate_indirect_object_candidates, bool):
        raise TypeError("generate_indirect_object_candidates must be a boolean")
    if not isinstance(generate_adverbial_candidates, bool):
        raise TypeError("generate_adverbial_candidates must be a boolean")
    if not isinstance(generate_bare_xcomp_candidates, bool):
        raise TypeError("generate_bare_xcomp_candidates must be a boolean")
    if not isinstance(require_clause_frame_support, bool):
        raise TypeError("require_clause_frame_support must be a boolean")
    if not isinstance(use_marker_conditioned_role_frames, bool):
        raise TypeError("use_marker_conditioned_role_frames must be a boolean")
    if predicate_rolesets is not None:
        if not isinstance(predicate_rolesets, dict):
            raise TypeError("predicate_rolesets must be a mapping from token index to roleset")
        if any(
            isinstance(index, bool) or not isinstance(index, int) or index < 0
            or not isinstance(roleset, str) or not roleset.strip()
            for index, roleset in predicate_rolesets.items()
        ):
            raise ValueError("predicate_rolesets contains an invalid token index or roleset")
    if max_argument_candidates_per_relation is not None:
        analysis: LinguisticTransferAnalysis = analyzer.analyze(
            text,
            expand_argument_candidates=expand_argument_candidates,
            max_argument_candidates_per_relation=max_argument_candidates_per_relation,
            generate_indirect_object_candidates=generate_indirect_object_candidates,
            generate_adverbial_candidates=generate_adverbial_candidates,
            generate_bare_xcomp_candidates=generate_bare_xcomp_candidates,
            require_clause_frame_support=require_clause_frame_support,
        )
    elif expand_argument_candidates:
        analysis = analyzer.analyze(
            text, expand_argument_candidates=True,
            generate_indirect_object_candidates=generate_indirect_object_candidates,
            generate_adverbial_candidates=generate_adverbial_candidates,
            generate_bare_xcomp_candidates=generate_bare_xcomp_candidates,
            require_clause_frame_support=require_clause_frame_support,
        )
    else:
        analysis = analyzer.analyze(
            text, generate_indirect_object_candidates=generate_indirect_object_candidates,
            generate_adverbial_candidates=generate_adverbial_candidates,
            generate_bare_xcomp_candidates=generate_bare_xcomp_candidates,
            require_clause_frame_support=require_clause_frame_support,
        )
    tokens = analysis.tokens
    token_by_index = {item.index: item for item in tokens}
    graph = analyzer.graph
    wid = utterance_id or _stable_id("utterance", text)
    evidence: dict[str, MeaningEvidence] = {}
    mentions: dict[str, MeaningMention] = {}
    predicates: dict[str, PredicateNode] = {}
    entities: dict[str, EntityNode] = {}
    relations: dict[str, SemanticRelation] = {}
    unresolved: dict[str, UnresolvedSpan] = {}
    predicate_by_head: dict[int, str] = {}
    predicate_by_token: dict[int, str] = {}
    mention_by_token: dict[int, str] = {}
    # The transfer analyzer anchors copular clauses on the AUX token but
    # records the nominal/adjectival complement as the lexical predicate.
    copular_complement_by_head: dict[int, int] = {}
    for argument in analysis.arguments:
        head_token = token_by_index.get(argument.head_index)
        child_token = token_by_index.get(argument.child_index)
        if (
            head_token is not None and child_token is not None
            and head_token.upos == "AUX"
            and (
                normalize_lemma(head_token.lemma) == "be"
                or head_token.surface.casefold() in {
                    "am", "is", "are", "was", "were", "been", "being"
                }
            )
            and argument.relation in {"attr", "acomp"}
            and child_token.upos in {"NOUN", "PROPN", "ADJ"}
        ):
            copular_complement_by_head[argument.head_index] = argument.child_index
    event_head_indices = {
        item.index for item in tokens if item.upos == "VERB"
    } | set(copular_complement_by_head)
    predicate_token_by_head = {
        head_index: copular_complement_by_head.get(head_index, head_index)
        for head_index in event_head_indices
    }
    predicate_token_indices = set(predicate_token_by_head.values())
    role_links_by_verb = (
        _wordnet_role_link_index(graph) if graph is not None else {}
    )

    def add_evidence(
        kind: str, value: str, source: str, *, token: TransferToken | None = None,
        source_ref: str | None = None, confidence: float | None = None,
    ) -> str:
        occurrence_span = (
            (token.start, token.end) if token is not None else None
        )
        identifier = _stable_id(
            "evidence", wid, kind, value, source, source_ref, occurrence_span
        )
        item = MeaningEvidence(
            evidence_id=identifier,
            kind=kind,
            value=value,
            source=source,
            confidence=confidence,
            start=token.start if token is not None else None,
            end=token.end if token is not None else None,
            source_ref=source_ref,
        )
        existing = evidence.get(identifier)
        if existing is not None and existing != item:
            raise ValueError(f"evidence ID collision: {identifier}")
        evidence[identifier] = item
        return identifier

    def concept_node(synset_id: str) -> str:
        node_id = _stable_id("wordnet-synset", graph.version, synset_id)
        if node_id not in entities:
            synset = graph.synsets.get(synset_id)
            gloss = " ".join(synset.definitions) if synset is not None else ""
            label = (synset_id + ": " + gloss[:180]).strip()
            entities[node_id] = EntityNode(
                entity_id=node_id,
                label=label or synset_id,
                categories=("lexical_concept_candidate",),
                evidence_ids=(),
            )
        return node_id

    def add_relation(
        source_id: str, label: str, target_id: str, relation_type: str,
        claim_status: str, evidence_id: str | tuple[str, ...],
        *, confidence: float | None = None,
    ) -> None:
        evidence_ids = (
            (evidence_id,) if isinstance(evidence_id, str)
            else tuple(sorted(set(evidence_id)))
        )
        identifier = _stable_id(
            "relation", wid, source_id, label, target_id, relation_type, evidence_ids
        )
        relations[identifier] = SemanticRelation(
            relation_id=identifier,
            source_id=source_id,
            label=label,
            target_id=target_id,
            relation_type=relation_type,
            polarity="positive",
            claim_status=claim_status,
            confidence=confidence,
            evidence_ids=evidence_ids,
        )

    has_evidence_tokens = any(
        item.upos != "PUNCT"
        and bool(item.surface.strip())
        and (item.upos in _CONTENT_POS or item.upos == "X")
        for item in tokens
    )
    def digest_value(digest, label: str, value: object) -> None:
        digest.update(label.encode("utf-8"))
        digest.update(b"\0")
        digest.update(repr(value).encode("utf-8"))
        digest.update(b"\0")

    def digest_mapping(digest, label: str, mapping: object) -> None:
        """Hash fitted mappings in deterministic order without copying their full state."""
        if not hasattr(mapping, "keys") or not hasattr(mapping, "__getitem__"):
            return
        for key in sorted(mapping.keys(), key=repr):
            value = mapping[key]
            digest_value(digest, f"{label}.key", key)
            if hasattr(value, "keys") and hasattr(value, "__getitem__"):
                for nested_key in sorted(value.keys(), key=repr):
                    digest_value(
                        digest, f"{label}.item",
                        (nested_key, value[nested_key]),
                    )
            elif isinstance(value, (set, frozenset, list, tuple)):
                for nested_value in sorted(value, key=repr):
                    digest_value(digest, f"{label}.value", nested_value)
            else:
                digest_value(digest, f"{label}.value", value)

    analyzer_snapshot = getattr(
        analyzer, "_wise_english_meaning_snapshot_v1", None
    )
    if analyzer_snapshot is None:
        analyzer_digest = hashlib.sha256()
        digest_value(analyzer_digest, "schema", ENGLISH_MEANING_GRAPH_SCHEMA)
        digest_value(
            analyzer_digest, "wordnet_version",
            getattr(graph, "version", "none"),
        )
        analyzer_training_sentences = int(getattr(analyzer, "training_sentences", 0))
        analyzer_training_tokens = int(getattr(analyzer, "training_tokens", 0))
        digest_value(analyzer_digest, "training_sentences", analyzer_training_sentences)
        digest_value(analyzer_digest, "training_tokens", analyzer_training_tokens)

        for name in ("form_pos", "lemma_pos", "root_pos", "edge_counts", "edge_totals",
                     "verb_occurrences", "verb_relation_counts",
                     "verb_relation_child_pos_counts", "verb_oblique_marker_counts",
                     "verb_oblique_marker_totals"):
            digest_mapping(analyzer_digest, f"analyzer.{name}", getattr(analyzer, name, {}))

        morphology = getattr(analyzer, "morphology", None)
        morphology_rule_count = len(getattr(morphology, "rules", ()))
        for name in ("min_support", "min_confidence", "min_margin"):
            digest_value(
                analyzer_digest, f"morphology.{name}",
                getattr(morphology, name, None),
            )
        morphology_rules = sorted(
            (
                rule.surface_suffix, rule.lemma_suffix,
                rule.feature_family, rule.support,
            )
            for rule in getattr(morphology, "rules", ())
        )
        for rule in morphology_rules:
            digest_value(analyzer_digest, "morphology.rule", rule)
        digest_mapping(
            analyzer_digest, "morphology.exact_lemmas",
            getattr(morphology, "_exact_lemmas", {}),
        )
        digest_mapping(
            analyzer_digest, "morphology.pairs",
            getattr(morphology, "_pairs", {}),
        )

        analyzer_fingerprint = analyzer_digest.hexdigest()[:24]
        analyzer_snapshot = (
            analyzer_fingerprint,
            analyzer_training_sentences,
            analyzer_training_tokens,
            morphology_rule_count,
        )
        setattr(analyzer, "_wise_english_meaning_snapshot_v1", analyzer_snapshot)

    (
        analyzer_fingerprint,
        analyzer_training_sentences,
        analyzer_training_tokens,
        analyzer_morphology_rule_count,
    ) = analyzer_snapshot
    analyzer_model_evidence_id = add_evidence(
        "linguistic_analyzer_model_snapshot",
        f"training_sentences={analyzer_training_sentences};"
        f"training_tokens={analyzer_training_tokens};"
        f"morphology_rules={analyzer_morphology_rule_count};"
        f"snapshot={analyzer_fingerprint};"
        f"wordnet_version={getattr(graph, 'version', 'none')}",
        "WISE.EnglishLinguisticTransfer.v1",
        source_ref=f"linguistic_model_snapshot:{analyzer_fingerprint}",
        confidence=None,
    )

    semcor_model_evidence_id: str | None = None
    semcor_model_fingerprint: str | None = None
    semcor_sense_counts: dict = {}
    if sense_disambiguator is not None:
        semcor_sense_counts = getattr(sense_disambiguator, "sense_counts", {})
        semcor_snapshot = getattr(
            sense_disambiguator, "_wise_sense_model_snapshot_v1", None
        )
        if semcor_snapshot is None:
            semcor_digest = hashlib.sha256()
            digest_value(semcor_digest, "schema", "WISE.SparseSenseDisambiguator.v1")
            digest_value(
                semcor_digest, "wordnet_version",
                getattr(graph, "version", "none"),
            )
            digest_value(
                semcor_digest, "alpha",
                float(getattr(sense_disambiguator, "alpha", 0.0)),
            )
            for name in (
                "sense_counts", "feature_counts", "feature_totals",
                "document_feature_counts", "document_feature_totals",
                "global_document_feature_counts", "global_document_totals",
                "genre_sense_counts", "genre_document_totals",
                "genre_feature_counts", "genre_sense_feature_counts",
                "vocabularies", "fit_stats",
            ):
                digest_mapping(
                    semcor_digest, f"semcor.{name}",
                    getattr(sense_disambiguator, name, {}),
                )
            for training_key in sorted(
                getattr(sense_disambiguator, "training_keys", ()), key=repr
            ):
                digest_value(semcor_digest, "semcor.training_key", training_key)

            semcor_state_fingerprint = semcor_digest.hexdigest()[:24]
            model_training_examples = sum(
                sum(counts.values()) for counts in semcor_sense_counts.values()
            )
            semcor_snapshot = (
                semcor_state_fingerprint,
                len(semcor_sense_counts),
                model_training_examples,
            )
            setattr(
                sense_disambiguator,
                "_wise_sense_model_snapshot_v1",
                semcor_snapshot,
            )
        (
            semcor_state_fingerprint,
            semcor_training_lemma_pos_pairs,
            model_training_examples,
        ) = semcor_snapshot
        scoring_parameters = tuple(sorted(
            (sense_model_parameters or {}).items(), key=lambda item: item[0]
        ))
        scoring_digest = hashlib.sha256()
        digest_value(
            scoring_digest, "scoring_schema",
            "WISE.SparseSenseDisambiguator.Scoring.v1",
        )
        digest_value(scoring_digest, "model_state", semcor_state_fingerprint)
        for key, value in scoring_parameters:
            digest_value(scoring_digest, f"scoring_parameter.{key}", value)
        semcor_model_fingerprint = scoring_digest.hexdigest()[:24]
        semcor_model_evidence_id = add_evidence(
            "semcor_context_model_snapshot",
            f"training_lemma_pos_pairs={semcor_training_lemma_pos_pairs};"
            f"training_sense_annotations={model_training_examples};"
            f"snapshot={semcor_model_fingerprint};"
            f"parameters={scoring_parameters}",
            "WISE.SparseSenseDisambiguator.v1 / SemCor train document split",
            source_ref=f"semcor_model_snapshot:{semcor_model_fingerprint}",
            confidence=None,
        )

    # Empty or function-word-only utterances have no token node to cite
    # model snapshots. Do not emit orphaned model evidence in those graphs.
    if not has_evidence_tokens:
        evidence.pop(analyzer_model_evidence_id, None)
        analyzer_model_evidence_id = None
        if semcor_model_evidence_id is not None:
            evidence.pop(semcor_model_evidence_id, None)
            semcor_model_evidence_id = None

    # First construct source-grounded token mentions and ranked lexical senses.
    ranked_senses_by_token: dict[int, tuple[object, ...]] = {}
    contextual_model_senses_by_token: dict[int, tuple[tuple[str, float], ...]] = {}
    token_evidence_by_token: dict[int, tuple[str, ...]] = {}
    wordnet_relation_counter = 0
    for token in tokens:
        if token.upos == "PUNCT" or not token.surface.strip():
            continue
        if token.upos not in _CONTENT_POS and token.upos != "X":
            continue
        is_predicate = token.index in predicate_token_indices
        mention_id = _stable_id("mention", wid, token.index, token.start, token.end)
        mention_by_token[token.index] = mention_id

        token_evidence_id = add_evidence(
            "token_analysis",
            f"surface={token.surface};lemma={token.lemma};upos={token.upos};morph={token.morphology};"
            f"lemma_confidence={token.lemma_confidence:.4f};pos_confidence={token.pos_confidence:.4f}",
            "WISE.EnglishLinguisticTransfer.v1",
            token=token,
            source_ref=f"token:{token.index}",
            confidence=None,
        )
        token_evidence_ids = tuple(
            item for item in (token_evidence_id, analyzer_model_evidence_id,
                              semcor_model_evidence_id)
            if item is not None
        )
        token_evidence_by_token[token.index] = token_evidence_ids
        sense_candidates: list[MeaningCandidate] = []
        candidate_synset_seen: set[str] = set()
        pos = _WORDNET_POS.get(token.upos)
        ranking = None
        if graph is not None and pos is not None:
            ranking = graph.rank_senses_by_context(token.lemma, text, pos)
            candidate_rows = ranking.candidates[:max_senses_per_token]
            ranked_senses_by_token[token.index] = tuple(candidate_rows)
            for rank, candidate in enumerate(candidate_rows, 1):
                synset = graph.synsets.get(candidate.sense.synset_id)
                gloss = " ".join(synset.definitions) if synset else ""
                candidate_id = _stable_id(
                    "sense-candidate", graph.version, candidate.sense.sense_id,
                    mention_id,
                )
                sense_evidence = add_evidence(
                    "wordnet_sense_candidate",
                    f"rank={rank};sense_id={candidate.sense.sense_id};"
                    f"synset_id={candidate.sense.synset_id};overlap={candidate.score:.6f};"
                    f"matched_terms={','.join(candidate.matched_terms)};status={ranking.status}",
                    f"OpenEnglishWordNet:{graph.version}",
                    token=token,
                    source_ref=f"sense:{candidate.sense.sense_id}",
                    confidence=None,
                )
                candidate_synset_seen.add(candidate.sense.synset_id)
                sense_candidates.append(MeaningCandidate(
                    candidate_id=candidate_id,
                    label=f"{candidate.sense.synset_id}: {gloss[:160]}".strip(),
                    kind="wordnet_synset_candidate",
                    source=f"OpenEnglishWordNet:{graph.version}",
                    confidence=None,
                    evidence_ids=tuple((*token_evidence_ids, sense_evidence)),
                ))
                synset_node = concept_node(candidate.sense.synset_id)
                add_relation(
                    mention_id, "candidate_sense", synset_node,
                    "lexical_sense_candidate", "hypothesized",
                    tuple((*token_evidence_ids, sense_evidence)),
                )

                # Preserve source WordNet edges as candidates tied to this
                # unresolved sense. No edge is promoted to a truth assertion.
                outgoing = (
                    *graph.relations_for_sense(candidate.sense.sense_id),
                    *graph.relations_for_synset(candidate.sense.synset_id),
                )
                for edge in outgoing[:max_wordnet_edges_per_token]:
                    if edge.level == "synset":
                        source_synset_id = edge.source_id
                    else:
                        source_sense = graph.senses.get(edge.source_id)
                        source_synset_id = source_sense.synset_id if source_sense else None
                    target_level = edge.target_level or edge.level
                    target_synset_id, _target_pos = _relation_endpoint_synset(
                        graph, edge.target_id, target_level
                    )
                    if not source_synset_id or not target_synset_id:
                        continue
                    source_node = concept_node(source_synset_id)
                    target_node = concept_node(target_synset_id)
                    relation_evidence = add_evidence(
                        "wordnet_relation_candidate",
                        f"relation={edge.relation};level={edge.level};"
                        f"source={edge.source_id};target={edge.target_id};"
                        f"target_level={target_level};supporting_sense={candidate.sense.sense_id}",
                        f"OpenEnglishWordNet:{graph.version}",
                        token=token,
                        source_ref=f"wordnet:{edge.level}:{edge.source_id}:{edge.relation}:{edge.target_id}",
                        confidence=None,
                    )
                    add_relation(
                        source_node, edge.relation, target_node,
                        "wordnet_relation_candidate", "hypothesized",
                        tuple((*token_evidence_ids, sense_evidence, relation_evidence)),
                    )
                    wordnet_relation_counter += 1

        # Add the trained SemCor contextual model as an independent ranking
        # source. Its scores remain evidence, never a committed sense choice.
        if sense_disambiguator is not None and graph is not None and pos is not None:
            from .word_sense_v16 import (
                WordSenseExample,
                _context_for_token,
            )
            penn_tags = [_transfer_upos_to_penn(item) for item in tokens]
            lemmas = [item.lemma for item in tokens]
            context_terms, context_features = _context_for_token(
                lemmas, penn_tags, token.index, 5
            )
            example = WordSenseExample(
                document_id="runtime-inference",
                genre="runtime",
                sentence_id=wid,
                token_index=token.index,
                lemma=normalize_lemma(token.lemma),
                part_of_speech=pos,
                gold_synset_id="",
                context_terms=context_terms,
                context_features=context_features,
            )
            prediction = sense_disambiguator.predict(
                example,
                graph,
                method="contextual_log_odds",
                **(sense_model_parameters or {}),
            )
            ranked_model = tuple(prediction.ranked_synsets[:max_senses_per_token])
            if ranked_model:
                contextual_model_senses_by_token[token.index] = ranked_model
            for rank, (synset_id, score) in enumerate(ranked_model, 1):
                synset = graph.synsets.get(synset_id)
                if synset is None:
                    continue
                model_candidate_id = _stable_id(
                    "semcor-context-sense", graph.version, synset_id, mention_id
                )
                model_evidence_id = add_evidence(
                    "semcor_contextual_sense_candidate",
                    f"rank={rank};synset_id={synset_id};uncalibrated_ranking_weight={score:.8f};"
                    f"training_sense_examples={semcor_sense_counts.get((normalize_lemma(token.lemma), pos), {}).get(synset_id, 0)};"
                    f"model_snapshot={semcor_model_fingerprint};"
                    f"prediction_status={prediction.status};model_method={prediction.method}",
                    "WISE.WordSensePrediction.v1 / SemCor-trained contextual model",
                    token=token,
                    source_ref=f"semcor_contextual_model:{semcor_model_fingerprint}:{synset_id}",
                    confidence=None,
                )
                if synset_id not in candidate_synset_seen:
                    candidate_synset_seen.add(synset_id)
                    sense_candidates.append(MeaningCandidate(
                        candidate_id=model_candidate_id,
                        label=f"{synset_id}: " + " ".join(synset.definitions)[:160],
                        kind="semcor_contextual_sense_candidate",
                        source="WISE.WordSensePrediction.v1",
                        confidence=None,
                        evidence_ids=tuple((
                            *token_evidence_ids,
                            model_evidence_id,
                        )),
                    ))
                else:
                    # When two independent sources suggest the same synset,
                    # preserve both source records on one sense candidate.
                    for candidate_index, existing in enumerate(sense_candidates):
                        if existing.label.startswith(synset_id + ":"):
                            sense_candidates[candidate_index] = replace(
                                existing,
                                evidence_ids=tuple(sorted(
                                    set(existing.evidence_ids)
                                    | set(token_evidence_ids)
                                    | {model_evidence_id}
                                )),
                            )
                            break
                add_relation(
                    mention_id, "candidate_sense_contextual_model",
                    concept_node(synset_id), "lexical_sense_candidate",
                    "hypothesized",
                    tuple((*token_evidence_ids, model_evidence_id)),
                )

        if is_predicate:
            grounding_status = "not_required"
        elif len(sense_candidates) >= 2:
            grounding_status = "ambiguous"
        else:
            grounding_status = "unresolved"
        mentions[mention_id] = MeaningMention(
            mention_id=mention_id,
            surface=token.surface,
            start=token.start,
            end=token.end,
            mention_type="predicate" if is_predicate else (
                "entity" if token.upos in {"NOUN", "PROPN", "PRON"} else "lexical"
            ),
            entity_id=None,
            grounding_status=grounding_status,
            candidates=tuple(sense_candidates) if not is_predicate else (),
            evidence_ids=token_evidence_ids,
        )

        if is_predicate:
            predicate_id = _stable_id("predicate", wid, token.index, token.lemma)
            predicate_by_token[token.index] = predicate_id
            predicates[predicate_id] = PredicateNode(
                predicate_id=predicate_id,
                lemma=token.lemma,
                mention_id=mention_id,
                sense_candidates=tuple(sense_candidates),
                selected_sense_id=None,
                status="unresolved",
                evidence_ids=token_evidence_ids,
            )
        if token.upos == "X":
            unresolved_id = _stable_id("unresolved", wid, token.index, token.start, token.end)
            unresolved[unresolved_id] = UnresolvedSpan(
                unresolved_id=unresolved_id,
                surface=token.surface,
                start=token.start,
                end=token.end,
                reason="token_has_no_supported_part_of_speech_or_lexical_grounding",
                source="WISE.EnglishLinguisticTransfer.v1",
            )

    # Map the transfer parser's syntactic head (including copular AUX heads)
    # to the lexical predicate anchor represented in the meaning graph.
    for head_index, predicate_token_index in predicate_token_by_head.items():
        predicate_id = predicate_by_token.get(predicate_token_index)
        if predicate_id is not None:
            predicate_by_head[head_index] = predicate_id

    # Keep only argument hypotheses above the configured screening threshold.
    arguments_by_head: dict[int, list[ArgumentHypothesis]] = defaultdict(list)
    for argument in analysis.arguments:
        if argument.confidence >= minimum_argument_confidence:
            if argument.head_index in predicate_by_head and argument.child_index in mention_by_token:
                arguments_by_head[argument.head_index].append(argument)

    events: dict[int, EventFrame] = {}
    scope_operators: dict[str, ScopeOperator] = {}
    for head_index, predicate_id in sorted(predicate_by_head.items()):
        token = token_by_index[head_index]
        lexical_predicate_token = token_by_index[predicate_token_by_head[head_index]]
        assignments: list[RoleAssignment] = []
        event_evidence_ids: set[str] = set(predicates[predicate_id].evidence_ids)
        event_id = _stable_id("event", wid, head_index, token.lemma)
        for argument in arguments_by_head.get(head_index, ()):
            # A copular attribute/adjectival complement supplies the lexical
            # predicate anchor; do not also attach that same mention as its
            # own event participant.
            if (
                head_index in copular_complement_by_head
                and argument.child_index == copular_complement_by_head[head_index]
                and argument.relation in {"attr", "acomp"}
            ):
                continue
            child = token_by_index[argument.child_index]
            participant_mention_id = mention_by_token[argument.child_index]
            argument_evidence_id = add_evidence(
                "grammatical_argument_hypothesis",
                f"dependency={argument.relation};source={argument.source};"
                f"marker={argument.marker or 'none'};raw_score={argument.confidence:.4f}",
                "WISE.EnglishLinguisticTransfer.v1",
                token=child,
                source_ref=f"predicate_token:{head_index};participant_token:{argument.child_index}",
                confidence=None,
            )
            effective_relation = argument.relation
            if (
                effective_relation == "nsubj"
                and _is_passive_predicate(lexical_predicate_token, tokens)
            ):
                effective_relation = "nsubj:pass"
            assignments.append(RoleAssignment(
                mention_id=participant_mention_id,
                semantic_role="unresolved",
                grammatical_role=effective_relation,
                confidence=None,
                evidence_ids=(argument_evidence_id,),
            ))
            event_evidence_ids.add(argument_evidence_id)

        tense, aspect, polarity, modality, scopes = _event_features(token, tokens)
        event_scope_ids: list[str] = []
        for scope_kind, scope_value in scopes:
            scope_evidence_id = add_evidence(
                f"scope_{scope_kind}_hypothesis",
                f"value={scope_value};predicate={token.lemma};scope_is_local_heuristic",
                "WISE.EnglishLinguisticTransfer.v1",
                token=token,
                source_ref=f"predicate_token:{head_index}",
                confidence=None,
            )
            scope_id = _stable_id("scope", wid, head_index, scope_kind, scope_value)
            scope_operators[scope_id] = ScopeOperator(
                operator_id=scope_id,
                kind=scope_kind,
                value=scope_value,
                target_id=event_id,
                confidence=None,
                evidence_ids=(scope_evidence_id,),
            )
            event_scope_ids.append(scope_id)
            event_evidence_ids.add(scope_evidence_id)

        events[head_index] = EventFrame(
            event_id=event_id,
            predicate_id=predicate_id,
            participants=tuple(assignments),
            tense=tense,
            aspect=aspect,
            polarity=polarity,
            modality=modality,
            claim_status="hypothesized",
            status="candidate",
            confidence=None,
            evidence_ids=tuple(sorted(event_evidence_ids)),
        )

    # Add predicate-specific role proposals learned from training documents.
    # They are hypotheses, not selected semantic-role assignments.
    propbank_candidate_count = 0
    if role_frames is not None:
        for head_index, arguments in arguments_by_head.items():
            predicate_token = token_by_index[predicate_token_by_head[head_index]]
            if predicate_token.upos != "VERB":
                continue
            event = events[head_index]
            roleset_filter = (
                None if predicate_rolesets is None
                else predicate_rolesets.get(predicate_token.index)
            )
            if predicate_rolesets is not None and roleset_filter is None:
                continue
            for argument in arguments:
                child = token_by_index[argument.child_index]
                for candidate in role_frames.candidates(
                    predicate_token.lemma,
                    "nsubj:pass" if (
                        argument.relation == "nsubj"
                        and _is_passive_predicate(predicate_token, tokens)
                    ) else argument.relation,
                    child.upos,
                    marker=(argument.marker if use_marker_conditioned_role_frames else None),
                    roleset_filter=roleset_filter,
                )[:max_role_candidates_per_argument]:
                    mention_id = mention_by_token[argument.child_index]
                    role_evidence_id = add_evidence(
                        "predicate_specific_role_frame_candidate",
                        f"roleset={candidate.roleset};role={candidate.role};"
                        f"support_count={candidate.support_count};"
                        f"support_documents={candidate.support_documents};"
                        f"participant_pos_match={candidate.match_level};"
                        f"participant_pos_support={','.join(candidate.support_participant_pos)};"
                        f"grammatical_relation={candidate.grammatical_relation};"
                        f"marker={candidate.marker or 'unspecified'}",
                        "MASC-CONLL/CoNLL-2008 training split",
                        token=child,
                        source_ref=f"predicate={predicate_token.lemma};training_documents={candidate.support_documents}",
                        confidence=None,
                    )
                    training_support_evidence_ids = tuple(
                        add_evidence(
                            "human_role_frame_training_support",
                            f"predicate={candidate.lemma};roleset={candidate.roleset};"
                            f"role={candidate.role};"
                            f"independent_document_support={candidate.support_documents};"
                            f"opaque_training_ref={reference}",
                            "MASC-CONLL/CoNLL-2008 document-disjoint training split",
                            source_ref=f"masc_training_support:{reference}",
                            confidence=None,
                        )
                        for reference in candidate.support_evidence_refs
                    )
                    add_relation(
                        event.event_id,
                        f"candidate_propbank_role:{candidate.roleset}:{candidate.role}",
                        mention_id,
                        "predicate_specific_role_candidate",
                        "hypothesized",
                        tuple((
                            role_evidence_id,
                            analyzer_model_evidence_id,
                            *training_support_evidence_ids,
                        )),
                    )
                    propbank_candidate_count += 1

    # Add WordNet predicate-specific semantic-role proposals. These are
    # sense-conditioned candidates; ambiguity is preserved rather than collapsed.
    wordnet_role_candidate_count = 0
    if graph is not None and role_links_by_verb:
        for head_index, arguments in arguments_by_head.items():
            predicate_token = token_by_index[predicate_token_by_head[head_index]]
            if predicate_token.upos != "VERB":
                continue
            event = events[head_index]
            verb_senses = graph.senses_for(predicate_token.lemma, "v")
            verb_lineages = {
                sense.sense_id: _synset_lineage(graph, sense.sense_id, max_hops=2)
                for sense in verb_senses[:max_senses_per_token]
            }
            for argument in arguments:
                child = token_by_index[argument.child_index]
                effective_relation = (
                    "nsubj:pass" if (
                        argument.relation == "nsubj"
                        and _is_passive_predicate(predicate_token, tokens)
                    ) else argument.relation
                )
                allowed = set(_SYNTAX_ROLE_ALLOWLIST.get(
                    effective_relation, frozenset()
                ))
                if argument.relation in {"obl", "obl:agent"}:
                    allowed.update(_MARKER_ROLE_ALLOWLIST.get(
                        normalize_lemma(argument.marker or ""), frozenset()
                    ))
                if not allowed:
                    continue
                noun_senses = graph.senses_for(child.lemma, "n")
                noun_lineages = {
                    sense.sense_id: _synset_lineage(graph, sense.sense_id, max_hops=2)
                    for sense in noun_senses[:max_senses_per_token]
                }
                matches: set[tuple[str, str, str, str, int]] = set()
                for verb_sense_id, verb_lineage in verb_lineages.items():
                    for verb_synset in verb_lineage:
                        for link in role_links_by_verb.get(verb_synset, ()):
                            if link.role not in allowed:
                                continue
                            for noun_sense_id, noun_lineage in noun_lineages.items():
                                if link.participant_synset_id in noun_lineage:
                                    matches.add((
                                        verb_sense_id, noun_sense_id, link.role,
                                        link.source_id,
                                        verb_lineage[verb_synset] + noun_lineage[link.participant_synset_id],
                                    ))
                ranked_matches = sorted(matches, key=lambda item: (
                    item[4], item[2], item[0], item[1], item[3]
                ))
                for verb_sense_id, noun_sense_id, role, source_id, depth in ranked_matches[
                    :max_role_candidates_per_argument
                ]:
                    role_evidence_id = add_evidence(
                        "wordnet_semantic_role_candidate",
                        f"role={role};verb_sense={verb_sense_id};"
                        f"participant_sense={noun_sense_id};lineage_depth={depth};"
                        f"wordnet_edge={source_id};grammatical_relation={effective_relation}",
                        f"OpenEnglishWordNet:{graph.version}",
                        token=child,
                        source_ref=source_id,
                        confidence=None,
                    )
                    add_relation(
                        event.event_id,
                        f"candidate_semantic_role:{role}",
                        mention_by_token[argument.child_index],
                        "wordnet_semantic_role_candidate",
                        "hypothesized",
                        tuple((
                            *token_evidence_by_token.get(head_index, ()),
                            *token_evidence_by_token.get(argument.child_index, ()),
                            role_evidence_id,
                        )),
                    )
                    wordnet_role_candidate_count += 1

    result = UtteranceMeaning(
        utterance_id=wid,
        text=text,
        mentions=tuple(sorted(
            mentions.values(), key=lambda item: (item.start, item.end, item.mention_id)
        )),
        entities=tuple(sorted(entities.values(), key=lambda item: item.entity_id)),
        predicates=tuple(sorted(predicates.values(), key=lambda item: item.predicate_id)),
        events=tuple(sorted(events.values(), key=lambda item: item.event_id)),
        relations=tuple(sorted(relations.values(), key=lambda item: item.relation_id)),
        scope_operators=tuple(sorted(
            scope_operators.values(), key=lambda item: item.operator_id
        )),
        evidence=tuple(sorted(evidence.values(), key=lambda item: item.evidence_id)),
        unresolved=tuple(sorted(
            unresolved.values(), key=lambda item: (item.start, item.end, item.unresolved_id)
        )),
    )
    if diagnostics is not None:
        diagnostics.clear()
        diagnostics.update({
            "tokens": len(tokens),
            "mentions": len(mentions),
            "entities": len(entities),
            "predicates": len(predicates),
            "candidate_events": len(events),
            "grammatical_arguments": sum(len(item.participants) for item in events.values()),
            "lexical_candidate_relations": sum(
                item.label == "candidate_sense" for item in relations.values()
            ),
            "wordnet_relation_candidates": wordnet_relation_counter,
            "contextual_model_sense_candidates": sum(
                len(values) for values in contextual_model_senses_by_token.values()
            ),
            "wordnet_role_candidates": wordnet_role_candidate_count,
            "predicate_role_frame_candidates": propbank_candidate_count,
            "unresolved_spans": len(unresolved),
            "all_relations_hypothesized": all(
                item.claim_status == "hypothesized" for item in relations.values()
            ),
            "executable": result.executable,
        })
    return result
