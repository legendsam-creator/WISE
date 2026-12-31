"""Document-level composition over WISE's evidence-carrying utterance graphs.

All links produced here are candidates. The module never resolves an antecedent,
asserts a clause attachment, selects a speech act, or authorizes execution.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Sequence

from wise_n.utterance_meaning_v1 import MeaningEvidence, UtteranceMeaning

SCHEMA = "WISE.DocumentMeaning.v1"
_PRONOUNS = {"he", "him", "his", "she", "her", "hers", "it", "its",
             "they", "them", "their", "theirs", "this", "that", "these", "those"}
_PLURAL_PRONOUNS = {"they", "them", "their", "theirs", "these", "those"}
_CONNECTORS = {
    "because": "cause", "since": "cause", "although": "concession",
    "though": "concession", "when": "temporal", "while": "temporal",
    "before": "temporal", "after": "temporal", "if": "condition",
    "unless": "condition", "that": "complement", "who": "relative",
    "whom": "relative", "which": "relative", "whose": "relative",
    "and": "coordination", "but": "contrast", "or": "alternative",
}


def _id(kind: str, *parts: object) -> str:
    raw = "\x1f".join((kind, *(str(p) for p in parts))).encode("utf-8")
    return kind + "-" + hashlib.sha256(raw).hexdigest()[:20]


@dataclass(frozen=True)
class ParagraphNode:
    paragraph_id: str
    start: int
    end: int
    utterance_ids: tuple[str, ...]
    evidence_ids: tuple[str, ...]


@dataclass(frozen=True)
class ClauseNode:
    clause_id: str
    utterance_id: str
    event_id: str
    predicate_id: str
    start: int
    end: int
    parent_clause_id: str | None = None
    relation: str = "root_or_unattached"
    connective: str | None = None
    status: str = "candidate"
    evidence_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class DiscourseReference:
    link_id: str
    source_utterance_id: str
    source_mention_id: str
    target_utterance_id: str
    target_mention_id: str
    relation: str
    rank: int
    confidence: float
    status: str = "candidate"
    evidence_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class SpeechActFrame:
    utterance_id: str
    act: str
    confidence: float
    status: str
    evidence_ids: tuple[str, ...]


@dataclass(frozen=True)
class QuoteBoundary:
    utterance_id: str
    start: int
    end: int
    opening: str
    closing: str
    evidence_ids: tuple[str, ...]


@dataclass(frozen=True)
class DocumentMeaning:
    document_id: str
    text: str
    utterances: tuple[UtteranceMeaning, ...]
    paragraphs: tuple[ParagraphNode, ...]
    clauses: tuple[ClauseNode, ...]
    discourse_references: tuple[DiscourseReference, ...]
    speech_acts: tuple[SpeechActFrame, ...]
    quote_boundaries: tuple[QuoteBoundary, ...]
    evidence: tuple[MeaningEvidence, ...]
    schema: str = SCHEMA
    utterance_spans: tuple[tuple[str, int, int], ...] = ()

    def __post_init__(self) -> None:
        if self.schema != SCHEMA:
            raise ValueError("unsupported document meaning schema")
        if not self.document_id.strip():
            raise ValueError("document_id cannot be empty")
        if not self.utterances:
            raise ValueError("document meaning requires utterances")
        utterance_map = {item.utterance_id: item for item in self.utterances}
        if len(utterance_map) != len(self.utterances):
            raise ValueError("document utterance IDs must be unique")
        spans = self.utterance_spans
        if not spans:
            cursor = 0
            derived = []
            for item in self.utterances:
                derived.append((item.utterance_id, cursor, cursor + len(item.text)))
                cursor += len(item.text) + 1
            if self.text != "\n".join(item.text for item in self.utterances):
                raise ValueError("legacy document text must join utterances with newlines")
            spans = tuple(derived)
            object.__setattr__(self, "utterance_spans", spans)
        if len(spans) != len(self.utterances):
            raise ValueError("every utterance must have exactly one source span")
        previous_end = -1
        for (utterance_id, start, end), item in zip(spans, self.utterances):
            if utterance_id != item.utterance_id:
                raise ValueError("utterance source spans must follow document order")
            if (isinstance(start, bool) or not isinstance(start, int)
                    or isinstance(end, bool) or not isinstance(end, int)
                    or not 0 <= start < end <= len(self.text)):
                raise ValueError("utterance source span is outside document text")
            if start < previous_end or self.text[start:end] != item.text:
                raise ValueError("utterance source span does not match exact source text")
            previous_end = end
        evidence_map = {item.evidence_id: item for item in self.evidence}
        if len(evidence_map) != len(self.evidence):
            raise ValueError("document evidence IDs must be unique")
        for item in self.evidence:
            if item.start is not None and not (0 <= item.start <= item.end <= len(self.text)):
                raise ValueError("document evidence span is outside document text")
        paragraph_ids = {item.paragraph_id for item in self.paragraphs}
        if len(paragraph_ids) != len(self.paragraphs):
            raise ValueError("document paragraph IDs must be unique")
        flattened_paragraphs = [
            utterance_id for paragraph in self.paragraphs
            for utterance_id in paragraph.utterance_ids
        ]
        if flattened_paragraphs != [item.utterance_id for item in self.utterances]:
            raise ValueError("paragraphs must partition utterances in document order")
        for paragraph in self.paragraphs:
            if not paragraph.utterance_ids:
                raise ValueError("paragraphs cannot be empty")
            if not (0 <= paragraph.start <= paragraph.end <= len(self.text)):
                raise ValueError("paragraph span is outside document text")
            if set(paragraph.evidence_ids) - set(evidence_map):
                raise ValueError("paragraph references missing evidence")
        clause_ids = {item.clause_id for item in self.clauses}
        if len(clause_ids) != len(self.clauses):
            raise ValueError("document clause IDs must be unique")
        for clause in self.clauses:
            if clause.status != "candidate":
                raise ValueError("document clauses must remain candidates")
            utterance = utterance_map.get(clause.utterance_id)
            if utterance is None or not any(e.event_id == clause.event_id
                                            and e.predicate_id == clause.predicate_id
                                            for e in utterance.events):
                raise ValueError("clause references an unknown event")
            if clause.parent_clause_id is not None and clause.parent_clause_id not in clause_ids:
                raise ValueError("clause references an unknown parent")
            if not (0 <= clause.start <= clause.end <= len(self.text)):
                raise ValueError("clause span is outside document text")
            if set(clause.evidence_ids) - set(evidence_map):
                raise ValueError("clause references missing evidence")
        mention_maps = {
            key: {mention.mention_id for mention in value.mentions}
            for key, value in utterance_map.items()
        }
        for link in self.discourse_references:
            if isinstance(link.rank, bool) or not isinstance(link.rank, int) or link.rank < 1:
                raise ValueError("discourse candidate rank must be a positive integer")
            if not 0.0 <= link.confidence <= 1.0:
                raise ValueError("discourse candidate confidence must be between 0 and 1")
            if link.status != "candidate":
                raise ValueError("document composition cannot auto-select coreference")
            if link.source_utterance_id not in mention_maps or link.target_utterance_id not in mention_maps:
                raise ValueError("discourse reference has an unknown utterance")
            if link.source_mention_id not in mention_maps[link.source_utterance_id]:
                raise ValueError("discourse reference has an unknown source mention")
            if link.target_mention_id not in mention_maps[link.target_utterance_id]:
                raise ValueError("discourse reference has an unknown target mention")
            if set(link.evidence_ids) - set(evidence_map):
                raise ValueError("discourse reference cites missing evidence")
        for act in self.speech_acts:
            if not 0.0 <= act.confidence <= 1.0:
                raise ValueError("speech-act confidence must be between 0 and 1")
            if act.utterance_id not in utterance_map or act.status != "candidate":
                raise ValueError("speech act must be a candidate for a known utterance")
            if set(act.evidence_ids) - set(evidence_map):
                raise ValueError("speech act cites missing evidence")
        for quote in self.quote_boundaries:
            if quote.utterance_id not in utterance_map:
                raise ValueError("quote boundary has an unknown utterance")
            if not (0 <= quote.start <= quote.end <= len(self.text)):
                raise ValueError("quote span is outside document text")
            if set(quote.evidence_ids) - set(evidence_map):
                raise ValueError("quote boundary cites missing evidence")

    @property
    def executable(self) -> bool:
        return False

    def to_drs(self):
        """Return a DRS-inspired discourse projection with explicit accessibility."""
        from .mrs_drs_v1 import build_drs
        return build_drs(self)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict) -> "DocumentMeaning":
        if not isinstance(value, dict):
            raise ValueError("document meaning payload must be an object")
        return cls(
            document_id=value["document_id"],
            text=value["text"],
            utterances=tuple(
                UtteranceMeaning.from_dict(item)
                for item in value.get("utterances", ())
            ),
            paragraphs=tuple(ParagraphNode(**item) for item in value.get("paragraphs", ())),
            clauses=tuple(ClauseNode(**item) for item in value.get("clauses", ())),
            discourse_references=tuple(
                DiscourseReference(**item)
                for item in value.get("discourse_references", ())
            ),
            speech_acts=tuple(
                SpeechActFrame(**item) for item in value.get("speech_acts", ())
            ),
            quote_boundaries=tuple(
                QuoteBoundary(**item) for item in value.get("quote_boundaries", ())
            ),
            evidence=tuple(
                MeaningEvidence(**item) for item in value.get("evidence", ())
            ),
            schema=value.get("schema", SCHEMA),
            utterance_spans=tuple(
                tuple(item) for item in value.get("utterance_spans", ())
            ),
        )

    def source_span_for_utterance(self, utterance_id: str) -> tuple[int, int]:
        for item_id, start, end in self.utterance_spans:
            if item_id == utterance_id:
                return start, end
        raise KeyError(f"unknown utterance_id: {utterance_id}")


_ROLE_PROMINENCE = {
    "nsubj": 0.18,
    "csubj": 0.16,
    "nsubj:pass": 0.14,
    "obj": 0.10,
    "iobj": 0.08,
    "obl": 0.04,
}
CANDIDATE_RANKER_SCHEMA = "WISE.DocumentCandidateRanker.v1"
CANDIDATE_RANKER_FEATURES = (
    "bias", "recency", "role_score", "same_paragraph", "grounded",
    "paragraph_distance", "future", "subject_role", "object_role",
    "local_clause_boundary", "mention_distance",
)


def _candidate_ranker_weights(payload: dict | None) -> dict[str, float] | None:
    if payload is None:
        return None
    if not isinstance(payload, dict) or payload.get("schema") != CANDIDATE_RANKER_SCHEMA:
        raise ValueError("unsupported document candidate-ranker schema")
    weights = payload.get("weights")
    if not isinstance(weights, dict) or set(weights) != set(CANDIDATE_RANKER_FEATURES):
        raise ValueError("candidate-ranker weights do not match the feature schema")
    output = {}
    for name in CANDIDATE_RANKER_FEATURES:
        value = weights[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("candidate-ranker weights must be finite numbers")
        if not math.isfinite(float(value)) or abs(float(value)) > 20:
            raise ValueError("candidate-ranker weight is outside the safe range")
        output[name] = float(value)
    return output


@lru_cache(maxsize=1)
def load_default_document_candidate_ranker() -> dict:
    """Load and validate the packaged compact candidate ranker once per process."""
    path = Path(__file__).with_name("document_candidate_ranker_v1.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    _candidate_ranker_weights(payload)
    if payload.get("scope") != "same_paragraph_only":
        raise ValueError("packaged candidate ranker must declare same-paragraph-only scope")
    blend = payload.get("blend", 0.2)
    if isinstance(blend, bool) or not isinstance(blend, (int, float)):
        raise ValueError("candidate-ranker blend must be numeric")
    if not math.isfinite(float(blend)) or not 0.0 <= float(blend) <= 0.5:
        raise ValueError("candidate-ranker blend must be between zero and 0.5")
    return payload


def _candidate_features(*, distance: int, role: str, role_score: float,
                        same_paragraph: bool, grounding_status: str,
                        paragraph_distance: int, future: bool,
                        clause_boundary: bool) -> dict[str, float]:
    normalized_role = role.casefold()
    return {
        "bias": 1.0,
        "recency": 1.0 / (1.0 + 0.18 * max(0, distance)),
        "role_score": float(role_score),
        "same_paragraph": float(same_paragraph),
        "grounded": float(grounding_status == "grounded"),
        "paragraph_distance": min(max(0, paragraph_distance), 4) / 4.0,
        "future": float(future),
        "subject_role": float(
            normalized_role.startswith(("nsubj", "csubj"))
            or normalized_role == "surface_subject_candidate"
        ),
        "object_role": float(normalized_role.startswith(("obj", "iobj"))),
        "local_clause_boundary": float(clause_boundary),
        "mention_distance": min(max(0, distance), 20) / 20.0,
    }


def _candidate_priority(features: dict[str, float],
                        weights: dict[str, float] | None,
                        blend: float = 0.2) -> float:
    baseline = (
        0.55 * features["recency"] + features["role_score"]
        + 0.06 * features["same_paragraph"]
        + 0.06 * features["grounded"]
        - 0.06 * features["paragraph_distance"]
    )
    if weights is None:
        score = baseline
    else:
        raw = sum(weights[name] * features[name] for name in CANDIDATE_RANKER_FEATURES)
        # Pairwise development signal is a bounded reranking adjustment, not
        # a replacement for the evidence-based baseline. It never generates
        # a candidate or triggers resolution.
        raw = max(-12.0, min(12.0, raw))
        learned = 1.0 / (1.0 + math.exp(-raw))
        # GAP provides sentence-level candidate supervision only. Do not let
        # that ranker disturb paragraph-focus ordering without discourse-level
        # training evidence.
        effective_blend = blend * features["same_paragraph"]
        score = (1.0 - effective_blend) * baseline + effective_blend * learned
    return min(0.99, max(0.01, score))


def _mention_role_prominence(utterance: UtteranceMeaning, mention_id: str) -> tuple[str, float]:
    observed = []
    for event in utterance.events:
        for participant in event.participants:
            if participant.mention_id != mention_id or not participant.grammatical_role:
                continue
            role = participant.grammatical_role.casefold()
            score = _ROLE_PROMINENCE.get(role, 0.0)
            if score == 0.0 and role.startswith("nsubj"):
                score = 0.14
            elif score == 0.0 and role.startswith("obj"):
                score = 0.08
            if score:
                observed.append((score, role))
    if not observed:
        return "unobserved", 0.0
    score, role = max(observed, key=lambda item: item[0])
    return role, score


def _surface_subject_support(utterance: UtteranceMeaning,
                             mention: object) -> bool:
    """Find a bounded name-before-predicate pattern for a candidate subject.

    This is only an evidence-backed candidate cue. It does not assign a
    grammatical role or resolve identity. The cue is intentionally narrow:
    a later predicate must follow the mention with at most four auxiliary,
    negation, or short adverb tokens and no intervening content noun.
    """
    mention_end = int(getattr(mention, "end"))
    by_id = {item.mention_id: item for item in utterance.mentions}
    allowed = {
        "am", "are", "be", "been", "being", "can", "could", "did", "do",
        "does", "had", "has", "have", "is", "may", "might", "must", "not",
        "never", "also", "already", "just", "still", "was", "were", "will",
        "would", "should", "shall", "then", "soon",
    }
    for predicate in utterance.predicates:
        anchor = by_id.get(predicate.mention_id) if predicate.mention_id else None
        if anchor is None or anchor.start < mention_end:
            continue
        between = utterance.text[mention_end:anchor.start]
        words = re.findall(r"[A-Za-z']+", between.casefold())
        if len(words) <= 4 and all(word in allowed for word in words):
            return True
    return False


def _speech_act(utterance: UtteranceMeaning, evidence: list[MeaningEvidence],
                offset: int) -> SpeechActFrame:
    text = utterance.text.strip()
    if not text:
        return SpeechActFrame(utterance.utterance_id, "unknown", 0.0,
                              "unresolved", ())
    terminal = text.rstrip('"”’')
    if terminal.endswith("?"):
        act, confidence = "question", 0.96
    elif terminal.endswith("!"):
        act, confidence = "exclamation", 0.88
    else:
        first = re.match(r"[A-Za-z]+", text)
        first_word = first.group(0).casefold() if first else ""
        # A command is only proposed for a narrow, overt cue; subjectless
        # imperatives are otherwise easily confused with fragments.
        if first_word in {"please", "consider", "imagine", "remember", "tell",
                          "explain", "describe", "show", "give", "let"}:
            act, confidence = "command", 0.58
        else:
            act, confidence = "assertion", 0.72
    marker = _id("evidence-speech-act", utterance.utterance_id, act)
    evidence.append(MeaningEvidence(
        evidence_id=marker, kind="speech_act_surface_cue",
        value=f"act={act};heuristic_candidate_only",
        source="WISE.DocumentComposition.v1", confidence=confidence,
        start=offset, end=offset + len(utterance.text),
        source_ref=f"utterance:{utterance.utterance_id}",
    ))
    return SpeechActFrame(utterance.utterance_id, act, confidence,
                          "candidate", (marker,))


def _clause_nodes(utterance: UtteranceMeaning, evidence: list[MeaningEvidence],
                  offset: int) -> list[ClauseNode]:
    mentions = {item.mention_id: item for item in utterance.mentions}
    events = []
    for event in utterance.events:
        predicate = utterance.predicates
        pred = next((p for p in predicate if p.predicate_id == event.predicate_id), None)
        mention = mentions.get(pred.mention_id) if pred and pred.mention_id else None
        if mention is not None:
            events.append((mention.start, mention.end, event, pred))
    events.sort(key=lambda row: (row[0], row[1], row[2].event_id))
    nodes: list[ClauseNode] = []
    root_id = None
    for index, (start, end, event, pred) in enumerate(events):
        relation, connective, status = "root_or_unattached", None, "candidate"
        parent = root_id if index else None
        if index:
            previous_end = events[index - 1][1]
            between = utterance.text[previous_end:start]
            words = re.findall(r"[A-Za-z']+", between.casefold())
            cue = next((word for word in words if word in _CONNECTORS), None)
            if cue:
                relation, connective = _CONNECTORS[cue], cue
            else:
                relation = "event_sequence_unresolved"
        evidence_id = _id("evidence-clause", utterance.utterance_id,
                          event.event_id, start, end, relation, connective)
        evidence.append(MeaningEvidence(
            evidence_id=evidence_id, kind="clause_composition_candidate",
            value=f"relation={relation};connective={connective or 'none'};not_asserted",
            source="WISE.DocumentComposition.v1", confidence=0.55 if index else 0.72,
            start=offset + start, end=offset + end,
            source_ref=f"event:{event.event_id}",
        ))
        clause_id = _id("clause", utterance.utterance_id, event.event_id)
        nodes.append(ClauseNode(
            clause_id=clause_id, utterance_id=utterance.utterance_id,
            event_id=event.event_id, predicate_id=event.predicate_id,
            start=offset + start, end=offset + end,
            parent_clause_id=parent, relation=relation,
            connective=connective, status=status, evidence_ids=(evidence_id,),
        ))
        if root_id is None:
            root_id = clause_id
    return nodes


def _quote_boundaries(utterance: UtteranceMeaning, evidence: list[MeaningEvidence],
                      offset: int) -> list[QuoteBoundary]:
    pairs = {'"': '"', "“": "”", "‘": "’"}
    openings = list(pairs)
    output = []
    for opening, closing in pairs.items():
        stack: list[int] = []
        for match in re.finditer(re.escape(opening) + "|" + re.escape(closing),
                                 utterance.text):
            token = match.group(0)
            completed_start = None
            if opening == closing:
                if stack:
                    completed_start = stack.pop()
                else:
                    stack.append(match.start())
            elif token == opening:
                stack.append(match.start())
            elif stack:
                completed_start = stack.pop()
            if completed_start is not None:
                ev = _id("evidence-quote", utterance.utterance_id,
                         completed_start, match.end())
                evidence.append(MeaningEvidence(
                    evidence_id=ev, kind="quotation_boundary_candidate",
                    value="paired quotation delimiters;speaker attribution unresolved",
                    source="WISE.DocumentComposition.v1", confidence=0.95,
                    start=offset + completed_start, end=offset + match.end(),
                    source_ref=f"utterance:{utterance.utterance_id}",
                ))
                output.append(QuoteBoundary(
                    utterance.utterance_id, offset + completed_start,
                    offset + match.end(), opening, closing, (ev,),
                ))
    return sorted(output, key=lambda item: (item.start, item.end))


@dataclass(frozen=True)
class DocumentReasoningResult:
    """Per-utterance rule results attached to the shared document graph.

    Cross-utterance candidate links are preserved but are not promoted into
    rule facts until a separately validated document-level rule policy exists.
    """
    document_id: str
    utterance_results: tuple[tuple[str, object], ...]
    paragraphs: tuple[ParagraphNode, ...]
    clauses: tuple[ClauseNode, ...]
    discourse_references: tuple[DiscourseReference, ...]
    evidence: tuple[MeaningEvidence, ...]
    cross_utterance_inference_enabled: bool = False

    @property
    def executable(self) -> bool:
        return False


def reason_document(document: DocumentMeaning, reasoner: object) -> DocumentReasoningResult:
    """Run the existing shared meaning reasoner over every utterance in order."""
    if not callable(getattr(reasoner, "reason", None)):
        raise TypeError("reasoner must provide reason(UtteranceMeaning)")
    results = tuple(
        (utterance.utterance_id, reasoner.reason(utterance))
        for utterance in document.utterances
    )
    return DocumentReasoningResult(
        document_id=document.document_id,
        utterance_results=results,
        paragraphs=document.paragraphs,
        clauses=document.clauses,
        discourse_references=document.discourse_references,
        evidence=document.evidence,
        cross_utterance_inference_enabled=False,
    )


def compose_document(utterances: Sequence[UtteranceMeaning], *,
                     document_id: str = "document",
                     paragraph_breaks: Sequence[int] = (),
                     candidate_budget: int = 7,
                     candidate_ranker: dict | None | bool = None,
                     offline_diagnostics: bool = False,
                     source_text: str | None = None,
                     utterance_spans: Sequence[tuple[int, int]] | None = None) -> DocumentMeaning:
    """Compose utterance graphs into a document graph with candidate-only links.

    The default device path is capped at seven candidates. Larger budgets are
    intended for offline training and diagnostics, not finished inference.
    """
    if isinstance(candidate_budget, bool) or not isinstance(candidate_budget, int) or not 1 <= candidate_budget <= 512:
        raise ValueError("candidate_budget must be between 1 and 512")
    if candidate_budget > 7 and offline_diagnostics is not True:
        raise ValueError("candidate budgets above seven require offline_diagnostics=True")
    if offline_diagnostics is not True and candidate_budget != 7:
        raise ValueError("device inference uses the fixed seven-candidate budget")
    if candidate_ranker is False:
        ranker_payload = None
        ranker_weights = None
        ranker_blend = 0.0
    else:
        ranker_payload = (
            load_default_document_candidate_ranker()
            if candidate_ranker is None else candidate_ranker
        )
        ranker_weights = _candidate_ranker_weights(ranker_payload)
        ranker_blend = ranker_payload.get("blend", 0.2)
        if (
            isinstance(ranker_blend, bool)
            or not isinstance(ranker_blend, (int, float))
            or not math.isfinite(float(ranker_blend))
            or not 0.0 <= float(ranker_blend) <= 0.5
        ):
            raise ValueError("candidate-ranker blend must be between zero and 0.5")
        ranker_blend = float(ranker_blend)
    ranker_label = (
        "baseline_heuristic" if ranker_weights is None
        else f"{CANDIDATE_RANKER_SCHEMA};blend={ranker_blend:.2f};same_paragraph_only"
    )
    items = tuple(utterances)
    if not items:
        raise ValueError("document composition requires at least one utterance")
    if len({item.utterance_id for item in items}) != len(items):
        raise ValueError("utterance IDs must be unique within a document")
    if (source_text is None) != (utterance_spans is None):
        raise ValueError("source_text and utterance_spans must be supplied together")
    if source_text is None:
        text_parts, offsets, cursor = [], {}, 0
        span_rows = []
        for item in items:
            offsets[item.utterance_id] = cursor
            span_rows.append((item.utterance_id, cursor, cursor + len(item.text)))
            text_parts.append(item.text)
            cursor += len(item.text) + 1
        document_text = "\n".join(text_parts)
    else:
        if not isinstance(source_text, str):
            raise TypeError("source_text must be a string")
        if len(utterance_spans) != len(items):
            raise ValueError("utterance_spans must match the utterance count")
        offsets, span_rows = {}, []
        previous_end = -1
        for item, span in zip(items, utterance_spans):
            if (not isinstance(span, (tuple, list)) or len(span) != 2
                    or any(isinstance(value, bool) or not isinstance(value, int) for value in span)):
                raise ValueError("each utterance span must be an integer [start, end) pair")
            start, end = span
            if not 0 <= start < end <= len(source_text) or start < previous_end:
                raise ValueError("utterance source spans must be ordered, non-overlapping and in range")
            if source_text[start:end] != item.text:
                raise ValueError("utterance text does not match its exact source span")
            offsets[item.utterance_id] = start
            span_rows.append((item.utterance_id, start, end))
            previous_end = end
        document_text = source_text
    breaks = tuple(paragraph_breaks)
    if any(isinstance(item, bool) or not isinstance(item, int) for item in breaks):
        raise ValueError("paragraph breaks must be integer utterance indices")
    if tuple(sorted(set(breaks))) != breaks or any(item <= 0 or item >= len(items) for item in breaks):
        raise ValueError("paragraph breaks must be unique, sorted interior utterance indices")
    starts = (0, *breaks)
    ends = (*breaks, len(items))
    evidence: list[MeaningEvidence] = []
    paragraphs: list[ParagraphNode] = []
    for paragraph_index, (first, last) in enumerate(zip(starts, ends)):
        first_utterance = items[first]
        last_utterance = items[last - 1]
        paragraph_id = _id("paragraph", document_id, first, last)
        evidence_id = _id("evidence-paragraph", document_id, paragraph_id)
        paragraph_start = offsets[first_utterance.utterance_id]
        paragraph_end = offsets[last_utterance.utterance_id] + len(last_utterance.text)
        evidence.append(MeaningEvidence(
            evidence_id=evidence_id, kind="paragraph_structure",
            value=f"paragraph_index={paragraph_index};provided_boundary",
            source="WISE.DocumentComposition.v1", confidence=1.0,
            start=paragraph_start, end=paragraph_end,
            source_ref=f"paragraph:{paragraph_id}",
        ))
        paragraphs.append(ParagraphNode(
            paragraph_id=paragraph_id, start=paragraph_start, end=paragraph_end,
            utterance_ids=tuple(item.utterance_id for item in items[first:last]),
            evidence_ids=(evidence_id,),
        ))
    clauses: list[ClauseNode] = []
    acts, quotes = [], []
    for item in items:
        base = offsets[item.utterance_id]
        clauses.extend(_clause_nodes(item, evidence, base))
        acts.append(_speech_act(item, evidence, base))
        quotes.extend(_quote_boundaries(item, evidence, base))

    references: list[DiscourseReference] = []
    paragraph_for_utterance = {
        item.utterance_id: paragraph_index
        for paragraph_index, (first, last) in enumerate(zip(starts, ends))
        for item in items[first:last]
    }
    prior: list[tuple[int, UtteranceMeaning, object, int, str, float]] = []
    global_index = 0
    for utterance in items:
        current_mentions = sorted(utterance.mentions, key=lambda m: (m.start, m.end))
        current_paragraph = paragraph_for_utterance[utterance.utterance_id]
        for mention in current_mentions:
            pronoun = mention.surface.casefold()
            if pronoun in _PRONOUNS and mention.mention_type != "predicate":
                local_candidates = []
                paragraph_focus_candidates = []
                background_candidates = []
                future_candidates = []
                for prior_index, prior_utterance, prior_mention, prior_paragraph, role, role_score in prior:
                    if (
                        getattr(prior_mention, "mention_type", "") == "predicate"
                        and role_score < 0.14
                    ):
                        continue
                    surface = prior_mention.surface.casefold()
                    if pronoun in _PLURAL_PRONOUNS and not (
                        surface.endswith("s") or " and " in surface
                    ):
                        # Plural agreement remains conservative without morphology.
                        continue
                    distance = global_index - prior_index
                    paragraph_distance = current_paragraph - prior_paragraph
                    same_paragraph = paragraph_distance == 0
                    grounding_status = getattr(prior_mention, "grounding_status", "")
                    features = _candidate_features(
                        distance=distance, role=role, role_score=role_score,
                        same_paragraph=same_paragraph,
                        grounding_status=grounding_status,
                        paragraph_distance=paragraph_distance,
                        future=False, clause_boundary=False,
                    )
                    score = _candidate_priority(features, ranker_weights, ranker_blend)
                    focus_kind = "local" if same_paragraph else "background_memory"
                    row = (
                        score, distance, prior_utterance, prior_mention,
                        role, same_paragraph, paragraph_distance, focus_kind, features,
                    )
                    if same_paragraph:
                        local_candidates.append(row)
                    elif role_score >= 0.14 or features["grounded"] > 0:
                        # Preserve salient earlier-paragraph mentions even when
                        # newer mentions would otherwise crowd them out.
                        row = row[:-2] + ("paragraph_memory", row[-1])
                        paragraph_focus_candidates.append(row)
                    else:
                        background_candidates.append(row)

                # Conservative cataphora hypotheses: only later non-pronominal
                # mentions in the same sentence, across an overt clause boundary,
                # with subject-level grammatical evidence. They remain candidates.
                for future_mention in current_mentions:
                    if (
                        future_mention.start <= mention.end
                        or future_mention.surface.casefold() in _PRONOUNS
                    ):
                        continue
                    gap = utterance.text[mention.end:future_mention.start]
                    if re.search(r"[.!?]", gap) or not re.search(r"[,;:—–]", gap):
                        continue
                    role, role_score = _mention_role_prominence(
                        utterance, future_mention.mention_id
                    )
                    if (
                        role_score < 0.14
                        and _surface_subject_support(utterance, future_mention)
                    ):
                        role, role_score = "surface_subject_candidate", 0.14
                    if role_score < 0.14:
                        continue
                    distance = sum(
                        1 for candidate in current_mentions
                        if mention.end < candidate.start <= future_mention.start
                        and candidate.mention_type != "predicate"
                    )
                    recency = 1.0 / (1.0 + 0.18 * max(1, distance))
                    grounding_bonus = (
                        0.06 if future_mention.grounding_status == "grounded" else 0.0
                    )
                    features = _candidate_features(
                        distance=max(1, distance), role=role, role_score=role_score,
                        same_paragraph=True,
                        grounding_status=future_mention.grounding_status,
                        paragraph_distance=0, future=True, clause_boundary=True,
                    )
                    score = _candidate_priority(features, ranker_weights)
                    future_candidates.append((
                        score, max(1, distance), utterance, future_mention,
                        role, True, 0, "cataphora_local", features,
                    ))

                def _sort_candidates(rows):
                    return sorted(rows, key=lambda row: (
                        -row[0], row[1], row[2].utterance_id,
                        row[3].start, row[3].mention_id,
                    ))

                local_candidates = _sort_candidates(local_candidates)
                paragraph_focus_candidates = _sort_candidates(paragraph_focus_candidates)
                background_candidates = _sort_candidates(background_candidates)
                future_candidates = _sort_candidates(future_candidates)

                # Keep the seven-candidate budget. Up to two slots are reserved
                # for overt same-sentence cataphora cues; remaining slots retain
                # local anaphora and salient earlier-paragraph focus.
                if candidate_budget > 7:
                    future_limit = candidate_budget
                    local_quota = 5
                elif paragraph_focus_candidates and future_candidates:
                    # Keep long-distance paragraph memory represented when
                    # same-sentence cataphora is also available.
                    future_limit = 1
                    local_quota = 4
                else:
                    future_limit = 2 if future_candidates else 0
                    local_quota = 5
                future_selected = future_candidates[:future_limit]
                remaining_slots = candidate_budget - len(future_selected)
                local_slots = min(local_quota, remaining_slots)
                focus_slots = min(2, remaining_slots - local_slots)
                candidates = (
                    future_selected + local_candidates[:local_slots]
                    + paragraph_focus_candidates[:focus_slots]
                )
                selected_ids = {(row[2].utterance_id, row[3].mention_id) for row in candidates}
                if len(candidates) < 7:
                    remainder = [
                        row for row in (
                            local_candidates[local_slots:]
                            + paragraph_focus_candidates[focus_slots:]
                            + background_candidates
                        )
                        if (row[2].utterance_id, row[3].mention_id) not in selected_ids
                    ]
                    candidates.extend(_sort_candidates(remainder)[:candidate_budget - len(candidates)])
                candidates = _sort_candidates(candidates)

                for rank, (score, distance, target_u, target_m, role, same_paragraph, paragraph_distance, focus_kind, features) in enumerate(candidates, 1):
                    source_ev = _id("evidence-coref-source", utterance.utterance_id,
                                    mention.mention_id, target_u.utterance_id,
                                    target_m.mention_id)
                    is_cataphora = focus_kind == "cataphora_local"
                    relation = "cataphora_candidate" if is_cataphora else "anaphora_candidate"
                    direction = "future" if is_cataphora else "prior"
                    evidence.append(MeaningEvidence(
                        evidence_id=source_ev, kind=relation,
                        value=(
                            f"pronoun={pronoun};direction={direction};rank={rank};"
                            f"mention_distance={distance};"
                            f"target_role={role};same_paragraph={str(same_paragraph).lower()};"
                            f"paragraph_distance={paragraph_distance};focus={focus_kind};"
                            f"rank_features={','.join(f'{name}:{features[name]:.6f}' for name in CANDIDATE_RANKER_FEATURES)};"
                            f"priority_score={score:.6f};ranker={ranker_label};"
                            f"not_a_probability;antecedent_not_selected"
                        ),
                        source="WISE.DocumentComposition.v1", confidence=score,
                        start=offsets[utterance.utterance_id] + mention.start,
                        end=offsets[utterance.utterance_id] + mention.end,
                        source_ref=f"mention:{mention.mention_id}",
                    ))
                    references.append(DiscourseReference(
                        link_id=_id("discourse-candidate", utterance.utterance_id,
                                    mention.mention_id, target_u.utterance_id,
                                    target_m.mention_id),
                        source_utterance_id=utterance.utterance_id,
                        source_mention_id=mention.mention_id,
                        target_utterance_id=target_u.utterance_id,
                        target_mention_id=target_m.mention_id,
                        relation=relation, rank=rank,
                        confidence=round(score, 6), evidence_ids=(source_ev,),
                    ))
                if not candidates:
                    unresolved_id = _id("evidence-coref-unresolved",
                                        utterance.utterance_id, mention.mention_id)
                    evidence.append(MeaningEvidence(
                        evidence_id=unresolved_id, kind="unresolved_anaphora",
                        value=f"pronoun={pronoun};no_supported_antecedent",
                        source="WISE.DocumentComposition.v1", confidence=0.0,
                        start=offsets[utterance.utterance_id] + mention.start,
                        end=offsets[utterance.utterance_id] + mention.end,
                        source_ref=f"mention:{mention.mention_id}",
                    ))
            role, role_score = _mention_role_prominence(utterance, mention.mention_id)
            if (
                role_score < 0.14
                and mention.mention_type == "predicate"
                and _surface_subject_support(utterance, mention)
            ):
                role, role_score = "surface_subject_candidate", 0.14
            if mention.mention_type != "predicate" or role_score >= 0.14:
                prior.append((
                    global_index, utterance, mention, current_paragraph, role, role_score
                ))
                global_index += 1

    return DocumentMeaning(
        document_id=document_id, text=document_text, utterances=items,
        paragraphs=tuple(paragraphs), clauses=tuple(clauses),
        discourse_references=tuple(references),
        speech_acts=tuple(acts), quote_boundaries=tuple(quotes),
        evidence=tuple(evidence),
        utterance_spans=tuple(span_rows),
    )
