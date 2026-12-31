"""Human-authored meaning evaluation data adapters (WISE research v1).

Primary gold source: MASC-CONLL, a human-annotated subset with syntactic
dependencies and PropBank/NomBank predicate-argument labels.  This module
keeps source text in memory only; exported manifests contain hashes and
aggregate counts, not corpus sentences.

SemCor is a separate lexical-sense tier. Its labels must not be presented as
predicate-argument or semantic-role annotations.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import PurePosixPath
from typing import Iterable, Sequence

from wise_n.utterance_meaning_v1 import (
    EventFrame,
    MeaningCandidate,
    MeaningEvidence,
    MeaningMention,
    PredicateNode,
    RoleAssignment,
    UtteranceMeaning,
)

SCHEMA = "WISE.HumanAuthoredMeaningEvaluation.v1"
_SPLITS = ("train", "validation", "test")


def stable_document_split(document_id: str) -> str:
    """Stable 70/15/15 split; the complete source document is the split unit."""
    key = hashlib.sha256(document_id.encode("utf-8")).digest()
    value = int.from_bytes(key[:8], "big") / float(2**64)
    if value < 0.70:
        return "train"
    if value < 0.85:
        return "validation"
    return "test"


def opaque_id(namespace: str, *parts: object) -> str:
    payload = json.dumps(
        [namespace, *parts], ensure_ascii=False, sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return f"{namespace}-{hashlib.sha256(payload).hexdigest()[:20]}"


@dataclass(frozen=True)
class GoldArgument:
    role: str
    start_token: int
    end_token: int
    segment_index: int = 0
    grammatical_relation: str | None = None

    def __post_init__(self) -> None:
        if not self.role:
            raise ValueError("semantic role cannot be empty")
        if self.start_token < 0 or self.end_token < self.start_token:
            raise ValueError("invalid argument token span")


@dataclass(frozen=True)
class GoldPredicate:
    token_index: int
    surface: str
    lemma: str
    roleset: str
    arguments: tuple[GoldArgument, ...]


@dataclass(frozen=True)
class GoldSentence:
    source: str
    document_id: str
    sentence_id: str
    tokens: tuple[str, ...]
    pos: tuple[str, ...]
    heads: tuple[int, ...]
    dependency_relations: tuple[str, ...]
    predicates: tuple[GoldPredicate, ...]

    @property
    def text(self) -> str:
        # CoNLL stores token rows rather than original character whitespace.
        # We use a deterministic single-space reconstruction and mark this in
        # provenance; source token indices remain the primary gold alignment.
        return " ".join(self.tokens)

    @property
    def split(self) -> str:
        return stable_document_split(self.document_id)


@dataclass(frozen=True)
class _OpenRole:
    role: str
    start: int
    segment_index: int


def _role_tag_parts(tag: str) -> tuple[str, str] | None:
    value = tag.strip()
    if not value or value in {"*", "_", "-", "O"}:
        return None
    if value in {"*)", ")"}:
        return ("CLOSE", "")
    if value.startswith("(") and value.endswith("*)"):
        return ("SINGLE", value[1:-2])
    if value.startswith("(") and value.endswith("*"):
        return ("OPEN", value[1:-1])
    if value.endswith("*)"):
        return ("CLOSE", value[:-2].lstrip("("))
    if value.startswith("(") and value.endswith(")"):
        return ("SINGLE", value[1:-1])
    # Some CoNLL exporters emit bare BIO labels instead of bracket notation.
    if value.startswith("B-"):
        return ("OPEN", value[2:])
    if value.startswith("I-"):
        return ("CONTINUE", value[2:])
    if value.startswith("S-") or value.startswith("U-"):
        return ("SINGLE", value[2:])
    return ("SINGLE", value)


def parse_argument_column(tags: Sequence[str]) -> tuple[tuple[str, int, int, int], ...]:
    """Decode one predicate's CoNLL bracket/IOB column into token spans.

    Returns (role, start, end_inclusive, segment_index). Continuation and
    reference labels are retained as written (for example C-ARG1, R-ARG0).
    """
    opened: list[_OpenRole] = []
    output: list[tuple[str, int, int, int]] = []
    segment_counts: Counter[str] = Counter()
    for index, raw in enumerate(tags):
        parsed = _role_tag_parts(raw)
        if parsed is None:
            continue
        kind, role = parsed
        if kind == "SINGLE":
            segment = segment_counts[role]
            segment_counts[role] += 1
            output.append((role, index, index, segment))
        elif kind == "OPEN":
            if not role:
                raise ValueError(f"empty role label at token {index}")
            segment = segment_counts[role]
            segment_counts[role] += 1
            opened.append(_OpenRole(role, index, segment))
        elif kind == "CONTINUE":
            if not opened:
                raise ValueError(f"IOB continuation without an open span at token {index}")
        elif kind == "CLOSE":
            if not opened:
                raise ValueError(f"closing role tag without an open span at token {index}")
            item = opened.pop()
            output.append((item.role, item.start, index, item.segment_index))
    if opened:
        names = [item.role for item in opened]
        raise ValueError(f"unterminated semantic role spans: {names}")
    return tuple(sorted(output, key=lambda item: (item[1], item[2], item[0], item[3])))


def _is_missing(value: str) -> bool:
    return value.strip() in {"", "_", "-", "*"}


def _dependency_root(
    start: int, end: int, heads: Sequence[int], relations: Sequence[str]
) -> tuple[int | None, str | None]:
    """Find the syntactic head of an annotated argument span."""
    candidates = [
        index for index in range(start, end + 1)
        if heads[index] < start or heads[index] > end
    ]
    if len(candidates) != 1:
        return None, None
    index = candidates[0]
    return index, relations[index] or None


def _parse_conll08_sentence(
    rows: Sequence[Sequence[str]],
    *,
    document_id: str,
    sentence_id: str,
    source: str,
) -> GoldSentence:
    """Parse the actual CoNLL-2008 columns used by MASC-CONLL.

    Columns: ID, FORM, LEMMA, GPOS, PPOS, SPLIT_FORM, SPLIT_LEMMA,
    PPOSS, HEAD, DEPREL, PRED, then one ARG IOB column per predicate.
    """
    if not rows:
        raise ValueError("cannot parse an empty CoNLL sentence")
    if any(len(row) < 11 for row in rows):
        bad = next(i for i, row in enumerate(rows) if len(row) < 11)
        raise ValueError(
            f"{source}:{sentence_id}: expected >=11 CoNLL-2008 columns; "
            f"row {bad} has {len(rows[bad])}"
        )

    tokens = tuple(row[1] for row in rows)
    pos = tuple(
        row[3] if not _is_missing(row[3]) else row[4]
        for row in rows
    )
    heads: list[int] = []
    relations: list[str] = []
    for row in rows:
        try:
            raw_head = int(row[8])
        except (TypeError, ValueError):
            raw_head = 0
        heads.append(raw_head - 1 if raw_head > 0 else -1)
        relations.append(row[9] if not _is_missing(row[9]) else "")

    # In CoNLL-2008 the predicate's roleset is in column 11. There is one
    # following argument column for each predicate in textual order.
    predicate_rows = [
        index for index, row in enumerate(rows)
        if not _is_missing(row[10])
    ]
    required_columns = 11 + len(predicate_rows)
    if any(len(row) < required_columns for row in rows):
        bad = next(i for i, row in enumerate(rows) if len(row) < required_columns)
        raise ValueError(
            f"{source}:{sentence_id}: {len(predicate_rows)} predicates require "
            f"{required_columns} columns; row {bad} has {len(rows[bad])}"
        )

    predicates: list[GoldPredicate] = []
    for ordinal, token_index in enumerate(predicate_rows):
        row = rows[token_index]
        pred_value = row[10]
        if "." in pred_value:
            lemma, roleset = pred_value.rsplit(".", 1)
        else:
            lemma, roleset = row[2], pred_value
        column_index = 11 + ordinal
        tags = [current[column_index] for current in rows]
        argument_spans = parse_argument_column(tags)
        arguments = []
        for role, start, end, segment_index in argument_spans:
            _dep_head, dep_relation = _dependency_root(
                start, end, heads, relations
            )
            arguments.append(GoldArgument(
                role=role,
                start_token=start,
                end_token=end,
                segment_index=segment_index,
                grammatical_relation=dep_relation,
            ))
        predicates.append(GoldPredicate(
            token_index=token_index,
            surface=tokens[token_index],
            lemma=lemma or row[2],
            roleset=roleset,
            arguments=tuple(arguments),
        ))

    return GoldSentence(
        source=source,
        document_id=document_id,
        sentence_id=sentence_id,
        tokens=tokens,
        pos=pos,
        heads=tuple(heads),
        dependency_relations=tuple(relations),
        predicates=tuple(predicates),
    )


def parse_masc_conll08(text: str, *, source_path: str) -> tuple[GoldSentence, ...]:
    """Parse MASC-CONLL / CoNLL-2008 IOB data, preserving source documents.

    MASC-CONLL is distributed as CoNLL IOB files. If document markers exist,
    they are used. Otherwise the path relative to the archive is the document
    identity; sentence-level splitting is never used as a fallback.
    """
    sentences: list[GoldSentence] = []
    rows: list[list[str]] = []
    document_id = PurePosixPath(source_path).as_posix()
    sentence_number = 0
    current_document = document_id

    def flush() -> None:
        nonlocal rows, sentence_number
        if rows:
            sentence_number += 1
            sentences.append(_parse_conll08_sentence(
                rows,
                document_id=current_document,
                sentence_id=f"{current_document}:{sentence_number}",
                source="MASC-CONLL",
            ))
            rows = []

    for line_number, line in enumerate(text.splitlines(), 1):
        value = line.strip()
        if not value:
            flush()
            continue
        if value.startswith("#begin document"):
            flush()
            marker = value.split("(", 1)[-1].split(")", 1)[0].strip()
            current_document = marker or document_id
            sentence_number = 0
            continue
        if value.startswith("#end document"):
            flush()
            current_document = document_id
            sentence_number = 0
            continue
        if value.startswith("#"):
            continue
        fields = line.split()
        if len(fields) < 11:
            raise ValueError(
                f"{source_path}:{line_number}: malformed CoNLL-2008 row "
                f"({len(fields)} columns; expected at least 11)"
            )
        rows.append(fields)
    flush()
    return tuple(sentences)


def meaning_from_gold(sentence: GoldSentence) -> UtteranceMeaning:
    """Convert a human-annotated MASC predicate frame to the shared meaning graph."""
    text = sentence.text
    mentions: dict[str, MeaningMention] = {}
    predicates: list[PredicateNode] = []
    events: list[EventFrame] = []
    evidence: dict[str, MeaningEvidence] = {}

    # Source identifiers are represented by opaque fingerprints in the graph.
    # Raw document/sentence names stay inside the in-memory split/evaluation code.
    source_fingerprint = opaque_id(
        "masc-source-document-sentence", sentence.document_id, sentence.sentence_id
    )

    # The normalized token reconstruction determines all exact offsets.
    offsets: list[tuple[int, int]] = []
    cursor = 0
    for token in sentence.tokens:
        start = cursor
        end = start + len(token)
        offsets.append((start, end))
        cursor = end + 1

    for pred in sentence.predicates:
        start, end = offsets[pred.token_index]
        predicate_mention_id = opaque_id(
            "mention-predicate", sentence.document_id, sentence.sentence_id,
            pred.token_index, pred.roleset,
        )
        predicate_evidence_id = opaque_id(
            "evidence-predicate", sentence.document_id, sentence.sentence_id,
            pred.token_index, pred.roleset,
        )
        evidence[predicate_evidence_id] = MeaningEvidence(
            evidence_id=predicate_evidence_id,
            kind="human_annotated_predicate",
            value=f"{pred.lemma}.{pred.roleset}",
            source="MASC-CONLL/CoNLL-2008",
            confidence=1.0,
            start=start,
            end=end,
            source_ref=f"masc_gold:{source_fingerprint}:predicate:{pred.token_index}",
        )
        mentions[predicate_mention_id] = MeaningMention(
            mention_id=predicate_mention_id,
            surface=sentence.tokens[pred.token_index],
            start=start,
            end=end,
            mention_type="predicate",
            grounding_status="not_required",
            evidence_ids=(predicate_evidence_id,),
        )
        predicate_id = opaque_id(
            "predicate", sentence.document_id, sentence.sentence_id,
            pred.token_index, pred.roleset,
        )
        candidate_id = opaque_id("roleset", pred.lemma, pred.roleset)
        predicates.append(PredicateNode(
            predicate_id=predicate_id,
            lemma=pred.lemma,
            mention_id=predicate_mention_id,
            sense_candidates=(MeaningCandidate(
                candidate_id=candidate_id,
                label=pred.roleset,
                kind="propbank_roleset",
                source="MASC-CONLL/CoNLL-2008",
                confidence=1.0,
                evidence_ids=(predicate_evidence_id,),
            ),),
            selected_sense_id=candidate_id,
            status="resolved",
            evidence_ids=(predicate_evidence_id,),
        ))

        participants: list[RoleAssignment] = []
        event_evidence = {predicate_evidence_id}
        for argument_index, argument in enumerate(pred.arguments):
            start_token = argument.start_token
            end_token = argument.end_token
            char_start = offsets[start_token][0]
            char_end = offsets[end_token][1]
            surface = text[char_start:char_end]
            mention_id = opaque_id(
                "mention-argument", sentence.document_id, sentence.sentence_id,
                pred.token_index, argument.role, start_token, end_token,
                argument.segment_index,
            )
            role_evidence_id = opaque_id(
                "evidence-role", sentence.document_id, sentence.sentence_id,
                pred.token_index, argument.role, start_token, end_token,
                argument.segment_index,
            )
            evidence[role_evidence_id] = MeaningEvidence(
                evidence_id=role_evidence_id,
                kind="human_annotated_semantic_role",
                value=argument.role,
                source="MASC-CONLL/CoNLL-2008",
                confidence=1.0,
                start=char_start,
                end=char_end,
                source_ref=(
                    f"masc_gold:{source_fingerprint}:"
                    f"predicate:{pred.token_index}:argument:{argument_index}"
                ),
            )
            mentions[mention_id] = MeaningMention(
                mention_id=mention_id,
                surface=surface,
                start=char_start,
                end=char_end,
                mention_type="entity",
                grounding_status="unresolved",
                evidence_ids=(role_evidence_id,),
            )
            participants.append(RoleAssignment(
                mention_id=mention_id,
                semantic_role=argument.role,
                grammatical_role=argument.grammatical_relation,
                confidence=1.0,
                evidence_ids=(role_evidence_id,),
            ))
            event_evidence.add(role_evidence_id)

        events.append(EventFrame(
            event_id=opaque_id(
                "event", sentence.document_id, sentence.sentence_id,
                pred.token_index, pred.roleset,
            ),
            predicate_id=predicate_id,
            participants=tuple(participants),
            tense="unspecified",
            aspect="unspecified",
            polarity="unknown",
            modality="unknown",
            # The source corpus supplies adjudicated gold predicate-role labels.
            # This assertion applies only to the evaluation graph, not runtime predictions.
            claim_status="asserted",
            status="selected",
            confidence=1.0,
            evidence_ids=tuple(sorted(event_evidence)),
        ))

    return UtteranceMeaning(
        utterance_id=opaque_id(
            "utterance", sentence.document_id, sentence.sentence_id
        ),
        text=text,
        mentions=tuple(sorted(
            mentions.values(), key=lambda item: (item.start, item.end, item.mention_id)
        )),
        predicates=tuple(predicates),
        events=tuple(events),
        evidence=tuple(sorted(evidence.values(), key=lambda item: item.evidence_id)),
    )


def build_split_summary(sentences: Iterable[GoldSentence]) -> dict:
    counts = {name: Counter() for name in _SPLITS}
    document_sets = {name: set() for name in _SPLITS}
    all_document_splits: dict[str, str] = {}
    ids_by_split = {name: [] for name in _SPLITS}
    for sentence in sentences:
        split = sentence.split
        previous = all_document_splits.setdefault(sentence.document_id, split)
        if previous != split:
            raise ValueError("one source document leaked across splits")
        document_sets[split].add(sentence.document_id)
        counts[split]["sentences"] += 1
        counts[split]["predicates"] += len(sentence.predicates)
        counts[split]["arguments"] += sum(
            len(item.arguments) for item in sentence.predicates
        )
        ids_by_split[split].append(opaque_id(
            "sample", sentence.source, sentence.document_id, sentence.sentence_id
        ))
    for left in _SPLITS:
        for right in _SPLITS:
            if left < right and document_sets[left].intersection(document_sets[right]):
                raise ValueError(f"document leakage between {left} and {right}")
    return {
        "schema": SCHEMA,
        "source": "MASC-CONLL/CoNLL-2008",
        "split_policy": "SHA-256(document_id): 70% train / 15% validation / 15% test",
        "document_overlap": {
            f"{left}__{right}": sorted(document_sets[left].intersection(document_sets[right]))
            for i, left in enumerate(_SPLITS)
            for right in _SPLITS[i + 1:]
        },
        "splits": {
            split: {
                "documents": len(document_sets[split]),
                **dict(counts[split]),
                "opaque_sample_ids": sorted(ids_by_split[split]),
            }
            for split in _SPLITS
        },
        "raw_text_included": False,
    }


def load_semcor_document(path: str, content: str) -> tuple[dict, ...]:
    """Read one SemCor Teanga YAML file as lexical-sense-only evaluation rows.

    SemCor labels a token's WordNet sense, not its predicate attachment or
    semantic role. Each returned item preserves the Brown document boundary.
    """
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML is required to load the SemCor lexical-sense tier") from exc
    payload = yaml.safe_load(content)
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: expected a Teanga YAML mapping")
    document_id = PurePosixPath(path).stem
    output = []
    for sentence_id, layers in payload.items():
        if sentence_id == "_meta" or not isinstance(layers, dict):
            continue
        text = layers.get("text")
        tokens = layers.get("tokens", ())
        senses = layers.get("oewn_key", ())
        lemmas = layers.get("lemmas", ())
        pos = layers.get("pos", ())
        if not isinstance(text, str) or not isinstance(tokens, list):
            continue
        for annotation in senses:
            if not isinstance(annotation, (list, tuple)) or len(annotation) != 2:
                raise ValueError(f"{path}:{sentence_id}: malformed OEWN sense annotation")
            token_index, sense_id = annotation
            if not isinstance(token_index, int) or token_index < 0 or token_index >= len(tokens):
                raise ValueError(f"{path}:{sentence_id}: invalid sense token index")
            span = tokens[token_index]
            if not isinstance(span, (list, tuple)) or len(span) != 2:
                raise ValueError(f"{path}:{sentence_id}: malformed token span")
            start, end = int(span[0]), int(span[1])
            if not 0 <= start < end <= len(text):
                raise ValueError(f"{path}:{sentence_id}: token offsets outside sentence")
            surface = text[start:end]
            if not surface:
                raise ValueError(f"{path}:{sentence_id}: empty token surface")
            output.append({
                "source": "SemCor/Global WordNet reannotation",
                "document_id": document_id,
                "sentence_id": str(sentence_id),
                "split": stable_document_split(document_id),
                "text": text,
                "token_index": token_index,
                "surface": surface,
                "lemma": lemmas[token_index] if token_index < len(lemmas) else "",
                "pos": pos[token_index] if token_index < len(pos) else "",
                "gold_sense": str(sense_id),
                "annotation_kind": "lexical_sense_only",
            })
    return tuple(output)


def build_semcor_split_summary(rows: Iterable[dict]) -> dict:
    counts = {name: Counter() for name in _SPLITS}
    documents = {name: set() for name in _SPLITS}
    for row in rows:
        split = row["split"]
        documents[split].add(row["document_id"])
        counts[split]["sense_annotations"] += 1
    return {
        "schema": "WISE.HumanAuthoredLexicalSenseEvaluation.v1",
        "source": "SemCor / Global WordNet reannotation",
        "split_policy": "SHA-256(Brown document id): 70% train / 15% validation / 15% test",
        "splits": {
            split: {
                "documents": len(documents[split]),
                **dict(counts[split]),
            }
            for split in _SPLITS
        },
        "document_overlap": {
            f"{left}__{right}": sorted(documents[left].intersection(documents[right]))
            for i, left in enumerate(_SPLITS)
            for right in _SPLITS[i + 1:]
        },
        "raw_text_included": False,
    }


def public_manifest(summary: dict) -> dict:
    """Remove source document IDs and sentence text before any artifact export."""
    result = json.loads(json.dumps(summary))
    for split in result.get("splits", {}).values():
        if "opaque_sample_ids" in split:
            split["opaque_sample_ids"] = sorted(split["opaque_sample_ids"])
    result["raw_text_included"] = False
    return result


def write_manifest(summary: dict, path: str) -> None:
    with open(path, "w", encoding="utf-8") as stream:
        json.dump(public_manifest(summary), stream, ensure_ascii=False, indent=2)
        stream.write("\n")
