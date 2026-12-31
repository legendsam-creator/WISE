"""Held-out discourse benchmark using manually annotated GUM documents.

The corpus is downloaded at a pinned upstream revision and verified against
Git's blob SHA-1. Text and annotations are not vendored in this repository.
GUM is CC BY-NC-SA 4.0; this benchmark is for non-commercial research/evaluation.

The system is evaluated with oracle mention boundaries (GUM entity spans), but
entity types are predicted by WISE's train-fitted type learner. The linguistic
transfer parser, clause linker, quote detector and speech-act classifier are
run on raw sentence text. This makes the coreference scores conditional on
gold mention detection, which is reported explicitly.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

from wise_n.compact_symbolic_reasoner_v1 import CompactSymbolicReasoner
from wise_n.linguistic_analysis_v15 import ConlluToken, ConlluSentence, parse_conllu
from wise_n.linguistic_connection_v18 import (
    DocumentAwareEntityTypeLearner,
    MultiSourceMentionGrounder,
    SciERMention,
    SciERRecord,
    prepare_records,
)
from wise_n.linguistic_transfer_v17 import EnglishLinguisticTransfer


GUM_UD_REPOSITORY = "UniversalDependencies/UD_English-GUM"
GUM_UD_REVISION = "8e168382a25686ca6253deb7c4ef839494ddb154"
GUM_LICENSE = "CC BY-NC-SA 4.0"
GUM_FILES = {
    "train": {
        "name": "en_gum-ud-train.conllu",
        "size": 21037948,
        "git_blob_sha1": "a607564c407b52f792386915fa9511755c3ecda7",
    },
    "dev": {
        "name": "en_gum-ud-dev.conllu",
        "size": 2977502,
        "git_blob_sha1": "6cd7c1483635d6fe7609caa0d421e8940f571fa7",
    },
    "test": {
        "name": "en_gum-ud-test.conllu",
        "size": 2956082,
        "git_blob_sha1": "2e274964d530127ea28b8ce5cae1ab9ffbc9e21b",
    },
}

_ENTITY_LINK_RE = re.compile(r"-(ana|appos|cata|coref|disc|pred|sgl)(?=-|$)")
_ENTITY_EVENT_RE = re.compile(r"\((\d+)-([^()]*)|(\d+)\)|\)")
_QUOTE_OPEN_RE = re.compile(r"<\s*quote\b[^>]*>", re.IGNORECASE)
_QUOTE_CLOSE_RE = re.compile(r"</\s*quote\s*>", re.IGNORECASE)
_CLAUSE_LABELS = frozenset({
    "ccomp", "xcomp", "advcl", "acl", "conj", "parataxis", "csubj", "csubj:pass",
})
_QUOTE_CHARS = frozenset({'"', "“", "”", "‘", "’"})
_THIRD_PERSON_PRONOUNS = frozenset({
    "he", "him", "his", "himself", "she", "her", "hers", "herself",
    "it", "its", "itself", "they", "them", "their", "theirs", "themselves",
    "this", "that", "these", "those", "who", "whom", "whose", "which",
})
_FIRST_SECOND_PERSON = frozenset({
    "i", "me", "my", "mine", "we", "us", "our", "ours",
    "you", "your", "yours",
})
_SURFACE_TRANSLATION = str.maketrans({
    "’": "'", "‘": "'", "“": '"', "”": '"',
    "–": "-", "—": "-", "−": "-",
})


@dataclass(frozen=True)
class GumToken:
    token_id: int
    form: str
    lemma: str
    upos: str
    xpos: str
    feats: str
    head: int
    deprel: str
    misc: dict[str, str]
    start: int
    end: int


@dataclass(frozen=True)
class GoldMention:
    mention_id: str
    entity_id: str
    entity_type: str
    link_type: str
    sentence_id: str
    sentence_index: int
    start_token: int
    end_token: int
    start_char: int
    end_char: int
    surface: str
    split_antecedent: bool = False


@dataclass(frozen=True)
class GoldQuoteBoundary:
    sentence_id: str
    sentence_index: int
    token_id: int
    kind: str


@dataclass(frozen=True)
class GoldClauseEdge:
    head_token: int
    child_token: int
    relation: str
    marker: str
    subtype: str = ""


@dataclass
class GumSentence:
    document_id: str
    sentence_id: str
    text: str
    s_type: str
    tokens: tuple[GumToken, ...]
    sentence_index: int
    mentions: list[GoldMention] = field(default_factory=list)
    quote_boundaries: list[GoldQuoteBoundary] = field(default_factory=list)
    unsupported_entity_mentions: int = 0


@dataclass
class GumDocument:
    document_id: str
    sentences: list[GumSentence]
    mentions: list[GoldMention]
    open_quote_count: int = 0
    unclosed_entity_count: int = 0


@dataclass
class _OpenMention:
    entity_id: str
    entity_type: str
    link_type: str
    sentence_id: str
    sentence_index: int
    token_id: int
    start_char: int
    split_antecedent: bool
    mention_id: str


def _normalize_for_alignment(text: str) -> str:
    return text.translate(_SURFACE_TRANSLATION)


def _align_token_spans(text: str, forms: Sequence[str]) -> tuple[tuple[int, int], ...]:
    """Align CoNLL-U forms to source text without silently fabricating offsets."""
    normalized = _normalize_for_alignment(text)
    cursor = 0
    spans: list[tuple[int, int]] = []
    for form in forms:
        needle = _normalize_for_alignment(form)
        position = normalized.find(needle, cursor)
        if position < 0:
            position = normalized.casefold().find(needle.casefold(), cursor)
        if position < 0:
            spans.append((-1, -1))
            continue
        spans.append((position, position + len(needle)))
        cursor = position + len(needle)
    return tuple(spans)


def _parse_misc(value: str) -> dict[str, str]:
    if value in {"", "_"}:
        return {}
    result: dict[str, str] = {}
    for piece in value.split("|"):
        if not piece:
            continue
        key, separator, item = piece.partition("=")
        if separator:
            result[key] = item
        else:
            result[piece] = "Yes"
    return result


def _entity_events(value: str) -> list[tuple[str, str, str]]:
    """Return ordered open/close events from GUM's nested Entity brackets."""
    events: list[tuple[str, str, str]] = []
    for match in _ENTITY_EVENT_RE.finditer(value):
        if match.group(1) is not None:
            events.append(("open", match.group(1), match.group(2)))
        elif match.group(3) is not None:
            events.append(("close_id", match.group(3), ""))
        else:
            events.append(("close_top", "", ""))
    return events


def _parse_entity_type(metadata: str) -> tuple[str, str]:
    entity_type = metadata.split("-", 1)[0].split(":", 1)[0].casefold()
    links = _ENTITY_LINK_RE.findall(metadata)
    link_type = links[-1] if links else "unknown"
    return entity_type or "unknown", link_type


def _finish_mention(
    opened: _OpenMention,
    sentence: GumSentence,
    end_token: GumToken,
) -> GoldMention | None:
    if opened.sentence_index != sentence.sentence_index:
        return None
    if opened.start_char < 0 or end_token.end < 0 or end_token.end < opened.start_char:
        return None
    surface = sentence.text[opened.start_char:end_token.end]
    if not surface:
        return None
    return GoldMention(
        mention_id=opened.mention_id,
        entity_id=opened.entity_id,
        entity_type=opened.entity_type,
        link_type=opened.link_type,
        sentence_id=opened.sentence_id,
        sentence_index=opened.sentence_index,
        start_token=opened.token_id,
        end_token=end_token.token_id,
        start_char=opened.start_char,
        end_char=end_token.end,
        surface=surface,
        split_antecedent=opened.split_antecedent,
    )


def parse_gum_conllu(raw: str) -> tuple[GumDocument, ...]:
    """Read document metadata, dependency trees and standoff-like MISC spans."""
    documents: list[GumDocument] = []
    current_doc_id: str | None = None
    current_sent: dict | None = None
    open_mentions: list[_OpenMention] = []
    mention_counter = 0
    quote_stack: list[tuple[int, int, str]] = []
    sentence_index = 0
    doc_unclosed_entities = 0
    doc_unclosed_quotes = 0

    def close_entity(entity_id: str | None, token: GumToken, sentence: GumSentence) -> None:
        nonlocal open_mentions
        if entity_id is None:
            if not open_mentions:
                return
            opened = open_mentions.pop()
        else:
            selected = next(
                (i for i in range(len(open_mentions) - 1, -1, -1)
                 if open_mentions[i].entity_id == entity_id),
                None,
            )
            if selected is None:
                return
            opened = open_mentions.pop(selected)
        mention = _finish_mention(opened, sentence, token)
        if mention is not None:
            sentence.mentions.append(mention)

    def finish_sentence() -> GumSentence | None:
        nonlocal current_sent, sentence_index
        if current_sent is None or not current_sent["rows"]:
            current_sent = None
            return None
        text = current_sent["text"]
        rows = current_sent["rows"]
        spans = _align_token_spans(text, [row[1] for row in rows])
        tokens = []
        for row, (start, end) in zip(rows, spans):
            token_id, form, lemma, upos, xpos, feats, head, deprel, misc_raw = row
            tokens.append(GumToken(
                token_id=token_id, form=form, lemma=lemma, upos=upos,
                xpos=xpos, feats=feats, head=head, deprel=deprel,
                misc=_parse_misc(misc_raw), start=start, end=end,
            ))
        sentence = GumSentence(
            document_id=current_doc_id or "unknown",
            sentence_id=current_sent["sentence_id"] or f"sent-{sentence_index}",
            text=text,
            s_type=current_sent["s_type"] or "unknown",
            tokens=tuple(tokens),
            sentence_index=sentence_index,
        )
        sentence_index += 1
        current_sent = None
        return sentence

    def finish_document() -> None:
        nonlocal current_doc_id, sentence_index, doc_unclosed_entities, doc_unclosed_quotes
        if current_doc_id is None:
            return
        for opened in list(open_mentions):
            if opened.sentence_index < sentence_index:
                doc_unclosed_entities += 1
        open_mentions.clear()
        doc_unclosed_quotes += len(quote_stack)
        quote_stack.clear()
        documents.append(GumDocument(
            document_id=current_doc_id,
            sentences=document_sentences,
            mentions=[mention for sent in document_sentences for mention in sent.mentions],
            open_quote_count=doc_unclosed_quotes,
            unclosed_entity_count=doc_unclosed_entities,
        ))
        current_doc_id = None
        sentence_index = 0
        doc_unclosed_entities = 0
        doc_unclosed_quotes = 0

    document_sentences: list[GumSentence] = []

    def append_sentence(sentence: GumSentence | None) -> None:
        if sentence is not None:
            document_sentences.append(sentence)

    for line_number, line in enumerate(raw.splitlines() + [""], 1):
        if line.startswith("# newdoc id = "):
            append_sentence(finish_sentence())
            finish_document()
            current_doc_id = line.partition("=")[2].strip()
            document_sentences = []
            sentence_index = 0
            continue
        if line.startswith("# sent_id = "):
            append_sentence(finish_sentence())
            current_sent = {
                "sentence_id": line.partition("=")[2].strip(),
                "text": "",
                "s_type": "unknown",
                "rows": [],
            }
            if current_doc_id is None:
                current_doc_id = "implicit-document"
            continue
        if line.startswith("# text = "):
            if current_sent is None:
                current_sent = {
                    "sentence_id": f"sent-{sentence_index}",
                    "text": "", "s_type": "unknown", "rows": [],
                }
            current_sent["text"] = line[len("# text = "):]
            continue
        if line.startswith("# s_type = "):
            if current_sent is not None:
                current_sent["s_type"] = line.partition("=")[2].strip()
            continue
        if line.startswith("#") or not line.strip():
            if not line.strip():
                append_sentence(finish_sentence())
            continue
        fields = line.split("\t")
        if len(fields) != 10 or not fields[0].isdigit():
            continue
        if current_sent is None:
            current_sent = {
                "sentence_id": f"sent-{sentence_index}",
                "text": "", "s_type": "unknown", "rows": [],
            }
        head = int(fields[6]) if fields[6].isdigit() else 0
        current_sent["rows"].append((
            int(fields[0]), fields[1], fields[2], fields[3], fields[4],
            fields[5], head, fields[7], fields[9],
        ))
        # Entity brackets are parsed after token offsets are known; events are
        # replayed when the sentence is finalized below.
        # Keep the row's MISC string available in original order.

    append_sentence(finish_sentence())
    finish_document()

    # Replay entity and quotation annotations with reliable per-sentence offsets.
    # This pass allows mentions to cross token rows without requiring file-order
    # side effects while preserving the original nested bracket ordering.
    for document in documents:
        doc_open: list[_OpenMention] = []
        counter = 0
        global_token = 0
        quote_open = False
        rebuilt_mentions: list[GoldMention] = []
        for sent in document.sentences:
            rebuilt_quotes: list[GoldQuoteBoundary] = []
            token_by_id = {item.token_id: item for item in sent.tokens}
            for token in sent.tokens:
                entity_value = token.misc.get("Entity", "")
                for kind, entity_id, metadata in _entity_events(entity_value):
                    if kind == "open":
                        counter += 1
                        entity_type, link_type = _parse_entity_type(metadata)
                        split_antecedent = "SplitAnte" in token.misc
                        doc_open.append(_OpenMention(
                            entity_id=entity_id,
                            entity_type=entity_type,
                            link_type=link_type,
                            sentence_id=sent.sentence_id,
                            sentence_index=sent.sentence_index,
                            token_id=token.token_id,
                            start_char=token.start,
                            split_antecedent=split_antecedent,
                            mention_id=f"{document.document_id}:m{counter}",
                        ))
                    elif kind == "close_id":
                        selected = next(
                            (i for i in range(len(doc_open) - 1, -1, -1)
                             if doc_open[i].entity_id == entity_id),
                            None,
                        )
                        if selected is not None:
                            opened = doc_open.pop(selected)
                            mention = _finish_mention(opened, sent, token)
                            if mention is not None:
                                rebuilt_mentions.append(mention)
                    else:
                        if doc_open:
                            opened = doc_open.pop()
                            mention = _finish_mention(opened, sent, token)
                            if mention is not None:
                                rebuilt_mentions.append(mention)
                xml = token.misc.get("XML", "")
                if _QUOTE_OPEN_RE.search(xml):
                    rebuilt_quotes.append(GoldQuoteBoundary(
                        sent.sentence_id, sent.sentence_index, token.token_id, "open"
                    ))
                    quote_open = True
                if _QUOTE_CLOSE_RE.search(xml):
                    rebuilt_quotes.append(GoldQuoteBoundary(
                        sent.sentence_id, sent.sentence_index, token.token_id, "close"
                    ))
                    quote_open = False
                global_token += 1
            sent.quote_boundaries = rebuilt_quotes
            sent.mentions = [
                item for item in rebuilt_mentions
                if item.sentence_id == sent.sentence_id
            ]
            # Remove already emitted sentence mentions from the temporary list.
            rebuilt_mentions = [
                item for item in rebuilt_mentions
                if item.sentence_id != sent.sentence_id
            ]
        document.mentions = [
            item for sentence in document.sentences for item in sentence.mentions
        ]
        document.unclosed_entity_count = len(doc_open)
        document.open_quote_count = int(quote_open)
    return tuple(documents)


def _as_scier_records(documents: Sequence[GumDocument]) -> tuple[SciERRecord, ...]:
    records: list[SciERRecord] = []
    for document in documents:
        for sentence in document.sentences:
            mentions = []
            for mention in sorted(sentence.mentions, key=lambda item: (item.start_char, item.end_char)):
                if mention.start_char < 0 or mention.end_char <= mention.start_char:
                    continue
                mentions.append(SciERMention(
                    text=mention.surface,
                    entity_type=mention.entity_type,
                    mention_id=mention.mention_id,
                ))
            records.append(SciERRecord(
                document_id=document.document_id,
                sentence_id=sentence.sentence_id,
                sentence=sentence.text,
                mentions=tuple(mentions),
                relations=(),
            ))
    return tuple(records)


def _records_to_conllu(documents: Sequence[GumDocument]) -> tuple[ConlluSentence, ...]:
    output = []
    for document in documents:
        for sentence in document.sentences:
            output.append(ConlluSentence(tuple(
                ConlluToken(
                    token_id=token.token_id,
                    form=token.form,
                    lemma=token.lemma,
                    upos=token.upos,
                    features=token.feats,
                    head=token.head,
                    deprel=token.deprel,
                )
                for token in sentence.tokens
            )))
    return tuple(output)


def _download_split(split: str, cache_dir: Path) -> str:
    source = GUM_FILES[split]
    destination = cache_dir / source["name"]
    cache_dir.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        data = destination.read_bytes()
    else:
        url = (
            f"https://raw.githubusercontent.com/{GUM_UD_REPOSITORY}/"
            f"{GUM_UD_REVISION}/{source['name']}"
        )
        request = urllib.request.Request(
            url,
            headers={"User-Agent": "WISE-discourse-benchmark/1.0"},
        )
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                data = response.read()
        except (urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError(f"could not download pinned GUM {split} file") from exc
    git_blob_header = f"blob {len(data)}\0".encode("ascii")
    actual_sha = hashlib.sha1(git_blob_header + data).hexdigest()
    if len(data) != source["size"] or actual_sha != source["git_blob_sha1"]:
        destination.unlink(missing_ok=True)
        raise ValueError(
            f"GUM {split} integrity check failed: size={len(data)}, "
            f"git_blob_sha1={actual_sha}"
        )
    if not destination.exists():
        destination.write_bytes(data)
    return data.decode("utf-8")


def _gold_clause_edges(sentence: GumSentence) -> tuple[GoldClauseEdge, ...]:
    by_id = {item.token_id: item for item in sentence.tokens}
    children_by_head: dict[int, list[GumToken]] = defaultdict(list)
    for token in sentence.tokens:
        children_by_head[token.head].append(token)
    edges = []
    for child in sentence.tokens:
        relation_parts = child.deprel.split(":", 1)
        base = relation_parts[0]
        subtype = relation_parts[1] if len(relation_parts) > 1 else ""
        if base not in _CLAUSE_LABELS or child.upos not in {"VERB", "AUX"}:
            continue
        parent = by_id.get(child.head)
        if parent is None:
            continue
        # Relative clauses are UD acl:relcl children of an antecedent noun.
        # For the event-to-event comparison, canonicalize that noun to its
        # nearest governing finite/auxiliary event (e.g. dog -> ran).
        if parent.upos not in {"VERB", "AUX"} and base == "acl":
            seen = set()
            governor = parent
            while governor.head and governor.head not in seen:
                seen.add(governor.head)
                ancestor = by_id.get(governor.head)
                if ancestor is None:
                    break
                if ancestor.upos in {"VERB", "AUX"}:
                    parent = ancestor
                    break
                governor = ancestor
            else:
                ancestor = None
            if parent.upos not in {"VERB", "AUX"}:
                continue
        elif parent.upos not in {"VERB", "AUX"}:
            continue
        marker = ""
        for dependent in children_by_head.get(child.token_id, ()):
            if dependent.deprel.split(":", 1)[0] in {"mark", "case"}:
                marker = dependent.lemma.casefold()
                break
        edges.append(GoldClauseEdge(
            head_token=parent.token_id,
            child_token=child.token_id,
            relation=base,
            marker=marker,
            subtype=subtype,
        ))
    return tuple(edges)


def _metric(tp: int, fp: int, fn: int) -> dict[str, float | int]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(2 * precision * recall / (precision + recall), 4)
        if precision + recall else 0.0,
    }


def _gold_sentence_labels(sentences: Sequence[GumSentence]) -> dict[str, str]:
    result = {}
    for sentence in sentences:
        label = sentence.s_type.casefold()
        normalized = {
            "decl": "statement",
            "q": "question",
            "wh": "question",
            "imp": "command",
        }.get(label)
        if normalized:
            result[sentence.sentence_id] = normalized
    return result


def _entity_antecedents(
    mention: GoldMention,
    mentions: Sequence[GoldMention],
) -> set[str]:
    return {
        item.mention_id for item in mentions
        if item.entity_id == mention.entity_id
        and item.mention_id != mention.mention_id
        and (item.sentence_index, item.start_char)
        < (mention.sentence_index, mention.start_char)
        and not item.split_antecedent
    }


def _evaluate_coreference(
    document: GumDocument,
    prepared_by_sentence: dict[str, object],
    meaning_by_sentence: dict[str, object],
    candidates,
) -> dict:
    all_mentions = sorted(
        document.mentions,
        key=lambda item: (item.sentence_index, item.start_char, item.end_char),
    )
    gold_ana = [
        item for item in all_mentions
        if item.link_type == "ana" and not item.split_antecedent
    ]
    gold_by_id = {item.mention_id: item for item in all_mentions}
    gold_by_span = {
        (item.sentence_id, item.start_char, item.end_char): item
        for item in all_mentions
    }
    predicted_lookup: dict[str, GoldMention] = {}
    for sentence_id, meaning in meaning_by_sentence.items():
        for mention in meaning.mentions:
            gold = gold_by_span.get((sentence_id, mention.start, mention.end))
            if gold is not None:
                predicted_lookup[mention.mention_id] = gold

    selected = 0
    selected_correct = 0
    selected_wrong = 0
    candidate_cover = 0
    candidate_sources = 0
    candidate_top1_correct = 0
    ambiguous_sources = 0
    no_candidate_sources = 0
    candidate_miss = 0
    antecedent_error_examples: list[dict] = []
    antecedent_correct_examples: list[dict] = []
    source_status: dict[str, list] = defaultdict(list)
    for item in candidates:
        source_gold = predicted_lookup.get(item.source_mention_id)
        target_gold = predicted_lookup.get(item.target_mention_id)
        if source_gold is not None:
            source_status[source_gold.mention_id].append((item, target_gold))

    sentence_by_id = {item.sentence_id: item for item in document.sentences}

    def mention_roles(gold_mention: GoldMention) -> list[str]:
        meaning = meaning_by_sentence.get(gold_mention.sentence_id)
        if meaning is None:
            return []
        roles = {
            participant.grammatical_role
            for event in meaning.events
            for participant in event.participants
            if participant.mention_id in {
                mention.mention_id for mention in meaning.mentions
                if (mention.start, mention.end) == (
                    gold_mention.start_char, gold_mention.end_char
                )
            }
        }
        return sorted(roles)

    scored = 0
    for source in gold_ana:
        valid_antecedents = _entity_antecedents(source, all_mentions)
        if not valid_antecedents:
            continue
        scored += 1
        options = source_status.get(source.mention_id, [])
        valid_options = [
            (candidate, target)
            for candidate, target in options
            if target is not None and target.mention_id in valid_antecedents
        ]
        if valid_options:
            candidate_cover += 1
        if not options:
            no_candidate_sources += 1
            continue
        candidate_sources += 1
        ranked_options = sorted(
            options,
            key=lambda pair: (
                -pair[0].confidence,
                -(pair[1].sentence_index if pair[1] is not None else -1),
                -(pair[1].start_char if pair[1] is not None else 0),
            ),
        )
        top_target = ranked_options[0][1]
        top_is_correct = (
            top_target is not None and top_target.mention_id in valid_antecedents
        )
        if top_is_correct:
            candidate_top1_correct += 1
        if source.surface.casefold().strip(".,!?;:()[]{}\\\"'“”‘’") in _THIRD_PERSON_PRONOUNS:
            source_sentence = sentence_by_id.get(source.sentence_id)
            source_text = source_sentence.text if source_sentence is not None else ""
            context_start = max(0, source.start_char - 48)
            context_end = min(len(source_text), source.end_char + 48)
            example = {
                "pronoun": source.surface,
                "source_sentence_id": source.sentence_id,
                "source_sentence_index": source.sentence_index,
                "source_context": source_text[context_start:context_end],
                "source_grammatical_roles": mention_roles(source),
                "top1_correct": bool(top_is_correct),
                "gold_antecedents": [
                    {
                        "surface": gold_by_id[mention_id].surface,
                        "sentence_id": gold_by_id[mention_id].sentence_id,
                        "sentence_index": gold_by_id[mention_id].sentence_index,
                        "grammatical_roles": mention_roles(gold_by_id[mention_id]),
                    }
                    for mention_id in sorted(
                        valid_antecedents,
                        key=lambda key: (
                            -gold_by_id[key].sentence_index,
                            -gold_by_id[key].start_char,
                        ),
                    )[:4]
                ],
                "ranked_candidates": [
                    {
                        "surface": target.surface if target is not None else None,
                        "sentence_id": target.sentence_id if target is not None else None,
                        "sentence_index": target.sentence_index if target is not None else None,
                        "confidence": candidate.confidence,
                        "status": candidate.status,
                        "reason": candidate.reason,
                        "grammatical_roles": mention_roles(target) if target is not None else [],
                    }
                    for candidate, target in ranked_options[:4]
                ],
            }
            (antecedent_correct_examples if top_is_correct else antecedent_error_examples).append(example)
        if any(item.status == "ambiguous" for item, _ in options):
            ambiguous_sources += 1
        selected_options = [
            (item, target) for item, target in options if item.status == "selected"
        ]
        if not selected_options:
            continue
        selected += 1
        if any(target is not None and target.mention_id in valid_antecedents for _, target in selected_options):
            selected_correct += 1
        else:
            selected_wrong += 1
            candidate_miss += 1

    all_selected = [
        item for options in source_status.values()
        for item, _target in options if item.status == "selected"
    ]
    metrics = _metric(
        selected_correct,
        max(0, selected - selected_correct),
        max(0, scored - selected_correct),
    )
    metrics.update({
        "gold_anaphoric_mentions": len(gold_ana),
        "scored_anaphoric_mentions": scored,
        "selected_mentions": selected,
        "selected_correct": selected_correct,
        "selected_wrong": selected_wrong,
        "selective_coverage": round(selected / scored, 4) if scored else 0.0,
        "selective_accuracy": round(selected_correct / selected, 4) if selected else 0.0,
        "false_commit_rate": round(selected_wrong / selected, 4) if selected else 0.0,
        "candidate_recall": round(candidate_cover / scored, 4) if scored else 0.0,
        "candidate_sources": candidate_sources,
        "candidate_sources_with_valid_antecedent": candidate_cover,
        "candidate_source_coverage": round(candidate_sources / scored, 4) if scored else 0.0,
        "candidate_top1_correct": candidate_top1_correct,
        "candidate_top1_precision": (
            round(candidate_top1_correct / candidate_sources, 4) if candidate_sources else 0.0
        ),
        "candidate_top1_recall": (
            round(candidate_top1_correct / scored, 4) if scored else 0.0
        ),
        "ambiguous_sources": ambiguous_sources,
        "abstentions_without_candidates": no_candidate_sources,
        "candidate_misses": candidate_miss,
        "predicted_selected_links_all_sources": len(all_selected),
        "antecedent_error_examples": antecedent_error_examples[:12],
        "antecedent_correct_examples": antecedent_correct_examples[:8],
        "gold_cataphoric_mentions": sum(item.link_type == "cata" for item in all_mentions),
        "gold_split_antecedent_mentions": sum(item.split_antecedent for item in all_mentions),
        "oracle_mention_spans": True,
        "entity_types": "WISE train-fitted predictions (not test gold types)",
    })

    # The GUM "ana" link label also covers definite descriptions and
    # other nominal anaphors. Report the pronoun subset separately because
    # WISE's current resolver intentionally handles third-person pronouns,
    # not all entity-mention chains or first/second-person speaker deixis.
    pronoun_ana = [
        item for item in gold_ana
        if item.surface.casefold().strip(".,!?;:()[]{}\\\"'“”‘’")
        in _THIRD_PERSON_PRONOUNS
    ]
    pr_scored = pr_candidate_sources = pr_candidate_cover = 0
    pr_top1_correct = pr_selected = pr_selected_correct = pr_selected_wrong = 0
    for source in pronoun_ana:
        valid_antecedents = _entity_antecedents(source, all_mentions)
        if not valid_antecedents:
            continue
        pr_scored += 1
        options = source_status.get(source.mention_id, [])
        if not options:
            continue
        pr_candidate_sources += 1
        if any(
            target is not None and target.mention_id in valid_antecedents
            for _candidate, target in options
        ):
            pr_candidate_cover += 1
        ranked = sorted(
            options,
            key=lambda pair: (
                -pair[0].confidence,
                -(pair[1].sentence_index if pair[1] is not None else -1),
                -(pair[1].start_char if pair[1] is not None else 0),
            ),
        )
        top_target = ranked[0][1]
        if top_target is not None and top_target.mention_id in valid_antecedents:
            pr_top1_correct += 1
        selected_options = [
            (candidate, target) for candidate, target in options
            if candidate.status == "selected"
        ]
        if selected_options:
            pr_selected += 1
            if any(
                target is not None and target.mention_id in valid_antecedents
                for _candidate, target in selected_options
            ):
                pr_selected_correct += 1
            else:
                pr_selected_wrong += 1
    metrics.update({
        "pronominal_gold_anaphoric_mentions": len(pronoun_ana),
        "pronominal_scored_anaphoric_mentions": pr_scored,
        "pronominal_candidate_sources": pr_candidate_sources,
        "pronominal_candidate_sources_with_valid_antecedent": pr_candidate_cover,
        "pronominal_candidate_source_coverage": (
            round(pr_candidate_sources / pr_scored, 4) if pr_scored else 0.0
        ),
        "pronominal_candidate_recall": (
            round(pr_candidate_cover / pr_scored, 4) if pr_scored else 0.0
        ),
        "pronominal_candidate_top1_correct": pr_top1_correct,
        "pronominal_candidate_top1_precision": (
            round(pr_top1_correct / pr_candidate_sources, 4)
            if pr_candidate_sources else 0.0
        ),
        "pronominal_candidate_top1_recall": (
            round(pr_top1_correct / pr_scored, 4) if pr_scored else 0.0
        ),
        "pronominal_selected_mentions": pr_selected,
        "pronominal_selected_correct": pr_selected_correct,
        "pronominal_selected_wrong": pr_selected_wrong,
        "pronominal_selective_coverage": (
            round(pr_selected / pr_scored, 4) if pr_scored else 0.0
        ),
        "pronominal_selective_accuracy": (
            round(pr_selected_correct / pr_selected, 4) if pr_selected else 0.0
        ),
        "nonpronominal_anaphoric_mentions": len(gold_ana) - len(pronoun_ana),
        "first_second_person_anaphoric_mentions": sum(
            item.surface.casefold().strip(".,!?;:()[]{}\\\"'“”‘’")
            in _FIRST_SECOND_PERSON for item in gold_ana
        ),
    })

    # Break down the resolver's errors by pronoun form. A single aggregate
    # hides the different agreement, animacy and discourse-reference problems.
    by_pronoun_counts: dict[str, Counter] = defaultdict(Counter)
    for source in pronoun_ana:
        valid_antecedents = _entity_antecedents(source, all_mentions)
        if not valid_antecedents:
            continue
        pronoun = source.surface.casefold().strip(".,!?;:()[]{}\\\"'“”‘’")
        counts = by_pronoun_counts[pronoun]
        counts["scored"] += 1
        options = source_status.get(source.mention_id, [])
        if not options:
            continue
        counts["candidate_sources"] += 1
        if any(
            target is not None and target.mention_id in valid_antecedents
            for _candidate, target in options
        ):
            counts["candidate_sources_with_valid_antecedent"] += 1
        ranked = sorted(
            options,
            key=lambda pair: (
                -pair[0].confidence,
                pair[1].start_char if pair[1] is not None else 10**9,
            ),
        )
        if ranked[0][1] is not None and ranked[0][1].mention_id in valid_antecedents:
            counts["top1_correct"] += 1
        selected_options = [
            (candidate, target) for candidate, target in options
            if candidate.status == "selected"
        ]
        if selected_options:
            counts["selected"] += 1
            if any(
                target is not None and target.mention_id in valid_antecedents
                for _candidate, target in selected_options
            ):
                counts["selected_correct"] += 1
            else:
                counts["selected_wrong"] += 1
    metrics["by_pronoun"] = {
        pronoun: {
            **dict(counts),
            "candidate_source_coverage": round(
                counts["candidate_sources"] / counts["scored"], 4
            ) if counts["scored"] else 0.0,
            "candidate_recall": round(
                counts["candidate_sources_with_valid_antecedent"] / counts["scored"], 4
            ) if counts["scored"] else 0.0,
            "candidate_top1_precision": round(
                counts["top1_correct"] / counts["candidate_sources"], 4
            ) if counts["candidate_sources"] else 0.0,
            "candidate_top1_recall": round(
                counts["top1_correct"] / counts["scored"], 4
            ) if counts["scored"] else 0.0,
            "selective_accuracy": round(
                counts["selected_correct"] / counts["selected"], 4
            ) if counts["selected"] else 0.0,
            "selective_coverage": round(
                counts["selected"] / counts["scored"], 4
            ) if counts["scored"] else 0.0,
        }
        for pronoun, counts in sorted(by_pronoun_counts.items())
    }

    threshold_rows = []
    for threshold in (0.50, 0.60, 0.70, 0.78, 0.85, 0.90):
        tp = fp = selected_at_threshold = 0
        for source in gold_ana:
            valid_antecedents = _entity_antecedents(source, all_mentions)
            if not valid_antecedents:
                continue
            options = source_status.get(source.mention_id, [])
            high = [
                (item, target) for item, target in options
                if item.status == "selected" and item.confidence >= threshold
            ]
            if not high:
                continue
            best = max(high, key=lambda pair: (
                pair[0].confidence,
                pair[1].sentence_index if pair[1] is not None else -1,
                pair[1].start_char if pair[1] is not None else 0,
            ))
            selected_at_threshold += 1
            if best[1] is not None and best[1].mention_id in valid_antecedents:
                tp += 1
            else:
                fp += 1
        threshold_rows.append({
            "heuristic_score_threshold": threshold,
            "coverage": round(selected_at_threshold / scored, 4) if scored else 0.0,
            "selective_accuracy": round(tp / selected_at_threshold, 4) if selected_at_threshold else 0.0,
            "selected": selected_at_threshold,
            "correct": tp,
            "wrong": fp,
        })
    metrics["risk_coverage_by_heuristic_threshold"] = threshold_rows
    return metrics


def _map_event_tokens(meaning, tokens) -> dict[str, tuple[int, int]]:
    mention_by_id = {item.mention_id: item for item in meaning.mentions}
    predicate_by_id = {item.predicate_id: item for item in meaning.predicates}
    grouped = {event_id for group in meaning.interpretation_groups for event_id in group.event_ids}
    mapped = {}
    for event in meaning.events:
        if event.event_id in grouped:
            continue
        predicate = predicate_by_id.get(event.predicate_id)
        mention = mention_by_id.get(predicate.mention_id) if predicate and predicate.mention_id else None
        if mention is None:
            continue
        overlapping = [
            token for token in tokens
            if token.start >= 0 and token.end > token.start
            and token.start < mention.end and token.end > mention.start
        ]
        verbal = [
            token for token in overlapping
            if str(getattr(token, "upos", "")).upper() in {"VERB", "AUX"}
        ]
        if verbal:
            overlapping = verbal
        else:
            # The clause benchmark scores event-to-event arcs; do not align a
            # nominal/adjectival copular complement as a verbal endpoint.
            overlapping = []
        if not overlapping:
            lemma = str(predicate.lemma or "").casefold()
            candidates = [
                token for token in tokens
                if token.start >= 0 and token.end > token.start
                and str(getattr(token, "upos", "")).upper() in {"VERB", "AUX"}
                and str(getattr(token, "lemma", "")).casefold() == lemma
            ]
            candidates.sort(key=lambda item: (
                abs(item.start - mention.start),
                abs(item.end - mention.end),
                int(getattr(item, "index", 0)),
            ))
            if candidates:
                first_distance = abs(candidates[0].start - mention.start)
                second_distance = (
                    abs(candidates[1].start - mention.start)
                    if len(candidates) > 1 else None
                )
                if second_distance is None or second_distance - first_distance >= 2:
                    overlapping = candidates[:1]
        if overlapping:
            token = min(
                overlapping,
                key=lambda item: abs(item.start - mention.start) + abs(item.end - mention.end),
            )
            mapped[event.event_id] = (token.start, token.end)
    return mapped



def _token_diagnostic(token: GumToken, tokens_by_id: dict[int, GumToken]) -> dict:
    """Serialize a gold token with source offsets and its immediate dependency head."""
    head = tokens_by_id.get(token.head)
    return {
        "token_id": token.token_id,
        "form": token.form,
        "lemma": token.lemma,
        "upos": token.upos,
        "xpos": token.xpos,
        "feats": token.feats,
        "morphology": token.feats,
        "start_char": token.start,
        "end_char": token.end,
        "char_span": [token.start, token.end],
        "head_token_id": token.head,
        "head_form": head.form if head is not None else "ROOT",
        "head_upos": head.upos if head is not None else "ROOT",
        "deprel": token.deprel,
    }


def _nominal_head_diagnostic(
    token: GumToken,
    tokens_by_id: dict[int, GumToken],
) -> dict:
    """Follow the gold dependency path to the nearest nominal head, if present."""
    path = []
    seen = {token.token_id}
    current = token
    nominal = None
    while current.head and current.head not in seen:
        seen.add(current.head)
        parent = tokens_by_id.get(current.head)
        if parent is None:
            break
        path.append(_token_diagnostic(parent, tokens_by_id))
        if parent.upos in {"NOUN", "PROPN", "PRON"}:
            nominal = parent
            break
        current = parent
    return {
        "nominal_head": (
            _token_diagnostic(nominal, tokens_by_id) if nominal is not None else None
        ),
        "dependency_path": path,
    }


def _event_participant_diagnostics(event, meaning) -> list[dict]:
    mention_by_id = {item.mention_id: item for item in meaning.mentions}
    output = []
    for participant in event.participants:
        mention = mention_by_id.get(participant.mention_id)
        output.append({
            "mention_id": participant.mention_id,
            "surface": mention.surface if mention is not None else None,
            "char_span": (
                [mention.start, mention.end] if mention is not None else None
            ),
            "grammatical_role": participant.grammatical_role,
            "mention_type": mention.mention_type if mention is not None else None,
        })
    return output

def _evaluate_clause_links(
    document: GumDocument,
    meaning_by_sentence: dict,
    document_clause_links: Sequence[object],
    document_evidence: Sequence[object] = (),
) -> dict:
    tp = fp = fn = 0
    gold_total = predicted_total = unalignable_predictions = 0
    gold_by_relation: Counter[str] = Counter()
    predicted_by_relation: Counter[str] = Counter()
    tp_by_relation: Counter[str] = Counter()
    fp_by_relation: Counter[str] = Counter()
    fn_by_relation: Counter[str] = Counter()
    error_pairs: Counter[str] = Counter()
    gold_connectors: Counter[str] = Counter()
    predicted_connectors: Counter[str] = Counter()
    missed_connectors: Counter[str] = Counter()
    false_positive_connectors: Counter[str] = Counter()
    ignored_gold: Counter[str] = Counter()
    gold_head_event_aligned = 0
    gold_child_event_aligned = 0
    gold_pair_event_aligned = 0
    gold_clause_edge_count = 0
    alignment_by_relation: dict[str, Counter[str]] = defaultdict(Counter)
    event_alignment_examples: list[dict] = []
    document_evidence_by_id = {
        item.evidence_id: item for item in document_evidence
    }
    error_examples: list[dict] = []
    missed_error_examples: list[dict] = []
    false_positive_error_examples: list[dict] = []
    for sentence in document.sentences:
        gold_edges = _gold_clause_edges(sentence)
        gold_tokens = {item.token_id: item for item in sentence.tokens}
        gold_spans = {
            (item.start, item.end): item.token_id for item in sentence.tokens
            if item.start >= 0 and item.end > item.start
        }
        eligible = set()
        gold_marker_by_edge: dict[tuple[int, int, str], str] = {}
        gold_subtype_by_edge: dict[tuple[int, int, str], str] = {}
        for edge in gold_edges:
            head = gold_tokens[edge.head_token]
            child = gold_tokens[edge.child_token]
            if head.start < 0 or child.start < 0:
                ignored_gold[edge.relation] += 1
                continue
            edge_key = (edge.head_token, edge.child_token, edge.relation)
            eligible.add(edge_key)
            marker_key = edge.marker or "<implicit>"
            gold_marker_by_edge[edge_key] = marker_key
            gold_subtype_by_edge[edge_key] = edge.subtype or "<base>"
            gold_connectors[f"{edge.relation}:{edge.subtype or '<base>'}:{marker_key}"] += 1
        gold_total += len(eligible)
        gold_by_relation.update(edge[2] for edge in eligible)

        meaning = meaning_by_sentence.get(sentence.sentence_id)
        if meaning is None:
            fn += len(eligible)
            continue
        event_spans = _map_event_tokens(
            meaning_by_sentence[sentence.sentence_id][0],
            meaning_by_sentence[sentence.sentence_id][1],
        )
        pred_event_tokens = {
            event_id: gold_spans.get(span)
            for event_id, span in event_spans.items()
        }
        sentence_meaning = meaning_by_sentence[sentence.sentence_id][0]
        mention_by_id = {
            item.mention_id: item for item in sentence_meaning.mentions
        }

        # Clause links already identify their matrix event. The source
        # mention on an ACL link documents the nominal antecedent; it must not
        # replace the event endpoint with a raw noun token. Gold ACL edges are
        # canonicalized from their nominal governor to the nearest verbal
        # event by _gold_clause_edges, so scoring must use the matching event
        # endpoint rather than the noun's surface span.
        aligned_event_token_ids = {
            token_id for token_id in pred_event_tokens.values()
            if token_id is not None
        }
        for edge in gold_edges:
            gold_clause_edge_count += 1
            head_present = edge.head_token in aligned_event_token_ids
            child_present = edge.child_token in aligned_event_token_ids
            gold_head_event_aligned += int(head_present)
            gold_child_event_aligned += int(child_present)
            gold_pair_event_aligned += int(head_present and child_present)
            alignment = alignment_by_relation[edge.relation]
            alignment["gold_edges"] += 1
            alignment["matrix_aligned"] += int(head_present)
            alignment["embedded_aligned"] += int(child_present)
            alignment["both_aligned"] += int(head_present and child_present)
            if len(event_alignment_examples) < 24 and not (head_present and child_present):
                head_token = gold_tokens[edge.head_token]
                child_token = gold_tokens[edge.child_token]
                event_alignment_examples.append({
                    "sentence_id": sentence.sentence_id,
                    "sentence": sentence.text,
                    "relation": edge.relation,
                    "head": head_token.form,
                    "child": child_token.form,
                    "head_event_detected": head_present,
                    "child_event_detected": child_present,
                    "gold_marker": edge.marker or "<implicit>",
                })
        predicted = set()
        predicted_marker_by_edge: dict[tuple[int, int, str], str] = {}
        predicted_link_by_edge: dict[tuple[int, int, str], object] = {}
        for link in document_clause_links:
            if (
                link.source_event_id not in pred_event_tokens
                or link.target_event_id not in pred_event_tokens
            ):
                continue
            head_id = pred_event_tokens.get(link.source_event_id)
            child_id = pred_event_tokens.get(link.target_event_id)
            relation = {
                "conditional_clause_candidate": "advcl",
                "causal_clause_candidate": "advcl",
                "concessive_clause_candidate": "advcl",
                "temporal_clause_candidate": "advcl",
                "complement_clause_candidate": "ccomp",
                "bare_complement_clause_candidate": "ccomp",
                "embedded_polar_question_candidate": "ccomp",
                "infinitival_complement_candidate": "xcomp",
                "adverbial_infinitive_candidate": "advcl",
                "adverbial_clause_candidate": "advcl",
                "adverbial_dependency_candidate": "advcl",
                "controlled_adverbial_participle_candidate": "advcl",
                "coordinate_clause_candidate": "conj",
                "relative_clause_candidate": "acl",
                "nominal_acl_candidate": "acl",
                "paratactic_clause_candidate": "parataxis",
                "paratactic_dependency_candidate": "parataxis",
                "clausal_subject_candidate": "csubj",
            }.get(link.relation)
            if head_id is None or child_id is None:
                unalignable_predictions += 1
                continue
            if relation is None:
                continue
            edge_key = (head_id, child_id, relation)
            predicted.add(edge_key)
            marker_key = link.marker or "<implicit>"
            predicted_marker_by_edge[edge_key] = marker_key
            predicted_link_by_edge[edge_key] = link
            predicted_connectors[f"{relation}:{marker_key}"] += 1
        predicted_total += len(predicted)
        predicted_by_relation.update(edge[2] for edge in predicted)
        matched = predicted.intersection(eligible)
        missed = eligible - predicted
        false_positives = predicted - eligible
        tp += len(matched)
        fp += len(false_positives)
        fn += len(missed)
        tp_by_relation.update(edge[2] for edge in matched)
        fp_by_relation.update(edge[2] for edge in false_positives)
        fn_by_relation.update(edge[2] for edge in missed)
        for item in predicted - eligible:
            error_pairs[f"pred:{item[2]}"] += 1
            marker_key = predicted_marker_by_edge.get(item, "<implicit>")
            false_positive_connectors[f"{item[2]}:{marker_key}"] += 1
            link = predicted_link_by_edge.get(item)
            head = gold_tokens.get(item[0])
            child = gold_tokens.get(item[1])
            if len(false_positive_error_examples) < 40 and head is not None and child is not None:
                sentence_meaning = meaning_by_sentence[sentence.sentence_id][0]
                event_by_id = {value.event_id: value for value in sentence_meaning.events}
                mention_by_id = {value.mention_id: value for value in sentence_meaning.mentions}
                predicate_by_id = {
                    value.predicate_id: value for value in sentence_meaning.predicates
                }
                evidence_by_id = document_evidence_by_id or {
                    value.evidence_id: value for value in sentence_meaning.evidence
                }

                def event_provenance(event_id: str | None) -> dict | None:
                    event = event_by_id.get(event_id) if event_id is not None else None
                    if event is None:
                        return None
                    predicate = predicate_by_id.get(event.predicate_id)
                    mention = (
                        mention_by_id.get(predicate.mention_id)
                        if predicate is not None and predicate.mention_id else None
                    )
                    return {
                        "event_id": event.event_id,
                        "predicate_id": event.predicate_id,
                        "predicate_lemma": predicate.lemma if predicate is not None else None,
                        "predicate_mention": mention.surface if mention is not None else None,
                        "predicate_span": (
                            [mention.start, mention.end] if mention is not None else None
                        ),
                    }

                target_event = event_by_id.get(link.target_event_id) if link is not None else None
                participants = []
                candidate_evidence = [
                    {
                        "kind": evidence_by_id[evidence_id].kind,
                        "value": evidence_by_id[evidence_id].value,
                        "source": evidence_by_id[evidence_id].source,
                        "source_ref": evidence_by_id[evidence_id].source_ref,
                        "span": [
                            evidence_by_id[evidence_id].start,
                            evidence_by_id[evidence_id].end,
                        ],
                    }
                    for evidence_id in (link.evidence_ids if link is not None else ())
                    if evidence_id in evidence_by_id
                ]
                if target_event is not None:
                    participants = [
                        {
                            "surface": mention_by_id[participant.mention_id].surface,
                            "grammatical_role": participant.grammatical_role,
                        }
                        for participant in target_event.participants
                        if participant.mention_id in mention_by_id
                    ]
                false_positive_error_examples.append({
                    "kind": "false_positive",
                    "sentence_id": sentence.sentence_id,
                    "sentence": sentence.text,
                    "predicted_relation": item[2],
                    "predicted_marker": marker_key,
                    "candidate_relation": link.relation if link is not None else "unknown",
                    "candidate_confidence": link.confidence if link is not None else None,
                    "source_event_provenance": event_provenance(
                        link.source_event_id if link is not None else None
                    ),
                    "target_event_provenance": event_provenance(
                        link.target_event_id if link is not None else None
                    ),
                    "candidate_evidence": candidate_evidence,
                    "matrix_event_token": head.form,
                    "embedded_event_token": child.form,
                    "embedded_token_head_form": (
                        gold_tokens[child.head].form if child.head in gold_tokens else "ROOT"
                    ),
                    "embedded_token_deprel": child.deprel,
                    "embedded_event_participants": participants,
                })
        for item in eligible - predicted:
            error_pairs[f"miss:{item[2]}"] += 1
            marker_key = gold_marker_by_edge.get(item, "<implicit>")
            subtype_key = gold_subtype_by_edge.get(item, "<base>")
            missed_connectors[f"{item[2]}:{subtype_key}:{marker_key}"] += 1
            head = gold_tokens.get(item[0])
            child = gold_tokens.get(item[1])
            if head is not None and child is not None:
                meaning = meaning_by_sentence[sentence.sentence_id][0]
                event_by_token = {
                    token_id: event_id
                    for event_id, token_id in pred_event_tokens.items()
                    if token_id is not None
                }
                event_by_id = {event.event_id: event for event in meaning.events}
                head_event_id = event_by_token.get(head.token_id)
                child_event_id = event_by_token.get(child.token_id)
                head_event = event_by_id.get(head_event_id)
                child_event = event_by_id.get(child_event_id)
                left_context = max(1, min(head.token_id, child.token_id) - 4)
                right_context = min(
                    max(gold_tokens, default=0),
                    max(head.token_id, child.token_id) + 4,
                )
                context_tokens = [
                    _token_diagnostic(gold_tokens[token_id], gold_tokens)
                    for token_id in sorted(gold_tokens)
                    if left_context <= token_id <= right_context
                ]
                missed_error_examples.append({
                    "kind": "missed_gold",
                    "sentence_id": sentence.sentence_id,
                    "sentence": sentence.text,
                    "gold_relation": item[2],
                    "gold_subtype": subtype_key,
                    "gold_marker": marker_key,
                    "matrix_event_token": head.form,
                    "embedded_event_token": child.form,
                    "matrix_event_token_diagnostic": _token_diagnostic(head, gold_tokens),
                    "embedded_event_token_diagnostic": _token_diagnostic(child, gold_tokens),
                    "matrix_event_token_span": [head.start, head.end],
                    "embedded_event_token_span": [child.start, child.end],
                    "matrix_nominal_head": _nominal_head_diagnostic(head, gold_tokens),
                    "embedded_nominal_head": _nominal_head_diagnostic(child, gold_tokens),
                    "matrix_event_id": head_event_id,
                    "embedded_event_id": child_event_id,
                    "matrix_event_detected": head_event is not None,
                    "embedded_event_detected": child_event is not None,
                    "matrix_event_participants": (
                        _event_participant_diagnostics(head_event, meaning)
                        if head_event is not None else []
                    ),
                    "embedded_event_participants": (
                        _event_participant_diagnostics(child_event, meaning)
                        if child_event is not None else []
                    ),
                    "local_token_context": context_tokens,
                })
    result = _metric(tp, fp, fn)
    relation_labels = sorted(
        set(gold_by_relation) | set(predicted_by_relation)
    )
    result["by_relation"] = {
        relation: _metric(
            tp_by_relation[relation],
            fp_by_relation[relation],
            fn_by_relation[relation],
        )
        for relation in relation_labels
    }
    result["event_alignment_by_relation"] = {
        relation: {
            **dict(counts),
            "both_aligned_coverage": round(
                counts["both_aligned"] / counts["gold_edges"], 4
            ) if counts["gold_edges"] else 0.0,
        }
        for relation, counts in sorted(alignment_by_relation.items())
    }
    result.update({
        "gold_event_to_event_clause_edges": gold_total,
        "predicted_clause_edges": predicted_total,
        "unalignable_predicted_edges": unalignable_predictions,
        "unsupported_or_unalignable_gold_edges_by_relation": dict(ignored_gold),
        "gold_clause_edge_count": gold_clause_edge_count,
        "gold_head_event_alignment_recall": round(
            gold_head_event_aligned / gold_clause_edge_count, 4
        ) if gold_clause_edge_count else 0.0,
        "gold_child_event_alignment_recall": round(
            gold_child_event_aligned / gold_clause_edge_count, 4
        ) if gold_clause_edge_count else 0.0,
        "gold_pair_event_alignment_coverage": round(
            gold_pair_event_aligned / gold_clause_edge_count, 4
        ) if gold_clause_edge_count else 0.0,
        "gold_event_alignment_error_examples": event_alignment_examples,
        "gold_edges_by_relation": dict(gold_by_relation),
        "predicted_edges_by_relation": dict(predicted_by_relation),
        "error_counts": dict(error_pairs.most_common(20)),
        "gold_connectors_by_relation_and_subtype": dict(sorted(gold_connectors.items())),
        "predicted_connectors_by_relation": dict(sorted(predicted_connectors.items())),
        "missed_connectors": dict(missed_connectors.most_common(40)),
        "false_positive_connectors": dict(false_positive_connectors.most_common(40)),
        "error_examples": false_positive_error_examples[:12] + missed_error_examples[:18],
        "false_positive_error_examples": false_positive_error_examples,
        "missed_error_examples": missed_error_examples,
        "scope": "event-headed UD ccomp/xcomp/advcl/conj/parataxis/csubj arcs only",
    })
    return result


def _evaluate_speech_acts(document: GumDocument, outer_frames: dict[str, object]) -> dict:
    confusion: Counter[tuple[str, str]] = Counter()
    eligible = correct = covered = 0
    skipped = Counter()
    for sentence in document.sentences:
        gold = {
            "decl": "statement",
            "q": "question",
            "wh": "question",
            "imp": "command",
        }.get(sentence.s_type.casefold())
        if gold is None:
            skipped[sentence.s_type.casefold()] += 1
            continue
        eligible += 1
        frame = outer_frames.get(sentence.sentence_id)
        predicted = frame.act_type if frame is not None else "unknown"
        if predicted != "unknown":
            covered += 1
        confusion[(gold, predicted)] += 1
        correct += int(gold == predicted)
    return {
        "eligible_sentences": eligible,
        "covered_sentences": covered,
        "coverage": round(covered / eligible, 4) if eligible else 0.0,
        "accuracy": round(correct / eligible, 4) if eligible else 0.0,
        "selective_accuracy": round(correct / covered, 4) if covered else 0.0,
        "correct": correct,
        "confusion": {
            gold: dict(Counter({pred: n for (g, pred), n in confusion.items() if g == gold}))
            for gold in ("statement", "question", "command")
        },
        "unscored_s_type_counts": dict(skipped),
    }


def _evaluate_quotes(
    document: GumDocument,
    meaning_by_sentence: dict,
    quote_frames_by_sentence: dict[str, Sequence[object]],
) -> dict:
    gold_open: set[tuple[str, int]] = set()
    gold_close: set[tuple[str, int]] = set()
    predicted_open: set[tuple[str, int]] = set()
    predicted_close: set[tuple[str, int]] = set()
    alignment_misses = 0
    token_by_span = {
        sentence.sentence_id: {
            (token.start, token.end): token
            for token in sentence.tokens if token.start >= 0 and token.end > token.start
        }
        for sentence in document.sentences
    }
    for sentence in document.sentences:
        for boundary in sentence.quote_boundaries:
            target = gold_open if boundary.kind == "open" else gold_close
            target.add((sentence.sentence_id, boundary.token_id))
        item = meaning_by_sentence.get(sentence.sentence_id)
        if item is None:
            continue
        meaning, predicted_tokens = item
        for frame in quote_frames_by_sentence.get(sentence.sentence_id, ()):
            if frame.scope != "quoted":
                continue
            open_token = next((
                token for token in predicted_tokens
                if token.start >= 0 and token.end == frame.start
                and token.surface in _QUOTE_CHARS
            ), None)
            close_token = next((
                token for token in predicted_tokens
                if token.start == frame.end and token.surface in _QUOTE_CHARS
            ), None)
            gold_open_ids = token_by_span[sentence.sentence_id]
            if open_token is not None:
                aligned = gold_open_ids.get((open_token.start, open_token.end))
                if aligned is not None:
                    predicted_open.add((sentence.sentence_id, aligned.token_id))
                else:
                    alignment_misses += 1
            if close_token is not None:
                aligned = gold_open_ids.get((close_token.start, close_token.end))
                if aligned is not None:
                    predicted_close.add((sentence.sentence_id, aligned.token_id))
                else:
                    alignment_misses += 1
    open_metric = _metric(
        len(gold_open & predicted_open),
        len(predicted_open - gold_open),
        len(gold_open - predicted_open),
    )
    close_metric = _metric(
        len(gold_close & predicted_close),
        len(predicted_close - gold_close),
        len(gold_close - predicted_close),
    )
    all_gold = gold_open | gold_close
    all_pred = predicted_open | predicted_close
    combined = _metric(
        len(all_gold & all_pred), len(all_pred - all_gold), len(all_gold - all_pred)
    )
    return {
        "open_boundaries": open_metric,
        "close_boundaries": close_metric,
        "combined_boundaries": combined,
        "gold_quote_spans_opened": len(gold_open),
        "gold_quote_spans_closed": len(gold_close),
        "unmatched_prediction_token_offsets": alignment_misses,
        "source": "GUM manually annotated XML=<quote> and XML=</quote> boundaries",
    }


def _build_document_records(document: GumDocument) -> tuple[SciERRecord, ...]:
    return _as_scier_records((document,))


def _run_document(
    document: GumDocument,
    analyzer: EnglishLinguisticTransfer,
    grounder: MultiSourceMentionGrounder,
    reasoner: CompactSymbolicReasoner,
) -> dict:
    records = _build_document_records(document)
    prepared = prepare_records(
        records,
        analyzer,
        grounder,
        exclude_current_document=True,
    )
    prepared_by_sentence = {item.record.sentence_id: item for item in prepared}
    discourse = reasoner.analyse_prepared_document(prepared)
    meaning_by_sentence = {
        meaning.utterance_id: meaning for meaning in discourse.utterances
    }
    # The adapter preserves input order; use the corresponding PreparedSentence
    # to attach the meaning graph and predicted parser token offsets to gold IDs.
    paired = {}
    for prepared_sentence, meaning in zip(prepared, discourse.utterances):
        paired[prepared_sentence.record.sentence_id] = (
            meaning, prepared_sentence.analysis.tokens
        )
    source_span_map = {}
    for sentence_id, (meaning, _tokens) in paired.items():
        for mention in meaning.mentions:
            source_span_map[(sentence_id, mention.start, mention.end)] = mention
    outer_frames = {
        frame.utterance_id: frame
        for frame in discourse.speech_acts if frame.scope == "outer"
    }
    speech_by_sentence = {
        meaning.utterance_id: meaning for meaning in discourse.utterances
    }
    utterance_to_sentence = {
        meaning.utterance_id: prepared_sentence.record.sentence_id
        for prepared_sentence, meaning in zip(prepared, discourse.utterances)
    }
    outer_by_sentence = {
        utterance_to_sentence[utterance_id]: frame
        for utterance_id, frame in outer_frames.items()
        if utterance_id in utterance_to_sentence
    }
    coref = _evaluate_coreference(
        document,
        prepared_by_sentence,
        {sid: value[0] for sid, value in paired.items()},
        discourse.coreference_candidates,
    )
    clauses = _evaluate_clause_links(
        document, paired, discourse.clause_links, discourse.evidence
    )
    speech = _evaluate_speech_acts(document, outer_by_sentence)
    quote_frames_by_sentence: dict[str, list] = defaultdict(list)
    for frame in discourse.speech_acts:
        sentence_id = utterance_to_sentence.get(frame.utterance_id)
        if sentence_id is not None and frame.scope == "quoted":
            quote_frames_by_sentence[sentence_id].append(frame)
    quotes = _evaluate_quotes(document, paired, quote_frames_by_sentence)
    aligned_gold = sum(
        1 for mention in document.mentions
        if (mention.sentence_id, mention.start_char, mention.end_char) in source_span_map
    )
    return {
        "document_id": document.document_id,
        "sentences": len(document.sentences),
        "gold_entity_mentions": len(document.mentions),
        "gold_mentions_aligned_to_wise": aligned_gold,
        "gold_mention_alignment_coverage": round(
            aligned_gold / len(document.mentions), 4
        ) if document.mentions else 0.0,
        "clauses": clauses,
        "coreference": coref,
        "speech_acts": speech,
        "quotes": quotes,
    }


def evaluate_split(
    split: str,
    *,
    cache_dir: Path,
    max_documents: int | None = None,
) -> dict:
    """Fit compact WISE transfer/mention-type models on train, score one split."""
    if split not in {"dev", "test"}:
        raise ValueError("evaluation split must be dev or test")
    train_raw = _download_split("train", cache_dir)
    eval_raw = _download_split(split, cache_dir)
    train_docs = parse_gum_conllu(train_raw)
    eval_docs = parse_gum_conllu(eval_raw)
    if max_documents is not None:
        eval_docs = eval_docs[:max_documents]
    train_records = _as_scier_records(train_docs)
    eval_records = _as_scier_records(eval_docs)
    if not train_records or not eval_records:
        raise ValueError("GUM split parser produced no sentence records")

    # Train only on the official GUM train partition. Dev is for rule/error
    # analysis; test remains an independent held-out partition.
    analyzer = EnglishLinguisticTransfer().fit(_records_to_conllu(train_docs))
    type_learner = DocumentAwareEntityTypeLearner(
        min_support_documents=2,
        min_confidence=0.48,
        min_margin=0.08,
    ).fit(train_records)
    grounder = MultiSourceMentionGrounder(type_learner)
    reasoner = CompactSymbolicReasoner()
    document_reports = [
        _run_document(document, analyzer, grounder, reasoner)
        for document in eval_docs
    ]

    def aggregate_metric(key_path: Sequence[str]) -> dict:
        sums = Counter()
        for report in document_reports:
            value = report
            for key in key_path:
                value = value[key]
            for name in ("true_positive", "false_positive", "false_negative"):
                sums[name] += int(value.get(name, 0))
        return _metric(sums["true_positive"], sums["false_positive"], sums["false_negative"])

    coref_counts = Counter()
    coref_error_examples: list[dict] = []
    coref_correct_examples: list[dict] = []
    act_counts = Counter()
    clause_counts = Counter()
    clause_gold_by_relation: Counter[str] = Counter()
    clause_predicted_by_relation: Counter[str] = Counter()
    clause_tp_by_relation: Counter[str] = Counter()
    clause_fp_by_relation: Counter[str] = Counter()
    clause_fn_by_relation: Counter[str] = Counter()
    clause_alignment_by_relation: dict[str, Counter[str]] = defaultdict(Counter)
    clause_error_counts: Counter[str] = Counter()
    clause_ignored_gold: Counter[str] = Counter()
    clause_gold_connectors: Counter[str] = Counter()
    clause_predicted_connectors: Counter[str] = Counter()
    clause_missed_connectors: Counter[str] = Counter()
    clause_false_positive_connectors: Counter[str] = Counter()
    clause_error_examples: list[dict] = []
    clause_missed_error_examples: list[dict] = []
    clause_false_positive_error_examples: list[dict] = []
    quote_counts = Counter()
    for report in document_reports:
        coref = report["coreference"]
        for example in coref.get("antecedent_error_examples", []):
            coref_error_examples.append({
                "document_id": report["document_id"],
                **example,
            })
        for example in coref.get("antecedent_correct_examples", []):
            coref_correct_examples.append({
                "document_id": report["document_id"],
                **example,
            })
        for name in ("gold_anaphoric_mentions", "scored_anaphoric_mentions",
                     "selected_mentions", "selected_correct", "selected_wrong",
                     "candidate_sources", "candidate_sources_with_valid_antecedent",
                     "candidate_top1_correct", "pronominal_gold_anaphoric_mentions",
                     "pronominal_scored_anaphoric_mentions", "pronominal_candidate_sources",
                     "pronominal_candidate_sources_with_valid_antecedent",
                     "pronominal_candidate_top1_correct", "pronominal_selected_mentions",
                     "pronominal_selected_correct", "pronominal_selected_wrong",
                     "nonpronominal_anaphoric_mentions", "first_second_person_anaphoric_mentions",
                     "ambiguous_sources", "abstentions_without_candidates",
                     "candidate_misses", "gold_cataphoric_mentions",
                     "gold_split_antecedent_mentions", "predicted_selected_links_all_sources"):
            coref_counts[name] += int(coref.get(name, 0))
        for name in ("eligible_sentences", "covered_sentences", "correct"):
            act_counts[name] += int(report["speech_acts"].get(name, 0))
        for name in ("true_positive", "false_positive", "false_negative",
                     "gold_event_to_event_clause_edges", "predicted_clause_edges",
                     "unalignable_predicted_edges"):
            clause_counts[name] += int(report["clauses"].get(name, 0))
        clause_gold_by_relation.update(report["clauses"].get("gold_edges_by_relation", {}))
        clause_predicted_by_relation.update(report["clauses"].get("predicted_edges_by_relation", {}))
        for relation, metrics in report["clauses"].get("by_relation", {}).items():
            clause_tp_by_relation[relation] += int(metrics.get("true_positive", 0))
            clause_fp_by_relation[relation] += int(metrics.get("false_positive", 0))
            clause_fn_by_relation[relation] += int(metrics.get("false_negative", 0))
        for relation, metrics in report["clauses"].get("event_alignment_by_relation", {}).items():
            clause_alignment_by_relation[relation].update({
                key: int(metrics.get(key, 0))
                for key in ("gold_edges", "matrix_aligned", "embedded_aligned", "both_aligned")
            })
        clause_error_counts.update(report["clauses"].get("error_counts", {}))
        clause_ignored_gold.update(
            report["clauses"].get("unsupported_or_unalignable_gold_edges_by_relation", {})
        )
        clause_gold_connectors.update(
            report["clauses"].get("gold_connectors_by_relation_and_subtype", {})
        )
        clause_predicted_connectors.update(
            report["clauses"].get("predicted_connectors_by_relation", {})
        )
        clause_missed_connectors.update(
            report["clauses"].get("missed_connectors", {})
        )
        clause_false_positive_connectors.update(
            report["clauses"].get("false_positive_connectors", {})
        )
        clause_error_examples.extend(
            {"document_id": report["document_id"], **example}
            for example in report["clauses"].get("error_examples", [])
        )
        clause_missed_error_examples.extend(
            {"document_id": report["document_id"], **example}
            for example in report["clauses"].get("missed_error_examples", [])
        )
        clause_false_positive_error_examples.extend(
            {"document_id": report["document_id"], **example}
            for example in report["clauses"].get("false_positive_error_examples", [])
        )
        for name in ("open_boundaries", "close_boundaries"):
            for metric_name in ("true_positive", "false_positive", "false_negative"):
                quote_counts[f"{name}.{metric_name}"] += int(
                    report["quotes"][name].get(metric_name, 0)
                )
    pronoun_aggregate: dict[str, Counter] = defaultdict(Counter)
    for report in document_reports:
        for pronoun, values in report["coreference"].get("by_pronoun", {}).items():
            counts = pronoun_aggregate[pronoun]
            for field in (
                "scored", "candidate_sources",
                "candidate_sources_with_valid_antecedent",
                "top1_correct", "selected", "selected_correct", "selected_wrong",
            ):
                counts[field] += int(values.get(field, 0))
    by_pronoun_summary = {}
    for pronoun, counts in sorted(pronoun_aggregate.items()):
        scored = counts["scored"]
        candidate_sources = counts["candidate_sources"]
        selected_count = counts["selected"]
        by_pronoun_summary[pronoun] = {
            **dict(counts),
            "candidate_source_coverage": round(
                candidate_sources / scored, 4
            ) if scored else 0.0,
            "candidate_recall": round(
                counts["candidate_sources_with_valid_antecedent"] / scored, 4
            ) if scored else 0.0,
            "candidate_top1_precision": round(
                counts["top1_correct"] / candidate_sources, 4
            ) if candidate_sources else 0.0,
            "candidate_top1_recall": round(
                counts["top1_correct"] / scored, 4
            ) if scored else 0.0,
            "selective_accuracy": round(
                counts["selected_correct"] / selected_count, 4
            ) if selected_count else 0.0,
            "selective_coverage": round(
                selected_count / scored, 4
            ) if scored else 0.0,
        }

    selected = coref_counts["selected_mentions"]
    coref_scored = coref_counts["scored_anaphoric_mentions"]
    correct = coref_counts["selected_correct"]
    coref_summary = {
        **_metric(correct, coref_counts["selected_wrong"],
                   max(0, coref_scored - correct)),
        "gold_anaphoric_mentions": coref_counts["gold_anaphoric_mentions"],
        "scored_anaphoric_mentions": coref_scored,
        "selected_mentions": selected,
        "selected_correct": correct,
        "selected_wrong": coref_counts["selected_wrong"],
        "selective_coverage": round(selected / coref_scored, 4) if coref_scored else 0.0,
        "selective_accuracy": round(correct / selected, 4) if selected else 0.0,
        "false_commit_rate": round(
            coref_counts["selected_wrong"] / selected, 4
        ) if selected else 0.0,
        "candidate_sources": coref_counts["candidate_sources"],
        "candidate_sources_with_valid_antecedent": coref_counts["candidate_sources_with_valid_antecedent"],
        "candidate_source_coverage": round(
            coref_counts["candidate_sources"] / coref_scored, 4
        ) if coref_scored else 0.0,
        "candidate_recall": round(
            coref_counts["candidate_sources_with_valid_antecedent"] / coref_scored, 4
        ) if coref_scored else 0.0,
        "candidate_top1_correct": coref_counts["candidate_top1_correct"],
        "candidate_top1_precision": round(
            coref_counts["candidate_top1_correct"] / coref_counts["candidate_sources"], 4
        ) if coref_counts["candidate_sources"] else 0.0,
        "candidate_top1_recall": round(
            coref_counts["candidate_top1_correct"] / coref_scored, 4
        ) if coref_scored else 0.0,
        "pronominal_gold_anaphoric_mentions": coref_counts["pronominal_gold_anaphoric_mentions"],
        "pronominal_scored_anaphoric_mentions": coref_counts["pronominal_scored_anaphoric_mentions"],
        "pronominal_candidate_sources": coref_counts["pronominal_candidate_sources"],
        "pronominal_candidate_source_coverage": round(
            coref_counts["pronominal_candidate_sources"] / coref_counts["pronominal_scored_anaphoric_mentions"], 4
        ) if coref_counts["pronominal_scored_anaphoric_mentions"] else 0.0,
        "pronominal_candidate_sources_with_valid_antecedent": coref_counts["pronominal_candidate_sources_with_valid_antecedent"],
        "pronominal_candidate_recall": round(
            coref_counts["pronominal_candidate_sources_with_valid_antecedent"] / coref_counts["pronominal_scored_anaphoric_mentions"], 4
        ) if coref_counts["pronominal_scored_anaphoric_mentions"] else 0.0,
        "pronominal_candidate_top1_correct": coref_counts["pronominal_candidate_top1_correct"],
        "pronominal_candidate_top1_precision": round(
            coref_counts["pronominal_candidate_top1_correct"] / coref_counts["pronominal_candidate_sources"], 4
        ) if coref_counts["pronominal_candidate_sources"] else 0.0,
        "pronominal_candidate_top1_recall": round(
            coref_counts["pronominal_candidate_top1_correct"] / coref_counts["pronominal_scored_anaphoric_mentions"], 4
        ) if coref_counts["pronominal_scored_anaphoric_mentions"] else 0.0,
        "pronominal_selected_mentions": coref_counts["pronominal_selected_mentions"],
        "pronominal_selected_correct": coref_counts["pronominal_selected_correct"],
        "pronominal_selected_wrong": coref_counts["pronominal_selected_wrong"],
        "pronominal_selective_coverage": round(
            coref_counts["pronominal_selected_mentions"] / coref_counts["pronominal_scored_anaphoric_mentions"], 4
        ) if coref_counts["pronominal_scored_anaphoric_mentions"] else 0.0,
        "pronominal_selective_accuracy": round(
            coref_counts["pronominal_selected_correct"] / coref_counts["pronominal_selected_mentions"], 4
        ) if coref_counts["pronominal_selected_mentions"] else 0.0,
        "nonpronominal_anaphoric_mentions": coref_counts["nonpronominal_anaphoric_mentions"],
        "first_second_person_anaphoric_mentions": coref_counts["first_second_person_anaphoric_mentions"],
        "by_pronoun": by_pronoun_summary,
        "antecedent_error_examples": coref_error_examples[:20],
        "antecedent_correct_examples": coref_correct_examples[:12],
        "ambiguous_sources": coref_counts["ambiguous_sources"],
        "abstentions_without_candidates": coref_counts["abstentions_without_candidates"],
        "candidate_misses": coref_counts["candidate_misses"],
        "gold_cataphoric_mentions": coref_counts["gold_cataphoric_mentions"],
        "gold_split_antecedent_mentions": coref_counts["gold_split_antecedent_mentions"],
        "predicted_selected_links_all_sources": coref_counts["predicted_selected_links_all_sources"],
        "oracle_mention_spans": True,
        "entity_types": "train-fitted WISE predictions",
    }
    clauses_summary = _metric(
        clause_counts["true_positive"],
        clause_counts["false_positive"],
        clause_counts["false_negative"],
    )
    clause_relations = sorted(
        set(clause_gold_by_relation) | set(clause_predicted_by_relation)
    )
    clauses_summary.update({
        "by_relation": {
            relation: _metric(
                clause_tp_by_relation[relation],
                clause_fp_by_relation[relation],
                clause_fn_by_relation[relation],
            )
            for relation in clause_relations
        },
        "event_alignment_by_relation": {
            relation: {
                **dict(counts),
                "both_aligned_coverage": round(
                    counts["both_aligned"] / counts["gold_edges"], 4
                ) if counts["gold_edges"] else 0.0,
            }
            for relation, counts in sorted(clause_alignment_by_relation.items())
        },
        "gold_event_to_event_clause_edges": clause_counts["gold_event_to_event_clause_edges"],
        "predicted_clause_edges": clause_counts["predicted_clause_edges"],
        "unalignable_predicted_edges": clause_counts["unalignable_predicted_edges"],
        "gold_edges_by_relation": dict(sorted(clause_gold_by_relation.items())),
        "predicted_edges_by_relation": dict(sorted(clause_predicted_by_relation.items())),
        "error_counts": dict(clause_error_counts.most_common(30)),
        "unsupported_or_unalignable_gold_edges_by_relation": dict(sorted(clause_ignored_gold.items())),
        "gold_connectors_by_relation": dict(sorted(clause_gold_connectors.items())),
        "predicted_connectors_by_relation": dict(sorted(clause_predicted_connectors.items())),
        "missed_connectors": dict(clause_missed_connectors.most_common(40)),
        "false_positive_connectors": dict(clause_false_positive_connectors.most_common(40)),
        "error_examples": clause_error_examples[:30],
        "missed_error_examples": clause_missed_error_examples,
        "false_positive_error_examples": clause_false_positive_error_examples[:50],
        "scope": "event-headed clause arcs; gold acl:relcl and non-event-headed clauses are reported separately per document",
    })
    acts_eligible = act_counts["eligible_sentences"]
    speech_summary = {
        "eligible_sentences": acts_eligible,
        "covered_sentences": act_counts["covered_sentences"],
        "correct": act_counts["correct"],
        "coverage": round(act_counts["covered_sentences"] / acts_eligible, 4) if acts_eligible else 0.0,
        "accuracy": round(act_counts["correct"] / acts_eligible, 4) if acts_eligible else 0.0,
        "selective_accuracy": round(
            act_counts["correct"] / act_counts["covered_sentences"], 4
        ) if act_counts["covered_sentences"] else 0.0,
    }
    open_summary = _metric(
        quote_counts["open_boundaries.true_positive"],
        quote_counts["open_boundaries.false_positive"],
        quote_counts["open_boundaries.false_negative"],
    )
    close_summary = _metric(
        quote_counts["close_boundaries.true_positive"],
        quote_counts["close_boundaries.false_positive"],
        quote_counts["close_boundaries.false_negative"],
    )
    return {
        "schema": "WISE.DiscourseBenchmark.v1",
        "split": split,
        "corpus": "Georgetown University Multilayer Corpus (GUM), UD CoNLL-U",
        "corpus_revision": GUM_UD_REVISION,
        "license": GUM_LICENSE,
        "non_commercial_only": True,
        "documents": len(eval_docs),
        "sentences": sum(len(item.sentences) for item in eval_docs),
        "training_documents": len(train_docs),
        "training_sentences": sum(len(item.sentences) for item in train_docs),
        "pipeline": {
            "parser": "WISE EnglishLinguisticTransfer fitted on GUM train only",
            "entity_type_learner": "WISE DocumentAwareEntityTypeLearner fitted on GUM train only",
            "mention_spans": "oracle GUM entity spans; reported as a conditional coreference evaluation",
            "coreference": "WISE CompactSymbolicReasoner document composer",
            "neural_models": False,
        },
        "clauses": clauses_summary,
        "coreference": coref_summary,
        "speech_acts": speech_summary,
        "quotation_open_boundaries": open_summary,
        "quotation_close_boundaries": close_summary,
        "annotation_diagnostics": {
            "documents_with_unclosed_quotes": sum(item.open_quote_count > 0 for item in eval_docs),
            "unclosed_entity_markers": sum(item.unclosed_entity_count for item in eval_docs),
            "quote_open_markers": sum(
                boundary.kind == "open" for doc in eval_docs
                for sentence in doc.sentences for boundary in sentence.quote_boundaries
            ),
            "quote_close_markers": sum(
                boundary.kind == "close" for doc in eval_docs
                for sentence in doc.sentences for boundary in sentence.quote_boundaries
            ),
            "mentions": sum(len(item.mentions) for item in eval_docs),
        },
        "top_document_errors": sorted(
            [
                {
                    "document_id": item["document_id"],
                    "clause_f1": item["clauses"]["f1"],
                    "coref_selective_accuracy": item["coreference"]["selective_accuracy"],
                    "coref_coverage": item["coreference"]["selective_coverage"],
                    "speech_accuracy": item["speech_acts"]["accuracy"],
                    "quote_open_f1": item["quotes"]["open_boundaries"]["f1"],
                    "quote_close_f1": item["quotes"]["close_boundaries"]["f1"],
                }
                for item in document_reports
            ],
            key=lambda row: (
                row["clause_f1"],
                row["coref_selective_accuracy"],
                row["quote_open_f1"],
                row["document_id"],
            ),
        )[:12],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path.home() / ".cache" / "wise-discourse-benchmark",
    )
    parser.add_argument("--max-documents", type=int, default=None)
    args = parser.parse_args(argv)
    report = evaluate_split(
        args.split,
        cache_dir=args.cache_dir,
        max_documents=args.max_documents,
    )
    print("WISE_DISCOURSE_BENCHMARK_REPORT_BEGIN")
    print(json.dumps(report, indent=2, sort_keys=True))
    print("WISE_DISCOURSE_BENCHMARK_REPORT_END")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
