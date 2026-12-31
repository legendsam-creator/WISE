"""Import explicit GUM human-annotated test links for WISE document evaluation.

Only source genres with an explicit CC-BY statement on the GUM license page
are included. Text and annotation rows are consumed transiently; reports contain
aggregate metrics only.
"""
from __future__ import annotations

import argparse
import json
import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

from benchmarks.document_meaning_eval_v1 import _read_test_jsonl, evaluate
from wise_n.linguistic_transfer_v17 import EnglishLinguisticTransfer

SCHEMA = "WISE.GUMDocumentEval.v2"
LICENSES_BY_GENRE = {
    "academic": "CC-BY (source license; per-document attribution required)",
    "bio": "CC-BY (Wikipedia source license; per-document attribution required)",
    "interview": "CC-BY (Wikimedia source license; per-document attribution required)",
    "news": "CC-BY (Wikimedia source license; per-document attribution required)",
    "voyage": "CC-BY (Wikimedia source license; per-document attribution required)",
}
ALLOWED_GENRES = set(LICENSES_BY_GENRE)
ENTITY_ID_RE = re.compile(r"\[(\d+)\]")
TARGET_RE = re.compile(r"(\d+-\d+)\[(\d+)_(\d+)\]")
PRONOUNS = {
    "he", "him", "his", "she", "her", "hers", "it", "its",
    "they", "them", "their", "theirs", "this", "that", "these", "those",
    "who", "whom", "which",
}


def read_test_split(path: Path) -> tuple[str, ...]:
    section = None
    documents = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            section = line[3:].strip().casefold()
        elif section == "test" and line.strip().startswith("* "):
            documents.append(line.strip()[2:])
    if not documents or len(documents) != len(set(documents)):
        raise ValueError("GUM split file has no test documents or duplicate IDs")
    return tuple(documents)


def _read_webanno(path: Path) -> list[dict]:
    blocks = []
    current_text = None
    current_rows = []

    def flush():
        nonlocal current_text, current_rows
        if current_text is not None:
            if not current_text:
                raise ValueError(f"empty GUM sentence in {path}")
            if not current_rows:
                raise ValueError(f"GUM sentence has no token rows in {path}")
            blocks.append({"text": current_text, "rows": current_rows})
        current_text, current_rows = None, []

    for raw in path.read_text(encoding="utf-8").splitlines():
        if raw.startswith("#Text="):
            flush()
            current_text = raw[len("#Text="):]
            continue
        if not raw or raw.startswith("#"):
            continue
        fields = raw.split("\t")
        if len(fields) < 9:
            continue
        if not re.fullmatch(r"\d+-\d+", fields[1]):
            continue
        start_text, end_text = fields[1].split("-", 1)
        start, end = int(start_text), int(end_text)
        if end < start:
            raise ValueError(f"reversed GUM token span in {path}")
        current_rows.append({
            "token_id": fields[0],
            "start": start,
            "end": end,
            "token": fields[2],
            "entity": fields[3],
            "identity": fields[6],
            "coref_types": fields[7],
            "coref_targets": fields[8],
        })
    flush()
    return blocks


def _read_tei_sentence_structure(path: Path) -> list[tuple[str, int]]:
    root = ET.parse(path).getroot()
    output: list[tuple[str, int]] = []
    next_paragraph = 0

    def walk(node, paragraph_id=None):
        nonlocal next_paragraph
        tag = node.tag.rsplit("}", 1)[-1]
        if tag in {"p", "head"}:
            paragraph_id = next_paragraph
            next_paragraph += 1
        if tag == "s":
            output.append((
                node.get("type", "unknown").casefold(),
                paragraph_id if paragraph_id is not None else next_paragraph,
            ))
            return
        for child in node:
            walk(child, paragraph_id)

    walk(root)
    return output


def _speech_act(label: str) -> str:
    return {
        "decl": "assertion",
        "inter": "question",
        "imper": "command",
        "excl": "exclamation",
    }.get(label, "unknown")


def _mention_records(blocks: list[dict]) -> tuple[dict[str, dict], dict[str, set[str]]]:
    mention_tokens: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
    token_mentions: dict[str, set[str]] = defaultdict(set)
    sentence_bases = []
    for utterance_index, block in enumerate(blocks):
        base = min(row["start"] for row in block["rows"])
        sentence_bases.append(base)
        for row in block["rows"]:
            mention_ids = ENTITY_ID_RE.findall(row["entity"])
            for mention_id in mention_ids:
                mention_tokens[mention_id].append((
                    utterance_index, row["start"] - base, row["end"] - base
                ))
                token_mentions[row["token_id"]].add(mention_id)

    mentions = {}
    for mention_id, spans in mention_tokens.items():
        utterance_ids = {item[0] for item in spans}
        if len(utterance_ids) != 1:
            raise ValueError(f"GUM mention {mention_id} crosses sentence boundaries")
        utterance_index = next(iter(utterance_ids))
        mentions[mention_id] = {
            "utterance_index": utterance_index,
            "span": (min(item[1] for item in spans), max(item[2] for item in spans)),
        }
    return mentions, token_mentions


def _gold_links(blocks: list[dict], mentions: dict[str, dict],
                token_mentions: dict[str, set[str]]) -> tuple[dict, dict]:
    coreference: dict[str, set[str]] = defaultdict(set)
    bridging: dict[str, set[str]] = defaultdict(set)
    for block in blocks:
        for row in block["rows"]:
            relation_types = row["coref_types"].split("|")
            targets = row["coref_targets"].split("|")
            if relation_types == ["_"] and targets == ["_"]:
                continue
            if len(relation_types) != len(targets):
                raise ValueError("GUM relation types and target references are misaligned")
            for relation_type, target_ref in zip(relation_types, targets):
                if relation_type == "_":
                    if target_ref != "_":
                        raise ValueError("GUM target exists without a relation type")
                    continue
                match = TARGET_RE.fullmatch(target_ref)
                if match is None:
                    raise ValueError(f"invalid GUM target reference: {target_ref}")
                target_token, target_id, source_id = match.groups()
                if source_id not in ENTITY_ID_RE.findall(row["entity"]):
                    raise ValueError("GUM coreference source ID does not match its token row")
                if target_id not in token_mentions.get(target_token, set()):
                    raise ValueError("GUM target reference does not match its target token")
                if source_id not in mentions or target_id not in mentions:
                    raise ValueError("GUM relation references an unknown mention ID")
                if relation_type == "coref":
                    coreference[source_id].add(target_id)
                elif relation_type.startswith("bridge:") or relation_type == "split":
                    bridging[source_id].add(target_id)
    return coreference, bridging


def document_record(gum_root: Path, document_id: str) -> dict:
    genre = document_id.split("_", 2)[1] if "_" in document_id else ""
    if genre not in ALLOWED_GENRES:
        raise ValueError(f"GUM genre is not in the license allowlist: {document_id}")
    tsv_path = gum_root / "_build" / "src" / "tsv" / f"{document_id}.tsv"
    tei_path = gum_root / "_build" / "src" / "xml" / f"{document_id}.xml"
    if not tsv_path.is_file() or not tei_path.is_file():
        raise FileNotFoundError(f"missing GUM annotation/text pair for {document_id}")
    blocks = _read_webanno(tsv_path)
    structure = _read_tei_sentence_structure(tei_path)
    if len(blocks) != len(structure):
        raise ValueError(
            f"GUM sentence alignment mismatch for {document_id}: "
            f"{len(blocks)} WebAnno blocks vs {len(structure)} TEI sentences"
        )

    mentions, token_mentions = _mention_records(blocks)
    coreference, bridging = _gold_links(blocks, mentions, token_mentions)
    utterances = []
    paragraph_ids = []
    for block, (sentence_type, paragraph_id) in zip(blocks, structure):
        utterance = {"text": block["text"], "gold_coreference": []}
        act = _speech_act(sentence_type)
        if act != "unknown":
            utterance["speech_act"] = act
        utterances.append(utterance)
        paragraph_ids.append(paragraph_id)

    for source_id, target_ids in coreference.items():
        source = mentions[source_id]
        utterances[source["utterance_index"]]["gold_coreference"].append({
            "source": list(source["span"]),
            "antecedents": [
                {
                    "utterance_index": mentions[target_id]["utterance_index"],
                    "span": list(mentions[target_id]["span"]),
                }
                for target_id in sorted(target_ids)
            ],
        })

    for utterance in utterances:
        utterance["gold_coreference"].sort(key=lambda item: tuple(item["source"]))

    paragraph_breaks = [
        index for index in range(1, len(paragraph_ids))
        if paragraph_ids[index] != paragraph_ids[index - 1]
    ]
    return {
        "document_id": document_id,
        "split": "test",
        "source": "GUM v12.2.0 WebAnno TSV3 and TEI annotations",
        "annotator_id": "GUM-collective-human-annotators",
        "paragraph_breaks": paragraph_breaks,
        "gold_bridging_edges": sum(len(targets) for targets in bridging.values()),
        "utterances": utterances,
    }


def build_test_records(gum_root: Path) -> tuple[dict, ...]:
    test_documents = read_test_split(gum_root / "splits.md")
    selected = [
        document_id for document_id in test_documents
        if document_id.split("_", 2)[1] in ALLOWED_GENRES
    ]
    if not selected:
        raise ValueError("no license-compatible GUM test documents were selected")
    return tuple(document_record(gum_root, document_id) for document_id in selected)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gum-root", type=Path, required=True)
    parser.add_argument("--compact-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--temporary-jsonl", type=Path, required=True)
    args = parser.parse_args()

    records = build_test_records(args.gum_root)
    args.temporary_jsonl.parent.mkdir(parents=True, exist_ok=True)
    args.temporary_jsonl.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )
    checked_records = _read_test_jsonl(args.temporary_jsonl)
    model_payload = json.loads(args.compact_model.read_text(encoding="utf-8"))
    analyzer = EnglishLinguisticTransfer.from_compact_dict(model_payload)
    report = evaluate(checked_records, analyzer)
    genre_reports = {}
    for genre in sorted({item["document_id"].split("_", 2)[1] for item in records}):
        genre_records = tuple(
            item for item in checked_records
            if item["document_id"].split("_", 2)[1] == genre
        )
        genre_report = evaluate(genre_records, analyzer)
        genre_reports[genre] = {
            "documents": genre_report["documents"],
            "coreference": genre_report["coreference"],
            "pronominal_coreference": genre_report["pronominal_coreference"],
            "coreference_error_categories": genre_report["coreference_error_categories"],
            "ambiguity": genre_report["ambiguity"],
            "abstention": genre_report["abstention"],
            "speech_act": genre_report["speech_act"],
        }
    report["genre_generalisation"] = genre_reports
    report["dataset"] = {
        "name": "Georgetown University Multilayer Corpus",
        "version": "12.2.0",
        "split": "test",
        "documents": len(records),
        "license_compatible_genres_only": True,
        "genres": sorted({item["document_id"].split("_", 2)[1] for item in records}),
        "source_licenses": LICENSES_BY_GENRE,
        "training_overlap": False,
        "training_source": "UD English Web Treebank train partition only",
        "raw_text_exported": False,
        "coreference_gold": "explicit WebAnno relation targets; no nearest-mention reconstruction",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                           encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
