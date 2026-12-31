"""Convert the pinned GUM human-annotated test partition to WISE eval JSONL.

Only clearly attributed, commercially compatible source genres are included.
The corpus text is read transiently and is never included in the aggregate report.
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

SCHEMA = "WISE.GUMDocumentEval.v1"
LICENSES_BY_GENRE = {
    "academic": "CC-BY-4.0",
    "bio": "CC-BY-SA-3.0",
    "court": "CC-BY-4.0",
    "interview": "CC-BY-2.5",
    "news": "CC-BY-2.5",
    "voyage": "CC-BY-SA-3.0",
}
ALLOWED_GENRES = set(LICENSES_BY_GENRE)
PRONOUNS = {
    "he", "him", "his", "she", "her", "hers", "it", "its",
    "they", "them", "their", "theirs", "this", "that", "these", "those",
    "who", "whom", "which",
}
IDENTITY_RE = re.compile(r"([^|\[\]]+)\[(\d+)\]")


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
        match = re.fullmatch(r"(\d+)-(\d+)", fields[1])
        if not match:
            continue
        start, end = int(match.group(1)), int(match.group(2))
        if end < start:
            raise ValueError(f"reversed GUM token span in {path}")
        current_rows.append({
            "token_id": fields[0],
            "start": start,
            "end": end,
            "token": fields[2],
            "identity": fields[6],
            "coref_relation": fields[7],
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
            output.append((node.get("type", "unknown").casefold(), 
                           paragraph_id if paragraph_id is not None else next_paragraph))
            return
        for child in node:
            walk(child, paragraph_id)

    walk(root)
    return output


def _identity_groups(block: dict, utterance_index: int, path: Path) -> list[dict]:
    text = block["text"]
    rows = block["rows"]
    base = min(row["start"] for row in rows)
    groups: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
    for row in rows:
        start, end = row["start"] - base, row["end"] - base
        if not (0 <= start <= end <= len(text)):
            raise ValueError(f"GUM offsets do not fit sentence text in {path}")
        for cluster, mention_number in IDENTITY_RE.findall(row["identity"]):
            if cluster != "_":
                groups[(cluster, mention_number)].append((start, end))

    mentions = []
    for (cluster, mention_number), spans in groups.items():
        start = min(span[0] for span in spans)
        end = max(span[1] for span in spans)
        surface = text[start:end]
        if not surface:
            continue
        mentions.append({
            "cluster": cluster,
            "mention_id": f"{cluster}:{mention_number}",
            "utterance_index": utterance_index,
            "span": (start, end),
            "surface": surface,
        })
    return sorted(mentions, key=lambda item: (item["span"][0], item["span"][1], item["mention_id"]))


def _speech_act(label: str) -> str:
    return {
        "decl": "assertion",
        "inter": "question",
        "imper": "command",
        "excl": "exclamation",
    }.get(label, "unknown")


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

    all_mentions = []
    utterances = []
    paragraph_ids = []
    for index, (block, (sentence_type, paragraph_id)) in enumerate(zip(blocks, structure)):
        mentions = _identity_groups(block, index, tsv_path)
        all_mentions.extend(mentions)
        utterance = {
            "text": block["text"],
            "gold_coreference": [],
        }
        act = _speech_act(sentence_type)
        if act != "unknown":
            utterance["speech_act"] = act
        utterances.append(utterance)
        paragraph_ids.append(paragraph_id)

    cluster_mentions: dict[str, list[dict]] = defaultdict(list)
    for mention in all_mentions:
        cluster_mentions[mention["cluster"]].append(mention)

    gold_by_source: dict[tuple[int, int, int], set[tuple[int, int, int]]] = defaultdict(set)
    for mention in all_mentions:
        surface = mention["surface"].strip().casefold()
        if surface not in PRONOUNS:
            continue
        source_index = mention["utterance_index"]
        source_start, source_end = mention["span"]
        source_key = (source_index, source_start, source_end)
        earlier_mentions = [
            antecedent for antecedent in cluster_mentions[mention["cluster"]]
            if (antecedent["utterance_index"], *antecedent["span"]) < source_key
        ]
        if earlier_mentions:
            # Any earlier cluster mention is a valid antecedent in principle,
            # but direct-link evaluation uses the nearest prior mention so the
            # gold set does not grow without bound for long entity chains.
            antecedent = max(
                earlier_mentions,
                key=lambda item: (item["utterance_index"], item["span"][0], item["span"][1]),
            )
            target_index = antecedent["utterance_index"]
            target_start, target_end = antecedent["span"]
            gold_by_source[source_key].add((target_index, target_start, target_end))

    for (source_index, source_start, source_end), antecedents in sorted(gold_by_source.items()):
        if not antecedents:
            continue
        utterances[source_index]["gold_coreference"].append({
            "source": [source_start, source_end],
            "antecedents": [
                {"utterance_index": target_index, "span": [target_start, target_end]}
                for target_index, target_start, target_end in sorted(antecedents)
            ],
        })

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
        "raw_text_exported": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                           encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
