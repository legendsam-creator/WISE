"""Inspect MASC Word Sense GrAF and agreement-file schemas without exporting sentences.

The report contains document metadata, XML element/feature structure, and
round/agreement table shape summaries. It never copies primary sentence text
or unredacted agreement rows into the report.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import PurePosixPath
from xml.etree import ElementTree as ET


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1].split(":")[-1]


def _decode_document(raw: bytes) -> str:
    # Documentation files are ASCII/UTF-8 in the release. A strict fallback
    # to latin-1 is reversible and used only to inspect README metadata.
    for encoding in ("utf-8-sig", "utf-16", "cp1252", "iso-8859-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise UnicodeError("unable to decode release documentation")


def _safe_value_class(value: str) -> str:
    value = value.strip()
    if not value:
        return "empty"
    if re.fullmatch(r"[A-Za-z]\d{1,3}", value):
        return "annotator_like_id"
    if re.fullmatch(r"(?:[nvars]\.)?\d{1,3}(?:-\d+)?", value):
        return "sense_number_like"
    if re.fullmatch(r"(?:oewn|ewn|wn|wordnet)[-:_][A-Za-z0-9._:-]+", value, re.I):
        return "wordnet_key_like"
    if re.fullmatch(r"\d+(?:\.\d+)?", value):
        return "numeric"
    if re.fullmatch(r"[A-Za-z0-9_.:-]{1,48}", value):
        return "compact_code"
    return "free_text_redacted"


def _xml_summary(name: str, raw: bytes) -> dict:
    digest = hashlib.sha256(raw).hexdigest()
    root = ET.fromstring(raw)
    tag_counts: Counter[str] = Counter()
    attribute_names: Counter[str] = Counter()
    feature_names: Counter[str] = Counter()
    feature_value_classes: dict[str, Counter[str]] = defaultdict(Counter)
    feature_child_tags: dict[str, Counter[str]] = defaultdict(Counter)
    root_attributes = {
        _local_name(key): _safe_value_class(str(value))
        for key, value in root.attrib.items()
    }
    node_count = edge_count = region_count = annotation_count = 0
    element_count = 0
    for element in root.iter():
        element_count += 1
        tag = _local_name(element.tag)
        tag_counts[tag] += 1
        if tag.casefold() == "node":
            node_count += 1
        elif tag.casefold() == "edge":
            edge_count += 1
        elif tag.casefold() == "region":
            region_count += 1
        elif tag.casefold() in {"annotation", "ann"}:
            annotation_count += 1
        for key in element.attrib:
            attribute_names[_local_name(key)] += 1
        if tag.casefold() in {"f", "feature"}:
            feature_name = element.attrib.get("name") or element.attrib.get("key") or "<unnamed>"
            feature_names[feature_name] += 1
            for attribute_name, attribute_value in element.attrib.items():
                if attribute_name.rsplit("}", 1)[-1].casefold() in {"value", "val", "v"}:
                    value_class = (
                        "annotator_like_id" if feature_name.casefold() == "annotator"
                        else _safe_value_class(str(attribute_value))
                    )
                    feature_value_classes[feature_name][value_class] += 1
            for child in list(element):
                child_name = _local_name(child.tag)
                feature_child_tags[feature_name][child_name] += 1
                if child.text and child.text.strip():
                    feature_value_classes[feature_name][_safe_value_class(child.text)] += 1
            if not list(element) and element.text and element.text.strip():
                feature_value_classes[feature_name][_safe_value_class(element.text)] += 1

    return {
        "path": name,
        "sha256": digest,
        "size_bytes": len(raw),
        "root_element": _local_name(root.tag),
        "root_attribute_names": sorted(root_attributes),
        "root_attribute_value_classes": root_attributes,
        "element_count": element_count,
        "tag_counts": dict(sorted(tag_counts.items())),
        "attribute_name_counts": dict(sorted(attribute_names.items())),
        "node_count": node_count,
        "edge_count": edge_count,
        "region_count": region_count,
        "annotation_element_count": annotation_count,
        "feature_name_counts": dict(sorted(feature_names.items())),
        "feature_child_tags": {
            key: dict(sorted(value.items()))
            for key, value in sorted(feature_child_tags.items())
        },
        "feature_value_classes": {
            key: dict(sorted(value.items()))
            for key, value in sorted(feature_value_classes.items())
        },
    }


def _line_shape(line: str) -> dict:
    value = line.rstrip("\r\n")
    if not value.strip():
        return {"kind": "blank"}
    tabs = value.count("\t")
    pipes = value.count("|")
    commas = value.count(",")
    fields = value.split("\t") if tabs else value.split("|") if pipes else value.split()
    return {
        "kind": "row",
        "field_count": len(fields),
        "tab_delimiters": tabs,
        "pipe_delimiters": pipes,
        "comma_delimiters": commas,
        "field_classes": [_safe_value_class(field) for field in fields[:32]],
        "truncated_field_classes": len(fields) > 32,
    }


def _agreement_file_summary(name: str, raw: bytes) -> dict:
    text = _decode_document(raw)
    lines = text.splitlines()
    shapes = [_line_shape(line) for line in lines]
    row_widths = Counter(
        shape["field_count"] for shape in shapes if shape.get("kind") == "row"
    )
    classes: Counter[str] = Counter()
    for shape in shapes:
        classes.update(shape.get("field_classes", []))
    return {
        "path": name,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "size_bytes": len(raw),
        "line_count": len(lines),
        "nonempty_line_count": sum(bool(line.strip()) for line in lines),
        "row_width_counts": {str(k): v for k, v in sorted(row_widths.items())},
        "field_class_counts": dict(sorted(classes.items())),
        "sample_row_shapes": [shape for shape in shapes if shape.get("kind") == "row"][:4],
    }


def _documentation_excerpt(name: str, raw: bytes) -> dict:
    text = _decode_document(raw)
    lines = text.splitlines()
    pattern = re.compile(
        r"annotat|agreement|alpha|masi|sense|tagger|round|format|column|field|"
        r"no sense|wrong part|context|glob|annotator|adjudic",
        re.I,
    )
    selected = []
    for index, line in enumerate(lines):
        if pattern.search(line):
            # Documentation excerpts only; all corpus sentence-bearing paths
            # are excluded by the caller.
            selected.append({"line": index + 1, "text": line.strip()[:500]})
    return {
        "path": name,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "line_count": len(lines),
        "matching_documentation_lines": selected[:120],
    }


def inspect_archive(path: str) -> dict:
    with zipfile.ZipFile(path) as archive:
        files = [
            item for item in archive.infolist()
            if not item.is_dir()
            and "__MACOSX/" not in item.filename
            and not PurePosixPath(item.filename).name.startswith("._")
        ]
        xml_items = [
            item for item in files
            if item.filename.casefold().endswith(".xml")
            and "/data/full_set/" in item.filename.casefold()
        ]
        agreement_items = [
            item for item in files
            if "/data/iaa/" in item.filename.casefold()
            and (
                item.filename.casefold().endswith((".txt", ".masi"))
                or ".masi." in item.filename.casefold()
                or ".alpha-scores." in item.filename.casefold()
                or ".ann." in item.filename.casefold()
            )
        ]
        docs = [
            item for item in files
            if PurePosixPath(item.filename).name.casefold() in {
                "readme.txt", "readme.data.round1", "readme.data.round2",
                "readme.data.round2.2", "readme.data.round3",
                "readme.data.round4", "readme.data.round5",
            }
            or PurePosixPath(item.filename).suffix.casefold() in {".masi", ".iatools"}
            and "readme" in item.filename.casefold()
        ]

        xml_families: Counter[str] = Counter()
        xml_summaries = []
        for item in xml_items:
            lower = item.filename.casefold()
            family = "sentence_or_segmentation" if lower.endswith("-s.xml") else (
                "wordnet_sense" if lower.endswith("-wn.xml") else "other"
            )
            xml_families[family] += 1
            raw = archive.read(item)
            summary = _xml_summary(item.filename, raw)
            summary["family"] = family
            xml_summaries.append(summary)

        agreement_summaries = []
        agreement_categories: Counter[str] = Counter()
        for item in agreement_items:
            name = item.filename
            lower = name.casefold()
            if ".alpha-scores." in lower:
                category = "round_alpha_scores"
            elif ".masi." in lower:
                category = "masi_distance_or_adjudication"
            elif re.search(r"\.\d+ann\.", lower):
                category = "multi_annotator_raw_table"
            elif lower.endswith("-sentences.txt"):
                category = "sentence_index_or_context_list"
            else:
                category = "per_lemma_agreement_table"
            agreement_categories[category] += 1
            agreement_summaries.append(_agreement_file_summary(name, archive.read(item)))
            agreement_summaries[-1]["category"] = category

        agreement_tables_by_key = defaultdict(list)
        for candidate in agreement_summaries:
            if candidate["category"] not in {
                "per_lemma_agreement_table",
                "multi_annotator_raw_table",
                "masi_distance_or_adjudication",
            }:
                continue
            candidate_path = PurePosixPath(candidate["path"])
            round_name = candidate_path.parent.name.casefold()
            lemma_name = candidate_path.stem
            suffix_parts = lemma_name.rsplit(".", 1)
            if len(suffix_parts) == 2:
                suffix = suffix_parts[1].casefold()
                if suffix.endswith("ann") and suffix[:-3].isdigit():
                    lemma_name = suffix_parts[0]
                elif suffix in {"masi", "alpha-scores"}:
                    lemma_name = suffix_parts[0]
            agreement_tables_by_key[(round_name, lemma_name.casefold())].append(candidate)

        sentence_index_pairings = []
        for item in agreement_summaries:
            if item["category"] != "sentence_index_or_context_list":
                continue
            index_name = PurePosixPath(item["path"]).name
            suffix = "-sentences.txt"
            if not index_name.casefold().endswith(suffix):
                continue
            round_and_lemma = index_name[:-len(suffix)]
            round_id, separator, lemma = round_and_lemma.partition("-")
            if not separator or not round_id.casefold().startswith("round"):
                continue
            round_id, lemma = round_id.casefold(), lemma.casefold()
            tables = agreement_tables_by_key.get((round_id, lemma), [])
            if not tables:
                sentence_index_pairings.append({
                    "round": round_id,
                    "lemma": lemma,
                    "sentence_index_file": item["path"],
                    "agreement_table_file": None,
                    "sentence_index_rows": item["nonempty_line_count"],
                    "agreement_table_rows": None,
                    "status": "agreement_table_missing",
                })
                continue
            for table in tables:
                table_rows = table["nonempty_line_count"]
                delta = table_rows - item["nonempty_line_count"]
                if delta == 0:
                    status = "row_count_matches"
                elif delta == 1:
                    status = "row_count_matches_with_possible_annotator_header"
                else:
                    status = "row_count_mismatch"
                sentence_index_pairings.append({
                    "round": round_id,
                    "lemma": lemma,
                    "sentence_index_file": item["path"],
                    "agreement_table_file": table["path"],
                    "sentence_index_rows": item["nonempty_line_count"],
                    "agreement_table_rows": table_rows,
                    "status": status,
                })

        doc_summaries = [
            _documentation_excerpt(item.filename, archive.read(item))
            for item in docs
        ]

    # Aggregate schema and label-space evidence across all XML without
    # retaining source text or raw annotator rows.
    aggregate_tags: Counter[str] = Counter()
    aggregate_features: Counter[str] = Counter()
    aggregate_feature_classes: dict[str, Counter[str]] = defaultdict(Counter)
    for summary in xml_summaries:
        aggregate_tags.update(summary["tag_counts"])
        aggregate_features.update(summary["feature_name_counts"])
        for feature, counts in summary["feature_value_classes"].items():
            aggregate_feature_classes[feature].update(counts)

    return {
        "schema": "WISE.MASCWordSenseStructureInspection.v1",
        "raw_text_exported": False,
        "raw_annotator_rows_exported": False,
        "archive_file_count": len(files),
        "xml_file_count": len(xml_summaries),
        "xml_family_counts": dict(sorted(xml_families.items())),
        "xml_aggregate_tag_counts": dict(sorted(aggregate_tags.items())),
        "xml_aggregate_feature_counts": dict(sorted(aggregate_features.items())),
        "xml_feature_value_classes": {
            key: dict(sorted(value.items()))
            for key, value in sorted(aggregate_feature_classes.items())
        },
        "xml_files": xml_summaries,
        "agreement_file_count": len(agreement_summaries),
        "agreement_category_counts": dict(sorted(agreement_categories.items())),
        "agreement_files": agreement_summaries,
        "sentence_index_pairings": sentence_index_pairings,
        "sentence_index_pairing_status_counts": dict(Counter(
            item["status"] for item in sentence_index_pairings
        )),
        "documentation": doc_summaries,
        "limitations": [
            "This is a schema discovery pass, not yet the final per-annotator gold export.",
            "No sentence text or raw annotation rows are included in this report.",
            "Sentence-index pairing counts are a structural check; actual joins are accepted only after exact row-count validation in the parser.",
            "Round 5 agreement is kept distinct because its MASI distance metric differs from the alpha tables.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", required=True)
    parser.add_argument("--report", required=True)
    args = parser.parse_args()
    report = inspect_archive(args.archive)
    with open(args.report, "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps({
        "xml_file_count": report["xml_file_count"],
        "xml_families": report["xml_family_counts"],
        "aggregate_features": report["xml_aggregate_feature_counts"],
        "agreement_file_count": report["agreement_file_count"],
        "agreement_categories": report["agreement_category_counts"],
        "sentence_index_pairing_status_counts": report["sentence_index_pairing_status_counts"],
        "documentation_files": [item["path"] for item in report["documentation"]],
        "raw_text_exported": False,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
