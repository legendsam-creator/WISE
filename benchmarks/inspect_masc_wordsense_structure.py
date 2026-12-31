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
import unicodedata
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
        "source_anchor_structure": _source_anchor_structure(raw),
        "orig_text_location_structure": _orig_text_location_structure(raw) if any(
            _local_name(element.tag).casefold() == "f"
            and (element.attrib.get("name") or element.attrib.get("key") or "").casefold() == "orig-text-location"
            for element in root.iter()
        ) else {
            "location_feature_count": 0,
            "nested_fs_count": 0,
            "feature_attribute_name_counts": {},
            "nested_fs_attribute_name_counts": {},
            "nested_tag_name_counts": {},
            "nested_feature_name_counts": {},
            "location_scalar_value_class_counts": {},
            "location_scalar_path_like_count": 0,
            "location_scalar_compact_count": 0,
            "location_scalar_matching_node_id_count": 0,
            "location_scalar_matching_region_id_count": 0,
            "location_scalar_matching_link_reference_count": 0,
            "location_reference_attribute_match_counts": {},
            "graph_link_attribute_name_counts": {},
            "graph_link_id_count": 0,
            "graph_link_reference_token_count": 0,
        },
        "orig_text_structure": _orig_text_structure(raw) if any(
            _local_name(element.tag) == "f"
            and (element.attrib.get("name") or element.attrib.get("key") or "").casefold() == "orig-text"
            for element in root.iter()
        ) else {
            "orig_text_occurrence_count": 0,
            "orig_text_token_count_buckets": {},
            "orig_text_character_length_buckets": {},
            "comparable_span_width_count": 0,
            "span_width_buckets": {},
            "span_width_equals_text_length_count": 0,
            "span_width_equals_text_length_minus_one_count": 0,
        },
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


def _feature_scalar(element: ET.Element) -> str | None:
    """Read scalar GrAF values using namespace-insensitive attribute names."""
    attrs = {_local_name(key).casefold(): str(value) for key, value in element.attrib.items()}
    for key in ("value", "val", "v"):
        if key in attrs:
            return attrs[key].strip()
    values = []
    for child in element.iter():
        if child is element:
            continue
        child_attrs = {
            _local_name(key).casefold(): str(value)
            for key, value in child.attrib.items()
        }
        found = next((child_attrs[key].strip() for key in ("value", "val", "v") if key in child_attrs), None)
        if found is not None:
            values.append(found)
        elif not list(child) and child.text and child.text.strip():
            values.append(child.text.strip())
    if not values and element.text and element.text.strip():
        values.append(element.text.strip())
    unique = list(dict.fromkeys(values))
    return unique[0] if len(unique) == 1 else None


def _orig_text_location_structure(raw: bytes) -> dict:
    """Inspect location-reference encoding and graph-ID overlap without values."""
    root = ET.fromstring(raw)
    nodes = {
        element.attrib.get("id")
        for element in root.iter()
        if _local_name(element.tag).casefold() == "node" and element.attrib.get("id")
    }
    regions = {
        element.attrib.get("id")
        for element in root.iter()
        if _local_name(element.tag).casefold() == "region" and element.attrib.get("id")
    }
    links = [
        element for element in root.iter()
        if _local_name(element.tag).casefold() in {"link", "a", "edge"}
    ]
    link_ids = {
        element.attrib.get("id") for element in links if element.attrib.get("id")
    }
    link_refs = set()
    link_attribute_names = Counter()
    for element in links:
        for key, value in element.attrib.items():
            local_key = _local_name(key).casefold()
            link_attribute_names[local_key] += 1
            if local_key in {"targets", "target", "from", "to", "source", "dest", "ref", "label"}:
                link_refs.update(
                    token.lstrip("#")
                    for token in re.split(r"[\\s,]+", str(value))
                    if token.strip()
                )

    feature_count = nested_fs_count = 0
    feature_attribute_names = Counter()
    nested_fs_attribute_names = Counter()
    nested_feature_names = Counter()
    nested_tag_names = Counter()
    scalar_classes = Counter()
    scalar_node_matches = scalar_region_matches = scalar_link_matches = 0
    ref_attribute_matches = Counter()
    path_like_scalar_count = opaque_scalar_count = 0
    for element in root.iter():
        if _local_name(element.tag).casefold() != "f":
            continue
        attrs = {
            _local_name(key).casefold(): str(value)
            for key, value in element.attrib.items()
        }
        if (attrs.get("name") or attrs.get("key") or "").casefold() != "orig-text-location":
            continue
        feature_count += 1
        for key in attrs:
            feature_attribute_names[key] += 1
        scalar = _feature_scalar(element)
        if scalar is not None:
            scalar_classes[_safe_value_class(scalar)] += 1
            path_like_scalar_count += bool("/" in scalar or "\\\\" in scalar)
            opaque_scalar_count += bool(re.fullmatch(r"[A-Za-z0-9_.:-]{1,96}", scalar))
            token = scalar.strip().lstrip("#")
            scalar_node_matches += token in nodes
            scalar_region_matches += token in regions
            scalar_link_matches += token in link_ids or token in link_refs
        for key in ("ref", "href", "target", "targets", "id", "value", "val", "v"):
            value = attrs.get(key)
            if not value:
                continue
            for token in re.split(r"[\\s,]+", value):
                token = token.strip().lstrip("#")
                if not token:
                    continue
                if token in nodes:
                    ref_attribute_matches["node_id"] += 1
                if token in regions:
                    ref_attribute_matches["region_id"] += 1
                if token in link_ids or token in link_refs:
                    ref_attribute_matches["link_reference"] += 1
        for child in element.iter():
            if child is element:
                continue
            tag = _local_name(child.tag).casefold()
            nested_tag_names[tag] += 1
            if tag == "fs":
                nested_fs_count += 1
                for key in child.attrib:
                    nested_fs_attribute_names[_local_name(key).casefold()] += 1
            if tag == "f":
                child_attrs = {
                    _local_name(key).casefold(): str(value)
                    for key, value in child.attrib.items()
                }
                child_name = child_attrs.get("name") or child_attrs.get("key")
                if child_name:
                    nested_feature_names[child_name.casefold()] += 1
    return {
        "location_feature_count": feature_count,
        "nested_fs_count": nested_fs_count,
        "feature_attribute_name_counts": dict(feature_attribute_names),
        "nested_fs_attribute_name_counts": dict(nested_fs_attribute_names),
        "nested_tag_name_counts": dict(nested_tag_names),
        "nested_feature_name_counts": dict(nested_feature_names),
        "location_scalar_value_class_counts": dict(scalar_classes),
        "location_scalar_path_like_count": path_like_scalar_count,
        "location_scalar_compact_count": opaque_scalar_count,
        "location_scalar_matching_node_id_count": scalar_node_matches,
        "location_scalar_matching_region_id_count": scalar_region_matches,
        "location_scalar_matching_link_reference_count": scalar_link_matches,
        "location_reference_attribute_match_counts": dict(ref_attribute_matches),
        "graph_link_attribute_name_counts": dict(link_attribute_names),
        "graph_link_id_count": len(link_ids),
        "graph_link_reference_token_count": len(link_refs),
    }


def _source_anchor_structure(raw: bytes) -> dict:
    """Summarize document-path/character-span links without exporting paths."""
    root = ET.fromstring(raw)
    records = []
    widths = Counter()
    path_refs = set()
    missing_path = missing_start = missing_end = 0
    anchor_candidate_count = 0
    feature_structures_seen = 0
    parent = {child: element for element in root.iter() for child in list(element)}
    for fs in (element for element in root.iter() if _local_name(element.tag) == "fs"):
        feature_structures_seen += 1
        immediate_parent = parent.get(fs)
        if immediate_parent is not None and _local_name(immediate_parent.tag) == "f":
            # Nested value structures belong to their containing occurrence FS.
            continue
        # MASC Full_set WordNet source anchors can be nested below the
        # outer occurrence FS. Mirror the parser's recursive feature reader
        # for these provenance fields, but never inspect annotation payloads
        # as separate source records.
        direct = {}
        for child in fs.iter():
            if child is fs or _local_name(child.tag) != "f":
                continue
            feature = child.attrib.get("name") or child.attrib.get("key") or ""
            if feature:
                direct.setdefault(feature.casefold(), []).append(_feature_scalar(child))
        if not any(direct.get(key) for key in ("orig-start", "orig-end", "path", "orig-text-location")):
            continue
        anchor_candidate_count += 1
        paths = [x for x in direct.get("path", []) if x]
        paths.extend(
            x for x in direct.get("orig-text-location", []) if x
        )
        starts = [x for x in direct.get("orig-start", []) if x and x.isdigit()]
        ends = [x for x in direct.get("orig-end", []) if x and x.isdigit()]
        path_value = paths[0] if paths else None
        start = int(starts[0]) if starts else None
        end = int(ends[0]) if ends else None
        if path_value:
            path_refs.add(hashlib.sha256(path_value.encode("utf-8")).hexdigest())
        else:
            missing_path += 1
        if start is None:
            missing_start += 1
        if end is None:
            missing_end += 1
        if path_value and start is not None and end is not None and end >= start:
            records.append((path_value, start, end))
            width = end - start
            widths[
                "0" if width == 0 else
                "1-8" if width <= 8 else
                "9-24" if width <= 24 else
                "25-64" if width <= 64 else "65+"
            ] += 1
    return {
        "feature_structures_seen": feature_structures_seen,
        "source_anchor_candidate_count": anchor_candidate_count,
        "source_path_ref_count": len(path_refs),
        "records_with_source_path_and_valid_span": len(records),
        "records_missing_source_path": missing_path,
        "records_missing_orig_start": missing_start,
        "records_missing_orig_end": missing_end,
        "span_width_buckets": dict(sorted(widths.items())),
        "duplicate_path_span_records": len(records) - len(set(records)),
    }


def _orig_text_structure(raw: bytes) -> dict:
    root = ET.fromstring(raw)
    token_counts = Counter()
    char_length_buckets = Counter()
    span_width_buckets = Counter()
    span_width_equals_text_length = 0
    span_width_equals_text_length_minus_one = 0
    span_width_comparable = 0
    missing_context = 0
    for fs in (element for element in root.iter() if _local_name(element.tag) == "fs"):
        direct = {}
        for child in list(fs):
            if _local_name(child.tag) != "f":
                continue
            feature = child.attrib.get("name") or child.attrib.get("key") or ""
            if feature:
                direct.setdefault(feature.casefold(), []).append(_feature_scalar(child))
        contexts = [value for value in direct.get("orig-text", []) if value]
        if not contexts:
            continue
        context = contexts[0]
        token_counts[str(min(len(context.split()), 8))] += 1
        char_length_buckets[
            "1-8" if len(context) <= 8 else
            "9-24" if len(context) <= 24 else
            "25-64" if len(context) <= 64 else
            "65-160" if len(context) <= 160 else "161+"
        ] += 1
        starts = [x for x in direct.get("orig-start", []) if x and x.isdigit()]
        ends = [x for x in direct.get("orig-end", []) if x and x.isdigit()]
        if starts and ends:
            width = int(ends[0]) - int(starts[0])
            if width >= 0:
                span_width_comparable += 1
                span_width_buckets[
                    "0" if width == 0 else
                    "1-8" if width <= 8 else
                    "9-24" if width <= 24 else
                    "25-64" if width <= 64 else "65+"
                ] += 1
                span_width_equals_text_length += width == len(context)
                span_width_equals_text_length_minus_one += width == max(0, len(context) - 1)
    return {
        "orig_text_occurrence_count": sum(token_counts.values()),
        "orig_text_token_count_buckets": dict(sorted(token_counts.items())),
        "orig_text_character_length_buckets": dict(sorted(char_length_buckets.items())),
        "comparable_span_width_count": span_width_comparable,
        "span_width_buckets": dict(sorted(span_width_buckets.items())),
        "span_width_equals_text_length_count": span_width_equals_text_length,
        "span_width_equals_text_length_minus_one_count": span_width_equals_text_length_minus_one,
    }


def _normalize_context_key(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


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
        fullset_text_items = [
            item for item in files
            if "/data/full_set/" in item.filename.casefold()
            and item.filename.casefold().endswith(".txt")
        ]
        docs = [
            item for item in files
            if PurePosixPath(item.filename).name.casefold() in {
                "readme.txt", "readme.round1", "readme.data.round1", "readme.data.round2",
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

        fullset_text_summaries = []
        fullset_text_index: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for item in fullset_text_items:
            text = _decode_document(archive.read(item))
            lines = [line for line in text.splitlines() if line.strip()]
            item_path = PurePosixPath(item.filename)
            round_name = item_path.parent.parent.name.casefold()
            lemma = item_path.stem.casefold()
            summary = {
                "path": item.filename,
                "sha256": hashlib.sha256(archive.read(item)).hexdigest(),
                "line_count": len(text.splitlines()),
                "nonempty_line_count": len(lines),
                "row_width_counts": dict(Counter(
                    str(_line_shape(line).get("field_count", 0))
                    for line in lines
                )),
            }
            fullset_text_summaries.append(summary)
            fullset_text_index[(round_name, lemma)].append({
                "path": item.filename,
                "line_keys": Counter(_normalize_context_key(line) for line in lines),
                "line_count": len(lines),
            })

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
            source_candidates = fullset_text_index.get((round_id, lemma), [])
            context_text = _decode_document(archive.read(next(
                candidate for candidate in files
                if candidate.filename == item["path"]
            )))
            context_lines = [line for line in context_text.splitlines() if line.strip()]
            source_match_count = source_ambiguous_count = source_unmatched_count = 0
            source_file = None
            source_rows = None
            if len(source_candidates) == 1:
                source_file = source_candidates[0]["path"]
                source_rows = source_candidates[0]["line_count"]
                source_keys = source_candidates[0]["line_keys"]
                for line in context_lines:
                    count = source_keys.get(_normalize_context_key(line), 0)
                    if count == 1:
                        source_match_count += 1
                    elif count > 1:
                        source_ambiguous_count += 1
                    else:
                        source_unmatched_count += 1
            else:
                source_unmatched_count = len(context_lines)
            tables = agreement_tables_by_key.get((round_id, lemma), [])
            if not tables:
                sentence_index_pairings.append({
                    "round": round_id,
                    "lemma": lemma,
                    "sentence_index_file": item["path"],
                    "agreement_table_file": None,
                    "sentence_index_rows": item["nonempty_line_count"],
                    "agreement_table_rows": None,
                    "fullset_text_file": source_file,
                    "fullset_text_rows": source_rows,
                    "context_rows_exactly_found_in_fullset": source_match_count,
                    "context_rows_with_duplicate_fullset_match": source_ambiguous_count,
                    "context_rows_not_found_in_fullset": source_unmatched_count,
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
                    "fullset_text_file": source_file,
                    "fullset_text_rows": source_rows,
                    "context_rows_exactly_found_in_fullset": source_match_count,
                    "context_rows_with_duplicate_fullset_match": source_ambiguous_count,
                    "context_rows_not_found_in_fullset": source_unmatched_count,
                    "status": status,
                })

        xml_by_path = {item["path"]: item for item in xml_summaries}
        fullset_sentence_segmentation_pairings = []
        for text_item in fullset_text_summaries:
            text_path = PurePosixPath(text_item["path"])
            segmentation_path = str(text_path.parent / f"{text_path.stem}-s.xml")
            wordnet_path = str(text_path.parent / f"{text_path.stem}-wn.xml")
            segmentation = xml_by_path.get(segmentation_path)
            wordnet = xml_by_path.get(wordnet_path)
            if segmentation is None:
                status = "sentence_segmentation_xml_missing"
                sentence_nodes = None
                sentence_anchors = None
            else:
                sentence_nodes = segmentation["node_count"]
                sentence_anchors = segmentation["source_anchor_structure"]["records_with_source_path_and_valid_span"]
                status = (
                    "row_count_matches_sentence_nodes"
                    if text_item["nonempty_line_count"] == sentence_nodes
                    else "row_count_differs_from_sentence_nodes"
                )
            fullset_sentence_segmentation_pairings.append({
                "round": text_path.parent.parent.name.casefold(),
                "lemma": text_path.stem.casefold(),
                "fullset_text_file": text_item["path"],
                "fullset_text_rows": text_item["nonempty_line_count"],
                "sentence_segmentation_xml": segmentation_path if segmentation else None,
                "sentence_xml_node_count": sentence_nodes,
                "sentence_xml_source_span_count": sentence_anchors,
                "wordnet_xml_target_node_count": wordnet["node_count"] if wordnet else None,
                "wordnet_xml_source_span_count": (
                    wordnet["source_anchor_structure"]["records_with_source_path_and_valid_span"]
                    if wordnet else None
                ),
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
        "xml_orig_text_location_structure_totals": {
            "location_feature_count": sum(
                x["orig_text_location_structure"]["location_feature_count"] for x in xml_summaries
            ),
            "nested_fs_count": sum(
                x["orig_text_location_structure"]["nested_fs_count"] for x in xml_summaries
            ),
            "location_scalar_path_like_count": sum(
                x["orig_text_location_structure"]["location_scalar_path_like_count"] for x in xml_summaries
            ),
            "location_scalar_compact_count": sum(
                x["orig_text_location_structure"]["location_scalar_compact_count"] for x in xml_summaries
            ),
            "location_scalar_matching_node_id_count": sum(
                x["orig_text_location_structure"]["location_scalar_matching_node_id_count"] for x in xml_summaries
            ),
            "location_scalar_matching_region_id_count": sum(
                x["orig_text_location_structure"]["location_scalar_matching_region_id_count"] for x in xml_summaries
            ),
            "location_scalar_matching_link_reference_count": sum(
                x["orig_text_location_structure"]["location_scalar_matching_link_reference_count"] for x in xml_summaries
            ),
        },
        "xml_source_anchor_structure_totals": {
            "feature_structures_seen": sum(
                x["source_anchor_structure"]["feature_structures_seen"] for x in xml_summaries
            ),
            "source_anchor_candidate_count": sum(
                x["source_anchor_structure"]["source_anchor_candidate_count"] for x in xml_summaries
            ),
            "source_path_ref_count": sum(
                x["source_anchor_structure"]["source_path_ref_count"] for x in xml_summaries
            ),
            "records_with_source_path_and_valid_span": sum(
                x["source_anchor_structure"]["records_with_source_path_and_valid_span"] for x in xml_summaries
            ),
            "records_missing_source_path": sum(
                x["source_anchor_structure"]["records_missing_source_path"] for x in xml_summaries
            ),
            "records_missing_orig_start": sum(
                x["source_anchor_structure"]["records_missing_orig_start"] for x in xml_summaries
            ),
            "records_missing_orig_end": sum(
                x["source_anchor_structure"]["records_missing_orig_end"] for x in xml_summaries
            ),
            "duplicate_path_span_records": sum(
                x["source_anchor_structure"]["duplicate_path_span_records"] for x in xml_summaries
            ),
        },
        "xml_orig_text_structure_totals": {
            "orig_text_occurrence_count": sum(
                x["orig_text_structure"]["orig_text_occurrence_count"] for x in xml_summaries
            ),
            "orig_text_token_count_buckets": dict(sum(
                (Counter(x["orig_text_structure"]["orig_text_token_count_buckets"]) for x in xml_summaries),
                Counter(),
            )),
            "orig_text_character_length_buckets": dict(sum(
                (Counter(x["orig_text_structure"]["orig_text_character_length_buckets"]) for x in xml_summaries),
                Counter(),
            )),
            "comparable_span_width_count": sum(
                x["orig_text_structure"]["comparable_span_width_count"] for x in xml_summaries
            ),
            "span_width_equals_text_length_count": sum(
                x["orig_text_structure"]["span_width_equals_text_length_count"] for x in xml_summaries
            ),
            "span_width_equals_text_length_minus_one_count": sum(
                x["orig_text_structure"]["span_width_equals_text_length_minus_one_count"] for x in xml_summaries
            ),
        },
        "fullset_text_file_count": len(fullset_text_summaries),
        "fullset_text_files": fullset_text_summaries,
        "fullset_sentence_segmentation_pairings": fullset_sentence_segmentation_pairings,
        "fullset_sentence_segmentation_status_counts": dict(Counter(
            item["status"] for item in fullset_sentence_segmentation_pairings
        )),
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
            "Sentence-index rows are compared exactly with matching Full_set context rows, and Full_set row counts are compared with sentence-segmentation XML node counts. A count match alone does not prove row-order identity or original-document character-offset alignment.",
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
