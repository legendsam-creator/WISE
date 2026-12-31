"""MASC WordNet GrAF and inter-annotator agreement parser.

Individual judgments remain available in-process for evaluation. The public
CLI report contains aggregate counts only: it exports no sentence text, raw
annotation rows, or individual annotator identities.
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
import unicodedata

SCHEMA = "WISE.MASC.MultiAnnotatorMeaningEvaluation.v1"
_SPECIAL = {
    "glob": "collocation",
    "no senses is appropriate": "explicit_no_sense",
    "no sense is appropriate": "explicit_no_sense",
    "wrong part of speech": "explicit_wrong_pos",
    "not enough context is available": "explicit_insufficient_context",
    "not enough context": "explicit_insufficient_context",
}


def _local(value: str) -> str:
    return value.rsplit("}", 1)[-1].split(":")[-1].casefold()


def _attrs(element: ET.Element) -> dict[str, str]:
    return {_local(k): str(v) for k, v in element.attrib.items()}


def _element_id(element: ET.Element) -> str | None:
    return _attrs(element).get("id")


def _scalar(element: ET.Element) -> str | None:
    """Read scalar GrAF feature values from attributes or nested value nodes.

    GrAF releases encode some scalar values as attributes and others as child
    elements. Only leaf text/explicit value attributes are considered; nested
    annotation feature structures are not concatenated into one label.
    """
    attrs = _attrs(element)
    for key in ("value", "val", "v"):
        if key in attrs:
            return attrs[key].strip()
    values = []
    for child in element.iter():
        if child is element:
            continue
        child_attrs = _attrs(child)
        found = next((child_attrs[k].strip() for k in ("value", "val", "v") if k in child_attrs), None)
        if found is not None:
            values.append(found)
            continue
        if len(list(child)) == 0 and child.text and child.text.strip():
            values.append(child.text.strip())
    if not values and element.text and element.text.strip():
        values.append(element.text.strip())
    # Keep repeated identical leaves once; if a feature has multiple genuinely
    # different scalar leaves, preserve them as a pipe-separated source value
    # so it is not mistaken for a single WordNet sense number.
    unique = list(dict.fromkeys(values))
    return unique[0] if len(unique) == 1 else (" | ".join(unique) if unique else None)


def _direct_fs_features(fs: ET.Element) -> dict[str, list[str]]:
    """Return only direct f children; nested feature structures stay separate."""
    result: dict[str, list[str]] = defaultdict(list)
    for child in list(fs):
        if _local(child.tag) != "f":
            continue
        attrs = _attrs(child)
        name = attrs.get("name") or attrs.get("key")
        value = _scalar(child)
        if name and value is not None:
            result[name.casefold()].append(value)
    return dict(result)


def _hash(*parts: object) -> str:
    payload = json.dumps(parts, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def _round(path: str) -> str:
    match = re.search(r"round(\d+(?:\.\d+)?)", path, re.I)
    return f"round{match.group(1)}" if match else "unknown"


def _lemma(path: str) -> str:
    stem = PurePosixPath(path).stem
    return re.sub(r"-(?:p-wn|wn|s|p)$", "", stem, flags=re.I)


def _iaa_lemma(path: str) -> str:
    stem = PurePosixPath(path).stem
    stem = re.sub(r"\.\d+ann$", "", stem, flags=re.I)
    return re.sub(r"\.(?:masi|alpha-scores)$", "", stem, flags=re.I)


def _lemma_base(lemma: str) -> str:
    """Drop a final Penn-style POS suffix for guarded README fallback only."""
    return re.sub(r"-(?:n|v|j|r)$", "", lemma.casefold(), flags=re.I)


def _select_sense_inventory(
    sense_maps: dict[str, dict[str, dict]],
    xml_lemma: str,
    xml_lemmas_in_round: set[str],
) -> tuple[dict[str, dict], str]:
    """Prefer exact lemma keys; use a base lemma only when round-unique."""
    xml_lemma = xml_lemma.casefold()
    exact = sense_maps.get(xml_lemma)
    if exact:
        return exact, "exact_lemma"
    base = _lemma_base(xml_lemma)
    base_inventory = sense_maps.get(base)
    if not base_inventory:
        return {}, "no_inventory"
    aliases = {
        candidate for candidate in xml_lemmas_in_round
        if _lemma_base(candidate) == base
    }
    if aliases == {xml_lemma}:
        return base_inventory, "unique_base_lemma_fallback"
    return {}, "ambiguous_base_lemma"




def _sense_value_shape(value: str) -> str:
    value = re.sub(r"\s+", " ", value.strip())
    if not value or value in {"_", "-", "NA", "N/A", "null"}:
        return "empty_or_missing"
    if re.fullmatch(r"\d+", value):
        return "integer_id"
    if re.fullmatch(r"\d+\.\d+", value):
        return "decimal_id"
    if re.fullmatch(r"[nvars]\.[0-9]+", value, re.I):
        return "pos_prefixed_sense_number"
    if re.fullmatch(r"[nvars]\.[0-9]+:[A-Za-z0-9_.:-]+", value, re.I):
        return "wordnet_key_like"
    if re.fullmatch(r"[A-Za-z0-9_.:%-]{1,96}", value):
        return "compact_code"
    if "|" in value:
        return "multiple_scalar_values"
    return "free_text_label"


def _label_kind(value: str) -> str:
    raw = re.sub(r"\s+", " ", value.strip())
    folded = raw.casefold()
    if folded in _SPECIAL:
        return _SPECIAL[folded]
    if folded in {"", "_", "-", "na", "n/a", "null"}:
        return "missing_annotation"
    if folded in {"999", "glob"}:
        return "collocation"
    if re.fullmatch(r"\d{1,4}(?:\.\d+)?", raw):
        return "wordnet_sense"
    if re.fullmatch(r"[nvars]\.[0-9]+", folded):
        return "wordnet_sense"
    if re.fullmatch(r"[nvars]\.[0-9]+:[A-Za-z0-9_.:-]+", folded):
        return "wordnet_sense_key"
    return "wordnet_sense_or_unmapped_code"


def _all_feature_values(root: ET.Element, names: set[str]) -> list[str]:
    output = []
    for element in root.iter():
        if _local(element.tag) != "f":
            continue
        attrs = _attrs(element)
        if (attrs.get("name") or attrs.get("key") or "").casefold() in names:
            value = _scalar(element)
            if value is not None:
                output.append(value)
    return output


def _region_node_links(root: ET.Element) -> tuple[dict[str, tuple[int, int]], dict[str, list[str]]]:
    regions: dict[str, tuple[int, int]] = {}
    nodes = {
        _element_id(element)
        for element in root.iter()
        if _local(element.tag) == "node" and _element_id(element)
    }
    for element in root.iter():
        if _local(element.tag) != "region":
            continue
        attrs = _attrs(element)
        rid = attrs.get("id")
        raw = attrs.get("anchors") or (
            f"{attrs.get('start', '')} {attrs.get('end', '')}"
        )
        nums = re.findall(r"\d+", raw)
        if rid and len(nums) >= 2 and int(nums[1]) >= int(nums[0]):
            regions[rid.lstrip("#")] = (int(nums[0]), int(nums[1]))

    links: dict[str, list[str]] = defaultdict(list)
    for element in root.iter():
        if _local(element.tag) not in {"a", "link", "edge"}:
            continue
        attrs = _attrs(element)
        refs = []
        for key in ("targets", "target", "from", "to", "source", "dest", "ref", "label"):
            refs.extend(
                x.lstrip("#") for x in re.split(r"[\s,]+", attrs.get(key, "")) if x
            )
        node_refs = [x for x in refs if x in nodes]
        region_refs = [x for x in refs if x in regions]
        for node_id in node_refs:
            links[node_id].extend(region_refs)
    return regions, links


def _feature_values(root: ET.Element, wanted: set[str] | None = None) -> dict[str, list[str]]:
    values: dict[str, list[str]] = defaultdict(list)
    for element in root.iter():
        if _local(element.tag) != "f":
            continue
        attrs = _attrs(element)
        name = attrs.get("name") or attrs.get("key")
        if not name or (wanted is not None and name.casefold() not in wanted):
            continue
        value = _scalar(element)
        if value is not None:
            values[name.casefold()].append(value)
    return dict(values)


def _direct_feature_values(fs: ET.Element) -> dict[str, list[str]]:
    values: dict[str, list[str]] = defaultdict(list)
    for element in list(fs):
        if _local(element.tag) != "f":
            continue
        attrs = _attrs(element)
        name = attrs.get("name") or attrs.get("key")
        value = _scalar(element)
        if name and value is not None:
            values[name.casefold()].append(value)
    return dict(values)


def parse_graf_wordnet_xml(
    raw: bytes, *, source_path: str, sense_map: dict[str, dict] | None = None
) -> dict:
    """Parse MASC Full_set WordNet GrAF annotation sets.

    MASC stores one outer feature structure per target occurrence. Its
    annotation0..annotationN features each contain a nested feature structure
    with the individual annotator and sense. The outer feature structure holds
    target offsets and original-text location. Votes are grouped by this outer
    occurrence structure, not by relying on unrelated GrAF node ancestry.
    """
    root = ET.fromstring(raw)
    diagnostics = Counter()
    votes = []
    parent = {child: element for element in root.iter() for child in list(element)}
    regions, node_regions = _region_node_links(root)
    slot_pattern = re.compile(r"^annotation\d+$", re.I)
    outer_occurrence_count = 0
    slot_count = Counter()
    sense_shapes = Counter()
    mapping_statuses = Counter()
    source_span_count = 0
    source_path_count = 0

    all_fs = (element for element in root.iter() if _local(element.tag) == "fs")
    for outer_index, outer_fs in enumerate(all_fs, 1):
        # A nested annotationN feature structure is a vote, not a new target.
        immediate_parent = parent.get(outer_fs)
        if immediate_parent is not None and _local(immediate_parent.tag) == "f":
            parent_name = _attrs(immediate_parent).get("name") or _attrs(immediate_parent).get("key") or ""
            if slot_pattern.fullmatch(parent_name):
                continue
        slots = []
        for child in list(outer_fs):
            if _local(child.tag) != "f":
                continue
            attrs = _attrs(child)
            name = attrs.get("name") or attrs.get("key") or ""
            if slot_pattern.fullmatch(name):
                slots.append((name, child))
        direct = _direct_feature_values(outer_fs)
        if not slots and direct.get("sense") and not direct.get("annotator"):
            diagnostics["sense_feature_structures_without_annotator"] += 1
            continue
        if not slots and direct.get("annotator") and not direct.get("sense"):
            diagnostics["annotator_feature_structures_without_sense"] += 1
            continue
        if not slots and (direct.get("annotator") or direct.get("sense")):
            # Backward-compatible simple GrAF variant: one direct vote FS.
            slots = [("annotation_feature_structure", None)]
        if not slots:
            continue

        outer_occurrence_count += 1
        nested = _feature_values(outer_fs)
        starts = direct.get("orig-start") or nested.get("orig-start", [])
        ends = direct.get("orig-end") or nested.get("orig-end", [])
        start = end = None
        if starts and ends:
            try:
                start, end = int(starts[0]), int(ends[0])
                if start < 0 or end < start:
                    start = end = None
            except (TypeError, ValueError):
                start = end = None
        node_id = None
        ancestor = parent.get(outer_fs)
        while ancestor is not None:
            if _local(ancestor.tag) == "node":
                node_id = _element_id(ancestor)
                break
            ancestor = parent.get(ancestor)
        if start is None and node_id:
            linked_spans = [
                regions[region_id]
                for region_id in node_regions.get(node_id, [])
                if region_id in regions
            ]
            if linked_spans:
                start, end = linked_spans[0]
        if start is not None:
            source_span_count += 1
        else:
            diagnostics["occurrences_without_character_span"] += 1

        locations = direct.get("orig-text-location") or nested.get("orig-text-location", [])
        paths = direct.get("path") or nested.get("path", [])
        source_doc = paths[0] if paths else (
            locations[0] if locations and locations[0] else source_path
        )
        if paths or locations:
            source_path_count += 1
        context_values = direct.get("orig-text") or nested.get("orig-text", [])
        context_text = next((value for value in context_values if value), None)

        # Keep a stable target identity even if the source span is unavailable.
        # The fallback ordinal is scoped to one annotation file, and all nested
        # annotator slots under this outer structure share the same identity.
        occurrence_id = _hash(
            "MASC-GrAF-occurrence", source_doc, start, end,
            node_id if node_id else f"{source_path}#outer-{outer_index}",
        )
        source_document_ref = _hash("MASC-document", source_doc)

        for slot_name, slot_element in slots:
            if slot_element is None:
                slot_values = direct
            else:
                slot_fs = next(
                    (child for child in list(slot_element) if _local(child.tag) == "fs"),
                    None,
                )
                slot_values = _feature_values(slot_fs) if slot_fs is not None else direct
            annotators = slot_values.get("annotator", [])
            senses = slot_values.get("sense", [])
            if not annotators or not senses:
                diagnostics["annotation_slots_missing_annotator_or_sense"] += 1
                continue
            if len(annotators) != len(senses):
                diagnostics["ambiguous_annotator_sense_cardinality"] += 1
                continue
            for annotator, sense in zip(annotators, senses):
                sense_shapes[_sense_value_shape(sense)] += 1
                active_sense_map = sense_map or {}
                mapped_labels, mapped_kinds = _mapped_labels(sense, active_sense_map)
                source_ids = _sense_value_parts(sense, active_sense_map)
                mapping_status = _sense_mapping_status(sense, active_sense_map)
                mapping_statuses[mapping_status] += 1
                label_kind = (
                    "set_valued_wordnet_senses" if len(mapped_labels) > 1
                    else mapped_kinds[0]
                )
                context_ref = (
                    _hash("MASC-context", source_doc, start, end, context_text)
                    if context_text else None
                )
                votes.append({
                    "raw_sense_value": sense,
                    "raw_masc_sense_ids": source_ids,
                    "occurrence_id": occurrence_id,
                    "annotator_id": annotator,
                    "label_set": sorted(set(mapped_labels)),
                    "label_kind": label_kind,
                    "sense_mapping_status": mapping_status,
                    "context_text": context_text,
                    "context_ref": context_ref,
                    "source_path": source_path,
                    "source_document_ref": source_document_ref,
                    "lemma": _lemma(source_path),
                    "round": _round(source_path),
                    "start": start,
                    "end": end,
                    "annotation_slot": slot_name,
                })
                diagnostics["judgments_emitted"] += 1
            slot_count[slot_name] += 1

    diagnostics["outer_occurrences_seen"] = outer_occurrence_count
    diagnostics["occurrences_with_character_span"] = source_span_count
    diagnostics["occurrences_with_source_path"] = source_path_count
    diagnostics["annotation_slot_counts"] = dict(slot_count)
    diagnostics["sense_value_shape_counts"] = dict(sense_shapes)
    diagnostics["sense_mapping_status_counts"] = dict(mapping_statuses)
    return {"judgments": votes, "diagnostics": dict(diagnostics)}


def _fields(line: str) -> list[str]:
    value = line.strip()
    if not value:
        return []
    if "\t" in value:
        return [x.strip() for x in value.split("\t")]
    if "|" in value:
        return [x.strip() for x in value.split("|")]
    return re.split(r"\s+", value)


def _find_round_readme(files: dict[str, bytes], round_dir: str) -> str | None:
    """Find the round README by path components, independent of archive root casing."""
    round_name = PurePosixPath(round_dir).name.casefold()
    for path in files:
        parts = [part.casefold() for part in PurePosixPath(path).parts]
        if (
            len(parts) >= 4
            and parts[-1].startswith("readme.data.")
            and parts[-2] == round_name
            and parts[-3] == "iaa"
            and parts[-4] == "data"
        ):
            return path
    prefix = round_dir.casefold().rstrip("/") + "/"
    found = next((
        path for path in files
        if path.casefold().startswith(prefix)
        and PurePosixPath(path).name.casefold().startswith("readme.data.")
    ), None)
    if found:
        return found
    # Round 1 publishes its sense inventory beside the Full_set annotations,
    # not under IAA/round1 like the later releases.
    if round_name == "round1":
        candidates = (
            "masc_wordsense/data/Full_set/round1/README.round1",
            "masc_wordsense/data/Full_set/round1/readme.round1",
        )
        for candidate in candidates:
            for path in files:
                if path.casefold() == candidate.casefold():
                    return path
    return None


def _decode_readme(raw: bytes) -> str:
    """Decode MASC documentation without mistaking legacy text for UTF-16."""
    if raw.startswith((bytes((0xFF, 0xFE)), bytes((0xFE, 0xFF)))):
        return raw.decode("utf-16")
    for encoding in ("utf-8-sig", "cp1252", "iso-8859-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise UnicodeError("unable to decode MASC README")

def _readme_fields(line: str) -> list[str]:
    """Split README inventory rows by their actual column delimiter."""
    value = line.strip()
    if not value:
        return []
    # MASC tables may mix tabs for alignment with visible pipe separators.
    # The pipe is the field delimiter and must take precedence.
    if "|" in value:
        return [part.strip() for part in value.split("|")]
    if "\t" in value:
        return [part.strip() for part in value.split("\t")]
    return re.split(r"\s+", value)

def _readme_structure_diagnostics(files: dict[str, bytes], round_dir: str) -> dict:
    """Summarize README inventory syntax without retaining source lines or labels."""
    name = _find_round_readme(files, round_dir)
    if not name:
        return {"readme_found": False}
    text = _decode_readme(files[name])
    counts = Counter()
    current_lemma = None
    inside_map = False
    field_counts = Counter()
    for line in text.splitlines():
        header = re.search(r"senses\s*[, ]\s*([A-Za-z0-9_-]+)\s*:", line, re.I)
        if header:
            current_lemma = header.group(1).casefold()
            inside_map = False
            counts["sense_section_headers"] += 1
            continue
        if current_lemma is None:
            continue
        folded = line.casefold()
        if "masc_sense_id" in folded and "wn_sensenum" in folded:
            inside_map = True
            counts["inventory_header_lines"] += 1
            continue
        if not inside_map:
            continue
        if not line.strip():
            counts["blank_lines_after_inventory_header"] += 1
            continue
        if line.lstrip().startswith("#"):
            counts["comment_lines_after_inventory_header"] += 1
            continue
        stripped = line.strip()
        if all(ch in "|+-_=*:/ \t" for ch in stripped):
            counts["separator_lines_after_inventory_header"] += 1
            continue
        fields = _readme_fields(line)
        field_counts[str(min(len(fields), 5))] += 1
        counts["inventory_candidate_rows"] += 1
        source_id = fields[0] if fields else ""
        wn_id = fields[1] if len(fields) > 1 else ""
        if source_id.isdigit():
            counts["rows_with_numeric_masc_id"] += 1
        if wn_id.isdigit():
            counts["rows_with_numeric_wordnet_id"] += 1
        if source_id.isdigit() and wn_id.isdigit():
            counts["rows_accepted_by_current_mapping_rule"] += 1
        else:
            counts["rows_rejected_by_current_mapping_rule"] += 1
        if not fields or len(fields) < 2:
            counts["rows_with_fewer_than_two_fields"] += 1
        if "|" in line:
            counts["candidate_rows_with_pipe"] += 1
        if "\t" in line:
            counts["candidate_rows_with_tab"] += 1
    signal_lines = [
        re.sub(r"\\s+", " ", line).strip()[:180]
        for line in text.splitlines()
        if re.search(r"sense|wordnet|masc", line, re.I)
        and not re.search(r"annotator", line, re.I)
    ][:30]
    return {
        "readme_found": True,
        "readme_signal_lines": signal_lines,
        "line_count": len(text.splitlines()),
        "sense_header_count": counts["sense_section_headers"],
        "inventory_header_count": counts["inventory_header_lines"],
        "inventory_candidate_rows": counts["inventory_candidate_rows"],
        "inventory_syntax_counts": dict(counts),
        "candidate_field_count_distribution": dict(field_counts),
    }

def _round1_global_sense_inventory(text: str) -> tuple[dict[str, dict[str, dict]], dict]:
    """Parse Round 1's global WordNet 3.1 sense-number/key crosswalk exactly."""
    maps: dict[str, dict[str, dict]] = defaultdict(dict)
    active = False
    header_seen = False
    row_count = 0
    invalid_rows = 0
    numeric_collisions = set()
    for line in text.splitlines():
        folded = line.casefold()
        if "sense inventory" in folded:
            active = True
            continue
        if "wordnet senses used" in folded:
            break
        if not active:
            continue
        if "wn-3.1 sense" in folded and "wn-sense-key" in folded:
            header_seen = True
            continue
        if not header_seen or not line.strip():
            continue
        fields = _readme_fields(line)
        if len(fields) < 2:
            continue
        sense_number, sense_key = fields[0].strip(), fields[1].strip()
        key_match = re.fullmatch(r"(.+)%([1-5]):[0-9:]+", sense_key)
        if not re.fullmatch(r"\d+", sense_number) or not key_match:
            invalid_rows += 1
            continue
        lemma, pos_code = key_match.group(1).casefold(), key_match.group(2)
        pos_suffix = {"1": "n", "2": "v", "3": "j", "4": "r", "5": "j"}[pos_code]
        lemma_key = f"{lemma}-{pos_suffix}"
        entry = {
            "wordnet_sense_number": sense_number,
            "display_label": sense_key,
            "label_kind": "wordnet_sense",
        }
        maps[lemma_key][sense_key] = entry
        previous = maps[lemma_key].get(sense_number)
        if previous and previous["display_label"] != sense_key:
            numeric_collisions.add((lemma_key, sense_number))
        else:
            maps[lemma_key][sense_number] = entry
        row_count += 1
    for lemma_key, sense_number in numeric_collisions:
        maps[lemma_key].pop(sense_number, None)
    return dict(maps), {
        "header_found": header_seen,
        "crosswalk_rows_parsed": row_count,
        "invalid_rows_skipped": invalid_rows,
        "numeric_sense_number_collisions": len(numeric_collisions),
        "lemma_count": len(maps),
    }


def _readme_metadata(files: dict[str, bytes], round_dir: str) -> tuple[list[str], dict[str, dict[str, dict]]]:
    """Parse annotator IDs and source sense-ID -> WordNet sense mappings."""
    name = _find_round_readme(files, round_dir)
    if not name:
        return [], {}
    text = _decode_readme(files[name])
    annotators: list[str] = []
    match = re.search(r"annotators\s*:\s*([^\r\n]+)", text, re.I)
    if match:
        annotators = re.findall(r"\d+", match.group(1))

    if PurePosixPath(name).name.casefold() == "readme.round1":
        round1_maps, round1_diagnostics = _round1_global_sense_inventory(text)
        if round1_diagnostics["header_found"]:
            return annotators, round1_maps
        # Some packaged fixtures and mirrors retain the later per-lemma schema.
        # Fall through only when the global crosswalk header is genuinely absent.
    sense_maps: dict[str, dict[str, dict]] = defaultdict(dict)
    current_lemma: str | None = None
    inside_map = False
    for line in text.splitlines():
        header = re.search(r"senses\s*[, ]\s*([A-Za-z0-9_-]+)\s*:", line, re.I)
        if header:
            current_lemma = header.group(1).casefold()
            inside_map = False
            continue
        if current_lemma is None:
            continue
        if "masc_sense_id" in line.casefold() and "wn_sensenum" in line.casefold():
            inside_map = True
            continue
        if not inside_map:
            continue
        stripped = line.strip()
        if not stripped or line.lstrip().startswith("#"):
            continue
        # README tables use a dashed ASCII rule beneath their column header.
        # It is formatting, not the end of the current lemma's inventory.
        if all(ch in "|+-_=*:/ \t" for ch in stripped):
            continue
        row = _readme_fields(line)
        if len(row) >= 2 and re.fullmatch(r"\d+", row[0]) and re.fullmatch(r"\d+", row[1]):
            source_id, wn_id = row[0], row[1]
            display = row[2] if len(row) >= 3 else ""
            sense_maps[current_lemma][source_id] = {
                "wordnet_sense_number": wn_id,
                "display_label": display,
                "label_kind": (
                    "collocation" if source_id == "999" or display.casefold() == "glob"
                    else "wordnet_sense" if wn_id.isdigit()
                    else _label_kind(display)
                ),
            }
        else:
            inside_map = False
    return annotators, dict(sense_maps)


def _sentence_index_catalog(files: dict[str, bytes]) -> tuple[dict, dict]:
    """Load sentence-index rows for in-process joins without exporting their text."""
    catalog = {}
    diagnostics = Counter()
    pattern = re.compile(r"^(round\d+(?:\.\d+)?)-(.+)-sentences\.txt$", re.I)
    for path, raw in files.items():
        match = pattern.fullmatch(PurePosixPath(path).name)
        if not match:
            continue
        round_id, lemma = match.group(1).casefold(), match.group(2).casefold()
        path_round = re.search(r"/(round\d+(?:\.\d+)?)/", path, re.I)
        if path_round and path_round.group(1).casefold() != round_id:
            diagnostics["sentence_index_round_path_mismatches"] += 1
            continue
        try:
            decoded = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            diagnostics["sentence_index_decode_failures"] += 1
            continue
        rows = [line.rstrip("\r\n") for line in decoded.splitlines()]
        key = (round_id, lemma)
        if key in catalog:
            diagnostics["duplicate_sentence_index_files"] += 1
            continue
        catalog[key] = {"path": path, "round": round_id, "lemma": lemma, "rows": rows}
        diagnostics["sentence_index_files_loaded"] += 1
        diagnostics["sentence_index_rows_loaded"] += len(rows)
    return catalog, dict(diagnostics)


def _sentence_index_for_table(
    catalog: dict, round_id: str, lemma: str, expected_rows: int, diagnostics: Counter,
    *, table_rows: list[list[str]] | None = None, item_column: bool = False,
) -> dict | None:
    """Join by ordinal only after strict row-count and row-identity-shape checks."""
    entry = catalog.get((round_id.casefold(), lemma.casefold()))
    if entry is None:
        diagnostics["tables_without_sentence_index"] += 1
        return None
    if len(entry["rows"]) != expected_rows:
        diagnostics["table_sentence_index_row_count_mismatches"] += 1
        return None
    if any(not row.strip() for row in entry["rows"]):
        diagnostics["sentence_index_blank_rows"] += 1
        return None
    if table_rows is not None:
        if len(table_rows) != expected_rows or not table_rows:
            diagnostics["table_sentence_index_row_structure_mismatches"] += 1
            return None
        widths = {len(row) for row in table_rows}
        if len(widths) != 1 or 0 in widths:
            diagnostics["table_sentence_index_row_structure_mismatches"] += 1
            return None
        if not item_column:
            # Matching row counts and widths only establish shape compatibility.
            # Without an explicit sequential item ID, an insertion/deletion or
            # reordered row cannot be detected, so do not attach sentence text.
            diagnostics["sentence_index_missing_explicit_item_ids"] += 1
            return None
        ids = [row[0].strip() for row in table_rows]
        expected_ids = [str(index) for index in range(1, expected_rows + 1)]
        if ids != expected_ids:
            diagnostics["table_sentence_index_item_id_mismatches"] += 1
            return None
    diagnostics["tables_joined_to_sentence_index"] += 1
    return entry


def _sentence_index_fields(entry: dict, ordinal: int) -> dict:
    record = entry["rows"][ordinal - 1]
    return {
        "sentence_index_file": entry["path"],
        "sentence_index_ordinal": ordinal,
        "sentence_index_record": record,
        "sentence_context_ref": (
            _hash("MASC-IAA-context", entry["round"], entry["lemma"], ordinal, record)
            if record.strip() else None
        ),
    }


def _normalize_sense_label(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value).casefold()
    return " ".join(normalized.split())


def _sense_value_parts(raw_value: str, sense_map: dict[str, dict]) -> list[str]:
    """Split only explicit or inventory-resolvable sets, never gloss commas."""
    value = raw_value.strip()
    if not value:
        return []
    wrapped = (
        len(value) >= 2
        and ((value[0], value[-1]) in {("{", "}"), ("[", "]")})
    )
    parts = [item.strip() for item in re.split(r"[,;]", value.strip("{}[]")) if item.strip()]
    if wrapped:
        return parts
    if len(parts) > 1 and all(part in sense_map for part in parts):
        return parts
    return [value]


def _gloss_sense_index(sense_map: dict[str, dict]) -> dict[str, list[str]]:
    index: dict[str, set[str]] = defaultdict(set)
    for item in sense_map.values():
        gloss = str(item.get("display_label", "")).strip()
        number = str(item.get("wordnet_sense_number", "")).strip()
        if gloss and number and item.get("label_kind") != "collocation":
            index[_normalize_sense_label(gloss)].add(number)
    return {key: sorted(values) for key, values in index.items()}


def _mapped_labels(raw_value: str, sense_map: dict[str, dict]) -> tuple[list[str], list[str]]:
    values = _sense_value_parts(raw_value, sense_map)
    gloss_index = _gloss_sense_index(sense_map)
    labels, kinds = [], []
    for value in values:
        mapped = sense_map.get(value)
        if mapped:
            labels.append(mapped["wordnet_sense_number"])
            kinds.append(mapped["label_kind"])
            continue
        gloss_matches = gloss_index.get(_normalize_sense_label(value), [])
        if gloss_matches:
            labels.extend(gloss_matches)
            kinds.extend(["wordnet_sense"] * len(gloss_matches))
            continue
        labels.append(value)
        raw_kind = _label_kind(value)
        shape = _sense_value_shape(value)
        # Numeric MASC IDs remain untrusted without an exact round+lemma
        # inventory entry. Free-text glosses get a distinct unresolved kind;
        # neither is promoted to a WordNet sense by appearance alone.
        if shape in {"integer_id", "decimal_id"}:
            raw_kind = "unmapped_source_sense_id"
        elif raw_kind == "wordnet_sense_or_unmapped_code":
            raw_kind = (
                "unmapped_sense_label" if shape == "free_text_label"
                else "unmapped_sense_code"
            )
        kinds.append(raw_kind)
    return labels, kinds

def _sense_mapping_status(raw_value: str, sense_map: dict[str, dict]) -> str:
    """Classify coverage without collapsing duplicate-gloss ambiguity into success."""
    if not sense_map:
        return "no_round_inventory"
    values = _sense_value_parts(raw_value, sense_map)
    if not values:
        return "unmapped"
    gloss_index = _gloss_sense_index(sense_map)
    matched = 0
    ambiguous = 0
    unresolved = 0
    explicit_only = True
    for value in values:
        if value in sense_map:
            if sense_map[value].get("label_kind") == "collocation":
                continue
            matched += 1
            explicit_only = False
            continue
        candidates = gloss_index.get(_normalize_sense_label(value), [])
        if len(candidates) > 1:
            ambiguous += 1
            explicit_only = False
        elif len(candidates) == 1:
            matched += 1
            explicit_only = False
        elif _label_kind(value).startswith("explicit_") or _label_kind(value) == "collocation":
            continue
        else:
            unresolved += 1
            explicit_only = False
    if ambiguous:
        return "ambiguous" if not unresolved else "partially_mapped_ambiguous"
    if unresolved and matched:
        return "partially_mapped"
    if unresolved:
        return "unmapped"
    if matched:
        return "mapped"
    return "explicit_non_sense" if explicit_only else "unmapped"


def _masi(left: tuple[str, ...], right: tuple[str, ...]) -> float:
    a, b = set(left), set(right)
    if not a and not b:
        return 1.0
    overlap = a & b
    if not overlap:
        modifier = 0.0
    elif a == b:
        modifier = 1.0
    elif a <= b or b <= a:
        modifier = 2.0 / 3.0
    else:
        modifier = 1.0 / 3.0
    return len(overlap) / len(a | b) * modifier if a or b else 1.0


def _parse_iaa(files: dict[str, bytes]) -> dict:
    votes, metrics, diagnostics = [], [], Counter()
    sentence_indexes, sentence_index_load_diagnostics = _sentence_index_catalog(files)
    sentence_index_join_diagnostics = Counter()
    special, masi_scores = Counter(), []
    sense_mapping_statuses = Counter()
    masi_exact = masi_disjoint = 0
    table_files = Counter()
    for path, raw in files.items():
        low, name = path.casefold(), PurePosixPath(path).name
        if "/data/iaa/" not in low:
            continue
        match = re.search(r"/(round\d+(?:\.\d+)?)/", low)
        if not match:
            continue
        round_id, round_dir = match.group(1), path[:match.end() - 1]
        raters, maps_by_lemma = _readme_metadata(files, round_dir)
        if name.casefold().startswith("readme") or name.casefold().endswith("-sentences.txt"):
            continue
        text = raw.decode("utf-8-sig", errors="replace")
        lemma = _iaa_lemma(path)
        sense_map = maps_by_lemma.get(lemma.casefold(), {})

        if ".alpha-scores." in low:
            before = len(metrics)
            for line in text.splitlines():
                row = _fields(line)
                if len(row) >= 2:
                    nums = [float(x) for x in row[1:] if re.fullmatch(r"[-+]?\d+(?:\.\d+)?", x)]
                    if nums:
                        metrics.append({"round": round_id, "lemma_or_label": row[0], "values": nums})
            diagnostics["alpha_metric_rows"] += len(metrics) - before
            continue

        if ".masi." in low:
            ids = raters if len(raters) == 2 else ["rater_slot_1", "rater_slot_2"]
            seen = 0
            masi_rows = [
                (line_number, _fields(line))
                for line_number, line in enumerate(text.splitlines(), 1)
                if line.strip()
            ]
            sentence_entry = _sentence_index_for_table(
                sentence_indexes, round_id, lemma, len(masi_rows),
                sentence_index_join_diagnostics,
                table_rows=[row for _, row in masi_rows], item_column=True,
            )
            for item_ordinal, (index, row) in enumerate(masi_rows, 1):
                if len(row) < 3:
                    diagnostics["masi_rows_skipped"] += 1
                    continue
                left, left_kinds = _mapped_labels(row[-2], sense_map)
                right, right_kinds = _mapped_labels(row[-1], sense_map)
                left_status = _sense_mapping_status(row[-2], sense_map)
                right_status = _sense_mapping_status(row[-1], sense_map)
                sense_mapping_statuses[left_status] += 1
                sense_mapping_statuses[right_status] += 1
                if not left or not right:
                    diagnostics["masi_rows_with_missing_vote"] += 1
                    continue
                left_set, right_set = tuple(sorted(set(left))), tuple(sorted(set(right)))
                score = _masi(left_set, right_set)
                masi_scores.append(score)
                masi_exact += left_set == right_set
                masi_disjoint += not bool(set(left_set) & set(right_set))
                item_id = row[0] or str(index)
                occurrence = _hash("MASC-IAA-MASI", round_id, lemma, item_id)
                for rater, labels, kinds in zip(ids, (left, right), (left_kinds, right_kinds)):
                    label_kind = "set_valued_wordnet_senses" if len(labels) > 1 else kinds[0]
                    if any(x.startswith("explicit_") for x in kinds):
                        special.update(x for x in kinds if x.startswith("explicit_"))
                    vote = {
                        "occurrence_id": occurrence, "annotator_id": rater,
                        "label_set": sorted(set(labels)), "label_kind": label_kind,
                        "source_path": path, "lemma": lemma, "round": round_id,
                        "item_index": item_ordinal, "rater_identity_linked": len(raters) == 2,
                        "sense_mapping_status": (
                            left_status if rater == ids[0] else right_status
                        ),
                    }
                    if sentence_entry is not None:
                        vote.update(_sentence_index_fields(sentence_entry, item_ordinal))
                        sentence_index_join_diagnostics["votes_joined_to_sentence_index"] += 1
                    votes.append(vote)
                seen += 1
            diagnostics["masi_rows_seen"] += seen + diagnostics["masi_rows_skipped"]
            continue

        if not (low.endswith(".txt") or re.search(r"\.\d+ann\.", low)):
            continue
        suffix = re.search(r"\.(\d+)ann\.", low)
        rows = [(i, _fields(line)) for i, line in enumerate(text.splitlines(), 1) if line.strip()]
        if not rows:
            continue
        requested = int(suffix.group(1)) if suffix else len(raters)
        width = len(rows[0][1])
        header_ids = []
        first = rows[0][1]
        if first and all(re.fullmatch(r"\d{2,4}", value) for value in first):
            known = set(raters)
            matches_known = bool(known) and set(first).issubset(known)
            plausible_ids = all(int(value) >= 50 for value in first)
            expected_header_width = requested == 0 or len(first) == requested or matches_known
            if expected_header_width and (matches_known or (not known and plausible_ids)):
                header_ids = first
                rows = rows[1:]
                width = len(rows[0][1]) if rows else 0
        item_column = bool(
            width and ((header_ids and width == len(header_ids) + 1)
                       or (not header_ids and requested and width == requested + 1))
        )
        vote_width = width - 1 if item_column else width
        if vote_width <= 0:
            diagnostics["bad_width_tables"] += 1
            continue
        linked = bool(header_ids) or (len(raters) == vote_width and bool(raters))
        rater_ids = header_ids if header_ids else (
            raters if linked else [f"rater_slot_{i+1}" for i in range(vote_width)]
        )
        table_files[round_id] += 1
        sentence_entry = _sentence_index_for_table(
            sentence_indexes, round_id, lemma, len(rows),
            sentence_index_join_diagnostics,
            table_rows=[row for _, row in rows], item_column=item_column,
        )
        for item_ordinal, (line_no, row) in enumerate(rows, 1):
            if len(row) != width:
                diagnostics["wrong_width_rows"] += 1
                continue
            item_id = row[0] if item_column else str(item_ordinal)
            labels = row[1:] if item_column else row
            occurrence = _hash("MASC-IAA", round_id, lemma, item_id)
            for rater, raw_label in zip(rater_ids, labels):
                if raw_label.strip() in {"", "_", "-"}:
                    diagnostics["missing_vote_cells"] += 1
                    continue
                mapped_labels, kinds = _mapped_labels(raw_label, sense_map)
                mapping_status = _sense_mapping_status(raw_label, sense_map)
                sense_mapping_statuses[mapping_status] += 1
                if not mapped_labels:
                    diagnostics["unparsed_vote_cells"] += 1
                    continue
                for kind in kinds:
                    if kind.startswith("explicit_"):
                        special[kind] += 1
                    elif kind == "collocation":
                        special["collocation"] += 1
                vote = {
                    "occurrence_id": occurrence, "annotator_id": rater,
                    "label_set": sorted(set(mapped_labels)),
                    "label_kind": "set_valued_wordnet_senses" if len(mapped_labels) > 1 else kinds[0],
                    "raw_masc_sense_ids": [x.strip() for x in re.split(r"[,;]", raw_label.strip().strip("{}[]")) if x.strip()],
                    "source_path": path, "lemma": lemma, "round": round_id,
                    "item_index": item_ordinal, "rater_identity_linked": linked,
                    "sense_mapping_status": mapping_status,
                }
                if sentence_entry is not None:
                    vote.update(_sentence_index_fields(sentence_entry, item_ordinal))
                    sentence_index_join_diagnostics["votes_joined_to_sentence_index"] += 1
                votes.append(vote)
        diagnostics["table_files_parsed"] += 1

    by_item: dict[str, list[dict]] = defaultdict(list)
    for vote in votes:
        by_item[vote["occurrence_id"]].append(vote)
    outcomes = Counter()
    for group in by_item.values():
        labels = [tuple(x["label_set"]) for x in group]
        if len(labels) > 1:
            if len(set(labels)) == 1:
                outcomes["unanimous"] += 1
            elif max(Counter(labels).values()) > 1:
                outcomes["majority_with_dissent"] += 1
            else:
                outcomes["tied_disagreement"] += 1
        elif labels:
            outcomes["single_judgment_only"] += 1
    return {
        "judgments": votes, "agreement_metrics": metrics, "diagnostics": dict(diagnostics),
        "special_label_counts": dict(special), "occurrence_outcomes": dict(outcomes),
        "unique_occurrences": len(by_item),
        "multi_judged_occurrences": sum(len(v) > 1 for v in by_item.values()),
        "masi_pair_count": len(masi_scores), "masi_exact_set_agreements": masi_exact,
        "masi_disjoint_set_pairs": masi_disjoint,
        "masi_similarity_mean": sum(masi_scores) / len(masi_scores) if masi_scores else None,
        "masi_distance_mean": 1 - sum(masi_scores) / len(masi_scores) if masi_scores else None,
        "iaa_files_by_round": dict(table_files),
        "rater_identity_linked_vote_count": sum(bool(x.get("rater_identity_linked")) for x in votes),
        "unlinked_rater_slot_vote_count": sum(not bool(x.get("rater_identity_linked")) for x in votes),
        "sense_mapping_status_counts": dict(sense_mapping_statuses),
        "sentence_index_diagnostics": {
            **sentence_index_load_diagnostics,
            **dict(sentence_index_join_diagnostics),
        },
    }


def load_archive(path: str) -> dict:
    """Return individual judgments for in-process evaluation.

    Structured per-file diagnostics are kept separate from numeric counters;
    annotation-slot maps must never be passed to Counter.update().
    """
    with zipfile.ZipFile(path) as archive:
        files = {
            item.filename: archive.read(item)
            for item in archive.infolist()
            if not item.is_dir() and "__MACOSX/" not in item.filename
            and not PurePosixPath(item.filename).name.startswith("._")
        }
    xml_votes = []
    xml_diag: Counter[str] = Counter()
    xml_slot_counts: Counter[str] = Counter()
    xml_sense_shapes: Counter[str] = Counter()
    xml_mapping_counts: Counter[str] = Counter()
    xml_file_summaries = []
    round_sense_maps: dict[str, dict[str, dict]] = {}
    round_sense_map_diagnostics: dict[str, dict] = {}
    failures = []
    xml_files = [
        (name, raw) for name, raw in files.items()
        if name.casefold().endswith("-wn.xml")
        and "/data/full_set/" in name.casefold()
    ]
    xml_lemmas_by_round: dict[str, set[str]] = defaultdict(set)
    for xml_name, _ in xml_files:
        xml_lemmas_by_round[_round(xml_name)].add(_lemma(xml_name).casefold())
    for name, raw in xml_files:
        try:
            round_id = _round(name)
            if round_id not in round_sense_maps:
                round_dir = f"masc_wordsense/data/IAA/{round_id}"
                readme_path = _find_round_readme(files, round_dir)
                _, maps_by_lemma = _readme_metadata(files, round_dir)
                round_sense_maps[round_id] = maps_by_lemma
                round_sense_map_diagnostics[round_id] = {
                    "readme_found": readme_path is not None,
                    "readme_file": PurePosixPath(readme_path).name if readme_path else None,
                    "inventory_lemma_count": len(maps_by_lemma),
                    "inventory_entry_count": sum(
                        len({entry.get("wordnet_sense_number") for entry in entries.values()})
                        for entries in maps_by_lemma.values()
                    ),
                    "xml_files_seen": 0,
                    "xml_lemmas_with_inventory": 0,
                    "xml_lemmas_without_inventory": 0,
                    "xml_lemma_keys": sorted(xml_lemmas_by_round[round_id]),
                    "inventory_lemma_keys": sorted(maps_by_lemma),
                    "xml_lemma_match_mode_counts": {},
                    "mapping_status_counts": {},
                    "readme_structure": _readme_structure_diagnostics(files, round_dir),
                }
            xml_lemma = _lemma(name).casefold()
            sense_map, lemma_match_mode = _select_sense_inventory(
                round_sense_maps[round_id],
                xml_lemma,
                xml_lemmas_by_round[round_id],
            )
            round_diag = round_sense_map_diagnostics[round_id]
            round_diag["xml_files_seen"] += 1
            round_diag["xml_lemma_match_mode_counts"][lemma_match_mode] = (
                round_diag["xml_lemma_match_mode_counts"].get(lemma_match_mode, 0) + 1
            )
            if sense_map:
                round_diag["xml_lemmas_with_inventory"] += 1
            else:
                round_diag["xml_lemmas_without_inventory"] += 1
            result = parse_graf_wordnet_xml(
                raw, source_path=name, sense_map=sense_map
            )
            votes = result["judgments"]
            xml_votes.extend(votes)
            for status, count in result["diagnostics"].get("sense_mapping_status_counts", {}).items():
                round_diag["mapping_status_counts"][status] = (
                    round_diag["mapping_status_counts"].get(status, 0) + int(count)
                )
            numeric_diagnostics = {}
            structured_diagnostics = {}
            for key, value in result["diagnostics"].items():
                if isinstance(value, bool):
                    numeric_diagnostics[key] = int(value)
                elif isinstance(value, int):
                    numeric_diagnostics[key] = value
                    xml_diag[key] += value
                elif key == "annotation_slot_counts" and isinstance(value, dict):
                    xml_slot_counts.update({
                        str(slot): int(count)
                        for slot, count in value.items()
                        if isinstance(count, int) and not isinstance(count, bool)
                    })
                    structured_diagnostics[key] = value
                elif key == "sense_value_shape_counts" and isinstance(value, dict):
                    xml_sense_shapes.update({
                        str(shape): int(count)
                        for shape, count in value.items()
                        if isinstance(count, int) and not isinstance(count, bool)
                    })
                    structured_diagnostics[key] = value
                elif key == "sense_mapping_status_counts" and isinstance(value, dict):
                    xml_mapping_counts.update({
                        str(status): int(count)
                        for status, count in value.items()
                        if isinstance(count, int) and not isinstance(count, bool)
                    })
                    structured_diagnostics[key] = value
                else:
                    structured_diagnostics[key] = value
            xml_file_summaries.append({
                "path": name,
                "judgment_count": len(votes),
                "numeric_diagnostics": numeric_diagnostics,
                "structured_diagnostics": structured_diagnostics,
            })
        except (ET.ParseError, ValueError, UnicodeError) as exc:
            failures.append({"path": name, "error_type": type(exc).__name__})
    iaa = _parse_iaa(files)
    return {
        "xml_judgments": xml_votes, "iaa_judgments": iaa["judgments"],
        "agreement_metrics": iaa["agreement_metrics"], "iaa": iaa,
        "xml_files_seen": len(xml_files), "xml_files_failed": failures,
        "xml_diagnostics": dict(xml_diag),
        "xml_annotation_slot_counts": dict(xml_slot_counts),
        "xml_sense_value_shape_counts": dict(xml_sense_shapes),
        "xml_sense_mapping_status_counts": dict(xml_mapping_counts),
        "xml_sense_inventory_diagnostics": round_sense_map_diagnostics,
        "xml_file_summaries": xml_file_summaries,
    }


def _vote_summary(votes: list[dict]) -> dict:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for vote in votes:
        grouped[vote["occurrence_id"]].append(vote)
    outcomes = Counter()
    for group in grouped.values():
        labels = [tuple(x.get("label_set", [])) for x in group]
        if len(labels) > 1:
            if len(set(labels)) == 1:
                outcomes["unanimous"] += 1
            elif max(Counter(labels).values()) > 1:
                outcomes["majority_with_dissent"] += 1
            else:
                outcomes["tied_disagreement"] += 1
        elif labels:
            outcomes["single_judgment_only"] += 1
    return {
        "judgment_count": len(votes), "unique_occurrence_count": len(grouped),
        "annotator_count": len({x["annotator_id"] for x in votes}),
        "label_kind_counts": dict(Counter(x["label_kind"] for x in votes)),
        "occurrence_outcomes": dict(outcomes),
        "judgments_without_source_character_span": sum(x.get("start") is None for x in votes),
    }


def parse_archive(path: str) -> dict:
    loaded = load_archive(path)
    iaa = loaded["iaa"]
    return {
        "schema": SCHEMA, "raw_text_exported": False, "raw_judgments_exported": False,
        "xml_wordnet": {
            **_vote_summary(loaded["xml_judgments"]),
            "files_seen": loaded["xml_files_seen"], "files_failed": loaded["xml_files_failed"],
            "diagnostics": loaded["xml_diagnostics"],
            "annotation_slot_counts": loaded["xml_annotation_slot_counts"],
            "sense_value_shape_counts": loaded["xml_sense_value_shape_counts"],
            "sense_mapping_status_counts": loaded["xml_sense_mapping_status_counts"],
            "sense_inventory_diagnostics": loaded["xml_sense_inventory_diagnostics"],
            "file_summary_count": len(loaded["xml_file_summaries"]),
            "files_with_judgments": sum(1 for x in loaded["xml_file_summaries"] if x["judgment_count"]),
            "files_without_judgments": sum(1 for x in loaded["xml_file_summaries"] if not x["judgment_count"]),
        },
        "iaa": {k: v for k, v in iaa.items() if k not in {"judgments"}},
        "agreement_metric_note": (
            "Source-reported alpha metrics and computed round-5 MASI comparisons "
            "remain distinct from individual vote records."
        ),
        "interpretation_note": (
            "Ties and dissent are disagreement outcomes, not source-annotated abstentions. "
            "Missing votes are not converted to unresolved labels. Round- and lemma-specific "
            "sense inventories are applied to both XML and IAA votes when available; labels "
            "without a confirmed inventory mapping remain explicitly unmapped. Sentence-index "
            "rows are joined only when row counts match and the IAA table contains explicit "
            "sequential item IDs proving row identity; shape-compatible ordinal-only joins are "
            "rejected. Joined text is retained only in the in-process loader, never in the report."
        ),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", required=True)
    ap.add_argument("--report", required=True)
    args = ap.parse_args()
    report = parse_archive(args.archive)
    with open(args.report, "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps({
        "schema": report["schema"],
        "xml_wordnet": {k: report["xml_wordnet"][k] for k in (
            "judgment_count", "unique_occurrence_count", "annotator_count",
            "occurrence_outcomes", "files_seen", "files_failed", "diagnostics",
            "sense_mapping_status_counts"
        )},
        "iaa": {k: report["iaa"].get(k) for k in (
            "unique_occurrences", "multi_judged_occurrences", "occurrence_outcomes",
            "special_label_counts", "masi_pair_count", "masi_similarity_mean",
            "masi_distance_mean", "agreement_metrics", "iaa_files_by_round",
            "diagnostics", "rater_identity_linked_vote_count",
            "unlinked_rater_slot_vote_count"
        )},
        "raw_text_exported": False, "raw_judgments_exported": False,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
