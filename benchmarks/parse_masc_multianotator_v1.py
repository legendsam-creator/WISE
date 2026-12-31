"""MASC WordNet GrAF and inter-annotator agreement parser.

Individual votes are available through load_archive() for in-process WISE
experiments. The CLI report is aggregate-only: no source sentence text or raw
annotation rows are written to disk.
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


def _value(element: ET.Element) -> str | None:
    attrs = _attrs(element)
    for key in ("value", "val", "v"):
        if key in attrs:
            return attrs[key].strip()
    values = []
    for child in element.iter():
        if child is element:
            continue
        child_attrs = _attrs(child)
        found = child_attrs.get("value") or child_attrs.get("val")
        if found is not None:
            values.append(found.strip())
        elif child.text and child.text.strip():
            values.append(child.text.strip())
    if not values and element.text and element.text.strip():
        values.append(element.text.strip())
    return " ".join(values) if values else None


def _features(node: ET.Element) -> dict[str, list[str]]:
    result: dict[str, list[str]] = defaultdict(list)
    for element in node.iter():
        if _local(element.tag) not in {"f", "feature"}:
            continue
        attrs = _attrs(element)
        name, value = attrs.get("name") or attrs.get("key"), _value(element)
        if name and value is not None:
            result[name.casefold()].append(value)
    return dict(result)


def _first(features: dict[str, list[str]], *names: str) -> str | None:
    for name in names:
        values = features.get(name.casefold(), [])
        if values:
            return values[0]
    return None


def _span(value: str | None) -> tuple[int, int] | None:
    if value is None:
        return None
    nums = re.findall(r"\d+", value)
    if len(nums) >= 2 and int(nums[1]) >= int(nums[0]):
        return int(nums[0]), int(nums[1])
    return None


def _hash(*parts: object) -> str:
    payload = json.dumps(parts, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def _round(path: str) -> str:
    match = re.search(r"round(\d+(?:\.\d+)?)", path, re.I)
    return f"round{match.group(1)}" if match else "unknown"


def _lemma(path: str) -> str:
    stem = PurePosixPath(path).stem
    return re.sub(r"-(?:p-wn|wn|s|p)$", "", stem, flags=re.I)


def _label_kind(value: str) -> str:
    value = re.sub(r"\s+", " ", value.strip().casefold())
    if value in _SPECIAL:
        return _SPECIAL[value]
    if value in {"", "_", "-", "na", "n/a", "null"}:
        return "missing_annotation"
    if value == "999":
        return "collocation_code"
    return "wordnet_sense_or_unmapped_code"


def parse_graf_wordnet_xml(raw: bytes, *, source_path: str) -> dict:
    """Read annotator/sense features and resolve node-to-region spans."""
    root = ET.fromstring(raw)
    regions: dict[str, tuple[int, int]] = {}
    for element in root.iter():
        if _local(element.tag) != "region":
            continue
        rid, attrs = _element_id(element), _attrs(element)
        span = _span(attrs.get("anchors")) or _span(
            f"{attrs.get('start', '')} {attrs.get('end', '')}"
        )
        if rid and span:
            regions[rid.lstrip("#")] = span

    nodes = {
        _element_id(element)
        for element in root.iter()
        if _local(element.tag) == "node" and _element_id(element)
    }
    node_regions: dict[str, list[str]] = defaultdict(list)
    for element in root.iter():
        if _local(element.tag) not in {"link", "edge"}:
            continue
        attrs = _attrs(element)
        refs = []
        for key in ("targets", "target", "from", "to", "source", "dest"):
            refs.extend(x.lstrip("#") for x in re.split(r"[\s,]+", attrs.get(key, "")) if x)
        for node_id in (x for x in refs if x in nodes):
            node_regions[node_id].extend(x for x in refs if x in regions)

    votes, diagnostics, feature_shapes, slot_counts = [], Counter(), defaultdict(Counter), Counter()
    for node_no, node in enumerate((x for x in root.iter() if _local(x.tag) == "node"), 1):
        diagnostics["nodes_seen"] += 1
        node_id = _element_id(node) or f"node-{node_no}"
        features = _features(node)
        for name, values in features.items():
            if name.startswith("annotation"):
                slot_counts[name] += len(values)
            if name in {"annotator", "sense", "path", "orig-start", "orig-end"} or name.startswith("annotation"):
                for item in values:
                    kind = "numeric" if re.fullmatch(r"\d+(?:\.\d+)?", item.strip()) else (
                        "compact_label_or_id" if re.fullmatch(r"[A-Za-z0-9_.:%-]{1,96}", item.strip())
                        else "redacted_non_label_text"
                    )
                    feature_shapes[name][kind] += 1
        sense, annotator = _first(features, "sense", "wn-sense", "wordnet-sense"), _first(features, "annotator", "annotator-id", "rater")
        if sense is None:
            diagnostics["nodes_without_sense_feature"] += 1
            continue
        if annotator is None:
            diagnostics["sense_nodes_without_annotator"] += 1
            continue
        span = _span(_first(features, "orig-start", "start") or "")
        end = _first(features, "orig-end", "end")
        if span is None and end is not None:
            start = _first(features, "orig-start", "start")
            try:
                a, b = int(start), int(end)
                if b >= a:
                    span = (a, b)
            except (TypeError, ValueError):
                pass
        if span is None:
            linked = [regions[x] for x in node_regions.get(node_id, []) if x in regions]
            if linked:
                span = linked[0]
        if span is None:
            diagnostics["judgments_without_span"] += 1
        source_doc = _first(features, "path", "orig-text-location") or source_path
        lemma = _lemma(source_path)
        occurrence = _hash("MASC-WN", source_doc, span, lemma) if span else _hash("MASC-WN-node", source_path, node_id)
        votes.append({
            "occurrence_id": occurrence, "annotator_id": annotator, "label_set": [sense],
            "label_kind": _label_kind(sense), "source_path": source_path,
            "source_document_ref": _hash("MASC-document", source_doc), "lemma": lemma,
            "round": _round(source_path), "start": span[0] if span else None,
            "end": span[1] if span else None,
        })
        diagnostics["judgments_emitted"] += 1
    return {
        "judgments": votes, "diagnostics": dict(diagnostics),
        "feature_value_classes": {k: dict(v) for k, v in feature_shapes.items()},
        "annotation_slot_counts": dict(slot_counts), "region_count": len(regions),
        "node_region_link_count": sum(map(len, node_regions.values())),
    }


def _fields(line: str) -> list[str]:
    value = line.strip()
    if not value:
        return []
    return [x.strip() for x in (value.split("\t") if "\t" in value else value.split("|"))] if ("\t" in value or "|" in value) else re.split(r"\s+", value)


def _readme(files: dict[str, bytes], round_dir: str) -> list[str]:
    name = next((p for p in files if p.casefold().startswith(round_dir.casefold() + "/") and PurePosixPath(p).name.casefold().startswith("readme.data.")), None)
    if not name:
        return []
    text = files[name].decode("utf-8-sig", errors="replace")
    for line in text.splitlines():
        match = re.search(r"annotators\s*:\s*(.+)", line, re.I)
        if match:
            return re.findall(r"\d+", match.group(1))
    return []


def _vote_set(value: str) -> tuple[str, ...]:
    value = value.strip().strip("{}")
    if not value or value in {"_", "-"}:
        return ()
    if "," in value or ";" in value:
        return tuple(sorted({x.strip() for x in re.split(r"[,;]", value) if x.strip()}))
    return (value,)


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
    special, masi_scores, masi_exact, masi_disjoint = Counter(), [], 0, 0
    table_files = Counter()
    for path, raw in files.items():
        low, name = path.casefold(), PurePosixPath(path).name
        if "/data/iaa/" not in low:
            continue
        match = re.search(r"/(round\d+(?:\.\d+)?)/", low)
        if not match:
            continue
        round_id, round_dir = match.group(1), path[:match.end() - 1]
        raters = _readme(files, round_dir)
        if name.casefold().startswith("readme") or name.casefold().endswith("-sentences.txt"):
            continue
        text = raw.decode("utf-8-sig", errors="replace")
        if ".alpha-scores." in low:
            metric_start = len(metrics)
            for line in text.splitlines():
                row = _fields(line)
                if len(row) >= 2:
                    nums = [float(x) for x in row[1:] if re.fullmatch(r"[-+]?\d+(?:\.\d+)?", x)]
                    if nums:
                        metrics.append({"round": round_id, "lemma_or_label": row[0], "values": nums})
            diagnostics["alpha_metric_rows"] += len(metrics) - metric_start
            continue
        if ".masi." in low:
            lemma = name.split(".masi", 1)[0]
            ids = raters if len(raters) == 2 else ["rater_slot_1", "rater_slot_2"]
            for index, line in enumerate(text.splitlines(), 1):
                row = _fields(line)
                if len(row) < 3:
                    diagnostics["masi_rows_skipped"] += 1
                    continue
                left, right = _vote_set(row[-2]), _vote_set(row[-1])
                if not left or not right:
                    diagnostics["masi_rows_with_missing_vote"] += 1
                    continue
                score = _masi(left, right)
                masi_scores.append(score)
                masi_exact += left == right
                masi_disjoint += not bool(set(left) & set(right))
                item_id = row[0] or str(index)
                for rater, labels in zip(ids, (left, right)):
                    votes.append({"occurrence_id": _hash("MASC-IAA-MASI", round_id, lemma, item_id), "annotator_id": rater,
                                  "label_set": list(labels), "label_kind": "set_valued_wordnet_senses", "source_path": path,
                                  "lemma": lemma, "round": round_id, "item_index": index})
            diagnostics["masi_rows_seen"] += len(text.splitlines())
            continue
        if not (low.endswith(".txt") or re.search(r"\.\d+ann\.", low)):
            continue
        suffix = re.search(r"\.(\d+)ann\.", low)
        rows = [(i, _fields(line)) for i, line in enumerate(text.splitlines(), 1) if line.strip()]
        if not rows:
            continue
        requested = int(suffix.group(1)) if suffix else len(raters)
        width = len(rows[0][1])
        # The README format starts with the annotator IDs, followed by one row
        # per item. Round 2.1 has no round-specific README, so the numeric
        # annotator header itself is also accepted as the identity source.
        header_ids = []
        first = rows[0][1]
        if first and all(re.fullmatch(r"\d{2,4}", value) for value in first):
            known = set(raters)
            matches_known = bool(known) and set(first).issubset(known)
            plausible_ids = all(int(value) >= 50 for value in first)
            expected_header_width = (requested == 0 or len(first) == requested or matches_known)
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
        rater_ids = header_ids if header_ids else (raters if linked else [f"rater_slot_{i+1}" for i in range(vote_width)])
        lemma = re.sub(r"\.\d+ann$", "", PurePosixPath(name).stem, flags=re.I)
        table_files[round_id] += 1
        for line_no, row in rows:
            if len(row) != width:
                diagnostics["wrong_width_rows"] += 1
                continue
            item_id = row[0] if item_column else str(line_no)
            labels = row[1:] if item_column else row
            occurrence = _hash("MASC-IAA", round_id, lemma, item_id)
            for rater, raw_label in zip(rater_ids, labels):
                label_set = _vote_set(raw_label)
                if not label_set:
                    diagnostics["missing_vote_cells"] += 1
                    continue
                for label in label_set:
                    kind = _label_kind(label)
                    if kind.startswith("explicit_"):
                        special[kind] += 1
                votes.append({"occurrence_id": occurrence, "annotator_id": rater, "label_set": list(label_set),
                              "label_kind": "set_valued_wordnet_senses" if len(label_set) > 1 else _label_kind(label_set[0]),
                              "source_path": path, "lemma": lemma, "round": round_id,
                              "item_index": line_no, "rater_identity_linked": linked})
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
    return {"judgments": votes, "agreement_metrics": metrics, "diagnostics": dict(diagnostics),
            "special_label_counts": dict(special), "occurrence_outcomes": dict(outcomes),
            "unique_occurrences": len(by_item), "multi_judged_occurrences": sum(len(v) > 1 for v in by_item.values()),
            "masi_pair_count": len(masi_scores), "masi_exact_set_agreements": masi_exact,
            "masi_disjoint_set_pairs": masi_disjoint,
            "masi_similarity_mean": sum(masi_scores) / len(masi_scores) if masi_scores else None,
            "masi_distance_mean": 1 - sum(masi_scores) / len(masi_scores) if masi_scores else None,
            "iaa_files_by_round": dict(table_files)}


def load_archive(path: str) -> dict:
    """Return individual human judgments for use inside WISE evaluation code."""
    with zipfile.ZipFile(path) as archive:
        files = {x.filename: archive.read(x) for x in archive.infolist() if not x.is_dir()
                 and "__MACOSX/" not in x.filename and not PurePosixPath(x.filename).name.startswith("._")}
    xml_votes, xml_diag, feature_shapes, slot_counts, failures = [], Counter(), defaultdict(Counter), Counter(), []
    xml_files = [(p, b) for p, b in files.items() if p.casefold().endswith("-wn.xml") and "/data/full_set/" in p.casefold()]
    for name, raw in xml_files:
        try:
            result = parse_graf_wordnet_xml(raw, source_path=name)
            xml_votes.extend(result["judgments"])
            xml_diag.update(result["diagnostics"])
            slot_counts.update(result["annotation_slot_counts"])
            for field, counts in result["feature_value_classes"].items():
                feature_shapes[field].update(counts)
        except (ET.ParseError, ValueError, UnicodeError) as exc:
            failures.append({"path": name, "error_type": type(exc).__name__})
    iaa = _parse_iaa(files)
    return {"xml_judgments": xml_votes, "iaa_judgments": iaa["judgments"],
            "agreement_metrics": iaa["agreement_metrics"], "iaa": iaa,
            "xml_files_seen": len(xml_files), "xml_files_failed": failures,
            "xml_diagnostics": dict(xml_diag), "xml_annotation_slot_counts": dict(slot_counts),
            "xml_feature_value_classes": {k: dict(v) for k, v in feature_shapes.items()}}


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
    return {"judgment_count": len(votes), "unique_occurrence_count": len(grouped),
            "annotator_count": len({x["annotator_id"] for x in votes}),
            "label_kind_counts": dict(Counter(x["label_kind"] for x in votes)),
            "occurrence_outcomes": dict(outcomes)}


def parse_archive(path: str) -> dict:
    loaded = load_archive(path)
    iaa = loaded["iaa"]
    return {"schema": SCHEMA, "raw_text_exported": False, "raw_judgments_exported": False,
            "xml_wordnet": {**_vote_summary(loaded["xml_judgments"]), "files_seen": loaded["xml_files_seen"],
                            "files_failed": loaded["xml_files_failed"], "diagnostics": loaded["xml_diagnostics"],
                            "annotation_slot_counts": loaded["xml_annotation_slot_counts"],
                            "feature_value_classes": loaded["xml_feature_value_classes"]},
            "iaa": {k: v for k, v in iaa.items() if k not in {"judgments"}},
            "agreement_metric_note": "Source-reported alpha metrics and computed round-5 MASI comparisons remain separate from individual vote records.",
            "interpretation_note": "Ties and dissent are disagreement outcomes, not source-annotated abstentions. Missing votes are not converted to unresolved labels."}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", required=True)
    ap.add_argument("--report", required=True)
    args = ap.parse_args()
    report = parse_archive(args.archive)
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(json.dumps({"schema": report["schema"], "xml_wordnet": {k: report["xml_wordnet"][k] for k in
        ("judgment_count", "unique_occurrence_count", "annotator_count", "occurrence_outcomes", "files_seen", "files_failed", "diagnostics")},
        "iaa": {k: report["iaa"].get(k) for k in ("unique_occurrences", "multi_judged_occurrences", "occurrence_outcomes",
        "special_label_counts", "masi_pair_count", "masi_similarity_mean", "masi_distance_mean", "agreement_metrics", "iaa_files_by_round", "diagnostics")},
        "raw_text_exported": False, "raw_judgments_exported": False}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
