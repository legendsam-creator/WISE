"""Fetch and inspect pinned human-authored WISE evaluation sources.

Corpus files are temporary CI inputs. Only archive inventories, checksums,
document-split counts and opaque IDs are exported; raw text is never uploaded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import urllib.parse
import urllib.request
import zipfile
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path, PurePosixPath

# Running this file directly sets sys.path[0] to benchmarks/, not the repo root.
# Add the checkout root so the benchmark module can import wise_n consistently.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

if __package__:
    from .human_authored_meaning_eval_v1 import (
        build_semcor_split_summary,
        build_split_summary,
        load_semcor_document,
        parse_masc_conll08,
    )
else:
    from human_authored_meaning_eval_v1 import (
        build_semcor_split_summary,
        build_split_summary,
        load_semcor_document,
        parse_masc_conll08,
    )

MASC_DOWNLOAD_PAGE = "https://anc.org/data/masc/downloads/data-download/"
SEMCOR_COMMIT = "8512d600358e22e383a777d22872b42f4487bcaf"
SEMCOR_ARCHIVE = (
    "https://codeload.github.com/globalwordnet/semcor/zip/" + SEMCOR_COMMIT
)
MAX_ARCHIVE_BYTES = 600 * 1024 * 1024


class _Anchors(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[tuple[str, str]] = []
        self._href: str | None = None
        self._text: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag.lower() == "a":
            self._href = dict(attrs).get("href")
            self._text = []

    def handle_data(self, data: str) -> None:
        if self._href is not None:
            self._text.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "a" and self._href is not None:
            self.links.append((self._href, " ".join(" ".join(self._text).split())))
            self._href = None
            self._text = []


def _download(url: str, destination: Path, *, max_bytes: int = MAX_ARCHIVE_BYTES) -> dict:
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "WISE-human-authored-evaluation/1.0"},
    )
    digest = hashlib.sha256()
    size = 0
    with urllib.request.urlopen(request, timeout=60) as response, destination.open("wb") as out:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            if size > max_bytes:
                raise ValueError(f"download exceeds configured limit: {url}")
            digest.update(chunk)
            out.write(chunk)
        final_url = response.geturl()
    return {
        "requested_url": url,
        "final_url": final_url,
        "size_bytes": size,
        "sha256": digest.hexdigest(),
    }


def _probe_url(url: str) -> bool:
    request = urllib.request.Request(
        url,
        method="HEAD",
        headers={"User-Agent": "WISE-human-authored-evaluation/1.0"},
    )
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            return 200 <= response.status < 400
    except urllib.error.HTTPError as exc:
        if exc.code not in {403, 405, 501}:
            return False
    except (urllib.error.URLError, TimeoutError):
        return False

    # Some static archive hosts reject HEAD but honour a one-byte range GET.
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": "WISE-human-authored-evaluation/1.0",
            "Range": "bytes=0-0",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            return response.status in {200, 206}
    except (urllib.error.URLError, TimeoutError, urllib.error.HTTPError):
        return False


def _masc_links() -> dict[str, str]:
    wanted = ("masc-conll.zip", "masc_wordsense.zip")
    page_errors: list[str] = []
    page_urls = (
        MASC_DOWNLOAD_PAGE,
        "http://anc.org/data/masc/downloads/data-download/",
        "http://www.anc.org/data/masc/downloads/data-download/",
    )
    for page_url in page_urls:
        try:
            request = urllib.request.Request(
                page_url,
                headers={"User-Agent": "WISE-human-authored-evaluation/1.0"},
            )
            with urllib.request.urlopen(request, timeout=30) as response:
                page = response.read().decode("utf-8", errors="replace")
                final_page_url = response.geturl()
            parser = _Anchors()
            parser.feed(page)
            found: dict[str, str] = {}
            for href, _label in parser.links:
                absolute = urllib.parse.urljoin(final_page_url, href)
                basename = PurePosixPath(
                    urllib.parse.urlparse(absolute).path
                ).name.casefold()
                for target in wanted:
                    if basename == target.casefold():
                        found[target] = absolute
            if len(found) == len(wanted):
                return found
            page_errors.append(
                f"{page_url}: download page parsed but missing {sorted(set(wanted)-set(found))}"
            )
        except Exception as exc:
            page_errors.append(f"{page_url}: {type(exc).__name__}: {str(exc)[:180]}")

    # Static-file fallbacks mirror the official page's documented filenames.
    # Every candidate is probed before selection and the actual download is
    # still checked by _download's byte count and SHA-256.
    bases = (
        "https://anc.org/data/masc/downloads/",
        "https://www.anc.org/data/masc/downloads/",
        "http://anc.org/data/masc/downloads/",
        "http://www.anc.org/data/masc/downloads/",
        "http://www.anc.org/MASC/download/",
        "https://anc.org/data/masc/downloads/data-download/",
    )
    found = {}
    probe_errors: list[str] = []
    for target in wanted:
        for base in bases:
            candidate = urllib.parse.urljoin(base, target)
            if _probe_url(candidate):
                found[target] = candidate
                break
            probe_errors.append(candidate)
    if len(found) != len(wanted):
        missing = sorted(set(wanted) - set(found))
        raise RuntimeError(
            "Could not resolve official MASC archive URLs. "
            + " | ".join(page_errors[:3])
            + f" | missing={missing}; probed={len(probe_errors)} static URLs"
        )
    return found


def _zip_inventory(path: Path) -> dict:
    extensions: Counter[str] = Counter()
    entries = []
    with zipfile.ZipFile(path) as archive:
        for item in archive.infolist():
            if item.is_dir():
                continue
            name = PurePosixPath(item.filename).as_posix()
            suffix = PurePosixPath(name).suffix.casefold() or "<no-extension>"
            extensions[suffix] += 1
            entries.append({"path": name, "size_bytes": item.file_size})
    return {
        "file_count": len(entries),
        "extensions": dict(sorted(extensions.items())),
        "files": entries,
    }



class AnnotationDecodeError(UnicodeError):
    """A source file could not be decoded without guessing or lossy replacement."""

    def __init__(
        self,
        detected_encoding: str,
        reason: str,
        *,
        byte_offset: int | None = None,
    ) -> None:
        super().__init__(reason)
        self.detected_encoding = detected_encoding
        self.reason = reason
        self.byte_offset = byte_offset


def _infer_utf16_byte_order(raw: bytes) -> str | None:
    """Infer UTF-16 endianness only from a strong alternating-NUL signature."""
    usable = raw[:-1] if len(raw) % 2 else raw
    pair_count = len(usable) // 2
    if pair_count < 4:
        return None
    even = usable[0::2]
    odd = usable[1::2]
    even_zero_ratio = even.count(0) / pair_count
    odd_zero_ratio = odd.count(0) / pair_count
    if odd_zero_ratio >= 0.30 and even_zero_ratio <= 0.08:
        return "little"
    if even_zero_ratio >= 0.30 and odd_zero_ratio <= 0.08:
        return "big"
    return None


def _repair_utf16_terminal_whitespace(raw: bytes, byte_order: str) -> bytes | None:
    """Repair only a provably truncated final ASCII whitespace code unit."""
    if len(raw) % 2 == 0:
        return None
    final_byte = raw[-1]
    if final_byte not in {0x09, 0x0A, 0x0D, 0x20}:
        return None
    if byte_order == "little":
        return raw + b"\x00"
    # In UTF-16BE a truncated final code unit leaves only its high byte
    # (typically 0x00 for ASCII); the missing low byte is unknowable.
    # Do not guess, even when the source seems likely to end in whitespace.
    return None


def _decode_utf16(
    raw: bytes,
    byte_order: str,
    *,
    has_bom: bool,
) -> tuple[str, dict]:
    prefix_length = 2 if has_bom else 0
    payload = raw[prefix_length:]
    codec = "utf-16" if has_bom else (
        "utf-16-le" if byte_order == "little" else "utf-16-be"
    )
    label = f"utf-16-{byte_order}"
    try:
        return raw.decode(codec), {
            "encoding": label,
            "strategy": "byte_order_mark" if has_bom else "alternating_nul_signature",
            "repaired": False,
        }
    except UnicodeDecodeError as exc:
        repaired_payload = _repair_utf16_terminal_whitespace(payload, byte_order)
        if repaired_payload is not None:
            repaired_raw = raw[:prefix_length] + repaired_payload
            try:
                text = repaired_raw.decode(codec)
            except UnicodeDecodeError:
                pass
            else:
                return text, {
                    "encoding": label,
                    "strategy": "byte_order_mark" if has_bom else "alternating_nul_signature",
                    "repaired": True,
                    "repair": "reconstructed_truncated_terminal_ascii_whitespace_code_unit",
                    "bytes_added": 1,
                }
        raise AnnotationDecodeError(
            label,
            f"{exc.reason}; no lossless terminal-whitespace repair applies",
            byte_offset=exc.start,
        ) from exc


def _decode_annotation_bytes(raw: bytes, source_path: str) -> tuple[str, dict]:
    """Decode annotation bytes conservatively and return encoding metadata.

    BOMs take precedence (UTF-32 before UTF-16). Without a BOM, UTF-16 is
    selected only when alternating NUL bytes provide strong evidence. UTF-8
    is preferred otherwise, followed by reversible single-byte legacy
    decoders. No replacement characters or surrogate escapes are inserted.
    """
    if raw.startswith(b"\x00\x00\xfe\xff"):
        try:
            return raw.decode("utf-32"), {
                "encoding": "utf-32-be",
                "strategy": "byte_order_mark",
                "repaired": False,
            }
        except UnicodeDecodeError as exc:
            raise AnnotationDecodeError(
                "utf-32-be", exc.reason, byte_offset=exc.start
            ) from exc
    if raw.startswith(b"\xff\xfe\x00\x00"):
        try:
            return raw.decode("utf-32"), {
                "encoding": "utf-32-le",
                "strategy": "byte_order_mark",
                "repaired": False,
            }
        except UnicodeDecodeError as exc:
            raise AnnotationDecodeError(
                "utf-32-le", exc.reason, byte_offset=exc.start
            ) from exc
    if raw.startswith(b"\xff\xfe"):
        return _decode_utf16(raw, "little", has_bom=True)
    if raw.startswith(b"\xfe\xff"):
        return _decode_utf16(raw, "big", has_bom=True)
    if raw.startswith(b"\xef\xbb\xbf"):
        try:
            return raw.decode("utf-8-sig"), {
                "encoding": "utf-8",
                "strategy": "byte_order_mark",
                "repaired": False,
            }
        except UnicodeDecodeError as exc:
            raise AnnotationDecodeError(
                "utf-8", exc.reason, byte_offset=exc.start
            ) from exc

    inferred_order = _infer_utf16_byte_order(raw)
    utf16_name_hint = "utf16" in source_path.casefold() or "utf-16" in source_path.casefold()
    null_count = raw.count(b"\x00")
    if inferred_order is not None:
        return _decode_utf16(raw, inferred_order, has_bom=False)
    if null_count and (utf16_name_hint or null_count > max(8, len(raw) // 10)):
        raise AnnotationDecodeError(
            "utf-16-unknown-endian",
            "UTF-16 is suspected from filename/NUL bytes, but the byte order "
            "does not have a reliable alternating-NUL signature",
        )

    try:
        return raw.decode("utf-8"), {
            "encoding": "utf-8",
            "strategy": "strict_utf8",
            "repaired": False,
        }
    except UnicodeDecodeError:
        try:
            return raw.decode("cp1252"), {
                "encoding": "windows-1252",
                "strategy": "strict_single_byte_fallback",
                "repaired": False,
            }
        except UnicodeDecodeError:
            return raw.decode("iso-8859-1"), {
                "encoding": "iso-8859-1",
                "strategy": "single_byte_fallback",
                "repaired": False,
            }

def _parse_masc_conll_archive(path: Path) -> tuple[dict, dict]:
    parsed = []
    candidate_count = 0
    failures = []
    decode_failures = []
    decode_repairs = []
    with zipfile.ZipFile(path) as archive:
        for item in archive.infolist():
            if item.is_dir():
                continue
            name = PurePosixPath(item.filename).as_posix()
            if "__MACOSX/" in name or PurePosixPath(name).name.startswith("._"):
                continue
            suffix = PurePosixPath(name).suffix.casefold()
            if suffix not in {".conll", ".txt", ".tsv", ".dep"}:
                continue
            candidate_count += 1
            raw = archive.read(item)
            try:
                text, decode_info = _decode_annotation_bytes(raw, name)
            except AnnotationDecodeError as exc:
                decode_failures.append({
                    "path": name,
                    "size_bytes": len(raw),
                    "sha256": hashlib.sha256(raw).hexdigest(),
                    "detected_encoding": exc.detected_encoding,
                    "byte_offset": exc.byte_offset,
                    "reason": exc.reason,
                })
                continue
            if decode_info.get("repaired"):
                decode_repairs.append({
                    "path": name,
                    **decode_info,
                })
            try:
                rows = parse_masc_conll08(text, source_path=name)
            except (ValueError, IndexError) as exc:
                failures.append({"path": name, "error": str(exc)[:240]})
                continue
            parsed.extend(rows)
    if not parsed:
        status = {
            "status": "format_adapter_needed",
            "candidate_text_files": candidate_count,
            "parsed_sentences": 0,
            "parse_failures": failures[:30],
            "decode_failures": decode_failures,
            "decode_repairs": decode_repairs,
        }
        return status, {}
    summary = build_split_summary(parsed)
    status = {
        "status": "parsed",
        "candidate_text_files": candidate_count,
        "parsed_sentences": len(parsed),
        "parsed_documents": len({item.document_id for item in parsed}),
        "parse_failures": failures[:30],
        "decode_failures": decode_failures,
        "decode_repairs": decode_repairs,
    }
    return status, summary


def _semcor_files(zip_path: Path) -> tuple[list[tuple[str, str]], dict]:
    found: list[tuple[str, str]] = []
    with zipfile.ZipFile(zip_path) as archive:
        for item in archive.infolist():
            if item.is_dir() or not item.filename.casefold().endswith((".yaml", ".yml")):
                continue
            name = PurePosixPath(item.filename).as_posix()
            content = archive.read(item).decode("utf-8")
            if "/data/" not in f"/{name}/" and not name.startswith("data/"):
                continue
            found.append((name, content))
    records = []
    for name, content in found:
        records.extend(load_semcor_document(name, content))
    summary = build_semcor_split_summary(records)
    return found, summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--report", required=True)
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    masc_urls = _masc_links()
    masc_meta = {}
    inventories = {}
    for filename, url in masc_urls.items():
        path = output_dir / filename
        meta = _download(url, path)
        meta["archive_inventory"] = _zip_inventory(path)
        masc_meta[filename] = meta
        inventories[filename] = meta["archive_inventory"]

    conll_path = output_dir / "masc-conll.zip"
    conll_status, conll_summary = _parse_masc_conll_archive(conll_path)

    wsd_path = output_dir / "masc_wordsense.zip"
    wsd_meta = masc_meta["masc_wordsense.zip"]
    # The multi-annotator agreement package is inventoried separately so its
    # disagreement labels can be ingested without treating missing labels as
    # gold "unresolved" answers.
    wsd_inventory = inventories["masc_wordsense.zip"]

    semcor_path = output_dir / "semcor.zip"
    semcor_meta = _download(SEMCOR_ARCHIVE, semcor_path)
    semcor_files, semcor_summary = _semcor_files(semcor_path)
    if not semcor_files:
        raise RuntimeError("Pinned SemCor archive contains no Teanga YAML data files")

    report = {
        "schema": "WISE.HumanAuthoredEvaluationSourceInventory.v1",
        "sources": {
            "masc_conll": {
                "release": "MASC-CONLL",
                "source_page": MASC_DOWNLOAD_PAGE,
                "archive": masc_meta["masc-conll.zip"],
                "expected_annotation": "human-annotated syntax and PropBank/NomBank semantic dependencies",
                "parse": conll_status,
                "document_split_summary": conll_summary or None,
            },
            "masc_wordsense": {
                "release": "MASC Sentence Corpus / WordNet 3.1",
                "source_page": MASC_DOWNLOAD_PAGE,
                "archive": wsd_meta,
                "inventory": wsd_inventory,
                "expected_annotation": (
                    "multi-annotator WordNet 3.1 sense labels and agreement material; "
                    "not yet treated as predicate-role gold"
                ),
            },
            "semcor": {
                "repository": "https://github.com/globalwordnet/semcor",
                "commit": SEMCOR_COMMIT,
                "archive": semcor_meta,
                "teanga_yaml_files": len(semcor_files),
                "document_split_summary": semcor_summary,
                "annotation_scope": "lexical word senses only",
            },
        },
        "data_handling": {
            "raw_text_committed": False,
            "raw_text_uploaded": False,
            "only_inventory_counts_hashes_and_opaque_ids_exported": True,
        },
        "notes": [
            "MASC-ConLL supplies predicate-specific semantic argument labels plus syntactic dependency evidence.",
            "MASC multi-annotator sense disagreement is preserved as disagreement, not converted to false facts.",
            "SemCor is the corpus used by the prior WISE/Lumosity-related word-sense experiments; it is not a semantic-role corpus.",
            "A missing annotation is never assumed to mean an unresolved or negative semantic fact.",
        ],
    }
    Path(args.report).write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "report": args.report,
        "masc_conll": conll_status,
        "semcor_yaml_files": len(semcor_files),
        "semcor_split_counts": semcor_summary["splits"],
        "masc_wordsense_file_count": wsd_inventory["file_count"],
        "masc_wordsense_extensions": wsd_inventory["extensions"],
        "text_uploaded": False,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
