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


def _parse_masc_conll_archive(path: Path) -> tuple[dict, dict]:
    parsed = []
    candidate_count = 0
    failures = []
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
            if raw.startswith((b"\\xff\\xfe", b"\\xfe\\xff")):
                text = raw.decode("utf-16")
            elif "utf16" in name.casefold() or raw.count(b"\\x00") > max(8, len(raw) // 10):
                text = raw.decode("utf-16-le")
            else:
                text = raw.decode("iso-8859-1")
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
        }
        return status, {}
    summary = build_split_summary(parsed)
    status = {
        "status": "parsed",
        "candidate_text_files": candidate_count,
        "parsed_sentences": len(parsed),
        "parsed_documents": len({item.document_id for item in parsed}),
        "parse_failures": failures[:30],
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
