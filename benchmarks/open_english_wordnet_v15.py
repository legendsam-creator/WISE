"""Audit the pinned Open English WordNet 2026 core release.

The XML is downloaded transiently by CI, checked against the official release
asset SHA-256, parsed locally, and never uploaded. Only aggregate counts and a
small fixed vocabulary probe are emitted.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from wise_n.wordnet_semantics_v15 import (
    WORDNET_LICENSE,
    WORDNET_RELEASE,
    WordNetLexicalGraph,
)

SOURCE_URL = "https://github.com/globalwordnet/english-wordnet/releases/download/2026-edition/english-wordnet-2026.xml.gz"
SOURCE_COMMIT = "31eff7383c1e4e23e795047ee6ffa5299cc21155"
SOURCE_SHA256 = "4be64823834af267cb311995bcd46fca7a64f1c7d5b5f21c3fd747f78b861c5c"
OFFICIAL_COUNTS = {"words": 136018, "synsets": 107535, "relations": 348517}
KNOWN_TERMS = (
    "bank", "crew", "pilot", "aircraft", "service", "maintenance",
    "aerostat", "drone", "inspection", "repair", "flight", "team",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def evaluate(path: Path) -> dict:
    actual_sha = _sha256(path)
    if actual_sha != SOURCE_SHA256:
        raise ValueError(
            "WordNet source checksum mismatch: refusing to audit an unpinned file"
        )

    graph = WordNetLexicalGraph.from_gwn_lmf(
        path,
        expected_version=WORDNET_RELEASE,
        expected_license=WORDNET_LICENSE,
    )
    integrity = graph.integrity_report()
    if graph.version != WORDNET_RELEASE:
        raise ValueError(
            f"expected WordNet {WORDNET_RELEASE}, received {graph.version!r}"
        )

    # The published release inventory describes core words, synsets and
    # relation assertions. Entry/edge counts are checked within a tight
    # tolerance; the exact synset count is stable and must match.
    if integrity["synsets"] != OFFICIAL_COUNTS["synsets"]:
        raise ValueError(
            f"synset inventory mismatch: {integrity['synsets']} != "
            f"{OFFICIAL_COUNTS['synsets']}"
        )
    if abs(integrity["entries"] - OFFICIAL_COUNTS["words"]) > 500:
        raise ValueError(
            f"lexical-entry count is outside the release tolerance: "
            f"{integrity['entries']} vs {OFFICIAL_COUNTS['words']}"
        )
    if abs(integrity["total_relations"] - OFFICIAL_COUNTS["relations"]) > 5000:
        raise ValueError(
            f"relation count is outside the release tolerance: "
            f"{integrity['total_relations']} vs {OFFICIAL_COUNTS['relations']}"
        )

    for field in (
        "senses_missing_synset",
        "synset_relations_missing_target",
        "sense_relations_missing_target",
    ):
        if integrity[field] != 0:
            raise ValueError(f"WordNet integrity check failed: {field}={integrity[field]}")

    relation_counts = Counter(
        (edge.level, edge.relation) for edge in graph.relations
    )
    term_coverage = {}
    for term in KNOWN_TERMS:
        senses = graph.senses_for(term)
        term_coverage[term] = {
            "present": bool(senses),
            "sense_count": len(senses),
            "parts_of_speech": sorted({item.part_of_speech for item in senses}),
        }

    return {
        "schema": "WISE.OpenEnglishWordNetAudit.v1",
        "source": {
            "name": "Open English WordNet",
            "release": WORDNET_RELEASE,
            "release_commit": SOURCE_COMMIT,
            "url": SOURCE_URL,
            "sha256": actual_sha,
            "format": "WN-LMF 1.5 XML (gzip)",
            "license": (
                "CC BY 4.0; the release also incorporates Princeton WordNet "
                "3.1 material, which retains its applicable original license terms"
            ),
            "attribution": [
                "Open English WordNet contributors",
                "Princeton University WordNet 3.1 (underlying material)",
            ],
        },
        "official_release_counts": OFFICIAL_COUNTS,
        "inventory": integrity,
        "relation_types": {
            f"{level}:{relation}": amount
            for (level, relation), amount in sorted(relation_counts.items())
        },
        "domain_vocabulary_probe": term_coverage,
        "checks": {
            "source_sha256_match": True,
            "release_version_match": True,
            "official_synset_count_match": True,
            "word_count_within_500": True,
            "relation_count_within_5000": True,
            "all_sense_and_relation_targets_resolve": True,
        },
        "limitations": [
            "WordNet provides lexical sense and semantic-relation candidates, not a complete domain ontology.",
            "Multiple senses for a lemma remain distinct; this import does not by itself determine intended meaning in a sentence.",
            "The gloss-overlap function ranks candidate senses but does not claim validated word-sense disambiguation.",
            "A lemma missing from WordNet remains unknown; no sense is inferred from spelling similarity.",
            "Derivation links are lexical relations; inflectional rules are handled by the separate morphology learner.",
            "WordNet does not provide a general historical-etymology graph.",
            "The inventory audit measures source fidelity and graph integrity, not sentence-level understanding.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    report = evaluate(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "schema": report["schema"],
        "release": report["source"]["release"],
        "entries": report["inventory"]["entries"],
        "senses": report["inventory"]["senses"],
        "synsets": report["inventory"]["synsets"],
        "relations": report["inventory"]["total_relations"],
        "ambiguous_lemmas": report["inventory"]["ambiguous_lemmas"],
        "source_sha256": report["source"]["sha256"],
        "output": str(args.output),
    }, sort_keys=True))


if __name__ == "__main__":
    main()
