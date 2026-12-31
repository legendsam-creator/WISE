"""Export WISE's fitted English linguistic-transfer analyzer as a compact model.

Training uses only the pinned UD English Web Treebank training split. No held-out
or SQuAD text is used to fit the analyzer.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from wise_n.linguistic_analysis_v15 import read_conllu
from wise_n.linguistic_transfer_v17 import EnglishLinguisticTransfer

UD_EWT_REVISION = "491be069d36e378f67c29f183699eea88308ea42"
UD_EWT_SOURCE = (
    "https://raw.githubusercontent.com/UniversalDependencies/UD_English-EWT/"
    f"{UD_EWT_REVISION}/en_ewt-ud-train.conllu"
)
UD_EWT_LICENSE = "CC BY-SA 4.0"


def export_compact_model(training_path: Path, output_path: Path) -> dict:
    raw = training_path.read_bytes()
    sentences = read_conllu(training_path)
    if not sentences:
        raise ValueError("the pinned UD EWT training split is empty")

    analyzer = EnglishLinguisticTransfer(graph=None).fit(sentences)
    payload = analyzer.to_compact_dict()
    payload["training_provenance"] = {
        "corpus": "Universal Dependencies English Web Treebank",
        "revision": UD_EWT_REVISION,
        "source_url": UD_EWT_SOURCE,
        "license": UD_EWT_LICENSE,
        "split": "train",
        "training_file_sha256": hashlib.sha256(raw).hexdigest(),
        "training_file_bytes": len(raw),
        "training_sentences": analyzer.training_sentences,
        "training_tokens": analyzer.training_tokens,
        "graph_attached": False,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    return {
        "schema": payload["schema"],
        "training_sentences": analyzer.training_sentences,
        "training_tokens": analyzer.training_tokens,
        "training_file_sha256": payload["training_provenance"]["training_file_sha256"],
        "output_bytes": output_path.stat().st_size,
        "output": str(output_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ud-train", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(export_compact_model(args.ud_train, args.output), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
