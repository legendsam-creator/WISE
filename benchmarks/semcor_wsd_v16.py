"""Document-held-out SemCor WSD benchmark for WISE-N v1.6.

The corpus and WordNet are downloaded transiently in CI. Only aggregate metrics,
source versions and integrity counts are written to the report.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from wise_n.word_sense_v16 import (
    SEM_COR_COMMIT,
    SEM_COR_SOURCE,
    corpus_split_summary,
    document_split,
    evaluate_methods,
    examples_from_semcor_document,
    split_examples_by_document,
)
from wise_n.wordnet_semantics_v15 import WORDNET_RELEASE, WordNetLexicalGraph


def load_semcor(root: Path):
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError(
            "SemCor YAML loading requires PyYAML; install requirements-wsd.txt"
        ) from exc

    files = sorted(root.rglob("*.yaml"))
    if len(files) < 300:
        raise ValueError(
            f"expected the full pinned SemCor corpus (at least 300 YAML files); found {len(files)}"
        )
    examples = []
    file_stats = Counter()
    document_splits = {"train": set(), "dev": set(), "test": set()}
    for path in files:
        relative = path.relative_to(root)
        genre = relative.parent.name
        document_id = path.stem
        split_key = f"{genre}/{document_id}"
        with path.open("r", encoding="utf-8") as handle:
            document = yaml.safe_load(handle)
        parsed, stats = examples_from_semcor_document(
            document,
            document_id=document_id,
            genre=genre,
        )
        examples.extend(parsed)
        file_stats.update(stats)
        file_stats["documents"] += 1
        document_splits[document_split(document_id, genre)].add(split_key)
    if file_stats["malformed_sentences"] or file_stats["malformed_annotations"]:
        raise ValueError(
            "SemCor contains malformed sentence or sense annotation rows: "
            f"{file_stats['malformed_sentences']} sentences, "
            f"{file_stats['malformed_annotations']} annotations"
        )
    splits = split_examples_by_document(examples)
    summary = corpus_split_summary(splits, document_splits)
    return splits, dict(file_stats), summary


def evaluate(semcor_root: Path, wordnet_path: Path) -> dict:
    graph = WordNetLexicalGraph.from_gwn_lmf(
        wordnet_path,
        expected_version=WORDNET_RELEASE,
    )
    integrity = graph.integrity_report()
    if integrity["senses_missing_synset"] or not graph.synsets:
        raise ValueError("Open English WordNet graph failed integrity validation")

    splits, corpus_stats, split_summary = load_semcor(semcor_root)
    for name in ("train", "dev", "test"):
        if not splits[name] or not split_summary[name]["documents"]:
            raise ValueError(f"document-held-out SemCor {name} split is empty")
    if sum(split_summary[name]["documents"] for name in ("train", "dev", "test")) < 300:
        raise ValueError("SemCor document split summary is incomplete")

    metrics = evaluate_methods(
        splits["train"], splits["dev"], splits["test"], graph
    )
    return {
        "schema": "WISE.SemCorWSDReport.v1",
        "sources": {
            "semcor": {
                "name": "Global WordNet SemCor (reannotated)",
                "repository": SEM_COR_SOURCE,
                "commit": SEM_COR_COMMIT,
                "format": "Teanga YAML",
                "alignment_layer": "oewn_key",
                "license": (
                    "CC BY 4.0 for the reannotation, with underlying Princeton "
                    "WordNet license terms; source-text redistribution rights "
                    "must be separately reviewed"
                ),
                "attribution": [
                    "Princeton WordNet / SemCor contributors",
                    "Open English WordNet team",
                ],
            },
            "wordnet": {
                "name": "Open English WordNet",
                "release": WORDNET_RELEASE,
                "inventory": {
                    "entries": integrity["entries"],
                    "senses": integrity["senses"],
                    "synsets": integrity["synsets"],
                },
            },
        },
        "corpus": {
            "documents": corpus_stats["documents"],
            "sentences": corpus_stats["sentences"],
            "sense_annotations": corpus_stats["annotations"],
            "usable_examples": sum(len(splits[name]) for name in ("train", "dev", "test")),
            "unsupported_pos_or_lemma": corpus_stats.get("unsupported_pos_or_lemma", 0),
            "split": split_summary,
            "split_policy": (
                "stable SHA-256 assignment by Brown source document; "
                "70% train, 15% development, 15% test"
            ),
            "no_document_overlap": True,
        },
        "evaluation": metrics,
        "interpretation": {
            "non_neural": True,
            "external_pretrained_models": False,
            "gloss_overlap_is_a_baseline_not_a_probability": True,
            "validation_threshold_is_not_tuned_on_test": True,
            "report_contains_sentence_text": False,
            "source_corpus_files_are_not_uploaded": True,
        },
        "limitations": [
            "SemCor is a finite, sense-annotated Brown Corpus sample, not a representative sample of every English register or domain.",
            "The benchmark measures lexical word-sense selection on annotated content words, not complete sentence understanding.",
            "Document-held-out performance does not prove generalisation to every unseen genre or conversational setting.",
            "The sparse model relies on lemma/POS context features and does not yet use a syntactic parse or discourse coreference.",
            "A target sense not present among the current OEWN candidates is counted as candidate-coverage failure, not silently relabelled.",
            "Gloss-overlap ranking is not calibrated and is not treated as an automatic selection method.",
            "The corpus text is transient evaluation input only; no sentence examples or corpus files are redistributed by the report.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--semcor-root", required=True, type=Path)
    parser.add_argument("--wordnet", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = evaluate(args.semcor_root, args.wordnet)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    methods = report["evaluation"]["methods"]
    print(json.dumps({
        "schema": report["schema"],
        "semcor_documents": report["corpus"]["documents"],
        "train_annotations": report["corpus"]["split"]["train"]["sense_annotations"],
        "dev_annotations": report["corpus"]["split"]["dev"]["sense_annotations"],
        "test_annotations": report["corpus"]["split"]["test"]["sense_annotations"],
        "mfs_top1_accuracy": methods["mfs"]["metrics"]["top1_accuracy"],
        "gloss_overlap_top1_accuracy": methods["gloss_overlap"]["metrics"]["top1_accuracy"],
        "contextual_nb_top1_accuracy": methods["contextual_nb"]["metrics"]["top1_accuracy"],
        "contextual_nb_selective": methods["contextual_nb"]["metrics"]["selective"],
        "output": str(args.output),
    }, sort_keys=True))


if __name__ == "__main__":
    main()
