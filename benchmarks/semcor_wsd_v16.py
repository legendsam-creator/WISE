"""Document-held-out SemCor WSD benchmark for WISE-N v1.6.

The corpus and WordNet are downloaded transiently in CI. Only aggregate metrics,
source versions and integrity counts are written to the report.
"""
from __future__ import annotations

import argparse
import json
import time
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


def _selective_semcor_loader(yaml):
    """Create a safe loader that constructs only fields used by WSD.

    SemCor documents contain full sentence text, paragraph metadata and token
    offsets. WSD requires only lemmas, POS and the sparse OEWN sense layer.
    Skipping unused YAML values avoids building tens of thousands of strings
    and nested token lists per corpus pass.
    """
    from yaml.nodes import MappingNode

    base_loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    allowed_fields = frozenset({"lemmas", "pos", "oewn_key"})

    class SelectiveSemCorLoader(base_loader):
        pass

    def construct_document(loader, node):
        if not isinstance(node, MappingNode):
            raise ValueError("SemCor root must be a YAML mapping")
        document = {}
        for sentence_key_node, sentence_node in node.value:
            sentence_id = loader.construct_object(sentence_key_node, deep=True)
            if sentence_id == "_meta":
                continue
            if not isinstance(sentence_node, MappingNode):
                raise ValueError(f"SemCor sentence {sentence_id!r} must be a mapping")
            sentence = {}
            for field_key_node, field_node in sentence_node.value:
                field_name = loader.construct_object(field_key_node, deep=True)
                if field_name in allowed_fields:
                    sentence[field_name] = loader.construct_object(field_node, deep=True)
            document[sentence_id] = sentence
        return document

    SelectiveSemCorLoader.add_constructor(
        "tag:yaml.org,2002:map",
        construct_document,
    )
    return SelectiveSemCorLoader


def load_semcor(root: Path):
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError(
            "SemCor YAML loading requires PyYAML; install requirements-wsd.txt"
        ) from exc

    # Prefer LibYAML's C parser, then use a field-selective safe constructor so
    # unused sentence text and token-offset lists are never materialized.
    loader = _selective_semcor_loader(yaml)
    loader_name = loader.__name__
    print(f"[semcor-wsd] using YAML loader={loader_name}", flush=True)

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
            document = yaml.load(handle, Loader=loader)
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
    return splits, dict(file_stats), summary, loader_name


def evaluate(semcor_root: Path, wordnet_path: Path) -> dict:
    phase_started = time.perf_counter()
    graph = WordNetLexicalGraph.from_gwn_lmf(
        wordnet_path,
        expected_version=WORDNET_RELEASE,
    )
    wordnet_seconds = time.perf_counter() - phase_started
    print(
        f"[semcor-wsd] loaded WordNet 2026 in {wordnet_seconds:.2f}s "
        f"({len(graph.senses)} senses, {len(graph.synsets)} synsets)",
        flush=True,
    )
    phase_started = time.perf_counter()
    integrity = graph.integrity_report()
    if integrity["senses_missing_synset"] or not graph.synsets:
        raise ValueError("Open English WordNet graph failed integrity validation")

    splits, corpus_stats, split_summary, yaml_loader = load_semcor(semcor_root)
    corpus_seconds = time.perf_counter() - phase_started
    print(
        f"[semcor-wsd] parsed {corpus_stats['documents']} documents and "
        f"{corpus_stats['annotations']} sense annotations in {corpus_seconds:.2f}s",
        flush=True,
    )
    for name in ("train", "dev", "test"):
        if not splits[name] or not split_summary[name]["documents"]:
            raise ValueError(f"document-held-out SemCor {name} split is empty")
    if sum(split_summary[name]["documents"] for name in ("train", "dev", "test")) < 300:
        raise ValueError("SemCor document split summary is incomplete")

    phase_started = time.perf_counter()
    metrics = evaluate_methods(
        splits["train"], splits["dev"], splits["test"], graph
    )
    evaluation_seconds = time.perf_counter() - phase_started
    print(
        f"[semcor-wsd] completed scoring in {evaluation_seconds:.2f}s; "
        f"gloss cache={len(graph._gloss_term_cache)}, "
        f"candidate cache={len(graph._candidate_synset_cache)}",
        flush=True,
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
        "timings_seconds": {
            "wordnet_load": round(wordnet_seconds, 3),
            "semcor_parse": round(corpus_seconds, 3),
            "evaluation": round(evaluation_seconds, 3),
            **metrics["timings_seconds"],
        },
        "cache_sizes": {
            "gloss_synsets": len(graph._gloss_term_cache),
            "lemma_pos_candidates": len(graph._candidate_synset_cache),
        },
        "corpus": {
            "documents": corpus_stats["documents"],
            "sentences": corpus_stats["sentences"],
            "yaml_loader": yaml_loader,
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
        "evaluation": {
            "training": metrics["training"],
            "methods": metrics["methods"],
            "model_selection": metrics["model_selection"],
            "acceptance_gate": metrics["acceptance_gate"],
            "workload": metrics["workload"],
        },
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
        "contextual_log_odds_top1_accuracy": methods["contextual_log_odds"]["metrics"]["top1_accuracy"],
        "contextual_log_odds_selective": methods["contextual_log_odds"]["metrics"]["selective"],
        "selected_log_odds_parameters": report["evaluation"]["model_selection"]["parameters"],
        "acceptance_gate": report["evaluation"]["acceptance_gate"],
        "output": str(args.output),
    }, sort_keys=True))


if __name__ == "__main__":
    main()
