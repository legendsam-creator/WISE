"""Real document-held-out SemCor evaluation of adaptive versus random WSD sampling.

SemCor and OEWN are loaded once per invocation. The benchmark writes only
aggregate counts, metrics, timings, and opaque example IDs; no source sentences
or corpus files are committed or uploaded.
"""
from __future__ import annotations

import argparse
import json
import time
from hashlib import sha256
from pathlib import Path

from benchmarks.semcor_wsd_v16 import load_semcor
from wise_n.semantic_training import (
    build_word_sense_training_examples,
    compare_semcor_sampling_ablations,
)
from wise_n.word_sense_v16 import SEM_COR_COMMIT, SEM_COR_SOURCE
from wise_n.wordnet_semantics_v15 import WORDNET_RELEASE, WordNetLexicalGraph


DEFAULT_BUDGET_RATIOS = (0.05, 0.10, 0.30, 1.0)
MAX_QUERY_POOL_EXAMPLES = 4000
DEFAULT_RANDOM_SEEDS = (11, 29, 47)


def _budget_counts(training_count: int) -> tuple[int, ...]:
    values = {
        max(1, min(training_count, round(training_count * ratio)))
        for ratio in DEFAULT_BUDGET_RATIOS
    }
    values.add(training_count)
    return tuple(sorted(values))


def evaluate(semcor_root: Path, wordnet_path: Path) -> dict:
    started = time.perf_counter()
    wordnet_started = time.perf_counter()
    graph = WordNetLexicalGraph.from_gwn_lmf(
        wordnet_path,
        expected_version=WORDNET_RELEASE,
    )
    integrity = graph.integrity_report()
    if integrity["senses_missing_synset"] or not graph.synsets:
        raise ValueError("Open English WordNet graph failed integrity validation")
    wordnet_seconds = time.perf_counter() - wordnet_started

    # One field-selective pass over the pinned SemCor files. Every later budget
    # reuses these in-memory split objects and this single WordNet graph.
    semcor_started = time.perf_counter()
    splits, corpus_stats, split_summary, yaml_loader = load_semcor(semcor_root)
    semcor_seconds = time.perf_counter() - semcor_started
    for name in ("train", "dev", "test"):
        if not splits[name] or not split_summary[name]["documents"]:
            raise ValueError(f"document-held-out SemCor {name} split is empty")
    if sum(split_summary[name]["documents"] for name in ("train", "dev", "test")) < 300:
        raise ValueError("SemCor document split summary is incomplete")

    # Adapt the existing split objects; the builder does not reopen corpus files.
    train_items = build_word_sense_training_examples(splits["train"], graph)
    dev_items = build_word_sense_training_examples(splits["dev"], graph)
    test_items = build_word_sense_training_examples(splits["test"], graph)
    if not train_items or not dev_items or not test_items:
        raise ValueError("one or more SemCor splits contain no eligible OEWN WSD examples")

    queryable_train_count = sum(
        item.candidate_count > 0 for item in train_items
    )
    if queryable_train_count <= 0:
        raise ValueError("SemCor train split has no examples with a WordNet lemma/POS candidate set")
    # The corpus is parsed once in full, but the active-query universe is
    # deterministically capped to bound repeated model scoring. The order is a
    # hash of source-derived IDs only; neither labels nor model predictions
    # influence which real examples enter this shared pool.
    queryable_items = tuple(
        item for item in train_items if item.candidate_count > 0
    )
    query_pool_items = tuple(sorted(
        queryable_items,
        key=lambda item: (
            sha256(
                f"WISE-SemCor-query-pool-v1:{item.example_id}".encode("utf-8")
            ).digest(),
            item.example_id,
        ),
    )[:MAX_QUERY_POOL_EXAMPLES])
    query_pool_count = len(query_pool_items)
    if query_pool_count <= 0:
        raise ValueError("SemCor train split has no queryable examples in the experiment pool")

    budgets = _budget_counts(query_pool_count)
    primary_budget = max(
        1,
        min(query_pool_count, round(query_pool_count * 0.10)),
    )
    if primary_budget not in budgets:
        budgets = tuple(sorted(set(budgets) | {primary_budget}))
    test_budgets = tuple(sorted({primary_budget, query_pool_count}))

    experiment_started = time.perf_counter()
    comparison = compare_semcor_sampling_ablations(
        query_pool_items,
        dev_items,
        test_items,
        graph,
        budgets=budgets,
        random_seeds=DEFAULT_RANDOM_SEEDS,
        primary_budget=primary_budget,
    )
    experiment_seconds = time.perf_counter() - experiment_started

    total_seconds = time.perf_counter() - started
    report = {
        "schema": "WISE.SemCorSamplingAblationReport.v1",
        "sources": {
            "semcor": {
                "repository": SEM_COR_SOURCE,
                "commit": SEM_COR_COMMIT,
                "format": "Teanga YAML",
                "license": (
                    "CC BY 4.0 for the reannotation, with underlying Princeton "
                    "WordNet license terms; source-text redistribution rights "
                    "are not assumed"
                ),
            },
            "wordnet": {
                "name": "Open English WordNet",
                "release": WORDNET_RELEASE,
                "license": "CC BY 4.0 plus Princeton WordNet License",
                "entries": integrity["entries"],
                "senses": integrity["senses"],
                "synsets": integrity["synsets"],
            },
        },
        "corpus": {
            "documents": corpus_stats["documents"],
            "sentences": corpus_stats["sentences"],
            "sense_annotations": corpus_stats["annotations"],
            "usable_examples": {
                "train_all_annotations": len(train_items),
                "train_queryable_from_lemma_pos_inventory": queryable_train_count,
                "train_experiment_query_pool": query_pool_count,
                "development": len(dev_items),
                "test": len(test_items),
            },
            "experiment_query_pool": {
                "limit": MAX_QUERY_POOL_EXAMPLES,
                "selected_examples": query_pool_count,
                "sampling": "stable SHA-256 order of source-derived example IDs",
                "uses_gold_labels": False,
                "same_pool_for_adaptive_and_random_arms": True,
                "all_queryable_training_examples_available": queryable_train_count,
            },
            "unsupported_pos_or_lemma": corpus_stats.get("unsupported_pos_or_lemma", 0),
            "yaml_loader": yaml_loader,
            "split_policy": (
                "existing WISE stable SHA-256 source-document split: "
                "70% train, 15% development, 15% test"
            ),
            "split_summary": split_summary,
            "no_document_overlap": True,
        },
        "timings_seconds": {
            "wordnet_load_and_integrity": round(wordnet_seconds, 3),
            "single_semcor_parse": round(semcor_seconds, 3),
            "adaptive_and_random_experiments": round(experiment_seconds, 3),
            "total": round(total_seconds, 3),
        },
        "experiment": comparison,
        "interpretation": {
            "real_corpus": True,
            "document_held_out": True,
            "adaptive_selection_is_iterative": True,
            "policy_ablation_screening_uses_development_only": True,
            "selected_policy_is_the_only_new_policy_evaluated_on_frozen_test": True,
            "random_arms_share_the_same_seeded_bootstrap": True,
            "query_gold_labels_are_masked": True,
            "test_used_for_selection_or_tuning": False,
            "full_semcor_parse_per_budget": False,
            "wordnet_load_per_budget": False,
            "reports_sentence_text": False,
            "corpus_files_uploaded": False,
            "scope": (
                "Measures sample efficiency for lexical word-sense selection on "
                "a fixed, label-independently sampled pool of real SemCor training "
                "examples, with the complete document-held-out development and "
                "test splits. It does not measure complete sentence understanding "
                "or open-domain English generalisation."
            ),
        },
        "limitations": [
            "SemCor is a finite reannotated Brown Corpus sample, not a representative sample of all English registers or domains.",
            "The benchmark compares selection policies for the existing sparse WSD learner; it does not show that all WISE linguistic capabilities improve.",
            "The adaptive arm uses current-model contextual NB and WordNet gloss-overlap predictions, plus predicted-sense diversity and unseen-lemma novelty.",
            "Gold labels are used only after a training query is selected and during held-out scoring; unselected gold labels are not read by the selection scorer.",
            "The experiment query pool is capped at 4,000 real training examples selected by a stable hash of source-derived IDs, so the adaptive and random arms share the exact same candidate universe; the complete SemCor development and test splits remain intact.",
            "Only aggregate metrics and opaque hashed example identifiers are reported; no corpus sentence text is emitted.",
        ],
    }
    return report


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
    summary = report["experiment"]["paired_test_summary"]
    print(json.dumps({
        "schema": report["schema"],
        "train_examples_all_annotations": report["corpus"]["usable_examples"]["train_all_annotations"],
        "queryable_train_examples": report["corpus"]["usable_examples"]["train_queryable_from_lemma_pos_inventory"],
        "query_pool_examples": report["corpus"]["usable_examples"]["train_experiment_query_pool"],
        "dev_examples": report["corpus"]["usable_examples"]["development"],
        "test_examples": report["corpus"]["usable_examples"]["test"],
        "primary_budget": report["experiment"]["protocol"]["primary_budget"],
        "selected_policy": comparison["selected_policy_name"],
        "policy_screening": comparison["policy_screening"],
        "test_budget_deltas": summary,
        "timings_seconds": report["timings_seconds"],
        "output": str(args.output),
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
