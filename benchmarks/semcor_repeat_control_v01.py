"""Run the isolated SemCor repeated-evidence acquisition ablation."""
from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path
import time

from benchmarks.semcor_wsd_v16 import load_semcor
from wise_n.semantic_training import (
    build_word_sense_training_examples,
    compare_repeat_allocation_on_semcor,
)
from wise_n.word_sense_v16 import SEM_COR_COMMIT, SEM_COR_SOURCE
from wise_n.wordnet_semantics_v15 import WORDNET_RELEASE, WordNetLexicalGraph


DEFAULT_BUDGETS = (200, 400, 1200)
DEFAULT_SEEDS = (11, 29, 47)
DEFAULT_QUERY_POOL_LIMIT = 4000


def evaluate(
    semcor_root: Path,
    wordnet_path: Path,
    *,
    budgets: tuple[int, ...] = DEFAULT_BUDGETS,
    primary_budget: int = 400,
    random_seeds: tuple[int, ...] = DEFAULT_SEEDS,
    query_pool_limit: int = DEFAULT_QUERY_POOL_LIMIT,
    repeat_fraction: float = 0.30,
) -> dict:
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

    semcor_started = time.perf_counter()
    splits, corpus_stats, split_summary, yaml_loader = load_semcor(semcor_root)
    semcor_seconds = time.perf_counter() - semcor_started
    for name in ("train", "dev", "test"):
        if not splits[name] or not split_summary[name]["documents"]:
            raise ValueError(f"document-held-out SemCor {name} split is empty")
    if sum(split_summary[name]["documents"] for name in ("train", "dev", "test")) < 300:
        raise ValueError("SemCor document split summary is incomplete")

    train_items = build_word_sense_training_examples(splits["train"], graph)
    dev_items = build_word_sense_training_examples(splits["dev"], graph)
    test_items = build_word_sense_training_examples(splits["test"], graph)
    if not train_items or not dev_items or not test_items:
        raise ValueError("one or more SemCor splits contain no eligible WSD examples")

    queryable_items = tuple(
        item for item in train_items if item.candidate_count > 0
    )
    if not queryable_items:
        raise ValueError("SemCor train split has no queryable lemma/POS examples")
    query_pool = tuple(sorted(
        queryable_items,
        key=lambda item: (
            sha256(
                f"WISE-SemCor-query-pool-v1:{item.example_id}".encode("utf-8")
            ).digest(),
            item.example_id,
        ),
    )[:query_pool_limit])
    if not query_pool:
        raise ValueError("the experiment query pool is empty")

    budget_values = tuple(sorted(set(budgets)))
    if len(budget_values) != len(budgets):
        raise ValueError("budgets must be unique")
    if not budget_values or any(value < 1 or value > len(query_pool) for value in budget_values):
        raise ValueError("budgets must be positive and no larger than the query pool")
    if primary_budget not in budget_values:
        raise ValueError("primary_budget must be included in budgets")
    if not 0.0 <= repeat_fraction <= 1.0:
        raise ValueError("repeat_fraction must be between 0 and 1")

    experiment_started = time.perf_counter()
    comparison = compare_repeat_allocation_on_semcor(
        query_pool,
        dev_items,
        test_items,
        graph,
        budgets=budget_values,
        random_seeds=random_seeds,
        primary_budget=primary_budget,
        repeat_fraction=repeat_fraction,
        test_budgets=tuple(sorted({primary_budget, budget_values[-1]})),
    )
    experiment_seconds = time.perf_counter() - experiment_started
    total_seconds = time.perf_counter() - started

    return {
        "schema": "WISE.SemCorRepeatAllocationIsolationReport.v1",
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
                "train_queryable": len(queryable_items),
                "train_experiment_query_pool": len(query_pool),
                "development": len(dev_items),
                "test": len(test_items),
            },
            "query_pool": {
                "limit": query_pool_limit,
                "sampling": "stable SHA-256 ordering of source-derived IDs",
                "uses_gold_labels": False,
                "same_pool_for_both_arms": True,
            },
            "split_policy": (
                "existing WISE stable SHA-256 source-document split: "
                "70% train, 15% development, 15% test"
            ),
            "split_summary": split_summary,
            "yaml_loader": yaml_loader,
            "no_document_overlap": True,
        },
        "timings_seconds": {
            "wordnet_load_and_integrity": round(wordnet_seconds, 3),
            "single_semcor_parse": round(semcor_seconds, 3),
            "paired_repeat_experiments": round(experiment_seconds, 3),
            "total": round(total_seconds, 3),
        },
        "experiment": comparison,
        "limitations": [
            "The no-forced-repeat control can still select revisits naturally.",
            "The treatment estimates the effect of an additional repeat quota, not all repetition versus zero repetition.",
            "Confidence-ranked matched-coverage evaluation uses test confidence scores to set ranking cutoffs, but never test gold labels; gold labels are used only after selection to score predictions.",
            "The shared-answerable curve restricts both arms to the same test examples, so it isolates ranking quality on their common prediction support but excludes examples answerable by only one arm.",
            "This remains a SemCor/WordNet word-sense-discrimination study, not evidence of general English understanding or unfamiliar-domain transfer.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--semcor-root", required=True, type=Path)
    parser.add_argument("--wordnet", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--budget-values", type=str, default="200,400,1200")
    parser.add_argument("--primary-budget", type=int, default=400)
    parser.add_argument("--random-seeds", type=str, default="11,29,47")
    parser.add_argument("--query-pool-limit", type=int, default=DEFAULT_QUERY_POOL_LIMIT)
    parser.add_argument("--repeat-fraction", type=float, default=0.30)
    args = parser.parse_args()

    budgets = tuple(int(value.strip()) for value in args.budget_values.split(",") if value.strip())
    seeds = tuple(int(value.strip()) for value in args.random_seeds.split(",") if value.strip())
    report = evaluate(
        args.semcor_root,
        args.wordnet,
        budgets=budgets,
        primary_budget=args.primary_budget,
        random_seeds=seeds,
        query_pool_limit=args.query_pool_limit,
        repeat_fraction=args.repeat_fraction,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "schema": report["schema"],
        "query_pool_examples": report["corpus"]["usable_examples"]["train_experiment_query_pool"],
        "development_examples": report["corpus"]["usable_examples"]["development"],
        "test_examples": report["corpus"]["usable_examples"]["test"],
        "test_checkpoints": report["experiment"]["protocol"]["test_evaluated_budgets"],
        "matched_coverage_summary": report["experiment"]["matched_coverage_summary"],
        "timings_seconds": report["timings_seconds"],
        "output": str(args.output),
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
