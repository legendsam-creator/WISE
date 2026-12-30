"""Synthetic smoke benchmark for the WISE semantic-training curriculum.

This validates package wiring and sample-efficiency reporting only. It is not a
real-corpus WSD score or an open-domain English-understanding result.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from wise_n.semantic_training import (
    build_word_sense_training_examples,
    build_wordnet_lexical_examples,
    build_wordnet_relation_examples,
    compare_sample_efficiency,
)
from wise_n.word_sense_v16 import WordSenseExample, document_split
from wise_n.wordnet_semantics_v15 import (
    LexicalEntry,
    LexicalSense,
    WordNetLexicalGraph,
    WordNetRelation,
    WordNetSynset,
)


def _graph() -> WordNetLexicalGraph:
    return WordNetLexicalGraph(
        version="2026-smoke-fixture",
        license="fixture-only",
        entries=[
            LexicalEntry("bank-n", "bank", "n"),
            LexicalEntry("depository-n", "depository", "n"),
        ],
        senses=[
            LexicalSense("bank-finance", None, "bank-n", "bank", "n", "finance"),
            LexicalSense("bank-river", None, "bank-n", "bank", "n", "river"),
            LexicalSense("depository-sense", None, "depository-n", "depository", "n", "finance"),
        ],
        synsets=[
            WordNetSynset("finance", "n", "i1", ("financial institution",), (), ()),
            WordNetSynset("river", "n", "i2", ("land beside a river",), (), ()),
            WordNetSynset("institution", "n", "i3", ("an organisation",), (), ()),
        ],
        relations=[
            WordNetRelation("finance", "institution", "hypernym", "synset", "synset"),
            WordNetRelation("bank-finance", "depository-sense", "derivation", "sense", "sense"),
        ],
    )


def _documents(split: str, count: int) -> list[str]:
    found = []
    for index in range(10000):
        value = f"smoke-{split}-{index}"
        if document_split(value, "fixture") == split:
            found.append(value)
            if len(found) == count:
                return found
    raise RuntimeError("unable to construct deterministic fixture document IDs")


def _examples(split: str, count: int) -> list[WordSenseExample]:
    rows = []
    for index, document_id in enumerate(_documents(split, count)):
        finance = index % 2 == 0
        words = ("money", "loan", "deposit") if finance else ("river", "water", "shore")
        rows.append(WordSenseExample(
            document_id=document_id,
            genre="fixture",
            sentence_id=f"sentence-{index}",
            token_index=1,
            lemma="bank",
            part_of_speech="n",
            gold_synset_id="finance" if finance else "river",
            context_terms=words,
            context_features=tuple(f"w:{word}" for word in words),
        ))
    return rows


def run() -> dict:
    graph = _graph()
    training = build_word_sense_training_examples(_examples("train", 20), graph)
    development = build_word_sense_training_examples(_examples("dev", 8), graph)
    curve = compare_sample_efficiency(
        training, development, graph, budgets=(2, 4, 8, 16),
        random_seeds=(11, 29, 47),
    )
    lexical = build_wordnet_lexical_examples(graph)
    relations = build_wordnet_relation_examples(graph)
    return {
        "schema": "WISE.SemanticTrainingSmokeReport.v1",
        "synthetic_fixture_only": True,
        "real_corpus_evaluation": False,
        "wordnet_lexical_items": len(lexical),
        "wordnet_relation_items": len(relations),
        "sample_efficiency": curve,
        "interpretation": (
            "The run verifies deterministic curriculum selection, WSD adapter "
            "integration and train/dev separation. It does not measure real "
            "SemCor generalisation or unrestricted English understanding."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = run()
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
