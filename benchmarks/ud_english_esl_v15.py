from __future__ import annotations

import argparse
import json
from pathlib import Path

from wise_n.linguistic_analysis_v15 import (
    MorphemeRuleLearner,
    SyntacticConstructionMemory,
    read_conllu,
)

TREEBANK_REVISION = "c5a0fbc001a5582f2c5e4c26e9f22a060e277aca"


def evaluate(train_path: Path, test_path: Path) -> dict:
    train = read_conllu(train_path)
    test = read_conllu(test_path)
    learner = MorphemeRuleLearner(min_support=2, min_confidence=0.72, min_margin=0.18)
    learner.fit_sentences(train)
    syntax = SyntacticConstructionMemory().fit_sentences(train)

    eligible = []
    syntax_total = 0
    syntax_known = 0
    for sentence in test:
        by_id = {token.token_id: token for token in sentence.tokens}
        for token in sentence.tokens:
            form = token.form.casefold()
            lemma = token.lemma.casefold()
            if form != lemma and lemma not in learner.training_lemmas:
                eligible.append((form, lemma))
            head = by_id.get(token.head)
            if head is not None:
                syntax_total += 1
                syntax_known += syntax.support(head.upos, token.deprel, token.upos) > 0

    accepted = 0
    correct = 0
    for form, expected in eligible:
        prediction = learner.predict(form)
        if prediction is not None:
            accepted += 1
            correct += prediction.lemma == expected

    return {
        "schema": "WISE.UDLinguisticAudit.v1",
        "dataset": {
            "name": "Universal Dependencies English-ESL",
            "revision": TREEBANK_REVISION,
            "license": "CC-BY-SA-4.0",
            "train_sentences": len(train),
            "test_sentences": len(test),
        },
        "morphology": {
            **learner.summary(),
            "heldout_unseen_lemma_forms": len(eligible),
            "accepted": accepted,
            "correct": correct,
            "coverage": accepted / len(eligible) if eligible else 0.0,
            "selective_accuracy": correct / accepted if accepted else 0.0,
            "exact_accuracy_over_all_eligible": correct / len(eligible) if eligible else 0.0,
        },
        "syntax_inventory": {
            "learned_construction_types": syntax.construction_count,
            "training_dependency_observations": syntax.observation_count,
            "heldout_dependency_observations": syntax_total,
            "heldout_known_construction_coverage": (
                syntax_known / syntax_total if syntax_total else 0.0
            ),
            "interpretation": (
                "coverage of dependency patterns seen in training; not an automatic parser score"
            ),
        },
        "limitations": [
            "The treebank evaluates suffix-based inflection transfer, not full sentence understanding.",
            "Suppletive forms and non-suffixal morphology may remain unresolved.",
            "Dependency-pattern coverage is not dependency-parsing accuracy.",
            "The test split is not used to fit rules or tune thresholds.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--test", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = evaluate(args.train, args.test)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
