from __future__ import annotations

import argparse
import json
from pathlib import Path

from wise_n.linguistic_analysis_v15 import (
    MorphemeRuleLearner,
    SyntacticConstructionMemory,
    read_conllu,
)

EWT_REVISION = "491be069d36e378f67c29f183699eea88308ea42"
ESL_REVISION = "c5a0fbc001a5582f2c5e4c26e9f22a060e277aca"


def _word(value: str) -> bool:
    return bool(value) and value.isalpha() and value.isascii()


def _morphology_audit(train_path: Path, test_path: Path) -> dict:
    train = read_conllu(train_path)
    test = read_conllu(test_path)
    learner = MorphemeRuleLearner(
        min_support=2, min_confidence=0.72, min_margin=0.18
    ).fit_sentences(train)

    if not train or not test:
        raise ValueError("morphology corpus train/test split is empty")
    if learner.observation_count == 0:
        raise ValueError(
            "morphology corpus has no usable surface-form/lemma observations; "
            "select a corpus that exposes FORM and LEMMA"
        )

    eligible: list[tuple[str, str]] = []
    for sentence in test:
        for token in sentence.tokens:
            form = token.form.casefold()
            lemma = token.lemma.casefold()
            if (
                _word(form)
                and _word(lemma)
                and form != lemma
                and lemma not in learner.training_lemmas
            ):
                eligible.append((form, lemma))

    if not eligible:
        raise ValueError(
            "morphology test split contains no inflected forms with unseen lemmas"
        )

    accepted = correct = 0
    for form, expected in eligible:
        prediction = learner.predict(form)
        if prediction is not None:
            accepted += 1
            correct += int(prediction.lemma == expected)

    return {
        "dataset": {
            "name": "Universal Dependencies English Web Treebank",
            "revision": EWT_REVISION,
            "annotation_license": "CC BY-SA 4.0",
            "split": "train -> test",
            "train_sentences": len(train),
            "test_sentences": len(test),
            "source_text_note": (
                "Original source texts retain source-specific rights; the corpus "
                "is downloaded transiently for evaluation and is not redistributed."
            ),
        },
        "learner": learner.summary(),
        "heldout_unseen_lemma_forms": len(eligible),
        "unique_heldout_forms": len({form for form, _ in eligible}),
        "unique_heldout_lemmas": len({lemma for _, lemma in eligible}),
        "accepted": accepted,
        "correct": correct,
        "coverage": accepted / len(eligible),
        "selective_accuracy": correct / accepted if accepted else 0.0,
        "exact_accuracy_over_all_eligible": correct / len(eligible),
    }


def _learner_syntax_audit(train_path: Path, test_path: Path) -> dict:
    train = read_conllu(train_path)
    test = read_conllu(test_path)
    if not train or not test:
        raise ValueError("learner-English syntax corpus train/test split is empty")

    syntax = SyntacticConstructionMemory().fit_sentences(train)
    total = covered = 0
    by_relation: dict[str, dict[str, int]] = {}
    for sentence in test:
        by_id = {token.token_id: token for token in sentence.tokens}
        for token in sentence.tokens:
            head = by_id.get(token.head)
            if head is None:
                continue
            total += 1
            is_known = syntax.support(head.upos, token.deprel, token.upos) > 0
            covered += int(is_known)
            stats = by_relation.setdefault(
                token.deprel, {"count": 0, "known": 0}
            )
            stats["count"] += 1
            stats["known"] += int(is_known)

    if total == 0 or syntax.observation_count == 0:
        raise ValueError(
            "learner-English treebank contains no usable dependency observations"
        )

    return {
        "dataset": {
            "name": "Universal Dependencies English-ESL / Treebank of Learner English",
            "revision": ESL_REVISION,
            "annotation_license": "CC BY-SA 4.0",
            "split": "train -> test",
            "train_sentences": len(train),
            "test_sentences": len(test),
            "surface_text_included": False,
            "note": (
                "FORM and LEMMA are redacted in this release. This source is used "
                "only for UPOS/dependency construction coverage, not morphology."
            ),
        },
        "learned_construction_types": syntax.construction_count,
        "training_dependency_observations": syntax.observation_count,
        "heldout_dependency_observations": total,
        "heldout_known_construction_observations": covered,
        "heldout_known_construction_coverage": covered / total,
        "per_relation": {
            name: {
                "count": value["count"],
                "known": value["known"],
                "coverage": value["known"] / value["count"],
            }
            for name, value in sorted(by_relation.items())
        },
        "interpretation": (
            "coverage of dependency patterns observed in learner-English training "
            "annotations; this is not dependency parsing accuracy or semantic understanding"
        ),
    }


def evaluate(
    morphology_train_path: Path,
    morphology_test_path: Path,
    syntax_train_path: Path,
    syntax_test_path: Path,
) -> dict:
    return {
        "schema": "WISE.LinguisticCorpusAudit.v2",
        "morphology": _morphology_audit(morphology_train_path, morphology_test_path),
        "learner_english_syntax": _learner_syntax_audit(syntax_train_path, syntax_test_path),
        "limitations": [
            "The English Web Treebank morphology score measures suffix-rewrite transfer on held-out forms whose lemmas do not occur in training.",
            "The English-ESL treebank exposes grammatical annotations but redacts word forms; it is used only for learner-grammar pattern coverage.",
            "Dependency-pattern coverage is not dependency-parsing accuracy.",
            "Neither corpus measures full instruction-to-TaskIR interpretation or unfamiliar-domain meaning induction.",
            "The morphology audit covers suffixal rewrites, not allomorphy, suppletion, compounding, or full derivational semantics.",
            "No corpus rows or source sentences are included in the report artifact.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--morph-train", required=True, type=Path)
    parser.add_argument("--morph-test", required=True, type=Path)
    parser.add_argument("--syntax-train", required=True, type=Path)
    parser.add_argument("--syntax-test", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = evaluate(
        args.morph_train, args.morph_test,
        args.syntax_train, args.syntax_test,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "schema": report["schema"],
        "morphology_eligible": report["morphology"]["heldout_unseen_lemma_forms"],
        "morphology_coverage": report["morphology"]["coverage"],
        "morphology_selective_accuracy": report["morphology"]["selective_accuracy"],
        "learner_syntax_sentences": report["learner_english_syntax"]["dataset"]["test_sentences"],
        "learner_syntax_coverage": report["learner_english_syntax"]["heldout_known_construction_coverage"],
        "output": str(args.output),
    }, sort_keys=True))


if __name__ == "__main__":
    main()
