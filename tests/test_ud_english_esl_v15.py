from __future__ import annotations

import pytest

from benchmarks.ud_english_esl_v15 import evaluate
from wise_n.linguistic_analysis_v15 import (
    SyntacticConstructionMemory,
    parse_conllu,
)


def _row(index, form, lemma, upos, feats, head, relation):
    return "\t".join([
        str(index), form, lemma, upos, upos, feats, str(head), relation, "_", "_"
    ])


def test_parser_retains_redacted_learner_tokens_for_syntax_annotations():
    redacted = "\n".join([
        "# sent_id = learner-1",
        _row(1, "_", "_", "NOUN", "Number=Plur", 2, "nsubj"),
        _row(2, "_", "_", "VERB", "Tense=Pres", 0, "root"),
        _row(3, "_", "_", "NOUN", "Number=Sing", 2, "obj"),
        "",
    ])
    sentences = parse_conllu(redacted)
    assert len(sentences) == 1
    assert len(sentences[0].tokens) == 3
    syntax = SyntacticConstructionMemory().fit_sentences(sentences)
    assert syntax.support("VERB", "nsubj", "NOUN") == 1
    assert syntax.support("VERB", "obj", "NOUN") == 1


def test_external_audit_uses_word_visible_morphology_and_redacted_learner_syntax(tmp_path):
    morph_train = tmp_path / "ewt-train.conllu"
    morph_test = tmp_path / "ewt-test.conllu"
    syntax_train = tmp_path / "esl-train.conllu"
    syntax_test = tmp_path / "esl-test.conllu"

    morph_train.write_text("\n".join([
        "# sent_id = m1",
        _row(1, "worked", "work", "VERB", "Tense=Past", 0, "root"),
        _row(2, "played", "play", "VERB", "Tense=Past", 1, "conj"),
        _row(3, "tested", "test", "VERB", "Tense=Past", 1, "conj"),
        "",
        "# sent_id = m2",
        _row(1, "walked", "walk", "VERB", "Tense=Past", 0, "root"),
        _row(2, "students", "student", "NOUN", "Number=Plur", 1, "nsubj"),
        "",
    ]), encoding="utf-8")
    morph_test.write_text("\n".join([
        "# sent_id = m3",
        _row(1, "jumped", "jump", "VERB", "Tense=Past", 0, "root"),
        _row(2, "pupils", "pupil", "NOUN", "Number=Plur", 1, "nsubj"),
        "",
    ]), encoding="utf-8")

    syntax_train.write_text("\n".join([
        "# sent_id = s1",
        _row(1, "_", "_", "NOUN", "Number=Plur", 2, "nsubj"),
        _row(2, "_", "_", "VERB", "Tense=Pres", 0, "root"),
        _row(3, "_", "_", "NOUN", "Number=Plur", 2, "obj"),
        "",
    ]), encoding="utf-8")
    syntax_test.write_text("\n".join([
        "# sent_id = s2",
        _row(1, "_", "_", "NOUN", "Number=Sing", 2, "nsubj"),
        _row(2, "_", "_", "VERB", "Tense=Past", 0, "root"),
        _row(3, "_", "_", "NOUN", "Number=Sing", 2, "obj"),
        "",
    ]), encoding="utf-8")

    report = evaluate(morph_train, morph_test, syntax_train, syntax_test)
    assert report["morphology"]["heldout_unseen_lemma_forms"] == 2
    assert report["morphology"]["accepted"] >= 1
    assert report["learner_english_syntax"]["heldout_dependency_observations"] == 2
    assert report["learner_english_syntax"]["heldout_known_construction_coverage"] == 1.0
    assert report["learner_english_syntax"]["dataset"]["surface_text_included"] is False
    assert "jumped" not in str(report)


def test_morphology_audit_fails_instead_of_passing_an_empty_or_redacted_morphology_source(tmp_path):
    empty_train = tmp_path / "empty-train.conllu"
    empty_test = tmp_path / "empty-test.conllu"
    syntax_train = tmp_path / "syntax-train.conllu"
    syntax_test = tmp_path / "syntax-test.conllu"
    empty_train.write_text(
        _row(1, "_", "_", "NOUN", "Number=Sing", 0, "root") + "\n\n",
        encoding="utf-8",
    )
    empty_test.write_text(
        _row(1, "_", "_", "NOUN", "Number=Plur", 0, "root") + "\n\n",
        encoding="utf-8",
    )
    syntax_train.write_text(
        _row(1, "_", "_", "NOUN", "Number=Sing", 2, "nsubj") + "\n" +
        _row(2, "_", "_", "VERB", "Tense=Pres", 0, "root") + "\n\n",
        encoding="utf-8",
    )
    syntax_test.write_text(
        _row(1, "_", "_", "NOUN", "Number=Plur", 2, "nsubj") + "\n" +
        _row(2, "_", "_", "VERB", "Tense=Past", 0, "root") + "\n\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="no usable surface-form/lemma"):
        evaluate(empty_train, empty_test, syntax_train, syntax_test)


def test_audit_reports_selective_accuracy_and_coverage_separately(tmp_path):
    morph_train = tmp_path / "morph-train.conllu"
    morph_test = tmp_path / "morph-test.conllu"
    syntax_train = tmp_path / "syntax-train.conllu"
    syntax_test = tmp_path / "syntax-test.conllu"
    morph_train.write_text("\n".join([
        _row(1, "worked", "work", "VERB", "Tense=Past", 0, "root"),
        _row(2, "played", "play", "VERB", "Tense=Past", 1, "conj"),
        _row(3, "tested", "test", "VERB", "Tense=Past", 1, "conj"),
        "",
    ]), encoding="utf-8")
    morph_test.write_text("\n".join([
        _row(1, "jumped", "jump", "VERB", "Tense=Past", 0, "root"),
        "",
    ]), encoding="utf-8")
    syntax_train.write_text("\n".join([
        _row(1, "_", "_", "NOUN", "Number=Sing", 2, "nsubj"),
        _row(2, "_", "_", "VERB", "Tense=Pres", 0, "root"),
        "",
    ]), encoding="utf-8")
    syntax_test.write_text("\n".join([
        _row(1, "_", "_", "NOUN", "Number=Plur", 2, "nsubj"),
        _row(2, "_", "_", "VERB", "Tense=Past", 0, "root"),
        "",
    ]), encoding="utf-8")
    report = evaluate(morph_train, morph_test, syntax_train, syntax_test)
    morphology = report["morphology"]
    assert 0.0 <= morphology["coverage"] <= 1.0
    assert 0.0 <= morphology["selective_accuracy"] <= 1.0
    assert 0.0 <= morphology["exact_accuracy_over_all_eligible"] <= 1.0
