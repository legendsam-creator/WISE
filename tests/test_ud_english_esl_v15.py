from __future__ import annotations

from benchmarks.ud_english_esl_v15 import evaluate


def _row(index, form, lemma, upos, feats, head, relation):
    return "\t".join([
        str(index), form, lemma, upos, upos, feats, str(head), relation, "_", "_"
    ])


def test_external_audit_reports_unseen_lemma_transfer_and_dependency_coverage(tmp_path):
    train = tmp_path / "train.conllu"
    test = tmp_path / "test.conllu"
    train.write_text(
        "\n".join([
            _row(1, "worked", "work", "VERB", "Tense=Past", 0, "root"),
            _row(2, "played", "play", "VERB", "Tense=Past", 1, "conj"),
            _row(3, "tested", "test", "VERB", "Tense=Past", 1, "conj"),
            "",
            _row(1, "walked", "walk", "VERB", "Tense=Past", 0, "root"),
            _row(2, "students", "student", "NOUN", "Number=Plur", 1, "nsubj"),
            "",
        ]),
        encoding="utf-8",
    )
    test.write_text(
        "\n".join([
            _row(1, "jumped", "jump", "VERB", "Tense=Past", 0, "root"),
            _row(2, "pupils", "pupil", "NOUN", "Number=Plur", 1, "nsubj"),
            "",
        ]),
        encoding="utf-8",
    )
    report = evaluate(train, test)
    assert report["morphology"]["heldout_unseen_lemma_forms"] == 2
    assert report["morphology"]["accepted"] >= 1
    assert report["syntax_inventory"]["heldout_dependency_observations"] == 1
    assert "raw" not in report
