from __future__ import annotations

from pathlib import Path

from benchmarks.run_corpus_shared_learning_v1 import (
    MajorityCorpusBaseline,
    _iter_ud_documents,
    stable_document_split,
)
from wise_n.learning_memory_v1 import LearningEvidence, LearningExperience


def _experience(example_id, objective, inputs, target):
    return LearningExperience(
        example_id=example_id,
        objective=objective,
        inputs=inputs,
        target=target,
        source="human-fixture",
        source_ref=f"doc/{example_id}",
        document_id="doc",
        split="train",
        evidence=(LearningEvidence(
            evidence_id=f"ev-{example_id}",
            kind="human_annotation",
            source="fixture",
            source_ref=f"doc/{example_id}",
            confidence=1.0,
        ),),
    )


def test_stable_masc_document_split_is_reproducible_and_valid():
    first = stable_document_split("MASC", "written/110CYL067.conll")
    second = stable_document_split("MASC", "written/110CYL067.conll")
    assert first == second
    assert first in {"train", "dev", "test"}


def test_ud_document_iterator_preserves_newdoc_groups(tmp_path: Path):
    path = tmp_path / "fixture.conllu"
    path.write_text(
        "# newdoc id = source-document-A\n"
        "# sent_id = source-document-A-0001\n"
        "1\tAlice\tAlice\tPROPN\tNNP\tNumber=Sing\t2\tnsubj\t_\t_\n"
        "2\tarrived\tarrive\tVERB\tVBD\tTense=Past\t0\troot\t_\t_\n"
        "\n"
        "# newdoc id = source-document-B\n"
        "# sent_id = source-document-B-0001\n"
        "1\tBen\tBen\tPROPN\tNNP\tNumber=Sing\t2\tnsubj\t_\t_\n"
        "2\tleft\tleave\tVERB\tVBD\tTense=Past\t0\troot\t_\t_\n"
        "\n",
        encoding="utf-8",
    )
    docs = list(_iter_ud_documents(path))
    assert [item[0] for item in docs] == [
        "source-document-A", "source-document-B",
    ]
    assert all("# sent_id =" in item[1] for item in docs)


def test_reserved_ud_counter_reads_document_markers_only(tmp_path: Path):
    from benchmarks.run_corpus_shared_learning_v1 import _reserved_ud_document_ids

    path = tmp_path / "heldout.conllu"
    path.write_text(
        "# newdoc id = heldout-A\n"
        "# sent_id = heldout-A-0001\n"
        "1\\tFORM-MUST-NOT-BE-READ\\tLEMMA\\tNOUN\\t_\\t_\\t0\\troot\\t_\\t_\n"
        "\n"
        "# newdoc id = heldout-B\n"
        "# sent_id = heldout-B-0001\n"
        "1\\tOTHER-FORM\\tOTHER-LEMMA\\tVERB\\t_\\t_\\t0\\troot\\t_\\t_\n"
        "\n",
        encoding="utf-8",
    )
    assert _reserved_ud_document_ids(path) == ("heldout-A", "heldout-B")


def test_semcor_baseline_is_lemma_and_pos_conditioned_mfs():
    rows = (
        _experience("a1", "word_sense",
                    {"lemma": "bank", "part_of_speech": "n"},
                    {"synset_id": "bank.n.01"}),
        _experience("a2", "word_sense",
                    {"lemma": "bank", "part_of_speech": "n"},
                    {"synset_id": "bank.n.01"}),
        _experience("a3", "word_sense",
                    {"lemma": "bank", "part_of_speech": "n"},
                    {"synset_id": "bank.n.02"}),
        _experience("a4", "word_sense",
                    {"lemma": "bank", "part_of_speech": "v"},
                    {"synset_id": "bank.v.01"}),
    )
    baseline = MajorityCorpusBaseline("word_sense")
    model = baseline.fit(rows)
    assert baseline.predict(model, {"lemma": "bank", "part_of_speech": "n"}) == {
        "synset_id": "bank.n.01"
    }
    assert baseline.predict(model, {"lemma": "bank", "part_of_speech": "v"}) == {
        "synset_id": "bank.v.01"
    }



def test_masc_archive_member_filter_excludes_appledouble_sidecars():
    from benchmarks.run_corpus_shared_learning_v1 import _masc_conll_member_names

    names = (
        "masc-conll/data/written/110CYL067.conll",
        "__MACOSX/masc-conll/data/written/._110CYL067.conll",
        "masc-conll/data/written/._110CYL067.conll",
        "masc-conll/README.txt",
        "masc-conll/data/written/",
    )
    assert _masc_conll_member_names(names) == (
        "masc-conll/data/written/110CYL067.conll",
    )
