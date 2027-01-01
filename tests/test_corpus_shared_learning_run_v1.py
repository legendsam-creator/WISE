from __future__ import annotations

from pathlib import Path

from benchmarks.run_corpus_shared_learning_v1 import (
    MajorityCorpusBaseline,
    _iter_ud_documents,
    stable_document_split,
    _sparse_categorical_validation_diagnostics,
)
from wise_n.corpus_learning_v1 import SparseCategoricalCorpusAdapter
from wise_n.learning_memory_v1 import LearningEvidence, LearningExperience


def _experience(example_id, objective, inputs, target, document_id="doc", split="train"):
    return LearningExperience(
        example_id=example_id,
        objective=objective,
        inputs=inputs,
        target=target,
        source="human-fixture",
        source_ref=f"{document_id}/{example_id}",
        document_id=document_id,
        split=split,
        evidence=(LearningEvidence(
            evidence_id=f"ev-{example_id}",
            kind="human_annotation",
            source="fixture",
            source_ref=f"doc/{example_id}",
            confidence=1.0,
        ),),
    )


def test_sparse_categorical_diagnostics_expose_coverage_without_feature_values():
    train = (
        _experience(
            "diag-a1", "diagnostic", {"features": ["shared-cue", "PRIVATE-FEATURE"]},
            {"label": "A"}, document_id="train-A",
        ),
        _experience(
            "diag-a2", "diagnostic", {"features": ["shared-cue"]},
            {"label": "A"}, document_id="train-B",
        ),
        _experience(
            "diag-b1", "diagnostic", {"features": ["other-cue"]},
            {"label": "B"}, document_id="train-C",
        ),
        _experience(
            "diag-b2", "diagnostic", {"features": ["other-cue"]},
            {"label": "B"}, document_id="train-D",
        ),
    )
    dev = (
        _experience(
            "diag-dev-a", "diagnostic",
            {"features": ["shared-cue", "unseen-private-token"]},
            {"label": "A"}, document_id="dev-A", split="dev",
        ),
        _experience(
            "diag-dev-new", "diagnostic",
            {"features": ["dev-only-private-token"]},
            {"label": "C"}, document_id="dev-B", split="dev",
        ),
    )
    adapter = SparseCategoricalCorpusAdapter(
        name="diagnostic-fixture", objective="diagnostic",
        min_confidence=0.51, min_margin=0.0,
    )
    model = adapter.fit(train)
    result = _sparse_categorical_validation_diagnostics(adapter, model, dev)

    assert result["training_label_classes"] == 2
    assert result["training_labels_meeting_document_support"] == 2
    assert result["development_labels_unseen_in_training"] == 1
    assert result["development_examples_with_unseen_labels"] == 1
    assert result["development_feature_occurrences"] == 3
    assert result["development_feature_occurrences_seen_in_training"] == 1
    assert result["development_examples_with_no_seen_features"] == 1
    assert result["feature_values_exported"] is False
    assert result["source_text_exported"] is False
    assert "PRIVATE-FEATURE" not in str(result)
    assert "unseen-private-token" not in str(result)
    assert any(item["target"] == {"label": "A"} and item["correct"] == 1
               for item in result["per_label"])


def test_coreference_threshold_sweep_reports_tradeoffs_without_selecting():
    train = (
        _experience("coref-train-pos-a", "coreference_link",
                    {"features": ["pair=linked", "source=pronoun"]},
                    {"coreferent": True}, "train-pos-a"),
        _experience("coref-train-pos-b", "coreference_link",
                    {"features": ["pair=linked", "source=pronoun"]},
                    {"coreferent": True}, "train-pos-b"),
        _experience("coref-train-neg-a", "coreference_link",
                    {"features": ["pair=unlinked", "source=pronoun"]},
                    {"coreferent": False}, "train-neg-a"),
        _experience("coref-train-neg-b", "coreference_link",
                    {"features": ["pair=unlinked", "source=pronoun"]},
                    {"coreferent": False}, "train-neg-b"),
    )
    development = (
        _experience("coref-dev-pos", "coreference_link",
                    {"features": ["pair=linked", "source=pronoun"]},
                    {"coreferent": True}, "dev-pos", "dev"),
        _experience("coref-dev-neg", "coreference_link",
                    {"features": ["pair=unlinked", "source=pronoun"]},
                    {"coreferent": False}, "dev-neg", "dev"),
        _experience("coref-dev-ambiguous", "coreference_link",
                    {"features": ["source=pronoun"]},
                    {"coreferent": False}, "dev-ambiguous", "dev"),
    )
    adapter = SparseCategoricalCorpusAdapter(
        name="document-coreference-link-v1",
        objective="coreference_link",
        min_support_documents=1,
        min_confidence=0.51,
        min_margin=0.0,
    )
    model = adapter.fit(train)
    result = _sparse_categorical_validation_diagnostics(
        adapter, model, development, train,
    )
    sweep = result["confidence_threshold_sweep"]

    assert sweep
    assert sweep[0]["min_confidence"] == 0.51
    assert sweep[0]["threshold_selected"] is False
    assert sweep[0]["examples"] == len(development)
    assert all(0.0 <= item["coverage"] <= 1.0 for item in sweep)
    assert all(0.0 <= item["positive_precision"] <= 1.0 for item in sweep)
    assert all(0.0 <= item["positive_recall"] <= 1.0 for item in sweep)
    assert "pair=linked" not in str(result)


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



def test_corpus_benchmark_scratch_store_uses_wal_normal_sync(tmp_path: Path):
    from benchmarks.run_corpus_shared_learning_v1 import _open_scratch_learning_store

    store = _open_scratch_learning_store(tmp_path / "scratch.sqlite3")
    try:
        journal_mode = store._conn.execute("PRAGMA journal_mode").fetchone()[0]
        synchronous = store._conn.execute("PRAGMA synchronous").fetchone()[0]
        assert journal_mode.casefold() == "wal"
        assert synchronous == 1  # NORMAL; safe for a disposable, reproducible CI store.
    finally:
        store.close()
