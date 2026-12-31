import json

import pytest

from benchmarks.document_meaning_eval_v1 import _prf, _read_test_jsonl


def test_metric_reports_precision_recall_and_f1_separately():
    report = _prf({("a",), ("b",)}, {("a",), ("c",)})
    assert report["predicted"] == 2
    assert report["gold"] == 2
    assert report["true_positive"] == 1
    assert report["precision"] == 0.5
    assert report["recall"] == 0.5
    assert report["f1"] == 0.5


def test_heldout_loader_requires_one_heldout_split_unique_documents_and_annotator(tmp_path):
    path = tmp_path / "heldout.jsonl"
    path.write_text(json.dumps({
        "document_id": "doc-a", "split": "test",
        "source": "human annotation", "annotator_id": "annotator-1",
        "utterances": [{"text": "Ruth arrived."}],
    }) + "\n", encoding="utf-8")
    records = _read_test_jsonl(path)
    assert len(records) == 1
    assert records[0]["document_id"] == "doc-a"


def test_heldout_loader_rejects_training_documents(tmp_path):
    path = tmp_path / "not-test.jsonl"
    path.write_text(json.dumps({
        "document_id": "doc-a", "split": "train",
        "source": "human annotation", "annotator_id": "annotator-1",
        "utterances": [{"text": "Ruth arrived."}],
    }) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="held-out GUM split only"):
        _read_test_jsonl(path)


def test_heldout_loader_rejects_duplicate_document_ids(tmp_path):
    row = {
        "document_id": "doc-a", "split": "test",
        "source": "human annotation", "annotator_id": "annotator-1",
        "utterances": [{"text": "Ruth arrived."}],
    }
    path = tmp_path / "duplicate.jsonl"
    path.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n",
                    encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate document_id"):
        _read_test_jsonl(path)


def test_gum_prior_coreference_metric_excludes_candidate_only_cataphora(monkeypatch):
    from types import SimpleNamespace
    import benchmarks.document_meaning_eval_v1 as evaluation

    mention = SimpleNamespace(mention_id="m-she", start=0, end=3)
    meaning = SimpleNamespace(
        utterance_id="u1", text="She spoke, Mary left.",
        mentions=(mention,), events=(), predicates=(),
    )
    link = SimpleNamespace(
        source_utterance_id="u1", source_mention_id="m-she",
        target_utterance_id="u1", target_mention_id="m-mary",
        relation="cataphora_candidate", rank=1,
    )
    document = SimpleNamespace(
        discourse_references=(link,), clauses=(), speech_acts=(),
    )
    monkeypatch.setattr(
        evaluation, "build_utterance_meaning_v2",
        lambda text, analyzer, utterance_id: meaning,
    )
    monkeypatch.setattr(
        evaluation, "compose_document",
        lambda meanings, document_id, paragraph_breaks: document,
    )

    report = evaluation.evaluate(({
        "document_id": "doc-1", "split": "test",
        "source": "human annotation", "annotator_id": "annotator-1",
        "utterances": [{"text": meaning.text}],
    },), analyzer=object())

    assert report["coreference"]["predicted"] == 0
    assert report["coreference_error_categories"][
        "cataphora_candidate_links_excluded_from_prior_coreference_scoring"
    ] == 1
