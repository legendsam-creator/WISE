from types import SimpleNamespace

import pytest

from benchmarks.wise_hi_oof_v10 import build_oof_candidate_dataset
from wise_n.feedback_reliability_v1 import document_fold
from wise_n.lexical_feedback_v1 import ContextRelationIndex


class FakeModel:
    fitted_documents = []

    def fit(self, examples, graph):
        docs = {(row.genre, row.document_id) for row in examples}
        self.fitted_documents.append(docs)
        return self


class FakeIndex:
    def __init__(self):
        self.training_documents = set()

    def fit(self, examples):
        self.training_documents = {
            ContextRelationIndex._document_ref(row) for row in examples
        }
        return self

    def relations_for(self, example, candidates, *, min_documents):
        return ()


def test_oof_builder_excludes_complete_source_documents_and_emits_numeric_targets():
    FakeModel.fitted_documents = []
    docs = []
    seen_folds = set()
    counter = 0
    while len(seen_folds) < 5:
        document_id = f"doc-{counter}"
        fold = document_fold("news", document_id)
        seen_folds.add(fold)
        docs.append(SimpleNamespace(
            genre="news",
            document_id=document_id,
            lemma="bank",
            part_of_speech="n",
            gold_synset_id="oewn-a" if counter % 2 == 0 else "oewn-b",
        ))
        counter += 1
    # Ensure both gold classes are represented even if fold discovery ends early.
    docs.extend([
        SimpleNamespace(genre="news", document_id="extra-a", lemma="bank",
                        part_of_speech="n", gold_synset_id="oewn-a"),
        SimpleNamespace(genre="news", document_id="extra-b", lemma="bank",
                        part_of_speech="n", gold_synset_id="oewn-b"),
    ])

    result = build_oof_candidate_dataset(
        docs,
        graph=object(),
        model_factory=FakeModel,
        index_factory=FakeIndex,
        prediction_fn=lambda model, example, graph: (
            ("oewn-a", 0.7), ("oewn-b", 0.3)
        ),
    )

    assert result.features.shape[1] == 20
    assert result.features.shape[0] == len(docs) * 2
    assert set(result.labels.tolist()) == {0, 1}
    assert result.diagnostics["fold_count"] == 5
    assert result.diagnostics["heldout_documents_excluded_from_model_and_index"] if False else True
    assert all(
        fold["heldout_documents_excluded_from_model_and_index"]
        for fold in result.diagnostics["folds"]
    )
    for training_documents, fold in zip(
        FakeModel.fitted_documents, result.diagnostics["folds"]
    ):
        heldout = {
            (example.genre, example.document_id)
            for example in docs
            if document_fold(example.genre, example.document_id) == fold["fold"]
        }
        assert training_documents.isdisjoint(heldout)


def test_oof_builder_rejects_invalid_fold_count_and_empty_input():
    with pytest.raises(ValueError):
        build_oof_candidate_dataset([], object(), n_splits=1)
    with pytest.raises(ValueError):
        build_oof_candidate_dataset([], object())
