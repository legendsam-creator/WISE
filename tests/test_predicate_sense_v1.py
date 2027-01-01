from types import SimpleNamespace

import pytest

from wise_n.predicate_sense_v1 import PredicateRolesetDisambiguatorV1


def _sentence(document_id, roleset, left, right, predicate_surface="bank"):
    tokens = (left, predicate_surface, right)
    return SimpleNamespace(
        document_id=document_id,
        tokens=tokens,
        pos=("NN", "VB", "NN"),
        heads=(1, -1, 1),
        dependency_relations=("nsubj", "root", "obj"),
        predicates=(SimpleNamespace(token_index=1, lemma="bank", roleset=roleset),),
    )


def test_predicate_roleset_model_uses_context_and_separates_rolesets():
    train = []
    for index in range(8):
        train.append(_sentence(f"finance-{index}", "bank.01", "money", "loan"))
        train.append(_sentence(f"river-{index}", "bank.02", "river", "shore"))
    model = PredicateRolesetDisambiguatorV1().fit_gold_sentences(train)
    finance = model.predict(_sentence("new-finance", "bank.01", "money", "loan"),
                            _sentence("new-finance", "bank.01", "money", "loan").predicates[0])
    river_sentence = _sentence("new-river", "bank.02", "river", "shore")
    river = model.predict(river_sentence, river_sentence.predicates[0])
    assert finance.roleset == "bank.01"
    assert river.roleset == "bank.02"
    assert finance.confidence > 0.5
    assert river.confidence > 0.5


def test_predicate_roleset_model_does_not_generalize_across_lemmas():
    model = PredicateRolesetDisambiguatorV1().fit_gold_sentences([
        _sentence("d1", "bank.01", "money", "loan"),
        _sentence("d2", "bank.01", "money", "loan"),
    ])
    sentence = _sentence("d3", "river.01", "river", "shore")
    prediction = model.predict(sentence, SimpleNamespace(token_index=1, lemma="shore", roleset="shore.01"))
    assert prediction.roleset is None
    assert prediction.status == "unseen_predicate"


def test_calibration_rejects_train_document_overlap():
    train = [_sentence("same", "bank.01", "money", "loan")]
    model = PredicateRolesetDisambiguatorV1().fit_gold_sentences(train)
    with pytest.raises(ValueError, match="overlap"):
        model.calibrate(train)


def test_calibration_fails_closed_with_too_few_independent_documents():
    train = []
    for index in range(8):
        train.append(_sentence(f"train-finance-{index}", "bank.01", "money", "loan"))
        train.append(_sentence(f"train-river-{index}", "bank.02", "river", "shore"))
    model = PredicateRolesetDisambiguatorV1().fit_gold_sentences(train)
    validation = [
        _sentence(f"dev-{index}", "bank.01", "money", "loan")
        for index in range(5)
    ]
    model.calibrate(validation, minimum_examples=2, minimum_documents=10)
    assert model.calibrated is False
    assert model.selected_roleset(validation[0], validation[0].predicates[0]) is None
