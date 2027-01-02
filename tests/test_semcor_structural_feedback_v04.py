from types import SimpleNamespace

import pytest

from wise_n.lexical_feedback_v1 import ContextRelationIndex

SENSE_A = "oewn-00001740-n"
SENSE_B = "oewn-00002030-n"


def example(document, sense, features):
    return SimpleNamespace(
        document_id=document,
        genre="news",
        lemma="bank",
        part_of_speech="n",
        gold_synset_id=sense,
        context_terms=("river",),
        context_features=tuple(features),
    )


def test_structural_mode_learns_syntactic_evidence_and_counterevidence():
    training = [
        example("a1", SENSE_A, ("syn:prep_object:river", "p:n:water")),
        example("a2", SENSE_A, ("syn:prep_object:river", "p:n:water")),
        example("a3", SENSE_A, ("syn:prep_object:river",)),
        example("b1", SENSE_B, ("syn:prep_object:river",)),
        example("b2", SENSE_B, ("syn:prep_object:river",)),
    ]
    index = ContextRelationIndex(feature_mode="structural").fit(training)
    candidates = (
        SimpleNamespace(candidate_id="a", synset_id=SENSE_A),
        SimpleNamespace(candidate_id="b", synset_id=SENSE_B),
    )
    heldout = example("heldout", SENSE_A, ("syn:prep_object:river",))
    relations = index.relations_for(heldout, candidates, min_documents=2)
    support = next(
        row for row in relations
        if row.candidate_id == "a" and row.feature == "syn:prep_object:river"
        and row.relation == "supports"
    )
    contradiction = next(
        row for row in relations
        if row.candidate_id == "a" and row.feature == "syn:prep_object:river"
        and row.relation == "contradicts"
    )
    assert support.document_count == 3
    assert contradiction.document_count == 2
    assert all("heldout" not in ref for row in relations for ref in row.evidence_ids)


def test_structural_mode_does_not_fall_back_to_untyped_bag_of_words():
    index = ContextRelationIndex(feature_mode="structural").fit([
        example("a1", SENSE_A, ()),
        example("a2", SENSE_A, ()),
        example("b1", SENSE_B, ()),
        example("b2", SENSE_B, ()),
    ])
    candidates = (SimpleNamespace(candidate_id="a", synset_id=SENSE_A),)
    assert index.relations_for(
        example("heldout", SENSE_A, ()), candidates, min_documents=1
    ) == ()


def test_structural_mode_rejects_unknown_feature_modes():
    with pytest.raises(ValueError, match="feature_mode"):
        ContextRelationIndex(feature_mode="neural-oracle")
