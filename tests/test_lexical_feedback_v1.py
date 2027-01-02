from types import SimpleNamespace

import pytest

from wise_n.lexical_feedback_v1 import (
    ContextRelationIndex,
    ContextualSenseRelation,
    LexicalSenseCandidate,
    LexicalSenseFeedbackEngine,
    candidates_from_mention,
)
from wise_n.utterance_meaning_v1 import MeaningCandidate, MeaningMention


SENSE_A = "oewn-00001740-n"
SENSE_B = "oewn-00002030-n"


def _example(document, synset, terms=("river",), *, lemma="bank", pos="n"):
    return SimpleNamespace(
        document_id=document,
        genre="news",
        sentence_id="s1",
        token_index=2,
        lemma=lemma,
        part_of_speech=pos,
        gold_synset_id=synset,
        context_terms=tuple(terms),
    )


def _candidates(evidence_a=()):
    return (
        LexicalSenseCandidate("bank-a", SENSE_A, tuple(evidence_a)),
        LexicalSenseCandidate("bank-b", SENSE_B),
    )


def test_training_document_relations_provide_independent_support_and_counterevidence():
    train = [
        _example("a1", SENSE_A),
        _example("a2", SENSE_A),
        _example("a3", SENSE_A),
        _example("b1", SENSE_B),
    ]
    index = ContextRelationIndex().fit(train)
    test = _example("heldout", SENSE_A)
    candidates = _candidates()
    relations = index.relations_for(test, candidates, min_documents=2)

    support = [r for r in relations if r.candidate_id == "bank-a" and r.relation == "supports"]
    contradiction = [r for r in relations if r.candidate_id == "bank-b" and r.relation == "contradicts"]
    assert support and support[0].document_count == 3
    assert contradiction and contradiction[0].document_count == 3
    assert all("heldout" not in ref for row in relations for ref in row.evidence_ids)


def test_feedback_reranks_candidates_without_selecting_or_promoting_them():
    train = [
        _example("a1", SENSE_A),
        _example("a2", SENSE_A),
        _example("a3", SENSE_A),
        _example("b1", SENSE_B),
    ]
    index = ContextRelationIndex().fit(train)
    candidates = _candidates()
    relations = index.relations_for(_example("test", SENSE_A), candidates, min_documents=2)
    result = LexicalSenseFeedbackEngine().rerank(
        "mention-bank", candidates, {"bank-a": 0.5, "bank-b": 0.5},
        relations, weight=0.5,
    )

    assert result.ranked_candidates[0][0] == "bank-a"
    assert result.executable is False
    assert result.selected_candidate_id is None
    by_id = {item.candidate_id: item for item in result.feedback}
    assert by_id["bank-a"].disposition == "corroborated"
    assert by_id["bank-b"].disposition == "contradicted"
    assert by_id["bank-a"].supporting_evidence_ids
    assert by_id["bank-b"].contradicting_evidence_ids


def test_positive_and_negative_context_relations_are_reported_as_conflicted():
    train = [
        _example("a1", SENSE_A, ("river",)),
        _example("a2", SENSE_A, ("river",)),
        _example("b1", SENSE_B, ("money",)),
        _example("b2", SENSE_B, ("money",)),
    ]
    index = ContextRelationIndex().fit(train)
    candidates = _candidates()
    relations = index.relations_for(
        _example("test", SENSE_A, ("river", "money")),
        candidates,
        min_documents=2,
    )
    result = LexicalSenseFeedbackEngine().rerank(
        "mention-bank", candidates, {"bank-a": 0.5, "bank-b": 0.5},
        relations, weight=0.1,
    )
    by_id = {item.candidate_id: item for item in result.feedback}
    assert by_id["bank-a"].disposition == "conflicted"
    assert by_id["bank-a"].supporting_relation_ids
    assert by_id["bank-a"].contradicting_relation_ids


def test_candidate_cannot_use_its_own_evidence_as_support():
    candidate = LexicalSenseCandidate("bank-a", SENSE_A, ("doc-ref-1",))
    relation = ContextualSenseRelation(
        "relation-1", "bank-a", SENSE_A, "river", "supports", 4,
        ("doc-ref-1",),
    )
    result = LexicalSenseFeedbackEngine().rerank(
        "mention-bank", (candidate,), {"bank-a": 1.0}, (relation,), weight=0.5,
    )
    assert result.feedback[0].disposition == "unresolved"
    assert result.feedback[0].supporting_evidence_ids == ()


def test_zero_weight_preserves_the_baseline_order():
    candidates = _candidates()
    relation = ContextualSenseRelation(
        "relation-1", "bank-b", SENSE_B, "river", "supports", 20,
        ("doc-ref-2",),
    )
    result = LexicalSenseFeedbackEngine().rerank(
        "mention-bank", candidates, {"bank-a": 0.6, "bank-b": 0.4},
        (relation,), weight=0.0,
    )
    assert result.ranked_candidates[0][0] == "bank-a"
    assert result.feedback[1].score_adjustment == 0.0


def test_unknown_candidate_relations_are_ignored_and_scores_are_validated():
    candidates = _candidates()
    relation = ContextualSenseRelation(
        "relation-1", "not-a-candidate", SENSE_A, "river", "supports", 2,
        ("doc-ref-3",),
    )
    result = LexicalSenseFeedbackEngine().rerank(
        "mention-bank", candidates, {"bank-a": 0.5, "bank-b": 0.5},
        (relation,),
    )
    assert all(item.disposition == "unresolved" for item in result.feedback)
    with pytest.raises(ValueError, match="finite and non-negative"):
        LexicalSenseFeedbackEngine().rerank(
            "mention-bank", candidates, {"bank-a": -1.0, "bank-b": 0.5}, (),
        )


def test_context_index_requires_fit_and_rejects_invalid_minimum_document_count():
    index = ContextRelationIndex()
    with pytest.raises(RuntimeError, match="fitted"):
        index.relations_for(_example("test", SENSE_A), _candidates())
    index.fit([_example("train", SENSE_A)])
    with pytest.raises(ValueError, match="min_documents"):
        index.relations_for(_example("test", SENSE_A), _candidates(), min_documents=0)


def test_candidates_are_adapted_from_meaning_mentions_without_selection():
    mention = MeaningMention(
        "mention-1", "bank", 0, 4,
        grounding_status="ambiguous",
        candidates=(
            MeaningCandidate("bank-a", f"{SENSE_A}: financial institution",
                             "wordnet_synset_candidate", "OpenEnglishWordNet",
                             evidence_ids=("ev-a",)),
            MeaningCandidate("bank-b", f"{SENSE_B}: sloping land",
                             "wordnet_synset_candidate", "OpenEnglishWordNet",
                             evidence_ids=("ev-b",)),
            MeaningCandidate("other", "unrelated", "entity_candidate", "parser"),
        ),
    )
    candidates = candidates_from_mention(mention)
    assert [(item.candidate_id, item.synset_id) for item in candidates] == [
        ("bank-a", SENSE_A), ("bank-b", SENSE_B),
    ]
    assert candidates[0].evidence_ids == ("ev-a",)

def test_index_fit_streams_document_order_and_rejects_unsorted_input():
    ordered = (
        _example("a1", SENSE_A),
        _example("a2", SENSE_A),
        _example("b1", SENSE_B),
    )
    index = ContextRelationIndex().fit(iter(ordered))
    assert len(index.training_documents) == 3
    # The unused per-term provenance list was the largest avoidable duplicate
    # allocation in the original implementation.
    assert not hasattr(index, "_term_refs")

    with pytest.raises(ValueError, match="ordered by genre and document_id"):
        ContextRelationIndex().fit(iter((
            _example("b1", SENSE_B),
            _example("a1", SENSE_A),
        )))
