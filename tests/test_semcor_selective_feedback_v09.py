from types import SimpleNamespace

import pytest

from benchmarks.semcor_selective_feedback_v09 import (
    _gate_contradiction_relations,
)


def candidate(name):
    return SimpleNamespace(candidate_id=name, synset_id=f"oewn-{name}")


def relation(candidate_id, kind, documents, feature="syn:test"):
    return SimpleNamespace(
        candidate_id=candidate_id,
        relation=kind,
        document_count=documents,
        feature=feature,
        relation_id=f"{candidate_id}-{kind}-{documents}-{feature}",
    )


def test_gate_keeps_only_strong_contradictions_for_non_top_candidates():
    candidates = (candidate("a"), candidate("b"), candidate("c"))
    rows = (
        relation("a", "contradicts", 8),
        relation("b", "contradicts", 3),
        relation("b", "contradicts", 4),
        relation("c", "supports", 8),
        relation("c", "contradicts", 7),
        relation("missing", "contradicts", 9),
    )
    kept = _gate_contradiction_relations(candidates, rows)
    assert [(row.candidate_id, row.document_count) for row in kept] == [
        ("b", 4), ("c", 7)
    ]


def test_gate_is_deterministic_and_does_not_depend_on_gold_labels():
    candidates = (candidate("a"), candidate("b"))
    rows = [relation("b", "contradicts", 5), relation("a", "supports", 9)]
    assert _gate_contradiction_relations(candidates, rows) == (
        _gate_contradiction_relations(candidates, reversed(rows))
    )


@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_gate_rejects_invalid_thresholds(value):
    candidates = (candidate("a"),)
    with pytest.raises(ValueError):
        _gate_contradiction_relations(
            candidates, (), min_candidate_rank=value
        )
    with pytest.raises(ValueError):
        _gate_contradiction_relations(
            candidates, (), min_documents=value
        )


def test_gate_rejects_duplicate_candidate_ids():
    with pytest.raises(ValueError, match="unique"):
        _gate_contradiction_relations(
            (candidate("a"), candidate("a")), ()
        )
