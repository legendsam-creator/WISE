from __future__ import annotations

import pytest

from wise_n.compact_symbolic_reasoner_v1 import (
    COMPACT_SYMBOLIC_REASONER_SCHEMA,
    CompactSymbolicReasoner,
)
from wise_n.utterance_meaning_v1 import EntityNode, SemanticRelation, UtteranceMeaning


def _meaning() -> UtteranceMeaning:
    return UtteranceMeaning(
        "compact-symbolic-chain",
        "A zorbit is a mammal; mammals are animals; animals are living.",
        entities=(
            EntityNode("zorbit", "zorbit"),
            EntityNode("mammal", "mammal"),
            EntityNode("animal", "animal"),
            EntityNode("living", "living thing"),
        ),
        relations=(
            SemanticRelation(
                "zorbit-mammal", "zorbit", "subclass_of", "mammal",
                claim_status="asserted",
            ),
            SemanticRelation(
                "mammal-animal", "mammal", "subclass_of", "animal",
                claim_status="asserted",
            ),
            SemanticRelation(
                "animal-living", "animal", "subclass_of", "living",
                claim_status="asserted",
            ),
        ),
    )


def test_compact_reasoner_chains_known_relations_to_infer_unseen_consequence():
    meaning = _meaning()
    result = CompactSymbolicReasoner().reason_meaning(meaning)

    derived = {
        (item.predicate, item.arguments)
        for item in result.reasoning.derived_facts
    }
    assert ("subclass_of", ("zorbit", "animal")) in derived
    assert ("subclass_of", ("zorbit", "living")) in derived
    assert result.schema == COMPACT_SYMBOLIC_REASONER_SCHEMA
    assert result.executable is False
    assert result.reasoning.executable is False


def test_compact_reasoner_preserves_input_and_proof_provenance():
    meaning = _meaning()
    original = meaning.to_dict()
    result = CompactSymbolicReasoner().reason_meaning(meaning)

    assert meaning.to_dict() == original
    derived = next(
        item for item in result.reasoning.derived_facts
        if item.predicate == "subclass_of"
        and item.arguments == ("zorbit", "living")
    )
    assert {"zorbit-mammal", "mammal-animal", "animal-living"}.issubset(
        derived.source_ids
    )


def test_compact_reasoner_exposes_small_default_resource_ceilings():
    reasoner = CompactSymbolicReasoner()

    assert reasoner.reasoner.rulebook.max_facts == 8_000
    assert reasoner.reasoner.rulebook.max_rule_matches == 20_000


def test_compact_reasoner_rejects_invalid_resource_limits():
    from wise_n.rules_engine import Rulebook

    with pytest.raises(ValueError, match="positive integer"):
        Rulebook(max_facts=0)
    with pytest.raises(ValueError, match="positive integer"):
        Rulebook(max_rule_matches=0)


def test_compact_reasoner_rejects_non_meaning_inputs():
    with pytest.raises(TypeError, match="validated UtteranceMeaning"):
        CompactSymbolicReasoner().reason_meaning("not a meaning graph")


def test_compact_reasoner_rejects_boolean_confidence_as_invalid_numeric_input():
    with pytest.raises(ValueError, match="finite number"):
        CompactSymbolicReasoner(minimum_argument_confidence=True)
