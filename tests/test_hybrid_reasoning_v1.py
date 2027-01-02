from dataclasses import replace

import pytest

from wise_n.utterance_meaning_v1 import (
    EntityNode,
    MeaningEvidence,
    SemanticRelation,
    UtteranceMeaning,
)
from wise_n.hybrid_reasoning_v1 import HybridReasoningEngine


def _meaning(*, candidate_label="subclass_of", candidate_polarity="positive",
             include_negative=False, include_positive=False):
    entities = (
        EntityNode("fox", "fox"),
        EntityNode("mammal", "mammal"),
        EntityNode("animal", "animal"),
        EntityNode("bird", "bird"),
    )
    evidence = [
        MeaningEvidence("ev-fox-mammal", "human_review", "fox is a mammal", "reviewer"),
        MeaningEvidence("ev-mammal-animal", "human_review", "mammal is an animal", "reviewer"),
        MeaningEvidence("ev-candidate", "parser_hypothesis", "candidate relation", "parser"),
    ]
    relations = [
        SemanticRelation(
            "r-fox-mammal", "fox", "subclass_of", "mammal",
            claim_status="asserted", evidence_ids=("ev-fox-mammal",),
        ),
        SemanticRelation(
            "r-mammal-animal", "mammal", "subclass_of", "animal",
            claim_status="asserted", evidence_ids=("ev-mammal-animal",),
        ),
        SemanticRelation(
            "r-candidate", "fox", candidate_label, "animal",
            polarity=candidate_polarity, claim_status="hypothesized",
            confidence=0.35, evidence_ids=("ev-candidate",),
        ),
    ]
    if include_negative:
        evidence.append(MeaningEvidence(
            "ev-negative", "human_review", "fox is not a bird", "reviewer",
        ))
        relations.append(SemanticRelation(
            "r-negative", "fox", "subclass_of", "bird",
            polarity="negative", claim_status="asserted",
            evidence_ids=("ev-negative",),
        ))
        relations[2] = replace(relations[2], target_id="bird")
    if include_positive:
        evidence.append(MeaningEvidence(
            "ev-positive", "human_review", "fox is a bird", "reviewer",
        ))
        relations.append(SemanticRelation(
            "r-positive", "fox", "subclass_of", "bird",
            claim_status="asserted", evidence_ids=("ev-positive",),
        ))
        relations[2] = replace(relations[2], target_id="bird")
    return UtteranceMeaning(
        "utterance-1", "A fox is an animal.",
        entities=entities, relations=tuple(relations), evidence=tuple(evidence),
    )


def test_independent_rule_support_flows_back_to_semantic_candidate():
    meaning = _meaning()
    result = HybridReasoningEngine().run(meaning)

    assert result.schema == "WISE.HybridReasoning.v1"
    assert result.executable is False
    assert len(result.rounds) == 1
    feedback = result.feedback[0]
    assert feedback.disposition == "corroborated"
    assert feedback.reason == "independent_evidence_supports_candidate_relation"
    assert feedback.supporting_fact_ids
    assert {"ev-fox-mammal", "ev-mammal-animal"}.issubset(feedback.evidence_ids)


def test_opposite_derived_polarity_contradicts_candidate():
    meaning = _meaning(include_negative=True)
    meaning = replace(
        meaning,
        relations=(meaning.relations[2], meaning.relations[3]),
        entities=(EntityNode("fox", "fox"), EntityNode("bird", "bird")),
        evidence=(meaning.evidence[2], meaning.evidence[3]),
    )
    result = HybridReasoningEngine().run(meaning)
    assert result.feedback[0].disposition == "contradicted"
    assert result.feedback[0].counterevidence_fact_ids


def test_positive_and_negative_evidence_is_reported_as_conflicted():
    meaning = _meaning(include_negative=True, include_positive=True)
    result = HybridReasoningEngine().run(meaning)
    assert result.feedback[0].disposition == "conflicted"


def test_unsupported_relation_policy_stays_unresolved():
    meaning = _meaning(candidate_label="causes")
    result = HybridReasoningEngine().run(meaning)
    assert result.feedback[0].disposition == "unresolved"
    assert result.feedback[0].reason == "no_validated_relation_policy"


def test_candidate_is_never_promoted_automatically():
    meaning = _meaning()
    result = HybridReasoningEngine().run(meaning)
    candidate = next(item for item in result.final_meaning.relations
                     if item.relation_id == "r-candidate")
    assert candidate.claim_status == "hypothesized"
    assert meaning.relations[2].claim_status == "hypothesized"


def test_feedback_refiner_can_request_a_bounded_second_reasoning_round():
    meaning = _meaning()
    calls = []

    def refine(current, feedback):
        calls.append(feedback)
        relations = tuple(
            replace(item, confidence=0.45)
            if item.relation_id == "r-candidate" else item
            for item in current.relations
        )
        return replace(current, relations=relations)

    result = HybridReasoningEngine().run(meaning, refiner=refine, max_rounds=2)
    assert len(calls) == 1
    assert len(result.rounds) == 2
    assert result.rounds[0].meaning_fingerprint != result.rounds[1].meaning_fingerprint
    assert result.final_meaning.relations[2].confidence == 0.45
    assert meaning.relations[2].confidence == 0.35


def test_feedback_refiner_cannot_promote_candidate_to_truth():
    meaning = _meaning()

    def unsafe_refine(current, feedback):
        relations = tuple(
            replace(item, claim_status="asserted")
            if item.relation_id == "r-candidate" else item
            for item in current.relations
        )
        return replace(current, relations=relations)

    with pytest.raises(ValueError, match="cannot promote"):
        HybridReasoningEngine().run(meaning, refiner=unsafe_refine, max_rounds=2)


def test_feedback_refiner_must_preserve_existing_evidence():
    meaning = _meaning()

    def unsafe_refine(current, feedback):
        evidence = tuple(
            replace(item, value="changed evidence")
            if item.evidence_id == "ev-candidate" else item
            for item in current.evidence
        )
        return replace(current, evidence=evidence)

    with pytest.raises(ValueError, match="preserve all existing evidence"):
        HybridReasoningEngine().run(meaning, refiner=unsafe_refine, max_rounds=2)


@pytest.mark.parametrize("value", [0, -1, 9, True, 1.5])
def test_round_limit_is_bounded(value):
    with pytest.raises(ValueError, match="max_rounds"):
        HybridReasoningEngine().run(_meaning(), max_rounds=value)


def test_refiner_must_preserve_source_utterance():
    meaning = _meaning()

    def unsafe_refine(current, feedback):
        return replace(current, text="Different source text")

    with pytest.raises(ValueError, match="source text"):
        HybridReasoningEngine().run(meaning, refiner=unsafe_refine, max_rounds=2)
