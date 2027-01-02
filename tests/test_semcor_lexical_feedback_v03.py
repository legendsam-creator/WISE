import random

from benchmarks.semcor_lexical_feedback_v03 import _randomized_relations
from wise_n.lexical_feedback_v1 import (
    ContextualSenseRelation,
    LexicalSenseCandidate,
)


def test_randomized_control_reassigns_every_relation_and_preserves_count():
    candidates = (
        LexicalSenseCandidate("candidate-a", "oewn-00001740-n"),
        LexicalSenseCandidate("candidate-b", "oewn-00002030-n"),
    )
    relations = (
        ContextualSenseRelation(
            "relation-a", "candidate-a", "oewn-00001740-n",
            "river", "supports", 3, ("semcor-doc:one",),
        ),
        ContextualSenseRelation(
            "relation-b", "candidate-b", "oewn-00002030-n",
            "money", "supports", 4, ("semcor-doc:two",),
        ),
    )
    randomized = _randomized_relations(relations, candidates, random.Random(7))

    assert len(randomized) == len(relations)
    assert all(
        original.candidate_id != shuffled.candidate_id
        for original, shuffled in zip(relations, randomized)
    )
    assert {row.feature for row in randomized} == {"river", "money"}
