from types import SimpleNamespace

from benchmarks.semcor_oof_reliability_v10 import _rank_from_reliability


class FixedReliability:
    def predict_proba(self, features):
        assert features.shape == (4, 20)
        return [0.1, 0.9, 0.8, 0.2]


class EmptyEvidenceIndex:
    def relations_for(self, example, candidates, *, min_documents):
        return ()


def test_reliability_scores_rerank_candidates_without_gold_labels():
    examples = [
        SimpleNamespace(lemma="bank", part_of_speech="n", gold_synset_id="oewn-x"),
        SimpleNamespace(lemma="pilot", part_of_speech="n", gold_synset_id="oewn-y"),
    ]
    baseline = [
        (("oewn-a", 0.7), ("oewn-b", 0.3)),
        (("oewn-c", 0.6), ("oewn-d", 0.4)),
    ]
    ranked = _rank_from_reliability(
        examples, baseline, EmptyEvidenceIndex(), FixedReliability()
    )
    assert ranked[0][0][0] == "oewn-b"
    assert ranked[1][0][0] == "oewn-c"
    assert all(abs(sum(score for _, score in row) - 1.0) < 1e-12 for row in ranked)
