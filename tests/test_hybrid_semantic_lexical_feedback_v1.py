from types import SimpleNamespace

from wise_n.hybrid_semantic_adapter_v1 import HybridSemanticAdapter
from wise_n.lexical_feedback_v1 import ContextualSenseRelation
from wise_n.utterance_meaning_v1 import (
    MeaningCandidate, MeaningEvidence, MeaningMention, UtteranceMeaning,
)


def test_hybrid_adapter_reranks_existing_wordnet_candidates_advisorially():
    sense_a = "oewn-00001740-n"
    sense_b = "oewn-00002030-n"
    mention = MeaningMention(
        "mention-bank", "bank", 0, 4,
        grounding_status="ambiguous",
        candidates=(
            MeaningCandidate(
                "bank-a", f"{sense_a}: financial institution",
                "wordnet_synset_candidate", "OpenEnglishWordNet",
                evidence_ids=("candidate-evidence-a",),
            ),
            MeaningCandidate(
                "bank-b", f"{sense_b}: sloping land",
                "wordnet_synset_candidate", "OpenEnglishWordNet",
                evidence_ids=("candidate-evidence-b",),
            ),
        ),
    )
    evidence = (
        MeaningEvidence("candidate-evidence-a", "wordnet_sense_candidate",
                        "candidate A", "OpenEnglishWordNet"),
        MeaningEvidence("candidate-evidence-b", "wordnet_sense_candidate",
                        "candidate B", "OpenEnglishWordNet"),
    )
    meaning = UtteranceMeaning(
        "utterance-1", "bank", mentions=(mention,), evidence=evidence,
    )
    adapter = HybridSemanticAdapter(SimpleNamespace(analyze=lambda text: None))
    relation = ContextualSenseRelation(
        "context-relation-a", "bank-a", sense_a, "river", "supports", 4,
        ("semcor-doc:train-1", "semcor-doc:train-2"),
    )

    result = adapter.rerank_lexical_candidates(
        meaning,
        "mention-bank",
        {"bank-a": 0.5, "bank-b": 0.5},
        (relation,),
        weight=0.5,
    )

    assert result.ranked_candidates[0][0] == "bank-a"
    assert result.selected_candidate_id is None
    assert result.executable is False


def test_hybrid_adapter_rejects_unknown_mention_ids():
    adapter = HybridSemanticAdapter(SimpleNamespace(analyze=lambda text: None))
    meaning = UtteranceMeaning("utterance-1", "empty")
    try:
        adapter.rerank_lexical_candidates(meaning, "missing", {}, ())
    except ValueError as exc:
        assert "unknown meaning mention" in str(exc)
    else:
        raise AssertionError("unknown mention must be rejected")
