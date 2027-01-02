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



def test_select_weight_from_sweep_prioritizes_calibration_then_least_intervention():
    from benchmarks.semcor_structural_feedback_v04 import _select_weight_from_sweep

    def row(weight, nll, brier, ece, accuracy, mrr):
        return {
            "weight": weight,
            "metrics": {
                "negative_log_likelihood_answered": nll,
                "top1_brier_answered": brier,
                "expected_calibration_error_answered": ece,
                "top1_accuracy_all_examples": accuracy,
                "mean_reciprocal_rank_all_examples": mrr,
            },
        }

    sweep = [
        row(0.0, 2.0, 0.20, 0.10, 0.60, 0.70),
        row(0.1, 1.9, 0.19, 0.09, 0.58, 0.69),
        row(0.2, 1.9, 0.18, 0.08, 0.62, 0.72),
    ]
    assert _select_weight_from_sweep(sweep) == 0.2


def test_select_weight_from_sweep_prefers_lower_weight_on_complete_tie():
    from benchmarks.semcor_structural_feedback_v04 import _select_weight_from_sweep

    metrics = {
        "negative_log_likelihood_answered": 2.0,
        "top1_brier_answered": 0.2,
        "expected_calibration_error_answered": 0.1,
        "top1_accuracy_all_examples": 0.6,
        "mean_reciprocal_rank_all_examples": 0.7,
    }
    assert _select_weight_from_sweep([
        {"weight": 0.0, "metrics": metrics},
        {"weight": 0.1, "metrics": metrics},
    ]) == 0.0


def test_weight_sweep_reports_top1_and_full_ranking_changes(monkeypatch):
    from benchmarks import semcor_structural_feedback_v04 as benchmark

    examples = [SimpleNamespace(gold_synset_id="a"), SimpleNamespace(gold_synset_id="b")]
    baseline = [(("a", 0.6), ("b", 0.4)), (("b", 0.7), ("a", 0.3))]
    monkeypatch.setattr(benchmark, "_hybrid_predictions", lambda *args, weight, **kwargs:
                        baseline if weight == 0.0 else [(("b", 0.6), ("a", 0.4)), baseline[1]])
    monkeypatch.setattr(benchmark, "_fit_temperature", lambda *args: 1.0)
    monkeypatch.setattr(benchmark, "_metrics", lambda *args: {
        "negative_log_likelihood_answered": 1.0,
        "top1_brier_answered": 0.1,
        "expected_calibration_error_answered": 0.01,
        "top1_accuracy_all_examples": 0.5,
        "mean_reciprocal_rank_all_examples": 0.75,
    })
    monkeypatch.setattr(benchmark, "_FEEDBACK_WEIGHTS", (0.0, 0.1))
    rows = benchmark._weight_sweep(examples, baseline, object(), object())
    assert rows[0]["top1_changed_examples"] == 0
    assert rows[1]["top1_changed_examples"] == 1
    assert rows[1]["ranking_changed_examples"] == 1


def test_feedback_disposition_slice_summary_separates_strength_rank_and_family():
    from benchmarks.semcor_structural_feedback_v04 import _feedback_disposition_slices

    class FakeIndex:
        def relations_for(self, example, candidates, min_documents=2):
            return (
                SimpleNamespace(
                    candidate_id=candidates[0].candidate_id, relation="supports",
                    document_count=4, feature="syn:prep_object:river",
                ),
                SimpleNamespace(
                    candidate_id=candidates[1].candidate_id, relation="contradicts",
                    document_count=8, feature="p:n:water",
                ),
            )

    class FakeEngine:
        def rerank(self, mention_id, candidates, scores, relations, weight=0.1):
            return SimpleNamespace(feedback=(
                SimpleNamespace(candidate_id=candidates[0].candidate_id, synset_id=SENSE_A,
                                disposition="corroborated"),
                SimpleNamespace(candidate_id=candidates[1].candidate_id, synset_id=SENSE_B,
                                disposition="contradicted"),
            ))

    import benchmarks.semcor_structural_feedback_v04 as benchmark
    original = benchmark.LexicalSenseFeedbackEngine
    benchmark.LexicalSenseFeedbackEngine = FakeEngine
    try:
        example_row = SimpleNamespace(
            lemma="bank", part_of_speech="n", gold_synset_id=SENSE_A,
            genre="news", document_id="heldout", sentence_id="s1", token_index=0,
        )
        result = _feedback_disposition_slices(
            [example_row], [((SENSE_A, 0.6), (SENSE_B, 0.4))], FakeIndex()
        )
    finally:
        benchmark.LexicalSenseFeedbackEngine = original

    assert result["candidate_decisions"] == 2
    assert result["support_strength"]["4-7"]["support_precision"] == 1.0
    assert result["contradiction_strength"]["8+"]["contradiction_precision"] == 1.0
    assert result["baseline_candidate_rank"]["1"]["support_recall"] == 1.0
    assert "syntax" in result["feature_family"]
    assert "phrase" in result["feature_family"]
