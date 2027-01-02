from types import SimpleNamespace

import benchmarks.semcor_structural_feedback_v04 as benchmark


def test_select_weight_prioritizes_calibrated_nll_before_accuracy(monkeypatch):
    dev = [SimpleNamespace(gold_synset_id="sense-a")]
    baseline = [(("sense-a", 0.6),)]
    seen = []

    def hybrid(examples, base, index, *, weight, randomized=False):
        seen.append(weight)
        return [(("sense-a", 0.6),)]

    def temperature(examples, rankings):
        return 1.0

    def metrics(examples, rankings, graph, temp):
        # The lower-NLL candidate must win even though its accuracy tie-breaker
        # is deliberately worse.
        if len(seen) == 1:
            return {
                "negative_log_likelihood_answered": 0.4,
                "top1_brier_answered": 0.1,
                "expected_calibration_error_answered": 0.02,
                "top1_accuracy_all_examples": 0.9,
                "mean_reciprocal_rank_all_examples": 0.9,
            }
        return {
            "negative_log_likelihood_answered": 0.2,
            "top1_brier_answered": 0.12,
            "expected_calibration_error_answered": 0.03,
            "top1_accuracy_all_examples": 0.1,
            "mean_reciprocal_rank_all_examples": 0.1,
        }

    monkeypatch.setattr(benchmark, "_hybrid_predictions", hybrid)
    monkeypatch.setattr(benchmark, "_fit_temperature", temperature)
    monkeypatch.setattr(benchmark, "_metrics", metrics)

    selected = benchmark._select_weight(dev, baseline, object(), object())
    assert selected == 0.0125
    assert len(seen) == 10


def test_select_weight_uses_zero_weight_when_calibrated_metrics_tie(monkeypatch):
    dev = [SimpleNamespace(gold_synset_id="sense-a")]
    baseline = [(("sense-a", 0.6),)]

    monkeypatch.setattr(
        benchmark, "_hybrid_predictions",
        lambda examples, base, index, *, weight, randomized=False: base,
    )
    monkeypatch.setattr(benchmark, "_fit_temperature", lambda examples, rankings: 1.0)
    monkeypatch.setattr(
        benchmark, "_metrics",
        lambda examples, rankings, graph, temp: {
            "negative_log_likelihood_answered": 0.2,
            "top1_brier_answered": 0.1,
            "expected_calibration_error_answered": 0.03,
            "top1_accuracy_all_examples": 0.7,
            "mean_reciprocal_rank_all_examples": 0.8,
        },
    )

    assert benchmark._select_weight(dev, baseline, object(), object()) == 0.0
