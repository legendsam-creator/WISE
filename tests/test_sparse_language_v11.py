from __future__ import annotations

import subprocess
import sys

import pytest

from wise_n.sparse_language_v11 import (
    SparseLabelMemory,
    extract_slot_mentions,
    slot_context_text,
    sparse_features,
)


def test_sparse_features_keep_unicode_and_word_order():
    features = sparse_features("weka nyumbani, kesho asubuhi")
    assert "w:nyumbani" in features
    assert "b:kesho_asubuhi" in features
    assert any(key.startswith("c3:") for key in features)


def test_learner_acquires_new_open_labels_incrementally():
    model = SparseLabelMemory(min_score=0.0, min_margin=0.0)
    model.observe("weka kengele saa tano", "alarm_set")
    model.observe("weka kengele saa sita", "alarm_set")
    model.observe("cheza wimbo wa taarab", "music_play")
    assert {"alarm_set", "music_play"} <= set(model.labels)
    assert model.trainable_neural_parameter_count == 0
    before = model.example_count
    model.observe("niamshe kesho asubuhi", "alarm_set")
    assert model.example_count == before + 1
    assert model.predict("weka kengele saa tano").candidate == "alarm_set"


def test_unknown_input_and_unseen_features_are_not_guessed():
    model = SparseLabelMemory(min_score=0.1, min_margin=0.02)
    model.observe("play music", "music_play")
    result = model.predict("completely unrelated words")
    assert result.label is None
    assert result.status in {"no_known_features", "low_evidence"}


def test_equal_evidence_abstains_on_ambiguous_class():
    model = SparseLabelMemory(min_score=0.0, min_margin=0.05)
    for text in ("set alarm morning", "set alarm evening"):
        model.observe(text, "alarm_set")
        model.observe(text, "calendar_create")
    result = model.predict("set alarm")
    assert result.candidate in {"alarm_set", "calendar_create"}
    assert result.label is None
    assert result.status == "ambiguous"


def test_incremental_update_preserves_existing_label_memory():
    model = SparseLabelMemory(min_score=0.0, min_margin=0.0)
    model.observe("play taarab music", "music_play")
    old_features = dict(model.feature_counts["music_play"])
    model.observe("set morning alarm", "alarm_set")
    assert dict(model.feature_counts["music_play"]) == old_features
    assert model.class_counts["alarm_set"] == 1
    assert model.predict("play taarab music").candidate == "music_play"


def test_memory_persistence_round_trip(tmp_path):
    model = SparseLabelMemory(min_score=0.0, min_margin=0.0)
    model.observe("play taarab music", "music_play")
    model.observe("set morning alarm", "alarm_set")
    target = tmp_path / "memory.json"
    model.save(target)
    restored = SparseLabelMemory.load(target)
    assert restored.to_dict() == model.to_dict()
    assert restored.predict("play taarab music").candidate == "music_play"


def test_memory_rejects_inconsistent_serialized_state():
    model = SparseLabelMemory(min_score=0.0, min_margin=0.0)
    model.observe("play taarab music", "music_play")
    payload = model.to_dict()
    payload["example_count"] = 99
    with pytest.raises(ValueError):
        SparseLabelMemory.from_dict(payload)


def test_massive_slot_annotations_recover_context_without_label_leakage():
    utterance = "wake me up at five am this week"
    annotated = "wake me up at [time : five am] [date : this week]"
    mentions = extract_slot_mentions(utterance, annotated)
    assert [(item.label, item.value) for item in mentions] == [
        ("time", "five am"),
        ("date", "this week"),
    ]
    first = slot_context_text(mentions[0])
    assert "five am" in first
    assert "wake me up at" in first
    assert "time" not in first


def test_slot_parser_handles_swahili_and_repeated_values():
    utterance = "weka kengele saa tano kisha rudia saa tano"
    annotated = "weka [device : kengele] [time : saa tano] kisha rudia [time : saa tano]"
    mentions = extract_slot_mentions(utterance, annotated)
    assert len(mentions) == 3
    assert [item.label for item in mentions] == ["device", "time", "time"]
    assert mentions[1].start != mentions[2].start


def test_v11_route_imports_no_neural_frameworks():
    code = (
        "import sys; "
        "from wise_n.sparse_language_v11 import SparseLabelMemory; "
        "m=SparseLabelMemory(); "
        "assert m.trainable_neural_parameter_count == 0; "
        "assert 'numpy' not in sys.modules; "
        "assert 'torch' not in sys.modules; "
        "assert 'tensorflow' not in sys.modules"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr


def test_document_frequency_counts_training_examples_not_class_prototypes():
    import math

    model = SparseLabelMemory(min_score=0.0, min_margin=0.0)
    model.observe("play play music", "music_play")
    model.observe("play podcast", "audio_play")
    assert model.example_count == 2
    assert model.feature_document_counts["w:play"] == 2
    assert model.feature_counts["music_play"]["w:play"] == 2
    assert model.feature_counts["audio_play"]["w:play"] == 1
    assert model._idf("w:play") == pytest.approx(math.log(1.0 + 2.0 / 3.0) + 1.0)


def test_document_frequency_state_rejects_counts_above_example_count():
    model = SparseLabelMemory(min_score=0.0, min_margin=0.0)
    model.observe("play music", "music_play")
    payload = model.to_dict()
    payload["feature_document_counts"]["w:play"] = 2
    with pytest.raises(ValueError, match="cannot exceed example count"):
        SparseLabelMemory.from_dict(payload)


def _slow_sparse_prediction_reference(model, text):
    features = sparse_features(text)
    if not features:
        return (None, None, 0.0, 0.0, "empty_input")
    if not model.class_counts:
        return (None, None, 0.0, 0.0, "untrained")
    query = {
        feature: model._tf(amount) * model._idf(feature)
        for feature, amount in features.items()
        if feature in model.feature_document_counts
    }
    query_norm = sum(value * value for value in query.values()) ** 0.5
    if query_norm == 0.0:
        return (None, None, 0.0, 0.0, "no_known_features")
    scores = []
    for label, counts in model.feature_counts.items():
        weights = {
            feature: model._tf(amount) * model._idf(feature)
            for feature, amount in counts.items()
        }
        class_norm = sum(value * value for value in weights.values()) ** 0.5
        dot = sum(
            query.get(feature, 0.0) * weight
            for feature, weight in weights.items()
            if feature in query
        )
        scores.append((label, dot / (query_norm * class_norm) if class_norm else 0.0))
    scores.sort(key=lambda item: (-item[1], item[0]))
    candidate, top_score = scores[0]
    runner_up = scores[1][1] if len(scores) > 1 else 0.0
    margin = top_score - runner_up
    if top_score < model.min_score:
        return (candidate, None, top_score, margin, "low_evidence")
    if margin < model.min_margin:
        return (candidate, None, top_score, margin, "ambiguous")
    return (candidate, candidate, top_score, margin, "accepted")


def test_inverted_index_predictions_match_original_cosine_scoring():
    model = SparseLabelMemory(min_score=0.02, min_margin=0.001)
    model.fit([
        ("play taarab music tonight", "music_play"),
        ("play classical music", "music_play"),
        ("set an alarm for five am", "alarm_set"),
        ("wake me at six tomorrow", "alarm_set"),
        ("show my calendar tomorrow", "calendar_view"),
        ("list meetings for next week", "calendar_view"),
        ("check my bank balance", "bank_balance"),
        ("show recent account transactions", "bank_transactions"),
    ])
    queries = [
        "play music",
        "wake me tomorrow at five",
        "show my calendar",
        "check bank transactions",
        "unrelated unfamiliar words",
        "",
    ]
    for query in queries:
        actual = model.predict(query)
        expected = _slow_sparse_prediction_reference(model, query)
        assert actual.candidate == expected[0]
        assert actual.label == expected[1]
        assert actual.score == pytest.approx(expected[2], rel=1e-12, abs=1e-12)
        assert actual.margin == pytest.approx(expected[3], rel=1e-12, abs=1e-12)
        assert actual.status == expected[4]


def test_inverted_index_is_invalidated_by_incremental_learning_and_reload(tmp_path):
    model = SparseLabelMemory(min_score=0.0, min_margin=0.0)
    model.fit([
        ("set morning alarm", "alarm_set"),
        ("play taarab music", "music_play"),
    ])
    model.predict("set an alarm")
    assert model._prediction_index_dirty is False

    model.observe("open my calendar", "calendar_view")
    assert model._prediction_index_dirty is True
    incremental = model.predict("open calendar")
    expected = _slow_sparse_prediction_reference(model, "open calendar")
    assert incremental.candidate == expected[0]
    assert incremental.score == pytest.approx(expected[2], rel=1e-12, abs=1e-12)

    target = tmp_path / "indexed-memory.json"
    model.save(target)
    restored = SparseLabelMemory.load(target)
    restored_prediction = restored.predict("open calendar")
    assert restored_prediction.candidate == incremental.candidate
    assert restored_prediction.label == incremental.label
    assert restored_prediction.score == pytest.approx(incremental.score, rel=1e-12, abs=1e-12)


def test_typed_linguistic_features_remain_atomic_and_do_not_create_label_ngrams():
    digest = "a" * 64
    encoded = "wisefeat" + digest
    features = sparse_features("alpha " + encoded + " beta")
    assert features["lf:" + digest] == 1
    assert "w:" + encoded not in features
    assert not any(
        value.startswith(("c3:", "c4:")) and digest[:3] in value
        for value in features
    )
    assert "b:alpha_beta" not in features
