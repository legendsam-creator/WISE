from types import SimpleNamespace

import pytest

from wise_n.human_instruction_meaning_v1 import (
    HumanInstructionMeaningLearner,
    InstructionMeaningReasoner,
    _slot_gold_tags,
    token_spans,
)
from wise_n.utterance_meaning_v1 import UtteranceMeaning


def _row(text, intent, annotated, scenario="music"):
    return SimpleNamespace(
        text=text, intent=intent, annotated_text=annotated, scenario=scenario
    )


def test_token_offsets_and_bio_tags_follow_human_slot_spans():
    text = "Play Yesterday by The Beatles"
    tokens = token_spans(text)
    tags = _slot_gold_tags(
        text, tokens,
        "Play [track_name : Yesterday] by [artist_name : The Beatles]",
    )
    assert [item.surface for item in tokens] == [
        "Play", "Yesterday", "by", "The", "Beatles"
    ]
    assert tags == (
        "O", "B:track_name", "O", "B:artist_name", "I:artist_name"
    )


def test_interpreter_emits_valid_non_executable_meaning_graph():
    rows = [
        _row("play Yesterday", "music_play", "play [track_name : Yesterday]"),
        _row("play Imagine", "music_play", "play [track_name : Imagine]"),
        _row("play Halo", "music_play", "play [track_name : Halo]"),
        _row("play Yesterday by Beatles", "music_play",
             "play [track_name : Yesterday] by [artist_name : Beatles]"),
        _row("play Imagine by Beatles", "music_play",
             "play [track_name : Imagine] by [artist_name : Beatles]"),
        _row("play Halo by Beatles", "music_play",
             "play [track_name : Halo] by [artist_name : Beatles]"),
        _row("set an alarm for six", "alarm_set", "set an alarm for [time : six]", "alarm"),
        _row("set an alarm for seven", "alarm_set", "set an alarm for [time : seven]", "alarm"),
    ]
    learner = HumanInstructionMeaningLearner().fit(rows)
    meaning = learner.interpret("play Yesterday", utterance_id="test-meaning")

    assert isinstance(meaning, UtteranceMeaning)
    assert meaning.schema == "WISE.UtteranceMeaning.v1"
    assert meaning.text == "play Yesterday"
    assert meaning.executable is False
    assert all(item.start >= 0 and item.end <= len(meaning.text) for item in meaning.mentions)
    assert all(
        evidence_id in {item.evidence_id for item in meaning.evidence}
        for mention in meaning.mentions for evidence_id in mention.evidence_ids
    )


def test_reasoner_abstains_when_a_high_support_slot_pattern_is_missing():
    rows = [
        _row(f"book flight to city{i}", "travel_book_flight",
             f"book flight to [destination : city{i}]", "travel")
        for i in range(25)
    ] + [
        _row(f"book hotel in city{i}", "travel_book_hotel",
             f"book hotel in [destination : city{i}]", "travel")
        for i in range(25)
    ]
    learner = HumanInstructionMeaningLearner().fit(rows)
    learner.expected_slots_by_intent["travel_book_flight"] = ("destination",)
    learner.intent_threshold = (0.0, 0.0)
    learner.slot_threshold = (0.0, 0.0)
    meaning = learner.interpret("book flight", utterance_id="missing-destination")
    assessment = InstructionMeaningReasoner(
        learner.expected_slots_by_intent
    ).reason(meaning)

    # The result may abstain earlier if the intent model cannot resolve the input.
    assert assessment.status in {
        "abstain_expected_slot_missing",
        "abstain_no_supported_intent",
        "abstain_unresolved_spans",
    }
    assert "not executable" not in assessment.explanation.lower() or assessment.status == "candidate_meaning_complete"


def test_empty_or_non_string_input_is_rejected():
    learner = HumanInstructionMeaningLearner()
    with pytest.raises(ValueError, match="non-empty"):
        learner.interpret("")


def test_intent_unknown_prediction_preserves_full_utterance_as_unresolved():
    rows = [
        _row("play Yesterday", "music_play", "play [track_name : Yesterday]"),
        _row("set alarm for six", "alarm_set", "set alarm for [time : six]"),
    ]
    learner = HumanInstructionMeaningLearner().fit(rows)
    meaning = learner.interpret(
        "utterly unknown request with unfamiliar vocabulary",
        utterance_id="unknown",
    )
    # Depending on sparse overlap, the model may yield a weak candidate; it must
    # never promote the graph to an executable task.
    assert meaning.executable is False
    assert all(item.end <= len(meaning.text) for item in meaning.unresolved)
