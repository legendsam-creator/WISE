import pytest

from benchmarks.squad_v2_adapter_v1 import convert


def _payload():
    context = "Maya delivered the parcel on Tuesday."
    return {
        "version": "2.0",
        "data": [{
            "title": "Example article",
            "paragraphs": [{
                "context": context,
                "qas": [
                    {
                        "id": "q-answerable", "question": "Who delivered the parcel?",
                        "is_impossible": False,
                        "answers": [{"text": "Maya", "answer_start": 0}],
                        "plausible_answers": [],
                    },
                    {
                        "id": "q-impossible", "question": "Why did Maya deliver it?",
                        "is_impossible": True, "answers": [],
                        "plausible_answers": [{"text": "on Tuesday", "answer_start": 28}],
                    },
                ],
            }],
        }],
    }


def test_squad_adapter_preserves_human_question_and_exact_answer_offsets():
    record, = convert(_payload())
    assert record["authorship"] == "human"
    assert record["annotation_status"] == "adjudicated"
    assert record["split"] == "validation"
    assert record["questions"][0]["gold_answer_spans"] == [[0, 4]]
    assert record["questions"][1]["answerable"] is False
    assert record["questions"][1]["gold_answer_spans"] == []
    assert record["questions"][1]["question_type"] == "why"
    assert record["source_license"] == "CC BY-SA 4.0"


def test_squad_adapter_rejects_wrong_answer_offsets():
    payload = _payload()
    payload["data"][0]["paragraphs"][0]["qas"][0]["answers"][0]["answer_start"] = 1
    with pytest.raises(ValueError, match="does not match"):
        convert(payload)


def test_squad_adapter_rejects_answers_on_unanswerable_items():
    payload = _payload()
    payload["data"][0]["paragraphs"][0]["qas"][1]["answers"] = [
        {"text": "Maya", "answer_start": 0}
    ]
    with pytest.raises(ValueError, match="unanswerable item"):
        convert(payload)


def test_squad_adapter_rejects_unlabeled_or_missing_answerability():
    payload = _payload()
    del payload["data"][0]["paragraphs"][0]["qas"][0]["is_impossible"]
    with pytest.raises(ValueError, match="must be boolean"):
        convert(payload)



def test_squad_adapter_segments_sentences_and_preserves_original_offsets():
    payload = _payload()
    context = 'Dr. Maya spoke at 3.14 p.m. She said, "Done." Then she left.'
    payload["data"][0]["paragraphs"][0]["context"] = context
    payload["data"][0]["paragraphs"][0]["qas"][0]["answers"][0]["answer_start"] = context.index("Maya")
    record, = convert(payload)
    assert record["source_text"] == context
    for utterance in record["utterances"]:
        start, end = utterance["source_start"], utterance["source_end"]
        assert context[start:end] == utterance["text"]
    assert record["utterances"][0]["text"].startswith("Dr. Maya")
    assert len(record["utterances"]) == 3
