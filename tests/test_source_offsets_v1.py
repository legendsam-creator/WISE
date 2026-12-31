from wise_n.document_meaning_v1 import compose_document
from wise_n.utterance_meaning_v1 import MeaningEvidence, MeaningMention, UtteranceMeaning


def test_document_retains_original_source_and_sentence_offsets():
    source = "  Maya delivered the parcel.  Omar received it. "
    first_text = "Maya delivered the parcel."
    second_text = "Omar received it."
    first = UtteranceMeaning(
        "u1", first_text,
        mentions=(MeaningMention("m-maya", "Maya", 0, 4),),
        evidence=(MeaningEvidence("ev1", "source", "Maya", "fixture", 1.0, 0, 4),),
    )
    second = UtteranceMeaning(
        "u2", second_text,
        mentions=(MeaningMention("m-omar", "Omar", 0, 4),),
    )
    spans = (
        (source.index(first_text), source.index(first_text) + len(first_text)),
        (source.index(second_text), source.index(second_text) + len(second_text)),
    )
    document = compose_document(
        (first, second), document_id="source-offsets", candidate_ranker=False,
        source_text=source, utterance_spans=spans,
    )
    assert document.text == source
    assert document.source_span_for_utterance("u1") == spans[0]
    assert document.source_span_for_utterance("u2") == spans[1]
    restored = type(document).from_dict(document.to_dict())
    assert restored.text == source
    assert restored.utterance_spans == document.utterance_spans


def test_document_rejects_mismatched_original_source_span():
    meaning = UtteranceMeaning("u1", "Maya arrived.")
    try:
        compose_document(
            (meaning,), source_text="Maya departed.",
            utterance_spans=((0, len("Maya arrived.")),),
        )
    except ValueError as error:
        assert "does not match" in str(error)
    else:
        raise AssertionError("mismatched source span was accepted")
