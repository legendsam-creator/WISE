import pytest
from wise_n.sentence_segmentation_v1 import segment_sentences

@pytest.mark.parametrize(("text", "expected"), [
    ("Dr. Smith arrived. He waited.", ["Dr. Smith arrived.", "He waited."]),
    ("The value was 3.14. It was exact.", ["The value was 3.14.", "It was exact."]),
    ("The U.S. team won. The crowd cheered.", ["The U.S. team won.", "The crowd cheered."]),
    ('She said, "Stop." Then she left.', ['She said, "Stop."', "Then she left."]),
    ('She said, "Stop." and waited.', ['She said, "Stop." and waited.']),
    ("Wait?! Really?", ["Wait?!", "Really?"]),
    ("An example, e.g. this one, stays together. Next.", ["An example, e.g. this one, stays together.", "Next."]),
    ("First line.\nSecond line.", ["First line.", "Second line."]),
    ("An unfinished sentence", ["An unfinished sentence"]),
])
def test_sentence_segments_are_exact_source_slices(text, expected):
    spans = segment_sentences(text)
    assert [item.text for item in spans] == expected
    assert all(text[item.start:item.end] == item.text for item in spans)
    assert all(left.end <= right.start for left, right in zip(spans, spans[1:]))

def test_empty_text_has_no_sentences():
    assert segment_sentences("  \n ") == ()

def test_non_string_text_is_rejected():
    with pytest.raises(TypeError):
        segment_sentences(None)
