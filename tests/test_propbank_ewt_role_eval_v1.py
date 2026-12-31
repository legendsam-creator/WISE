from __future__ import annotations
import pytest
from benchmarks.propbank_ewt_role_selection_eval_v1 import (
    UDRecord, _document_key_from_list, _document_key_from_ud, _parse_gold_skel_rows,
)

def test_document_keys_match_ud_and_propbank_paths():
    assert _document_key_from_ud("weblog-blogspot.com_example_20060101000000_ENG_20060101_000000") == (
        "weblog", "blogspot.com_example_20060101000000_ENG_20060101_000000"
    )
    assert _document_key_from_list(
        "weblog/00/blogspot.com_example_20060101000000_ENG_20060101_000000.xml.conllu"
    ) == ("weblog", "blogspot.com_example_20060101000000_ENG_20060101_000000")

def test_gold_skeleton_alignment_builds_predicate_specific_roles():
    tokens = ("Maya", "delivered", "parcels", ".")
    ud = UDRecord(("weblog", "sample"), "weblog-sample", 0, tokens,
                  ("NNP", "VBD", "NNS", "."),
                  (1, -1, 1, 1), ("nsubj", "root", "obj", "punct"))
    rows = [
        ["google/ewt/weblog/00/sample.xml", "0", "0", "[WORD]", "NNP", "(TOP(S(NP*)", "-", "-", "(ARG0*)"],
        ["google/ewt/weblog/00/sample.xml", "0", "1", "[WORD]", "VBD", "(VP*)", "deliver", "deliver.01", "(V*)"],
        ["google/ewt/weblog/00/sample.xml", "0", "2", "[WORD]", "NNS", "(NP*)", "-", "-", "(ARG1*)"],
        ["google/ewt/weblog/00/sample.xml", "0", "3", "[WORD]", ".", "*))", "-", "-", "*"],
    ]
    sentence = _parse_gold_skel_rows(rows, ud, document_id="opaque-doc", sentence_index=0, split="dev")
    second_sentence = _parse_gold_skel_rows(
        rows, ud, document_id="opaque-doc", sentence_index=1, split="dev"
    )
    assert sentence.sentence_id != second_sentence.sentence_id
    assert sentence.tokens == tokens
    assert sentence.split == "dev"
    assert len(sentence.predicates) == 1
    pred = sentence.predicates[0]
    assert (pred.lemma, pred.roleset, pred.token_index) == ("deliver", "deliver.01", 1)
    assert [(a.role, a.start_token, a.end_token, a.grammatical_relation) for a in pred.arguments] == [
        ("ARG0", 0, 0, "nsubj"), ("ARG1", 2, 2, "obj")
    ]

def test_gold_skeleton_rejects_token_count_mismatch():
    ud = UDRecord(("weblog", "sample"), "weblog-sample", 0,
                  ("Maya", "delivered", "."), ("NNP", "VBD", "."),
                  (1, -1, 1), ("nsubj", "root", "punct"))
    rows = [
        ["google/ewt/weblog/00/sample.xml", "0", "0", "[WORD]", "NNP", "(TOP(S(NP*)", "-", "-", "(ARG0*)"],
        ["google/ewt/weblog/00/sample.xml", "0", "1", "[WORD]", "VBD", "(VP*)", "deliver", "deliver.01", "(V*)"],
        ["google/ewt/weblog/00/sample.xml", "0", "2", "[WORD]", "NNS", "(NP*)", "-", "-", "(ARG1*)"],
        ["google/ewt/weblog/00/sample.xml", "0", "3", "[WORD]", ".", "*))", "-", "-", "*"],
    ]
    with pytest.raises(ValueError, match="token_count_mismatch"):
        _parse_gold_skel_rows(rows, ud, document_id="opaque-doc", sentence_index=0, split="dev")

def test_gold_skeleton_rejects_wise_tokenizer_split():
    ud = UDRecord(("weblog", "sample"), "weblog-sample", 0,
                  ("U.S.", "voted", "."), ("NNP", "VBD", "."),
                  (1, -1, 1), ("nsubj", "root", "punct"))
    rows = [
        ["google/ewt/weblog/00/sample.xml", "0", "0", "[WORD]", "NNP", "(TOP(S(NP*)", "-", "-", "(ARG0*)"],
        ["google/ewt/weblog/00/sample.xml", "0", "1", "[WORD]", "VBD", "(VP*)", "vote", "vote.01", "(V*)"],
        ["google/ewt/weblog/00/sample.xml", "0", "2", "[WORD]", ".", "*))", "-", "-", "*"],
    ]
    with pytest.raises(ValueError, match="wise_tokenizer_mismatch"):
        _parse_gold_skel_rows(rows, ud, document_id="opaque-doc", sentence_index=0, split="dev")


def test_gold_skeleton_rows_without_predicates_are_valid_not_malformed():
    ud = UDRecord(("weblog", "sample"), "weblog-sample", 0,
                  ("Maya", "arrived", "."), ("NNP", "VBD", "."),
                  (1, -1, 1), ("nsubj", "root", "punct"))
    rows = [
        ["google/ewt/weblog/00/sample.xml", "0", "0", "[WORD]", "NNP", "(TOP(S(NP*)", "-", "-"],
        ["google/ewt/weblog/00/sample.xml", "0", "1", "[WORD]", "VBD", "(VP*)", "-", "-"],
        ["google/ewt/weblog/00/sample.xml", "0", "2", "[WORD]", ".", "*))", "-", "-"],
    ]
    sentence = _parse_gold_skel_rows(
        rows, ud, document_id="opaque-doc", sentence_index=0, split="dev"
    )
    assert sentence.predicates == ()
