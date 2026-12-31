import json
import pytest

from benchmarks.human_authored_meaning_eval_v1 import (
    build_split_summary,
    load_semcor_document,
    meaning_from_gold,
    parse_argument_column,
    parse_masc_conll08,
    public_manifest,
)


def _conll_row(
    token_id, word, lemma, pos, head, relation, fillpred="_", pred="_",
    args=(),
):
    # CoNLL-2008: ID FORM LEMMA GPOS PPOS SPLIT_FORM SPLIT_LEMMA
    # PPOSS HEAD DEPREL PRED, followed by one ARG column per predicate.
    fixed = [
        str(token_id), word, lemma, pos, pos, word, lemma, pos,
        str(head), relation, pred if fillpred in {"Y", "YES", "1"} else "_",
    ]
    return fixed + list(args)


def test_iob_bracket_parser_extracts_single_and_multi_token_arguments():
    tags = ["(ARG0*", "*", "*)", "(ARG1*)", "*"]
    assert parse_argument_column(tags) == (
        ("ARG0", 0, 2, 0),
        ("ARG1", 3, 3, 0),
    )


def test_iob_parser_rejects_malformed_unclosed_spans():
    with pytest.raises(ValueError, match="unterminated"):
        parse_argument_column(["(ARG0*", "*"])
    with pytest.raises(ValueError, match="without an open span"):
        parse_argument_column(["*)"])


def test_masc_conll_parser_extracts_predicate_arguments_and_syntax():
    rows = [
        _conll_row(1, "Ruth", "Ruth", "NNP", 2, "SBJ", args=["(ARG0*)"]),
        _conll_row(2, "gave", "give", "VBD", 0, "ROOT", "Y", "give.01", ["*"]),
        _conll_row(3, "Ben", "Ben", "NNP", 2, "OBJ", args=["(ARG1*)"]),
        _conll_row(4, "the", "the", "DT", 5, "NMOD", args=["*"]),
        _conll_row(5, "book", "book", "NN", 2, "OBJ", args=["(ARG2*)"]),
    ]
    sentence = parse_masc_conll08(
        "\n".join("\t".join(row) for row in rows),
        source_path="written/doc-ruth.conll",
    )[0]

    assert sentence.document_id == "written/doc-ruth.conll"
    assert sentence.text == "Ruth gave Ben the book"
    assert len(sentence.predicates) == 1
    predicate = sentence.predicates[0]
    assert (predicate.token_index, predicate.lemma, predicate.roleset) == (
        1, "give", "01"
    )
    assert [(a.role, a.start_token, a.end_token, a.grammatical_relation)
            for a in predicate.arguments] == [
        ("ARG0", 0, 0, "SBJ"),
        ("ARG1", 2, 2, "OBJ"),
        ("ARG2", 4, 4, "OBJ"),
    ]


def test_masc_conll_parser_keeps_multiple_predicates_separate():
    rows = [
        _conll_row(1, "Ruth", "Ruth", "NNP", 2, "SBJ",
                   args=["(ARG0*)", "(ARG0*)"]),
        _conll_row(2, "gave", "give", "VBD", 0, "ROOT", "Y", "give.01",
                   ["*", "*"]),
        _conll_row(3, "Ben", "Ben", "NNP", 2, "OBJ",
                   args=["(ARG1*)", "*"]),
        _conll_row(4, "and", "and", "CC", 2, "CC",
                   args=["*", "*"]),
        _conll_row(5, "read", "read", "VBD", 2, "CONJ", "Y", "read.01",
                   ["*", "*"]),
        _conll_row(6, "books", "book", "NNS", 5, "OBJ",
                   args=["*", "(ARG1*)"]),
    ]
    sentence = parse_masc_conll08(
        "\n".join("\t".join(row) for row in rows),
        source_path="written/two-events.conll",
    )[0]

    assert [item.lemma for item in sentence.predicates] == ["give", "read"]
    assert [
        [(arg.role, arg.start_token, arg.end_token) for arg in pred.arguments]
        for pred in sentence.predicates
    ] == [
        [("ARG0", 0, 0), ("ARG1", 2, 2)],
        [("ARG0", 0, 0), ("ARG1", 5, 5)],
    ]


def test_document_markers_define_document_not_sentence_splits():
    rows_a = [
        _conll_row(1, "Ruth", "Ruth", "NNP", 2, "SBJ", args=["(ARG0*)"]),
        _conll_row(2, "gave", "give", "VBD", 0, "ROOT", "Y", "give.01", ["*"]),
    ]
    rows_b = [
        _conll_row(1, "Ben", "Ben", "NNP", 2, "SBJ", args=["(ARG0*)"]),
        _conll_row(2, "read", "read", "VBD", 0, "ROOT", "Y", "read.01", ["*"]),
    ]
    text = (
        "#begin document (doc-a); part 000\n"
        + "\n".join("\t".join(row) for row in rows_a)
        + "\n\n#end document\n"
        + "#begin document (doc-b); part 000\n"
        + "\n".join("\t".join(row) for row in rows_b)
        + "\n\n#end document\n"
    )
    parsed = parse_masc_conll08(text, source_path="combined.conll")
    assert {item.document_id for item in parsed} == {"doc-a", "doc-b"}


def test_gold_predicate_frame_converts_to_valid_non_executable_meaning_graph():
    rows = [
        _conll_row(1, "Ruth", "Ruth", "NNP", 2, "SBJ", args=["(ARG0*)"]),
        _conll_row(2, "gave", "give", "VBD", 0, "ROOT", "Y", "give.01", ["*"]),
        _conll_row(3, "Ben", "Ben", "NNP", 2, "OBJ", args=["(ARG1*)"]),
    ]
    sentence = parse_masc_conll08(
        "\n".join("\t".join(row) for row in rows),
        source_path="written/give.conll",
    )[0]
    meaning = meaning_from_gold(sentence)
    lookup = {item.mention_id: item for item in meaning.mentions}
    event = meaning.events[0]

    assert meaning.executable is False
    assert meaning.predicates[0].selected_sense_id is not None
    assert {
        (lookup[item.mention_id].surface, item.semantic_role, item.grammatical_role)
        for item in event.participants
    } == {("Ruth", "ARG0", "SBJ"), ("Ben", "ARG1", "OBJ")}


def test_document_split_is_stable_and_no_document_is_split_across_sets():
    docs = [f"doc-{number}" for number in range(250)]
    assignments = {doc: build_split_summary(
        _make_one_sentence(doc)
    )["splits"] for doc in docs}
    # A document is assigned once by its hash; sentence identity cannot change it.
    from benchmarks.human_authored_meaning_eval_v1 import stable_document_split
    first = {doc: stable_document_split(doc) for doc in docs}
    second = {doc: stable_document_split(doc) for doc in docs}
    assert first == second
    assert set(first.values()) == {"train", "validation", "test"}


def _make_one_sentence(doc):
    from benchmarks.human_authored_meaning_eval_v1 import (
        GoldPredicate, GoldSentence,
    )
    return (GoldSentence(
        source="test", document_id=doc, sentence_id=f"{doc}:1",
        tokens=("A", "works"), pos=("DT", "VB"),
        heads=(-1, -1), dependency_relations=("", ""),
        predicates=(GoldPredicate(1, "works", "work", "01", ()),),
    ),)


def test_public_manifest_excludes_source_documents_and_raw_text():
    summary = build_split_summary(_make_one_sentence("doc-private"))
    public = public_manifest(summary)
    assert public["raw_text_included"] is False
    assert "doc-private" not in json.dumps(public)
    assert "works" not in json.dumps(public)


def test_semcor_loader_keeps_lexical_senses_in_a_separate_tier():
    yaml_text = """\
_meta:
  text:
    type: characters
  tokens:
    type: span
    base: text
  lemmas:
    type: seq
    base: tokens
    data: string
  pos:
    type: seq
    base: tokens
    data: string
  oewn_key:
    type: element
    base: tokens
    data: string
sentence-1:
  text: "The bank moved."
  tokens: [[0, 3], [4, 8], [9, 14]]
  lemmas: ["the", "bank", "move"]
  pos: ["DT", "NN", "VBD"]
  oewn_key: [[1, "oewn-00000001-n"]]
"""
    pytest.importorskip("yaml")
    rows = load_semcor_document("data/finance/doc-1.yaml", yaml_text)
    assert len(rows) == 1
    assert rows[0]["document_id"] == "doc-1"
    assert rows[0]["surface"] == "bank"
    assert rows[0]["annotation_kind"] == "lexical_sense_only"
    assert rows[0]["gold_sense"] == "oewn-00000001-n"
