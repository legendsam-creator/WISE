import json
import pytest

from wise_n.utterance_rulebook_v1 import (
    UtteranceRuleReasoner,
    meaning_to_rule_facts,
)
from benchmarks.english_meaning_graph_eval_v1 import _load_masc_archive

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

def test_annotation_decoder_honours_utf8_and_utf16_boms():
    from benchmarks.fetch_human_authored_eval_sources import _decode_annotation_bytes

    utf8_text = "café — meaning"
    decoded, info = _decode_annotation_bytes(b"\xef\xbb\xbf" + utf8_text.encode("utf-8"), "utf8.conll")
    assert decoded == utf8_text
    assert info["encoding"] == "utf-8"
    assert info["strategy"] == "byte_order_mark"

    for byte_order in ("little", "big"):
        codec = "utf-16-le" if byte_order == "little" else "utf-16-be"
        bom = b"\xff\xfe" if byte_order == "little" else b"\xfe\xff"
        decoded, info = _decode_annotation_bytes(
            bom + "Ruth\tgave\n".encode(codec), f"masc-{byte_order}.conll"
        )
        assert decoded == "Ruth\tgave\n"
        assert info["encoding"] == f"utf-16-{byte_order}"


def test_annotation_decoder_detects_utf16_without_a_bom():
    from benchmarks.fetch_human_authored_eval_sources import _decode_annotation_bytes

    for byte_order in ("little", "big"):
        codec = "utf-16-le" if byte_order == "little" else "utf-16-be"
        decoded, info = _decode_annotation_bytes(
            "Ruth gave Ben\n".encode(codec), "unmarked.conll"
        )
        assert decoded == "Ruth gave Ben\n"
        assert info["encoding"] == f"utf-16-{byte_order}"
        assert info["strategy"] == "alternating_nul_signature"


def test_annotation_decoder_repairs_only_identifiable_trailing_utf16le_whitespace():
    from benchmarks.fetch_human_authored_eval_sources import (
        AnnotationDecodeError,
        _decode_annotation_bytes,
    )

    # In little-endian UTF-16 the final retained byte identifies an ASCII
    # whitespace character, so its missing high byte is provably zero.
    complete = "token\n".encode("utf-16-le")
    decoded, info = _decode_annotation_bytes(
        b"\xff\xfe" + complete[:-1], "truncated-little.conll"
    )
    assert decoded == "token\n"
    assert info["repaired"] is True
    assert info["bytes_added"] == 1
    assert info["repair"] == "reconstructed_truncated_terminal_ascii_whitespace_code_unit"

    # In big-endian UTF-16 the retained final byte cannot identify the
    # missing low byte. Preserve this as an inspectable decode failure.
    malformed_be = b"\xfe\xff" + "token\n".encode("utf-16-be")[:-1]
    with pytest.raises(AnnotationDecodeError, match="no lossless"):
        _decode_annotation_bytes(malformed_be, "truncated-big.conll")

def test_annotation_decoder_refuses_non_whitespace_utf16_truncation_and_bad_surrogates():
    from benchmarks.fetch_human_authored_eval_sources import (
        AnnotationDecodeError,
        _decode_annotation_bytes,
    )

    malformed = b"\xff\xfe" + "annotationX".encode("utf-16-le")[:-1]
    with pytest.raises(AnnotationDecodeError, match="no lossless"):
        _decode_annotation_bytes(malformed, "broken.conll")

    malformed_surrogate = b"\xff\xfe" + b"\x00\xd8"
    with pytest.raises(AnnotationDecodeError):
        _decode_annotation_bytes(malformed_surrogate, "surrogate.conll")


def test_masc_archive_records_undecodable_files_without_aborting_inventory(tmp_path):
    import zipfile
    from benchmarks.fetch_human_authored_eval_sources import _parse_masc_conll_archive

    archive_path = tmp_path / "masc-conll.zip"
    valid_row = "\t".join([
        "1", "Runs", "run", "VBZ", "VBZ", "Runs", "run", "VBZ",
        "0", "ROOT", "run.01", "*",
    ]) + "\n"
    broken = b"\xff\xfe" + "not a row X".encode("utf-16-le")[:-1]
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("valid.conll", valid_row.encode("utf-8"))
        archive.writestr("broken.conll", broken)

    status, summary = _parse_masc_conll_archive(archive_path)
    assert status["status"] == "parsed"
    assert status["parsed_sentences"] == 1
    assert len(status["decode_failures"]) == 1
    failure = status["decode_failures"][0]
    assert failure["path"] == "broken.conll"
    assert failure["detected_encoding"] == "utf-16-little"
    assert failure["sha256"]
    assert "reason" in failure
    assert summary



def test_gold_masc_role_evidence_enters_shared_reasoning_projection():
    rows = [
        _conll_row(1, "Ruth", "Ruth", "NNP", 2, "SBJ", args=["(ARG0*)"]),
        _conll_row(2, "gave", "give", "VBD", 0, "ROOT", "Y", "give.01", ["*"]),
        _conll_row(3, "Ben", "Ben", "NNP", 2, "OBJ", args=["(ARG1*)"]),
    ]
    sentence = parse_masc_conll08(
        chr(10).join(chr(9).join(row) for row in rows),
        source_path="written/give-evidence.conll",
    )[0]
    meaning = meaning_from_gold(sentence)
    projected = meaning_to_rule_facts(meaning)

    assert len(projected.semantic_roles) == 2
    assert all(item.evidence_ids for item in projected.semantic_roles)
    assert all(
        evidence.source == "MASC-CONLL/CoNLL-2008"
        for role in projected.semantic_roles
        for evidence in role.evidence
    )
    gold_evidence = [
        item for item in meaning.evidence
        if item.source == "MASC-CONLL/CoNLL-2008"
    ]
    assert gold_evidence
    assert all(
        "give-evidence.conll" not in (item.source_ref or "")
        for item in gold_evidence
    )
    assert all(
        (item.source_ref or "").startswith("masc_gold:")
        for item in gold_evidence
    )
    assert sum(1 for fact in projected.facts if fact[0] == "semantic_role") == 2

    reasoned = UtteranceRuleReasoner().reason(meaning)
    assert reasoned.executable is False
    assert len(reasoned.semantic_roles) == 2
    assert sum(
        item.predicate == "recorded_semantic_role" for item in reasoned.derived_facts
    ) == 2
    assert reasoned.evidence_audit.orphan_evidence_ids == ()
    assert all(item.source_relations == () for item in reasoned.derived_facts
               if item.predicate == "semantic_role")


def test_masc_archive_loader_skips_format_guide_and_parses_annotation_file(tmp_path):
    import zipfile

    format_guide = chr(9).join([
        "1", "ID", "FORM", "LEMMA", "GPOS", "PPOS",
        "SPLIT_FORM", "SPLIT_LEMMA", "PPOSS", "HEAD", "DEPREL",
    ])
    rows = [
        _conll_row(1, "Ruth", "Ruth", "NNP", 2, "SBJ", args=["(ARG0*)"]),
        _conll_row(2, "gave", "give", "VBD", 0, "ROOT", "Y", "give.01", ["*"]),
    ]
    conll = chr(10).join(chr(9).join(row) for row in rows)
    archive_path = tmp_path / "masc-conll.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("masc-conll/masc-connl-format.txt", format_guide)
        archive.writestr("masc-conll/doc-001.conll", conll)

    diagnostics = {}
    sentences = _load_masc_archive(archive_path, diagnostics)
    assert len(sentences) == 1
    assert sentences[0].predicates[0].lemma == "give"
    assert diagnostics["candidate_files"] == 2
    assert diagnostics["parsed_sentences"] == 1
    assert diagnostics["skipped_documentation_or_non_annotation"] == 1
    assert diagnostics["failed_annotation_files"] == 0


def test_semcor_training_split_is_streamed_and_only_dev_test_are_retained(tmp_path):
    import zipfile

    yaml = pytest.importorskip("yaml")

    from benchmarks.english_meaning_graph_eval_v1 import _load_semcor_model_splits
    from wise_n.word_sense_v16 import document_split

    selected = {}
    index = 0
    while len(selected) < 3:
        document_id = f"synthetic-document-{index:03d}"
        split = document_split(document_id, "news")
        selected.setdefault(split, document_id)
        index += 1
    archive_path = tmp_path / "semcor.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        for split, document_id in selected.items():
            document = {
                "sentence-1": {
                    "lemmas": ["bank", "near", "river"],
                    "pos": ["NN", "IN", "NN"],
                    "oewn_key": [[0, "bank.n.01"]],
                }
            }
            archive.writestr(
                f"semcor/data/news/{document_id}.yaml",
                yaml.safe_dump(document),
            )

    splits, report, train_lemmas = _load_semcor_model_splits(archive_path)
    assert not isinstance(splits["train"], list)
    assert report["train_examples_streamed"] is True
    assert report["train_examples_retained_in_memory"] == 0
    assert train_lemmas == frozenset({"bank"})
    streamed = list(splits["train"])
    assert len(streamed) == report["split"]["train"]["examples"] == 1
    assert splits["dev"] and splits["test"]
