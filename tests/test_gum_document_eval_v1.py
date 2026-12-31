from pathlib import Path

from benchmarks.gum_document_eval_v1 import build_test_records


def _write_gum_doc(root: Path, doc_id: str, *, include_coref: bool = True):
    tsv_dir = root / "_build" / "src" / "tsv"
    xml_dir = root / "_build" / "src" / "xml"
    tsv_dir.mkdir(parents=True, exist_ok=True)
    xml_dir.mkdir(parents=True, exist_ok=True)
    coref = "coref\t1-1[1_1]" if include_coref else "_\t_"
    rows = [
        "#FORMAT=WebAnno TSV 3.2",
        "#Text=Alice arrived.",
        "1-1\t0-5\tAlice\tperson[1]\tnew[1]\tsssss[1]\tAlice[1]\t_\t_\t",
        "1-2\t6-13\tarrived\t_\t_\t_\t_\t_\t_\t",
        "1-3\t13-14\t.\t_\t_\t_\t_\t_\t_\t",
        "",
        "#Text=She waited.",
        f"2-1\t15-18\tShe\tperson[2]\tgiv[2]\tsssss[2]\tAlice[2]\t{coref}\t",
        "2-2\t19-25\twaited\t_\t_\t_\t_\t_\t_\t",
        "2-3\t25-26\t.\t_\t_\t_\t_\t_\t_\t",
        "",
        "#Text=Who left?",
        "3-1\t27-30\tWho\t_\t_\t_\t_\t_\t_\t",
        "3-2\t31-35\tleft\t_\t_\t_\t_\t_\t_\t",
        "3-3\t35-36\t?\t_\t_\t_\t_\t_\t_\t",
        "",
    ]
    (tsv_dir / f"{doc_id}.tsv").write_text("\n".join(rows), encoding="utf-8")
    xml = (
        "<text id='GUM_bio_sample'>"
        "<p><s type='decl'>Alice arrived.</s><s type='decl'>She waited.</s></p>"
        "<p><s type='inter'>Who left?</s></p>"
        "</text>"
    )
    (xml_dir / f"{doc_id}.xml").write_text(xml, encoding="utf-8")


def test_gum_loader_uses_test_split_and_extracts_coreference_and_paragraphs(tmp_path):
    (tmp_path / "splits.md").write_text(
        "## dev\n  * GUM_bio_dev\n"
        "## test\n  * GUM_bio_sample\n  * GUM_essay_sample\n"
        "## train\n  * GUM_bio_train\n",
        encoding="utf-8",
    )
    _write_gum_doc(tmp_path, "GUM_bio_sample")

    records = build_test_records(tmp_path)
    assert len(records) == 1
    record = records[0]
    assert record["document_id"] == "GUM_bio_sample"
    assert record["split"] == "test"
    assert record["paragraph_breaks"] == [2]
    assert record["utterances"][0]["speech_act"] == "assertion"
    assert record["utterances"][2]["speech_act"] == "question"
    assert record["utterances"][1]["gold_coreference"] == [{
        "source": [0, 3],
        "antecedents": [{"utterance_index": 0, "span": [0, 5]}],
    }]


def test_gum_loader_rejects_sentence_alignment_mismatch(tmp_path):
    (tmp_path / "splits.md").write_text(
        "## test\n  * GUM_bio_sample\n", encoding="utf-8"
    )
    _write_gum_doc(tmp_path, "GUM_bio_sample")
    xml_dir = tmp_path / "_build" / "src" / "xml"
    (xml_dir / "GUM_bio_sample.xml").write_text(
        "<text><p><s type='decl'>Only one sentence.</s></p></text>",
        encoding="utf-8",
    )
    import pytest
    from benchmarks.gum_document_eval_v1 import document_record
    with pytest.raises(ValueError, match="sentence alignment mismatch"):
        document_record(tmp_path, "GUM_bio_sample")


def test_gum_loader_does_not_include_noncommercial_genres(tmp_path):
    (tmp_path / "splits.md").write_text(
        "## test\n  * GUM_essay_sample\n  * GUM_reddit_sample\n",
        encoding="utf-8",
    )
    assert build_test_records(tmp_path) == ()
