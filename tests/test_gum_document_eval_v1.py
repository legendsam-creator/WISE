from pathlib import Path

import pytest

from benchmarks.gum_document_eval_v1 import build_test_records, document_record


def _write_gum_doc(root: Path, doc_id: str):
    tsv_dir = root / "_build" / "src" / "tsv"
    xml_dir = root / "_build" / "src" / "xml"
    tsv_dir.mkdir(parents=True, exist_ok=True)
    xml_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        "#FORMAT=WebAnno TSV 3.2",
        "#Text=Alice arrived.",
        "1-1\t0-5\tAlice\tperson[1]\tnew[1]\tsssss[1]\tAlice[1]\t_\t_\t",
        "1-2\t6-13\tarrived\t_\t_\t_\t_\t_\t_\t",
        "1-3\t13-14\t.\t_\t_\t_\t_\t_\t_\t",
        "",
        "#Text=She waited.",
        "2-1\t15-18\tShe\tperson[2]\tgiv[2]\tsssss[2]\tAlice[2]\tcoref\t1-1[1_2]\t",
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
    with pytest.raises(ValueError, match="sentence alignment mismatch"):
        document_record(tmp_path, "GUM_bio_sample")


def test_gum_loader_does_not_include_noncommercial_genres(tmp_path):
    (tmp_path / "splits.md").write_text(
        "## test\n  * GUM_essay_sample\n  * GUM_reddit_sample\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="no license-compatible"):
        build_test_records(tmp_path)



def test_gum_loader_keeps_coreference_and_bridging_edges_separate(tmp_path):
    (tmp_path / "splits.md").write_text(
        "## test\n  * GUM_bio_sample\n", encoding="utf-8"
    )
    _write_gum_doc(tmp_path, "GUM_bio_sample")
    tsv_path = tmp_path / "_build" / "src" / "tsv" / "GUM_bio_sample.tsv"
    content = tsv_path.read_text(encoding="utf-8")
    content = content.replace(
        "coref\t1-1[1_2]",
        "coref|bridge:entity-associative\t1-1[1_2]|1-1[1_2]",
    )
    tsv_path.write_text(content, encoding="utf-8")

    record = document_record(tmp_path, "GUM_bio_sample")
    assert record["gold_bridging_edges"] == 1
    assert record["utterances"][1]["gold_coreference"] == [{
        "source": [0, 3],
        "antecedents": [{"utterance_index": 0, "span": [0, 5]}],
    }]



def test_gum_loader_aligns_mentions_to_text_not_raw_offset_deltas(tmp_path):
    (tmp_path / "splits.md").write_text(
        "## test\n  * GUM_bio_sample\n", encoding="utf-8"
    )
    tsv_dir = tmp_path / "_build" / "src" / "tsv"
    xml_dir = tmp_path / "_build" / "src" / "xml"
    tsv_dir.mkdir(parents=True, exist_ok=True)
    xml_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        "#FORMAT=WebAnno TSV 3.2",
        "#Text=Alice arrived , and she waited.",
        "1-1\t0-5\tAlice\tperson[1]\tnew[1]\tsssss[1]\tAlice[1]\t_\t_\t",
        "1-2\t6-13\tarrived\t_\t_\t_\t_\t_\t_\t",
        "1-3\t13-14\t,\t_\t_\t_\t_\t_\t_\t",
        "1-4\t15-18\tand\t_\t_\t_\t_\t_\t_\t",
        "1-5\t19-22\tshe\tperson[2]\tgiv[2]\tsssss[2]\tAlice[2]\tcoref\t1-1[1_2]\t",
        "1-6\t23-29\twaited\t_\t_\t_\t_\t_\t_\t",
        "1-7\t29-30\t.\t_\t_\t_\t_\t_\t_\t",
        "",
    ]
    (tsv_dir / "GUM_bio_sample.tsv").write_text("\n".join(rows), encoding="utf-8")
    (xml_dir / "GUM_bio_sample.xml").write_text(
        "<text><p><s type='decl'>Alice arrived, and she waited.</s></p></text>",
        encoding="utf-8",
    )

    record = document_record(tmp_path, "GUM_bio_sample")
    assert record["utterances"][0]["gold_coreference"] == [{
        "source": [20, 23],
        "antecedents": [{"utterance_index": 0, "span": [0, 5]}],
    }]
