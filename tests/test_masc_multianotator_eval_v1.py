import io
import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, "benchmarks")
import parse_masc_multianotator_v1 as parser


def test_graf_xml_extracts_individual_annotator_sense_and_span():
    xml = b'''<?xml version="1.0"?>
    <graph xmlns="http://www.xces.org/ns/GrAF/1.0/">
      <region id="r1" anchors="40-44" />
      <node id="n1">
        <fs>
          <f name="annotator" value="101" />
          <f name="sense" value="3" />
          <f name="path" value="original/sample.txt" />
          <f name="annotation0" value="a0" />
        </fs>
      </node>
      <link targets="n1 r1" />
    </graph>'''
    result = parser.parse_graf_wordnet_xml(xml, source_path="full_set/round3/try-v-wn.xml")
    assert len(result["judgments"]) == 1
    item = result["judgments"][0]
    assert item["annotator_id"] == "101"
    assert item["label_set"] == ["3"]
    assert (item["start"], item["end"]) == (40, 44)
    assert item["round"] == "round3"
    assert result["diagnostics"]["judgments_emitted"] == 1
    assert item["annotation_slot"] == "annotation0"


def test_missing_annotator_is_not_silently_converted_to_abstention():
    xml = b'<graph><node id="n1"><fs><f name="sense" value="2" /></fs></node></graph>'
    result = parser.parse_graf_wordnet_xml(xml, source_path="word-wn.xml")
    assert result["judgments"] == []
    assert result["diagnostics"]["sense_feature_structures_without_annotator"] == 1


def test_iaa_table_header_ids_and_disagreement_are_preserved():
    files = {
        "masc_wordsense/data/IAA/round3/README.data.round3": (
            b"annotators: 107, 108, 105\n"
            b"senses, chance-n:\n"
            b"masc_sense_id | wn_sensenum | wn_sense\n"
            b"1 | 1 | first\n999 | 999 | GLOB\n"
        ),
        "masc_wordsense/data/IAA/round3/chance-n.txt": (
            b"107 108 105\n1 1 1\n2 1 2\n999 999 999\n"
        ),
    }
    result = parser._parse_iaa(files)
    assert result["diagnostics"]["table_files_parsed"] == 1
    assert len(result["judgments"]) == 9
    assert result["unique_occurrences"] == 3
    assert result["multi_judged_occurrences"] == 3
    assert result["occurrence_outcomes"]["unanimous"] == 2
    assert result["occurrence_outcomes"]["majority_with_dissent"] == 1
    assert {v["annotator_id"] for v in result["judgments"]} == {"107", "108", "105"}


def test_masi_round_keeps_set_valued_judgments_and_rater_identity():
    files = {
        "masc_wordsense/data/IAA/round5/README.data.round5": b"annotators: 107, 109\n",
        "masc_wordsense/data/IAA/round5/transfer-v.masi.txt": (
            b"1\t{2,3}\t{3}\n2\t4\t4\n3\t5\t6\n"
        ),
    }
    result = parser._parse_iaa(files)
    assert result["masi_pair_count"] == 3
    assert result["masi_exact_set_agreements"] == 1
    assert result["masi_disjoint_set_pairs"] == 1
    assert result["masi_similarity_mean"] is not None
    votes = [v for v in result["judgments"] if v["round"] == "round5"]
    assert len(votes) == 6
    assert votes[0]["label_kind"] == "set_valued_wordnet_senses"
    assert {v["annotator_id"] for v in votes} == {"107", "109"}


def test_alpha_metrics_remain_separate_from_individual_votes():
    files = {
        "masc_wordsense/data/IAA/round3/README.data.round3": b"annotators: 107, 108, 105\n",
        "masc_wordsense/data/IAA/round3/round3.alpha-scores.txt": b"chance-n\t0.72\ntry-v\t0.61\n",
    }
    result = parser._parse_iaa(files)
    assert result["diagnostics"]["alpha_metric_rows"] == 2
    assert len(result["agreement_metrics"]) == 2
    assert result["judgments"] == []


def test_archive_report_keeps_raw_votes_internal_and_does_not_export_them():
    payload = io.BytesIO()
    with zipfile.ZipFile(payload, "w") as archive:
        archive.writestr(
            "masc_wordsense/data/full_set/round3/try-v-p-wn.xml",
            b'<graph><region id="r1" anchors="8-11"/><node id="n1"><fs>'
            b'<f name="annotator" value="107"/><f name="sense" value="2"/>'
            b'</fs></node><link targets="n1 r1"/></graph>',
        )
        archive.writestr(
            "masc_wordsense/data/IAA/round3/README.data.round3",
            b"annotators: 107,108,105\n",
        )
        archive.writestr("masc_wordsense/data/IAA/round3/chance-n.txt", b"1 2 2\n")
    temp = Path("/tmp/masc-parse-test.zip")
    temp.write_bytes(payload.getvalue())
    loaded = parser.load_archive(str(temp))
    assert loaded["xml_judgments"][0]["annotator_id"] == "107"
    assert loaded["xml_judgments"][0]["label_set"] == ["2"]
    assert loaded["xml_annotation_slot_counts"]["annotation_feature_structure"] == 1
    assert loaded["xml_diagnostics"]["judgments_emitted"] == 1
    assert len(loaded["xml_file_summaries"]) == 1
    report = parser.parse_archive(str(temp))
    dumped = json.dumps(report)
    assert report["raw_judgments_exported"] is False
    assert report["xml_wordnet"]["judgment_count"] == 1
    assert "107" not in dumped
    assert '"label_set": ["2"]' not in dumped


def test_nested_annotation_slot_feature_structure_is_parsed():
    xml = b'''<graph>
      <region id="r1" anchors="100-104" />
      <node id="n1"><fs>
        <f name="path" value="document.txt" />
        <f name="orig-start" value="100" />
        <f name="orig-end" value="104" />
        <f name="annotation0"><fs>
          <f name="annotator" value="107" />
          <f name="sense" value="4" />
        </fs></f>
      </fs></node>
      <a ref="#n1" label="#r1" />
    </graph>'''
    result = parser.parse_graf_wordnet_xml(
        xml, source_path="masc_wordsense/data/Full_set/round1/try-v-wn.xml"
    )
    assert len(result["judgments"]) == 1
    vote = result["judgments"][0]
    assert vote["annotator_id"] == "107"
    assert vote["label_set"] == ["4"]
    assert vote["annotation_slot"] == "annotation0"
    assert (vote["start"], vote["end"]) == (100, 104)


def test_readme_sense_inventory_maps_masc_ids_to_wordnet_numbers():
    files = {
        "masc_wordsense/data/IAA/round3/README.data.round3": (
            b"annotators: 107, 108\n"
            b"senses, try-v:\n"
            b"masc_sense_id | wn_sensenum | wn_sense\n"
            b"1 | 4 | first gloss\n"
            b"2 | 7 | second gloss\n"
            b"999 | 999 | GLOB\n"
        )
    }
    raters, maps = parser._readme_metadata(
        files, "masc_wordsense/data/IAA/round3"
    )
    assert raters == ["107", "108"]
    assert maps["try-v"]["1"]["wordnet_sense_number"] == "4"
    assert maps["try-v"]["2"]["wordnet_sense_number"] == "7"
    assert maps["try-v"]["999"]["label_kind"] == "collocation"


def test_iaa_votes_use_wordnet_mapping_and_keep_collocation_separate():
    files = {
        "masc_wordsense/data/IAA/round3/README.data.round3": (
            b"annotators: 107, 108\n"
            b"senses, try-v:\n"
            b"masc_sense_id | wn_sensenum | wn_sense\n"
            b"1 | 4 | first gloss\n"
            b"2 | 7 | second gloss\n"
            b"999 | 999 | GLOB\n"
        ),
        "masc_wordsense/data/IAA/round3/try-v.txt": (
            b"107 108\n1 2\n1 1\n999 999\n"
        ),
    }
    result = parser._parse_iaa(files)
    votes = result["judgments"]
    assert [v["label_set"] for v in votes] == [["4"], ["7"], ["4"], ["4"], ["999"], ["999"]]
    assert result["special_label_counts"]["collocation"] == 2
    assert result["occurrence_outcomes"]["tied_disagreement"] == 1
    assert result["occurrence_outcomes"]["unanimous"] == 2


def test_multiple_nested_annotation_slots_share_one_occurrence_and_source_anchor():
    xml = b'''<graph>
      <node id="n-opaque">
        <fs>
          <f name="orig-start" value="240" />
          <f name="orig-end" value="246" />
          <f name="orig-text-location"><fs>
            <f name="path" value="source/doc-opaque.txt" />
          </fs></f>
          <f name="annotation0"><fs>
            <f name="annotator" value="107" />
            <f name="sense" value="2" />
          </fs></f>
          <f name="annotation1"><fs>
            <f name="annotator" value="108" />
            <f name="sense" value="4" />
          </fs></f>
        </fs>
      </node>
    </graph>'''
    result = parser.parse_graf_wordnet_xml(
        xml, source_path="masc_wordsense/data/Full_set/round3/try-v-wn.xml"
    )
    votes = result["judgments"]
    assert len(votes) == 2
    assert votes[0]["occurrence_id"] == votes[1]["occurrence_id"]
    assert {v["annotator_id"] for v in votes} == {"107", "108"}
    assert {v["label_kind"] for v in votes} == {"wordnet_sense"}
    assert {(v["start"], v["end"]) for v in votes} == {(240, 246)}
    assert result["diagnostics"]["outer_occurrences_seen"] == 1
    assert result["diagnostics"]["occurrences_with_character_span"] == 1
    assert {v["source_document_ref"] for v in votes} == {votes[0]["source_document_ref"]}


def test_scalar_values_nested_in_grapheme_value_nodes_are_decoded_and_classified():
    xml = b'''<graph>
      <node id="n-value-node"><fs>
        <f name="orig-start"><string>310</string></f>
        <f name="orig-end"><string>315</string></f>
        <f name="orig-text-location"><fs>
          <f name="path"><string>source/original-doc.txt</string></f>
        </fs></f>
        <f name="annotation0"><fs>
          <f name="annotator"><string>107</string></f>
          <f name="sense"><string>6</string></f>
        </fs></f>
      </fs></node>
    </graph>'''
    result = parser.parse_graf_wordnet_xml(
        xml, source_path="masc_wordsense/data/Full_set/round3/try-v-wn.xml"
    )
    assert len(result["judgments"]) == 1
    vote = result["judgments"][0]
    assert vote["annotator_id"] == "107"
    assert vote["raw_sense_value"] == "6"
    assert vote["label_kind"] == "wordnet_sense"
    assert (vote["start"], vote["end"]) == (310, 315)
    assert result["diagnostics"]["occurrences_with_source_path"] == 1


def test_explicit_non_sense_responses_are_not_wordnet_senses():
    assert parser._label_kind("No senses is appropriate") == "explicit_no_sense"
    assert parser._label_kind("Wrong part of speech") == "explicit_wrong_pos"
    assert parser._label_kind("Not enough context is available") == "explicit_insufficient_context"
    assert parser._label_kind("Glob") == "collocation"
    assert parser._label_kind("6") == "wordnet_sense"
