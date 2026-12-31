import io
import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, "benchmarks")
import parse_masc_multianotator_v1 as parser
import inspect_masc_wordsense_structure as inspector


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
    assert {v["label_kind"] for v in votes} == {"unmapped_source_sense_id"}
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
    assert vote["label_kind"] == "unmapped_source_sense_id"
    assert vote["sense_mapping_status"] == "no_round_inventory"
    assert (vote["start"], vote["end"]) == (310, 315)
    assert result["diagnostics"]["occurrences_with_source_path"] == 1


def test_explicit_non_sense_responses_are_not_wordnet_senses():
    assert parser._label_kind("No senses is appropriate") == "explicit_no_sense"
    assert parser._label_kind("Wrong part of speech") == "explicit_wrong_pos"
    assert parser._label_kind("Not enough context is available") == "explicit_insufficient_context"
    assert parser._label_kind("Glob") == "collocation"
    assert parser._label_kind("6") == "wordnet_sense"



def test_xml_sense_id_is_mapped_to_wordnet_number_with_round_inventory():
    xml = b'''<graph><node id="n1"><fs>
      <f name="orig-start" value="1" />
      <f name="orig-end" value="6" />
      <f name="annotation0"><fs>
        <f name="annotator" value="107" />
        <f name="sense" value="6" />
      </fs></f>
    </fs></node></graph>'''
    result = parser.parse_graf_wordnet_xml(
        xml,
        source_path="masc_wordsense/data/Full_set/round3/try-v-wn.xml",
        sense_map={
            "6": {
                "wordnet_sense_number": "11",
                "label_kind": "wordnet_sense",
            }
        },
    )
    vote = result["judgments"][0]
    assert vote["raw_masc_sense_ids"] == ["6"]
    assert vote["label_set"] == ["11"]
    assert vote["label_kind"] == "wordnet_sense"
    assert vote["sense_mapping_status"] == "mapped"
    assert result["diagnostics"]["sense_mapping_status_counts"] == {"mapped": 1}


def test_archive_maps_xml_votes_and_joins_sentence_index_rows_without_exporting_text():
    payload = io.BytesIO()
    private_context = "PRIVATE_CONTEXT_SENTINEL sentence text stays in process"
    with zipfile.ZipFile(payload, "w") as archive:
        archive.writestr(
            "masc_wordsense/data/Full_set/round3/try-v-wn.xml",
            (
                '<graph><node id="n1"><fs>'
                '<f name="orig-start" value="10"/>'
                '<f name="orig-end" value="18"/>'
                f'<f name="orig-text" value="{private_context}"/>'
                '<f name="orig-text-location"><fs><f name="path" value="doc-a.txt"/>'
                '</fs></f>'
                '<f name="annotation0"><fs><f name="annotator" value="107"/>'
                '<f name="sense" value="1"/></fs></f>'
                '<f name="annotation1"><fs><f name="annotator" value="108"/>'
                '<f name="sense" value="2"/></fs></f>'
                '</fs></node></graph>'
            ).encode("utf-8"),
        )
        archive.writestr(
            "masc_wordsense/data/IAA/round3/README.data.round3",
            (
                b"annotators: 107, 108\n"
                b"senses, try-v:\n"
                b"masc_sense_id | wn_sensenum | wn_sense\n"
                b"1 | 4 | first gloss\n"
                b"2 | 7 | second gloss\n"
            ),
        )
        archive.writestr(
            "masc_wordsense/data/IAA/round3/try-v.txt",
            b"107\t108\n1\t2\n2\t1\n",
        )
        archive.writestr(
            "masc_wordsense/data/IAA/round3/round3-try-v-sentences.txt",
            (
                b"doc-a.txt\t10\t18\tPRIVATE_CONTEXT_SENTINEL sentence text stays in process\n"
                b"doc-b.txt\t20\t28\tsecond context remains private\n"
            ),
        )
    archive_path = Path("/tmp/masc-round3-mapped-context-test.zip")
    archive_path.write_bytes(payload.getvalue())

    loaded = parser.load_archive(str(archive_path))
    xml_votes = loaded["xml_judgments"]
    assert [vote["label_set"] for vote in xml_votes] == [["4"], ["7"]]
    assert {vote["sense_mapping_status"] for vote in xml_votes} == {"mapped"}
    assert all(vote["context_text"] == private_context for vote in xml_votes)

    iaa_votes = loaded["iaa_judgments"]
    assert len(iaa_votes) == 4
    # Row-count compatibility is not proof of item identity. These rows
    # have no explicit item-ID column, so no context may be attached.
    assert all("sentence_index_record" not in vote for vote in iaa_votes)
    assert loaded["iaa"]["sentence_index_diagnostics"]["sentence_index_missing_explicit_item_ids"] == 1
    assert loaded["iaa"]["sentence_index_diagnostics"].get("tables_joined_to_sentence_index", 0) == 0

    report = parser.parse_archive(str(archive_path))
    exported = json.dumps(report)
    assert report["raw_text_exported"] is False
    assert report["raw_judgments_exported"] is False
    assert report["xml_wordnet"]["sense_mapping_status_counts"] == {"mapped": 2}
    assert "PRIVATE_CONTEXT_SENTINEL" not in exported
    assert "sentence text stays in process" not in exported
    assert "second context remains private" not in exported
    assert '"sentence_index_record":' not in exported
    assert '"annotator_id"' not in exported


def test_sentence_index_join_is_rejected_when_row_counts_do_not_match():
    files = {
        "masc_wordsense/data/IAA/round3/README.data.round3": (
            b"annotators: 107, 108\n"
        ),
        "masc_wordsense/data/IAA/round3/try-v.txt": (
            b"107\t108\n1\t2\n2\t1\n"
        ),
        "masc_wordsense/data/IAA/round3/round3-try-v-sentences.txt": (
            b"only one context row\n"
        ),
    }
    result = parser._parse_iaa(files)
    assert result["sentence_index_diagnostics"]["table_sentence_index_row_count_mismatches"] == 1
    assert all("sentence_index_record" not in vote for vote in result["judgments"])


def test_inspector_counts_feature_attribute_value_classes():
    xml = b'''<graph><node id="n1"><fs>
      <f name="sense" value="6"/>
      <f name="annotator" value="107"/>
    </fs></node></graph>'''
    summary = inspector._xml_summary("sample-wn.xml", xml)
    assert summary["feature_value_classes"]["sense"]["sense_number_like"] == 1
    assert summary["feature_value_classes"]["annotator"]["annotator_like_id"] == 1


def test_inspector_checks_sentence_index_and_agreement_table_row_compatibility():
    payload = io.BytesIO()
    with zipfile.ZipFile(payload, "w") as archive:
        archive.writestr(
            "masc_wordsense/data/IAA/round3/try-v.txt",
            b"107\t108\n1\t2\n2\t1\n",
        )
        archive.writestr(
            "masc_wordsense/data/IAA/round3/round3-try-v-sentences.txt",
            b"row one\nrow two\n",
        )
    archive_path = Path("/tmp/masc-sentence-index-shape-test.zip")
    archive_path.write_bytes(payload.getvalue())
    report = inspector.inspect_archive(str(archive_path))
    pairing = report["sentence_index_pairings"][0]
    assert pairing["status"] == "row_count_matches_with_possible_annotator_header"
    assert report["fullset_sentence_segmentation_pairings"] == []
    assert pairing["sentence_index_rows"] == 2
    assert pairing["agreement_table_rows"] == 3



def test_unmapped_numeric_masc_id_is_not_promoted_to_wordnet_sense():
    labels, kinds = parser._mapped_labels("6", {})
    assert labels == ["6"]
    assert kinds == ["unmapped_source_sense_id"]

    xml = b'''<graph><node id="n1"><fs>
      <f name="annotation0"><fs>
        <f name="annotator" value="107" />
        <f name="sense" value="6" />
      </fs></f>
    </fs></node></graph>'''
    result = parser.parse_graf_wordnet_xml(
        xml, source_path="masc_wordsense/data/Full_set/round3/try-v-wn.xml"
    )
    vote = result["judgments"][0]
    assert vote["label_set"] == ["6"]
    assert vote["label_kind"] == "unmapped_source_sense_id"
    assert vote["sense_mapping_status"] == "no_round_inventory"



def test_round_readme_lookup_and_mapping_support_real_masc_header_variants():
    files = {
        "MASC/masc_wordsense/data/IAA/round3/README.data.round3": (
            b"annotators: 107, 108, 105\n"
            b"senses,chance-n:\n"
            b"masc_sense_id\t|\twn_sensenum\t|\twn_sense\n"
            b"1\t|\t2\t|\tfirst gloss\n"
            b"2\t|\t5\t|\tsecond gloss\n"
            b"999\t|\t999\t|\tGLOB\n"
            b"senses cool-j:\n"
            b"masc_sense_id\t|\twn_sensenum\t|\twn_sense\n"
            b"1\t|\t3\t|\tcool gloss\n"
        )
    }
    raters, maps = parser._readme_metadata(
        files, "masc_wordsense/data/IAA/round3"
    )
    assert raters == ["107", "108", "105"]
    assert maps["chance-n"]["1"]["wordnet_sense_number"] == "2"
    assert maps["chance-n"]["2"]["wordnet_sense_number"] == "5"
    assert maps["chance-n"]["999"]["label_kind"] == "collocation"
    assert maps["cool-j"]["1"]["wordnet_sense_number"] == "3"

    diagnostics = parser._readme_structure_diagnostics(
        files, "masc_wordsense/data/IAA/round3"
    )
    assert diagnostics["sense_header_count"] == 2
    assert diagnostics["inventory_header_count"] == 2
    assert diagnostics["inventory_candidate_rows"] == 4
    assert diagnostics["inventory_syntax_counts"]["rows_accepted_by_current_mapping_rule"] == 4
    assert "first gloss" not in json.dumps(diagnostics)


def test_inspector_pairs_annotator_suffixed_tables_with_sentence_indexes():
    payload = io.BytesIO()
    with zipfile.ZipFile(payload, "w") as archive:
        archive.writestr(
            "MASC/masc_wordsense/data/IAA/round2.2/fair-j.5ann.txt",
            b"101\t102\n1\t2\n3\t4\n",
        )
        archive.writestr(
            "MASC/masc_wordsense/data/IAA/round2.2/fair-j.6ann.txt",
            b"101\t102\t103\t105\t107\t108\n1\t2\t3\t4\t5\t6\n"
            b"1\t2\t3\t4\t5\t6\n",
        )
        archive.writestr(
            "MASC/masc_wordsense/data/IAA/round2.2/round2.2-fair-j-sentences.txt",
            b"opaque sentence context one\nopaque sentence context two\n",
        )
    archive_path = Path("/tmp/masc-sentence-index-suffixed-tables.zip")
    archive_path.write_bytes(payload.getvalue())

    report = inspector.inspect_archive(str(archive_path))
    pairings = report["sentence_index_pairings"]
    assert len(pairings) == 2
    assert {item["lemma"] for item in pairings} == {"fair-j"}
    assert {item["status"] for item in pairings} == {
        "row_count_matches_with_possible_annotator_header"
    }
    assert {Path(item["agreement_table_file"]).name for item in pairings} == {
        "fair-j.5ann.txt",
        "fair-j.6ann.txt",
    }
    exported = json.dumps(report)
    assert "opaque sentence context" not in exported



def test_readme_fields_prioritize_pipe_delimiter_over_tab_alignment():
    assert parser._readme_fields("1\t|\t4\t|\tfirst sense gloss") == [
        "1", "4", "first sense gloss"
    ]



def test_utf16_masc_readme_maps_sense_inventory_entries():
    readme = (
        "README.mascSenseIA.rounds2-5.data.round3\n"
        "annotators: 107, 108\n"
        "senses, chance-n:\n"
        "masc_sense_id | wn_sensenum | wn_sense\n"
        "-------------------------------------------\n"
        "1 | 2 | first gloss\n"
        "2 | 5 | second gloss\n"
        "999 | 999 | GLOB\n"
    ).encode("utf-16")
    files = {
        "MASC/masc_wordsense/data/IAA/round3/README.data.round3": readme
    }

    raters, maps = parser._readme_metadata(
        files, "masc_wordsense/data/IAA/round3"
    )
    assert raters == ["107", "108"]
    assert maps["chance-n"]["1"]["wordnet_sense_number"] == "2"
    assert maps["chance-n"]["2"]["wordnet_sense_number"] == "5"
    assert maps["chance-n"]["999"]["label_kind"] == "collocation"

    diagnostics = parser._readme_structure_diagnostics(
        files, "masc_wordsense/data/IAA/round3"
    )
    assert diagnostics["sense_header_count"] == 1
    assert diagnostics["inventory_header_count"] == 1
    assert diagnostics["inventory_candidate_rows"] == 3
    assert diagnostics["inventory_syntax_counts"]["rows_accepted_by_current_mapping_rule"] == 3


def test_readme_decoder_uses_utf8_then_utf16_then_legacy_fallbacks():
    assert parser._decode_readme("senses, fair:\n".encode("utf-8")) == "senses, fair:\n"
    assert parser._decode_readme("senses fair:\n".encode("utf-16")) == "senses fair:\n"
    legacy = "senses, café-j:\n".encode("cp1252")
    assert parser._decode_readme(legacy) == "senses, café-j:\n"



def test_xml_free_text_gloss_maps_only_by_exact_readme_match_and_keeps_commas():
    sense_map = {
        "1": {
            "wordnet_sense_number": "4",
            "display_label": "to make, cause",
            "label_kind": "wordnet_sense",
        },
        "2": {
            "wordnet_sense_number": "7",
            "display_label": "to bring about",
            "label_kind": "wordnet_sense",
        },
    }
    labels, kinds = parser._mapped_labels("To make,   cause", sense_map)
    assert labels == ["4"]
    assert kinds == ["wordnet_sense"]

    xml = b'''<graph><node id="n1"><fs>
      <f name="annotation0"><fs>
        <f name="annotator" value="107" />
        <f name="sense" value="to make, cause" />
      </fs></f>
    </fs></node></graph>'''
    result = parser.parse_graf_wordnet_xml(
        xml,
        source_path="masc_wordsense/data/Full_set/round3/make-v-wn.xml",
        sense_map=sense_map,
    )
    vote = result["judgments"][0]
    assert vote["label_set"] == ["4"]
    assert vote["label_kind"] == "wordnet_sense"
    assert vote["sense_mapping_status"] == "mapped"


def test_duplicate_exact_gloss_preserves_multiple_wordnet_sense_candidates():
    sense_map = {
        "1": {
            "wordnet_sense_number": "4",
            "display_label": "same exact gloss",
            "label_kind": "wordnet_sense",
        },
        "2": {
            "wordnet_sense_number": "8",
            "display_label": "same exact gloss",
            "label_kind": "wordnet_sense",
        },
    }
    labels, kinds = parser._mapped_labels("same exact gloss", sense_map)
    assert labels == ["4", "8"]
    assert kinds == ["wordnet_sense", "wordnet_sense"]


def test_unmatched_free_text_gloss_is_not_mislabeled_as_a_numeric_source_id():
    labels, kinds = parser._mapped_labels(
        "a different descriptive phrase",
        {"1": {
            "wordnet_sense_number": "4",
            "display_label": "known gloss",
            "label_kind": "wordnet_sense",
        }},
    )
    assert labels == ["a different descriptive phrase"]
    assert kinds == ["unmapped_sense_label"]



def test_round_unique_pos_suffixed_xml_lemma_uses_base_readme_inventory():
    inventory = {
        "1": {
            "wordnet_sense_number": "4",
            "display_label": "fair-minded",
            "label_kind": "wordnet_sense",
        }
    }
    selected, mode = parser._select_sense_inventory(
        {"fair": inventory},
        "fair-j",
        {"fair-j"},
    )
    assert selected is inventory
    assert mode == "unique_base_lemma_fallback"


def test_base_lemma_fallback_refuses_ambiguous_pos_collisions():
    inventory = {"1": {"wordnet_sense_number": "4", "display_label": "example"}}
    selected, mode = parser._select_sense_inventory(
        {"exercise": inventory},
        "exercise-v",
        {"exercise-v", "exercise-n"},
    )
    assert selected == {}
    assert mode == "ambiguous_base_lemma"


def test_exact_pos_inventory_key_wins_even_when_other_pos_alias_exists():
    noun_inventory = {"1": {"wordnet_sense_number": "3"}}
    verb_inventory = {"2": {"wordnet_sense_number": "8"}}
    selected, mode = parser._select_sense_inventory(
        {"exercise": {"9": {}}, "exercise-v": verb_inventory},
        "exercise-v",
        {"exercise-v", "exercise-n"},
    )
    assert selected is verb_inventory
    assert mode == "exact_lemma"



def test_inspector_compares_iaa_sentence_rows_with_fullset_source_corpus_privately():
    payload = io.BytesIO()
    with zipfile.ZipFile(payload, "w") as archive:
        archive.writestr(
            "MASC/masc_wordsense/data/Full_set/round3/try-v/try-v.txt",
            (
                "A context example.\n"
                "A second context.\n"
                "A second context.\n"
            ),
        )
        archive.writestr(
            "MASC/masc_wordsense/data/Full_set/round3/try-v/try-v-s.xml",
            b'''<graph>
              <node id="s1"><fs><f name="path" value="source-a.txt"/><f name="orig-start" value="0"/><f name="orig-end" value="18"/></fs></node>
              <node id="s2"><fs><f name="path" value="source-a.txt"/><f name="orig-start" value="19"/><f name="orig-end" value="36"/></fs></node>
              <node id="s3"><fs><f name="path" value="source-b.txt"/><f name="orig-start" value="0"/><f name="orig-end" value="17"/></fs></node>
            </graph>''',
        )
        archive.writestr(
            "MASC/masc_wordsense/data/Full_set/round3/try-v/try-v-wn.xml",
            b'''<graph><node id="target"><fs>
              <f name="orig-start" value="20"/>
              <f name="orig-end" value="26"/>
              <f name="orig-text" value="target"/>
              <f name="orig-text-location"><fs><f name="path" value="doc-a.txt"/></fs></f>
              <f name="annotation0"><fs><f name="annotator" value="107"/><f name="sense" value="1"/></fs></f>
            </fs></node></graph>''',
        )
        archive.writestr(
            "MASC/masc_wordsense/data/IAA/round3/try-v.txt",
            b"107\t108\n1\t1\n2\t2\n3\t3\n",
        )
        archive.writestr(
            "MASC/masc_wordsense/data/IAA/round3/round3-try-v-sentences.txt",
            (
                "A context example.\n"
                "A second context.\n"
                "Missing context.\n"
            ),
        )
    archive_path = Path("/tmp/masc-fullset-context-match-test.zip")
    archive_path.write_bytes(payload.getvalue())

    report = inspector.inspect_archive(str(archive_path))
    pairing = report["sentence_index_pairings"][0]
    assert pairing["status"] == "row_count_matches_with_possible_annotator_header"
    assert pairing["fullset_text_rows"] == 3
    assert pairing["context_rows_exactly_found_in_fullset"] == 1
    assert pairing["context_rows_with_duplicate_fullset_match"] == 1
    assert pairing["context_rows_not_found_in_fullset"] == 1

    xml_summary = next(
        item["orig_text_structure"]
        for item in report["xml_files"]
        if item["path"].endswith("try-v-wn.xml")
    )
    assert xml_summary["orig_text_occurrence_count"] == 1
    assert xml_summary["orig_text_token_count_buckets"] == {"1": 1}
    assert xml_summary["span_width_equals_text_length_count"] == 1

    exported = json.dumps(report)
    assert "A context example" not in exported
    assert "A second context" not in exported
    assert "Missing context" not in exported


def test_orig_text_structure_does_not_export_context_values():
    xml = b'''<graph><node id="n1"><fs>
      <f name="orig-start" value="5"/>
      <f name="orig-end" value="16"/>
      <f name="orig-text" value="private context"/>
    </fs></node></graph>'''
    summary = inspector._orig_text_structure(xml)
    assert summary["orig_text_occurrence_count"] == 1
    assert summary["orig_text_token_count_buckets"] == {"2": 1}
    assert "private context" not in json.dumps(summary)



def test_source_anchor_structure_counts_document_spans_without_exporting_paths():
    xml = b'''<graph xmlns:g="urn:grapheme">
      <node id="n1"><fs>
        <f name="orig-start" value="20"/>
        <f name="orig-end" value="26"/>
        <f name="path" value="private/source-a.txt"/>
      </fs></node>
      <node id="n2"><fs>
        <f name="orig-start" value="20"/>
        <f name="orig-end" value="26"/>
        <f name="orig-text-location"><fs>
          <f name="path" g:value="private/source-a.txt"/>
        </fs></f>
      </fs></node>
      <node id="n3"><fs>
        <f name="orig-start" value="30"/>
        <f name="orig-end" value="35"/>
      </fs></node>
    </graph>'''
    summary = inspector._source_anchor_structure(xml)
    assert summary["feature_structures_seen"] == 4
    assert summary["source_anchor_candidate_count"] == 3
    assert summary["source_path_ref_count"] == 1
    assert summary["records_with_source_path_and_valid_span"] == 2
    assert summary["records_missing_source_path"] == 1
    assert summary["duplicate_path_span_records"] == 1
    assert "private/source-a.txt" not in json.dumps(summary)



def test_source_anchor_inspector_reads_path_and_offsets_nested_in_location_fs():
    xml = b'''<graph xmlns:g="urn:grapheme">
      <node id="n1"><fs>
        <f name="orig-text-location"><fs>
          <f name="path" g:value="private/source-b.txt"/>
          <f name="orig-start" value="120"/>
          <f name="orig-end" value="131"/>
        </fs></f>
      </fs></node>
    </graph>'''
    summary = inspector._source_anchor_structure(xml)
    assert summary["feature_structures_seen"] == 2
    assert summary["source_anchor_candidate_count"] == 1
    assert summary["source_path_ref_count"] == 1
    assert summary["records_with_source_path_and_valid_span"] == 1
    assert summary["records_missing_source_path"] == 0
    assert summary["records_missing_orig_start"] == 0
    assert summary["records_missing_orig_end"] == 0
    assert "private/source-b.txt" not in json.dumps(summary)



def test_round_one_inventory_is_found_beside_full_set_annotations():
    files = {
        "masc_wordsense/data/Full_set/round1/README.round1": (
            b"annotators: 101, 102\n"
            b"senses, demolish-v:\n"
            b"masc_sense_id | wn_sensenum | wn_sense\n"
            b"1 | 2 | destroy or ruin\n"
        )
    }
    path = parser._find_round_readme(
        files, "masc_wordsense/data/IAA/round1"
    )
    assert path == "masc_wordsense/data/Full_set/round1/README.round1"
    raters, maps = parser._readme_metadata(
        files, "masc_wordsense/data/IAA/round1"
    )
    assert raters == ["101", "102"]
    assert maps["demolish-v"]["1"]["wordnet_sense_number"] == "2"


def test_round_two_point_two_lemma_names_keep_pos_suffix_for_exact_join():
    assert parser._lemma(
        "masc_wordsense/data/Full_set/round2.2/fair-j/fair-j-wn.xml"
    ) == "fair-j"
    assert parser._select_sense_inventory(
        {"fair-j": {"1": {"wordnet_sense_number": "3"}}},
        "fair-j",
        {"fair-j", "know-v", "land-n"},
    )[1] == "exact_lemma"


def test_duplicate_gloss_is_counted_as_ambiguous_not_mapped():
    sense_map = {
        "1": {"wordnet_sense_number": "4", "display_label": "same gloss", "label_kind": "wordnet_sense"},
        "2": {"wordnet_sense_number": "8", "display_label": "same gloss", "label_kind": "wordnet_sense"},
    }
    assert parser._sense_mapping_status("same gloss", sense_map) == "ambiguous"
    assert parser._sense_mapping_status("{same gloss, 1}", sense_map) == "ambiguous"


def test_sentence_index_join_rejects_nonsequential_item_ids():
    files = {
        "masc_wordsense/data/IAA/round3/README.data.round3": b"""annotators: 107, 108
""",
        "masc_wordsense/data/IAA/round3/try-v.txt": b"""107 108
10 1 2
30 2 1
""",
        "masc_wordsense/data/IAA/round3/round3-try-v-sentences.txt": b"""first context
second context
""",
    }
    result = parser._parse_iaa(files)
    diagnostics = result["sentence_index_diagnostics"]
    assert diagnostics["table_sentence_index_item_id_mismatches"] == 1
    assert diagnostics.get("tables_joined_to_sentence_index", 0) == 0
    assert all("sentence_index_record" not in vote for vote in result["judgments"])


def test_sentence_index_join_rejects_blank_context_rows():
    files = {
        "masc_wordsense/data/IAA/round3/README.data.round3": b"""annotators: 107, 108
""",
        "masc_wordsense/data/IAA/round3/try-v.txt": b"""107 108
1 2
2 1
""",
        "masc_wordsense/data/IAA/round3/round3-try-v-sentences.txt": (
            b"""first context

"""
        ),
    }
    result = parser._parse_iaa(files)
    diagnostics = result["sentence_index_diagnostics"]
    assert diagnostics["sentence_index_blank_rows"] == 1
    assert diagnostics.get("tables_joined_to_sentence_index", 0) == 0
    assert all("sentence_index_record" not in vote for vote in result["judgments"])


def test_round_one_readme_diagnostics_expose_only_inventory_signal_lines():
    files = {
        "masc_wordsense/data/Full_set/round1/README.round1": (
            b"""annotators: 101, 102
WordNet Sense Inventory
demolish-v sense list
1 | 2 | destroy or ruin
"""
        )
    }
    diagnostic = parser._readme_structure_diagnostics(
        files, "masc_wordsense/data/IAA/round1"
    )
    assert diagnostic["readme_signal_lines"] == [
        "WordNet Sense Inventory", "demolish-v sense list"
    ]
    assert "annotators: 101" not in json.dumps(diagnostic)


def test_sentence_index_join_requires_sequential_explicit_item_ids():
    files = {
        "masc_wordsense/data/IAA/round3/README.data.round3": (
            b"annotators: 107, 108\n"
        ),
        "masc_wordsense/data/IAA/round3/try-v.txt": (
            b"107\t108\n1\t1\t2\n2\t2\t1\n"
        ),
        "masc_wordsense/data/IAA/round3/round3-try-v-sentences.txt": (
            b"first context\nsecond context\n"
        ),
    }
    result = parser._parse_iaa(files)
    diagnostics = result["sentence_index_diagnostics"]
    assert diagnostics["tables_joined_to_sentence_index"] == 1
    assert diagnostics["votes_joined_to_sentence_index"] == 4
    assert {vote["sentence_index_ordinal"] for vote in result["judgments"]} == {1, 2}


def test_sentence_index_join_rejects_row_count_match_without_item_ids():
    files = {
        "masc_wordsense/data/IAA/round3/README.data.round3": (
            b"annotators: 107, 108\n"
        ),
        "masc_wordsense/data/IAA/round3/try-v.txt": (
            b"107\t108\n1\t2\n2\t1\n"
        ),
        "masc_wordsense/data/IAA/round3/round3-try-v-sentences.txt": (
            b"first context\nsecond context\n"
        ),
    }
    result = parser._parse_iaa(files)
    diagnostics = result["sentence_index_diagnostics"]
    assert diagnostics["sentence_index_missing_explicit_item_ids"] == 1
    assert diagnostics.get("tables_joined_to_sentence_index", 0) == 0
    assert all("sentence_index_record" not in vote for vote in result["judgments"])


def test_round_one_global_wordnet_31_crosswalk_maps_exact_sense_numbers_and_keys():
    readme = """SENSE INVENTORY
wn-3.1 sense | wn-sense-key
1 | demolish%2:30:00::
2 | demolish%2:30:01::
1 | development%1:09:00::
WORDNET SENSES USED
word-pos | wn senses | senses used | tokens
demolish-v | 4 | 2 | 50
""".encode("utf-8")
    files = {
        "masc_wordsense/data/Full_set/round1/README.round1": readme
    }
    _, maps = parser._readme_metadata(
        files, "masc_wordsense/data/IAA/round1"
    )
    demolish = maps["demolish-v"]
    assert demolish["1"]["wordnet_sense_number"] == "1"
    assert demolish["demolish%2:30:00::"]["wordnet_sense_number"] == "1"
    assert demolish["2"]["wordnet_sense_number"] == "2"
    labels, kinds = parser._mapped_labels("demolish%2:30:00::", demolish)
    assert labels == ["1"]
    assert kinds == ["wordnet_sense"]


def test_round_one_crosswalk_does_not_fuzzy_map_unknown_sense_keys():
    maps, diagnostics = parser._round1_global_sense_inventory(
        "SENSE INVENTORY\n"
        "wn-3.1 sense | wn-sense-key\n"
        "1 | demolish%2:30:00::\n"
        "WORDNET SENSES USED\n"
    )
    assert diagnostics["crosswalk_rows_parsed"] == 1
    labels, kinds = parser._mapped_labels(
        "demolish%2:30:99::", maps["demolish-v"]
    )
    assert labels == ["demolish%2:30:99::"]
    assert kinds == ["unmapped_sense_code"]
