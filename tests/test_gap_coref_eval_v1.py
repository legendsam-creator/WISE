import csv

import pytest

from benchmarks.gap_coref_eval_v1 import evaluate, read_gap_tsv


FIELDS = [
    "ID", "Text", "Pronoun", "Pronoun-offset", "A", "A-offset",
    "A-coref", "B", "B-offset", "B-coref", "URL",
]


def _write_gap(path, *, text="Ann met Bob because she called.", pronoun="she",
               pronoun_offset=20, a="Ann", a_offset=0, a_coref="TRUE",
               b="Bob", b_offset=8, b_coref="FALSE"):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, delimiter="\t")
        writer.writeheader()
        writer.writerow({
            "ID": "validation-1", "Text": text, "Pronoun": pronoun,
            "Pronoun-offset": pronoun_offset, "A": a, "A-offset": a_offset,
            "A-coref": a_coref, "B": b, "B-offset": b_offset,
            "B-coref": b_coref, "URL": "https://en.wikipedia.org/wiki/Example",
        })


def test_gap_loader_validates_character_offsets_and_labels(tmp_path):
    path = tmp_path / "gap.tsv"
    _write_gap(path)
    records = read_gap_tsv(path, "validation")
    assert records[0]["pronoun_span"] == (20, 23)
    assert records[0]["a_span"] == (0, 3)
    assert records[0]["b_span"] == (8, 11)
    assert records[0]["a_coref"] is True
    assert records[0]["b_coref"] is False


def test_gap_loader_rejects_misaligned_offsets(tmp_path):
    path = tmp_path / "gap.tsv"
    _write_gap(path, pronoun_offset=19)
    with pytest.raises(ValueError, match="Pronoun offset does not align"):
        read_gap_tsv(path, "validation")


def test_gap_loader_rejects_invalid_boolean_and_unknown_split(tmp_path):
    path = tmp_path / "gap.tsv"
    _write_gap(path, a_coref="sometimes")
    with pytest.raises(ValueError, match="must be TRUE or FALSE"):
        read_gap_tsv(path, "validation")
    with pytest.raises(ValueError, match="GAP split"):
        read_gap_tsv(path, "train")


def test_evaluator_scores_candidates_without_selecting_an_antecedent(tmp_path):
    path = tmp_path / "gap.tsv"
    _write_gap(path)
    records = read_gap_tsv(path, "validation")

    def provider(text, identifier):
        return {
            "mention_spans": ((0, 3), (8, 11), (20, 23)),
            "links": (
                (20, 23, 0, 3, 1, "anaphora_candidate"),
                (20, 23, 8, 11, 2, "anaphora_candidate"),
            ),
        }

    report = evaluate(records, provider)
    assert report["candidate_pairs"]["true_positive_candidate_pairs"] == 1
    assert report["candidate_pairs"]["predicted_candidate_pairs"] == 2
    assert report["candidate_pairs"]["gold_candidate_pairs"] == 1
    assert report["candidate_pairs"]["precision"] == 0.5
    assert report["candidate_pairs"]["recall"] == 1.0
    assert report["candidate_ranking"]["top_1_gold_pair_coverage"]["covered_gold_pairs"] == 1
    assert report["coverage_and_abstention"]["sources_with_a_gold_candidate"] == 1
    assert report["candidate_mention_detection"]["gold_candidate_mentions_detected"] == 1
    assert report["gold_candidate_direction"]["prior"]["covered_gold_pairs"] == 1
    assert report["candidate_links_by_relation"] == {"anaphora_candidate": 2}
    assert report["policy"]["automatic_antecedent_selections"] == 0
    assert report["policy"]["abstention_preserved"] is True


def test_evaluator_distinguishes_missing_pronoun_from_abstention(tmp_path):
    path = tmp_path / "gap.tsv"
    _write_gap(path)
    records = read_gap_tsv(path, "validation")

    def provider(text, identifier):
        return {"mention_spans": (), "links": ()}

    report = evaluate(records, provider)
    assert report["coverage_and_abstention"]["pronoun_source_span_not_detected"] == 1
    assert report["coverage_and_abstention"]["sources_abstained"] == 1
    assert report["candidate_pairs"]["predicted_candidate_pairs"] == 0
    assert report["policy"]["automatic_antecedent_selections"] == 0
