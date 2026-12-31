from __future__ import annotations

from wise_n.linguistic_analysis_v15 import ConlluSentence, ConlluToken
from wise_n.linguistic_transfer_v17 import EnglishLinguisticTransfer
from benchmarks.unfamiliar_domain_linguistic_v17 import (
    _choose_margin_threshold,
    _analysis_summary,
    _linguistic_quality_metrics,
    _score_metrics,
    _split_proxy_domain_rows,
)


def test_linguistic_quality_metrics_score_pos_and_argument_relations():
    sentence = ConlluSentence((
        ConlluToken(1, "Mechanics", "mechanic", "NOUN", "Number=Plur", 2, "nsubj"),
        ConlluToken(2, "repair", "repair", "VERB", "VerbForm=Fin", 0, "root"),
        ConlluToken(3, "engines", "engine", "NOUN", "Number=Plur", 2, "obj"),
        ConlluToken(4, ".", ".", "PUNCT", "_", 2, "punct"),
    ))
    analyzer = EnglishLinguisticTransfer().fit((sentence,))
    metrics = _linguistic_quality_metrics(analyzer, (sentence,))
    assert metrics["sentence_alignment_coverage"] == 1.0
    assert metrics["pos_coverage"] == 1.0
    assert metrics["pos_accuracy_on_covered_tokens"] == 1.0
    assert metrics["argument_relation_metrics"]["f1"] == 1.0
    assert metrics["argument_relation_metrics"]["per_relation"]["nsubj"]["gold"] == 1
    assert metrics["argument_relation_metrics"]["per_relation"]["obj"]["gold"] == 1


def test_linguistic_quality_metrics_count_repeated_edges_per_sentence():
    sentence = ConlluSentence((
        ConlluToken(1, "Mechanics", "mechanic", "NOUN", "Number=Plur", 2, "nsubj"),
        ConlluToken(2, "repair", "repair", "VERB", "VerbForm=Fin", 0, "root"),
        ConlluToken(3, "engines", "engine", "NOUN", "Number=Plur", 2, "obj"),
        ConlluToken(4, ".", ".", "PUNCT", "_", 2, "punct"),
    ))
    analyzer = EnglishLinguisticTransfer().fit((sentence,))
    metrics = _linguistic_quality_metrics(analyzer, (sentence, sentence))
    arguments = metrics["argument_relation_metrics"]

    # Identical token offsets in different sentences are separate observations.
    assert arguments["gold"] == 4
    assert arguments["predicted"] == 4
    assert arguments["true_positive"] == 4
    assert arguments["f1"] == 1.0
    assert arguments["per_relation"]["nsubj"]["gold"] == 2
    assert arguments["per_relation"]["obj"]["gold"] == 2


def test_linguistic_quality_metrics_align_decimal_numbers():
    sentence = ConlluSentence((
        # Decimal strings remain one token so the annotated sentence aligns 1:1.
        ConlluToken(1, "3.5", "3.5", "NUM", "NumType=Card", 0, "root"),
    ))
    analyzer = EnglishLinguisticTransfer().fit((sentence,))
    metrics = _linguistic_quality_metrics(analyzer, (sentence,))
    assert metrics["sentences"] == 1
    assert metrics["aligned_sentences"] == 1
    assert metrics["sentence_alignment_coverage"] == 1.0
    assert metrics["tokens"] == 1


def test_proxy_domain_rows_are_split_per_intent_without_overlap():
    rows = [
        ("home a1", "home_a"), ("home a2", "home_a"),
        ("home a3", "home_a"), ("home a4", "home_a"),
        ("utility b1", "utility_b"), ("utility b2", "utility_b"),
        ("seen c1", "seen_c"),
    ]
    label_to_domain = {
        "home_a": "home",
        "utility_b": "utility",
        "seen_c": "banking",
    }
    partitions = _split_proxy_domain_rows(
        rows, label_to_domain, ("home", "utility")
    )
    for domain in ("home", "utility"):
        calibration = partitions[domain]["calibration"]
        validation = partitions[domain]["validation"]
        assert calibration
        assert validation
        assert not ({text for text, _ in calibration} & {text for text, _ in validation})
        assert all(label_to_domain[label] == domain for _, label in calibration + validation)
    assert sum(len(split["calibration"]) for split in partitions.values()) == 3
    assert sum(len(split["validation"]) for split in partitions.values()) == 3


def test_margin_threshold_meets_proxy_false_accept_target_with_minimal_gate():
    scores = [0.9] * 10
    margins = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
    threshold = _choose_margin_threshold(scores, margins, 0.2, 0.20)
    metrics = _score_metrics(scores, margins, 0.2, threshold)
    assert metrics["false_accept_rate"] <= 0.20
    assert threshold == 0.45
    assert _score_metrics(scores, margins, 0.2, 0.40)["false_accept_rate"] > 0.20


def test_margin_gate_never_increases_false_acceptance():
    scores = [0.8, 0.7, 0.9, 0.1]
    margins = [0.2, 0.1, 0.4, 0.9]
    without_margin = _score_metrics(scores, margins, 0.5, 0.0)
    with_margin = _score_metrics(scores, margins, 0.5, 0.3)
    assert with_margin["accepted"] <= without_margin["accepted"]
    assert with_margin["false_accept_rate"] <= without_margin["false_accept_rate"]


def test_linguistic_quality_metrics_separate_inferred_coordination_from_basic_ud_arcs():
    sentence = ConlluSentence((
        ConlluToken(1, "Engineers", "engineer", "NOUN", "Number=Plur", 2, "nsubj"),
        ConlluToken(2, "repair", "repair", "VERB", "VerbForm=Fin", 0, "root"),
        ConlluToken(3, "and", "and", "CCONJ", "_", 2, "cc"),
        ConlluToken(4, "inspect", "inspect", "VERB", "VerbForm=Fin", 2, "conj"),
        ConlluToken(5, "devices", "device", "NOUN", "Number=Plur", 4, "obj"),
        ConlluToken(6, ".", ".", "PUNCT", "_", 2, "punct"),
    ))
    analyzer = EnglishLinguisticTransfer().fit((sentence,))
    metrics = _linguistic_quality_metrics(analyzer, (sentence,))
    assert metrics["argument_relation_metrics"]["f1"] == 1.0
    assert metrics["argument_error_diagnostics"][
        "inferred_coordination_arguments_excluded_from_basic_ud_f1"
    ] >= 1
    assert metrics["clause_dependency_hypotheses"]["count"] >= 1
    assert metrics["argument_error_diagnostics"][
        "clause_dependency_hypotheses_excluded_from_argument_f1"
    ] >= 1



def test_analysis_summary_reports_role_diagnostic_deltas_for_its_partition():
    sentence = ConlluSentence((
        ConlluToken(1, "Mechanics", "mechanic", "NOUN", "Number=Plur", 2, "nsubj"),
        ConlluToken(2, "repair", "repair", "VERB", "VerbForm=Fin", 0, "root"),
        ConlluToken(3, "engines", "engine", "NOUN", "Number=Plur", 2, "obj"),
        ConlluToken(4, ".", ".", "PUNCT", "_", 2, "punct"),
    ))
    analyzer = EnglishLinguisticTransfer().fit((sentence,))
    summary = _analysis_summary(analyzer, [("Mechanics repair engines.", "repair_intent")])
    diagnostics = summary["semantic_role_matching_diagnostics"]
    # With no WordNet graph, both argument hypotheses are counted at the
    # earliest unavailable stage. The report must expose this per partition.
    assert diagnostics["arguments_without_graph_or_arguments"] == 2
