from __future__ import annotations

from wise_n.linguistic_analysis_v15 import ConlluSentence, ConlluToken
from wise_n.linguistic_transfer_v17 import EnglishLinguisticTransfer
from benchmarks.unfamiliar_domain_linguistic_v17 import _linguistic_quality_metrics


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


def test_linguistic_quality_metrics_report_unaligned_sentences():
    sentence = ConlluSentence((
        ConlluToken(1, "ca", "can", "AUX", "_", 0, "root"),
        ConlluToken(2, "n't", "not", "PART", "_", 1, "advmod"),
        ConlluToken(3, "leave", "leave", "VERB", "VerbForm=Inf", 1, "xcomp"),
    ))
    analyzer = EnglishLinguisticTransfer().fit((sentence,))
    metrics = _linguistic_quality_metrics(analyzer, (sentence,))
    assert metrics["sentences"] == 1
    assert metrics["aligned_sentences"] == 0
    assert metrics["sentence_alignment_coverage"] == 0.0
    assert metrics["tokens"] == 0
