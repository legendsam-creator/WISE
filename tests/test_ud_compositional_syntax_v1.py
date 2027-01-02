from __future__ import annotations

from wise_n.linguistic_analysis_v15 import ConlluSentence, ConlluToken
from benchmarks.ud_compositional_syntax_v1 import _alignment_failure_kind, _prf, _score_sentence, _token_alignment


def _sentence():
    return ConlluSentence((
        ConlluToken(1, "Mechanics", "mechanic", "NOUN", "_", 2, "nsubj"),
        ConlluToken(2, "repair", "repair", "VERB", "_", 0, "root"),
        ConlluToken(3, "engines", "engine", "NOUN", "_", 2, "obj"),
        ConlluToken(4, ".", ".", "PUNCT", "_", 2, "punct"),
    ))


class _Prediction:
    def __init__(self):
        self.tokens = (
            type("Token", (), {"upos": "NOUN"})(),
            type("Token", (), {"upos": "VERB"})(),
            type("Token", (), {"upos": "NOUN"})(),
            type("Token", (), {"upos": "PUNCT"})(),
        )
        self.arguments = (
            type("Arc", (), {"head_index": 1, "child_index": 0, "relation": "nsubj",
                             "confidence": 0.8, "source": "test"})(),
            type("Arc", (), {"head_index": 1, "child_index": 2, "relation": "obj",
                             "confidence": 0.8, "source": "test"})(),
            type("Arc", (), {"head_index": 1, "child_index": 3, "relation": "obj",
                             "confidence": 0.8, "source": "test"})(),
        )


def test_exact_arc_scoring_preserves_relation_and_token_indices():
    result = _score_sentence(_sentence(), _Prediction())
    assert len(result["gold"]) == 2
    assert len(result["predicted"]) == 2
    assert len(result["true_positive"]) == 2
    assert len(result["attachment_true_positive"]) == 2


def test_prf_reports_zero_denominators_without_division_errors():
    assert _prf(0, 0, 0) == {
        "precision": 0.0, "recall": 0.0, "f1": 0.0,
        "true_positive": 0, "predicted": 0, "gold": 0,
    }



def test_alignment_diagnostics_identify_token_boundary_mismatch():
    assert _alignment_failure_kind(
        ["I", "can't", "go", "."],
        ["I", "ca", "n't", "go", "."],
    ) == "token_boundary_or_segmentation"


def test_alignment_diagnostics_identify_punctuation_mismatch():
    assert _alignment_failure_kind(["Hello", "."], ["Hello", "!"]) == "punctuation_boundary_difference"


def test_alignment_diagnostics_do_not_silently_normalize_lexical_mismatch():
    assert _alignment_failure_kind(["can't"], ["can", "not"]) == "token_count_and_surface_difference"



def test_character_span_alignment_recovers_unambiguous_tokens_across_contraction_split():
    gold = ConlluSentence((
        ConlluToken(1, "I", "I", "PRON", "_", 3, "nsubj"),
        ConlluToken(2, "can't", "can", "AUX", "_", 3, "aux"),
        ConlluToken(3, "go", "go", "VERB", "_", 0, "root"),
        ConlluToken(4, ".", ".", "PUNCT", "_", 3, "punct"),
    ))
    predicted = type("Prediction", (), {
        "tokens": tuple(type("Token", (), {"surface": value})() for value in
                        ("I", "ca", "n't", "go", ".")),
        "arguments": (),
    })()
    mapping, kind = _token_alignment(gold, predicted)
    assert kind == "token_boundary_or_segmentation"
    assert mapping == {0: 0, 3: 2, 4: 3}



def test_arc_scoring_uses_only_unambiguous_mapped_token_spans():
    gold = ConlluSentence((
        ConlluToken(1, "I", "I", "PRON", "_", 3, "nsubj"),
        ConlluToken(2, "can't", "can", "AUX", "_", 3, "aux"),
        ConlluToken(3, "go", "go", "VERB", "_", 0, "root"),
        ConlluToken(4, ".", ".", "PUNCT", "_", 3, "punct"),
    ))
    predicted = type("Prediction", (), {
        "tokens": tuple(type("Token", (), {"surface": value, "upos": pos})() for value, pos in
                        (("I", "PRON"), ("ca", "AUX"), ("n't", "PART"),
                         ("go", "VERB"), (".", "PUNCT"))),
        "arguments": (
            type("Arc", (), {"head_index": 3, "child_index": 0,
                             "relation": "nsubj", "confidence": 0.8,
                             "source": "test"})(),
        ),
    })()
    mapping, _ = _token_alignment(gold, predicted)
    scored = _score_sentence(gold, predicted, mapping)
    assert scored["gold"] == {(2, 0, "nsubj")}
    assert scored["predicted"] == {(2, 0, "nsubj")}
    assert scored["true_positive"] == {(2, 0, "nsubj")}



def test_oblique_scoring_reports_case_marker_separately_from_arc_attachment():
    gold = ConlluSentence((
        ConlluToken(1, "Mechanics", "mechanic", "NOUN", "_", 2, "nsubj"),
        ConlluToken(2, "deliver", "deliver", "VERB", "_", 0, "root"),
        ConlluToken(3, "packages", "package", "NOUN", "_", 2, "obj"),
        ConlluToken(4, "to", "to", "ADP", "_", 5, "case"),
        ConlluToken(5, "clients", "client", "NOUN", "_", 2, "obl"),
    ))
    predicted = type("Prediction", (), {
        "tokens": tuple(type("Token", (), {"upos": pos})() for pos in
                        ("NOUN", "VERB", "NOUN", "ADP", "NOUN")),
        "arguments": (
            type("Arc", (), {"head_index": 1, "child_index": 4,
                             "relation": "obl", "marker": "to",
                             "confidence": 0.8, "source": "test"})(),
        ),
    })()
    scored = _score_sentence(gold, predicted)
    assert scored["true_positive"] == {(1, 4, "obl")}
    assert scored["by_oblique_marker"]["to"] == {
        "gold": 1, "predicted": 1, "true_positive": 1
    }



def test_oblique_scoring_reports_predicate_marker_pair():
    gold = ConlluSentence((
        ConlluToken(1, "Mechanics", "mechanic", "NOUN", "_", 2, "nsubj"),
        ConlluToken(2, "deliver", "deliver", "VERB", "_", 0, "root"),
        ConlluToken(3, "packages", "package", "NOUN", "_", 2, "obj"),
        ConlluToken(4, "to", "to", "ADP", "_", 5, "case"),
        ConlluToken(5, "clients", "client", "NOUN", "_", 2, "obl"),
    ))
    predicted = type("Prediction", (), {
        "tokens": tuple(type("Token", (), {"upos": pos})() for pos in
                        ("NOUN", "VERB", "NOUN", "ADP", "NOUN")),
        "arguments": (
            type("Arc", (), {"head_index": 1, "child_index": 4,
                             "relation": "obl", "marker": "to",
                             "confidence": 0.8, "source": "test"})(),
        ),
    })()
    scored = _score_sentence(gold, predicted)
    assert scored["by_oblique_predicate_marker"]["deliver|to"] == {
        "gold": 1, "predicted": 1, "true_positive": 1
    }



def test_predicate_marker_support_buckets_separate_unseen_and_sparse_pairs():
    from benchmarks.ud_compositional_syntax_v1 import _predicate_marker_support_bucket

    assert [
        _predicate_marker_support_bucket(0, 0),
        _predicate_marker_support_bucket(0, 12),
        *(_predicate_marker_support_bucket(n, 20) for n in (1, 2, 4, 5, 9, 10, 50)),
    ] == [
        "0_predicate_unseen", "0_pair_seen_predicate",
        "1", "2-4", "2-4", "5-9", "5-9", "10+", "10+"
    ]



def test_pp_diagnostics_distinguish_nominal_modifier_misattached_to_verb():
    gold = ConlluSentence((
        ConlluToken(1, "Mechanics", "mechanic", "NOUN", "_", 2, "nsubj"),
        ConlluToken(2, "repaired", "repair", "VERB", "_", 0, "root"),
        ConlluToken(3, "devices", "device", "NOUN", "_", 2, "obj"),
        ConlluToken(4, "with", "with", "ADP", "_", 5, "case"),
        ConlluToken(5, "cameras", "camera", "NOUN", "_", 3, "nmod"),
    ))
    predicted = type("Prediction", (), {
        "tokens": tuple(type("Token", (), {"upos": pos})() for pos in
                        ("NOUN", "VERB", "NOUN", "ADP", "NOUN")),
        "arguments": (
            type("Arc", (), {"head_index": 1, "child_index": 4,
                             "relation": "obl", "marker": "with",
                             "confidence": 0.8, "source": "test"})(),
        ),
    })()
    scored = _score_sentence(gold, predicted)
    assert scored["pp_attachment_diagnostics"] == {
        "gold_nominal_modifier": 1,
        "predicted_oblique": 1,
        "predicted_on_gold_nmod": 1,
    }
    assert scored["pp_marker_attachment_diagnostics"]["with"] == {
        "gold_NOUN:nmod": 1,
        "predicted_oblique": 1,
        "predicted_on_gold_nmod": 1,
    }


def test_pp_diagnostics_confirm_correct_verb_oblique_attachment():
    gold = ConlluSentence((
        ConlluToken(1, "Mechanics", "mechanic", "NOUN", "_", 2, "nsubj"),
        ConlluToken(2, "deliver", "deliver", "VERB", "_", 0, "root"),
        ConlluToken(3, "packages", "package", "NOUN", "_", 2, "obj"),
        ConlluToken(4, "to", "to", "ADP", "_", 5, "case"),
        ConlluToken(5, "clients", "client", "NOUN", "_", 2, "obl"),
    ))
    predicted = type("Prediction", (), {
        "tokens": tuple(type("Token", (), {"upos": pos})() for pos in
                        ("NOUN", "VERB", "NOUN", "ADP", "NOUN")),
        "arguments": (
            type("Arc", (), {"head_index": 1, "child_index": 4,
                             "relation": "obl", "marker": "to",
                             "confidence": 0.8, "source": "test"})(),
        ),
    })()
    scored = _score_sentence(gold, predicted)
    assert scored["pp_attachment_diagnostics"] == {
        "correct_verb_attachment": 1,
        "gold_verb_oblique": 1,
        "predicted_oblique": 1,
    }
    assert scored["pp_marker_attachment_diagnostics"]["to"] == {
        "correct_verb_attachment": 1,
        "gold_VERB:obl": 1,
        "predicted_oblique": 1,
    }



def test_missed_oblique_diagnostics_distinguish_recognized_marker_from_missing_edge():
    gold = ConlluSentence((
        ConlluToken(1, "Technicians", "technician", "NOUN", "_", 2, "nsubj"),
        ConlluToken(2, "inspect", "inspect", "VERB", "_", 0, "root"),
        ConlluToken(3, "devices", "device", "NOUN", "_", 2, "obj"),
        ConlluToken(4, "with", "with", "ADP", "_", 5, "case"),
        ConlluToken(5, "cameras", "camera", "NOUN", "_", 2, "obl"),
    ))
    predicted = type("Prediction", (), {
        "tokens": tuple(
            type("Token", (), {"upos": token.upos})()
            for token in gold.tokens
        ),
        "arguments": (),
    })()
    result = _score_sentence(gold, predicted)
    assert result["pp_attachment_diagnostics"]["gold_verb_oblique_missed"] == 1
    assert result["pp_attachment_diagnostics"]["missed_marker_recognized_no_edge"] == 1
    assert result["pp_attachment_diagnostics"]["missed_target_selected_but_no_edge"] == 1


def test_missed_pp_target_pos_window_diagnostic_contains_no_surface_text():
    gold = ConlluSentence((
        ConlluToken(1, "Technicians", "technician", "NOUN", "_", 2, "nsubj"),
        ConlluToken(2, "inspect", "inspect", "VERB", "_", 0, "root"),
        ConlluToken(3, "with", "with", "ADP", "_", 4, "case"),
        ConlluToken(4, "unknown", "unknown", "NOUN", "_", 2, "obl"),
    ))
    predicted = type("Prediction", (), {
        "tokens": tuple(
            type("Token", (), {"upos": pos})()
            for pos in ("NOUN", "VERB", "ADP", "DET", "ADJ", "X")
        ),
        "arguments": (),
    })()
    result = _score_sentence(gold, predicted)
    diagnostics = result["pp_attachment_diagnostics"]
    assert diagnostics["missed_marker_no_nominal_target"] == 1
    assert diagnostics["missed_marker_no_nominal_target_pos_window_DET>ADJ>X"] == 1
    assert all("unknown" not in key for key in diagnostics)
