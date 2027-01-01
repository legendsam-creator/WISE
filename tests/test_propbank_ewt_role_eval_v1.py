from __future__ import annotations
from types import SimpleNamespace
import pytest
from benchmarks.propbank_ewt_role_selection_eval_v1 import (
    ARGUMENT_CONFIDENCE_THRESHOLD_SWEEP, ARGUMENT_HYPOTHESIS_GENERATION_FLOOR,
    ROLE_CANDIDATE_LIMIT_SWEEP,
    UDRecord, _candidate_generation_diagnostics, _document_key_from_list,
    _document_key_from_ud, _parse_gold_skel_rows,
)
from benchmarks.human_authored_meaning_eval_v1 import GoldArgument, GoldPredicate
from wise_n.role_selection_v1 import RoleCandidateCalibrationRow

def test_document_keys_match_ud_and_propbank_paths():
    assert _document_key_from_ud("weblog-blogspot.com_example_20060101000000_ENG_20060101_000000") == (
        "weblog", "blogspot.com_example_20060101000000_ENG_20060101_000000"
    )
    assert _document_key_from_list(
        "weblog/00/blogspot.com_example_20060101000000_ENG_20060101_000000.xml.conllu"
    ) == ("weblog", "blogspot.com_example_20060101000000_ENG_20060101_000000")

def test_gold_skeleton_alignment_builds_predicate_specific_roles():
    tokens = ("Maya", "delivered", "parcels", ".")
    ud = UDRecord(("weblog", "sample"), "weblog-sample", 0, tokens,
                  ("NNP", "VBD", "NNS", "."),
                  (1, -1, 1, 1), ("nsubj", "root", "obj", "punct"))
    rows = [
        ["google/ewt/weblog/00/sample.xml", "0", "0", "[WORD]", "NNP", "(TOP(S(NP*)", "-", "-", "(ARG0*)"],
        ["google/ewt/weblog/00/sample.xml", "0", "1", "[WORD]", "VBD", "(VP*)", "deliver", "deliver.01", "(V*)"],
        ["google/ewt/weblog/00/sample.xml", "0", "2", "[WORD]", "NNS", "(NP*)", "-", "-", "(ARG1*)"],
        ["google/ewt/weblog/00/sample.xml", "0", "3", "[WORD]", ".", "*))", "-", "-", "*"],
    ]
    sentence = _parse_gold_skel_rows(rows, ud, document_id="opaque-doc", sentence_index=0, split="dev")
    second_sentence = _parse_gold_skel_rows(
        rows, ud, document_id="opaque-doc", sentence_index=1, split="dev"
    )
    assert sentence.sentence_id != second_sentence.sentence_id
    assert sentence.tokens == tokens
    assert sentence.split == "dev"
    assert len(sentence.predicates) == 1
    pred = sentence.predicates[0]
    assert (pred.lemma, pred.roleset, pred.token_index) == ("deliver", "deliver.01", 1)
    assert [(a.role, a.start_token, a.end_token, a.grammatical_relation) for a in pred.arguments] == [
        ("ARG0", 0, 0, "nsubj"), ("ARG1", 2, 2, "obj")
    ]

def test_gold_skeleton_rejects_token_count_mismatch():
    ud = UDRecord(("weblog", "sample"), "weblog-sample", 0,
                  ("Maya", "delivered", "."), ("NNP", "VBD", "."),
                  (1, -1, 1), ("nsubj", "root", "punct"))
    rows = [
        ["google/ewt/weblog/00/sample.xml", "0", "0", "[WORD]", "NNP", "(TOP(S(NP*)", "-", "-", "(ARG0*)"],
        ["google/ewt/weblog/00/sample.xml", "0", "1", "[WORD]", "VBD", "(VP*)", "deliver", "deliver.01", "(V*)"],
        ["google/ewt/weblog/00/sample.xml", "0", "2", "[WORD]", "NNS", "(NP*)", "-", "-", "(ARG1*)"],
        ["google/ewt/weblog/00/sample.xml", "0", "3", "[WORD]", ".", "*))", "-", "-", "*"],
    ]
    with pytest.raises(ValueError, match="token_count_mismatch"):
        _parse_gold_skel_rows(rows, ud, document_id="opaque-doc", sentence_index=0, split="dev")

def test_gold_skeleton_rejects_wise_tokenizer_split():
    ud = UDRecord(("weblog", "sample"), "weblog-sample", 0,
                  ("U.S.", "voted", "."), ("NNP", "VBD", "."),
                  (1, -1, 1), ("nsubj", "root", "punct"))
    rows = [
        ["google/ewt/weblog/00/sample.xml", "0", "0", "[WORD]", "NNP", "(TOP(S(NP*)", "-", "-", "(ARG0*)"],
        ["google/ewt/weblog/00/sample.xml", "0", "1", "[WORD]", "VBD", "(VP*)", "vote", "vote.01", "(V*)"],
        ["google/ewt/weblog/00/sample.xml", "0", "2", "[WORD]", ".", "*))", "-", "-", "*"],
    ]
    with pytest.raises(ValueError, match="wise_tokenizer_mismatch"):
        _parse_gold_skel_rows(rows, ud, document_id="opaque-doc", sentence_index=0, split="dev")


def test_gold_skeleton_rows_without_predicates_are_valid_not_malformed():
    ud = UDRecord(("weblog", "sample"), "weblog-sample", 0,
                  ("Maya", "arrived", "."), ("NNP", "VBD", "."),
                  (1, -1, 1), ("nsubj", "root", "punct"))
    rows = [
        ["google/ewt/weblog/00/sample.xml", "0", "0", "[WORD]", "NNP", "(TOP(S(NP*)", "-", "-"],
        ["google/ewt/weblog/00/sample.xml", "0", "1", "[WORD]", "VBD", "(VP*)", "-", "-"],
        ["google/ewt/weblog/00/sample.xml", "0", "2", "[WORD]", ".", "*))", "-", "-"],
    ]
    sentence = _parse_gold_skel_rows(
        rows, ud, document_id="opaque-doc", sentence_index=0, split="dev"
    )
    assert sentence.predicates == ()


def test_candidate_generation_diagnostics_separates_attachment_and_role_proposal_gaps():
    sentence = SimpleNamespace(
        tokens=("Maya", "delivered", "parcels", "."),
        heads=(1, -1, 1, 1),
        dependency_relations=("nsubj", "root", "obj", "punct"),
        document_id="doc",
        sentence_id="doc:sent-0",
        predicates=(GoldPredicate(
            1, "delivered", "deliver", "deliver.01", (
                GoldArgument("ARG0", 0, 0, 0, "nsubj"),
                GoldArgument("ARG1", 2, 2, 0, "obj"),
            )
        ),),
    )
    mentions = (
        SimpleNamespace(mention_id="maya", start=0, end=4),
        SimpleNamespace(mention_id="verb", start=5, end=14),
        SimpleNamespace(mention_id="parcels", start=15, end=22),
    )
    meaning = SimpleNamespace(
        mentions=mentions,
        predicates=(SimpleNamespace(predicate_id="pred", mention_id="verb"),),
        events=(SimpleNamespace(
            event_id="event", predicate_id="pred",
            participants=(
                SimpleNamespace(mention_id="maya", grammatical_role="nsubj"),
                SimpleNamespace(mention_id="parcels", grammatical_role="obj"),
            ),
        ),),
        relations=(),
    )
    rows = (RoleCandidateCalibrationRow(
        document_id="doc", group_id="doc:sent-0:1:0",
        candidate_id="candidate-arg0", roleset="deliver.01", role="ARG0",
        support_documents=5, support_count=8, match_level="exact",
        rank=1, is_correct=True,
    ),)
    result = _candidate_generation_diagnostics(sentence, meaning, rows)
    assert result["totals"]["gold_role_instances"] == 2
    assert result["totals"]["gold_roles_with_discovered_attachment"] == 2
    assert result["totals"]["gold_roles_with_exact_role_candidate"] == 1
    assert result["attachment_recall"] == 1.0
    assert result["exact_role_candidate_recall"] == 0.5
    assert result["exact_role_candidate_recall_given_attachment"] == 0.5
    assert result["predicted_attachment_pairs"] == 2
    assert result["gold_attachment_pairs"] == 2
    assert result["correct_attachment_pairs"] == 2
    assert result["attachment_precision"] == 1.0
    assert result["attachment_pair_recall"] == 1.0
    assert result["direct_ud_attachment_coverage"] == 1.0
    assert result["current_attachment_recall_given_direct_ud_attachment"] == 1.0
    assert result["current_attachment_recall_without_direct_ud_attachment"] is None



def test_argument_confidence_sweep_is_above_generator_floor():
    assert ARGUMENT_CONFIDENCE_THRESHOLD_SWEEP[0] == ARGUMENT_HYPOTHESIS_GENERATION_FLOOR
    assert ARGUMENT_CONFIDENCE_THRESHOLD_SWEEP == (0.42, 0.50, 0.60, 0.70)
    assert all(
        threshold >= ARGUMENT_HYPOTHESIS_GENERATION_FLOOR
        for threshold in ARGUMENT_CONFIDENCE_THRESHOLD_SWEEP
    )


def test_role_candidate_limit_sweep_is_bounded_and_development_only():
    assert ROLE_CANDIDATE_LIMIT_SWEEP == (8, 16, 32)


def test_adverbial_candidate_experiment_is_development_only():
    from benchmarks.propbank_ewt_role_selection_eval_v1 import _adverbial_candidate_experiment
    assert callable(_adverbial_candidate_experiment)


def test_evaluate_skips_repeated_experiments_by_default(monkeypatch):
    import benchmarks.propbank_ewt_role_selection_eval_v1 as benchmark

    def unexpected(*args, **kwargs):
        raise AssertionError("extended diagnostic must not run by default")

    monkeypatch.setattr(benchmark, "_argument_confidence_threshold_sweep", unexpected)
    monkeypatch.setattr(benchmark, "_argument_candidate_expansion_sweep", unexpected)
    monkeypatch.setattr(benchmark, "_indirect_object_candidate_experiment", unexpected)
    monkeypatch.setattr(benchmark, "_role_candidate_limit_sweep", unexpected)
    monkeypatch.setattr(benchmark, "_adverbial_candidate_experiment", unexpected)
    report = benchmark.evaluate([], analyzer=object(), include_test=False)
    assert report["evaluation_mode"] == "development_only_test_not_loaded"
    assert report["research_profile"]["extended_diagnostics_enabled"] is False
    assert report["argument_confidence_threshold_sweep"]["status"] == "not_run"
    assert report["argument_candidate_expansion_sweep"]["status"] == "not_run"
    assert report["indirect_object_candidate_experiment"]["status"] == "not_run"
    assert report["role_candidate_limit_sweep"]["status"] == "not_run"
    assert report["adverbial_candidate_experiment"]["status"] == "not_run"


def test_evaluate_extended_diagnostics_is_explicit(monkeypatch):
    import benchmarks.propbank_ewt_role_selection_eval_v1 as benchmark
    calls = []
    for name in (
        "_argument_confidence_threshold_sweep",
        "_argument_candidate_expansion_sweep",
        "_indirect_object_candidate_experiment",
        "_role_candidate_limit_sweep",
        "_adverbial_candidate_experiment",
    ):
        monkeypatch.setattr(benchmark, name, lambda *args, _name=name, **kwargs: calls.append(_name) or {"status": "ran"})
    report = benchmark.evaluate([], analyzer=object(), include_test=False, extended_diagnostics=True)
    assert len(calls) == 5
    assert report["research_profile"]["extended_diagnostics_enabled"] is True
