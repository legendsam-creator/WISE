from types import SimpleNamespace

import pytest

from benchmarks.diagnose_grammar_composition_masc_v1 import (
    FAMILY_RELATIONS,
    _build_parser,
    _canonical_masc_relation,
    _best_returned_root_forest,
    _error_profile,
    _parse_quality_status,
    _select_error_examples,
    evaluate_validation,
)
from wise_n.grammar_chart_parser_v1 import Alternative, PackedForest


class FakeParser:
    def __init__(self, forest):
        self.forest = forest

    def parse(self, tokens):
        assert tuple(tokens) == self.forest.tokens
        return self.forest

    def summary(self):
        return {"schema": "fake-parser-for-unit-test"}


def _alternative(identifier, symbol, start, end, head, left=None, right=None):
    return Alternative(
        alternative_id=identifier,
        symbol=symbol,
        start=start,
        end=end,
        score=0.0,
        rule_id=f"rule-{identifier}",
        left_id=left.alternative_id if left else None,
        right_id=right.alternative_id if right else None,
        left=left,
        right=right,
        head_index=head,
    )


def _validation_sentence():
    tokens = ("Researchers", "said", "leave")
    ccomp = _alternative("ccomp", "S|ccomp", 2, 3, 2)
    xcomp = _alternative("xcomp", "S|xcomp", 0, 1, 0)
    root = _alternative("root", "S", 0, 3, 1, ccomp, xcomp)
    forest = PackedForest(
        schema="WISE.GrammarChartParser.v1",
        tokens=tokens,
        alternatives=(root, ccomp, xcomp),
        roots=("root",),
        complete=True,
        truncated=False,
    )
    sentence = SimpleNamespace(
        document_id="validation-doc",
        sentence_id="validation-doc:1",
        tokens=tokens,
        pos=("NOUN", "VERB", "VERB"),
        heads=(1, -1, 1),
        dependency_relations=("advcl", "root", "CCOMP"),
        split="validation",
    )
    return sentence, forest


def test_best_returned_root_forest_keeps_only_top_ranked_root():
    sentence, forest = _validation_sentence()
    augmented = PackedForest(
        schema=forest.schema,
        tokens=forest.tokens,
        alternatives=forest.alternatives,
        roots=("root", "alternative-root"),
        complete=True,
        truncated=False,
    )
    best = _best_returned_root_forest(augmented)
    assert best.roots == ("root",)
    assert _best_returned_root_forest(PackedForest(
        schema=forest.schema, tokens=forest.tokens, alternatives=forest.alternatives,
        roots=(), complete=False, truncated=False,
    )) is None


def test_parse_quality_status_distinguishes_rootless_and_complete_parses():
    base = {
        "budget_exhausted": False,
        "top_k_pruned": False,
        "truncated": False,
        "complete": True,
    }
    assert _parse_quality_status(base) == "complete_root_untruncated"
    assert _parse_quality_status({**base, "complete": False}) == "no_complete_root_untruncated"
    assert _parse_quality_status({**base, "truncated": True}) == "truncated_other"
    assert _parse_quality_status({**base, "top_k_pruned": True}) == "top_k_pruned"
    assert _parse_quality_status({**base, "budget_exhausted": True}) == "budget_exhausted"


def test_error_sample_selection_prioritizes_untruncated_examples():
    edges = {
        ("truncated", 0, 1, "conj"),
        ("clean", 0, 1, "conj"),
    }
    metadata = {
        "truncated": {
            "document_id": "d", "heads": (-1, 0), "relations": ("root", "coord"),
            "pos": ("verb", "verb"), "complete": False, "truncated": True,
            "top_k_pruned": True, "budget_exhausted": True,
        },
        "clean": {
            "document_id": "d", "heads": (-1, 0), "relations": ("root", "coord"),
            "pos": ("verb", "verb"), "complete": True, "truncated": False,
            "top_k_pruned": False, "budget_exhausted": False,
        },
    }
    examples = _select_error_examples(edges, metadata, 1)
    assert examples[0]["sentence_id"] == "clean"


def test_error_profiles_compare_coordinations_after_canonicalization():
    metadata = {
        "s": {
            "heads": (-1, 0),
            "relations": ("root", "coord"),
            "pos": ("verb", "verb"),
            "complete": True,
            "truncated": False,
            "top_k_pruned": False,
            "budget_exhausted": False,
        }
    }
    profile = _error_profile({("s", 0, 1, "conj")}, metadata)
    assert profile["same_gold_head_wrong_relation"] == 0
    assert profile["same_gold_relation_wrong_head"] == 0
    assert profile["gold_dependent_relation_counts"] == {"coord": 1}


def test_masc_conll_coordination_labels_are_not_conflated():
    assert _canonical_masc_relation("COORD") == "conj"
    assert _canonical_masc_relation("CONJ") is None


def test_diagnostic_parser_bounds_are_explicit_and_reported():
    parser = _build_parser(top_k=32, max_chart_items=30_000)
    summary = parser.summary()
    assert summary["top_k"] == 32
    assert summary["max_chart_items"] == 30_000
    assert summary["research_search_unbounded"] is False


def test_validation_metrics_report_construction_precision_recall_and_f1():
    sentence, forest = _validation_sentence()
    report = evaluate_validation(
        FakeParser(forest),
        [sentence],
        training_documents={"train-doc"},
        max_errors_per_family=10,
    )

    embedded = report["per_construction"]["embedded_predicates"]
    assert embedded["predicted"] == 2
    assert embedded["gold"] == 1
    assert embedded["correct"] == 1
    assert embedded["false_positives"] == 1
    assert embedded["missed"] == 0
    assert embedded["precision"] == pytest.approx(0.5)
    assert embedded["recall"] == pytest.approx(1.0)
    assert embedded["f1"] == pytest.approx(2 / 3)

    adverbial = report["per_construction"]["adverbial_attachment"]
    assert adverbial["predicted"] == 0
    assert adverbial["gold"] == 1
    assert adverbial["missed"] == 1
    assert adverbial["recall"] == 0.0
    assert adverbial["missed_attachment_examples"][0]["relation"] == "advcl"

    # Relation diagnostics must expose the errors directly, not require
    # reconstructing them from the broader construction-family sample.
    xcomp = report["per_relation"]["xcomp"]
    assert xcomp["false_positives"] == 1
    assert xcomp["best_returned_root"]["predicted"] == 1
    assert xcomp["false_positive_examples"][0]["relation"] == "xcomp"
    ccomp = report["per_relation"]["ccomp"]
    assert ccomp["correct"] == 1
    assert report["gold_relation_counts_validation"]["ccomp"] == 1
    assert "ccomp" not in report["target_relations_without_gold_support"]
    assert report["gold_relation_label_normalization"]["method"] == "casefold_only_before_source_scheme_mapping"
    advcl = report["per_relation"]["advcl"]
    assert advcl["missed"] == 1
    assert advcl["missed_attachment_examples"][0]["relation"] == "advcl"


def test_validation_error_examples_contain_ids_and_indices_not_source_text():
    sentence, forest = _validation_sentence()
    report = evaluate_validation(
        FakeParser(forest),
        [sentence],
        training_documents={"train-doc"},
    )
    example = report["per_construction"]["embedded_predicates"][
        "false_positive_examples"
    ][0]
    assert example["sentence_id"] == "validation-doc:1"
    assert example["governor_token_index"] == 1
    assert example["dependent_token_index"] == 0
    assert example["gold_dependent_head_index"] == 1
    assert example["gold_dependent_relation"] == "advcl"
    assert example["governor_pos"] == "verb"
    assert example["dependent_pos"] == "noun"
    assert example["token_distance"] == 1
    assert example["parse_status"]["complete"] is True
    assert report["per_relation"]["xcomp"]["metrics_by_parse_status"][
        "complete_root_untruncated"
    ]["predicted"] == 1
    fp_profile = report["per_relation"]["xcomp"]["false_positive_profile"]
    assert fp_profile["same_gold_head_wrong_relation"] == 1
    assert "Researchers" not in repr(report)
    assert report["raw_text_or_token_surfaces_in_report"] is False
    assert report["test_split_parsed_for_partitioning"] is True
    assert report["test_split_used_for_fitting"] is False
    assert report["test_split_scored"] is False
    assert report["test_split_used_for_selection"] is False


def test_validation_evaluator_rejects_train_test_or_other_split_rows():
    sentence, forest = _validation_sentence()
    sentence.split = "test"
    with pytest.raises(ValueError, match="only MASC validation"):
        evaluate_validation(
            FakeParser(forest),
            [sentence],
            training_documents={"train-doc"},
        )


def test_validation_evaluator_rejects_document_overlap():
    sentence, forest = _validation_sentence()
    with pytest.raises(ValueError, match="document overlap"):
        evaluate_validation(
            FakeParser(forest),
            [sentence],
            training_documents={"validation-doc"},
        )


def test_construction_families_are_explicit():
    assert FAMILY_RELATIONS["embedded_predicates"] == {"ccomp", "xcomp", "csubj"}
    assert "acl:relcl" in FAMILY_RELATIONS["relative_clauses"]
    assert {"advcl", "advmod", "obl"} <= FAMILY_RELATIONS["adverbial_attachment"]
    assert {"conj", "parataxis"} <= FAMILY_RELATIONS["coordination"]

def test_rootless_partial_chart_hypotheses_are_separate_from_parse_metrics():
    sentence, forest = _validation_sentence()
    rootless = PackedForest(
        schema=forest.schema,
        tokens=forest.tokens,
        alternatives=forest.alternatives,
        roots=(),
        complete=False,
        truncated=True,
        budget_exhausted=True,
    )
    report = evaluate_validation(
        FakeParser(rootless),
        [sentence],
        training_documents={"train-doc"},
        max_errors_per_family=10,
    )

    # The xcomp hypothesis is visible, but it is not scored as a coherent parse.
    assert report["per_relation"]["xcomp"]["predicted"] == 0
    assert report["per_relation"]["xcomp"]["false_positives"] == 0
    assert report["partial_chart_diagnostics"]["candidate_counts_by_relation"]["xcomp"] == 1
    assert report["partial_chart_diagnostics"]["total_candidates"] >= 1
