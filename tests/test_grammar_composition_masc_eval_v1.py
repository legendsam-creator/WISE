from types import SimpleNamespace

import pytest

from benchmarks.diagnose_grammar_composition_masc_v1 import (
    FAMILY_RELATIONS,
    _source_relation_audit,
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
        dependency_relations=("advcl", "root", "ccomp"),
        split="validation",
    )
    return sentence, forest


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


def test_root_errors_report_whether_selected_head_matches_gold_root():
    sentence = _validation_sentence()[0]
    noun = _alternative("wrong-head-noun", "NOUN", 0, 1, 0)
    fragment = _alternative("wrong-root-fragment", "FRAG_NP", 0, 3, 0, noun)
    start = _alternative("wrong-start", "START", 0, 3, 0, fragment)
    forest = PackedForest(
        schema="WISE.GrammarChartParser.v1",
        tokens=sentence.tokens,
        alternatives=(start, fragment, noun),
        roots=("wrong-start",),
        complete=True,
        truncated=False,
    )
    report = evaluate_validation(
        FakeParser(forest),
        [sentence],
        training_documents={"train-doc"},
        include_constructions=False,
    )
    root = report["root_and_span_diagnostics"]["validation_root_category"]
    example = root["misclassified_examples"][0]

    assert example["predicted_root_category"] == "FRAG_NP"
    assert example["predicted_root_head_index"] == 0
    assert example["predicted_head_matches_gold"] is False
    assert example["gold_category_available_at_gold_head"] is False
    assert root["predicted_root_head_alignment"] == {
        "predicted_head_differs_from_gold": 1
    }


def test_root_subtype_confusion_uses_typed_root_symbols():
    sentence = _validation_sentence()[0]
    child = Alternative(
        alternative_id="typed-root-child",
        symbol="S|ROOT_VERB",
        start=0,
        end=3,
        score=0.0,
        rule_id="typed-root-child-rule",
        pos_tag="VERB",
        head_index=1,
    )
    root = Alternative(
        alternative_id="typed-start-root",
        symbol="START",
        start=0,
        end=3,
        score=0.0,
        rule_id="typed-start-rule",
        left_id=child.alternative_id,
        left=child,
        pos_tag="VERB",
        head_index=1,
    )
    forest = PackedForest(
        schema="WISE.GrammarChartParser.v1",
        tokens=sentence.tokens,
        alternatives=(root, child),
        roots=(root.alternative_id,),
        complete=True,
        truncated=False,
    )
    report = evaluate_validation(
        FakeParser(forest),
        [sentence],
        training_documents={"train-doc"},
        include_constructions=False,
    )
    diagnostic = report["root_and_span_diagnostics"]["validation_root_category"]

    assert diagnostic["top_root_subtype_correct"] == 1
    assert diagnostic["root_subtype_candidate_hits"] == 1
    assert diagnostic["root_subtype_confusion"] == {
        "S|ROOT_VERB": {"S|ROOT_VERB": 1}
    }


def test_root_candidate_diagnostics_rank_gold_head_and_exact_subtype():
    sentence = _validation_sentence()[0]
    gold_child = Alternative(
        alternative_id="gold-root-child",
        symbol="S|ROOT_VERB",
        start=0,
        end=3,
        score=-1.0,
        rule_id="gold-root-child-rule",
        pos_tag="VERB",
        head_index=1,
    )
    winning_child = Alternative(
        alternative_id="winning-root-child",
        symbol="FRAG_PP|ROOT_ADP",
        start=0,
        end=3,
        score=0.0,
        rule_id="winning-root-child-rule",
        pos_tag="ADP",
        head_index=0,
    )
    gold_start = Alternative(
        alternative_id="gold-start",
        symbol="START",
        start=0,
        end=3,
        score=-1.0,
        rule_id="gold-start-rule",
        left_id=gold_child.alternative_id,
        left=gold_child,
        pos_tag="VERB",
        head_index=1,
    )
    winning_start = Alternative(
        alternative_id="winning-start",
        symbol="START",
        start=0,
        end=3,
        score=0.0,
        rule_id="winning-start-rule",
        left_id=winning_child.alternative_id,
        left=winning_child,
        pos_tag="ADP",
        head_index=0,
    )
    forest = PackedForest(
        schema="WISE.GrammarChartParser.v1",
        tokens=sentence.tokens,
        alternatives=(
            winning_start, winning_child, gold_start, gold_child,
        ),
        roots=("winning-start", "gold-start"),
        complete=True,
        truncated=False,
    )
    report = evaluate_validation(
        FakeParser(forest),
        [sentence],
        training_documents={"train-doc"},
        include_constructions=False,
    )
    root = report["root_and_span_diagnostics"]["validation_root_category"]
    error = root["root_subtype_error_examples"][0]

    assert root["root_subtype_candidate_rank_counts"] == {"2": 1}
    assert root["gold_head_candidate_rank_counts"] == {"2": 1}
    assert root["gold_exact_root_candidate_hits"] == 1
    assert root["gold_exact_root_candidate_rank_counts"] == {"2": 1}
    assert root["mean_top_minus_gold_exact_root_score_gap"] == pytest.approx(1.0)
    assert error["gold_exact_root_rank"] == 2
    assert error["gold_exact_root_score_gap"] == pytest.approx(1.0)
    assert error["root_candidates_with_gold_head"][0]["rank"] == 2


def test_root_category_only_mode_skips_unrelated_attachment_scoring():
    sentence, forest = _validation_sentence()
    report = evaluate_validation(
        FakeParser(forest),
        [sentence],
        training_documents={"train-doc"},
        include_constructions=False,
    )

    assert report["construction_metrics_included"] is False
    assert report["per_construction"] == {}
    assert report["per_relation"] == {}
    assert report["overall"] is None
    assert report["root_and_span_diagnostics"]["validation_root_category"]["gold_unique_root_sentences"] == 1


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
    assert "Researchers" not in repr(report)
    assert report["raw_text_or_token_surfaces_in_report"] is False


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
    assert FAMILY_RELATIONS["adnominal_clauses"] == {"acl"}
    assert {"advcl", "advmod", "obl"} <= FAMILY_RELATIONS["adverbial_attachment"]
    assert {"conj", "parataxis"} <= FAMILY_RELATIONS["coordination"]


def test_conll2008_relation_scheme_disables_ud_construction_scores():
    sentence, forest = _validation_sentence()
    sentence.dependency_relations = ("SBJ", "ROOT", "OBJ")
    audit = _source_relation_audit([sentence])
    assert audit["scheme"] == "conll2008_legacy"
    assert audit["construction_metrics_comparable"] is False
    assert {"SBJ", "ROOT", "OBJ"} <= set(audit["known_conll2008_labels_observed"])
    report = evaluate_validation(
        FakeParser(forest), [sentence], training_documents={"train-doc"},
    )
    assert report["annotation_relation_audit"]["scheme"] == "conll2008_legacy"
    assert report["per_construction"]["embedded_predicates"]["metrics_valid"] is False
    assert report["per_construction"]["embedded_predicates"]["precision"] is None
    assert report["per_construction"]["relative_clauses"]["f1"] is None
    assert report["overall"]["f1"] is None
