from types import SimpleNamespace

import pytest

from wise_n.grammar_chart_parser_v1 import (
    GrammarChartParser,
    evaluate_projected_spans,
    category,
    phrase_category,
    projected_gold_spans,
)


def _sentence(document, tokens, pos, heads, relations, split="train"):
    return SimpleNamespace(
        document_id=document,
        sentence_id=document + ":1",
        tokens=tuple(tokens),
        pos=tuple(pos),
        heads=tuple(heads),
        dependency_relations=tuple(relations),
        split=split,
    )


def _training():
    return [
        _sentence("train-a", ["The", "pilot", "waved", "."],
                  ["DT", "NN", "VBD", "."], [1, 2, -1, 2],
                  ["det", "nsubj", "root", "punct"]),
        _sentence("train-b", ["A", "driver", "waited", "."],
                  ["DT", "NN", "VBD", "."], [1, 2, -1, 2],
                  ["det", "nsubj", "root", "punct"]),
    ]


def test_induces_binary_and_unary_grammar_and_parses_full_sentence():
    parser = GrammarChartParser(top_k=8).fit(_training())
    forest = parser.parse(["The", "pilot", "waved", "."])

    assert parser.rules
    assert forest.complete
    assert forest.roots
    assert (0, 2, "NP") in forest.best_spans()
    assert (0, 4, "S") in forest.best_spans()


def test_chart_keeps_competing_pos_and_parse_alternatives():
    parser = GrammarChartParser(top_k=8).fit(_training())
    forest = parser.parse(
        ["pilot"],
        pos_candidates=[[("NOUN", 0.55), ("VERB", 0.45)]],
    )

    tags = {item.symbol for item in forest.alternatives
            if item.start == 0 and item.end == 1}
    assert {"NOUN", "VERB"} <= tags


def test_parser_rejects_validation_or_test_documents_during_training():
    with pytest.raises(ValueError, match="non-training"):
        GrammarChartParser().fit([
            _sentence("heldout", ["pilot"], ["NN"], [-1], ["root"], split="test")
        ])


def test_projected_gold_spans_require_contiguous_dependency_subtrees():
    sentence = _sentence(
        "gold", ["The", "pilot", "waved", "."],
        ["DT", "NN", "VBD", "."], [1, 2, -1, 2],
        ["det", "nsubj", "root", "punct"],
    )
    assert (0, 2, "NP") in projected_gold_spans(sentence)
    assert (0, 4, "S") in projected_gold_spans(sentence)


def test_heldout_evaluation_reports_best_parse_and_forest_oracle_separately():
    parser = GrammarChartParser(top_k=8).fit(_training())
    heldout = [
        _sentence("test-doc", ["A", "driver", "waited", "."],
                  ["DT", "NN", "VBD", "."], [1, 2, -1, 2],
                  ["det", "nsubj", "root", "punct"], split="test")
    ]
    result = evaluate_projected_spans(parser, heldout)

    assert result.sentences == 1
    assert result.gold_spans > 0
    assert 0.0 <= result.precision <= 1.0
    assert 0.0 <= result.recall <= 1.0
    assert 0.0 <= result.oracle_span_recall <= 1.0


def test_sentence_length_limit_is_explicit():
    parser = GrammarChartParser(max_tokens=2).fit(_training())
    with pytest.raises(ValueError, match="token limit"):
        parser.parse(["The", "pilot", "waved"])



def test_duplicate_lexical_alternatives_are_packed_once():
    parser = GrammarChartParser().fit(_training())
    forest = parser.parse(
        ["pilot"],
        pos_candidates=[[("NOUN", 0.5), ("NOUN", 0.5)]],
    )
    lexical = [item for item in forest.alternatives
               if item.start == 0 and item.end == 1 and item.rule_id == "LEX"]
    assert len(lexical) == 1
    assert len({item.alternative_id for item in forest.alternatives}) == len(forest.alternatives)


def test_global_packed_node_budget_stops_chart_expansion():
    parser = GrammarChartParser(top_k=8, max_chart_items=5).fit(_training())
    forest = parser.parse(["The", "pilot", "waved", "."])

    assert forest.truncated
    assert forest.budget_exhausted
    assert len(forest.alternatives) <= 5
    identifiers = {item.alternative_id for item in forest.alternatives}
    assert len(identifiers) == len(forest.alternatives)
    for item in forest.alternatives:
        assert item.left_id is None or item.left_id in identifiers
        assert item.right_id is None or item.right_id in identifiers


def test_invalid_global_chart_budget_is_rejected():
    with pytest.raises(ValueError, match="chart bounds"):
        GrammarChartParser(max_chart_items=0)



def test_evaluation_counts_sentences_with_packed_forest_truncation():
    parser = GrammarChartParser(top_k=8, max_chart_items=5).fit(_training())
    heldout = [
        _sentence("bounded-test", ["The", "pilot", "waved", "."],
                  ["DT", "NN", "VBD", "."], [1, 2, -1, 2],
                  ["det", "nsubj", "root", "punct"], split="test")
    ]
    result = evaluate_projected_spans(parser, heldout)
    assert result.truncated_sentences == 1



def test_parser_ranking_weights_are_explicit_and_reported():
    parser = GrammarChartParser(
        lexical_weight=0.75, grammar_weight=1.25
    ).fit(_training())
    summary = parser.summary()
    assert summary["lexical_weight"] == 0.75
    assert summary["grammar_weight"] == 1.25


def test_parser_rejects_invalid_ranking_weights():
    with pytest.raises(ValueError, match="ranking weights"):
        GrammarChartParser(lexical_weight=-0.1)
    with pytest.raises(ValueError, match="ranking weights"):
        GrammarChartParser(lexical_weight=0.0, grammar_weight=0.0)


def test_evaluation_reports_missed_and_extra_span_categories():
    parser = GrammarChartParser().fit(_training())
    heldout = [
        _sentence("diagnostic-doc", ["The", "pilot", "waved", "."],
                  ["DT", "NN", "VBD", "."], [1, 2, -1, 2],
                  ["det", "nsubj", "root", "punct"], split="validation")
    ]
    result = evaluate_projected_spans(parser, heldout)
    assert sum(count for _, count in result.best_missed_by_label) >= 0
    assert sum(count for _, count in result.forest_missed_by_label) >= 0
    assert sum(count for _, count in result.best_extra_by_label) >= 0



def test_top_k_pruning_is_distinguished_from_global_budget_exhaustion():
    training = _training() + [
        _sentence("train-noun-flat", ["pilot", "arrived"],
                  ["NN", "VBD"], [1, -1], ["nsubj", "root"]),
        _sentence("train-proper", ["pilot", "arrived"],
                  ["NNP", "VBD"], [1, -1], ["nsubj", "root"])
    ]
    parser = GrammarChartParser(top_k=1, max_chart_items=10_000).fit(training)
    forest = parser.parse(
        ["pilot"],
        pos_candidates=[[("NOUN", 0.6), ("PROPN", 0.4)]],
    )
    assert forest.top_k_pruned
    assert not forest.budget_exhausted
    assert forest.truncated


def test_evaluation_counts_top_k_pruning_and_budget_exhaustion_separately():
    training = _training() + [
        _sentence("train-noun-flat", ["pilot", "arrived"],
                  ["NN", "VBD"], [1, -1], ["nsubj", "root"]),
        _sentence("train-proper", ["pilot", "arrived"],
                  ["NNP", "VBD"], [1, -1], ["nsubj", "root"])
    ]
    parser = GrammarChartParser(top_k=1, max_chart_items=10_000).fit(training)
    heldout = [
        _sentence("prune-count", ["pilot"], ["NN"], [-1], ["root"],
                  split="validation")
    ]
    result = evaluate_projected_spans(parser, heldout)
    assert result.top_k_pruned_sentences == 1
    assert result.budget_exhausted_sentences == 0



def test_chart_preserves_clause_functions_and_lexical_head_indices():
    training = [
        _sentence(
            "control-train",
            ["The", "pilot", "planned", "to", "land", "."],
            ["DT", "NN", "VBD", "TO", "VB", "."],
            [1, 2, -1, 4, 2, 2],
            ["det", "nsubj", "root", "mark", "xcomp", "punct"],
        ),
    ]
    parser = GrammarChartParser(top_k=32, max_chart_items=20_000).fit(training)

    assert any(rule.lhs == "S|xcomp" for rule in parser.rules)
    assert any(
        "S|xcomp" in rule.rhs for rule in parser.rules
    )
    forest = parser.parse(training[0].tokens)
    assert forest.complete

    xcomp_nodes = [
        item for item in forest.alternatives
        if item.symbol == "S|xcomp" and item.head_index == 4
    ]
    assert xcomp_nodes

    parent_edges = [
        (parent, child)
        for parent in forest.alternatives
        for child in (parent.left, parent.right)
        if child is not None and child.symbol == "S|xcomp"
    ]
    assert parent_edges
    assert all(parent.head_index == 2 for parent, _child in parent_edges)
    assert all(child.head_index == 4 for _parent, child in parent_edges)


def test_chart_retains_relative_clause_and_adverbial_function_labels():
    sentence = _sentence(
        "relative-advcl-train",
        ["The", "pilot", "who", "arrived", "because", "Ben", "called", "waved", "."],
        ["DT", "NN", "WP", "VBD", "IN", "NNP", "VBD", "VBD", "."],
        [1, 7, 3, 1, 6, 6, 3, -1, 7],
        ["det", "nsubj", "nsubj", "acl:relcl", "mark", "nsubj",
         "advcl", "root", "punct"],
    )
    parser = GrammarChartParser(top_k=32, max_chart_items=30_000).fit([sentence])

    assert any(rule.lhs == "S|acl:relcl" for rule in parser.rules)
    assert any(rule.lhs == "S|advcl" for rule in parser.rules)
    forest = parser.parse(sentence.tokens)
    assert forest.complete
    assert any(item.symbol == "S|acl:relcl" for item in forest.alternatives)
    assert any(item.symbol == "S|advcl" for item in forest.alternatives)
    # Public phrase-span evaluation strips function suffixes but the packed
    # forest itself retains them for grammar-driven semantic composition.
    assert any(label == "S" for _start, _end, label in forest.spans())



def test_start_symbol_is_learned_from_single_root_training_sentences():
    fragment = _sentence(
        "train-fragment", ["Silence"], ["NN"], [-1], ["root"]
    )
    parser = GrammarChartParser().fit(_training() + [fragment])

    assert parser.start_counts["S"] == 2
    assert parser.start_counts["FRAG_NP"] == 1
    assert parser.start_by_symbol["S"].probability == pytest.approx(2 / 3)
    assert parser.start_by_symbol["FRAG_NP"].probability == pytest.approx(1 / 3)
    assert parser.parse(["Silence"]).complete
    assert (0, 1, "FRAG_NP") in parser.parse(["Silence"]).best_spans()


def test_unseen_sentence_root_category_cannot_bypass_start_symbol():
    parser = GrammarChartParser().fit(_training())

    # "pilot" can form a subject NP, but the training grammar only licenses
    # verbal S roots. A full-span NP is not automatically a sentence parse.
    forest = parser.parse(["pilot"])
    assert not forest.complete
    assert not forest.roots


def test_phrase_categories_are_typed_instead_of_collapsed_to_frag():
    assert phrase_category("DET", "det") == "DP|det"
    assert phrase_category("NUM", "nummod") == "NUMP|nummod"
    assert phrase_category("CCONJ", "cc") == "CONJP|cc"
    assert phrase_category("PUNCT", "punct") == "PUNCTP|punct"
    assert phrase_category("X", "dep") == "XP|dep"
    assert category("NOUN", "root", True) == "FRAG_NP"
    assert category("VERB", "root", True) == "S"


def test_research_defaults_do_not_apply_deployment_search_caps():
    parser = GrammarChartParser()
    summary = parser.summary()
    assert parser.top_k is None
    assert parser.max_chart_items is None
    assert parser.max_tokens is None
    assert summary["max_tokens"] is None
    assert summary["research_search_unbounded"] is True

def test_binary_score_bound_skips_candidates_dominated_by_top_k():
    training = _training() + [
        _sentence("train-proper-variant", ["The", "pilot", "waved", "."],
                  ["DT", "NNP", "VBD", "."], [1, 2, -1, 2],
                  ["det", "nsubj", "root", "punct"])
    ]
    parser = GrammarChartParser(
        top_k=1, max_chart_items=10_000
    ).fit(training)
    forest = parser.parse(["The", "pilot", "waved", "."])
    diagnostics = parser.summary()["search_diagnostics"]

    assert forest.complete
    assert diagnostics.get("binary.score_bound_skipped", 0) > 0


def test_search_diagnostics_attribute_budget_and_top_k_by_phase():
    budgeted = GrammarChartParser(
        top_k=8, max_chart_items=5
    ).fit(_training())
    budgeted.parse(["The", "pilot", "waved", "."])
    budget = budgeted.summary()["search_diagnostics"]

    assert budget["sentences"] == 1
    assert budget["budget_exhausted_sentences"] == 1
    assert sum(
        value for key, value in budget.items()
        if key.endswith(".budget_blocked")
    ) >= 1
    assert budget.get("lexical.unique_candidates", 0) > 0

    pruned = GrammarChartParser(
        top_k=1, max_chart_items=10_000
    ).fit(_training() + [
        _sentence("train-noun-flat", ["pilot", "arrived"],
                  ["NN", "VBD"], [1, -1], ["nsubj", "root"]),
        _sentence("train-proper", ["pilot", "arrived"],
                  ["NNP", "VBD"], [1, -1], ["nsubj", "root"])
    ])
    pruned.parse(
        ["pilot"],
        pos_candidates=[[("NOUN", 0.6), ("PROPN", 0.4)]],
    )
    top_k = pruned.summary()["search_diagnostics"]

    assert top_k["top_k_pruned_sentences"] == 1
    phase_pruned = sum(
        value for key, value in top_k.items()
        if key.endswith(".top_k_pruned")
    )
    phase_rejected = sum(
        value for key, value in top_k.items()
        if key.endswith(".top_k_rejected")
    )
    phase_replaced = sum(
        value for key, value in top_k.items()
        if key.endswith(".top_k_replaced")
    )
    assert phase_pruned >= 1
    assert phase_rejected + phase_replaced == phase_pruned

