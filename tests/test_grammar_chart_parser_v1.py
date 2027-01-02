from types import SimpleNamespace

import pytest

from wise_n.grammar_chart_parser_v1 import (
    GrammarChartParser,
    POS,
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


def test_viterbi_best_parse_matches_exhaustive_chart_best_parse():
    parser = GrammarChartParser().fit(_training())
    words = ["The", "pilot", "waved", "."]
    exhaustive = parser.parse(words)
    viterbi = parser.parse_viterbi(words)

    assert exhaustive.complete
    assert viterbi.complete
    assert viterbi.best_spans() == exhaustive.best_spans()
    exhaustive_by_id = {
        item.alternative_id: item for item in exhaustive.alternatives
    }
    viterbi_by_id = {item.alternative_id: item for item in viterbi.alternatives}
    assert exhaustive.roots and viterbi.roots
    assert exhaustive_by_id[exhaustive.roots[0]].score == pytest.approx(
        viterbi_by_id[viterbi.roots[0]].score
    )
    assert not viterbi.truncated
    for left_symbol, right_symbol in parser.binary:
        assert left_symbol in parser.binary_by_right[right_symbol]


def test_viterbi_retains_each_licensed_root_category_candidate():
    rows = [
        _sentence("verb-root", ["arrived"], ["VERB"], [-1], ["root"]),
        _sentence("noun-fragment", ["silence"], ["NOUN"], [-1], ["root"]),
    ]
    parser = GrammarChartParser().fit(rows)
    forest = parser.parse_viterbi(["silence"])

    assert forest.complete
    root_items = [
        item for item in forest.alternatives if item.symbol == "START"
    ]
    assert {item.left.symbol for item in root_items if item.left} == {
        "FRAG_NP|ROOT_NOUN"
    }



def test_root_productions_are_induced_separately_for_each_head_pos():
    training = [
        _sentence(
            "verb-root",
            ["Researchers", "arrived"],
            ["NOUN", "VERB"],
            [1, -1],
            ["nsubj", "root"],
        ),
        _sentence(
            "aux-root",
            ["Researchers", "are"],
            ["NOUN", "AUX"],
            [1, -1],
            ["nsubj", "root"],
        ),
        _sentence(
            "noun-fragment",
            ["Silence"],
            ["NOUN"],
            [-1],
            ["root"],
        ),
    ]
    parser = GrammarChartParser().fit(training)

    assert parser.start_counts["S|ROOT_VERB"] == 1
    assert parser.start_counts["S|ROOT_AUX"] == 1
    assert parser.start_counts["FRAG_NP|ROOT_NOUN"] == 1
    assert {rule.lhs for rule in parser.rules if rule.lhs.startswith("S|ROOT_")} == {
        "S|ROOT_VERB", "S|ROOT_AUX"
    }
    assert parser.start_by_symbol["S|ROOT_VERB"].probability == pytest.approx(1 / 3)
    assert parser.start_by_symbol["S|ROOT_AUX"].probability == pytest.approx(1 / 3)
    assert parser.start_by_symbol["FRAG_NP|ROOT_NOUN"].probability == pytest.approx(1 / 3)


def test_root_category_base_labels_preserve_the_coarse_phrase_category():
    assert category("VERB", "root", True) == "S|ROOT_VERB"
    assert category("AUX", "root", True) == "S|ROOT_AUX"
    assert category("NOUN", "root", True) == "FRAG_NP|ROOT_NOUN"
    assert category("ADP", "root", True) == "FRAG_PP|ROOT_ADP"


def test_viterbi_keeps_competing_head_pos_states_for_the_same_span_and_category():
    training = [
        _sentence("verb-root", ["arrived"], ["VB"], [-1], ["root"]),
        _sentence("aux-root", ["is"], ["MD"], [-1], ["root"]),
    ]
    parser = GrammarChartParser().fit(training)
    forest = parser.parse_viterbi(
        ["ambiguous"],
        pos_candidates=[[("VERB", 0.5), ("AUX", 0.5)]],
    )

    roots = [item for item in forest.alternatives if item.symbol == "START"]
    assert len(roots) == 2
    assert {item.left.pos_tag for item in roots if item.left is not None} == {"VERB", "AUX"}
    assert {item.left.symbol for item in roots if item.left is not None} == {
        "S|ROOT_VERB", "S|ROOT_AUX"
    }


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

    assert parser.start_counts["S|ROOT_VERB"] == 2
    assert parser.start_counts["FRAG_NP|ROOT_NOUN"] == 1
    assert parser.start_by_symbol["S|ROOT_VERB"].probability == pytest.approx(2 / 3)
    assert parser.start_by_symbol["FRAG_NP|ROOT_NOUN"].probability == pytest.approx(1 / 3)
    assert parser.parse(["Silence"]).complete
    assert (0, 1, "FRAG_NP") in parser.parse(["Silence"]).best_spans()


def test_unseen_sentence_root_category_cannot_bypass_start_symbol():
    parser = GrammarChartParser().fit(_training())

    # "pilot" can form a subject NP, but the training grammar only licenses
    # verbal S roots. A full-span NP is not automatically a sentence parse.
    forest = parser.parse(["pilot"])
    assert not forest.complete
    assert not forest.roots


def test_root_reachability_prunes_only_grammar_islands_outside_start_derivations():
    training = _training() + [
        _sentence(
            "multi-root-island",
            ["signal", "!"],
            ["NN", "."],
            [-1, -1],
            ["root", "root"],
        )
    ]
    parser = GrammarChartParser().fit(training)
    summary = parser.summary()

    assert "S|ROOT_VERB" in parser.reachable_symbols
    assert not any(
        symbol.startswith("FRAG_PUNCTP|ROOT_")
        for symbol in parser.reachable_symbols
    )
    assert summary["root_unreachable_rule_count"] > 0
    assert summary["root_reachable_rule_count"] == len(parser.reachable_rule_ids)

    # A POS class used in a reachable sentence rule still remains available,
    # while the orphan fragment root cannot be built as a complete parse.
    assert parser.parse(["The", "pilot", "waved", "."]).complete
    island = parser.parse(["!"])
    assert not island.complete
    assert all(
        not item.symbol.startswith("FRAG_PUNCTP|ROOT_")
        for item in island.alternatives
    )


def test_phrase_categories_are_typed_instead_of_collapsed_to_frag():
    assert phrase_category("DET", "det") == "DP|det"
    assert phrase_category("NUM", "nummod") == "NUMP|nummod"
    assert phrase_category("CCONJ", "cc") == "CONJP|cc"
    assert phrase_category("PUNCT", "punct") == "PUNCTP|punct"
    assert phrase_category("X", "dep") == "XP|dep"
    assert category("NOUN", "root", True) == "FRAG_NP|ROOT_NOUN"
    assert category("PROPN", "root", True) == "FRAG_NP|ROOT_PROPN"
    assert category("VERB", "root", True) == "S|ROOT_VERB"
    assert category("AUX", "root", True) == "S|ROOT_AUX"



def test_research_pos_ambiguity_is_not_truncated_before_chart_search():
    rows = [
        _sentence(
            f"train-pos-{tag.lower()}",
            ["blend"],
            [tag],
            [-1],
            ["root"],
        )
        for tag in sorted(POS)
    ]
    parser = GrammarChartParser().fit(rows)
    token = SimpleNamespace(
        index=0,
        surface="blend",
        upos="X",
        pos_confidence=0.0,
    )
    forest = parser.parse_transfer(SimpleNamespace(tokens=(token,)))
    lexical_tags = {
        item.symbol for item in forest.alternatives
        if item.start == 0 and item.end == 1 and item.symbol in POS
    }

    assert lexical_tags == set(POS)
    assert {tag for tag, _score in parser.pos_candidates("blend")} == set(POS)
    assert len({tag for tag, _score in parser.pos_candidates("blend", limit=4)}) == 4
    assert parser.summary()["lexical_pos_candidates_unpruned_by_default"] is True

def test_research_defaults_do_not_apply_deployment_search_caps():
    parser = GrammarChartParser()
    summary = parser.summary()
    assert parser.top_k is None
    assert parser.max_chart_items is None
    assert parser.max_tokens is None
    assert summary["max_tokens"] is None
    assert summary["research_search_unbounded"] is True



def test_refitting_replaces_all_learned_grammar_state():
    first, second = _training()
    parser = GrammarChartParser().fit([first])
    parser.fit([second])
    fresh = GrammarChartParser().fit([second])

    assert parser.summary() == fresh.summary()
    assert parser.lexicon == fresh.lexicon
    assert parser.counts == fresh.counts
    assert parser.documents == fresh.documents


def test_unary_closure_supports_chains_deeper_than_32_and_blocks_cycles():
    from wise_n.grammar_chart_parser_v1 import Rule

    target = "FRAG_NP|ROOT_NOUN"
    parser = GrammarChartParser().fit([
        _sentence("noun-root", ["silence"], ["NOUN"], [-1], ["root"])
    ])

    # Forty-two unary transitions prove closure is not silently capped at 32.
    chain = ["NOUN"] + [f"U{i}" for i in range(42)] + [target]
    unary = {}
    for index, (source, lhs) in enumerate(zip(chain, chain[1:])):
        unary.setdefault(source, []).append(
            Rule(f"deep-{index}", lhs, (source,), 1, 1.0)
        )

    # Add a cycle on a separate branch. The valid route to target must remain.
    unary.setdefault("NOUN", []).append(
        Rule("cycle-enter", "CYCLE_A", ("NOUN",), 1, 1.0)
    )
    unary.setdefault("CYCLE_A", []).append(
        Rule("cycle-forward", "CYCLE_B", ("CYCLE_A",), 1, 1.0)
    )
    unary.setdefault("CYCLE_B", []).extend([
        Rule("cycle-back", "CYCLE_A", ("CYCLE_B",), 1, 1.0),
        Rule("cycle-exit", target, ("CYCLE_B",), 1, 1.0),
    ])
    parser.unary = {key: tuple(value) for key, value in unary.items()}

    forest = parser.parse(["silence"])
    assert forest.complete
    assert any(item.symbol == target for item in forest.alternatives)
    assert len(forest.alternatives) < 100
