from types import SimpleNamespace

from wise_n.chart_attachment_candidates_v1 import build_chart_attachment_candidates


def _forest(spans, pos):
    alternatives = []
    for index, tag in enumerate(pos):
        alternatives.append(SimpleNamespace(
            start=index, end=index + 1, symbol=tag, score=0.0
        ))
    return SimpleNamespace(
        spans=lambda: frozenset(spans),
        alternatives=tuple(alternatives),
    )


def test_chart_candidates_include_preverbal_and_postverbal_phrases():
    tokens = ["Engineers", "tested", "models", "today"]
    forest = _forest(
        [(0, 1, "NP"), (2, 3, "NP"), (3, 4, "ADVP"), (0, 4, "S")],
        ["PROPN", "VERB", "NOUN", "ADV"],
    )

    result = build_chart_attachment_candidates(tokens, forest)

    assert len(result.candidate_sets) == 1
    candidates = result.candidate_sets[0].candidates
    assert {(c.argument_start, c.argument_end) for c in candidates} == {(0, 1), (2, 3)}
    before = next(c for c in candidates if c.argument_start == 0)
    after = next(c for c in candidates if c.argument_start == 2)
    assert before.relation_candidates == ("nsubj", "obj")
    assert after.relation_candidates == ("obj", "obl")
    assert result.automatic_attachment_performed is False


def test_chart_candidates_preserve_preposition_based_relation_alternatives():
    tokens = ["Researchers", "worked", "in", "teams"]
    forest = _forest(
        [(0, 1, "NP"), (3, 4, "NP"), (2, 4, "PP"), (0, 4, "S")],
        ["PROPN", "VERB", "ADP", "NOUN"],
    )

    result = build_chart_attachment_candidates(tokens, forest)

    pp = next(c for c in result.candidate_sets[0].candidates if c.phrase_type == "PP")
    assert pp.relation_candidates == ("obl", "obj")
    assert "preposition_or_PP" in pp.evidence


def test_chart_candidates_do_not_cross_clause_boundaries():
    tokens = ["Ruth", "said", "Ben", "left"]
    forest = _forest(
        [(0, 1, "NP"), (2, 3, "NP"), (3, 4, "VP"),
         (0, 2, "S"), (2, 4, "S")],
        ["PROPN", "VERB", "PROPN", "VERB"],
    )

    result = build_chart_attachment_candidates(tokens, forest)

    said = next(c for c in result.candidate_sets if c.predicate_index == 1)
    assert all(c.argument_start == 0 for c in said.candidates)


def test_chart_candidates_are_bounded_without_selecting_a_winner():
    tokens = ["A", "B", "C", "test"]
    spans = [(0, 1, "NP"), (1, 2, "NP"), (2, 3, "NP"), (0, 4, "S")]
    forest = _forest(spans, ["NOUN", "NOUN", "NOUN", "VERB"])

    result = build_chart_attachment_candidates(tokens, forest, max_candidates=2)

    assert len(result.candidate_sets[0].candidates) == 2
    assert result.candidate_sets[0].selected_candidate_id is None
