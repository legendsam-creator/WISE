from types import SimpleNamespace

from wise_n.coreference_candidates_v1 import (
    CoreferenceSentence,
    build_coreference_candidates,
)


def _sentence(tokens, spans, np_spans, quote_id=None):
    alternatives = []
    for index, tag in enumerate(spans):
        alternatives.append(SimpleNamespace(
            start=index, end=index + 1, symbol=tag, score=0.0
        ))
    forest = SimpleNamespace(best_spans=lambda: frozenset(np_spans), alternatives=tuple(alternatives))
    offsets = []
    cursor = 0
    for token in tokens:
        offsets.append((cursor, cursor + len(token)))
        cursor += len(token) + 1
    return CoreferenceSentence(tuple(tokens), tuple(offsets), forest, quote_id)


def test_coreference_candidates_keep_multiple_antecedents_without_resolving():
    sentence = _sentence(
        ["Ruth", "met", "the", "engineer", "and", "she", "left"],
        ["PROPN", "VERB", "DET", "NOUN", "CCONJ", "PRON", "VERB"],
        [(0, 1, "NP"), (2, 4, "NP"), (5, 6, "NP")],
    )
    result = build_coreference_candidates("doc-1", [sentence])

    assert len(result.candidate_sets) == 1
    candidate_set = result.candidate_sets[0]
    assert candidate_set.anaphor.surface == "she"
    assert len(candidate_set.candidates) == 2
    assert candidate_set.status == "candidate_set"
    assert candidate_set.selected_antecedent_id is None
    assert result.automatic_resolution_performed is False


def test_coreference_candidates_respect_explicit_quote_boundaries():
    sentences = [
        _sentence(["Ruth", "spoke"], ["PROPN", "VERB"], [(0, 1, "NP")], "quoted-speaker"),
        _sentence(["she", "left"], ["PRON", "VERB"], [(0, 1, "NP")], "different-quote"),
    ]
    result = build_coreference_candidates("doc-2", sentences)

    assert len(result.candidate_sets) == 1
    assert result.candidate_sets[0].status == "no_antecedent_candidate"
    assert result.candidate_sets[0].candidates == ()


def test_first_and_second_person_pronouns_are_not_guessed_as_coreference():
    sentence = _sentence(
        ["I", "told", "you", "that", "they", "left"],
        ["PRON", "VERB", "PRON", "SCONJ", "PRON", "VERB"],
        [(0, 1, "NP"), (2, 3, "NP"), (4, 5, "NP")],
    )
    result = build_coreference_candidates("doc-3", [sentence])

    assert len(result.candidate_sets) == 1
    assert result.candidate_sets[0].anaphor.surface == "they"



def test_default_coreference_candidates_are_not_truncated_at_eight():
    names = [f"Person{index}" for index in range(10)]
    tokens = names + ["they", "left"]
    pos = ["PROPN"] * 10 + ["PRON", "VERB"]
    np_spans = [(index, index + 1, "NP") for index in range(10)]
    np_spans.append((10, 11, "NP"))
    sentence = _sentence(tokens, pos, np_spans)

    result = build_coreference_candidates("doc-unbounded", [sentence])

    assert len(result.candidate_sets) == 1
    assert len(result.candidate_sets[0].candidates) == 10


def test_coreference_uses_packed_chart_nominals_not_only_best_parse():
    tokens = ["Ruth", "met", "she"]
    best_spans = frozenset({(2, 3, "NP")})
    chart_spans = frozenset({(0, 1, "NP"), (2, 3, "NP")})
    alternatives = (
        SimpleNamespace(start=0, end=1, symbol="PROPN", score=0.0),
        SimpleNamespace(start=2, end=3, symbol="PRON", score=0.0),
    )
    forest = SimpleNamespace(
        best_spans=lambda: best_spans,
        spans=lambda: chart_spans,
        alternatives=alternatives,
    )
    sentence = CoreferenceSentence(
        tuple(tokens), ((0, 4), (5, 8), (9, 12)), forest
    )

    result = build_coreference_candidates("doc-packed", [sentence])

    assert len(result.mentions) == 2
    assert len(result.candidate_sets) == 1
    assert len(result.candidate_sets[0].candidates) == 1
