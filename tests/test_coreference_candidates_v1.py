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
