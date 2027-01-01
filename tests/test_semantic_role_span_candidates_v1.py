from dataclasses import dataclass

import pytest

from benchmarks.evaluate_grammar_discovered_role_spans_v1 import select_training_documents\nfrom wise_n.semantic_role_span_candidates_v1 import (
    DiscoveredSpanRoleLabeler, GrammarSpanRoleLabeler, grammar_span_candidates,
    predicate_candidates, span_candidates,
)


@dataclass(frozen=True)
class Argument:
    role: str
    start_token: int
    end_token: int


@dataclass(frozen=True)
class Predicate:
    token_index: int
    lemma: str
    arguments: tuple[Argument, ...]


@dataclass(frozen=True)
class Sentence:
    document_id: str
    split: str
    tokens: tuple[str, ...]
    pos: tuple[str, ...]
    heads: tuple[int, ...]
    dependency_relations: tuple[str, ...]
    predicates: tuple[Predicate, ...]


def _sentence(doc, split, args):
    tokens = ("Ruth", "gave", "the", "old", "book", "yesterday")
    pos = ("PROPN", "VERB", "DET", "ADJ", "NOUN", "ADV")
    heads = (1, -1, 4, 4, 1, 1)
    rels = ("nsubj", "ROOT", "det", "amod", "obj", "advmod")
    return Sentence(doc, split, tokens, pos, heads, rels, (
        Predicate(1, "give", tuple(Argument(*item) for item in args)),
    ))


def test_span_candidates_are_generated_without_gold_argument_boundaries():
    row = _sentence("doc-a", "train", [("A1", 2, 4)])
    candidates = list(span_candidates(row, 1, max_span_tokens=3))
    assert (2, 4) in {(start, end) for start, end, _ in candidates}
    assert all(not (start <= 1 <= end) for start, end, _ in candidates)


def test_predicate_detection_uses_pos_not_gold_predicate_list():
    row = _sentence("doc-b", "validation", [])
    assert predicate_candidates(row) == (1,)


def test_discovered_span_model_trains_on_generated_spans():
    train = [
        _sentence(f"train-{index}", "train", [("A1", 2, 4)])
        for index in range(3)
    ]
    model = DiscoveredSpanRoleLabeler(max_span_tokens=3).fit(train)
    summary = model.summary()
    assert summary["uses_gold_argument_boundaries_for_candidate_generation"] is False
    assert summary["uses_gold_argument_heads_for_candidate_generation"] is False
    assert summary["input_generated_span_candidates"] > 0
    candidate = next(
        candidate for start, end, candidate in span_candidates(
            train[0], 1, max_span_tokens=3
        ) if (start, end) == (2, 4)
    )
    assert model.predict(candidate).top_role == "A1"
    assert model.summary()["class_prior"] == "uniform_balanced"


def test_discovered_span_model_rejects_validation_training_data():
    with pytest.raises(ValueError, match="training-split"):
        DiscoveredSpanRoleLabeler().fit([
            _sentence("validation-doc", "validation", [("A1", 2, 4)])
        ])



def test_grammar_span_candidates_come_from_parser_forest():
    from types import SimpleNamespace

    row = _sentence("doc-c", "train", [("A1", 2, 4)])
    forest = SimpleNamespace(
        spans=lambda: frozenset({(2, 5, "NP"), (0, 1, "NP")}),
        alternatives=(
            SimpleNamespace(rule_id="LEX", start=1, end=2, symbol="VERB", score=0.9),
        ),
        complete=True,
        truncated=False,
        budget_exhausted=False,
    )
    candidates = list(grammar_span_candidates(row, 1, forest))
    assert [(start, end) for start, end, _ in candidates] == [(0, 0), (2, 4)]


def test_grammar_span_labeler_uses_parser_proposals_not_gold_boundaries():
    from types import SimpleNamespace

    row = _sentence("doc-d", "train", [("A1", 2, 4)])

    class FakeParser:
        def parse(self, tokens):
            return SimpleNamespace(
                spans=lambda: frozenset({(2, 5, "NP"), (0, 1, "NP")}),
                alternatives=(
                    SimpleNamespace(rule_id="LEX", start=1, end=2, symbol="VERB", score=0.9),
                ),
                complete=True,
                truncated=False,
                budget_exhausted=False,
            )

        def summary(self):
            return {"schema": "test-parser"}

    model = GrammarSpanRoleLabeler().fit([row], FakeParser())
    assert model.summary()["candidate_generation"] == "WISE_grammar_chart_phrase_spans"
    assert model.training_gold_predicates_found == 1
    assert model.training_gold_spans_outside_candidate_limit == 0



def test_viterbi_adapter_uses_exact_best_derivation_parser():
    from benchmarks.evaluate_grammar_discovered_role_spans_v1 import (
        ViterbiParserAdapter,
    )

    class FakeParser:
        def parse_viterbi(self, tokens):
            return ("viterbi", tuple(tokens))

        def summary(self):
            return {"schema": "test-parser"}

    adapter = ViterbiParserAdapter(FakeParser())
    assert adapter.parse(("Ruth", "gave", "books")) == (
        "viterbi", ("Ruth", "gave", "books")
    )
    assert adapter.summary()["evaluation_parse_mode"] == (
        "exact_viterbi_best_derivations"
    )



def test_training_document_subset_is_stable_and_keeps_whole_documents():
    rows = [
        _sentence("doc-c", "train", []),
        _sentence("doc-a", "train", []),
        _sentence("doc-b", "train", []),
        _sentence("doc-a", "train", []),
    ]
    first, first_docs = select_training_documents(rows, 2)
    second, second_docs = select_training_documents(list(reversed(rows)), 2)
    assert first_docs == second_docs
    assert len(first_docs) == 2
    assert {row.document_id for row in first} == set(first_docs)
    assert len(first) == sum(row.document_id in set(first_docs) for row in rows)\n    assert len(second) == len(first)


def test_training_document_subset_rejects_nonpositive_limit():
    with pytest.raises(ValueError, match="must be positive"):
        select_training_documents([_sentence("doc-a", "train", [])], 0)
