from __future__ import annotations

from types import SimpleNamespace

import pytest

from wise_n.lenticular_semantic_v19 import (
    EvidenceAtom,
    EvidenceProbe,
    InterpretationView,
    LenticularCase,
    LenticularEvidenceModel,
    LenticularSemanticEngine,
    ParticipantAnchor,
    ViewTrainingExample,
    build_lenticular_cases,
)


def _view(
    document_id: str,
    view_id: str,
    role_pair: str,
    marker_pair: str,
    *,
    predicate: str = "evaluate",
    predicate_id: str | None = None,
) -> InterpretationView:
    left_role, right_role = role_pair.split(">")
    return InterpretationView(
        view_id=view_id,
        predicate_id=predicate_id or f"{document_id}:{predicate}",
        predicate_lemma=predicate,
        participant_ids=("researcher", "method"),
        roles=(left_role, right_role),
        evidence=(
            EvidenceAtom("predicate", predicate, "ud_lemma", 1.0, document_id),
            EvidenceAtom("role_pair", role_pair, "ud_dependency", 1.0, document_id),
            EvidenceAtom("marker_pair", marker_pair, "ud_marker", 1.0, document_id),
        ),
    )


def _training_examples() -> tuple[ViewTrainingExample, ...]:
    examples = []
    for index in range(3):
        document_id = f"training-{index}"
        examples.append(ViewTrainingExample(
            document_id,
            _view(document_id, f"positive-{index}", "nsubj>obl", "with>-"),
            True,
        ))
        examples.append(ViewTrainingExample(
            document_id,
            _view(document_id, f"negative-{index}", "nsubj>obj", "->-"),
            False,
        ))
    return tuple(examples)


def _case(views: tuple[InterpretationView, ...]) -> LenticularCase:
    return LenticularCase(
        "heldout:sentence:0>1",
        "heldout-document",
        (
            ParticipantAnchor("researcher", "researcher", frozenset({"entity_type:person"})),
            ParticipantAnchor("method", "method", frozenset({"entity_type:method"})),
        ),
        views,
    )


def test_model_selects_one_view_when_document_disjoint_evidence_separates_it():
    model = LenticularEvidenceModel().fit(
        _training_examples(),
        forbidden_document_ids={"validation-document", "heldout-document"},
    )
    alternatives = (
        _view("heldout-document", "instrument-view", "nsubj>obl", "with>-"),
        _view("heldout-document", "direct-object-view", "nsubj>obj", "->-"),
    )
    decision = LenticularSemanticEngine(model).evaluate(_case(alternatives))

    assert decision.status == "selected"
    assert decision.selected_view_id == "instrument-view"
    assert decision.ranked_views[0].posterior_probability >= 0.75
    assert decision.ranked_views[0].posterior_probability - decision.ranked_views[1].posterior_probability >= 0.20
    assert model.training_documents == frozenset({"training-0", "training-1", "training-2"})


def test_engine_preserves_competing_views_and_reports_ambiguity_without_evidence():
    alternatives = (
        _view("heldout-document", "view-a", "nsubj>obl", "with>-", predicate_id="shared-predicate"),
        _view("heldout-document", "view-b", "nsubj>obl", "with>-", predicate_id="shared-predicate"),
    )
    decision = LenticularSemanticEngine().evaluate(_case(alternatives))

    assert decision.status == "ambiguous"
    assert decision.selected_view_id is None
    assert {item.view_id for item in decision.ranked_views} == {"view-a", "view-b"}
    assert len(_case(alternatives).views) == 2


def test_information_gain_prefers_observation_that_separates_candidate_views():
    views = (
        _view("heldout-document", "view-a", "nsubj>obl", "with>-"),
        _view("heldout-document", "view-b", "nsubj>obj", "->-"),
    )
    case = _case(views)
    probes = (
        EvidenceProbe("ask-role-marker", (("view-a", 0.95), ("view-b", 0.05))),
        EvidenceProbe("ask-weak-cue", (("view-a", 0.60), ("view-b", 0.40))),
    )
    decision = LenticularSemanticEngine().evaluate(case, probes=probes)

    assert decision.next_probe is not None
    assert decision.next_probe.probe_id == "ask-role-marker"
    assert decision.next_probe.expected_information_gain_nats > 0.1


def test_training_rejects_document_overlap_with_validation_or_test():
    with pytest.raises(ValueError, match="document leakage"):
        LenticularEvidenceModel().fit(
            _training_examples(),
            forbidden_document_ids={"training-1"},
        )


def test_training_requires_both_supported_and_unsupported_views():
    examples = _training_examples()[:3]
    with pytest.raises(ValueError, match="documents for supported=False"):
        LenticularEvidenceModel().fit(examples)


def test_empty_case_abstains_instead_of_inventing_a_view():
    case = _case(())
    decision = LenticularSemanticEngine().evaluate(case)
    assert decision.status == "abstained"
    assert decision.selected_view_id is None
    assert decision.ranked_views == ()


def test_adapter_keeps_distinct_predicate_frames_for_same_participant_pair():
    document_id = "multi-frame-doc"
    record = SimpleNamespace(
        document_id=document_id,
        sentence_id="s1",
        sentence="Researchers use datasets and evaluate methods.",
    )
    tokens = (
        SimpleNamespace(index=0, surface="Researchers", lemma="researcher", upos="NOUN", start=0, end=11),
        SimpleNamespace(index=1, surface="use", lemma="use", upos="VERB", start=12, end=15),
        SimpleNamespace(index=2, surface="datasets", lemma="dataset", upos="NOUN", start=16, end=24),
        SimpleNamespace(index=3, surface="and", lemma="and", upos="CCONJ", start=25, end=28),
        SimpleNamespace(index=4, surface="evaluate", lemma="evaluate", upos="VERB", start=29, end=37),
        SimpleNamespace(index=5, surface="methods", lemma="method", upos="NOUN", start=38, end=45),
    )
    arguments = (
        SimpleNamespace(head_index=1, child_index=0, relation="nsubj", confidence=0.95, source="ud", marker=None),
        SimpleNamespace(head_index=1, child_index=2, relation="obj", confidence=0.94, source="ud", marker=None),
        SimpleNamespace(head_index=1, child_index=2, relation="obl", confidence=0.88, source="secondary_path", marker="with"),
        SimpleNamespace(head_index=4, child_index=0, relation="obj", confidence=0.91, source="ud", marker=None),
        SimpleNamespace(head_index=4, child_index=2, relation="nsubj", confidence=0.90, source="ud", marker=None),
    )
    analysis = SimpleNamespace(tokens=tokens, arguments=arguments)

    def mention(text, token_index, index):
        token = tokens[token_index]
        aligned = SimpleNamespace(
            mention=SimpleNamespace(text=text, mention_id=f"m{index}"),
            token_indices=(token_index,),
            char_start=token.start,
            char_end=token.end,
            head_index=token_index,
        )
        profile = SimpleNamespace(
            concept_id=f"{document_id}:m{index}",
            label=text,
            categories=frozenset({f"entity_type:{'person' if index == 0 else 'dataset'}"}),
        )
        return SimpleNamespace(aligned=aligned, profile=profile)

    prepared = SimpleNamespace(
        record=record,
        analysis=analysis,
        mentions=(mention("Researchers", 0, 0), mention("datasets", 2, 1)),
    )
    cases = build_lenticular_cases((prepared,))
    forward_cases = [
        case for case in cases
        if case.participants[0].label == "Researchers"
        and case.participants[1].label == "datasets"
    ]
    assert len(forward_cases) == 2

    # Distinct predicates may express coexisting facts and must not be treated
    # as competing alternatives. Alternative argument analyses for one
    # predicate remain together in that predicate's view set.
    use_case = next(case for case in forward_cases if case.views[0].predicate_lemma == "use")
    evaluate_case = next(
        case for case in forward_cases if case.views[0].predicate_lemma == "evaluate"
    )
    assert len(use_case.views) == 2
    assert {view.roles for view in use_case.views} == {
        ("nsubj", "obj"),
        ("nsubj", "obl"),
    }
    assert len(evaluate_case.views) == 1
    assert evaluate_case.views[0].roles == ("obj", "nsubj")
    assert all(
        len({view.predicate_id for view in case.views}) <= 1
        for case in forward_cases
    )
    assert all(
        atom.document_id == document_id
        for case in forward_cases for view in case.views for atom in view.evidence
    )
