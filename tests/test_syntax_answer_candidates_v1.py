from types import SimpleNamespace

import pytest

from wise_n.syntax_answer_candidates_v1 import (
    AnswerCandidateValidation,
    SyntaxGroundedAnswerCandidateLayerV1,
)


def _document():
    text = "Maya delivered the parcel to Omar."
    utterance = SimpleNamespace(utterance_id="u1", text=text)
    document = SimpleNamespace(
        text=text,
        utterances=(utterance,),
        source_span_for_utterance=lambda _uid: (0, len(text)),
    )
    tokens = (
        SimpleNamespace(index=0, surface="Maya", lemma="Maya", upos="PROPN", start=0, end=4),
        SimpleNamespace(index=1, surface="delivered", lemma="deliver", upos="VERB", start=5, end=14),
        SimpleNamespace(index=2, surface="parcel", lemma="parcel", upos="NOUN", start=19, end=25),
        SimpleNamespace(index=3, surface="Omar", lemma="Omar", upos="PROPN", start=29, end=33),
    )
    arcs = (
        SimpleNamespace(head_index=1, child_index=0, relation="nsubj",
                        confidence=0.91, source="ud_dependency"),
        SimpleNamespace(head_index=1, child_index=2, relation="obj",
                        confidence=0.87, source="ud_dependency"),
        SimpleNamespace(head_index=1, child_index=3, relation="obl",
                        confidence=0.72, source="bounded_argument_hypothesis"),
    )
    analysis = SimpleNamespace(text=text, tokens=tokens, arguments=arcs)
    return document, {"u1": analysis}


def test_generates_all_syntactic_candidates_without_semantic_role_claims():
    document, analyses = _document()
    result = SyntaxGroundedAnswerCandidateLayerV1().generate(
        document, analyses, "Who delivered the parcel?"
    )
    assert result.status == "candidates_found"
    assert {item.text for item in result.candidates} == {"Maya", "parcel", "Omar"}
    assert {item.grammatical_relation for item in result.candidates} == {"nsubj", "obj", "obl"}
    assert all(item.semantic_role_hypothesis is None for item in result.candidates)
    assert all(item.status == "candidate" for item in result.candidates)


def test_candidate_offsets_are_exact_original_source_offsets():
    document, analyses = _document()
    result = SyntaxGroundedAnswerCandidateLayerV1().generate(
        document, analyses, "Who delivered the parcel?"
    )
    for candidate in result.candidates:
        assert document.text[slice(*candidate.source_span)] == candidate.text


def test_candidate_layer_rejects_analysis_for_different_source_text():
    document, analyses = _document()
    analyses["u1"] = SimpleNamespace(text="different text", tokens=(), arguments=())
    with pytest.raises(ValueError, match="exactly match"):
        SyntaxGroundedAnswerCandidateLayerV1().generate(
            document, analyses, "Who delivered the parcel?"
        )


def test_multiple_candidates_are_preserved_even_for_who_question():
    document, analyses = _document()
    result = SyntaxGroundedAnswerCandidateLayerV1().generate(
        document, analyses, "Who delivered the parcel?"
    )
    assert len(result.candidates) == 3
    assert all(item.question_compatibility == "compatible"
               for item in result.candidates)


def test_promotion_requires_independent_human_adjudicated_validation():
    layer = SyntaxGroundedAnswerCandidateLayerV1()
    document, analyses = _document()
    candidate = layer.generate(document, analyses, "Who delivered the parcel?").candidates[0]
    lower = layer.wilson_lower_bound(100, 100)
    certificate = AnswerCandidateValidation(
        split="validation", independent_of_training=True, human_adjudicated=True,
        validation_documents=100, correct_documents=100,
        wilson_lower_bound=lower,
    )
    promoted = layer.promote(candidate, certificate)
    assert promoted.status == "validated_supported"
    assert promoted.validation_documents == 100


def test_promotion_rejects_training_or_unadjudicated_evidence():
    layer = SyntaxGroundedAnswerCandidateLayerV1()
    document, analyses = _document()
    candidate = layer.generate(document, analyses, "Who delivered the parcel?").candidates[0]
    certificate = AnswerCandidateValidation(
        split="train", independent_of_training=False, human_adjudicated=False,
        validation_documents=100, correct_documents=100,
        wilson_lower_bound=layer.wilson_lower_bound(100, 100),
    )
    with pytest.raises(ValueError, match="reserved validation"):
        layer.promote(candidate, certificate)


def test_promotion_rejects_weak_validation_even_when_document_count_is_large():
    layer = SyntaxGroundedAnswerCandidateLayerV1()
    document, analyses = _document()
    candidate = layer.generate(document, analyses, "Who delivered the parcel?").candidates[0]
    certificate = AnswerCandidateValidation(
        split="validation", independent_of_training=True, human_adjudicated=True,
        validation_documents=100, correct_documents=80,
        wilson_lower_bound=layer.wilson_lower_bound(80, 100),
    )
    with pytest.raises(ValueError, match="does not meet"):
        layer.promote(candidate, certificate)


def test_validation_certificate_must_match_recomputed_wilson_bound():
    layer = SyntaxGroundedAnswerCandidateLayerV1()
    document, analyses = _document()
    candidate = layer.generate(document, analyses, "Who delivered the parcel?").candidates[0]
    certificate = AnswerCandidateValidation(
        split="validation", independent_of_training=True, human_adjudicated=True,
        validation_documents=100, correct_documents=100,
        wilson_lower_bound=0.99,
    )
    with pytest.raises(ValueError, match="does not verify"):
        layer.promote(candidate, certificate)



def test_candidate_layer_accepts_real_document_and_linguistic_transfer_dataclasses():
    from wise_n.document_meaning_v1 import compose_document
    from wise_n.linguistic_transfer_v17 import (
        ArgumentHypothesis, LinguisticTransferAnalysis, TransferToken,
        LINGUISTIC_TRANSFER_SCHEMA,
    )
    from wise_n.utterance_meaning_v1 import UtteranceMeaning

    text = "Maya delivered the parcel."
    meaning = UtteranceMeaning("u1", text)
    document = compose_document(
        (meaning,), document_id="real-contract",
        source_text=text, utterance_spans=((0, len(text)),),
        candidate_ranker=False,
    )
    tokens = (
        TransferToken(0, "Maya", "Maya", "PROPN", 0, 4, "unknown", 1.0, 1.0),
        TransferToken(1, "delivered", "deliver", "VERB", 5, 14, "past", 1.0, 1.0),
        TransferToken(2, "parcel", "parcel", "NOUN", 19, 25, "unknown", 1.0, 1.0),
    )
    analysis = LinguisticTransferAnalysis(
        schema=LINGUISTIC_TRANSFER_SCHEMA, text=text, tokens=tokens,
        arguments=(
            ArgumentHypothesis(1, 0, "nsubj", 0.91, "ud_dependency"),
            ArgumentHypothesis(1, 2, "obj", 0.87, "ud_dependency"),
        ),
        features=(), morphology_coverage=1.0, pos_coverage=1.0,
        semantic_grounding_coverage=0.0,
    )
    result = SyntaxGroundedAnswerCandidateLayerV1().generate(
        document, {"u1": analysis}, "Who delivered the parcel?"
    )
    assert {item.text for item in result.candidates} == {"Maya", "parcel"}
    assert all(document.text[slice(*item.source_span)] == item.text
               for item in result.candidates)



def test_predicate_paraphrase_does_not_suppress_syntactic_candidate_generation():
    document, analyses = _document()
    result = SyntaxGroundedAnswerCandidateLayerV1().generate(
        document, analyses, "Who sent the parcel?"
    )
    assert result.candidates
    assert all(not item.predicate_question_match for item in result.candidates)


def test_multiword_nominal_phrase_candidate_preserves_determiner_and_modifiers():
    from types import SimpleNamespace

    text = "Maya delivered the small red parcel."
    utterance = SimpleNamespace(utterance_id="u1", text=text)
    document = SimpleNamespace(
        text=text, utterances=(utterance,),
        source_span_for_utterance=lambda _uid: (0, len(text)),
    )
    tokens = (
        SimpleNamespace(surface="Maya", lemma="Maya", upos="PROPN", start=0, end=4),
        SimpleNamespace(surface="delivered", lemma="deliver", upos="VERB", start=5, end=14),
        SimpleNamespace(surface="the", lemma="the", upos="DET", start=15, end=18),
        SimpleNamespace(surface="small", lemma="small", upos="ADJ", start=19, end=24),
        SimpleNamespace(surface="red", lemma="red", upos="ADJ", start=25, end=28),
        SimpleNamespace(surface="parcel", lemma="parcel", upos="NOUN", start=29, end=35),
    )
    analysis = SimpleNamespace(
        text=text, tokens=tokens,
        arguments=(SimpleNamespace(
            head_index=1, child_index=5, relation="obj",
            confidence=0.9, source="ud_dependency",
        ),),
    )
    result = SyntaxGroundedAnswerCandidateLayerV1().generate(
        document, {"u1": analysis}, "What did Maya deliver?"
    )
    assert {candidate.text for candidate in result.candidates} == {
        "parcel", "the small red parcel"
    }



def test_oblique_marker_adds_a_preposition_inclusive_candidate():
    text = "Maya arrived in the old city."
    utterance = SimpleNamespace(utterance_id="u1", text=text)
    document = SimpleNamespace(
        text=text, utterances=(utterance,),
        source_span_for_utterance=lambda _uid: (0, len(text)),
    )
    tokens = (
        SimpleNamespace(surface="Maya", lemma="Maya", upos="PROPN", start=0, end=4),
        SimpleNamespace(surface="arrived", lemma="arrive", upos="VERB", start=5, end=12),
        SimpleNamespace(surface="in", lemma="in", upos="ADP", start=13, end=15),
        SimpleNamespace(surface="the", lemma="the", upos="DET", start=16, end=19),
        SimpleNamespace(surface="old", lemma="old", upos="ADJ", start=20, end=23),
        SimpleNamespace(surface="city", lemma="city", upos="NOUN", start=24, end=28),
    )
    analysis = SimpleNamespace(
        text=text, tokens=tokens,
        arguments=(SimpleNamespace(
            head_index=1, child_index=5, relation="obl",
            confidence=0.8, source="bounded_argument_hypothesis", marker="in",
        ),),
    )
    result = SyntaxGroundedAnswerCandidateLayerV1().generate(
        document, {"u1": analysis}, "Where did Maya arrive?",
        include_marker_phrase=True,
    )
    spans = {candidate.text for candidate in result.candidates}
    assert "city" in spans
    assert "the old city" in spans
    assert "in the old city" in spans


def test_oblique_marker_must_match_the_source_preposition():
    text = "Maya arrived from the old city."
    utterance = SimpleNamespace(utterance_id="u1", text=text)
    document = SimpleNamespace(
        text=text, utterances=(utterance,),
        source_span_for_utterance=lambda _uid: (0, len(text)),
    )
    tokens = (
        SimpleNamespace(surface="Maya", lemma="Maya", upos="PROPN", start=0, end=4),
        SimpleNamespace(surface="arrived", lemma="arrive", upos="VERB", start=5, end=12),
        SimpleNamespace(surface="from", lemma="from", upos="ADP", start=13, end=17),
        SimpleNamespace(surface="the", lemma="the", upos="DET", start=18, end=21),
        SimpleNamespace(surface="old", lemma="old", upos="ADJ", start=22, end=25),
        SimpleNamespace(surface="city", lemma="city", upos="NOUN", start=26, end=30),
    )
    analysis = SimpleNamespace(
        text=text, tokens=tokens,
        arguments=(SimpleNamespace(
            head_index=1, child_index=5, relation="obl",
            confidence=0.8, source="bounded_argument_hypothesis", marker="in",
        ),),
    )
    result = SyntaxGroundedAnswerCandidateLayerV1().generate(
        document, {"u1": analysis}, "Where did Maya arrive?"
   , include_marker_phrase=True )
    assert "in the old city" not in {candidate.text for candidate in result.candidates}



def test_candidate_ablation_flags_isolate_head_nominal_and_marker_spans():
    text = "Maya arrived in the old city."
    utterance = SimpleNamespace(utterance_id="u1", text=text)
    document = SimpleNamespace(
        text=text, utterances=(utterance,),
        source_span_for_utterance=lambda _uid: (0, len(text)),
    )
    tokens = (
        SimpleNamespace(surface="Maya", lemma="Maya", upos="PROPN", start=0, end=4),
        SimpleNamespace(surface="arrived", lemma="arrive", upos="VERB", start=5, end=12),
        SimpleNamespace(surface="in", lemma="in", upos="ADP", start=13, end=15),
        SimpleNamespace(surface="the", lemma="the", upos="DET", start=16, end=19),
        SimpleNamespace(surface="old", lemma="old", upos="ADJ", start=20, end=23),
        SimpleNamespace(surface="city", lemma="city", upos="NOUN", start=24, end=28),
    )
    analysis = SimpleNamespace(
        text=text, tokens=tokens,
        arguments=(SimpleNamespace(
            head_index=1, child_index=5, relation="obl",
            confidence=0.8, source="bounded_argument_hypothesis", marker="in",
        ),),
    )
    layer = SyntaxGroundedAnswerCandidateLayerV1()
    head = layer.generate(
        document, {"u1": analysis}, "Where did Maya arrive?",
        include_nominal_phrase=False, include_marker_phrase=False,
    )
    nominal = layer.generate(
        document, {"u1": analysis}, "Where did Maya arrive?",
        include_nominal_phrase=True, include_marker_phrase=False,
    )
    marked = layer.generate(
        document, {"u1": analysis}, "Where did Maya arrive?",
        include_nominal_phrase=True, include_marker_phrase=True,
    )
    assert {item.text for item in head.candidates} == {"city"}
    assert {item.text for item in nominal.candidates} == {"city", "the old city"}
    assert {item.text for item in marked.candidates} == {
        "city", "the old city", "in the old city"
    }
