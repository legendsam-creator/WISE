from __future__ import annotations

from wise_n.learning_memory_v1 import LearningEvidence, LearningExperience, LearningStore
from wise_n.shared_learning_v1 import (
    ContextualLexiconAdapter, MorphologyLearningAdapter,
    PredicateRoleLearningAdapter, SharedLearningCoordinator,
)


def row(example_id, objective, split, document, inputs, target):
    return LearningExperience(
        example_id=example_id, objective=objective, inputs=inputs, target=target,
        source="human_gold_fixture", source_ref=f"{document}/{example_id}",
        document_id=document, split=split,
        evidence=(LearningEvidence(
            evidence_id=f"ev-{example_id}", kind="human_gold",
            source="UD/MASC-fixture", source_ref=f"{document}/{example_id}",
            confidence=1.0,
        ),),
    )


def test_contextual_lexicon_adapter_reconstructs_from_shared_experiences(tmp_path):
    store = LearningStore(tmp_path / "lexicon.sqlite3")
    store.add_many((
        row("lex-tr-1", "lexical_grounding", "train", "tr-1",
            {"surface": "flinder", "context": "flinder is a crystal mineral"},
            {"label": "type:crystal"}),
        row("lex-tr-2", "lexical_grounding", "train", "tr-2",
            {"surface": "flinder", "context": "the mineral flinder is crystalline"},
            {"label": "type:crystal"}),
        row("lex-dev", "lexical_grounding", "dev", "dev-1",
            {"surface": "flinder", "context": "a flinder is a clear crystal"},
            {"label": "type:crystal"}),
    ))
    adapter = ContextualLexiconAdapter(min_support=2)
    coordinator = SharedLearningCoordinator(store)
    run = coordinator.fit(adapter.name)
    assert adapter.predict(run.model, {"surface": "flinder", "context": "a crystal flinder"}) == {
        "label": "type:crystal"
    }
    store.close()


def test_morphology_adapter_learns_suffix_rule_then_generalises(tmp_path):
    store = LearningStore(tmp_path / "morphology.sqlite3")
    store.add_many((
        row("morph-tr-1", "morphology", "train", "tr-1",
            {"form": "walked", "features": "VerbForm=Fin"}, {"lemma": "walk"}),
        row("morph-tr-2", "morphology", "train", "tr-2",
            {"form": "talked", "features": "VerbForm=Fin"}, {"lemma": "talk"}),
        row("morph-dev", "morphology", "dev", "dev-1",
            {"form": "jumped", "features": "VerbForm=Fin"}, {"lemma": "jump"}),
    ))
    adapter = MorphologyLearningAdapter(min_support=2)
    coordinator = SharedLearningCoordinator(store)
    run = coordinator.fit(adapter.name)
    prediction = adapter.predict(run.model, {"form": "jumped"})
    assert prediction == {"lemma": "jump"}
    store.close()


def test_predicate_role_adapter_preserves_frame_specific_roles(tmp_path):
    store = LearningStore(tmp_path / "roles.sqlite3")
    store.add_many((
        row("role-tr-1", "predicate_role", "train", "tr-1",
            {"lemma": "give", "grammatical_relation": "nsubj",
             "participant_upos": "PROPN"},
            {"roleset": "give.01", "role": "ARG0"}),
        row("role-tr-2", "predicate_role", "train", "tr-2",
            {"lemma": "give", "grammatical_relation": "nsubj",
             "participant_upos": "PROPN"},
            {"roleset": "give.01", "role": "ARG0"}),
        row("role-dev", "predicate_role", "dev", "dev-1",
            {"lemma": "give", "grammatical_relation": "nsubj",
             "participant_upos": "PROPN"},
            {"roleset": "give.01", "role": "ARG0"}),
    ))
    adapter = PredicateRoleLearningAdapter(min_support_documents=2)
    coordinator = SharedLearningCoordinator(store)
    run = coordinator.fit(adapter.name)
    prediction = adapter.predict(run.model, {
        "lemma": "give", "grammatical_relation": "nsubj",
        "participant_upos": "PROPN",
    })
    assert prediction == {"roleset": "give.01", "role": "ARG0"}
    store.close()
