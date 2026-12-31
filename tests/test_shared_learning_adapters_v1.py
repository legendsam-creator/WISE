from __future__ import annotations

from wise_n.learning_memory_v1 import LearningEvidence, LearningExperience, LearningStore
from wise_n.shared_learning_v1 import (
    ContextualLexiconAdapter, MorphologyLearningAdapter,
    PredicateRoleLearningAdapter, MASCPropBankRoleLearningAdapter,
    SharedLearningCoordinator,
)
from wise_n.corpus_learning_v1 import BridgingRelationAdapter, DiscourseRelationAdapter, SparseCategoricalCorpusAdapter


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
            {"form": "walked", "features": "Tense=Past"}, {"lemma": "walk"}),
        row("morph-tr-2", "morphology", "train", "tr-2",
            {"form": "talked", "features": "Tense=Past"}, {"lemma": "talk"}),
        row("morph-dev", "morphology", "dev", "dev-1",
            {"form": "jumped", "features": "Tense=Past"}, {"lemma": "jump"}),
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


def test_discourse_adapter_predicts_relation_and_nuclearity_as_separate_heads():
    training = (
        row("disc-a1", "discourse_relation", "train", "train-1",
            {"features": ["cue=because", "parent_kind=group"],
             "relation_features": ["cue=because", "parent_kind=group"],
             "nuclearity_features": ["parent_kind=group", "parent_nuclearity=span"]},
            {"relation": "elaboration", "relation_type": "rst", "nuclearity": "segment"}),
        row("disc-a2", "discourse_relation", "train", "train-2",
            {"features": ["cue=because", "parent_kind=group"],
             "relation_features": ["cue=because", "parent_kind=group"],
             "nuclearity_features": ["parent_kind=group", "parent_nuclearity=span"]},
            {"relation": "elaboration", "relation_type": "rst", "nuclearity": "segment"}),
        row("disc-b1", "discourse_relation", "train", "train-3",
            {"features": ["cue=however", "parent_kind=group"],
             "relation_features": ["cue=however", "parent_kind=group"],
             "nuclearity_features": ["parent_kind=group", "parent_nuclearity=span"]},
            {"relation": "contrast", "relation_type": "rst", "nuclearity": "segment"}),
        row("disc-b2", "discourse_relation", "train", "train-4",
            {"features": ["cue=however", "parent_kind=group"],
             "relation_features": ["cue=however", "parent_kind=group"],
             "nuclearity_features": ["parent_kind=group", "parent_nuclearity=span"]},
            {"relation": "contrast", "relation_type": "rst", "nuclearity": "segment"}),
    )
    adapter = DiscourseRelationAdapter()
    model = adapter.fit(training)
    prediction = adapter.predict(model, {
        "features": ["cue=because", "parent_kind=group"],
        "relation_features": ["cue=because", "parent_kind=group"],
        "nuclearity_features": ["parent_kind=group", "parent_nuclearity=span"],
    })
    assert prediction == {
        "relation": "elaboration", "relation_type": "rst", "nuclearity": "segment",
    }
    dev = (
        row("disc-dev", "discourse_relation", "dev", "dev-1",
            {"features": ["cue=because", "parent_kind=group"],
             "relation_features": ["cue=because", "parent_kind=group"],
             "nuclearity_features": ["parent_kind=group", "parent_nuclearity=span"]},
            {"relation": "elaboration", "relation_type": "rst", "nuclearity": "segment"}),
    )
    diagnostics = adapter.validation_diagnostics(model, dev)
    assert diagnostics["relation"]["correct"] == 1
    assert diagnostics["nuclearity"]["correct"] == 1
    assert "source_text_exported" in diagnostics


def test_masc_role_classifier_uses_context_to_resolve_legacy_frame_ambiguity():
    training = (
        row("masc-a1", "masc_predicate_role", "train", "train-a1",
            {"lemma": "drive", "grammatical_relation": "nsubj",
             "participant_upos": "NOUN",
             "features": ["lemma=drive", "relation=nsubj", "participant=NOUN", "frame_cue=vehicle"]},
            {"roleset": "drive.01", "role": "ARG0"}),
        row("masc-a2", "masc_predicate_role", "train", "train-a2",
            {"lemma": "drive", "grammatical_relation": "nsubj",
             "participant_upos": "NOUN",
             "features": ["lemma=drive", "relation=nsubj", "participant=NOUN", "frame_cue=vehicle"]},
            {"roleset": "drive.01", "role": "ARG0"}),
        row("masc-b1", "masc_predicate_role", "train", "train-b1",
            {"lemma": "drive", "grammatical_relation": "nsubj",
             "participant_upos": "NOUN",
             "features": ["lemma=drive", "relation=nsubj", "participant=NOUN", "frame_cue=decision"]},
            {"roleset": "drive.02", "role": "ARG1"}),
        row("masc-b2", "masc_predicate_role", "train", "train-b2",
            {"lemma": "drive", "grammatical_relation": "nsubj",
             "participant_upos": "NOUN",
             "features": ["lemma=drive", "relation=nsubj", "participant=NOUN", "frame_cue=decision"]},
            {"roleset": "drive.02", "role": "ARG1"}),
    )
    adapter = MASCPropBankRoleLearningAdapter()
    model = adapter.fit(training)
    assert model["representation"] == "roleset_then_role_v1"
    assert len(model["roleset_model"]["labels"]) == 2
    assert all(len(value["labels"]) == 1 for value in model["role_models"].values())
    dev = (
        row("masc-dev", "masc_predicate_role", "dev", "dev-a",
            {"lemma": "drive", "grammatical_relation": "nsubj",
             "participant_upos": "NOUN",
             "features": ["lemma=drive", "relation=nsubj", "participant=NOUN", "frame_cue=vehicle"]},
            {"roleset": "drive.01", "role": "ARG0"}),
    )
    prediction = adapter.predict(model, dev[0].inputs)
    assert prediction == {"roleset": "drive.01", "role": "ARG0"}
    diagnostics = adapter.validation_diagnostics(model, dev)
    assert diagnostics["contextual_classifier"]["representation"] == "roleset_then_role_v1"
    assert diagnostics["contextual_classifier"]["joint_baseline"]["examples"] == 1
    assert diagnostics["legacy_frame_candidate_counts"]["multiple"] == 1
    assert diagnostics["legacy_frame_unique_candidate_coverage"] == 0.0
    assert diagnostics["contextual_classifier"]["correct"] == 1


def test_masc_roleset_selection_is_conditioned_on_predicate_lemma():
    training = []
    for index in range(4):
        training.append(row(
            f"walk-{index}", "masc_predicate_role", "train", f"walk-doc-{index}",
            {"lemma": "walk", "grammatical_relation": "nsubj",
             "participant_upos": "NOUN", "features": ["context=shared"]},
            {"roleset": "walk.01", "role": "ARG0"},
        ))
    for index in range(2):
        training.append(row(
            f"talk-{index}", "masc_predicate_role", "train", f"talk-doc-{index}",
            {"lemma": "talk", "grammatical_relation": "nsubj",
             "participant_upos": "NOUN", "features": ["context=shared"]},
            {"roleset": "talk.01", "role": "ARG0"},
        ))

    adapter = MASCPropBankRoleLearningAdapter()
    model = adapter.fit(tuple(training))
    talk_inputs = {
        "lemma": "talk", "grammatical_relation": "nsubj",
        "participant_upos": "NOUN", "features": ["context=shared"],
    }
    assert adapter.predict(model, talk_inputs) == {
        "roleset": "talk.01", "role": "ARG0",
    }
    assert adapter.predict(model, {
        **talk_inputs, "lemma": "unseen",
    }) is None
    assert model["rolesets_by_lemma"]["talk"] == ("talk.01",)
    assert model["rolesets_by_lemma"]["walk"] == ("walk.01",)


def test_sparse_categorical_uses_feature_mass_not_example_count_as_denominator():
    training = (
        row("nb-a1", "diagnostic", "train", "doc-a",
            {"features": ["cue=alpha", "shape=short"]}, {"label": "A"}),
        row("nb-a2", "diagnostic", "train", "doc-b",
            {"features": ["cue=alpha", "shape=short"]}, {"label": "A"}),
        row("nb-b1", "diagnostic", "train", "doc-c",
            {"features": ["cue=beta", "shape=long", "context=extra"]}, {"label": "B"}),
        row("nb-b2", "diagnostic", "train", "doc-d",
            {"features": ["cue=beta", "shape=long", "context=extra"]}, {"label": "B"}),
    )
    adapter = SparseCategoricalCorpusAdapter(
        name="multinomial-fixture", objective="diagnostic",
        min_support_documents=2, min_confidence=0.51, min_margin=0.0,
    )
    model = adapter.fit(training)
    assert model["scoring"] == "multinomial_naive_bayes_binary_features_v2"
    assert model["feature_totals"]
    assert adapter.predict(model, {"features": ["cue=alpha", "shape=short"]}) == {
        "label": "A"
    }
    assert adapter.predict(model, {"features": ["cue=beta", "shape=long"]}) == {
        "label": "B"
    }


def test_bridging_uses_shared_candidate_sampling_and_independent_typed_labels():
    training = (
        row("br-e1", "bridging_relation", "train", "doc-e1",
            {"features": ["candidate=positive", "cue=entity"]},
            {"relation": "entity-associative"}),
        row("br-e2", "bridging_relation", "train", "doc-e2",
            {"features": ["candidate=positive", "cue=entity"]},
            {"relation": "entity-associative"}),
        row("br-c1", "bridging_relation", "train", "doc-c1",
            {"features": ["candidate=positive", "cue=comparison"]},
            {"relation": "comparison-relative"}),
        row("br-c2", "bridging_relation", "train", "doc-c2",
            {"features": ["candidate=positive", "cue=comparison"]},
            {"relation": "comparison-relative"}),
        row("br-m1", "bridging_relation", "train", "doc-m1",
            {"features": ["candidate=positive", "cue=both"]},
            {"relation": "comparison-relative;entity-associative"}),
        row("br-m2", "bridging_relation", "train", "doc-m2",
            {"features": ["candidate=positive", "cue=both"]},
            {"relation": "comparison-relative;entity-associative"}),
        row("br-n1", "bridging_relation", "train", "doc-n1",
            {"features": ["candidate=negative", "cue=none"]},
            {"relation": "__NO_BRIDGE__"}),
        row("br-n2", "bridging_relation", "train", "doc-n2",
            {"features": ["candidate=negative", "cue=none"]},
            {"relation": "__NO_BRIDGE__"}),
    )
    adapter = BridgingRelationAdapter(min_support_documents=2)
    model = adapter.fit(training)
    assert model["representation"] == "binary_link_plus_independent_typed_relations_v1"
    assert adapter.predict(model, {
        "features": ["candidate=positive", "cue=both"],
    }) == {"relation": "comparison-relative;entity-associative"}
    assert adapter.predict(model, {
        "features": ["candidate=negative", "cue=none"],
    }) == {"relation": "__NO_BRIDGE__"}
