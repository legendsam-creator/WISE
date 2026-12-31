from __future__ import annotations

import json

from wise_n.linguistic_analysis_v15 import ConlluSentence, ConlluToken
from wise_n.linguistic_connection_v18 import (
    DocumentAwareEntityTypeLearner,
    GroundingDiagnostics,
    MultiSourceMentionGrounder,
    _participant_learning_profile,
    SciERMention,
    SciERRecord,
    SciERRelation,
    build_composition_examples,
    build_relation_examples,
    load_scier_jsonl,
    prepare_records,
)
from wise_n.linguistic_transfer_v17 import (
    ArgumentHypothesis,
    EnglishLinguisticTransfer,
    LinguisticTransferAnalysis,
    TransferToken,
)


def _training_sentence() -> ConlluSentence:
    return ConlluSentence((
        ConlluToken(1, "Researchers", "researcher", "NOUN", "Number=Plur", 2, "nsubj"),
        ConlluToken(2, "use", "use", "VERB", "VerbForm=Fin", 0, "root"),
        ConlluToken(3, "models", "model", "NOUN", "Number=Plur", 2, "obj"),
        ConlluToken(4, "for", "for", "ADP", "_", 5, "case"),
        ConlluToken(5, "translation", "translation", "NOUN", "Number=Sing", 2, "obl"),
        ConlluToken(6, ".", ".", "PUNCT", "_", 2, "punct"),
    ))


def _type_training_records():
    records = []
    for index in range(3):
        records.append(SciERRecord(
            document_id=f"type-doc-{index}",
            sentence_id=f"type-sentence-{index}",
            sentence="Researchers use models for translation.",
            mentions=(
                SciERMention("models", "Method", f"type-doc-{index}:m0"),
                SciERMention("translation", "Task", f"type-doc-{index}:m1"),
            ),
            relations=(
                SciERRelation("models", "Used-For", "translation", f"type-doc-{index}:r0"),
            ),
        ))
    return tuple(records)


def test_entity_type_learner_excludes_current_document_from_training_features():
    records = _type_training_records()
    learner = DocumentAwareEntityTypeLearner().fit(records)
    prediction = learner.predict("models", exclude_document_id="type-doc-0")
    assert prediction is not None
    assert prediction.label == "method"
    assert prediction.support_documents >= 2


def test_sentence_adapter_aligns_mentions_and_uses_multiple_grounding_sources():
    train = _type_training_records()
    typer = DocumentAwareEntityTypeLearner().fit(train)
    grounder = MultiSourceMentionGrounder(typer)
    analyzer = EnglishLinguisticTransfer().fit([
        _training_sentence(), _training_sentence()
    ])
    record = SciERRecord(
        document_id="heldout-doc",
        sentence_id="heldout:1",
        sentence="Researchers use models for translation.",
        mentions=(
            SciERMention("models", "Method", "heldout:m0"),
            SciERMention("translation", "Task", "heldout:m1"),
        ),
        relations=(
            SciERRelation("models", "Used-For", "translation", "heldout:r0"),
        ),
    )
    prepared = prepare_records([record], analyzer, grounder, exclude_current_document=False)
    assert len(prepared) == 1
    assert len(prepared[0].mentions) == 2
    assert all(item.profile.provenance for item in prepared[0].mentions)
    assert all(len(item.profile.provenance) >= 2 for item in prepared[0].mentions)
    assert any(
        item.startswith("cue:") for item in prepared[0].pair_context[(0, 1)]
    )
    assert any(
        item.relation == "Used-For" for item in record.relations
    )  # Source annotation remains unchanged.


def test_relation_examples_use_gold_links_and_same_sentence_unlinked_pairs_as_negatives():
    train = _type_training_records()
    typer = DocumentAwareEntityTypeLearner().fit(train)
    grounder = MultiSourceMentionGrounder(typer)
    analyzer = EnglishLinguisticTransfer().fit([_training_sentence()])
    record = SciERRecord(
        document_id="heldout-doc",
        sentence_id="heldout:1",
        sentence="Researchers use models for translation.",
        mentions=(
            SciERMention("models", "Method", "heldout:m0"),
            SciERMention("translation", "Task", "heldout:m1"),
        ),
        relations=(
            SciERRelation("models", "Used-For", "translation", "heldout:r0"),
        ),
    )
    prepared = prepare_records([record], analyzer, grounder, exclude_current_document=False)
    examples = build_relation_examples(prepared, ["used-for"], training=False)["used-for"]
    assert len(examples) == 2
    assert sum(item.positive for item in examples) == 1
    assert sum(not item.positive for item in examples) == 1
    assert {item.document_id for item in examples} == {"heldout-doc"}


def test_composition_adapter_builds_document_local_two_edge_examples():
    train = _type_training_records()
    typer = DocumentAwareEntityTypeLearner().fit(train)
    grounder = MultiSourceMentionGrounder(typer)
    analyzer = EnglishLinguisticTransfer().fit([_training_sentence()])
    doc_id = "composition-doc"
    records = (
        SciERRecord(
            doc_id, "s1", "ModelX is part of MethodY.",
            (SciERMention("ModelX", "Method", "s1:m0"),
             SciERMention("MethodY", "Method", "s1:m1")),
            (SciERRelation("ModelX", "Part-Of", "MethodY", "s1:r0"),),
        ),
        SciERRecord(
            doc_id, "s2", "MethodY is used for TaskZ.",
            (SciERMention("MethodY", "Method", "s2:m0"),
             SciERMention("TaskZ", "Task", "s2:m1")),
            (SciERRelation("MethodY", "Used-For", "TaskZ", "s2:r0"),),
        ),
        SciERRecord(
            doc_id, "s3", "ModelX is evaluated with TaskZ.",
            (SciERMention("ModelX", "Method", "s3:m0"),
             SciERMention("TaskZ", "Task", "s3:m1")),
            (SciERRelation("ModelX", "Evaluated-With", "TaskZ", "s3:r0"),),
        ),
    )
    prepared = prepare_records(records, analyzer, grounder, exclude_current_document=False)
    compositions = build_composition_examples(
        prepared, ["part-of", "used-for", "evaluated-with"], training=False
    )
    positives = compositions["evaluated-with"]
    assert any(item.positive for item in positives)
    positive = next(item for item in positives if item.positive)
    assert positive.path.first_relation == "part-of"
    assert positive.path.second_relation == "used-for"
    assert len(positive.path.evidence_ids) == 2


def test_scier_jsonl_loader_retains_doc_ids_mentions_and_relation_evidence(tmp_path):
    source = tmp_path / "tiny.jsonl"
    row = {
        "doc_id": "paper-1",
        "sentence": "A method supports a task.",
        "ner": [["method", "Method"], ["task", "Task"]],
        "rel": [["method", "Used-For", "task"]],
    }
    source.write_text(json.dumps(row) + "\n", encoding="utf-8")
    loaded = load_scier_jsonl(source, split_name="train")
    assert len(loaded) == 1
    assert loaded[0].document_id == "paper-1"
    assert loaded[0].mentions[0].entity_type == "Method"
    assert loaded[0].relations[0].relation == "used-for"


def test_training_composition_negative_sampling_is_deterministic():
    train = _type_training_records()
    typer = DocumentAwareEntityTypeLearner().fit(train)
    grounder = MultiSourceMentionGrounder(typer)
    analyzer = EnglishLinguisticTransfer().fit([_training_sentence()])
    doc_id = "negative-composition-doc"
    records = (
        SciERRecord(
            doc_id, "s1", "ModelA is part of MethodB.",
            (SciERMention("ModelA", "Method", "s1:m0"),
             SciERMention("MethodB", "Method", "s1:m1")),
            (SciERRelation("ModelA", "Part-Of", "MethodB", "s1:r0"),),
        ),
        SciERRecord(
            doc_id, "s2", "MethodB is used for TaskC.",
            (SciERMention("MethodB", "Method", "s2:m0"),
             SciERMention("TaskC", "Task", "s2:m1")),
            (SciERRelation("MethodB", "Used-For", "TaskC", "s2:r0"),),
        ),
        SciERRecord(
            doc_id, "s3", "ModelD is part of MethodE.",
            (SciERMention("ModelD", "Method", "s3:m0"),
             SciERMention("MethodE", "Method", "s3:m1")),
            (SciERRelation("ModelD", "Part-Of", "MethodE", "s3:r0"),),
        ),
        SciERRecord(
            doc_id, "s4", "MethodE is used for TaskF.",
            (SciERMention("MethodE", "Method", "s4:m0"),
             SciERMention("TaskF", "Task", "s4:m1")),
            (SciERRelation("MethodE", "Used-For", "TaskF", "s4:r0"),),
        ),
    )
    prepared = prepare_records(records, analyzer, grounder, exclude_current_document=False)
    labels = ["part-of", "used-for", "evaluated-with"]

    first = build_composition_examples(
        prepared, labels, training=True, max_training_negatives_per_document=2
    )
    second = build_composition_examples(
        prepared, labels, training=True, max_training_negatives_per_document=2
    )

    for label in labels:
        assert len(first[label]) == 2
        assert all(not item.positive for item in first[label])
        assert [item.path.path_id for item in first[label]] == [
            item.path.path_id for item in second[label]
        ]


def test_argument_hypotheses_ground_roles_to_aligned_participants_and_pair_context():
    train = _type_training_records()
    typer = DocumentAwareEntityTypeLearner().fit(train)
    grounder = MultiSourceMentionGrounder(typer)
    sentence = "model uses dataset"
    analysis = LinguisticTransferAnalysis(
        schema="WISE.LinguisticTransfer.v1",
        text=sentence,
        tokens=(
            TransferToken(0, "model", "model", "NOUN", 0, 5, "singular", 1.0, 1.0),
            TransferToken(1, "uses", "use", "VERB", 6, 10, "third_person_singular", 1.0, 1.0),
            TransferToken(2, "dataset", "dataset", "NOUN", 11, 18, "singular", 1.0, 1.0),
        ),
        arguments=(
            ArgumentHypothesis(1, 0, "nsubj", 0.90, "test_dependency"),
            ArgumentHypothesis(1, 2, "obj", 0.90, "test_dependency"),
        ),
        features=(),
        morphology_coverage=1.0,
        pos_coverage=1.0,
        semantic_grounding_coverage=0.0,
    )

    class FixedAnalyzer:
        def analyze(self, text):
            assert text == sentence
            return analysis

    record = SciERRecord(
        "argument-grounding-doc", "argument-grounding-sentence", sentence,
        (
            SciERMention("model", "Method", "argument-grounding:m0"),
            SciERMention("dataset", "Dataset", "argument-grounding:m1"),
        ),
        (SciERRelation(
            "model", "Used-For", "dataset", "argument-grounding:r0"
        ),),
    )
    diagnostics = GroundingDiagnostics()
    prepared = prepare_records(
        [record], FixedAnalyzer(), grounder,
        exclude_current_document=False, diagnostics=diagnostics,
    )
    subject, object = prepared[0].mentions
    assert "argument_role:nsubj" in subject.profile.categories
    assert "argument_role:obj" in object.profile.categories
    assert "argpair:nsubj_obj" in prepared[0].pair_context[(0, 1)]
    assert diagnostics.mentions_with_argument_roles == 2
    assert diagnostics.gold_relations == 1
    assert diagnostics.gold_relations_with_argument_pair_alignment == 1
    assert diagnostics.to_dict()["gold_relation_argument_pair_alignment_coverage"] == 1.0


def test_role_learning_projection_removes_morphology_and_bounds_category_vocabulary():
    from wise_n.connection_learning_v18 import ConceptProfile

    rich = ConceptProfile(
        "projection-1", "research methods",
        frozenset({
            "entity_type:method", "argument_role:nsubj", "argument_role:obj",
            "syntax:nominal", "morphology:number_plural",
            "morphology:verbform_gerund", "morphology:case_accusative",
        }),
        ("train_fitted_entity_type_lexicon", "wise_ud_pos", "wise_morphology"),
    )
    projected = _participant_learning_profile(rich, include_argument_roles=True)
    assert projected.categories == frozenset({
        "entity_type:method", "argument_role:nsubj", "argument_role:obj"
    })
    composition = _participant_learning_profile(rich, include_argument_roles=False)
    assert composition.categories == frozenset({"entity_type:method"})

    unknown = ConceptProfile(
        "projection-unknown", "new method", frozenset({"syntax:nominal"})
    )
    assert _participant_learning_profile(unknown).categories == frozenset({
        "participant:untyped_nominal"
    })


def test_predicate_specific_ud_frames_adjust_subject_object_and_oblique_candidates():
    from wise_n.linguistic_analysis_v15 import ConlluSentence, ConlluToken

    learner = EnglishLinguisticTransfer()
    sentence = ConlluSentence((
        ConlluToken(1, "Researchers", "researcher", "NOUN", "Number=Plur", 2, "nsubj"),
        ConlluToken(2, "evaluate", "evaluate", "VERB", "VerbForm=Fin", 0, "root"),
        ConlluToken(3, "models", "model", "NOUN", "Number=Plur", 2, "obj"),
        ConlluToken(4, "with", "with", "ADP", "_", 5, "case"),
        ConlluToken(5, "benchmarks", "benchmark", "NOUN", "Number=Plur", 2, "obl"),
    ))
    learner.fit([sentence, sentence])
    subject_adjustment, subject_source = learner._ud_argument_adjustment(
        "evaluate", "nsubj", "NOUN"
    )
    object_adjustment, object_source = learner._ud_argument_adjustment(
        "evaluate", "obj", "NOUN"
    )
    oblique_adjustment, oblique_source = learner._ud_argument_adjustment(
        "evaluate", "obl", "NOUN", "with"
    )
    assert subject_adjustment > 0 and subject_source == "ud_predicate_frame"
    assert object_adjustment > 0 and object_source == "ud_predicate_frame"
    assert oblique_adjustment > 0 and oblique_source == "ud_verb_frame_plus_order"


def test_multiword_mention_uses_nominal_head_for_predicate_role_grounding():
    train = _type_training_records()
    typer = DocumentAwareEntityTypeLearner().fit(train)
    grounder = MultiSourceMentionGrounder(typer)
    sentence = "research teams evaluate neural network models"
    analysis = LinguisticTransferAnalysis(
        schema="WISE.LinguisticTransfer.v1", text=sentence,
        tokens=(
            TransferToken(0, "research", "research", "NOUN", 0, 8, "unspecified", 1.0, 1.0),
            TransferToken(1, "teams", "team", "NOUN", 9, 14, "plural", 1.0, 1.0),
            TransferToken(2, "evaluate", "evaluate", "VERB", 15, 23, "unspecified", 1.0, 1.0),
            TransferToken(3, "neural", "neural", "ADJ", 24, 30, "unspecified", 1.0, 1.0),
            TransferToken(4, "network", "network", "NOUN", 31, 38, "unspecified", 1.0, 1.0),
            TransferToken(5, "models", "model", "NOUN", 39, 45, "plural", 1.0, 1.0),
        ),
        arguments=(
            ArgumentHypothesis(2, 1, "nsubj", 0.82, "ud_predicate_frame"),
            ArgumentHypothesis(2, 5, "obj", 0.84, "ud_predicate_frame"),
        ), features=(), morphology_coverage=1.0, pos_coverage=1.0,
        semantic_grounding_coverage=0.0,
    )

    class FixedAnalyzer:
        def analyze(self, text):
            return analysis

    record = SciERRecord(
        "multiword-doc", "multiword-sentence", sentence,
        (SciERMention("research teams", "Task", "mw:m0"),
         SciERMention("neural network models", "Method", "mw:m1")),
        (SciERRelation("research teams", "Evaluated-With", "neural network models", "mw:r0"),),
    )
    prepared = prepare_records(
        [record], FixedAnalyzer(), grounder, exclude_current_document=False
    )[0]
    assert prepared.mentions[0].aligned.head_index == 1
    assert prepared.mentions[1].aligned.head_index == 5
    assert "argument_role:nsubj" in prepared.mentions[0].profile.categories
    assert "argument_role:obj" in prepared.mentions[1].profile.categories


def test_bounded_role_contexts_keep_predicate_and_cue_evidence_with_argument_pairs():
    from wise_n.linguistic_connection_v18 import _bounded_role_contexts

    contexts = _bounded_role_contexts((
        "frame:shared_predicate",
        "argpair:nsubj_obj",
        "argpair:nsubj_obl",
        "syntax:svo",
        "marker:with",
        "marker:for",
        "predicate:evaluate",
        "cue:called",
        "cue:for",
        "distance:near",
    ))

    assert "argpair:nsubj_obj" in contexts
    assert "syntax:svo" in contexts
    assert "marker:with" in contexts
    assert "predicate:evaluate" in contexts
    assert "cue:for" in contexts
    assert "cue:called" not in contexts
    assert "distance:near" not in contexts
    assert len(contexts) <= 7


def test_copular_nominal_frame_aligns_subject_and_prepositional_entity_arguments():
    train = _type_training_records()
    typer = DocumentAwareEntityTypeLearner().fit(train)
    grounder = MultiSourceMentionGrounder(typer)
    analyzer = EnglishLinguisticTransfer()
    sentence = "The model is a method for image classification."
    surfaces = [
        ("The", "the", "DET"),
        ("model", "model", "NOUN"),
        ("is", "be", "AUX"),
        ("a", "a", "DET"),
        ("method", "method", "NOUN"),
        ("for", "for", "ADP"),
        ("image", "image", "NOUN"),
        ("classification", "classification", "NOUN"),
        (".", ".", "PUNCT"),
    ]
    tokens = []
    cursor = 0
    for index, (surface, lemma, upos) in enumerate(surfaces):
        start = sentence.index(surface, cursor)
        end = start + len(surface)
        cursor = end
        tokens.append(TransferToken(
            index, surface, lemma, upos, start, end,
            "unspecified", 1.0, 1.0,
        ))
    arguments = analyzer._arguments(tokens)
    role_edges = {(item.head_index, item.child_index, item.relation) for item in arguments}

    # A copular nominal predicate supplies one shared frame for its participants.
    assert (2, 1, "nsubj") in role_edges
    assert (2, 4, "attr") in role_edges
    assert (2, 7, "obl") in role_edges
    # "image" belongs to the PP object phrase and must not be emitted as a
    # competing direct object; only its nominal head carries the oblique arc.
    assert not any(child == 6 and relation == "obj" for _head, child, relation in role_edges)

    analysis = LinguisticTransferAnalysis(
        schema="WISE.LinguisticTransfer.v1",
        text=sentence,
        tokens=tuple(tokens),
        arguments=arguments,
        features=(),
        morphology_coverage=0.0,
        pos_coverage=1.0,
        semantic_grounding_coverage=0.0,
    )

    class FixedAnalyzer:
        def analyze(self, text):
            assert text == sentence
            return analysis

    record = SciERRecord(
        "copular-doc", "copular-sentence", sentence,
        (
            SciERMention("model", "Method", "copular:m0"),
            SciERMention("image classification", "Task", "copular:m1"),
        ),
        (
            SciERRelation(
                "model", "Used-For", "image classification", "copular:r0"
            ),
        ),
    )
    diagnostics = GroundingDiagnostics()
    prepared = prepare_records(
        [record], FixedAnalyzer(), grounder,
        exclude_current_document=False, diagnostics=diagnostics,
    )[0]

    assert "argument_role:nsubj" in prepared.mentions[0].profile.categories
    assert "argument_role:obl" in prepared.mentions[1].profile.categories
    assert "argpair:nsubj_obl" in prepared.pair_context[(0, 1)]
    assert "predicate:method" in prepared.pair_context[(0, 1)]
    assert "cue_path:method_for" in prepared.pair_context[(0, 1)]
    from wise_n.linguistic_connection_v18 import _bounded_role_contexts
    assert "cue_path:method_for" in _bounded_role_contexts(
        prepared.pair_context[(0, 1)]
    )
    assert diagnostics.gold_relations_with_argument_pair_alignment == 1


def test_object_and_oblique_mentions_are_grounded_to_the_same_predicate():
    typer = DocumentAwareEntityTypeLearner().fit(_type_training_records())
    grounder = MultiSourceMentionGrounder(typer)
    analyzer = EnglishLinguisticTransfer().fit([
        _training_sentence(), _training_sentence()
    ])
    record = SciERRecord(
        "object-oblique-doc", "object-oblique-sentence",
        "Researchers use models for translation.",
        (SciERMention("models", "Method", "object-oblique:m0"),
         SciERMention("translation", "Task", "object-oblique:m1")),
        (SciERRelation("models", "Used-For", "translation", "object-oblique:r0"),),
    )
    prepared = prepare_records([record], analyzer, grounder, exclude_current_document=False)[0]
    context = set(prepared.pair_context[(0, 1)])
    assert "frame:shared_predicate" in context
    assert "argpair:obj_obl" in context
    assert "syntax:object_oblique" in context
    assert "predicate:use" in context
    assert "cue_path:use_for" in context
    positive = next(x for x in build_relation_examples([prepared], ["used-for"], training=False)["used-for"] if x.positive)
    assert "argument_role:obj" in positive.subject.categories
    assert "argument_role:obl" in positive.object.categories
    assert "frame:shared_predicate" in positive.context_categories


def test_nearby_words_and_roles_from_different_predicates_do_not_ground_a_pair():
    typer = DocumentAwareEntityTypeLearner().fit(_type_training_records())
    grounder = MultiSourceMentionGrounder(typer)
    sentence = "Methods improve accuracy while researchers evaluate datasets."
    surfaces = [
        ("Methods", "method", "NOUN"), ("improve", "improve", "VERB"),
        ("accuracy", "accuracy", "NOUN"), ("while", "while", "SCONJ"),
        ("researchers", "researcher", "NOUN"), ("evaluate", "evaluate", "VERB"),
        ("datasets", "dataset", "NOUN"), (".", ".", "PUNCT"),
    ]
    tokens, cursor = [], 0
    for index, (surface, lemma, upos) in enumerate(surfaces):
        start = sentence.index(surface, cursor)
        end = start + len(surface)
        cursor = end
        tokens.append(TransferToken(index, surface, lemma, upos, start, end, "unspecified", 1.0, 1.0))
    analysis = LinguisticTransferAnalysis(
        schema="WISE.LinguisticTransfer.v1", text=sentence, tokens=tuple(tokens),
        arguments=(
            ArgumentHypothesis(1, 0, "nsubj", 0.90, "test_dependency"),
            ArgumentHypothesis(1, 2, "obj", 0.90, "test_dependency"),
            ArgumentHypothesis(5, 4, "nsubj", 0.90, "test_dependency"),
            ArgumentHypothesis(5, 6, "obj", 0.90, "test_dependency"),
        ),
        features=(), morphology_coverage=0.0, pos_coverage=1.0, semantic_grounding_coverage=0.0,
    )
    class FixedAnalyzer:
        def analyze(self, text):
            assert text == sentence
            return analysis
    record = SciERRecord(
        "nearby-decoy-doc", "nearby-decoy-sentence", sentence,
        (SciERMention("Methods", "Method", "nearby:m0"),
         SciERMention("accuracy", "Task", "nearby:m1"),
         SciERMention("researchers", "Person", "nearby:m2"),
         SciERMention("datasets", "Dataset", "nearby:m3")),
        (SciERRelation("Methods", "Used-For", "datasets", "nearby:r0"),),
    )
    diagnostics = GroundingDiagnostics()
    prepared = prepare_records([record], FixedAnalyzer(), grounder, exclude_current_document=False, diagnostics=diagnostics)[0]
    pair_context = set(prepared.pair_context[(0, 3)])
    assert "frame:shared_predicate" not in pair_context
    assert not any(x.startswith(("argpair:", "predicate:", "cue:", "cue_path:")) for x in pair_context)
    positive = next(x for x in build_relation_examples([prepared], ["used-for"], training=False)["used-for"] if x.positive)
    assert not any(c.startswith("argument_role:") for c in positive.subject.categories | positive.object.categories)
    assert positive.context_categories == frozenset()
    assert diagnostics.gold_relations_without_shared_predicate == 1
    assert diagnostics.gold_relations_with_argument_pair_alignment == 0
