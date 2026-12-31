from __future__ import annotations

import pytest

from wise_n.word_sense_v16 import (
    DecisionTreeCorrectnessCalibrator,
    HybridCorrectnessCalibrator,
    PartOfSpeechCorrectnessCalibrator,
    SelectiveCorrectnessCalibrator,
    SparseSenseDisambiguator,
    WordSenseExample,
    _QUALITY_FEATURE_NAMES,
    _context_for_token,
    _development_calibration_folds,
    _prediction_quality_features,
    _macro_f1,
    _ece,
    _batched_pos_correctness_probabilities,
    SensePrediction,
    _symbolic_semantic_scores,
    _verb_role_relation_scores,
    choose_precision_threshold,
    document_split,
    examples_from_semcor_document,
    penn_to_wordnet_pos,
    split_examples_by_document,
)
from wise_n.semantic_ir import SemanticFrame, WORD_SENSE_PREDICTION_SCHEMA
from wise_n.wordnet_semantics_v15 import (
    LexicalEntry,
    LexicalSense,
    WordNetLexicalGraph,
    WordNetSynset,
    WordNetRelation,
)


def _graph():
    return WordNetLexicalGraph(
        version="2026",
        license="CC BY 4.0",
        entries=[
            LexicalEntry("bank-n", "bank", "n"),
            LexicalEntry("depository-n", "depository", "n"),
        ],
        senses=[
            LexicalSense("bank-finance", None, "bank-n", "bank", "n", "finance"),
            LexicalSense("bank-river", None, "bank-n", "bank", "n", "river"),
            LexicalSense("depository-sense", None, "depository-n", "depository", "n", "finance"),
        ],
        synsets=[
            WordNetSynset("finance", "n", "i1", ("financial institution",), (), ()),
            WordNetSynset("river", "n", "i2", ("land beside a river",), (), ()),
        ],
        relations=[],
    )


def _example(doc, genre, gold, features, terms):
    return WordSenseExample(
        document_id=doc,
        genre=genre,
        sentence_id=doc + "-s1",
        token_index=1,
        lemma="bank",
        part_of_speech="n",
        gold_synset_id=gold,
        context_terms=tuple(terms),
        context_features=tuple(features),
    )


def test_penn_tags_map_only_supported_content_pos():
    assert penn_to_wordnet_pos("NNP") == "n"
    assert penn_to_wordnet_pos("VBD") == "v"
    assert penn_to_wordnet_pos("JJS") == "a"
    assert penn_to_wordnet_pos("RB") == "r"
    assert penn_to_wordnet_pos("IN") is None
    assert penn_to_wordnet_pos("") is None


def test_semcor_teanga_annotations_are_read_as_sparse_zero_based_indices():
    document = {
        "_meta": {"text": {"type": "characters"}},
        "sentence-a": {
            "text": "The bank approved the loan beside the river.",
            "tokens": [[0, 3], [4, 8], [9, 17], [18, 21], [22, 26], [27, 33], [34, 37], [38, 43]],
            "lemmas": ["the", "bank", "approve", "the", "loan", "beside", "the", "river"],
            "pos": ["DT", "NN", "VBD", "DT", "NN", "IN", "DT", "NN"],
            "oewn_key": [[1, "finance"], [2, "approve"], [4, "loan"], [7, "river"]],
        },
    }
    examples, stats = examples_from_semcor_document(
        document, document_id="br-a01", genre="press_reportage", window=6
    )
    assert len(examples) == 4
    bank = examples[0]
    assert bank.lemma == "bank"
    assert bank.part_of_speech == "n"
    assert bank.gold_synset_id == "finance"
    assert "river" in bank.context_terms
    assert "w:river" in bank.context_features
    assert stats["annotations"] == 4


def test_context_extractor_builds_local_word_pairs_and_cross_window_pos_features():
    lemmas = ["cash", "reserve", "bank", "loan", "approve"]
    tags = ["NN", "NN", "NN", "NN", "VB"]
    terms, features = _context_for_token(lemmas, tags, target_index=2, window=2)

    assert terms == ("cash", "reserve", "loan", "approve")
    assert "LPAIR:reserve|cash" in features
    assert "RPAIR:loan|approve" in features
    assert "XLR:reserve|loan" in features
    assert "LPOSPAIR:n|n" in features
    assert "RPOSPAIR:n|v" in features
    assert "XPOS:n|n" in features


def test_semcor_wsd_parser_accepts_selective_fields_without_token_offsets():
    document = {
        "sentence-a": {
            "lemmas": ["the", "bank", "approve", "loan"],
            "pos": ["DT", "NN", "VBD", "NN"],
            "oewn_key": [[1, "finance"], [2, "approve"], [3, "loan"]],
        },
    }
    examples, stats = examples_from_semcor_document(
        document, document_id="br-a02", genre="press_reportage"
    )
    assert len(examples) == 3
    assert examples[0].lemma == "bank"
    assert examples[0].gold_synset_id == "finance"
    assert stats.get("malformed_sentences", 0) == 0


def test_document_splits_are_stable_and_do_not_split_one_source_document():
    examples = [
        _example("br-a01", "press_reportage", "finance", ["w:deposit"], ["deposit"]),
        _example("br-a01", "press_reportage", "finance", ["w:money"], ["money"]),
        _example("br-a02", "fiction_general", "river", ["w:water"], ["water"]),
    ]
    first = split_examples_by_document(examples)
    second = split_examples_by_document(examples)
    assert first == second
    assignment = {
        (document, genre): document_split(document, genre)
        for document, genre in [("br-a01", "press_reportage"), ("br-a02", "fiction_general")]
    }
    for name, rows in first.items():
        assert all(assignment[(row.document_id, row.genre)] == name for row in rows)


def test_sparse_context_model_uses_context_and_returns_only_wordnet_candidates():
    graph = _graph()
    train = [
        _example(f"finance-{i}", "press_reportage", "finance", ["w:deposit", "w:loan"], ["deposit", "loan"])
        for i in range(5)
    ] + [
        _example(f"river-{i}", "fiction_general", "river", ["w:water", "w:shore"], ["water", "shore"])
        for i in range(3)
    ]
    model = SparseSenseDisambiguator()
    model.fit(train, graph)
    assert len(graph._candidate_synset_cache) == 1
    assert model.sense_counts[("bank", "n")] == {"finance": 5, "river": 3}
    assert model.feature_counts[("bank", "n", "river")]["w:water"] == 3
    assert model.feature_totals[("bank", "n", "river")] == 6

    finance = _example("new-finance", "learned", "finance", ["w:deposit", "w:loan"], ["deposit", "loan"])
    river = _example("new-river", "learned", "river", ["w:water", "w:shore"], ["water", "shore"])
    finance_prediction = model.predict(finance, graph, method="contextual_nb")
    river_prediction = model.predict(river, graph, method="contextual_nb")
    assert finance_prediction.top_synset_id == "finance"
    assert river_prediction.top_synset_id == "river", repr(river_prediction.ranked_synsets)
    assert {item[0] for item in finance_prediction.ranked_synsets} <= {"finance", "river"}


def test_document_log_odds_can_override_a_stronger_mfs_prior_with_context():
    graph = _graph()
    train = [
        _example(f"finance-{index}", "press_reportage", "finance",
                 ["w:common", "L1:loan", "p:n:loan"], ["common", "loan"])
        for index in range(9)
    ] + [
        _example(f"river-{index}", "fiction_general", "river",
                 ["w:common", "L1:water", "p:n:water"], ["common", "water"])
        for index in range(3)
    ]
    model = SparseSenseDisambiguator()
    model.fit(train, graph)

    sample = _example(
        "heldout-river", "learned", "river",
        ["w:common", "L1:water", "p:n:water"], ["common", "water"]
    )
    mfs = model.predict(sample, graph, method="mfs")
    contextual = model.predict(
        sample,
        graph,
        method="contextual_log_odds",
        feature_alpha=0.5,
        prior_weight=0.35,
    )
    assert mfs.top_synset_id == "finance"
    assert contextual.top_synset_id == "river"
    assert contextual.confidence is not None
    assert model.document_feature_totals[("bank", "n", "river")] == 3
    assert model.genre_sense_counts[("bank", "n", "fiction_general")]["river"] == 3

    # A context that strongly overlaps a gloss should be visible to the
    # correctness estimator even when the prior-heavy contextual prediction
    # disagrees with the gloss baseline.
    gloss_sample = _example(
        "gloss-river", "learned", "river",
        ["w:land", "R1:river"], ["land", "river"]
    )
    gloss_mfs = model.predict(gloss_sample, graph, method="mfs")
    gloss_nb = model.predict(gloss_sample, graph, method="contextual_nb")
    gloss_contextual = model.predict(
        gloss_sample, graph, method="contextual_log_odds"
    )
    quality_features = _prediction_quality_features(
        gloss_sample, gloss_contextual, gloss_mfs, gloss_nb, model, graph
    )
    assert len(quality_features) == len(_QUALITY_FEATURE_NAMES)
    assert quality_features[_QUALITY_FEATURE_NAMES.index("best_candidate_gloss_overlap")] == 1.0

    unseen_context = _example(
        "unseen-context", "learned", "finance",
        ["w:never-observed-in-training"], ["never-observed-in-training"]
    )
    unseen_mfs = model.predict(unseen_context, graph, method="mfs")
    unseen_log_odds = model.predict(
        unseen_context, graph, method="contextual_log_odds"
    )
    assert unseen_log_odds.top_synset_id == unseen_mfs.top_synset_id


def test_document_level_calibration_folds_are_stable_and_genre_stratified():
    examples = [
        _example(f"press-doc-{index}", "press_reportage", "finance", ["w:loan"], ["loan"])
        for index in range(4)
    ] + [
        _example(f"fiction-doc-{index}", "fiction_general", "river", ["w:water"], ["water"])
        for index in range(4)
    ]
    examples.append(
        _example("press-doc-0", "press_reportage", "finance", ["w:deposit"], ["deposit"])
    )

    folds = _development_calibration_folds(examples)
    repeated = _development_calibration_folds(examples)
    assert folds == repeated
    assert folds[("press_reportage", "press-doc-0")] == folds[("press_reportage", "press-doc-0")]
    assert {
        folds[("press_reportage", f"press-doc-{index}")]
        for index in range(4)
    } == {0, 1, 2, 3}
    assert {
        folds[("fiction_general", f"fiction-doc-{index}")]
        for index in range(4)
    } == {0, 1, 2, 3}


def test_selective_correctness_calibrator_learns_a_reliability_ranking():
    calibrator = SelectiveCorrectnessCalibrator(epochs=100)
    features = [(float(index),) for index in range(80)]
    labels = [int(index >= 40) for index in range(80)]

    stats = calibrator.fit(features, labels)
    probabilities = calibrator.predict_proba([(5.0,), (75.0,)])

    assert stats["training_examples"] == 80
    assert 0.0 <= probabilities[0] < probabilities[1] <= 1.0
    assert calibrator.report()["trained_on"] == "development_calibrator_partition_only"


def test_tree_correctness_calibrator_learns_nonlinear_feature_interactions():
    features = []
    labels = []
    for first in (0.0, 1.0):
        for second in (0.0, 1.0):
            for _ in range(30):
                features.append((first, second))
                labels.append(int(first == 1.0 and second == 1.0))

    tree = DecisionTreeCorrectnessCalibrator(
        max_depth=2,
        min_samples_leaf=5,
        quantile_bins=3,
        prior_strength=2.0,
        min_gain=0.00001,
    )
    stats = tree.fit(features, labels)
    probabilities = tree.predict_proba([
        (0.0, 0.0),
        (0.0, 1.0),
        (1.0, 0.0),
        (1.0, 1.0),
    ])

    assert stats["node_count"] >= 2
    assert probabilities[3] > 0.7
    assert probabilities[0] < probabilities[3]
    assert probabilities[1] < probabilities[3]
    assert probabilities[2] < probabilities[3]


def test_hybrid_correctness_calibrator_combines_logistic_and_tree_scores():
    features = [(float(index), float(index % 3)) for index in range(120)]
    labels = [int(index >= 60) for index in range(120)]
    calibrator = HybridCorrectnessCalibrator(
        tree=DecisionTreeCorrectnessCalibrator(
            max_depth=2,
            min_samples_leaf=10,
            quantile_bins=5,
        ),
        tree_weight=0.4,
    )
    stats = calibrator.fit(features, labels)
    probabilities = calibrator.predict_proba([(2.0, 2.0), (110.0, 2.0)])

    assert stats["training_examples"] == 120
    assert 0.0 <= probabilities[0] < probabilities[1] <= 1.0
    report = calibrator.report()
    assert report["tree_weight"] == 0.4
    assert report["tree"]["method"] == "depth-limited CART correctness estimator"


def test_pos_conditioned_correctness_calibrator_learns_pos_specific_reliability():
    features = []
    labels = []
    tags = []
    for part_of_speech, positive_high in (("n", True), ("v", False)):
        for index in range(80):
            features.append((float(index),))
            labels.append(int(index >= 40) if positive_high else int(index < 40))
            tags.append(part_of_speech)

    calibrator = PartOfSpeechCorrectnessCalibrator(minimum_examples=20)
    stats = calibrator.fit(features, labels, tags)
    probabilities = calibrator.predict_proba(
        [(75.0,), (75.0,)],
        ["n", "v"],
        tree_weight=0.0,
    )

    assert stats["training_examples"] == 160
    assert set(calibrator.by_pos) == {"n", "v"}
    assert probabilities[0] > probabilities[1]
    fallback_probability = calibrator.predict_proba(
        [(75.0,)],
        ["unsupported"],
        tree_weight=0.0,
    )[0]
    assert 0.0 <= fallback_probability <= 1.0


def test_pos_conditioned_correctness_calibrator_rejects_misaligned_rows():
    calibrator = PartOfSpeechCorrectnessCalibrator(minimum_examples=2)
    try:
        calibrator.fit([(1.0,)], [1], [])
    except ValueError as exc:
        assert "aligned" in str(exc)
    else:
        raise AssertionError("misaligned POS calibration rows were accepted")


def test_model_abstains_when_no_training_candidates_exist():
    graph = _graph()
    model = SparseSenseDisambiguator()
    sample = _example("unseen", "humor", "finance", ["w:cash"], ["cash"])
    prediction = model.predict(sample, graph, method="contextual_nb")
    assert prediction.top_synset_id is None
    assert prediction.status == "no_training_examples"


def test_dev_threshold_requires_requested_coverage_as_well_as_precision():
    examples = [
        _example(f"dev-coverage-{index}", "press_reportage", "finance", [], [])
        for index in range(200)
    ]
    predictions = [
        type("Prediction", (), {
            "top_synset_id": "finance" if index < 76 else "river",
            "confidence": 0.95 if index < 80 else 0.20,
        })()
        for index in range(200)
    ]
    calibration = choose_precision_threshold(
        examples,
        predictions,
        target_precision=0.90,
        min_predictions=100,
        minimum_coverage=0.50,
    )
    assert not calibration["target_met"]
    assert calibration["threshold"] is None
    assert calibration["required_predictions"] == 100
    assert calibration["best_precision_at_required_coverage"] == 0.38
    assert calibration["best_effort"]["accepted"] == 200


def test_dev_threshold_uses_only_validation_predictions_and_enforces_minimum_support():
    examples = [
        _example(f"dev-{index}", "press_reportage", "finance", [], [])
        for index in range(200)
    ]
    predictions = []
    for index in range(200):
        correct = index < 140 if index < 150 else index < 170
        confidence = 0.95 if index < 150 else 0.55
        predictions.append(type("Prediction", (), {
            "top_synset_id": "finance" if correct else "river",
            "confidence": confidence,
        })())
    calibration = choose_precision_threshold(
        examples, predictions, target_precision=0.90, min_predictions=100
    )
    assert calibration["target_met"]
    assert calibration["threshold"] == 0.95
    assert calibration["precision"] == (140 / 150)

def test_wsd_context_extractor_adds_wider_context_and_shallow_syntax_features():
    lemmas = ["cash", "the", "bank", "approved", "loan", "after", "the", "meeting", "with", "the", "reserve"]
    tags = ["NN", "DT", "NN", "VBD", "NN", "IN", "DT", "NN", "IN", "DT", "NN"]
    terms, features = _context_for_token(lemmas, tags, target_index=2, window=2)

    assert "syn:subject_of_verb:approved" in features
    assert "wide:w:meeting" in features
    assert any(feature.startswith("wide:R") for feature in features)
    assert "meeting" not in terms


def test_wordnet_gloss_and_hypernym_context_can_change_candidate_prediction():
    graph = _graph()
    train = [
        _example(f"finance-{index}", "press_reportage", "finance", [], [])
        for index in range(6)
    ] + [
        _example(f"river-{index}", "fiction_general", "river", [], [])
        for index in range(2)
    ]
    model = SparseSenseDisambiguator()
    model.fit(train, graph)
    sample = _example("heldout-river", "learned", "river", [], ["land", "river"])

    mfs = model.predict(sample, graph, method="mfs")
    symbolic = model.predict(
        sample,
        graph,
        method="contextual_log_odds",
        feature_alpha=0.25,
        prior_weight=0.2,
        context_scale=0.0,
        semantic_weight=3.0,
    )

    assert mfs.top_synset_id == "finance"
    assert symbolic.top_synset_id == "river"


def test_verb_frame_builder_extracts_subject_object_oblique_and_tense():
    lemmas = ["she", "carefully", "drive", "the", "truck", "through", "town"]
    tags = ["PRP", "RB", "VBD", "DT", "NN", "IN", "NN"]
    _, features = _context_for_token(lemmas, tags, target_index=2, window=3)

    assert "syn:verb_subject:she" in features
    assert "syn:verb_object:truck" in features
    assert "syn:verb_oblique:through:town" in features
    assert "vrel:subj:she" in features
    assert "vrel:obj:truck" in features
    assert "vrel:obl:through:town" in features
    assert "vrel:form:past" in features


def test_verb_frame_builder_distinguishes_passive_patient_and_agent():
    lemmas = ["the", "parcel", "be", "deliver", "by", "the", "courier"]
    tags = ["DT", "NN", "VBD", "VBN", "IN", "DT", "NN"]
    _, features = _context_for_token(lemmas, tags, target_index=3, window=3)

    assert "vrel:voice:passive" in features
    assert "vrel:patient:parcel" in features
    assert "vrel:agent:courier" in features
    assert "vrel:form:participle" in features


def test_verb_semantics_use_argument_weighting_and_wordnet_entailment():
    graph = WordNetLexicalGraph(
        version="2026",
        license="CC BY 4.0",
        entries=[LexicalEntry("run-v", "run", "v")],
        senses=[
            LexicalSense("run-business", None, "run-v", "run", "v", "operate"),
            LexicalSense("run-motion", None, "run-v", "run", "v", "move"),
        ],
        synsets=[
            WordNetSynset("operate", "v", "i1", ("to work in a steady continuous way",), (), ("run-v",)),
            WordNetSynset("move", "v", "i2", ("to travel rapidly on foot",), (), ("run-v",)),
            WordNetSynset("control", "v", "i3", ("to direct a business or commercial organization",), (), ()),
        ],
        relations=[WordNetRelation("operate", "control", "entails", "synset")],
    )
    example = WordSenseExample(
        document_id="heldout",
        genre="learned",
        sentence_id="heldout-s1",
        token_index=1,
        lemma="run",
        part_of_speech="v",
        gold_synset_id="operate",
        context_terms=("commercial", "organization"),
        context_features=("vrel:obj:organization",),
    )

    scores = _symbolic_semantic_scores(graph, example)
    assert scores["operate"] > scores["move"]


def test_learned_shallow_syntactic_evidence_can_override_mfs():
    graph = _graph()
    train = [
        _example(
            f"finance-{index}", "press_reportage", "finance",
            ["syn:subject_of_verb:approve"], [],
        )
        for index in range(3)
    ] + [
        _example(
            f"river-{index}", "fiction_general", "river",
            ["syn:subject_of_verb:flow"], [],
        )
        for index in range(7)
    ]
    model = SparseSenseDisambiguator()
    model.fit(train, graph)
    sample = _example(
        "heldout-finance", "learned", "finance",
        ["syn:subject_of_verb:approve"], [],
    )

    mfs = model.predict(sample, graph, method="mfs")
    syntax = model.predict(
        sample,
        graph,
        method="contextual_log_odds",
        feature_alpha=0.25,
        prior_weight=0.05,
        context_scale=1.0,
        syntactic_weight=2.0,
    )

    assert mfs.top_synset_id == "river"
    assert syntax.top_synset_id == "finance"




def test_macro_f1_handles_gold_and_predicted_only_sense_labels_without_union():
    # F1(a)=2/3; c is gold-only and b is predicted-only, each with F1=0.
    assert _macro_f1([("a", "a"), ("a", "b"), ("c", "b")]) == 2 / 9
    assert _macro_f1([]) is None



def test_ece_streams_equal_width_bins_and_includes_confidence_one():
    examples = [
        _example("ece-good", "press_reportage", "finance", [], []),
        _example("ece-bad", "press_reportage", "river", [], []),
    ]
    predictions = [
        SensePrediction("test", "bank", "n", "finance", (("finance", 1.0),), 1.0, "ok"),
        SensePrediction("test", "bank", "n", "finance", (("finance", 0.25),), 0.25, "ok"),
    ]

    assert _ece(examples, predictions, bins=2) == 0.125
    assert _ece(examples, predictions[:1], bins=2) == 0.0
    assert _ece([], [], bins=2) is None


def test_ece_rejects_non_positive_bin_count():
    try:
        _ece([], [], bins=0)
    except ValueError as error:
        assert str(error) == "bins must be positive"
    else:
        raise AssertionError("expected non-positive bin count to be rejected")



def test_verb_frame_builder_extracts_multiple_prepositional_arguments():
    lemmas = ["she", "write", "with", "a", "pen", "in", "the", "office"]
    tags = ["PRP", "VBD", "IN", "DT", "NN", "IN", "DT", "NN"]
    _, features = _context_for_token(lemmas, tags, target_index=1, window=4)
    assert "vrel:obl:with:pen" in features
    assert "vrel:obl:in:office" in features


def test_candidate_verb_role_scores_reverse_noun_to_verb_sense_links():
    graph = WordNetLexicalGraph(
        version="2026", license="CC BY 4.0",
        entries=[LexicalEntry("lead-v", "lead", "v"), LexicalEntry("teacher-n", "teacher", "n")],
        senses=[
            LexicalSense("lead-manage", None, "lead-v", "lead", "v", "lead-manage"),
            LexicalSense("lead-metal", None, "lead-v", "lead", "v", "lead-metal"),
            LexicalSense("teacher-agent", None, "teacher-n", "teacher", "n", "teacher-syn"),
        ],
        synsets=[
            WordNetSynset("lead-manage", "v", "i1", ("direct a team",), (), ()),
            WordNetSynset("lead-metal", "v", "i2", ("a soft heavy metal",), (), ()),
            WordNetSynset("teacher-syn", "n", "i3", ("a person who teaches",), (), ()),
        ],
        relations=[WordNetRelation("teacher-agent", "lead-manage", "agent", "sense", "sense")],
    )
    example = WordSenseExample(
        document_id="heldout", genre="learned", sentence_id="heldout-s1",
        token_index=1, lemma="lead", part_of_speech="v",
        gold_synset_id="lead-manage", context_terms=(),
        context_features=("vrel:subj:teacher", "vrel:voice:active_or_unknown"),
    )
    scores = _verb_role_relation_scores(graph, example)
    assert scores["lead-manage"] == 1.0
    assert scores["lead-metal"] == 0.0


def test_candidate_role_relation_evidence_can_change_contextual_ranking():
    graph = WordNetLexicalGraph(
        version="2026", license="CC BY 4.0",
        entries=[LexicalEntry("lead-v", "lead", "v"), LexicalEntry("teacher-n", "teacher", "n")],
        senses=[
            LexicalSense("lead-manage", None, "lead-v", "lead", "v", "lead-manage"),
            LexicalSense("lead-metal", None, "lead-v", "lead", "v", "lead-metal"),
            LexicalSense("teacher-agent", None, "teacher-n", "teacher", "n", "teacher-syn"),
        ],
        synsets=[
            WordNetSynset("lead-manage", "v", "i1", ("direct a team",), (), ()),
            WordNetSynset("lead-metal", "v", "i2", ("a soft heavy metal",), (), ()),
            WordNetSynset("teacher-syn", "n", "i3", ("a person who teaches",), (), ()),
        ],
        relations=[WordNetRelation("teacher-agent", "lead-manage", "agent", "sense", "sense")],
    )
    train = [
        WordSenseExample(
            document_id=f"metal-{i}", genre="learned", sentence_id=f"metal-{i}-s1",
            token_index=1, lemma="lead", part_of_speech="v", gold_synset_id="lead-metal",
            context_terms=(), context_features=(),
        ) for i in range(6)
    ] + [
        WordSenseExample(
            document_id="manager-0", genre="learned", sentence_id="manager-0-s1",
            token_index=1, lemma="lead", part_of_speech="v", gold_synset_id="lead-manage",
            context_terms=(), context_features=(),
        )
    ]
    model = SparseSenseDisambiguator()
    model.fit(train, graph)
    sample = WordSenseExample(
        document_id="test", genre="learned", sentence_id="test-s1",
        token_index=1, lemma="lead", part_of_speech="v", gold_synset_id="lead-manage",
        context_terms=(), context_features=("vrel:subj:teacher", "vrel:voice:active_or_unknown"),
    )
    common = dict(
        method="contextual_log_odds", feature_alpha=0.25, prior_weight=0.05,
        context_scale=0.0, word_weight=0.0, position_weight=0.0, pos_weight=0.0,
        wide_context_weight=0.0, syntactic_weight=0.0, semantic_weight=0.0,
    )
    baseline = model.predict(sample, graph, **common, role_relation_weight=0.0)
    role_aware = model.predict(sample, graph, **common, role_relation_weight=2.0)
    assert baseline.top_synset_id == "lead-metal"
    assert role_aware.top_synset_id == "lead-manage"



def test_verb_frame_skips_prepositional_object_when_selecting_subject_head():
    lemmas = ["the", "manager", "of", "the", "bank", "approve", "the", "loan", "from", "the", "office"]
    tags = ["DT", "NN", "IN", "DT", "NN", "VBD", "DT", "NN", "IN", "DT", "NN"]
    _, features = _context_for_token(lemmas, tags, target_index=5, window=5)

    assert "vrel:subj:manager" in features
    assert "vrel:subj:bank" not in features
    assert "vrel:obj:loan" in features
    assert "vrel:obl:from:office" in features


def test_verb_role_index_supports_synset_edges_inverse_names_and_ambiguous_nouns():
    graph = WordNetLexicalGraph(
        version="2026", license="CC BY 4.0",
        entries=[
            LexicalEntry("lead-v", "lead", "v"),
            LexicalEntry("teacher-n", "teacher", "n"),
            LexicalEntry("educator-n", "educator", "n"),
        ],
        senses=[
            LexicalSense("lead-manage", None, "lead-v", "lead", "v", "lead-manage"),
            LexicalSense("lead-metal", None, "lead-v", "lead", "v", "lead-metal"),
            LexicalSense("teacher-agent", None, "teacher-n", "teacher", "n", "teacher-person"),
            LexicalSense("teacher-profession", None, "teacher-n", "teacher", "n", "teacher-role"),
            LexicalSense("educator-agent", None, "educator-n", "educator", "n", "educator-person"),
        ],
        synsets=[
            WordNetSynset("lead-manage", "v", "i1", ("direct a team",), (), ()),
            WordNetSynset("lead-metal", "v", "i2", ("a soft heavy metal",), (), ()),
            WordNetSynset("teacher-person", "n", "i3", ("a person who teaches",), (), ()),
            WordNetSynset("teacher-role", "n", "i4", ("the occupation of teaching",), (), ()),
            WordNetSynset("educator-person", "n", "i5", ("a person who teaches",), (), ()),
        ],
        relations=[
            WordNetRelation("teacher-person", "lead-manage", "agent", "synset", "synset"),
            WordNetRelation("lead-manage", "educator-person", "involved_agent", "synset", "synset"),
        ],
    )
    example = WordSenseExample(
        document_id="role-synset", genre="learned", sentence_id="role-synset-s1",
        token_index=1, lemma="lead", part_of_speech="v",
        gold_synset_id="lead-manage", context_terms=(),
        context_features=("vrel:subj:teacher", "vrel:voice:active_or_unknown"),
    )
    scores = _verb_role_relation_scores(graph, example)
    assert scores["lead-manage"] > scores["lead-metal"]
    assert scores["lead-metal"] == 0.0
    stats = graph._wise_verb_role_relation_stats
    assert stats["indexed_edges"] == 2
    assert stats["by_level"] == {"synset": 2}
    assert stats["by_direction"] == {"noun_to_verb": 1, "verb_to_noun": 1}


def test_verb_role_index_keeps_sense_level_compatibility_and_source_direction():
    graph = WordNetLexicalGraph(
        version="2026", license="CC BY 4.0",
        entries=[LexicalEntry("run-v", "run", "v"), LexicalEntry("harbour-n", "harbour", "n")],
        senses=[
            LexicalSense("run-sense", None, "run-v", "run", "v", "run-syn"),
            LexicalSense("harbour-sense", None, "harbour-n", "harbour", "n", "harbour-syn"),
        ],
        synsets=[
            WordNetSynset("run-syn", "v", "i1", ("move",), (), ()),
            WordNetSynset("harbour-syn", "n", "i2", ("port",), (), ()),
        ],
        relations=[WordNetRelation("harbour-sense", "run-sense", "source_direction", "sense", "sense")],
    )
    example = WordSenseExample(
        document_id="source-direction", genre="learned", sentence_id="source-direction-s1",
        token_index=1, lemma="run", part_of_speech="v", gold_synset_id="run-syn",
        context_terms=(), context_features=("vrel:obl:from:harbour",),
    )
    assert _verb_role_relation_scores(graph, example)["run-syn"] == 1.0
    assert graph._wise_verb_role_relation_stats["by_level"] == {"sense": 1}


def test_verb_role_matching_uses_more_strongly_discounted_second_hop_hypernyms():
    graph = WordNetLexicalGraph(
        version="2026", license="CC BY 4.0",
        entries=[
            LexicalEntry("cook-v", "cook", "v"),
            LexicalEntry("chef-n", "chef", "n"),
            LexicalEntry("professional-n", "professional", "n"),
            LexicalEntry("worker-n", "worker", "n"),
        ],
        senses=[
            LexicalSense("cook-prepare", None, "cook-v", "cook", "v", "cook-prepare"),
            LexicalSense("cook-heat", None, "cook-v", "cook", "v", "cook-heat"),
            LexicalSense("chef-person", None, "chef-n", "chef", "n", "chef-person"),
            LexicalSense("professional-person", None, "professional-n", "professional", "n", "professional-person"),
            LexicalSense("worker-person", None, "worker-n", "worker", "n", "worker-person"),
        ],
        synsets=[
            WordNetSynset("cook-prepare", "v", "i1", ("prepare food",), (), ()),
            WordNetSynset("cook-heat", "v", "i2", ("apply heat",), (), ()),
            WordNetSynset("chef-person", "n", "i3", ("a professional cook",), (), ()),
            WordNetSynset("professional-person", "n", "i4", ("a trained person",), (), ()),
            WordNetSynset("worker-person", "n", "i5", ("a person who works",), (), ()),
        ],
        relations=[
            WordNetRelation("cook-prepare", "worker-person", "agent", "sense", "sense"),
            WordNetRelation("chef-person", "professional-person", "hypernym", "synset", "synset"),
            WordNetRelation("professional-person", "worker-person", "hypernym", "synset", "synset"),
        ],
    )
    example = WordSenseExample(
        document_id="second-hop-role", genre="learned", sentence_id="second-hop-role-s1",
        token_index=1, lemma="cook", part_of_speech="v", gold_synset_id="cook-prepare",
        context_terms=(), context_features=("vrel:subj:chef", "vrel:voice:active_or_unknown"),
    )
    scores = _verb_role_relation_scores(graph, example)
    assert scores["cook-prepare"] == pytest.approx(0.18)
    assert scores["cook-heat"] == 0.0



def test_verb_role_matching_uses_discounted_one_hop_noun_hypernyms():
    graph = WordNetLexicalGraph(
        version="2026", license="CC BY 4.0",
        entries=[
            LexicalEntry("cook-v", "cook", "v"),
            LexicalEntry("chef-n", "chef", "n"),
            LexicalEntry("professional-n", "professional", "n"),
        ],
        senses=[
            LexicalSense("cook-prepare", None, "cook-v", "cook", "v", "cook-prepare"),
            LexicalSense("cook-heat", None, "cook-v", "cook", "v", "cook-heat"),
            LexicalSense("chef-person", None, "chef-n", "chef", "n", "chef-person"),
            LexicalSense("professional-person", None, "professional-n", "professional", "n", "professional-person"),
        ],
        synsets=[
            WordNetSynset("cook-prepare", "v", "i1", ("prepare food",), (), ()),
            WordNetSynset("cook-heat", "v", "i2", ("apply heat",), (), ()),
            WordNetSynset("chef-person", "n", "i3", ("a professional cook",), (), ()),
            WordNetSynset("professional-person", "n", "i4", ("a trained person",), (), ()),
        ],
        relations=[
            WordNetRelation("cook-prepare", "professional-person", "agent", "sense", "sense"),
            WordNetRelation("chef-person", "professional-person", "hypernym", "synset", "synset"),
        ],
    )
    example = WordSenseExample(
        document_id="hypernym-role", genre="learned", sentence_id="hypernym-role-s1",
        token_index=1, lemma="cook", part_of_speech="v", gold_synset_id="cook-prepare",
        context_terms=(), context_features=("vrel:subj:chef", "vrel:voice:active_or_unknown"),
    )
    scores = _verb_role_relation_scores(graph, example)
    assert scores["cook-prepare"] == pytest.approx(0.35)
    assert scores["cook-heat"] == 0.0



def test_missing_wordnet_role_link_does_not_dilute_supported_participant():
    graph = WordNetLexicalGraph(
        version="2026", license="CC BY 4.0",
        entries=[
            LexicalEntry("cook-v", "cook", "v"),
            LexicalEntry("chef-n", "chef", "n"),
            LexicalEntry("meal-n", "meal", "n"),
        ],
        senses=[
            LexicalSense("cook-prepare", None, "cook-v", "cook", "v", "cook-prepare"),
            LexicalSense("cook-heat", None, "cook-v", "cook", "v", "cook-heat"),
            LexicalSense("chef-agent", None, "chef-n", "chef", "n", "chef-person"),
            LexicalSense("meal-object", None, "meal-n", "meal", "n", "meal-food"),
        ],
        synsets=[
            WordNetSynset("cook-prepare", "v", "i1", ("prepare food",), (), ()),
            WordNetSynset("cook-heat", "v", "i2", ("apply heat",), (), ()),
            WordNetSynset("chef-person", "n", "i3", ("a professional cook",), (), ()),
            WordNetSynset("meal-food", "n", "i4", ("food served at a meal",), (), ()),
        ],
        relations=[
            WordNetRelation("cook-prepare", "chef-agent", "agent", "sense", "sense"),
        ],
    )
    example = WordSenseExample(
        document_id="role-neutrality", genre="learned", sentence_id="role-neutrality-s1",
        token_index=1, lemma="cook", part_of_speech="v", gold_synset_id="cook-prepare",
        context_terms=(),
        context_features=(
            "vrel:subj:chef",
            "vrel:obj:meal",
            "vrel:voice:active_or_unknown",
        ),
    )
    scores = _verb_role_relation_scores(graph, example)
    assert scores["cook-prepare"] == 1.0
    assert scores["cook-heat"] == 0.0



def test_word_sense_prediction_maps_to_non_executable_semantic_frame():
    prediction = SensePrediction(
        "contextual_log_odds", "run", "v", "run-manage",
        (("run-manage", 0.8), ("run-motion", 0.2)),
        0.8, "ranked_candidates",
    )
    frame = SemanticFrame.from_word_sense_prediction(
        prediction,
        source="wise-n-wsd",
        calibrated_confidence=0.94,
        acceptance_threshold=0.90,
        surface="runs",
        start=4,
        end=8,
    )
    assert frame.task_schema == WORD_SENSE_PREDICTION_SCHEMA
    assert frame.executable is False
    assert frame.confidence == 0.94
    assert frame.task["accepted"] is True
    assert frame.task["acceptance_threshold"] == 0.90
    assert frame.task["ranked_synsets"][0]["synset_id"] == "run-manage"
    assert frame.evidence[0].label == "word_sense:run:run-manage"
    restored = SemanticFrame.from_dict(frame.to_dict())
    assert restored.to_dict() == frame.to_dict()
    assert restored.executable is False


def test_unaccepted_word_sense_remains_unresolved_and_unexecutable():
    prediction = SensePrediction(
        "contextual_log_odds", "bank", "n", "bank-river",
        (("bank-river", 0.55), ("bank-finance", 0.45)),
        0.55, "ranked_candidates",
    )
    frame = SemanticFrame.from_word_sense_prediction(
        prediction,
        source="wise-n-wsd",
        calibrated_confidence=0.72,
        acceptance_threshold=0.80,
        surface="bank",
        start=10,
        end=14,
    )
    assert frame.executable is False
    assert frame.confidence == 0.0
    assert not frame.evidence
    assert frame.unresolved[0].reason == "below_calibrated_acceptance_threshold"


def test_word_sense_frame_rejects_uncalibrated_acceptance_and_unsorted_candidates():
    prediction = SensePrediction(
        "contextual_log_odds", "bank", "n", "bank-finance",
        (("bank-finance", 0.7), ("bank-river", 0.3)),
        0.7, "ranked_candidates",
    )
    frame_without_threshold = SemanticFrame.from_word_sense_prediction(
        prediction,
        "wise-n-wsd",
        calibrated_confidence=0.99,
    )
    assert frame_without_threshold.task["accepted"] is False
    assert frame_without_threshold.executable is False

    below_threshold = SemanticFrame.from_word_sense_prediction(
        prediction,
        "wise-n-wsd",
        calibrated_confidence=0.89,
        acceptance_threshold=0.90,
    )
    assert below_threshold.task["accepted"] is False
    assert below_threshold.executable is False

    invalid_task = {
        "schema": WORD_SENSE_PREDICTION_SCHEMA,
        "lemma": "bank",
        "part_of_speech": "n",
        "method": "contextual_log_odds",
        "top_synset_id": "bank-finance",
        "ranked_synsets": [
            {"synset_id": "bank-finance", "score": 0.3},
            {"synset_id": "bank-river", "score": 0.7},
        ],
        "status": "ranked_candidates",
        "accepted": True,
        "calibrated_confidence": 0.95,
        "acceptance_threshold": None,
    }
    try:
        SemanticFrame(task=invalid_task, source="test", confidence=0.0)
    except ValueError as error:
        assert (
            "acceptance threshold" in str(error)
            or "descending score" in str(error)
        )
    else:
        raise AssertionError("invalid word-sense acceptance or ranking was accepted")


def test_batched_pos_correctness_probabilities_matches_full_batch():
    calibrator = PartOfSpeechCorrectnessCalibrator(minimum_examples=2)
    features = [
        (0.1, 0.2), (0.2, 0.7), (0.8, 0.1),
        (0.9, 0.8), (0.3, 0.4), (0.7, 0.6),
    ]
    labels = [0, 0, 1, 1, 0, 1]
    tags = ["n", "n", "v", "v", "a", "a"]
    examples = [
        WordSenseExample(
            document_id=f"batch-{i}", genre="learned",
            sentence_id=f"batch-{i}-s1", token_index=0,
            lemma="test", part_of_speech=tag, gold_synset_id="sense",
            context_terms=(), context_features=(),
        )
        for i, tag in enumerate(tags)
    ]
    calibrator.fit(features, labels, tags)
    expected = calibrator.predict_proba(features, tags, tree_weight=0.25)
    actual = _batched_pos_correctness_probabilities(
        calibrator, features, examples, tree_weight=0.25, batch_size=2
    )
    assert actual == expected


def test_batched_pos_correctness_probabilities_rejects_bad_shapes():
    calibrator = PartOfSpeechCorrectnessCalibrator()
    example = WordSenseExample(
        document_id="batch", genre="learned", sentence_id="batch-s1",
        token_index=0, lemma="test", part_of_speech="n",
        gold_synset_id="sense", context_terms=(), context_features=(),
    )
    try:
        _batched_pos_correctness_probabilities(
            calibrator, [(0.1,)], [], tree_weight=0.5
        )
    except ValueError as error:
        assert str(error) == "calibration features and examples must be aligned"
    else:
        raise AssertionError("expected alignment mismatch to be rejected")
    try:
        _batched_pos_correctness_probabilities(
            calibrator, [(0.1,)], [example], tree_weight=0.5, batch_size=0
        )
    except ValueError as error:
        assert str(error) == "batch_size must be positive"
    else:
        raise AssertionError("expected non-positive batch size to be rejected")



def test_sparse_sense_model_compact_roundtrip_preserves_predictions():
    graph = _graph()
    train = [
        _example(f"finance-{i}", "press_reportage", "finance",
                 ["w:deposit", "w:loan"], ["deposit", "loan"])
        for i in range(5)
    ] + [
        _example(f"river-{i}", "fiction_general", "river",
                 ["w:water", "w:shore"], ["water", "shore"])
        for i in range(3)
    ]
    model = SparseSenseDisambiguator()
    model.fit(train, graph)
    payload = model.to_compact_dict()
    restored = SparseSenseDisambiguator.from_compact_dict(payload)
    sample = _example(
        "heldout-river", "learned", "river",
        ["w:water", "w:shore"], ["water", "shore"],
    )
    original = model.predict(sample, graph, method="contextual_log_odds")
    loaded = restored.predict(sample, graph, method="contextual_log_odds")
    assert loaded.ranked_synsets == original.ranked_synsets
    assert restored.fit_stats == model.fit_stats
    assert "finance-0" not in repr(payload)


def test_sparse_sense_model_compact_loader_rejects_corrupt_counts():
    model = SparseSenseDisambiguator()
    payload = model.to_compact_dict()
    payload["sense_counts"] = [["bank", "n", [["finance", 0]]]]
    with pytest.raises(ValueError, match="count entry"):
        SparseSenseDisambiguator.from_compact_dict(payload)
