from __future__ import annotations

from dataclasses import replace

import pytest

from wise_n.linguistic_analysis_v15 import MorphemeRuleLearner, parse_conllu
from wise_n.linguistic_transfer_v17 import EnglishLinguisticTransfer
from wise_n.semantic_training import (
    CuratedSemanticAnnotation,
    CurriculumSampler,
    SemanticTrainingExample,
    TrainingSignal,
    build_curated_semantic_examples,
    build_ud_linguistic_examples,
    build_ud_morphology_examples,
    build_word_sense_training_examples,
    build_wordnet_lexical_examples,
    build_wordnet_relation_examples,
    evaluate_word_sense_model,
    fit_linguistic_transfer,
    fit_morphology_learner,
    fit_word_sense_disambiguator,
    run_sample_efficiency_curve,
    compare_adaptive_to_random_on_semcor,
    compare_sample_efficiency,
    sense_model_signals,
)
from wise_n.semantic_training.trainer import _expected_information_gain, _select_active_batch
from wise_n.word_sense_v16 import (
    SensePrediction,
    SparseSenseDisambiguator,
    WordSenseExample,
    document_split,
)
from wise_n.wordnet_semantics_v15 import (
    LexicalEntry,
    LexicalSense,
    WordNetLexicalGraph,
    WordNetRelation,
    WordNetSynset,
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
            WordNetSynset("institution", "n", "i3", ("an organisation",), (), ()),
        ],
        relations=[
            WordNetRelation("finance", "institution", "hypernym", "synset", "synset"),
            WordNetRelation("bank-finance", "depository-sense", "derivation", "sense", "sense"),
        ],
    )


def _doc_ids(split: str, count: int, genre: str = "news"):
    result = []
    for index in range(10000):
        value = f"{split}-document-{index}"
        if document_split(value, genre) == split:
            result.append(value)
            if len(result) == count:
                return result
    raise AssertionError(f"could not find {count} documents assigned to {split}")


def _sense_example(document_id: str, label: str, genre: str = "news"):
    finance = label == "finance"
    terms = ("money", "loan", "deposit") if finance else ("river", "water", "shore")
    return WordSenseExample(
        document_id=document_id,
        genre=genre,
        sentence_id="sentence-1",
        token_index=1,
        lemma="bank",
        part_of_speech="n",
        gold_synset_id=label,
        context_terms=terms,
        context_features=tuple(f"w:{term}" for term in terms)
        + (("R1:money",) if finance else ("R1:river",)),
    )


def _semcor_items(split: str, count: int):
    docs = _doc_ids(split, count)
    rows = []
    for index, doc in enumerate(docs):
        label = "finance" if index % 2 == 0 else "river"
        rows.append(_sense_example(doc, label))
    return rows


def _manual_item(
    example_id: str,
    *,
    objective: str = "sense_discrimination",
    split: str = "train",
    lemma: str = "bank",
    candidates: tuple[str, ...] = ("finance", "river"),
    payload=None,
):
    return SemanticTrainingExample(
        example_id=example_id,
        objective=objective,
        input_text=f"lemma={lemma}",
        target=candidates[0] if objective == "sense_discrimination" else "label",
        candidates=candidates,
        source="fixture",
        source_ref=f"fixture/{example_id}",
        split=split,
        metadata=tuple(sorted((("lemma", lemma), ("pos", "n")))),
        payload=payload,
    )


def test_semcor_builder_preserves_document_split_and_label_provenance():
    graph = _graph()
    rows = _semcor_items("dev", 2) + _semcor_items("train", 3)
    built = build_word_sense_training_examples(rows, graph)
    assert len(built) == len(rows)
    assert {item.split for item in built} == {"train", "dev"}
    assert all(item.source == "Global WordNet SemCor" for item in built)
    assert all(item.target in item.candidates for item in built)
    assert all(item.payload is not None for item in built)
    assert all("document_id" in item.metadata_map for item in built)


def test_semcor_example_ids_do_not_encode_gold_sense_labels():
    graph = _graph()
    source = _semcor_items("train", 1)[0]
    alternative = replace(
        source,
        gold_synset_id="river" if source.gold_synset_id == "finance" else "finance",
    )
    first = build_word_sense_training_examples([source], graph)[0]
    second = build_word_sense_training_examples([alternative], graph)[0]
    assert first.example_id == second.example_id
    assert first.target != second.target


def test_curriculum_diversifies_predicted_senses_without_reading_gold_targets():
    graph = _graph()
    training = build_word_sense_training_examples(
        _semcor_items("train", 12), graph
    )
    signals = {
        item.example_id: TrainingSignal(
            uncertainty=0.8,
            predicted_sense=(
                "finance" if item.payload.context_terms[0] == "money" else "river"
            ),
        )
        for item in training
    }
    sampler = CurriculumSampler()
    selected = sampler.select(training, budget=2, signals=signals)
    relabelled = tuple(
        replace(item, target="river" if item.target == "finance" else "finance")
        for item in training
    )
    selected_after_relabelling = sampler.select(
        relabelled, budget=2, signals=signals
    )
    assert [item.example_id for item in selected] == [
        item.example_id for item in selected_after_relabelling
    ]
    assert len({signals[item.example_id].predicted_sense for item in selected}) == 2
    assert len({item.lemma_key for item in selected}) == 1


def test_active_ranked_batch_is_fast_label_free_and_deterministic():
    graph = _graph()
    training = build_word_sense_training_examples(
        _semcor_items("train", 12), graph
    )
    signals = {
        item.example_id: TrainingSignal(
            uncertainty=0.7 if index % 3 == 0 else 0.3,
            disagreement=0.8 if index % 2 == 0 else 0.0,
            novelty=0.5 if index % 4 == 0 else 0.0,
            predicted_sense="finance" if index % 2 == 0 else "river",
        )
        for index, item in enumerate(training)
    }
    first = _select_active_batch(training, signals, budget=5)
    second = _select_active_batch(training, signals, budget=5)
    relabelled = tuple(
        replace(
            item,
            target="river" if item.target == "finance" else "finance",
        )
        for item in training
    )
    after_relabelling = _select_active_batch(relabelled, signals, budget=5)
    assert [item.example_id for item in first] == [item.example_id for item in second]
    assert [item.example_id for item in first] == [
        item.example_id for item in after_relabelling
    ]


def test_semcor_gold_candidate_misses_are_kept_and_reported_not_filtered():
    graph = _graph()
    row = _sense_example(_doc_ids("train", 1)[0], "institution")
    items = build_word_sense_training_examples([row], graph)
    assert len(items) == 1
    assert items[0].candidate_count > 0
    assert items[0].target not in items[0].candidates

    model = SparseSenseDisambiguator()
    report = fit_word_sense_disambiguator(model, items, graph)
    assert report["selected_examples"] == 1
    assert report["training_annotations_seen"] == 1
    assert report["training_annotations_used"] == 0
    assert report["training_labels_not_in_wordnet_candidates"] == 1


def test_semcor_examples_without_any_candidate_inventory_are_preserved():
    graph = _graph()
    row = WordSenseExample(
        document_id=_doc_ids("train", 1)[0],
        genre="news",
        sentence_id="sentence-1",
        token_index=0,
        lemma="unlisted_lexeme",
        part_of_speech="n",
        gold_synset_id="not-in-wordnet",
        context_terms=("context",),
        context_features=("w:context",),
    )
    items = build_word_sense_training_examples([row], graph)
    assert len(items) == 1
    assert items[0].candidates == ()


def test_wordnet_builders_preserve_typed_positive_evidence_only():
    graph = _graph()
    lexical = build_wordnet_lexical_examples(graph)
    relations = build_wordnet_relation_examples(graph)
    bank = [item for item in lexical if item.metadata_map.get("lemma") == "bank"]
    assert len(bank) == 2
    assert all(item.target in item.candidates for item in bank)
    assert {item.target for item in relations} == {"hypernym", "derivation"}
    assert all(item.source == "Open English WordNet" for item in relations)
    assert all(item.metadata_map["level"] in {"sense", "synset"} for item in relations)


def test_wordnet_lexical_objectives_normalize_multiword_lemma_keys():
    graph = WordNetLexicalGraph(
        version="2026",
        license="CC BY 4.0",
        entries=[
            LexicalEntry("ice-underscore", "ice_cream", "n"),
            LexicalEntry("ice-space", "ice cream", "n"),
        ],
        senses=[
            LexicalSense("ice-sense-a", None, "ice-underscore", "ice_cream", "n", "ice-a"),
            LexicalSense("ice-sense-b", None, "ice-space", "ice cream", "n", "ice-b"),
        ],
        synsets=[
            WordNetSynset("ice-a", "n", "i-a", ("frozen dessert",), (), ()),
            WordNetSynset("ice-b", "n", "i-b", ("dessert made from frozen cream",), (), ()),
        ],
        relations=[],
    )
    items = build_wordnet_lexical_examples(graph)
    assert len(items) == 2
    assert all(item.candidates == ("ice-a", "ice-b") for item in items)


def test_curriculum_is_deterministic_balanced_and_train_only():
    sampler = CurriculumSampler()
    items = (
        _manual_item("a", lemma="bank"),
        _manual_item("b", lemma="river"),
        _manual_item("c", objective="lexical_relation", candidates=("hypernym",)),
        _manual_item("d", objective="morphological_analysis", candidates=()),
    )
    first = sampler.select(items, budget=3)
    second = sampler.select(items, budget=3)
    assert [item.example_id for item in first] == [item.example_id for item in second]
    assert len({item.objective for item in first}) == 3
    with pytest.raises(ValueError, match="training examples only"):
        sampler.select(items + (_manual_item("dev", split="dev"),), budget=2)


def test_curriculum_uses_external_disagreement_and_error_signals():
    sampler = CurriculumSampler()
    easy = _manual_item("easy")
    hard = _manual_item("hard")
    signals = {
        easy.example_id: TrainingSignal(uncertainty=0.0),
        hard.example_id: TrainingSignal(
            uncertainty=0.8, disagreement=1.0, error=1.0, novelty=0.5
        ),
    }
    assert sampler.select((easy, hard), budget=1, signals=signals)[0].example_id == "hard"


def test_sense_model_signals_use_predictions_not_gold_labels():
    graph = _graph()
    row = _semcor_items("train", 1)[0]
    item = build_word_sense_training_examples([row], graph)[0]

    def predicts(label, top_score, second_label, second_score, raw_confidence):
        def predict(example, lexical_graph):
            assert example.gold_synset_id == ""
            return SensePrediction(
                "fixture", example.lemma, example.part_of_speech, label,
                ((label, top_score), (second_label, second_score)),
                raw_confidence, "fixture",
            )
        return predict

    signals = sense_model_signals(
        [item],
        graph,
        [
            predicts("finance", 0.8, "river", 0.2, 0.99),
            predicts("river", 0.6, "finance", 0.4, 0.01),
        ],
    )
    signal = signals[item.example_id]
    assert signal.disagreement == pytest.approx(0.5)
    assert signal.predicted_sense == "finance"
    # Ranking ambiguity is 0.4 and 0.8; raw confidence values are ignored.
    assert signal.uncertainty == pytest.approx(0.6)


def test_wsd_training_fits_only_train_documents_and_rejects_split_leakage():
    graph = _graph()
    train_items = build_word_sense_training_examples(_semcor_items("train", 8), graph)
    model = SparseSenseDisambiguator()
    report = fit_word_sense_disambiguator(model, train_items, graph, budget=4)
    assert report["selected_examples"] == 4
    assert report["training_annotations_used"] == 4
    assert report["heldout_documents_used_for_fit"] is False

    dev_item = build_word_sense_training_examples(_semcor_items("dev", 1), graph)
    with pytest.raises(ValueError, match="expected 'train'"):
        fit_word_sense_disambiguator(SparseSenseDisambiguator(), dev_item, graph)


def test_evaluation_is_frozen_and_requires_the_declared_holdout_split():
    graph = _graph()
    train = build_word_sense_training_examples(_semcor_items("train", 12), graph)
    dev = build_word_sense_training_examples(_semcor_items("dev", 6), graph)
    model = SparseSenseDisambiguator()
    fit_word_sense_disambiguator(model, train, graph)
    report = evaluate_word_sense_model(model, dev, graph)
    assert report["split"] == "dev"
    assert report["model_fitted_during_evaluation"] is False
    assert set(report["methods"]) == {"mfs", "gloss_overlap", "contextual_nb"}
    with pytest.raises(ValueError, match="expected 'dev'"):
        evaluate_word_sense_model(model, train, graph)


def test_learning_curve_reports_sample_efficiency_without_test_data():
    graph = _graph()
    train = build_word_sense_training_examples(_semcor_items("train", 12), graph)
    dev = build_word_sense_training_examples(_semcor_items("dev", 6), graph)
    report = run_sample_efficiency_curve(train, dev, graph, budgets=(2, 4, 8))
    assert [row["requested_budget"] for row in report["budgets"]] == [2, 4, 8]
    assert report["test_split_used"] is False
    assert report["semcor_reloaded_per_budget"] is False
    assert report["wordnet_reloaded_per_budget"] is False
    assert all("contextual_nb_delta_vs_mfs" in row for row in report["budgets"])


def test_random_sample_efficiency_baseline_is_seeded_nested_and_comparable():
    graph = _graph()
    train = build_word_sense_training_examples(_semcor_items("train", 12), graph)
    dev = build_word_sense_training_examples(_semcor_items("dev", 6), graph)
    first = run_sample_efficiency_curve(
        train, dev, graph, budgets=(2, 4, 8), selection_policy="random", seed=19
    )
    second = run_sample_efficiency_curve(
        train, dev, graph, budgets=(2, 4, 8), selection_policy="random", seed=19
    )
    first_ids = [row["selected_example_ids"] for row in first["budgets"]]
    second_ids = [row["selected_example_ids"] for row in second["budgets"]]
    assert first_ids == second_ids
    assert first_ids[0] == first_ids[1][:2]
    assert first_ids[1] == first_ids[2][:4]
    assert first["selection_policy"] == "random"
    assert first["test_split_used"] is False
    assert first["budgets"][0]["selected_examples"] == 2
    assert first["budgets"][1]["selected_examples"] == 4
    assert first["budgets"][2]["selected_examples"] == 8

    comparison = compare_sample_efficiency(
        train, dev, graph, budgets=(2, 4), random_seeds=(3, 7)
    )
    assert comparison["same_training_and_development_splits"] is True
    assert comparison["heldout_test_split_used"] is False
    assert comparison["adaptive_curriculum"]["selection_policy"] == "curriculum"
    assert set(comparison["random_baselines"]) == {"3", "7"}


def test_iterative_adaptive_sampling_matches_random_on_one_frozen_document_split():
    graph = _graph()
    train = build_word_sense_training_examples(_semcor_items("train", 8), graph)
    dev = build_word_sense_training_examples(_semcor_items("dev", 4), graph)
    test = build_word_sense_training_examples(_semcor_items("test", 4), graph)
    report = compare_adaptive_to_random_on_semcor(
        train,
        dev,
        test,
        graph,
        budgets=(2, 4, 8),
        random_seeds=(3, 7),
        primary_budget=4,
        test_budgets=(4, 8),
    )
    assert report["selection_policy"]["gold_labels_used_in_selection"] is False
    assert report["selection_policy"]["query_predictions_have_gold_labels_removed"] is True
    assert report["selection_policy"]["shared_bootstrap_per_seed"] is True
    assert report["protocol"]["test_used_for_selection_or_tuning"] is False
    assert report["dataset"]["no_document_overlap"] is True
    for result in report["per_seed"].values():
        assert [row["selected_examples"] for row in result["adaptive"]] == [2, 4, 8]
        assert [row["selected_examples"] for row in result["random"]] == [2, 4, 8]
        assert result["adaptive"][0]["development"] == result["random"][0]["development"]
        assert "frozen_test" not in result["adaptive"][0]
        assert "frozen_test" in result["adaptive"][1]
        assert "frozen_test" in result["adaptive"][2]
    assert len(report["paired_test_deltas"]) == 2 * 2 * 3
    assert all(row["seeds"] == 2 for row in report["paired_test_summary"])


def test_ud_builders_feed_morphology_and_linguistic_transfer():
    conllu = (
        "1\tdogs\tdog\tNOUN\tNNS\tNumber=Plur\t2\tnsubj\t_\t_\n"
        "2\tchase\tchase\tVERB\tVBP\tTense=Pres\t0\troot\t_\t_\n"
        "3\tcats\tcat\tNOUN\tNNS\tNumber=Plur\t2\tobj\t_\t_\n"
    )
    sentences = parse_conllu(conllu)
    morphology_items = build_ud_morphology_examples(
        sentences, source="UD English EWT", source_revision="fixture-rev"
    )
    learner = MorphemeRuleLearner(min_support=1, min_confidence=0.6, min_margin=0.0)
    morph_report = fit_morphology_learner(learner, morphology_items)
    assert morph_report["selected_examples"] == 2
    assert learner.observation_count == 2

    structure_items = build_ud_linguistic_examples(
        sentences,
        source="UD English EWT",
        source_revision="fixture-rev",
    )
    transfer = EnglishLinguisticTransfer()
    transfer_report = fit_linguistic_transfer(transfer, structure_items)
    assert transfer_report["unique_sentences_fitted"] == 1
    assert transfer.training_sentences == 1
    assert transfer.training_tokens == 3


def test_curated_tasks_require_explicit_review_and_keep_separate_objectives():
    annotation = CuratedSemanticAnnotation(
        objective="semantic_scale_ordering",
        input_text="Compare cold and hot on temperature.",
        target="hot",
        candidates=("cold", "hot"),
        source="curated English scale set",
        source_ref="scale-set/item-1",
        reviewer="two-reviewer-adjudication",
    )
    item = build_curated_semantic_examples([annotation])[0]
    assert item.objective == "semantic_scale_ordering"
    assert item.source_ref == "scale-set/item-1"
    assert item.metadata_map["reviewer"] == "two-reviewer-adjudication"

    with pytest.raises(ValueError, match="reviewer"):
        CuratedSemanticAnnotation(
            objective="compositional_semantics",
            input_text="The student opened the door.",
            target="event:open(agent=student,patient=door)",
            candidates=(),
            source="curated",
            source_ref="curated/1",
            reviewer="",
        )


def test_active_batch_can_trade_unseen_novelty_for_known_lemma_revisits():
    pool = (
        _manual_item("seen-bank", lemma="bank"),
        _manual_item("unseen-shore", lemma="shore"),
    )
    signals = {
        "seen-bank": TrainingSignal(
            uncertainty=0.5, disagreement=0.4, novelty=0.0,
            predicted_sense="finance",
        ),
        "unseen-shore": TrainingSignal(
            uncertainty=0.5, disagreement=0.4, novelty=1.0,
            predicted_sense="shore",
        ),
    }
    selected = _select_active_batch(
        pool,
        signals,
        budget=1,
        novelty_weight=0.0,
        target_diversity_weight=0.0,
        known_lemma_support_weight=0.25,
        lemma_rarity_weight=0.0,
        known_lemma_keys={("bank", "n")},
    )
    assert [item.example_id for item in selected] == ["seen-bank"]


def test_active_batch_policy_weights_are_bounded():
    item = _manual_item("one", lemma="bank")
    with pytest.raises(ValueError, match="weights must be between 0 and 1"):
        _select_active_batch(
            (item,),
            {},
            budget=1,
            novelty_weight=1.1,
        )


def test_known_lemma_revisit_matches_normalized_word_sense_key():
    pool = (_manual_item("seen-bank", lemma="BANK"),)
    selected = _select_active_batch(
        pool,
        {},
        budget=1,
        novelty_weight=0.0,
        target_diversity_weight=0.0,
        known_lemma_support_weight=0.25,
        lemma_rarity_weight=0.0,
        known_lemma_keys={("bank", "n")},
    )
    assert [item.example_id for item in selected] == ["seen-bank"]




def test_missing_predictor_ranking_is_not_misclassified_as_maximum_uncertainty():
    graph = _graph()
    item = build_word_sense_training_examples(_semcor_items("train", 1), graph)[0]

    def no_evidence(example, lexical_graph):
        return SensePrediction(
            "contextual_nb", example.lemma, example.part_of_speech,
            None, (), None, "no_training_examples",
        )

    def decisive_ranking(example, lexical_graph):
        return SensePrediction(
            "gloss_overlap", example.lemma, example.part_of_speech,
            "finance", (("finance", 1.0), ("river", 0.0)),
            None, "ranked",
        )

    signal = sense_model_signals(
        [item], graph, [no_evidence, decisive_ranking]
    )[item.example_id]
    assert signal.uncertainty == pytest.approx(0.0)
    # A missing predictor and a decisive predictor are a coverage disagreement,
    # not proof that the underlying sense ranking is ambiguous.
    assert signal.disagreement == pytest.approx(0.5)
    assert signal.predicted_sense == "finance"


def test_evidence_aware_selection_can_prioritize_uncertain_known_pairs():
    graph = _graph()
    known_payload = _semcor_items("train", 1)[0]
    model = SparseSenseDisambiguator()
    model.fit([known_payload], graph)

    known_item = _manual_item(
        "known-bank",
        lemma="bank",
        payload=known_payload,
    )
    unknown_payload = replace(known_payload, lemma="shore")
    unknown_item = _manual_item(
        "unknown-shore",
        lemma="shore",
        payload=unknown_payload,
    )
    signals = {
        "known-bank": TrainingSignal(
            uncertainty=0.9, disagreement=0.9, predicted_sense="finance"
        ),
        "unknown-shore": TrainingSignal(novelty=1.0),
    }
    selected = _select_active_batch(
        (unknown_item, known_item),
        signals,
        budget=1,
        novelty_weight=0.05,
        target_diversity_weight=0.05,
        known_lemma_support_weight=0.0,
        lemma_rarity_weight=0.0,
        uncertainty_weight=0.30,
        disagreement_weight=0.25,
        error_weight=0.0,
        pair_evidence_weight=0.10,
        sense_evidence_weight=0.15,
        context_evidence_weight=0.10,
        model=model,
        known_lemma_keys=model.training_keys,
    )
    assert [item.example_id for item in selected] == ["known-bank"]


def test_greedy_batch_selection_diminishes_duplicate_pair_and_context_evidence():
    _graph()
    rows = _semcor_items("train", 3)
    items = tuple(
        _manual_item(
            f"bank-{index}",
            lemma="bank",
            payload=replace(
                rows[index],
                context_terms=rows[0].context_terms,
                context_features=rows[0].context_features,
            ),
        )
        for index in range(3)
    )
    model = SparseSenseDisambiguator()
    signals = {
        item.example_id: TrainingSignal(
            uncertainty=0.5, predicted_sense="finance"
        )
        for item in items
    }
    trace = []
    selected = _select_active_batch(
        items,
        signals,
        budget=2,
        novelty_weight=0.05,
        target_diversity_weight=0.05,
        known_lemma_support_weight=0.0,
        lemma_rarity_weight=0.0,
        uncertainty_weight=0.30,
        disagreement_weight=0.25,
        error_weight=0.0,
        pair_evidence_weight=0.10,
        sense_evidence_weight=0.15,
        context_evidence_weight=0.10,
        model=model,
        selection_trace=trace,
    )
    assert len(selected) == 2
    assert trace[0]["pair_support_before"] == 0
    assert trace[1]["pair_support_before"] == 1
    assert trace[1]["context_feature_coverage"] > trace[0]["context_feature_coverage"]
    assert trace[1]["sense_evidence_deficit"] < trace[0]["sense_evidence_deficit"]


def test_expected_information_gain_is_label_free_and_bounded():
    graph = _graph()
    training_rows = _semcor_items("train", 10)
    items = build_word_sense_training_examples(training_rows, graph)
    model = SparseSenseDisambiguator()
    model.fit([item.payload for item in items[:8]], graph)
    query = replace(
        items[8],
        payload=replace(
            items[8].payload,
            context_terms=("money", "river"),
            context_features=("w:money", "w:river"),
        ),
    )
    value = _expected_information_gain(query, model)
    relabelled = replace(
        query,
        target="river" if query.target == "finance" else "finance",
    )
    relabelled_value = _expected_information_gain(
        relabelled, model
    )
    assert 0.0 < value <= 1.0
    assert relabelled_value == pytest.approx(value)


def test_controlled_repeat_fraction_reserves_slots_for_known_lemma_pos_pairs():
    graph = _graph()
    bootstrap_payload = _semcor_items("train", 1)[0]
    model = SparseSenseDisambiguator()
    model.fit([bootstrap_payload], graph)

    candidates = []
    for index in range(3):
        bank_payload = replace(
            _sense_example(_doc_ids("train", 4)[index], "finance"),
            context_terms=("money", "loan", f"context-{index}"),
        )
        depository_payload = replace(
            bank_payload,
            lemma="depository",
            context_terms=("money", "deposit", f"new-context-{index}"),
        )
        candidates.append(_manual_item(
            f"bank-{index}", lemma="bank", candidates=("finance", "river"),
            payload=bank_payload,
        ))
        candidates.append(_manual_item(
            f"depository-{index}", lemma="depository", candidates=("finance", "river"),
            payload=depository_payload,
        ))

    selected = _select_active_batch(
        tuple(candidates),
        {},
        budget=4,
        uncertainty_weight=0.0,
        disagreement_weight=0.0,
        error_weight=0.0,
        novelty_weight=0.0,
        target_diversity_weight=0.0,
        lemma_rarity_weight=0.0,
        expected_value_weight=0.0,
        repeat_fraction=0.5,
        model=model,
        graph=graph,
    )
    assert len(selected) == 4
    assert all(item.lemma_key == "bank/n" for item in selected[:2])
    assert sum(item.lemma_key == "bank/n" for item in selected[:2]) == 2
