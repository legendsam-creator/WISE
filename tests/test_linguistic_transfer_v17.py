from __future__ import annotations

from wise_n.linguistic_analysis_v15 import ConlluSentence, ConlluToken
from wise_n.linguistic_transfer_v17 import (
    EnglishLinguisticTransfer,
    LinguisticTransferAnalysis,
)
from wise_n.wordnet_semantics_v15 import (
    LexicalEntry,
    LexicalSense,
    WordNetLexicalGraph,
    WordNetSynset,
    WordNetRelation,
)


def _sentence(rows):
    return ConlluSentence(tuple(
        ConlluToken(index, form, lemma, upos, feats, head, relation)
        for index, (form, lemma, upos, feats, head, relation) in enumerate(rows, start=1)
    ))


def _training_sentences():
    return [
        _sentence([
            ("mechanics", "mechanic", "NOUN", "Number=Plur", 2, "nsubj"),
            ("repair", "repair", "VERB", "VerbForm=Fin", 0, "root"),
            ("engines", "engine", "NOUN", "Number=Plur", 2, "obj"),
            ("carefully", "carefully", "ADV", "_", 2, "advmod"),
        ]),
        _sentence([
            ("technicians", "technician", "NOUN", "Number=Plur", 2, "nsubj"),
            ("inspect", "inspect", "VERB", "VerbForm=Fin", 0, "root"),
            ("devices", "device", "NOUN", "Number=Plur", 2, "obj"),
            ("regularly", "regularly", "ADV", "_", 2, "advmod"),
        ]),
        _sentence([
            ("the", "the", "DET", "_", 2, "det"),
            ("laboratories", "laboratory", "NOUN", "Number=Plur", 3, "nsubj"),
            ("operate", "operate", "VERB", "VerbForm=Fin", 0, "root"),
            ("safely", "safely", "ADV", "_", 3, "advmod"),
        ]),
    ]


def test_transfer_learns_morphology_pos_and_argument_hypotheses():
    analyzer = EnglishLinguisticTransfer().fit(_training_sentences())
    result = analyzer.analyze("Mechanics repaired engines with tools.")
    by_surface = {token.surface.casefold(): token for token in result.tokens}
    assert by_surface["mechanics"].lemma == "mechanic"
    assert by_surface["repaired"].upos == "VERB"
    assert by_surface["engines"].lemma == "engine"
    relations = {item.relation for item in result.arguments}
    assert "nsubj" in relations
    assert "obj" in relations
    assert result.pos_coverage > 0.5
    assert any(feature.startswith("arg_nsubj") for feature in result.features)
    assert result.schema == "WISE.LinguisticTransfer.v1"


def test_argument_reasoning_frames_generalize_across_different_nouns():
    analyzer = EnglishLinguisticTransfer().fit(_training_sentences())
    first = analyzer.analyze("Mechanics repair engines.")
    second = analyzer.analyze("Technicians inspect devices.")

    first_features = set(first.features)
    second_features = set(second.features)
    assert "reason_frame_nsubj_verb_noun" in first_features
    assert "reason_frame_obj_verb_noun" in first_features
    assert "reason_frame_nsubj_verb_noun" in second_features
    assert "reason_frame_obj_verb_noun" in second_features
    assert "reason_predicate_repair_nsubj" in first_features
    assert "reason_predicate_inspect_nsubj" in second_features
    assert LinguisticTransferAnalysis.feature_family("reason_frame_nsubj_verb_noun") == "argument_reasoning"


def test_argument_reasoning_features_are_separately_ablated():
    analyzer = EnglishLinguisticTransfer().fit(_training_sentences())
    result = analyzer.analyze("Mechanics repair engines.")
    assert any(
        feature.startswith("reason_")
        for feature in result.features
    )
    assert any(feature.startswith("arg_") for feature in result.features)
    assert LinguisticTransferAnalysis.feature_family("arg_nsubj_repair_engine") == "argument_structure"


def test_unseen_domain_words_keep_conservative_unknown_pos_and_surface_lemma():
    analyzer = EnglishLinguisticTransfer().fit(_training_sentences())
    result = analyzer.analyze("Microreactors calibrate quantum transponders.")
    rows = {token.surface: token for token in result.tokens}
    assert rows["Microreactors"].lemma == "microreactor"
    assert rows["quantum"].lemma == "quantum"
    assert rows["calibrate"].upos == "X"
    assert rows["Microreactors"].upos in {"NOUN", "X"}
    assert result.text == "Microreactors calibrate quantum transponders."


def test_contextual_wordnet_grounding_adds_synonym_and_hypernym_features():
    graph = WordNetLexicalGraph(
        version="2026",
        license="CC BY 4.0",
        entries=[
            LexicalEntry("aircraft-n", "aircraft", "n"),
            LexicalEntry("plane-n", "plane", "n"),
            LexicalEntry("vehicle-n", "vehicle", "n"),
        ],
        senses=[
            LexicalSense("aircraft-sense", None, "aircraft-n", "aircraft", "n", "aircraft-synset"),
            LexicalSense("plane-sense", None, "plane-n", "plane", "n", "plane-synset"),
            LexicalSense("vehicle-sense", None, "vehicle-n", "vehicle", "n", "vehicle-synset"),
        ],
        synsets=[
            WordNetSynset("aircraft-synset", "n", "i1", ("a vehicle that can fly",), (), ("aircraft-n",)),
            WordNetSynset("plane-synset", "n", "i2", ("an aircraft that flies",), (), ("plane-n",)),
            WordNetSynset("vehicle-synset", "n", "i3", ("a conveyance used for transport",), (), ("vehicle-n",)),
        ],
        relations=[
            # A single related sense gives a typed, traceable taxonomy edge.
            WordNetRelation("plane-synset", "vehicle-synset", "hypernym", "synset", "synset")
        ],
    )
    analyzer = EnglishLinguisticTransfer(graph=graph).fit(_training_sentences())
    result = analyzer.analyze("The plane is a vehicle.")
    assert any(feature.startswith("wn_sense_plane") for feature in result.features)
    assert any(feature.startswith("wn_hypernym_vehicle") for feature in result.features)


def test_ambiguous_wordnet_senses_do_not_emit_unqualified_synonyms():
    graph = WordNetLexicalGraph(
        version="2026",
        license="CC BY 4.0",
        entries=[LexicalEntry("bank-n", "bank", "n")],
        senses=[
            LexicalSense("bank-finance", None, "bank-n", "bank", "n", "finance"),
            LexicalSense("bank-river", None, "bank-n", "bank", "n", "river"),
        ],
        synsets=[
            WordNetSynset("finance", "n", "i1", ("financial institution that lends money",), (), ("bank-n",)),
            WordNetSynset("river", "n", "i2", ("land beside a flowing river",), (), ("bank-n",)),
        ],
        relations=[],
    )
    analyzer = EnglishLinguisticTransfer(graph=graph).fit(_training_sentences())
    ambiguous = analyzer.analyze("The bank is nearby.")
    assert "wn_ambiguous_n_2" in ambiguous.features
    assert not any(feature.startswith("wn_synonym_") for feature in ambiguous.features)



def test_argument_hypotheses_connect_to_contextual_wordnet_role_evidence():
    graph = WordNetLexicalGraph(
        version="2026",
        license="CC BY 4.0",
        entries=[
            LexicalEntry("teach-v", "teach", "v"),
            LexicalEntry("teacher-n", "teacher", "n"),
        ],
        senses=[
            LexicalSense("teach-educate", None, "teach-v", "teach", "v", "teach-educate"),
            LexicalSense("teach-suggest", None, "teach-v", "teach", "v", "teach-suggest"),
            LexicalSense("teacher-agent", None, "teacher-n", "teacher", "n", "teacher-person"),
        ],
        synsets=[
            WordNetSynset("teach-educate", "v", "i1", ("a teacher instructs a class",), (), ("teach-v",)),
            WordNetSynset("teach-suggest", "v", "i2", ("to propose an idea",), (), ("teach-v",)),
            WordNetSynset("teacher-person", "n", "i3", ("a person who teaches students",), (), ("teacher-n",)),
        ],
        relations=[
            WordNetRelation(
                "teacher-agent", "teach-educate", "agent", "sense", "sense"
            )
        ],
    )
    training = _training_sentences() + [
        _sentence([
            ("teacher", "teacher", "NOUN", "_", 2, "nsubj"),
            ("teach", "teach", "VERB", "VerbForm=Fin", 0, "root"),
        ])
    ]
    analyzer = EnglishLinguisticTransfer(graph=graph).fit(training)
    result = analyzer.analyze("Teacher teach.")
    assert any(feature == "gram_nsubj" for feature in result.features)
    assert any(feature.startswith("role_candidate_agent") for feature in result.features)
    assert any(feature.startswith("role_context_grounded_agent") for feature in result.features)


def test_argument_reasoning_uses_one_hop_hypernym_for_role_candidates():
    graph = WordNetLexicalGraph(
        version="2026",
        license="CC BY 4.0",
        entries=[
            LexicalEntry("teach-v", "teach", "v"),
            LexicalEntry("teacher-n", "teacher", "n"),
            LexicalEntry("person-n", "person", "n"),
        ],
        senses=[
            LexicalSense("teach-sense", None, "teach-v", "teach", "v", "teach-synset"),
            LexicalSense("teacher-sense", None, "teacher-n", "teacher", "n", "teacher-synset"),
            LexicalSense("person-sense", None, "person-n", "person", "n", "person-synset"),
        ],
        synsets=[
            WordNetSynset("teach-synset", "v", "i1", ("to instruct",), (), ("teach-v",)),
            WordNetSynset("teacher-synset", "n", "i2", ("a person who teaches",), (), ("teacher-n",)),
            WordNetSynset("person-synset", "n", "i3", ("a human being",), (), ("person-n",)),
        ],
        relations=[
            WordNetRelation("teacher-synset", "person-synset", "hypernym", "synset", "synset"),
            WordNetRelation("person-sense", "teach-sense", "agent", "sense", "sense"),
        ],
    )
    training = _training_sentences() + [
        _sentence([
            ("teacher", "teacher", "NOUN", "_", 2, "nsubj"),
            ("teach", "teach", "VERB", "VerbForm=Fin", 0, "root"),
        ])
    ]
    analyzer = EnglishLinguisticTransfer(graph=graph).fit(training)
    result = analyzer.analyze("Teacher teach.")
    assert "reason_frame_nsubj_verb_noun" in result.features
    assert "role_candidate_agent" in result.features
    assert "reason_role_agent_nsubj_noun" in result.features
    assert "reason_role_depth_agent_1" in result.features
    assert "reason_role_context_grounded_agent_nsubj" in result.features


def test_training_and_analysis_reject_invalid_inputs():
    analyzer = EnglishLinguisticTransfer()
    try:
        analyzer.analyze(None)
    except TypeError:
        pass
    else:
        raise AssertionError("non-text analysis input was accepted")
    try:
        analyzer.fit([])
    except ValueError:
        pass
    else:
        raise AssertionError("empty training data was accepted")


def test_linguistic_feature_text_is_typed_hashed_and_supports_family_ablation():
    from hashlib import sha256
    from wise_n.linguistic_transfer_v17 import (
        LINGUISTIC_TRANSFER_SCHEMA,
        LinguisticTransferAnalysis,
    )

    analysis = LinguisticTransferAnalysis(
        LINGUISTIC_TRANSFER_SCHEMA,
        "microreactors calibrate",
        (),
        (),
        (
            "lemma_microreactor", "morph_plural", "upos_noun",
            "gram_nsubj", "arg_nsubj_calibrate_microreactor",
            "wn_sense_microreactor_n", "role_candidate_agent",
        ),
        0.5, 1.0, 0.5,
    )
    morphology_text = analysis.feature_text({"morphology_pos"})
    assert morphology_text.startswith("microreactors calibrate ")
    assert "wisefeat" + sha256(b"morph_plural").hexdigest() in morphology_text
    assert "gram_nsubj" not in morphology_text
    assert "wn_sense_microreactor_n" not in morphology_text
    assert "role_candidate_agent" not in morphology_text
    all_text = analysis.feature_text()
    assert "wisefeat" + sha256(b"gram_nsubj").hexdigest() in all_text
    assert "gram_nsubj" not in all_text



def test_argument_reasoning_learns_predicate_specific_preposition_attachment():
    training = _training_sentences() + [
        _sentence([
            ("deliver", "deliver", "VERB", "VerbForm=Fin", 0, "root"),
            ("packages", "package", "NOUN", "Number=Plur", 1, "obj"),
            ("to", "to", "ADP", "_", 4, "case"),
            ("clients", "client", "NOUN", "Number=Plur", 1, "obl"),
        ]),
        _sentence([
            ("deliver", "deliver", "VERB", "VerbForm=Fin", 0, "root"),
            ("parcels", "parcel", "NOUN", "Number=Plur", 1, "obj"),
            ("to", "to", "ADP", "_", 4, "case"),
            ("buyers", "buyer", "NOUN", "Number=Plur", 1, "obl"),
        ]),
        _sentence([
            ("store", "store", "VERB", "VerbForm=Fin", 0, "root"),
            ("supplies", "supply", "NOUN", "Number=Plur", 1, "obj"),
            ("in", "in", "ADP", "_", 4, "case"),
            ("cabinets", "cabinet", "NOUN", "Number=Plur", 1, "obl"),
        ]),
        _sentence([
            ("store", "store", "VERB", "VerbForm=Fin", 0, "root"),
            ("items", "item", "NOUN", "Number=Plur", 1, "obj"),
            ("in", "in", "ADP", "_", 4, "case"),
            ("drawers", "drawer", "NOUN", "Number=Plur", 1, "obl"),
        ]),
    ]
    analyzer = EnglishLinguisticTransfer().fit(training)

    positive = analyzer.analyze("Deliver packages to buyers.")
    learned = [
        item for item in positive.arguments
        if item.relation == "obl" and item.marker == "to"
    ]
    assert learned
    assert learned[0].source == "ud_verb_frame_plus_order"

    negative = analyzer.analyze("Deliver packages in cabinets.")
    unsupported = [
        item for item in negative.arguments
        if item.relation == "obl" and item.marker == "in"
    ]
    assert not unsupported
    assert analyzer.summary()["learned_verb_oblique_marker_observations"] >= 4



def test_wordnet_unique_pos_fallback_recovers_unseen_predicate_and_participant():
    graph = WordNetLexicalGraph(
        version="2026",
        license="CC BY 4.0",
        entries=[
            LexicalEntry("calibrate-v", "calibrate", "v"),
            LexicalEntry("transponder-n", "transponder", "n"),
        ],
        senses=[
            LexicalSense("calibrate-sense", None, "calibrate-v", "calibrate", "v", "calibrate-synset"),
            LexicalSense("transponder-sense", None, "transponder-n", "transponder", "n", "transponder-synset"),
        ],
        synsets=[
            WordNetSynset("calibrate-synset", "v", "i1", ("to adjust an instrument for accuracy",), (), ("calibrate-v",)),
            WordNetSynset("transponder-synset", "n", "i2", ("a device that receives and transmits signals",), (), ("transponder-n",)),
        ],
        relations=[],
    )
    analyzer = EnglishLinguisticTransfer(graph=graph).fit(_training_sentences())
    result = analyzer.analyze("Mechanics calibrate transponder.")
    by_surface = {token.surface.casefold(): token for token in result.tokens}
    assert by_surface["calibrate"].upos == "VERB"
    assert by_surface["transponder"].upos == "NOUN"
    assert {item.relation for item in result.arguments} >= {"nsubj", "obj"}


def test_clause_aware_arguments_do_not_cross_subordinate_clause_boundaries():
    training = [
        _sentence([
            ("technicians", "technician", "NOUN", "Number=Plur", 2, "nsubj"),
            ("repaired", "repair", "VERB", "Tense=Past|VerbForm=Fin", 0, "root"),
            ("engines", "engine", "NOUN", "Number=Plur", 2, "obj"),
        ]),
        _sentence([
            ("pilots", "pilot", "NOUN", "Number=Plur", 2, "nsubj"),
            ("requested", "request", "VERB", "Tense=Past|VerbForm=Fin", 0, "root"),
            ("service", "service", "NOUN", "Number=Sing", 2, "obj"),
        ]),
    ]
    analyzer = EnglishLinguisticTransfer().fit(training)
    result = analyzer.analyze(
        "Technicians repaired engines because pilots requested service."
    )
    tokens = {token.index: token.surface.casefold() for token in result.tokens}
    edges = {
        (tokens[item.head_index], tokens[item.child_index], item.relation)
        for item in result.arguments
    }
    assert ("repaired", "technicians", "nsubj") in edges
    assert ("repaired", "engines", "obj") in edges
    assert ("requested", "pilots", "nsubj") in edges
    assert ("requested", "service", "obj") in edges
    assert ("requested", "engines", "nsubj") not in edges
    assert ("repaired", "pilots", "obj") not in edges


def test_clause_aware_coordination_inherits_unexpressed_subject_and_shared_object():
    training = [
        _sentence([
            ("engineers", "engineer", "NOUN", "Number=Plur", 2, "nsubj"),
            ("repair", "repair", "VERB", "VerbForm=Fin", 0, "root"),
            ("engines", "engine", "NOUN", "Number=Plur", 2, "obj"),
            ("and", "and", "CCONJ", "_", 2, "cc"),
            ("inspect", "inspect", "VERB", "VerbForm=Fin", 2, "conj"),
            ("sensors", "sensor", "NOUN", "Number=Plur", 5, "obj"),
        ]),
        _sentence([
            ("technicians", "technician", "NOUN", "Number=Plur", 2, "nsubj"),
            ("repair", "repair", "VERB", "VerbForm=Fin", 0, "root"),
            ("devices", "device", "NOUN", "Number=Plur", 2, "obj"),
            ("and", "and", "CCONJ", "_", 2, "cc"),
            ("inspect", "inspect", "VERB", "VerbForm=Fin", 2, "conj"),
        ]),
    ]
    analyzer = EnglishLinguisticTransfer().fit(training)
    result = analyzer.analyze("Engineers repair and inspect devices.")
    by_surface = {token.index: token.surface.casefold() for token in result.tokens}
    inherited = [
        item for item in result.arguments
        if item.source == "clause_coordination_inheritance"
    ]
    assert any(
        by_surface[item.head_index] == "inspect"
        and by_surface[item.child_index] == "engineers"
        and item.relation == "nsubj"
        for item in inherited
    )
    assert any(
        by_surface[item.head_index] == "repair"
        and by_surface[item.child_index] == "devices"
        and item.relation == "obj"
        for item in inherited
    )


def test_wordnet_role_index_reports_sense_and_synset_level_links():
    graph = WordNetLexicalGraph(
        version="2026",
        license="CC BY 4.0",
        entries=[
            LexicalEntry("teach-v", "teach", "v"),
            LexicalEntry("teacher-n", "teacher", "n"),
        ],
        senses=[
            LexicalSense("teach-sense", None, "teach-v", "teach", "v", "teach-synset"),
            LexicalSense("teacher-sense", None, "teacher-n", "teacher", "n", "teacher-synset"),
        ],
        synsets=[
            WordNetSynset("teach-synset", "v", "i1", ("to instruct",), (), ("teach-v",)),
            WordNetSynset("teacher-synset", "n", "i2", ("a person who teaches",), (), ("teacher-n",)),
        ],
        relations=[
            WordNetRelation("teach-sense", "teacher-sense", "agent", "sense", "sense"),
            WordNetRelation("teach-synset", "teacher-synset", "involved_agent", "synset", "synset"),
        ],
    )
    analyzer = EnglishLinguisticTransfer(graph=graph).fit(_training_sentences())
    index = analyzer._role_relation_index()
    diagnostics = analyzer._role_index_diagnostics
    assert diagnostics["recognized_role_edges"] == 2
    assert diagnostics["usable_verb_participant_links"] == 1
    assert diagnostics["source_target_level_counts"] == {
        "sense->sense": 1,
        "synset->synset": 1,
    }
    assert "teach-synset" in index
    assert "agent" in index["teach-synset"]



def test_role_matching_uses_three_hypernym_hops_and_disambiguates_a_verb_sense():
    graph = WordNetLexicalGraph(
        version="2026",
        license="CC BY 4.0",
        entries=[
            LexicalEntry("repair-v", "repair", "v"),
            LexicalEntry("mechanic-n", "mechanic", "n"),
            LexicalEntry("technician-n", "technician", "n"),
            LexicalEntry("worker-n", "worker", "n"),
            LexicalEntry("person-n", "person", "n"),
        ],
        senses=[
            LexicalSense("repair-fix", None, "repair-v", "repair", "v", "repair-fix-synset"),
            LexicalSense("repair-reimburse", None, "repair-v", "repair", "v", "repair-reimburse-synset"),
            LexicalSense("mechanic-sense", None, "mechanic-n", "mechanic", "n", "mechanic-synset"),
            LexicalSense("technician-sense", None, "technician-n", "technician", "n", "technician-synset"),
            LexicalSense("worker-sense", None, "worker-n", "worker", "n", "worker-synset"),
            LexicalSense("person-sense", None, "person-n", "person", "n", "person-synset"),
        ],
        synsets=[
            WordNetSynset("repair-fix-synset", "v", "i1", ("to mend equipment",), (), ("repair-v",)),
            WordNetSynset("repair-reimburse-synset", "v", "i2", ("to repay money",), (), ("repair-v",)),
            WordNetSynset("mechanic-synset", "n", "i3", ("a skilled machine worker",), (), ("mechanic-n",)),
            WordNetSynset("technician-synset", "n", "i4", ("a skilled technical worker",), (), ("technician-n",)),
            WordNetSynset("worker-synset", "n", "i5", ("a person who works",), (), ("worker-n",)),
            WordNetSynset("person-synset", "n", "i6", ("a human being",), (), ("person-n",)),
        ],
        relations=[
            WordNetRelation("mechanic-synset", "technician-synset", "hypernym", "synset", "synset"),
            WordNetRelation("technician-synset", "worker-synset", "hypernym", "synset", "synset"),
            WordNetRelation("worker-synset", "person-synset", "hypernym", "synset", "synset"),
            # OEWN role relations can point from a noun sense to a verb sense.
            WordNetRelation("person-sense", "repair-fix", "agent", "sense", "sense"),
        ],
    )
    training = _training_sentences() + [
        _sentence([
            ("mechanics", "mechanic", "NOUN", "Number=Plur", 2, "nsubj"),
            ("repair", "repair", "VERB", "VerbForm=Fin", 0, "root"),
        ])
    ]
    analyzer = EnglishLinguisticTransfer(graph=graph).fit(training)
    result = analyzer.analyze("Mechanics repair.")

    assert "role_candidate_agent" in result.features
    assert "role_hypernym_generalized_agent_3" in result.features
    assert "role_relation_disambiguated_agent" in result.features
    assert "reason_role_relation_disambiguated_agent_nsubj" in result.features
    diagnostics = analyzer.summary()["semantic_role_matching_diagnostics"]
    assert diagnostics["role_matches_depth_3"] >= 1
    assert diagnostics["arguments_with_role_relation_disambiguation"] >= 1


def test_unseen_combinations_infer_arguments_from_order_not_sentence_lookup():
    """Recombine known words in novel sentences and infer roles compositionally."""
    analyzer = EnglishLinguisticTransfer().fit(_training_sentences())
    cases = (
        ("Devices repair mechanics.", "devices", "mechanics"),
        ("Engines inspect technicians.", "engines", "technicians"),
        ("Technicians repair devices.", "technicians", "devices"),
    )

    for sentence, expected_subject, expected_object in cases:
        result = analyzer.analyze(sentence)
        tokens = result.tokens
        predicate = next(
            token for token in tokens
            if token.upos == "VERB"
        )
        by_index = {token.index: token.surface.casefold() for token in tokens}
        roles = {
            (by_index[item.child_index], item.relation)
            for item in result.arguments
            if item.head_index == predicate.index
        }
        assert (expected_subject, "nsubj") in roles, (sentence, roles)
        assert (expected_object, "obj") in roles, (sentence, roles)


def test_relative_clause_gap_attaches_antecedent_as_missing_subject_or_object():
    analyzer = EnglishLinguisticTransfer().fit(_training_sentences())

    cases = (
        (
            "The mechanic who repaired engines.",
            "mechanic",
            "repaired",
            "nsubj",
        ),
        (
            "The device which technicians repaired.",
            "device",
            "repaired",
            "obj",
        ),
    )
    for sentence, antecedent, predicate, relation in cases:
        result = analyzer.analyze(sentence)
        by_index = {item.index: item.surface.casefold() for item in result.tokens}
        assert any(
            by_index[item.head_index] == predicate
            and by_index[item.child_index] == antecedent
            and item.relation == relation
            and item.source == "relative_clause_gap"
            for item in result.arguments
        ), (sentence, result.tokens, result.arguments)


def test_relative_clause_antecedent_keeps_its_matrix_subject_role():
    analyzer = EnglishLinguisticTransfer().fit(_training_sentences())
    result = analyzer.analyze(
        "The mechanic who repaired engines inspected devices."
    )
    by_index = {item.index: item.surface.casefold() for item in result.tokens}
    assert any(
        by_index[item.head_index] == "inspected"
        and by_index[item.child_index] == "mechanic"
        and item.relation == "nsubj"
        and item.source == "relative_clause_matrix_attachment"
        for item in result.arguments
    )


def test_relative_clause_antecedent_keeps_its_matrix_object_role():
    analyzer = EnglishLinguisticTransfer().fit(_training_sentences())
    result = analyzer.analyze(
        "I inspected the mechanic who repaired engines."
    )
    by_index = {item.index: item.surface.casefold() for item in result.tokens}
    assert any(
        by_index[item.head_index] == "inspected"
        and by_index[item.child_index] == "mechanic"
        and item.relation == "obj"
        and item.confidence >= 0.50
        for item in result.arguments
    )


def test_subject_control_inherits_matrix_subject_into_infinitival_complement():
    training = _training_sentences() + [
        _sentence([
            ("researchers", "researcher", "NOUN", "Number=Plur", 2, "nsubj"),
            ("planned", "plan", "VERB", "Tense=Past|VerbForm=Fin", 0, "root"),
            ("to", "to", "ADP", "_", 4, "mark"),
            ("inspect", "inspect", "VERB", "VerbForm=Inf", 2, "xcomp"),
            ("devices", "device", "NOUN", "Number=Plur", 4, "obj"),
        ]),
    ]
    analyzer = EnglishLinguisticTransfer().fit(training)
    result = analyzer.analyze("Technicians planned to inspect devices.")
    by_index = {item.index: item.surface.casefold() for item in result.tokens}
    assert any(
        by_index[item.head_index] == "inspect"
        and by_index[item.child_index] == "technicians"
        and item.relation == "nsubj"
        and item.source == "subject_control_inheritance"
        for item in result.arguments
    )

def test_object_control_uses_matrix_object_as_infinitival_subject():
    training = _training_sentences() + [
        _sentence([
            ("researchers", "researcher", "NOUN", "Number=Plur", 2, "nsubj"),
            ("persuaded", "persuade", "VERB", "Tense=Past|VerbForm=Fin", 0, "root"),
            ("technicians", "technician", "NOUN", "Number=Plur", 2, "obj"),
            ("to", "to", "ADP", "_", 5, "mark"),
            ("repair", "repair", "VERB", "VerbForm=Inf", 2, "xcomp"),
            ("engines", "engine", "NOUN", "Number=Plur", 5, "obj"),
        ]),
    ]
    analyzer = EnglishLinguisticTransfer().fit(training)
    result = analyzer.analyze("Engineers persuaded mechanics to inspect devices.")
    by_index = {item.index: item.surface.casefold() for item in result.tokens}
    complement_subjects = [
        item for item in result.arguments
        if by_index[item.head_index] == "inspect" and item.relation == "nsubj"
    ]
    assert any(
        by_index[item.child_index] == "mechanics"
        and item.source == "object_control_inheritance"
        for item in complement_subjects
    )
    assert not any(
        by_index[item.child_index] == "engineers"
        and item.source == "subject_control_inheritance"
        for item in complement_subjects
    )

def test_raising_subject_is_inherited_as_syntax_not_semantic_agent():
    training = _training_sentences() + [
        _sentence([
            ("researchers", "researcher", "NOUN", "Number=Plur", 2, "nsubj"),
            ("seemed", "seem", "VERB", "Tense=Past|VerbForm=Fin", 0, "root"),
            ("to", "to", "ADP", "_", 4, "mark"),
            ("inspect", "inspect", "VERB", "VerbForm=Inf", 2, "xcomp"),
            ("devices", "device", "NOUN", "Number=Plur", 4, "obj"),
        ]),
    ]
    analyzer = EnglishLinguisticTransfer().fit(training)
    result = analyzer.analyze("Technicians seem to inspect devices.")
    by_index = {item.index: item.surface.casefold() for item in result.tokens}
    inherited = [
        item for item in result.arguments
        if by_index[item.head_index] == "inspect"
        and by_index[item.child_index] == "technicians"
        and item.relation == "nsubj"
    ]
    assert any(
        item.source == "raising_subject_inheritance"
        for item in inherited
    )
    assert not any(
        item.source in {"semantic_agent", "agent_role_assignment"}
        for item in inherited
    )


def test_passive_clause_preserves_passive_subject_and_agent_relations():
    training = _training_sentences() + [
        _sentence([
            ("devices", "device", "NOUN", "Number=Plur", 3, "nsubj:pass"),
            ("were", "be", "AUX", "Tense=Past|VerbForm=Fin", 3, "aux:pass"),
            ("repaired", "repair", "VERB", "Tense=Past|VerbForm=Part", 0, "root"),
            ("by", "by", "ADP", "_", 5, "case"),
            ("technicians", "technician", "NOUN", "Number=Plur", 3, "obl:agent"),
        ]),
    ]
    analyzer = EnglishLinguisticTransfer().fit(training)
    result = analyzer.analyze("Engines were inspected by mechanics.")
    by_index = {item.index: item.surface.casefold() for item in result.tokens}
    assert any(
        by_index[item.head_index] == "inspected"
        and by_index[item.child_index] == "engines"
        and item.relation == "nsubj:pass"
        and item.source == "passive_subject_attachment"
        for item in result.arguments
    )
    assert any(
        by_index[item.head_index] == "inspected"
        and by_index[item.child_index] == "mechanics"
        and item.relation == "obl:agent"
        and item.source == "passive_agent_attachment"
        and item.marker == "by"
        for item in result.arguments
    )
    assert not any(
        by_index[item.head_index] == "inspected"
        and by_index[item.child_index] == "engines"
        and item.relation == "nsubj"
        for item in result.arguments
    )

def test_raising_subject_inheritance_preserves_passive_complement_relation():
    training = _training_sentences() + [
        _sentence([
            ("researchers", "researcher", "NOUN", "Number=Plur", 2, "nsubj"),
            ("seemed", "seem", "VERB", "Tense=Past|VerbForm=Fin", 0, "root"),
            ("to", "to", "ADP", "_", 5, "mark"),
            ("be", "be", "AUX", "VerbForm=Inf", 5, "aux:pass"),
            ("inspected", "inspect", "VERB", "VerbForm=Part", 2, "xcomp"),
            ("carefully", "carefully", "ADV", "_", 5, "advmod"),
        ]),
    ]
    analyzer = EnglishLinguisticTransfer().fit(training)
    result = analyzer.analyze("Devices seem to be inspected.")
    by_index = {item.index: item.surface.casefold() for item in result.tokens}
    assert any(
        by_index[item.head_index] == "inspected"
        and by_index[item.child_index] == "devices"
        and item.relation == "nsubj:pass"
        and item.source == "raising_subject_inheritance"
        for item in result.arguments
    )


def test_subject_control_inheritance_preserves_passive_complement_relation():
    training = _training_sentences() + [
        _sentence([
            ("technicians", "technician", "NOUN", "Number=Plur", 2, "nsubj"),
            ("planned", "plan", "VERB", "Tense=Past|VerbForm=Fin", 0, "root"),
            ("to", "to", "ADP", "_", 5, "mark"),
            ("be", "be", "AUX", "VerbForm=Inf", 5, "aux:pass"),
            ("inspected", "inspect", "VERB", "VerbForm=Part", 2, "xcomp"),
        ]),
    ]
    analyzer = EnglishLinguisticTransfer().fit(training)
    result = analyzer.analyze("Technicians planned to be inspected.")
    by_index = {item.index: item.surface.casefold() for item in result.tokens}
    assert any(
        by_index[item.head_index] == "inspected"
        and by_index[item.child_index] == "technicians"
        and item.relation == "nsubj:pass"
        and item.source == "subject_control_inheritance"
        for item in result.arguments
    )


def test_object_control_inheritance_preserves_passive_complement_relation():
    training = _training_sentences() + [
        _sentence([
            ("researchers", "researcher", "NOUN", "Number=Plur", 2, "nsubj"),
            ("persuaded", "persuade", "VERB", "Tense=Past|VerbForm=Fin", 0, "root"),
            ("technicians", "technician", "NOUN", "Number=Plur", 2, "obj"),
            ("to", "to", "ADP", "_", 5, "mark"),
            ("be", "be", "AUX", "VerbForm=Inf", 5, "aux:pass"),
            ("inspected", "inspect", "VERB", "VerbForm=Part", 2, "xcomp"),
        ]),
    ]
    analyzer = EnglishLinguisticTransfer().fit(training)
    result = analyzer.analyze("Engineers persuaded mechanics to be inspected.")
    by_index = {item.index: item.surface.casefold() for item in result.tokens}
    assert any(
        by_index[item.head_index] == "inspected"
        and by_index[item.child_index] == "mechanics"
        and item.relation == "nsubj:pass"
        and item.source == "object_control_inheritance"
        for item in result.arguments
    )



def test_active_progressive_be_auxiliary_is_not_misclassified_as_passive():
    training = _training_sentences() + [
        _sentence([
            ("researchers", "researcher", "NOUN", "Number=Plur", 4, "nsubj"),
            ("have", "have", "AUX", "VerbForm=Fin", 4, "aux"),
            ("been", "be", "AUX", "VerbForm=Part", 4, "aux"),
            ("inspecting", "inspect", "VERB", "VerbForm=Ger", 0, "root"),
            ("devices", "device", "NOUN", "Number=Plur", 4, "obj"),
        ]),
    ]
    analyzer = EnglishLinguisticTransfer().fit(training)
    result = analyzer.analyze("Technicians have been calibrating devices.")
    by_index = {item.index: item.surface.casefold() for item in result.tokens}
    assert any(
        by_index[item.head_index] == "calibrating"
        and by_index[item.child_index] == "technicians"
        and item.relation == "nsubj"
        for item in result.arguments
    )
    assert not any(
        by_index[item.head_index] == "calibrating"
        and by_index[item.child_index] == "technicians"
        and item.relation == "nsubj:pass"
        for item in result.arguments
    )



def test_reduced_passive_uses_participle_and_by_agent_without_auxiliary():
    training = _training_sentences() + [
        _sentence([
            ("devices", "device", "NOUN", "Number=Plur", 2, "nsubj:pass"),
            ("repaired", "repair", "VERB", "VerbForm=Part", 0, "root"),
            ("by", "by", "ADP", "_", 4, "case"),
            ("technicians", "technician", "NOUN", "Number=Plur", 2, "obl:agent"),
        ]),
    ]
    analyzer = EnglishLinguisticTransfer().fit(training)
    result = analyzer.analyze("Engines repaired by mechanics.")
    by_index = {item.index: item.surface.casefold() for item in result.tokens}
    assert any(
        by_index[item.head_index] == "repaired"
        and by_index[item.child_index] == "engines"
        and item.relation == "nsubj:pass"
        for item in result.arguments
    )
    assert any(
        by_index[item.head_index] == "repaired"
        and by_index[item.child_index] == "mechanics"
        and item.relation == "obl:agent"
        for item in result.arguments
    )


def test_finite_active_verb_with_by_instrument_phrase_is_not_passive():
    training = _training_sentences() + [
        _sentence([
            ("researchers", "researcher", "NOUN", "Number=Plur", 2, "nsubj"),
            ("travelled", "travel", "VERB", "Tense=Past|VerbForm=Fin", 0, "root"),
            ("by", "by", "ADP", "_", 4, "case"),
            ("bus", "bus", "NOUN", "Number=Sing", 2, "obl"),
        ]),
    ]
    analyzer = EnglishLinguisticTransfer().fit(training)
    result = analyzer.analyze("Technicians travelled by train.")
    by_index = {item.index: item.surface.casefold() for item in result.tokens}
    assert any(
        by_index[item.head_index] == "travelled"
        and by_index[item.child_index] == "technicians"
        and item.relation == "nsubj"
        for item in result.arguments
    )
    assert not any(
        by_index[item.head_index] == "travelled"
        and by_index[item.child_index] == "technicians"
        and item.relation == "nsubj:pass"
        for item in result.arguments
    )



def test_unseen_object_adjacent_preposition_attachment_abstains():
    analyzer = EnglishLinguisticTransfer().fit(_training_sentences())
    result = analyzer.analyze("Technicians inspected devices with cameras.")
    assert not any(
        item.relation == "obl" and item.marker == "with"
        for item in result.arguments
    )
    # The direct object remains recoverable; PP uncertainty must not erase it.
    by_index = {item.index: item.surface.casefold() for item in result.tokens}
    assert any(
        by_index[item.head_index] == "inspected"
        and by_index[item.child_index] == "devices"
        and item.relation == "obj"
        for item in result.arguments
    )



def test_case_marker_attachment_prior_learns_predicate_vs_nominal_governors():
    verb_governed = _sentence([
        ("deliver", "deliver", "VERB", "VerbForm=Fin", 0, "root"),
        ("packages", "package", "NOUN", "Number=Plur", 1, "obj"),
        ("to", "to", "ADP", "_", 4, "case"),
        ("clients", "client", "NOUN", "Number=Plur", 1, "obl"),
    ])
    noun_governed = _sentence([
        ("covers", "cover", "NOUN", "Number=Plur", 0, "root"),
        ("of", "of", "ADP", "_", 3, "case"),
        ("manuals", "manual", "NOUN", "Number=Plur", 1, "nmod"),
    ])
    analyzer = EnglishLinguisticTransfer().fit(
        [verb_governed] * 8 + [noun_governed] * 8
    )

    to_adjustment, to_source, to_support = (
        analyzer._case_marker_attachment_adjustment("to")
    )
    of_adjustment, of_source, of_support = (
        analyzer._case_marker_attachment_adjustment("of")
    )
    assert to_support == 8
    assert to_adjustment > 0
    assert to_source == "ud_case_marker_predicate_bias"
    assert of_support == 8
    assert of_adjustment < 0
    assert of_source == "ud_case_marker_nominal_bias"


def test_case_marker_attachment_priors_survive_compact_model_roundtrip():
    verb_governed = _sentence([
        ("deliver", "deliver", "VERB", "VerbForm=Fin", 0, "root"),
        ("packages", "package", "NOUN", "Number=Plur", 1, "obj"),
        ("to", "to", "ADP", "_", 4, "case"),
        ("clients", "client", "NOUN", "Number=Plur", 1, "obl"),
    ])
    analyzer = EnglishLinguisticTransfer().fit([verb_governed] * 8)
    payload = analyzer.to_compact_dict()
    restored = EnglishLinguisticTransfer.from_compact_dict(payload)
    assert restored.case_marker_governor_pos_counts == (
        analyzer.case_marker_governor_pos_counts
    )
    assert restored._case_marker_attachment_adjustment("to") == (
        analyzer._case_marker_attachment_adjustment("to")
    )



def test_global_predicate_marker_prior_generalizes_to_unseen_verb_marker_pair():
    verb_governed = _sentence([
        ("deliver", "deliver", "VERB", "VerbForm=Fin", 0, "root"),
        ("packages", "package", "NOUN", "Number=Plur", 1, "obj"),
        ("to", "to", "ADP", "_", 4, "case"),
        ("clients", "client", "NOUN", "Number=Plur", 1, "obl"),
    ])
    analyzer = EnglishLinguisticTransfer().fit(
        _training_sentences() + [verb_governed] * 8
    )
    result = analyzer.analyze("Technicians repair packages to clients.")
    assert any(
        item.relation == "obl" and item.marker == "to"
        for item in result.arguments
    )


def test_strong_nominal_marker_prior_blocks_unseen_verb_oblique_false_positive():
    noun_governed = _sentence([
        ("covers", "cover", "NOUN", "Number=Plur", 0, "root"),
        ("of", "of", "ADP", "_", 3, "case"),
        ("manuals", "manual", "NOUN", "Number=Plur", 1, "nmod"),
    ])
    analyzer = EnglishLinguisticTransfer().fit(
        _training_sentences() + [noun_governed] * 8
    )
    result = analyzer.analyze("Technicians inspect devices of mechanics.")
    assert not any(
        item.relation == "obl" and item.marker == "of"
        for item in result.arguments
    )



def test_strong_predicate_specific_evidence_can_override_nominal_marker_prior():
    think_of = _sentence([
        ("researchers", "researcher", "NOUN", "Number=Plur", 2, "nsubj"),
        ("think", "think", "VERB", "VerbForm=Fin", 0, "root"),
        ("of", "of", "ADP", "_", 4, "case"),
        ("engines", "engine", "NOUN", "Number=Plur", 2, "obl"),
    ])
    analyzer = EnglishLinguisticTransfer().fit(
        _training_sentences() + [think_of] * 8
    )
    result = analyzer.analyze("Technicians think of devices.")
    assert any(
        item.relation == "obl" and item.marker == "of"
        and item.source == "ud_verb_frame_plus_order"
        for item in result.arguments
    )



def test_part_tagged_to_is_recognized_as_preposition_before_nominal():
    infinitive = _sentence([
        ("researchers", "researcher", "NOUN", "Number=Plur", 2, "nsubj"),
        ("planned", "plan", "VERB", "Tense=Past|VerbForm=Fin", 0, "root"),
        ("to", "to", "PART", "_", 4, "mark"),
        ("inspect", "inspect", "VERB", "VerbForm=Inf", 2, "xcomp"),
        ("devices", "device", "NOUN", "Number=Plur", 4, "obj"),
    ])
    preposition = _sentence([
        ("deliver", "deliver", "VERB", "VerbForm=Fin", 0, "root"),
        ("packages", "package", "NOUN", "Number=Plur", 1, "obj"),
        ("to", "to", "ADP", "_", 4, "case"),
        ("clients", "client", "NOUN", "Number=Plur", 1, "obl"),
    ])
    analyzer = EnglishLinguisticTransfer().fit(
        _training_sentences() + [infinitive] * 12 + [preposition] * 8
    )
    result = analyzer.analyze("Technicians repair packages to clients.")
    to_token = next(token for token in result.tokens if token.surface.casefold() == "to")
    assert to_token.upos == "PART"
    assert any(
        item.relation == "obl" and item.marker == "to"
        for item in result.arguments
    )


def test_part_tagged_to_followed_by_verb_remains_infinitival():
    infinitive = _sentence([
        ("researchers", "researcher", "NOUN", "Number=Plur", 2, "nsubj"),
        ("planned", "plan", "VERB", "Tense=Past|VerbForm=Fin", 0, "root"),
        ("to", "to", "PART", "_", 4, "mark"),
        ("inspect", "inspect", "VERB", "VerbForm=Inf", 2, "xcomp"),
        ("devices", "device", "NOUN", "Number=Plur", 4, "obj"),
    ])
    preposition = _sentence([
        ("deliver", "deliver", "VERB", "VerbForm=Fin", 0, "root"),
        ("packages", "package", "NOUN", "Number=Plur", 1, "obj"),
        ("to", "to", "ADP", "_", 4, "case"),
        ("clients", "client", "NOUN", "Number=Plur", 1, "obl"),
    ])
    analyzer = EnglishLinguisticTransfer().fit(
        _training_sentences() + [infinitive] * 12 + [preposition] * 8
    )
    result = analyzer.analyze("Technicians plan to inspect devices.")
    by_index = {token.index: token.surface.casefold() for token in result.tokens}
    assert any(
        by_index[item.head_index] == "inspect"
        and by_index[item.child_index] == "technicians"
        and item.relation == "nsubj"
        and item.source == "subject_control_inheritance"
        for item in result.arguments
    )
    assert not any(
        item.relation == "obl" and item.marker == "to"
        for item in result.arguments
    )



def test_nominally_biased_marker_can_use_moderate_predicate_specific_evidence():
    think_of = _sentence([
        ("researchers", "researcher", "NOUN", "Number=Plur", 2, "nsubj"),
        ("think", "think", "VERB", "VerbForm=Fin", 0, "root"),
        ("of", "of", "ADP", "_", 4, "case"),
        ("engines", "engine", "NOUN", "Number=Plur", 2, "obl"),
    ])
    think_about = _sentence([
        ("researchers", "researcher", "NOUN", "Number=Plur", 2, "nsubj"),
        ("think", "think", "VERB", "VerbForm=Fin", 0, "root"),
        ("about", "about", "ADP", "_", 4, "case"),
        ("engines", "engine", "NOUN", "Number=Plur", 2, "obl"),
    ])
    noun_of = _sentence([
        ("covers", "cover", "NOUN", "Number=Plur", 0, "root"),
        ("of", "of", "ADP", "_", 3, "case"),
        ("manuals", "manual", "NOUN", "Number=Plur", 1, "nmod"),
    ])
    analyzer = EnglishLinguisticTransfer().fit(
        _training_sentences() + [think_of] * 11 + [think_about] * 30
        + [noun_of] * 100
    )
    result = analyzer.analyze("Technicians think of devices.")
    assert any(
        item.relation == "obl" and item.marker == "of"
        and item.source in {"ud_verb_frame_plus_order", "ud_predicate_frame"}
        for item in result.arguments
    )



def test_low_predicate_share_does_not_override_global_nominal_marker_bias():
    get_of = _sentence([
        ("researchers", "researcher", "NOUN", "Number=Plur", 2, "nsubj"),
        ("get", "get", "VERB", "VerbForm=Fin", 0, "root"),
        ("packages", "package", "NOUN", "Number=Plur", 2, "obj"),
        ("of", "of", "ADP", "_", 5, "case"),
        ("clients", "client", "NOUN", "Number=Plur", 2, "obl"),
    ])
    get_to = _sentence([
        ("researchers", "researcher", "NOUN", "Number=Plur", 2, "nsubj"),
        ("get", "get", "VERB", "VerbForm=Fin", 0, "root"),
        ("packages", "package", "NOUN", "Number=Plur", 2, "obj"),
        ("to", "to", "ADP", "_", 5, "case"),
        ("clients", "client", "NOUN", "Number=Plur", 2, "obl"),
    ])
    noun_of = _sentence([
        ("covers", "cover", "NOUN", "Number=Plur", 0, "root"),
        ("of", "of", "ADP", "_", 3, "case"),
        ("manuals", "manual", "NOUN", "Number=Plur", 1, "nmod"),
    ])
    analyzer = EnglishLinguisticTransfer().fit(
        _training_sentences() + [get_of] * 8 + [get_to] * 195 + [noun_of] * 100
    )
    result = analyzer.analyze("Technicians get devices of mechanics.")
    assert not any(
        item.relation == "obl" and item.marker == "of"
        for item in result.arguments
    )


def test_object_adjacent_nominal_marker_abstains_when_predicate_share_is_weak():
    take_of = _sentence([
        ("researchers", "researcher", "NOUN", "Number=Plur", 2, "nsubj"),
        ("take", "take", "VERB", "VerbForm=Fin", 0, "root"),
        ("care", "care", "NOUN", "Number=Sing", 2, "obj"),
        ("of", "of", "ADP", "_", 5, "case"),
        ("devices", "device", "NOUN", "Number=Plur", 2, "obl"),
    ])
    take_to = _sentence([
        ("researchers", "researcher", "NOUN", "Number=Plur", 2, "nsubj"),
        ("take", "take", "VERB", "VerbForm=Fin", 0, "root"),
        ("packages", "package", "NOUN", "Number=Plur", 2, "obj"),
        ("to", "to", "ADP", "_", 5, "case"),
        ("clients", "client", "NOUN", "Number=Plur", 2, "obl"),
    ])
    noun_of = _sentence([
        ("researchers", "researcher", "NOUN", "Number=Plur", 2, "nsubj"),
        ("repair", "repair", "VERB", "VerbForm=Fin", 0, "root"),
        ("devices", "device", "NOUN", "Number=Plur", 2, "obj"),
        ("of", "of", "ADP", "_", 5, "case"),
        ("mechanics", "mechanic", "NOUN", "Number=Plur", 3, "nmod"),
    ])
    analyzer = EnglishLinguisticTransfer().fit(
        _training_sentences() + [take_of] * 28 + [take_to] * 161 + [noun_of] * 200
    )
    result = analyzer.analyze("Technicians take care of devices.")
    assert any(
        item.relation == "obj" and result.tokens[item.child_index].lemma == "care"
        for item in result.arguments
    )
    assert not any(
        item.relation == "obl" and item.marker == "of"
        for item in result.arguments
    )



def test_case_marker_context_prior_distinguishes_post_object_governors():
    verb_to = _sentence([
        ("mechanics", "mechanic", "NOUN", "Number=Plur", 2, "nsubj"),
        ("repair", "repair", "VERB", "VerbForm=Fin", 0, "root"),
        ("packages", "package", "NOUN", "Number=Plur", 2, "obj"),
        ("to", "to", "ADP", "_", 5, "case"),
        ("clients", "client", "NOUN", "Number=Plur", 2, "obl"),
    ])
    noun_with = _sentence([
        ("mechanics", "mechanic", "NOUN", "Number=Plur", 2, "nsubj"),
        ("repair", "repair", "VERB", "VerbForm=Fin", 0, "root"),
        ("devices", "device", "NOUN", "Number=Plur", 2, "obj"),
        ("with", "with", "ADP", "_", 5, "case"),
        ("cameras", "camera", "NOUN", "Number=Plur", 3, "nmod"),
    ])
    analyzer = EnglishLinguisticTransfer().fit(
        [verb_to] * 10 + [noun_with] * 10
        + [verb_to] * 2 + [noun_with] * 2
    )
    nominal_adjustment, nominal_source, nominal_support = (
        analyzer._case_marker_context_attachment_adjustment("with", "post_object")
    )
    predicate_adjustment, predicate_source, predicate_support = (
        analyzer._case_marker_context_attachment_adjustment("to", "post_object")
    )
    assert nominal_support == 12
    assert nominal_adjustment < 0
    assert nominal_source == "ud_case_marker_context_nominal_bias"
    assert predicate_support == 12
    assert predicate_adjustment > 0
    assert predicate_source == "ud_case_marker_context_predicate_bias"


def test_case_marker_context_prior_survives_compact_model_roundtrip():
    verb_to = _sentence([
        ("mechanics", "mechanic", "NOUN", "Number=Plur", 2, "nsubj"),
        ("repair", "repair", "VERB", "VerbForm=Fin", 0, "root"),
        ("packages", "package", "NOUN", "Number=Plur", 2, "obj"),
        ("to", "to", "ADP", "_", 5, "case"),
        ("clients", "client", "NOUN", "Number=Plur", 2, "obl"),
    ])
    noun_with = _sentence([
        ("mechanics", "mechanic", "NOUN", "Number=Plur", 2, "nsubj"),
        ("repair", "repair", "VERB", "VerbForm=Fin", 0, "root"),
        ("devices", "device", "NOUN", "Number=Plur", 2, "obj"),
        ("with", "with", "ADP", "_", 5, "case"),
        ("cameras", "camera", "NOUN", "Number=Plur", 3, "nmod"),
    ])
    analyzer = EnglishLinguisticTransfer().fit([verb_to] * 8 + [noun_with] * 8)
    restored = EnglishLinguisticTransfer.from_compact_dict(analyzer.to_compact_dict())
    assert restored.case_marker_context_governor_pos_counts == (
        analyzer.case_marker_context_governor_pos_counts
    )
    assert restored._case_marker_context_attachment_adjustment("with", "post_object") == (
        analyzer._case_marker_context_attachment_adjustment("with", "post_object")
    )



def test_verb_oblique_marker_context_counts_distinguish_object_position():
    no_object_with = _sentence([
        ("researchers", "researcher", "NOUN", "Number=Plur", 2, "nsubj"),
        ("repair", "repair", "VERB", "VerbForm=Fin", 0, "root"),
        ("with", "with", "ADP", "_", 4, "case"),
        ("cameras", "camera", "NOUN", "Number=Plur", 2, "obl"),
    ])
    post_object_with = _sentence([
        ("researchers", "researcher", "NOUN", "Number=Plur", 2, "nsubj"),
        ("repair", "repair", "VERB", "VerbForm=Fin", 0, "root"),
        ("devices", "device", "NOUN", "Number=Plur", 2, "obj"),
        ("with", "with", "ADP", "_", 5, "case"),
        ("cameras", "camera", "NOUN", "Number=Plur", 2, "obl"),
    ])
    analyzer = EnglishLinguisticTransfer().fit(
        [no_object_with] * 8 + [post_object_with] * 3
    )
    assert analyzer.verb_oblique_marker_context_counts[
        ("repair", "with", "no_object")
    ] == 8
    assert analyzer.verb_oblique_marker_context_counts[
        ("repair", "with", "post_object")
    ] == 3



def test_predicate_marker_context_counts_survive_compact_model_roundtrip():
    post_object_with = _sentence([
        ("researchers", "researcher", "NOUN", "Number=Plur", 2, "nsubj"),
        ("repair", "repair", "VERB", "VerbForm=Fin", 0, "root"),
        ("devices", "device", "NOUN", "Number=Plur", 2, "obj"),
        ("with", "with", "ADP", "_", 5, "case"),
        ("cameras", "camera", "NOUN", "Number=Plur", 2, "obl"),
    ])
    analyzer = EnglishLinguisticTransfer().fit([post_object_with] * 8)
    restored = EnglishLinguisticTransfer.from_compact_dict(analyzer.to_compact_dict())
    assert restored.verb_oblique_marker_context_counts == (
        analyzer.verb_oblique_marker_context_counts
    )



def test_object_noun_marker_evidence_abstains_from_recurrent_nominal_pp():
    nominal_pp = _sentence([
        ("researchers", "researcher", "NOUN", "Number=Plur", 2, "nsubj"),
        ("repair", "repair", "VERB", "VerbForm=Fin", 0, "root"),
        ("devices", "device", "NOUN", "Number=Plur", 2, "obj"),
        ("with", "with", "ADP", "_", 5, "case"),
        ("cameras", "camera", "NOUN", "Number=Plur", 3, "nmod"),
    ])
    analyzer = EnglishLinguisticTransfer().fit([nominal_pp] * 8)
    assert analyzer.object_nmod_marker_counts[("device", "with")] == 8
    assert analyzer.object_nmod_marker_totals["device"] == 8
    result = analyzer.analyze("Technicians inspect devices with cameras.")
    assert not any(
        item.relation == "obl" and item.marker == "with"
        for item in result.arguments
    )


def test_strong_predicate_marker_evidence_overrides_object_noun_prior():
    nominal_pp = _sentence([
        ("researchers", "researcher", "NOUN", "Number=Plur", 2, "nsubj"),
        ("repair", "repair", "VERB", "VerbForm=Fin", 0, "root"),
        ("devices", "device", "NOUN", "Number=Plur", 2, "obj"),
        ("with", "with", "ADP", "_", 5, "case"),
        ("cameras", "camera", "NOUN", "Number=Plur", 3, "nmod"),
    ])
    predicate_pp = _sentence([
        ("researchers", "researcher", "NOUN", "Number=Plur", 2, "nsubj"),
        ("inspect", "inspect", "VERB", "VerbForm=Fin", 0, "root"),
        ("devices", "device", "NOUN", "Number=Plur", 2, "obj"),
        ("with", "with", "ADP", "_", 5, "case"),
        ("cameras", "camera", "NOUN", "Number=Plur", 2, "obl"),
    ])
    analyzer = EnglishLinguisticTransfer().fit(
        [nominal_pp] * 8 + [predicate_pp] * 2
    )
    result = analyzer.analyze("Technicians inspect devices with cameras.")
    assert analyzer.verb_oblique_marker_counts[("inspect", "with")] == 2
    assert any(
        item.relation == "obl" and item.marker == "with"
        for item in result.arguments
    )


def test_object_noun_marker_counts_survive_compact_model_roundtrip():
    nominal_pp = _sentence([
        ("researchers", "researcher", "NOUN", "Number=Plur", 2, "nsubj"),
        ("repair", "repair", "VERB", "VerbForm=Fin", 0, "root"),
        ("devices", "device", "NOUN", "Number=Plur", 2, "obj"),
        ("with", "with", "ADP", "_", 5, "case"),
        ("cameras", "camera", "NOUN", "Number=Plur", 3, "nmod"),
    ])
    analyzer = EnglishLinguisticTransfer().fit([nominal_pp] * 8)
    restored = EnglishLinguisticTransfer.from_compact_dict(analyzer.to_compact_dict())
    assert restored.object_nmod_marker_counts == analyzer.object_nmod_marker_counts
    assert restored.object_nmod_marker_totals == analyzer.object_nmod_marker_totals
    assert restored.nominal_nmod_marker_counts == analyzer.nominal_nmod_marker_counts
    assert restored.nominal_nmod_marker_totals == analyzer.nominal_nmod_marker_totals



def test_nominal_marker_pattern_transfers_from_non_object_noun_head():
    nominal_modifier = _sentence([
        ("devices", "device", "NOUN", "Number=Plur", 0, "root"),
        ("with", "with", "ADP", "_", 3, "case"),
        ("cameras", "camera", "NOUN", "Number=Plur", 1, "nmod"),
    ])
    analyzer = EnglishLinguisticTransfer().fit([nominal_modifier] * 8)
    assert analyzer.nominal_nmod_marker_counts[("device", "with")] == 8
    assert analyzer.object_nmod_marker_counts.get(("device", "with"), 0) == 0
    result = analyzer.analyze("Technicians inspect devices with cameras.")
    assert not any(
        item.relation == "obl" and item.marker == "with"
        for item in result.arguments
    )



def test_consecutive_adpositions_form_a_composite_case_marker():
    multiword_oblique = _sentence([
        ("researchers", "researcher", "NOUN", "Number=Plur", 2, "nsubj"),
        ("moved", "move", "VERB", "VerbForm=Fin", 0, "root"),
        ("out", "out", "ADP", "_", 5, "case"),
        ("of", "of", "ADP", "_", 5, "case"),
        ("cities", "city", "NOUN", "Number=Plur", 2, "obl"),
    ])
    analyzer = EnglishLinguisticTransfer().fit([multiword_oblique] * 20)
    assert analyzer.verb_oblique_marker_counts[("move", "of+out")] == 20
    result = analyzer.analyze("Technicians moved out of cities.")
    assert [(token.surface, token.upos) for token in result.tokens if token.surface in {"out", "of", "cities"}] == [
        ("out", "ADP"), ("of", "ADP"), ("cities", "NOUN")
    ]
    assert any(
        item.relation == "obl" and item.marker == "of+out"
        for item in result.arguments
    )



def test_determiner_licenses_unknown_x_as_bounded_pp_nominal_head():
    nominal_oblique = _sentence([
        ("researchers", "researcher", "NOUN", "Number=Plur", 2, "nsubj"),
        ("moved", "move", "VERB", "VerbForm=Fin", 0, "root"),
        ("with", "with", "ADP", "_", 4, "case"),
        ("cameras", "camera", "NOUN", "Number=Plur", 2, "obl"),
    ])
    analyzer = EnglishLinguisticTransfer().fit([nominal_oblique] * 8)
    result = analyzer.analyze("researchers moved with the zorbax.")
    target_index = next(
        token.index for token in result.tokens if token.surface == "zorbax"
    )
    assert result.tokens[target_index].upos == "X"
    assert any(
        item.relation == "obl"
        and item.marker == "with"
        and item.child_index == target_index
        for item in result.arguments
    )



def test_noun_compound_context_can_license_unknown_pp_head():
    nominal_oblique = _sentence([
        ("researchers", "researcher", "NOUN", "Number=Plur", 2, "nsubj"),
        ("moved", "move", "VERB", "VerbForm=Fin", 0, "root"),
        ("with", "with", "ADP", "_", 4, "case"),
        ("cameras", "camera", "NOUN", "Number=Plur", 2, "obl"),
    ])
    analyzer = EnglishLinguisticTransfer().fit([nominal_oblique] * 12)
    result = analyzer.analyze("Researchers moved with camera zorbax.")
    target = next(token for token in result.tokens if token.surface == "zorbax")
    assert target.upos == "X"
    assert any(
        item.relation == "obl"
        and item.marker == "with"
        and item.child_index == target.index
        for item in result.arguments
    )
