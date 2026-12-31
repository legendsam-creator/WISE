from __future__ import annotations

from wise_n.linguistic_analysis_v15 import ConlluSentence, ConlluToken
from wise_n.linguistic_transfer_v17 import (
    ArgumentHypothesis,
    ClauseHypothesis,
    EnglishLinguisticTransfer,
    LinguisticTransferAnalysis,
    TransferToken,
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
    assert unsupported
    assert learned[0].confidence > unsupported[0].confidence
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



def _transfer_tokens(words):
    return tuple(
        TransferToken(
            index=index,
            surface=surface,
            lemma=lemma,
            upos=upos,
            start=start,
            end=start + len(surface),
            morphology=morphology,
            lemma_confidence=0.95,
            pos_confidence=0.95,
        )
        for index, (surface, lemma, upos, morphology, start) in enumerate(words)
    )


def test_clause_relation_channel_recovers_nominal_acl_and_reduced_relative():
    analyzer = EnglishLinguisticTransfer()
    tokens = _transfer_tokens([
        ("The", "the", "DET", "unspecified", 0),
        ("students", "student", "NOUN", "plural", 4),
        ("arriving", "arrive", "VERB", "gerund", 13),
        ("early", "early", "ADV", "unspecified", 22),
        ("were", "be", "AUX", "past", 28),
        ("admitted", "admit", "VERB", "past_participle", 33),
    ])

    relations = analyzer._clause_relations(tokens, ())

    assert any(
        item.relation == "acl"
        and item.head_index == 1
        and item.child_index == 2
        for item in relations
    )


def test_clause_relation_channel_recovers_overt_relative_acl():
    analyzer = EnglishLinguisticTransfer()
    tokens = _transfer_tokens([
        ("Researchers", "researcher", "NOUN", "plural", 0),
        ("examined", "examine", "VERB", "past", 12),
        ("students", "student", "NOUN", "plural", 21),
        ("who", "who", "PRON", "unspecified", 30),
        ("arrived", "arrive", "VERB", "past", 34),
    ])

    relations = analyzer._clause_relations(tokens, ())

    assert any(
        item.relation == "acl"
        and item.head_index == 2
        and item.child_index == 4
        and item.marker == "who"
        for item in relations
    )


def test_to_infinitive_defaults_to_xcomp_without_learned_advcl_frame():
    analyzer = EnglishLinguisticTransfer()
    tokens = _transfer_tokens([
        ("The", "the", "DET", "unspecified", 0),
        ("studies", "study", "NOUN", "plural", 4),
        ("were", "be", "AUX", "past", 12),
        ("designed", "design", "VERB", "past_participle", 17),
        ("to", "to", "PART", "unspecified", 26),
        ("investigate", "investigate", "VERB", "infinitive", 29),
        ("effects", "effect", "NOUN", "plural", 41),
    ])
    arguments = (
        ArgumentHypothesis(5, 6, "obj", 0.72, "test"),
    )

    relations = analyzer._clause_relations(tokens, arguments)

    assert not any(
        item.relation == "advcl"
        and item.head_index == 3
        and item.child_index == 5
        and item.marker == "to"
        for item in relations
    )


def test_to_infinitive_uses_repeated_ud_advcl_frame_evidence():
    training = [
        _sentence([
            ("people", "person", "NOUN", "Number=Plur", 2, "nsubj"),
            ("exercise", "exercise", "VERB", "VerbForm=Fin", 0, "root"),
            ("improve", "improve", "VERB", "VerbForm=Inf", 2, "advcl"),
        ]),
        _sentence([
            ("workers", "worker", "NOUN", "Number=Plur", 2, "nsubj"),
            ("exercise", "exercise", "VERB", "VerbForm=Fin", 0, "root"),
            ("maintain", "maintain", "VERB", "VerbForm=Inf", 2, "advcl"),
        ]),
    ]
    analyzer = EnglishLinguisticTransfer().fit(training)
    tokens = _transfer_tokens([
        ("She", "she", "PRON", "unspecified", 0),
        ("exercises", "exercise", "VERB", "present", 4),
        ("to", "to", "PART", "unspecified", 14),
        ("improve", "improve", "VERB", "infinitive", 17),
        ("health", "health", "NOUN", "unspecified", 25),
    ])
    relations = analyzer._clause_relations(
        tokens,
        (ArgumentHypothesis(3, 4, "obj", 0.72, "test"),),
    )

    assert any(
        item.relation == "advcl"
        and item.head_index == 1
        and item.child_index == 3
        and item.marker == "to"
        for item in relations
    )


def test_passive_participial_selector_keeps_to_infinitive_as_xcomp():
    training = [
        _sentence([
            ("studies", "study", "NOUN", "Number=Plur", 2, "nsubj"),
            ("take", "take", "VERB", "VerbForm=Fin", 0, "root"),
            ("suggest", "suggest", "VERB", "VerbForm=Inf", 2, "advcl"),
        ]),
        _sentence([
            ("plans", "plan", "NOUN", "Number=Plur", 2, "nsubj"),
            ("take", "take", "VERB", "VerbForm=Fin", 0, "root"),
            ("propose", "propose", "VERB", "VerbForm=Inf", 2, "advcl"),
        ]),
    ]
    analyzer = EnglishLinguisticTransfer().fit(training)
    tokens = _transfer_tokens([
        ("They", "they", "PRON", "unspecified", 0),
        ("have", "have", "AUX", "present", 5),
        ("been", "be", "AUX", "participle", 10),
        ("taken", "take", "VERB", "past_participle", 15),
        ("to", "to", "PART", "unspecified", 21),
        ("suggest", "suggest", "VERB", "infinitive", 24),
        ("changes", "change", "NOUN", "plural", 32),
    ])
    relations = analyzer._clause_relations(
        tokens,
        (ArgumentHypothesis(5, 6, "obj", 0.72, "test"),),
    )

    assert not any(
        item.relation == "advcl"
        and item.head_index == 3
        and item.child_index == 5
        and item.marker == "to"
        for item in relations
    )


def test_participial_acl_blocks_subordinator_advcl_reading_without_subject():
    analyzer = EnglishLinguisticTransfer()
    tokens = _transfer_tokens([
        ("The", "the", "DET", "unspecified", 0),
        ("studies", "study", "NOUN", "plural", 4),
        ("tested", "test", "VERB", "past", 12),
        ("though", "though", "SCONJ", "unspecified", 19),
        ("also", "also", "ADV", "unspecified", 26),
        ("on", "on", "ADP", "unspecified", 31),
        ("more", "more", "ADV", "unspecified", 34),
        ("specific", "specific", "ADJ", "unspecified", 39),
        ("paradigms", "paradigm", "NOUN", "plural", 48),
        ("meant", "mean", "VERB", "participle", 58),
        ("to", "to", "PART", "unspecified", 64),
        ("target", "target", "VERB", "infinitive", 67),
        ("grammar", "grammar", "NOUN", "unspecified", 74),
    ])

    relations = analyzer._clause_relations(tokens, ())

    assert any(
        item.relation == "acl"
        and item.head_index == 8
        and item.child_index == 9
        for item in relations
    )
    assert not any(
        item.relation == "advcl"
        and item.head_index == 2
        and item.child_index == 9
        for item in relations
    )


def test_where_with_nominal_antecedent_is_acl_not_advcl():
    analyzer = EnglishLinguisticTransfer()
    tokens = _transfer_tokens([
        ("The", "the", "DET", "unspecified", 0),
        ("school", "school", "NOUN", "unspecified", 4),
        ("where", "where", "ADV", "unspecified", 10),
        ("he", "he", "PRON", "unspecified", 16),
        ("remained", "remain", "VERB", "past", 19),
    ])

    relations = analyzer._clause_relations(tokens, ())

    assert any(
        item.relation == "acl"
        and item.head_index == 1
        and item.child_index == 4
        and item.marker == "where"
        for item in relations
    )
    assert not any(
        item.relation == "advcl" and item.child_index == 4
        for item in relations
    )

def test_clause_relation_channel_recovers_fronted_csubj():
    analyzer = EnglishLinguisticTransfer()
    tokens = _transfer_tokens([
        ("To", "to", "PART", "unspecified", 0),
        ("fix", "fix", "VERB", "infinitive", 3),
        ("them", "they", "PRON", "unspecified", 7),
        ("requires", "require", "VERB", "present", 12),
        ("computers", "computer", "NOUN", "plural", 21),
    ])
    arguments = (
        ArgumentHypothesis(1, 2, "obj", 0.72, "test"),
    )

    relations = analyzer._clause_relations(tokens, arguments)

    assert any(
        item.relation == "csubj"
        and item.head_index == 3
        and item.child_index == 1
        for item in relations
    )


def test_clause_relation_channel_requires_independent_subjects_for_parataxis():
    analyzer = EnglishLinguisticTransfer()
    tokens = _transfer_tokens([
        ("Alice", "Alice", "PROPN", "unspecified", 0),
        ("arrived", "arrive", "VERB", "past", 6),
        (",", ",", "PUNCT", "unspecified", 13),
        ("Bob", "Bob", "PROPN", "unspecified", 15),
        ("left", "leave", "VERB", "past", 19),
    ])
    arguments = (
        ArgumentHypothesis(1, 0, "nsubj", 0.72, "test"),
        ArgumentHypothesis(4, 3, "nsubj", 0.72, "test"),
    )

    relations = analyzer._clause_relations(tokens, arguments)

    assert any(
        item.relation == "parataxis"
        and item.head_index == 1
        and item.child_index == 4
        for item in relations
    )



def test_clause_relation_channel_handles_comma_which_and_auxiliary_chain():
    analyzer = EnglishLinguisticTransfer()
    tokens = _transfer_tokens([
        ("The", "the", "DET", "unspecified", 0),
        ("gains", "gain", "NOUN", "plural", 4),
        (",", ",", "PUNCT", "unspecified", 9),
        ("which", "which", "PRON", "unspecified", 11),
        ("have", "have", "AUX", "present", 17),
        ("been", "be", "AUX", "participle", 22),
        ("attributed", "attribute", "VERB", "past_participle", 27),
        ("to", "to", "ADP", "unspecified", 38),
        ("training", "training", "NOUN", "unspecified", 41),
    ])

    relations = analyzer._clause_relations(tokens, ())

    assert any(
        item.relation == "acl"
        and item.head_index == 1
        and item.child_index == 6
        and item.marker == "which"
        for item in relations
    )
    assert any(
        item.relation == "aux"
        and item.head_index == 6
        and item.child_index == 4
        for item in relations
    )
    assert any(
        item.relation == "aux"
        and item.head_index == 6
        and item.child_index == 5
        for item in relations
    )


def test_clause_relation_channel_handles_with_nominal_participial_adverbial():
    analyzer = EnglishLinguisticTransfer()
    tokens = _transfer_tokens([
        ("levels", "level", "VERB", "present", 0),
        ("off", "off", "ADV", "unspecified", 7),
        (",", ",", "PUNCT", "unspecified", 10),
        ("with", "with", "ADP", "unspecified", 12),
        ("no", "no", "DET", "unspecified", 17),
        ("further", "further", "ADJ", "unspecified", 20),
        ("losses", "loss", "NOUN", "plural", 28),
        ("occurring", "occur", "VERB", "gerund", 35),
    ])
    arguments = (
        ArgumentHypothesis(7, 6, "nsubj", 0.70, "test"),
    )

    relations = analyzer._clause_relations(tokens, arguments)

    assert any(
        item.relation == "advcl"
        and item.head_index == 0
        and item.child_index == 7
        and item.marker == "with"
        for item in relations
    )



def test_comma_controlled_participle_is_advcl_with_matrix_subject_evidence():
    analyzer = EnglishLinguisticTransfer()
    tokens = _transfer_tokens([
        ("He", "he", "PRON", "unspecified", 0),
        ("sailed", "sail", "VERB", "past", 3),
        ("west", "west", "ADV", "unspecified", 10),
        (",", ",", "PUNCT", "unspecified", 14),
        ("arriving", "arrive", "VERB", "gerund", 16),
        ("in", "in", "ADP", "unspecified", 25),
        ("San", "San", "PROPN", "unspecified", 28),
        ("Francisco", "Francisco", "PROPN", "unspecified", 32),
    ])
    arguments = (
        ArgumentHypothesis(1, 0, "nsubj", 0.80, "test"),
        ArgumentHypothesis(4, 7, "obl", 0.74, "test", "in"),
    )

    relations = analyzer._clause_relations(tokens, arguments)

    assert any(
        item.relation == "advcl"
        and item.head_index == 1
        and item.child_index == 4
        and item.marker is None
        for item in relations
    )


def test_to_suggest_remains_xcomp_without_advcl_frame_or_acl_parent():
    analyzer = EnglishLinguisticTransfer()
    tokens = _transfer_tokens([
        ("They", "they", "PRON", "unspecified", 0),
        ("were", "be", "AUX", "past", 5),
        ("taken", "take", "VERB", "past_participle", 10),
        ("to", "to", "ADP", "unspecified", 16),
        ("suggest", "suggest", "VERB", "infinitive", 19),
        ("changes", "change", "NOUN", "plural", 27),
    ])
    arguments = (
        ArgumentHypothesis(2, 0, "nsubj", 0.75, "test"),
        ArgumentHypothesis(4, 5, "obj", 0.70, "test"),
    )

    relations = analyzer._clause_relations(tokens, arguments)

    assert not any(
        item.relation == "advcl"
        and item.head_index == 2
        and item.child_index == 4
        for item in relations
    )


def test_designed_to_investigate_remains_xcomp_without_learned_advcl_frame():
    analyzer = EnglishLinguisticTransfer()
    tokens = _transfer_tokens([
        ("The", "the", "DET", "unspecified", 0),
        ("studies", "study", "NOUN", "plural", 4),
        ("were", "be", "AUX", "past", 12),
        ("designed", "design", "VERB", "past_participle", 17),
        ("to", "to", "ADP", "unspecified", 26),
        ("investigate", "investigate", "VERB", "infinitive", 29),
        ("effects", "effect", "NOUN", "plural", 41),
    ])
    arguments = (
        ArgumentHypothesis(5, 6, "obj", 0.72, "test"),
    )

    relations = analyzer._clause_relations(tokens, arguments)

    assert any(
        item.relation == "acl" and item.head_index == 1 and item.child_index == 3
        for item in relations
    )
    assert not any(
        item.relation == "advcl" and item.head_index == 3 and item.child_index == 5
        for item in relations
    )



def test_clause_relation_channel_does_not_attach_when_across_coordinator_to_distant_matrix():
    analyzer = EnglishLinguisticTransfer()
    tokens = _transfer_tokens([
        ("The", "the", "DET", "unspecified", 0),
        ("scenario", "scenario", "NOUN", "unspecified", 4),
        ("was", "be", "AUX", "past", 13),
        ("found", "find", "VERB", "past", 17),
        ("in", "in", "ADP", "unspecified", 23),
        ("situations", "situation", "NOUN", "plural", 26),
        (",", ",", "PUNCT", "unspecified", 36),
        ("including", "include", "VERB", "gerund", 38),
        ("when", "when", "SCONJ", "unspecified", 48),
        ("one", "one", "PRON", "unspecified", 53),
        ("studies", "study", "VERB", "present", 57),
        ("a", "a", "DET", "unspecified", 65),
        ("language", "language", "NOUN", "unspecified", 67),
        ("and", "and", "CCONJ", "unspecified", 76),
        ("when", "when", "SCONJ", "unspecified", 80),
        ("one", "one", "PRON", "unspecified", 85),
        ("is", "be", "AUX", "present", 89),
        ("immersed", "immerse", "VERB", "past_participle", 92),
        ("in", "in", "ADP", "unspecified", 101),
        ("a", "a", "DET", "unspecified", 104),
        ("setting", "setting", "NOUN", "unspecified", 106),
    ])
    arguments = (
        ArgumentHypothesis(3, 1, "nsubj", 0.82, "test"),
        ArgumentHypothesis(7, 5, "obj", 0.72, "test"),
        ArgumentHypothesis(10, 9, "nsubj", 0.82, "test"),
        ArgumentHypothesis(17, 15, "nsubj", 0.82, "test"),
        ArgumentHypothesis(17, 20, "obl", 0.72, "test", "in"),
    )

    relations = analyzer._clause_relations(tokens, arguments)

    assert not any(
        item.relation == "advcl"
        and item.child_index in {7, 10, 17}
        and item.head_index == 3
        for item in relations
    )


def test_clause_relation_channel_keeps_finite_subordinator_without_coordinator():
    analyzer = EnglishLinguisticTransfer()
    tokens = _transfer_tokens([
        ("The", "the", "DET", "unspecified", 0),
        ("team", "team", "NOUN", "unspecified", 4),
        ("left", "leave", "VERB", "past", 9),
        ("because", "because", "SCONJ", "unspecified", 14),
        ("the", "the", "DET", "unspecified", 22),
        ("weather", "weather", "NOUN", "unspecified", 26),
        ("changed", "change", "VERB", "past", 35),
    ])
    arguments = (
        ArgumentHypothesis(2, 1, "nsubj", 0.82, "test"),
        ArgumentHypothesis(6, 4, "nsubj", 0.82, "test"),
    )

    relations = analyzer._clause_relations(tokens, arguments)

    assert any(
        item.relation == "advcl"
        and item.head_index == 2
        and item.child_index == 6
        and item.marker == "because"
        for item in relations
    )



def test_comma_participial_preposition_before_subordinator_is_not_advcl():
    analyzer = EnglishLinguisticTransfer()
    tokens = _transfer_tokens([
        ("The", "the", "DET", "unspecified", 0),
        ("scenario", "scenario", "NOUN", "unspecified", 4),
        ("was", "be", "AUX", "past", 13),
        ("found", "find", "VERB", "past", 17),
        (",", ",", "PUNCT", "unspecified", 22),
        ("including", "include", "VERB", "gerund", 24),
        ("when", "when", "ADV", "unspecified", 34),
        ("one", "one", "PRON", "unspecified", 39),
        ("studies", "study", "VERB", "present", 43),
    ])
    arguments = (
        ArgumentHypothesis(3, 1, "nsubj", 0.82, "test"),
        ArgumentHypothesis(5, 8, "obj", 0.72, "test"),
    )

    relations = analyzer._clause_relations(tokens, arguments)

    assert not any(
        item.relation == "advcl"
        and item.head_index == 3
        and item.child_index == 5
        for item in relations
    )



def test_nominal_acl_survives_preposition_in_mistagged_as_sconj():
    analyzer = EnglishLinguisticTransfer()
    tokens = _transfer_tokens([
        ("The", "the", "DET", "unspecified", 0),
        ("difficulties", "difficulty", "NOUN", "plural", 4),
        ("in", "in", "SCONJ", "unspecified", 17),
        ("acquiring", "acquire", "VERB", "gerund", 20),
        ("grammar", "grammar", "NOUN", "unspecified", 30),
        ("remain", "remain", "VERB", "present", 38),
    ])

    relations = analyzer._clause_relations(tokens, ())

    assert any(
        item.relation == "acl"
        and item.head_index == 1
        and item.child_index == 3
        and item.marker == "in"
        for item in relations
    )


def test_subordinator_does_not_scan_past_comma_to_later_participial_modifier():
    analyzer = EnglishLinguisticTransfer()
    tokens = _transfer_tokens([
        ("They", "they", "PRON", "unspecified", 0),
        ("tested", "test", "VERB", "past", 5),
        ("after", "after", "SCONJ", "unspecified", 12),
        ("years", "year", "NOUN", "plural", 18),
        ("of", "of", "ADP", "unspecified", 24),
        ("training", "training", "NOUN", "unspecified", 27),
        (",", ",", "PUNCT", "unspecified", 35),
        ("mainly", "mainly", "ADV", "unspecified", 37),
        ("on", "on", "ADP", "unspecified", 44),
        ("paradigms", "paradigm", "NOUN", "plural", 47),
        ("meant", "mean", "VERB", "unspecified", 57),
        ("to", "to", "PART", "unspecified", 63),
        ("target", "target", "VERB", "infinitive", 66),
        ("grammar", "grammar", "NOUN", "unspecified", 73),
    ])
    arguments = (
        ArgumentHypothesis(1, 0, "nsubj", 0.80, "test"),
        ArgumentHypothesis(10, 9, "nsubj", 0.70, "test"),
        ArgumentHypothesis(12, 13, "obj", 0.72, "test"),
    )

    relations = analyzer._clause_relations(tokens, arguments)

    assert not any(
        item.relation == "advcl"
        and item.head_index == 1
        and item.child_index in {10, 12}
        for item in relations
    )
