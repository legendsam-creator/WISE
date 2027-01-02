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


def test_that_clause_distinguishes_relative_object_gap_from_content_complement():
    training = _training_sentences() + [
        _sentence([
            ("technicians", "technician", "NOUN", "Number=Plur", 2, "nsubj"),
            ("repair", "repair", "VERB", "VerbForm=Fin", 0, "root"),
            ("machines", "machine", "NOUN", "Number=Plur", 2, "obj"),
        ]),
        _sentence([
            ("mechanics", "mechanic", "NOUN", "Number=Plur", 2, "nsubj"),
            ("repair", "repair", "VERB", "VerbForm=Fin", 0, "root"),
            ("devices", "device", "NOUN", "Number=Plur", 2, "obj"),
        ]),
        _sentence([
            ("workers", "worker", "NOUN", "Number=Plur", 2, "nsubj"),
            ("arrive", "arrive", "VERB", "VerbForm=Fin", 0, "root"),
        ]),
        _sentence([
            ("pilots", "pilot", "NOUN", "Number=Plur", 2, "nsubj"),
            ("arrive", "arrive", "VERB", "VerbForm=Fin", 0, "root"),
        ]),
        _sentence([
            ("technicians", "technician", "NOUN", "Number=Plur", 2, "nsubj"),
            ("repaired", "repair", "VERB", "VerbForm=Past", 0, "root"),
            ("machines", "machine", "NOUN", "Number=Plur", 2, "obj"),
        ]),
        _sentence([
            ("mechanics", "mechanic", "NOUN", "Number=Plur", 2, "nsubj"),
            ("repaired", "repair", "VERB", "VerbForm=Past", 0, "root"),
            ("devices", "device", "NOUN", "Number=Plur", 2, "obj"),
        ]),
        _sentence([
            ("managers", "manager", "NOUN", "Number=Plur", 2, "nsubj"),
            ("believe", "believe", "VERB", "VerbForm=Fin", 0, "root"),
            ("engineers", "engineer", "NOUN", "Number=Plur", 4, "nsubj"),
            ("repair", "repair", "VERB", "VerbForm=Fin", 2, "ccomp"),
            ("engines", "engine", "NOUN", "Number=Plur", 4, "obj"),
        ]),
        _sentence([
            ("workers", "worker", "NOUN", "Number=Plur", 2, "nsubj"),
            ("believe", "believe", "VERB", "VerbForm=Fin", 0, "root"),
            ("technicians", "technician", "NOUN", "Number=Plur", 4, "nsubj"),
            ("repair", "repair", "VERB", "VerbForm=Fin", 2, "ccomp"),
            ("machines", "machine", "NOUN", "Number=Plur", 4, "obj"),
        ]),
    ]
    analyzer = EnglishLinguisticTransfer().fit(training)

    relative = analyzer.analyze(
        "Managers believe the device that technicians repaired."
    )
    relative_tokens = {token.index: token.surface.casefold() for token in relative.tokens}
    assert any(
        item.relation == "acl:relcl"
        and relative_tokens[item.head_index] == "device"
        and relative_tokens[item.child_index] == "repaired"
        for item in relative.arguments
    ), {
        "tokens": [(item.index, item.surface, item.lemma, item.upos) for item in relative.tokens],
        "arguments": [
            (item.head_index, item.child_index, item.relation, item.source, item.marker)
            for item in relative.arguments
        ],
        "frames": dict(analyzer.verb_relation_counts),
    }
    assert not any(
        item.relation == "ccomp"
        and relative_tokens[item.head_index] == "believe"
        and relative_tokens[item.child_index] == "repaired"
        for item in relative.arguments
    )

    complement = analyzer.analyze(
        "Managers believe that technicians repaired devices."
    )
    complement_tokens = {token.index: token.surface.casefold() for token in complement.tokens}
    assert any(
        item.relation == "ccomp"
        and complement_tokens[item.head_index] == "believe"
        and complement_tokens[item.child_index] == "repaired"
        for item in complement.arguments
    )

    nominal_content = analyzer.analyze(
        "Managers believe the fact that technicians arrived."
    )
    assert not any(
        item.relation in {"ccomp", "acl:relcl"}
        for item in nominal_content.arguments
    )


def test_interrogative_relative_pronoun_is_not_misclassified_as_advcl():
    training = [
        _sentence([
            ("managers", "manager", "NOUN", "Number=Plur", 2, "nsubj"),
            ("know", "know", "VERB", "VerbForm=Fin", 0, "root"),
            ("technicians", "technician", "NOUN", "Number=Plur", 2, "obj"),
        ]),
        _sentence([
            ("pilots", "pilot", "NOUN", "Number=Plur", 2, "nsubj"),
            ("repair", "repair", "VERB", "VerbForm=Fin", 0, "root"),
            ("engines", "engine", "NOUN", "Number=Plur", 2, "obj"),
        ]),
    ]
    analyzer = EnglishLinguisticTransfer().fit(training)

    selected = analyzer.analyze("The manager knows who repaired engines.")
    selected_tokens = {token.index: token.surface.casefold() for token in selected.tokens}
    selected_edges = {
        (selected_tokens[item.head_index], selected_tokens[item.child_index], item.relation)
        for item in selected.arguments
    }
    assert ("knows", "repaired", "ccomp") in selected_edges
    assert ("knows", "repaired", "advcl") not in selected_edges

    unresolved = analyzer.analyze("The technician watched who repaired engines.")
    unresolved_tokens = {token.index: token.surface.casefold() for token in unresolved.tokens}
    unresolved_edges = {
        (unresolved_tokens[item.head_index], unresolved_tokens[item.child_index], item.relation)
        for item in unresolved.arguments
    }
    assert ("watched", "repaired", "advcl") not in unresolved_edges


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



def test_bounded_multi_candidate_generation_preserves_default_and_recovers_alternatives():
    analyzer = EnglishLinguisticTransfer().fit(_training_sentences())
    sentence = "Mechanics technicians repair engines devices."
    default = analyzer.analyze(sentence)
    expanded = analyzer.analyze(sentence, expand_argument_candidates=True)

    default_arguments = {
        (item.head_index, item.child_index, item.relation)
        for item in default.arguments
    }
    expanded_arguments = {
        (item.head_index, item.child_index, item.relation)
        for item in expanded.arguments
    }
    verb_index = next(
        token.index for token in expanded.tokens if token.lemma == "repair"
    )
    subject_indices = {
        token.index for token in expanded.tokens
        if token.surface.casefold() in {"mechanics", "technicians"}
    }
    object_indices = {
        token.index for token in expanded.tokens
        if token.surface.casefold() in {"engines", "devices"}
    }

    assert sum(
        (verb_index, index, "nsubj") in default_arguments
        for index in subject_indices
    ) == 1
    assert sum(
        (verb_index, index, "obj") in default_arguments
        for index in object_indices
    ) == 1
    assert all(
        (verb_index, index, "nsubj") in expanded_arguments
        for index in subject_indices
    )
    assert all(
        (verb_index, index, "obj") in expanded_arguments
        for index in object_indices
    )
    assert len(expanded_arguments) <= len(default_arguments) + 6



def test_argument_candidate_limit_is_bounded_and_monotonic():
    analyzer = EnglishLinguisticTransfer().fit(_training_sentences())
    sentence = "Mechanics technicians repair engines devices."
    verb_index = next(
        token.index for token in analyzer.analyze(sentence).tokens
        if token.lemma == "repair"
    )
    for limit in (1, 2, 3, 4, 6, 8):
        result = analyzer.analyze(
            sentence, max_argument_candidates_per_relation=limit
        )
        subjects = [
            item for item in result.arguments
            if item.head_index == verb_index and item.relation == "nsubj"
        ]
        objects = [
            item for item in result.arguments
            if item.head_index == verb_index and item.relation == "obj"
        ]
        assert len(subjects) <= limit
        assert len(objects) <= limit
        assert len(subjects) == min(limit, 2)
        assert len(objects) == min(limit, 2)


def test_argument_candidate_limit_rejects_invalid_values():
    analyzer = EnglishLinguisticTransfer().fit(_training_sentences())
    for invalid in (0, 9, -1, True, 1.5, "2"):
        try:
            analyzer.analyze(
                "Technicians repair engines.",
                max_argument_candidates_per_relation=invalid,
            )
        except (TypeError, ValueError):
            continue
        raise AssertionError(f"invalid candidate limit was accepted: {invalid!r}")


def test_adverbial_candidates_require_opt_in_and_ud_advmod_pattern():
    analyzer = EnglishLinguisticTransfer().fit(_training_sentences())
    analyzer.form_pos["quickly"]["ADV"] += 10
    analyzer.edge_counts[("VERB", "ADV", "right", "advmod")] = 10
    analyzer.edge_totals[("VERB", "ADV", "right")] = 10
    sentence = "Technicians repair engines quickly."
    default = analyzer.analyze(sentence)
    experimental = analyzer.analyze(sentence, generate_adverbial_candidates=True)
    verb_index = next(token.index for token in experimental.tokens if token.lemma == "repair")
    adverb_index = next(token.index for token in experimental.tokens if token.surface.casefold() == "quickly")
    assert not any(item.relation == "advmod" for item in default.arguments)
    assert any(
        item.head_index == verb_index and item.child_index == adverb_index
        and item.relation == "advmod" and item.source == "ud_pattern_plus_order"
        for item in experimental.arguments
    )


def test_adverbial_candidate_option_rejects_non_boolean_values():
    analyzer = EnglishLinguisticTransfer().fit(_training_sentences())
    for invalid in (0, 1, "yes"):
        try:
            analyzer.analyze("Technicians repair engines.", generate_adverbial_candidates=invalid)
        except TypeError:
            continue
        raise AssertionError(f"invalid adverbial candidate option was accepted: {invalid!r}")


def test_indirect_object_candidates_require_opt_in_and_predicate_frame_support():
    analyzer = EnglishLinguisticTransfer().fit(_training_sentences())
    analyzer.form_pos["mechanics"]["NOUN"] += 1
    analyzer.form_pos["give"]["VERB"] += 1
    analyzer.form_pos["technicians"]["NOUN"] += 1
    analyzer.form_pos["engines"]["NOUN"] += 1
    analyzer.verb_occurrences["give"] = 3
    analyzer.verb_relation_counts[("give", "iobj")] = 3
    analyzer.verb_relation_child_pos_counts[("give", "iobj", "NOUN")] = 3
    sentence = "Mechanics give technicians engines."
    default = analyzer.analyze(sentence)
    experimental = analyzer.analyze(sentence, generate_indirect_object_candidates=True)
    verb_index = next(token.index for token in experimental.tokens if token.lemma == "give")
    recipient_index = next(token.index for token in experimental.tokens if token.surface.casefold() == "technicians")
    assert not any(item.relation == "iobj" for item in default.arguments)
    assert any(item.head_index == verb_index and item.child_index == recipient_index and item.relation == "iobj" for item in experimental.arguments)


def test_indirect_object_candidate_option_rejects_non_boolean_values():
    analyzer = EnglishLinguisticTransfer().fit(_training_sentences())
    for invalid in (0, 1, "yes"):
        try:
            analyzer.analyze("Mechanics repair engines.", generate_indirect_object_candidates=invalid)
        except TypeError:
            continue
        raise AssertionError(f"invalid indirect-object option was accepted: {invalid!r}")

def test_markerless_xcomp_candidates_require_infinitive_and_supported_object_control():
    training = [
        _sentence([
            ("managers", "manager", "NOUN", "Number=Plur", 2, "nsubj"),
            ("help", "help", "VERB", "VerbForm=Fin", 0, "root"),
            ("technicians", "technician", "NOUN", "Number=Plur", 2, "obj"),
            ("repair", "repair", "VERB", "VerbForm=Inf", 2, "xcomp"),
            ("engines", "engine", "NOUN", "Number=Plur", 4, "obj"),
        ]),
        _sentence([
            ("workers", "worker", "NOUN", "Number=Plur", 2, "nsubj"),
            ("help", "help", "VERB", "VerbForm=Fin", 0, "root"),
            ("operators", "operator", "NOUN", "Number=Plur", 2, "obj"),
            ("inspect", "inspect", "VERB", "VerbForm=Inf", 2, "xcomp"),
            ("devices", "device", "NOUN", "Number=Plur", 4, "obj"),
        ]),
    ]
    analyzer = EnglishLinguisticTransfer().fit(training)
    sentence = "Managers help technicians repair engines."
    default = analyzer.analyze(sentence)
    experimental = analyzer.analyze(
        sentence, generate_bare_xcomp_candidates=True
    )
    help_index = next(token.index for token in experimental.tokens if token.lemma == "help")
    repair_index = next(token.index for token in experimental.tokens if token.lemma == "repair")
    assert not any(
        item.head_index == help_index and item.child_index == repair_index
        and item.relation == "xcomp" for item in default.arguments
    )
    assert any(
        item.head_index == help_index and item.child_index == repair_index
        and item.relation == "xcomp"
        for item in experimental.arguments
    )

def test_markerless_xcomp_candidates_do_not_generalize_without_predicate_frame_support():
    analyzer = EnglishLinguisticTransfer().fit(_training_sentences())
    result = analyzer.analyze(
        "Technicians repair inspect engines.",
        generate_bare_xcomp_candidates=True,
    )
    assert not any(item.relation == "xcomp" for item in result.arguments)


def test_markerless_xcomp_option_rejects_non_boolean_values():
    analyzer = EnglishLinguisticTransfer().fit(_training_sentences())
    for invalid in (0, 1, "yes"):
        try:
            analyzer.analyze(
                "Technicians help repair engines.",
                generate_bare_xcomp_candidates=invalid,
            )
        except TypeError:
            continue
        raise AssertionError(f"invalid markerless xcomp option was accepted: {invalid!r}")


def test_relative_clause_antecedent_survives_comma_and_preposition():
    training = _training_sentences() + [
        _sentence([
            ("mechanics", "mechanic", "NOUN", "Number=Plur", 2, "nsubj"),
            ("refer", "refer", "VERB", "VerbForm=Fin", 0, "root"),
            ("engines", "engine", "NOUN", "Number=Plur", 2, "obj"),
        ]),
    ]
    analyzer = EnglishLinguisticTransfer().fit(training)
    comma_case = analyzer.analyze(
        "Engines, which mechanics inspect, repair devices."
    )
    prep_case = analyzer.analyze(
        "Engines to which mechanics refer, repair devices."
    )
    for result, child in ((comma_case, "inspect"), (prep_case, "refer")):
        by_surface = {token.index: token.surface.casefold() for token in result.tokens}
        engine_index = next(index for index, surface in by_surface.items() if surface == "engines")
        child_index = next(index for index, surface in by_surface.items() if surface == child)
        assert any(
            item.head_index == engine_index
            and item.child_index == child_index
            and item.relation == "acl:relcl"
            for item in result.arguments
        )


def test_clause_frame_support_gate_requires_repeated_governor_evidence():
    training = [
        _sentence([
            ("managers", "manager", "NOUN", "Number=Plur", 2, "nsubj"),
            ("believe", "believe", "VERB", "VerbForm=Fin", 0, "root"),
            ("that", "that", "SCONJ", "_", 5, "mark"),
            ("pilots", "pilot", "NOUN", "Number=Plur", 5, "nsubj"),
            ("repair", "repair", "VERB", "VerbForm=Fin", 2, "ccomp"),
            ("engines", "engine", "NOUN", "Number=Plur", 5, "obj"),
        ]),
        _sentence([
            ("technicians", "technician", "NOUN", "Number=Plur", 2, "nsubj"),
            ("believe", "believe", "VERB", "VerbForm=Fin", 0, "root"),
            ("that", "that", "SCONJ", "_", 5, "mark"),
            ("operators", "operator", "NOUN", "Number=Plur", 5, "nsubj"),
            ("inspect", "inspect", "VERB", "VerbForm=Fin", 2, "ccomp"),
            ("devices", "device", "NOUN", "Number=Plur", 5, "obj"),
        ]),
        _sentence([
            ("managers", "manager", "NOUN", "Number=Plur", 2, "nsubj"),
            ("hope", "hope", "VERB", "VerbForm=Fin", 0, "root"),
        ]),
    ]
    analyzer = EnglishLinguisticTransfer().fit(training)
    supported = analyzer.analyze(
        "Managers believe that technicians repair engines.",
        require_clause_frame_support=True,
    )
    unsupported = analyzer.analyze(
        "Managers hope that technicians repair engines.",
        require_clause_frame_support=True,
    )
    unsupported_default = analyzer.analyze(
        "Managers hope that technicians repair engines."
    )
    assert any(item.relation == "ccomp" for item in supported.arguments)
    assert not any(item.relation == "ccomp" for item in unsupported.arguments)
    assert any(item.relation == "ccomp" for item in unsupported_default.arguments)


def test_clause_frame_support_option_rejects_non_boolean_values():
    analyzer = EnglishLinguisticTransfer().fit(_training_sentences())
    for invalid in (0, 1, "yes"):
        try:
            analyzer.analyze(
                "Technicians believe that pilots repair engines.",
                require_clause_frame_support=invalid,
            )
        except TypeError:
            continue
        raise AssertionError(f"invalid clause frame support option was accepted: {invalid!r}")
