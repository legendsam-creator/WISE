from __future__ import annotations

from dataclasses import replace

import pytest

from benchmarks.english_meaning_graph_eval_v1 import (
    _enforce_predicted_graph_evidence_contract,
)
from wise_n.english_meaning_graph_v2 import (
    PredicateRoleFrameLearner,
    _transfer_upos_to_penn,
    _synset_lineage,
    _wordnet_role_link_index,
    build_utterance_meaning_v2,
)
from wise_n.shared_semantic_system_v1 import SharedSemanticSystemV1
from wise_n.word_sense_v16 import SparseSenseDisambiguator, WordSenseExample
from wise_n.linguistic_analysis_v15 import ConlluSentence, ConlluToken
from wise_n.linguistic_transfer_v17 import EnglishLinguisticTransfer
from wise_n.wordnet_semantics_v15 import (
    LexicalEntry,
    LexicalSense,
    WordNetLexicalGraph,
    WordNetRelation,
    WordNetSynset,
)


def _graph():
    return WordNetLexicalGraph(
        version="test-oewn",
        license="test",
        entries=(
            LexicalEntry("e-repair", "repair", "v"),
            LexicalEntry("e-engine", "engine", "n"),
            LexicalEntry("e-machine", "machine", "n"),
            LexicalEntry("e-bank", "bank", "n"),
            LexicalEntry("e-bank-finance", "bank", "n"),
        ),
        senses=(
            LexicalSense("s-repair", "repair%2", "e-repair", "repair", "v", "v-repair"),
            LexicalSense("s-engine", "engine%1", "e-engine", "engine", "n", "n-engine"),
            LexicalSense("s-machine", "machine%1", "e-machine", "machine", "n", "n-machine"),
            LexicalSense("s-bank-river", "bank%1:17", "e-bank", "bank", "n", "n-bank-river"),
            LexicalSense("s-bank-finance", "bank%1:14", "e-bank-finance", "bank", "n", "n-bank-finance"),
        ),
        synsets=(
            WordNetSynset("v-repair", "v", None, ("restore something to working order",), (), ("e-repair",)),
            WordNetSynset("n-engine", "n", None, ("machine that converts energy into motion",), (), ("e-engine",)),
            WordNetSynset("n-machine", "n", None, ("mechanical device",), (), ("e-machine",)),
            WordNetSynset("n-bank-river", "n", None, ("sloping land beside a river",), (), ("e-bank",)),
            WordNetSynset("n-bank-finance", "n", None, ("financial institution that holds deposits",), (), ("e-bank-finance",)),
        ),
        relations=(
            WordNetRelation("v-repair", "n-machine", "involved_patient", "synset"),
            WordNetRelation("n-engine", "n-machine", "hypernym", "synset"),
            WordNetRelation("n-bank-river", "n-machine", "hypernym", "synset"),
        ),
    )


def _analyzer(graph=None):
    examples = (
        (
            ConlluToken(1, "Nora", "Nora", "PROPN", "_", 2, "nsubj"),
            ConlluToken(2, "repairs", "repair", "VERB", "Number=Sing|Person=3|Tense=Pres", 0, "root"),
            ConlluToken(3, "engine", "engine", "NOUN", "_", 2, "obj"),
        ),
        (
            ConlluToken(1, "Milo", "Milo", "PROPN", "_", 2, "nsubj"),
            ConlluToken(2, "plays", "play", "VERB", "Number=Sing|Person=3|Tense=Pres", 0, "root"),
            ConlluToken(3, "music", "music", "NOUN", "_", 2, "obj"),
        ),
        (
            ConlluToken(1, "Sam", "Sam", "PROPN", "_", 2, "nsubj"),
            ConlluToken(2, "walks", "walk", "VERB", "Number=Sing|Person=3|Tense=Pres", 0, "root"),
            ConlluToken(3, "road", "road", "NOUN", "_", 2, "obj"),
        ),
    )
    return EnglishLinguisticTransfer(graph=graph).fit(
        tuple(ConlluSentence(rows) for rows in examples)
    )

def test_raw_english_creates_mentions_predicate_event_and_grammatical_edges():
    analyzer = _analyzer()
    diagnostics = {}
    meaning = build_utterance_meaning_v2(
        "Nora repairs engine", analyzer, diagnostics=diagnostics
    )

    assert meaning.schema == "WISE.UtteranceMeaning.v1"
    assert meaning.text == "Nora repairs engine"
    assert len(meaning.predicates) == 1
    assert meaning.predicates[0].lemma == "repair"
    assert meaning.predicates[0].status == "unresolved"
    assert len(meaning.events) == 1
    event = meaning.events[0]
    roles = {item.grammatical_role for item in event.participants}
    assert {"nsubj", "obj"}.issubset(roles)
    assert all(item.semantic_role == "unresolved" for item in event.participants)
    assert event.status == "candidate"
    assert event.claim_status == "hypothesized"
    assert meaning.executable is False
    assert diagnostics["executable"] is False


def test_wordnet_senses_and_relations_remain_candidates_not_assertions():
    analyzer = _analyzer(_graph())
    meaning = build_utterance_meaning_v2("Nora repairs engine", analyzer)

    engine = next(item for item in meaning.mentions if item.surface == "engine")
    assert engine.grounding_status == "unresolved"
    assert any(item.kind == "wordnet_synset_candidate" for item in engine.candidates)
    candidate_sense_edges = [
        item for item in meaning.relations if item.label == "candidate_sense"
    ]
    assert candidate_sense_edges
    evidence = {item.evidence_id: item for item in meaning.evidence}
    assert engine.candidates
    assert all(item.evidence_ids for item in engine.candidates)
    assert all(
        evidence_id in evidence
        for candidate in engine.candidates
        for evidence_id in candidate.evidence_ids
    )
    assert all(
        any(evidence[evidence_id].kind == "wordnet_sense_candidate"
            for evidence_id in candidate.evidence_ids)
        for candidate in engine.candidates
    )
    assert any(
        item.kind == "linguistic_analyzer_model_snapshot"
        for item in meaning.evidence
    )
    assert all(item.claim_status == "hypothesized" for item in meaning.relations)
    assert any(item.label == "hypernym" for item in meaning.relations)
    assert meaning.executable is False


def test_wordnet_predicate_specific_role_link_is_candidate_only():
    analyzer = _analyzer(_graph())
    meaning = build_utterance_meaning_v2("Nora repairs engine", analyzer)

    role_edges = [
        item for item in meaning.relations
        if item.label == "candidate_semantic_role:patient"
    ]
    assert role_edges
    assert all(item.claim_status == "hypothesized" for item in role_edges)
    event = meaning.events[0]
    assert all(item.semantic_role == "unresolved" for item in event.participants)


def test_human_trained_predicate_role_frame_is_document_counted_and_never_selected():
    learner = PredicateRoleFrameLearner(min_support_documents=2)
    learner.observe(
        lemma="repair", roleset="repair.01", role="ARG1",
        grammatical_relation="obj", participant_upos="NOUN", document_id="doc-a",
    )
    learner.observe(
        lemma="repair", roleset="repair.01", role="ARG1",
        grammatical_relation="obj", participant_upos="NOUN", document_id="doc-b",
    )
    learner.observe(
        lemma="repair", roleset="repair.01", role="ARG0",
        grammatical_relation="nsubj", participant_upos="PROPN", document_id="doc-a",
    )
    learner.observe(
        lemma="repair", roleset="repair.01", role="ARG0",
        grammatical_relation="nsubj", participant_upos="PROPN", document_id="doc-b",
    )

    analyzer = _analyzer()
    meaning = build_utterance_meaning_v2(
        "Nora repairs engine", analyzer, role_frames=learner
    )
    candidates = [
        item for item in meaning.relations
        if item.label == "candidate_propbank_role:repair.01:ARG1"
    ]
    assert candidates
    assert all(item.claim_status == "hypothesized" for item in candidates)
    assert meaning.events[0].status == "candidate"
    assert all(item.semantic_role == "unresolved" for item in meaning.events[0].participants)
    role_candidate = candidates[0]
    candidate_record = next(
        item for item in meaning.relations
        if item.relation_id == role_candidate.relation_id
    )
    referenced = {
        evidence.evidence_id: evidence
        for evidence in meaning.evidence
    }
    assert all(key in referenced for key in candidate_record.evidence_ids)
    training_records = [
        referenced[key] for key in candidate_record.evidence_ids
        if referenced[key].kind == "human_role_frame_training_support"
    ]
    assert len(training_records) >= 2
    assert all("doc-a" not in item.source_ref and "doc-b" not in item.source_ref
               for item in training_records)
    assert all(item.source_ref.startswith("masc_training_support:") for item in training_records)

    unseen = learner.candidates("invent", "obj", "NOUN")
    assert unseen == ()


def test_predicate_role_frames_do_not_cross_contaminate_different_verbs():
    learner = PredicateRoleFrameLearner(min_support_documents=1)
    learner.observe(
        lemma="repair", roleset="repair.01", role="ARG1",
        grammatical_relation="obj", participant_upos="NOUN", document_id="doc-a",
    )
    learner.observe(
        lemma="admire", roleset="admire.01", role="ARG0",
        grammatical_relation="obj", participant_upos="NOUN", document_id="doc-a",
    )
    assert [item.role for item in learner.candidates("repair", "obj", "NOUN")] == ["ARG1"]
    assert [item.role for item in learner.candidates("admire", "obj", "NOUN")] == ["ARG0"]


def test_compact_linguistic_transfer_model_roundtrip_preserves_inference():
    analyzer = _analyzer()
    payload = analyzer.to_compact_dict()
    assert payload["schema"] == "WISE.EnglishLinguisticTransferModel.v1"
    assert "Nora repairs engine" not in repr(payload)

    restored = EnglishLinguisticTransfer.from_compact_dict(payload)
    for text in (
        "Nora repairs engine",
        "Nora and Milo repair engine",
        "Nora repairs engine and machine",
        "The device was repaired",
    ):
        original = analyzer.analyze(text)
        loaded = restored.analyze(text)
        assert loaded.tokens == original.tokens
        assert loaded.arguments == original.arguments
        assert loaded.features == original.features
    assert restored.graph is None
    assert restored.summary()["training_sentences"] == analyzer.summary()["training_sentences"]

    corrupted = dict(payload)
    corrupted["edge_counts"] = [["VERB", "NOUN", "right", "obj", 0]]
    with pytest.raises(ValueError):
        EnglishLinguisticTransfer.from_compact_dict(corrupted)


def test_compact_model_omits_placeholder_lemmas_from_pos_inventory():
    sentence = ConlluSentence((
        ConlluToken(1, "widgets", "", "NOUN", "Number=Plur", 0, "root"),
        ConlluToken(2, "failed", "fail", "VERB", "Tense=Past", 1, "acl"),
    ))
    analyzer = EnglishLinguisticTransfer(graph=None).fit((sentence,))
    assert "" not in analyzer.lemma_pos

    compact = analyzer.to_compact_dict()
    assert all(row[0] for row in compact["lemma_pos"])
    restored = EnglishLinguisticTransfer.from_compact_dict(compact)
    assert restored.graph is None
    assert restored.form_pos["widgets"]["NOUN"] == 1


def test_coordinated_nominal_participants_are_preserved_as_hypotheses():
    analyzer = _analyzer(_graph())

    subject_meaning = build_utterance_meaning_v2(
        "Nora and Milo repair engine", analyzer
    )
    subject_event = subject_meaning.events[0]
    subject_surfaces = {item.mention_id: item.surface for item in subject_meaning.mentions}
    subject_participants = {
        subject_surfaces[item.mention_id]: item for item in subject_event.participants
    }
    assert {"Nora", "Milo"}.issubset(subject_participants)
    assert all(
        subject_participants[value].grammatical_role == "nsubj"
        and subject_participants[value].semantic_role == "unresolved"
        and subject_participants[value].evidence_ids
        for value in ("Nora", "Milo")
    )
    evidence = {item.evidence_id: item for item in subject_meaning.evidence}
    assert any(
        "source=nominal_coordination_shared_argument" in evidence[evidence_id].value
        for evidence_id in subject_participants["Nora"].evidence_ids
    )

    object_meaning = build_utterance_meaning_v2(
        "Nora repairs engine and machine", analyzer
    )
    object_event = object_meaning.events[0]
    object_surfaces = {item.mention_id: item.surface for item in object_meaning.mentions}
    object_participants = {
        object_surfaces[item.mention_id]: item for item in object_event.participants
    }
    assert {"engine", "machine"}.issubset(object_participants)
    assert all(
        object_participants[value].grammatical_role == "obj"
        and object_participants[value].semantic_role == "unresolved"
        and object_participants[value].evidence_ids
        for value in ("engine", "machine")
    )
    assert subject_meaning.executable is False
    assert object_meaning.executable is False


def test_predicate_relation_pos_backoff_is_document_counted_and_exportable():
    learner = PredicateRoleFrameLearner(min_support_documents=2)
    learner.observe(
        lemma="repair", roleset="repair.01", role="ARG1",
        grammatical_relation="obj", participant_upos="NOUN", document_id="doc-a",
    )
    learner.observe(
        lemma="repair", roleset="repair.01", role="ARG1",
        grammatical_relation="obj", participant_upos="PROPN", document_id="doc-b",
    )
    # Two documents are insufficient for a cross-POS generalization.
    assert learner.candidates("repair", "obj", "PRON") == ()
    learner.observe(
        lemma="repair", roleset="repair.01", role="ARG1",
        grammatical_relation="obj", participant_upos="NOUN", document_id="doc-c",
    )
    candidates = learner.candidates("repair", "obj", "PRON")
    assert len(candidates) == 1
    assert candidates[0].role == "ARG1"
    assert candidates[0].match_level == "predicate_relation_backoff"
    assert candidates[0].participant_upos == "ANY"
    assert candidates[0].support_documents == 3
    assert candidates[0].support_participant_pos == ("NOUN", "PROPN")
    assert len(candidates[0].support_evidence_refs) == 3
    assert learner.candidates("invent", "obj", "PRON") == ()
    assert learner._keys_by_predicate_relation[("repair", "obj")] == {
        ("repair", "obj", "NOUN"), ("repair", "obj", "PROPN"),
    }
    assert ("invent", "obj", "NOUN") not in learner._keys_by_predicate_relation.get(
        ("repair", "obj"), set()
    )

    compact = learner.to_compact_dict()
    assert "doc-a" not in repr(compact) and "doc-b" not in repr(compact)
    restored = PredicateRoleFrameLearner.from_compact_dict(compact)
    assert restored.candidates("repair", "obj", "PRON") == candidates
    assert restored._keys_by_predicate_relation[("repair", "obj")] == {
        ("repair", "obj", "NOUN"), ("repair", "obj", "PROPN"),
    }
    assert restored.summary()["training_documents"] == 3

    corrupted = dict(compact)
    corrupted["frames"] = [dict(compact["frames"][0])]
    corrupted["frames"][0]["support_documents"] = 3
    with pytest.raises(ValueError):
        PredicateRoleFrameLearner.from_compact_dict(corrupted)


def test_negation_is_retained_as_a_local_scope_hypothesis():
    meaning = build_utterance_meaning_v2(
        "Nora not repairs engine", _analyzer()
    )
    assert any(item.polarity == "negative" for item in meaning.events)
    assert any(item.kind == "negation" for item in meaning.scope_operators)
    assert meaning.executable is False


def test_unfamiliar_lemma_without_wordnet_entry_is_retained_unresolved():
    meaning = build_utterance_meaning_v2(
        "Nora zorbit engine", _analyzer(_graph())
    )
    zorbit = next(item for item in meaning.mentions if item.surface == "zorbit")
    assert zorbit.grounding_status == "unresolved"
    assert zorbit.entity_id is None
    assert not zorbit.candidates


def test_wordnet_candidate_limits_are_enforced():
    import pytest

    with pytest.raises(ValueError):
        build_utterance_meaning_v2(
            "Nora repairs engine", _analyzer(_graph()), max_senses_per_token=100
        )


def test_copular_clause_uses_predicative_complement_as_lexical_anchor():
    from wise_n.linguistic_transfer_v17 import EnglishLinguisticTransfer

    copular = ConlluSentence((
        ConlluToken(1, "Nora", "Nora", "PROPN", "_", 2, "nsubj"),
        ConlluToken(2, "is", "be", "AUX", "Tense=Pres", 0, "root"),
        ConlluToken(3, "engineer", "engineer", "NOUN", "_", 2, "attr"),
    ))
    analyzer = EnglishLinguisticTransfer().fit((copular, copular, copular))
    meaning = build_utterance_meaning_v2("Nora is engineer", analyzer)

    assert len(meaning.predicates) == 1
    assert meaning.predicates[0].lemma == "engineer"
    assert meaning.predicates[0].mention_id is not None
    assert len(meaning.events) == 1
    assert meaning.events[0].participants
    predicate_mention_id = meaning.predicates[0].mention_id
    assert all(
        item.mention_id != predicate_mention_id
        for item in meaning.events[0].participants
    )
    assert meaning.events[0].status == "candidate"


def test_semcor_context_model_adds_separate_ranked_candidates_without_selecting_sense():
    from wise_n.word_sense_v16 import SparseSenseDisambiguator, WordSenseExample

    graph = _graph()
    example = WordSenseExample(
        document_id="semcor-train-a",
        genre="news",
        sentence_id="sentence-1",
        token_index=2,
        lemma="engine",
        part_of_speech="n",
        gold_synset_id="n-engine",
        context_terms=("machine", "energy"),
        context_features=("w:machine", "w:energy", "R1:machine"),
    )
    model = SparseSenseDisambiguator()
    model.fit((example,), graph)
    meaning = build_utterance_meaning_v2(
        "Nora repairs engine",
        _analyzer(graph),
        sense_disambiguator=model,
        sense_model_parameters={"context_scale": 0.3},
    )

    engine = next(item for item in meaning.mentions if item.surface == "engine")
    model_edges = [
        item for item in meaning.relations
        if item.label == "candidate_sense_contextual_model"
        and item.source_id == engine.mention_id
    ]
    assert model_edges
    assert all(item.claim_status == "hypothesized" for item in model_edges)
    assert engine.grounding_status == "unresolved"
    assert engine.entity_id is None
    assert len(engine.candidates) == 1  # same synset from WordNet and model is deduplicated
    evidence = {item.evidence_id: item for item in meaning.evidence}
    supporting_kinds = {
        evidence[evidence_id].kind
        for evidence_id in engine.candidates[0].evidence_ids
    }
    assert "wordnet_sense_candidate" in supporting_kinds
    assert "semcor_contextual_sense_candidate" in supporting_kinds
    assert "token_analysis" in supporting_kinds
    assert meaning.executable is False


def test_contextual_model_abstains_on_lemma_absent_from_its_training_data():
    from wise_n.word_sense_v16 import SparseSenseDisambiguator, WordSenseExample

    graph = _graph()
    example = WordSenseExample(
        document_id="semcor-train-a",
        genre="news",
        sentence_id="sentence-1",
        token_index=2,
        lemma="engine",
        part_of_speech="n",
        gold_synset_id="n-engine",
        context_terms=("machine",),
        context_features=("w:machine",),
    )
    model = SparseSenseDisambiguator()
    model.fit((example,), graph)
    meaning = build_utterance_meaning_v2(
        "Nora zorbit engine",
        _analyzer(graph),
        sense_disambiguator=model,
    )
    zorbit = next(item for item in meaning.mentions if item.surface == "zorbit")
    assert zorbit.grounding_status == "unresolved"
    assert not any(
        item.label == "candidate_sense_contextual_model"
        and item.source_id == zorbit.mention_id
        for item in meaning.relations
    )


def test_passive_subject_is_not_mislabelled_as_active_agent_and_uses_masc_frame():
    from benchmarks.human_authored_meaning_eval_v1 import (
        GoldArgument, GoldPredicate, GoldSentence,
    )

    gold = GoldSentence(
        source="MASC-CONLL/CoNLL-2008",
        document_id="passive-training-document",
        sentence_id="passive-sentence-1",
        tokens=("The", "device", "was", "repaired", "by", "Nora"),
        pos=("DT", "NN", "VBD", "VBN", "IN", "NNP"),
        heads=(1, 3, 3, -1, 5, 3),
        dependency_relations=("DET", "SBJ", "AUX", "ROOT", "CASE", "ADV"),
        predicates=(
            GoldPredicate(
                token_index=3,
                surface="repaired",
                lemma="repair",
                roleset="01",
                arguments=(
                    GoldArgument(
                        role="ARG1",
                        start_token=1,
                        end_token=1,
                        grammatical_relation="SBJ",
                    ),
                ),
            ),
        ),
    )
    role_frames = PredicateRoleFrameLearner(min_support_documents=1)
    role_frames.fit_gold_sentences((gold,))
    assert [
        item.role for item in role_frames.candidates("repair", "nsubj:pass", "NOUN")
    ] == ["ARG1"]
    assert role_frames.candidates("repair", "nsubj", "NOUN") == ()

    passive_sentence = ConlluSentence((
        ConlluToken(1, "The", "the", "DET", "_", 2, "det"),
        ConlluToken(2, "device", "device", "NOUN", "_", 4, "nsubj:pass"),
        ConlluToken(3, "was", "be", "AUX", "Tense=Past", 4, "aux:pass"),
        ConlluToken(4, "repaired", "repair", "VERB", "VerbForm=Part|Tense=Past", 0, "root"),
        ConlluToken(5, "by", "by", "ADP", "_", 6, "case"),
        ConlluToken(6, "Nora", "Nora", "PROPN", "_", 4, "obl:agent"),
    ))
    analyzer = EnglishLinguisticTransfer().fit(
        (passive_sentence, passive_sentence, passive_sentence)
    )
    meaning = build_utterance_meaning_v2(
        "The device was repaired by Nora",
        analyzer,
        role_frames=role_frames,
    )
    event = next(item for item in meaning.events if
                 next(p.lemma for p in meaning.predicates if p.predicate_id == item.predicate_id) == "repair")
    device_mentions = [
        mention for mention in meaning.mentions if mention.surface == "device"
    ]
    assert device_mentions
    device_mention_id = device_mentions[0].mention_id
    device_roles = [
        participant for participant in event.participants
        if participant.mention_id == device_mention_id
    ]
    assert device_roles
    assert all(item.grammatical_role == "nsubj:pass" for item in device_roles)
    assert not any(
        relation.label == "candidate_propbank_role:01:ARG0"
        and relation.target_id == device_mention_id
        for relation in meaning.relations
    )
    assert any(
        relation.label == "candidate_propbank_role:01:ARG1"
        and relation.target_id == device_mention_id
        and relation.claim_status == "hypothesized"
        for relation in meaning.relations
    )


def test_every_raw_sentence_claim_has_source_evidence_and_exact_token_spans():
    meaning = build_utterance_meaning_v2(
        "Nora repairs engine", _analyzer(_graph())
    )
    evidence = {item.evidence_id: item for item in meaning.evidence}
    assert meaning.evidence
    for mention in meaning.mentions:
        assert mention.evidence_ids
        for evidence_id in mention.evidence_ids:
            record = evidence[evidence_id]
            if record.start is not None:
                assert meaning.text[record.start:record.end] == mention.surface
    for relation in meaning.relations:
        assert relation.evidence_ids
        assert all(evidence_id in evidence for evidence_id in relation.evidence_ids)
    for event in meaning.events:
        assert event.evidence_ids
        for participant in event.participants:
            assert participant.evidence_ids
    assert meaning.executable is False


def test_semcor_context_pos_mapping_preserves_function_words_and_modals():
    from wise_n.linguistic_transfer_v17 import TransferToken

    def token(upos, lemma, surface=None):
        return TransferToken(
            index=0,
            surface=surface or lemma,
            lemma=lemma,
            upos=upos,
            start=0,
            end=len(surface or lemma),
            morphology="uninflected",
            lemma_confidence=1.0,
            pos_confidence=1.0,
        )

    assert _transfer_upos_to_penn(token("PRON", "she")) == "PRP"
    assert _transfer_upos_to_penn(token("DET", "the")) == "DT"
    assert _transfer_upos_to_penn(token("ADP", "under")) == "IN"
    assert _transfer_upos_to_penn(token("CCONJ", "and")) == "CC"
    assert _transfer_upos_to_penn(token("AUX", "might")) == "MD"
    assert _transfer_upos_to_penn(token("AUX", "be")) == "VB"


def test_context_model_evidence_fingerprint_covers_features_not_just_sense_counts():
    from wise_n.word_sense_v16 import SparseSenseDisambiguator, WordSenseExample

    graph = _graph()
    common = dict(
        document_id="training-doc",
        genre="news",
        sentence_id="sentence-1",
        token_index=2,
        lemma="engine",
        part_of_speech="n",
        gold_synset_id="n-engine",
        context_terms=("machine",),
    )
    model_a = SparseSenseDisambiguator()
    model_b = SparseSenseDisambiguator()
    model_a.fit((
        WordSenseExample(**common, context_features=("w:machine", "R1:machine")),
    ), graph)
    model_b.fit((
        WordSenseExample(**common, context_features=("w:vehicle", "R1:vehicle")),
    ), graph)
    assert model_a.sense_counts == model_b.sense_counts
    assert model_a.feature_counts != model_b.feature_counts

    meaning_a = build_utterance_meaning_v2(
        "Nora repairs engine", _analyzer(graph), sense_disambiguator=model_a
    )
    meaning_b = build_utterance_meaning_v2(
        "Nora repairs engine", _analyzer(graph), sense_disambiguator=model_b
    )
    snapshot_a = next(
        item.source_ref for item in meaning_a.evidence
        if item.kind == "semcor_context_model_snapshot"
    )
    snapshot_b = next(
        item.source_ref for item in meaning_b.evidence
        if item.kind == "semcor_context_model_snapshot"
    )
    assert snapshot_a != snapshot_b
    assert meaning_a.executable is False and meaning_b.executable is False


def test_wordnet_role_and_hypernym_indexes_are_reused_across_utterances():
    graph = _graph()
    roles_a = _wordnet_role_link_index(graph)
    roles_b = _wordnet_role_link_index(graph)
    assert roles_a is roles_b
    lineage_a = _synset_lineage(graph, "s-engine", max_hops=2)
    lineage_b = _synset_lineage(graph, "s-engine", max_hops=2)
    assert lineage_a is lineage_b
    assert lineage_a["n-engine"] == 0
    assert "n-machine" in lineage_a


def test_repeated_word_occurrences_receive_distinct_sense_evidence_ids():
    text = "Nora repairs engine and Nora repairs engine"
    meaning = build_utterance_meaning_v2(text, _analyzer(_graph()))
    engine_mentions = [
        item for item in meaning.mentions if item.surface.casefold() == "engine"
    ]
    assert len(engine_mentions) == 2
    evidence = {item.evidence_id: item for item in meaning.evidence}

    wordnet_evidence_by_occurrence = []
    for mention in engine_mentions:
        candidate_ids = {
            evidence_id
            for candidate in mention.candidates
            for evidence_id in candidate.evidence_ids
        }
        candidate_ids.update(mention.evidence_ids)
        wordnet_evidence_by_occurrence.append({
            evidence_id for evidence_id in candidate_ids
            if evidence[evidence_id].kind == "wordnet_sense_candidate"
        })
    assert wordnet_evidence_by_occurrence[0]
    assert wordnet_evidence_by_occurrence[1]
    assert wordnet_evidence_by_occurrence[0].isdisjoint(
        wordnet_evidence_by_occurrence[1]
    )


def test_generated_sentence_graph_passes_evidence_reasoner_without_promoting_roles():
    from wise_n.utterance_rulebook_v1 import UtteranceRuleReasoner

    meaning = build_utterance_meaning_v2(
        "Nora repairs engine", _analyzer(_graph())
    )
    result = UtteranceRuleReasoner().reason(meaning)
    audit = result.evidence_audit

    assert result.executable is False
    assert audit.input_evidence_count == len(meaning.evidence)
    assert audit.orphan_evidence_ids == ()
    assert audit.truth_bearing_fact_count > 0
    assert not any(item.predicate == "semantic_role" for item in result.derived_facts)
    assert all(item.evidence_ids for item in result.derived_facts)
    assert all(item.evidence for item in result.derived_facts)


def test_content_free_utterance_does_not_emit_orphan_model_snapshot_evidence():
    from wise_n.utterance_rulebook_v1 import UtteranceRuleReasoner

    meaning = build_utterance_meaning_v2("", _analyzer(_graph()))
    result = UtteranceRuleReasoner().reason(meaning)

    assert meaning.mentions == ()
    assert meaning.predicates == ()
    assert meaning.events == ()
    assert meaning.evidence == ()
    assert result.evidence_audit.orphan_evidence_ids == ()
    assert result.evidence_audit.orphan_evidence_kinds == ()
    assert result.evidence_audit.input_evidence_count == 0
    assert result.executable is False


def test_semcor_evidence_fingerprint_changes_when_scoring_parameters_change():
    from wise_n.word_sense_v16 import SparseSenseDisambiguator, WordSenseExample

    graph = _graph()
    model = SparseSenseDisambiguator()
    model.fit(
        (
            WordSenseExample(
                document_id="parameter-train",
                genre="news",
                sentence_id="sentence-1",
                token_index=1,
                lemma="engine",
                part_of_speech="n",
                gold_synset_id="n-engine",
                context_terms=("machine",),
                context_features=("w:machine", "R1:machine"),
            ),
        ),
        graph,
    )
    analyzer = _analyzer(graph)
    first = build_utterance_meaning_v2(
        "Nora repairs engine",
        analyzer,
        sense_disambiguator=model,
        sense_model_parameters={"context_scale": 0.3, "prior_weight": 0.75},
    )
    second = build_utterance_meaning_v2(
        "Nora repairs engine",
        analyzer,
        sense_disambiguator=model,
        sense_model_parameters={"context_scale": 0.1, "prior_weight": 0.75},
    )
    repeated = build_utterance_meaning_v2(
        "Nora repairs engine",
        analyzer,
        sense_disambiguator=model,
        sense_model_parameters={"context_scale": 0.3, "prior_weight": 0.75},
    )
    first_ref = next(
        item.source_ref for item in first.evidence
        if item.kind == "semcor_context_model_snapshot"
    )
    second_ref = next(
        item.source_ref for item in second.evidence
        if item.kind == "semcor_context_model_snapshot"
    )
    repeated_ref = next(
        item.source_ref for item in repeated.evidence
        if item.kind == "semcor_context_model_snapshot"
    )
    assert first_ref != second_ref
    assert first_ref == repeated_ref


def test_predicted_graph_evidence_contract_accepts_a_clean_candidate_graph():
    from wise_n.utterance_rulebook_v1 import UtteranceRuleReasoner

    meaning = build_utterance_meaning_v2(
        "Nora repairs engine", _analyzer(_graph())
    )
    reasoning = UtteranceRuleReasoner().reason(meaning)

    _enforce_predicted_graph_evidence_contract(meaning, reasoning)


def test_predicted_graph_evidence_contract_rejects_orphan_evidence():
    from wise_n.utterance_meaning_v1 import MeaningEvidence
    from wise_n.utterance_rulebook_v1 import UtteranceRuleReasoner

    meaning = build_utterance_meaning_v2(
        "Nora repairs engine", _analyzer(_graph())
    )
    broken = replace(
        meaning,
        evidence=meaning.evidence + (
            MeaningEvidence(
                "ev-orphan-contract-test",
                "unattached_candidate_support",
                "unused candidate source",
                "test_fixture",
            ),
        ),
    )
    reasoning = UtteranceRuleReasoner().reason(broken)

    with pytest.raises(RuntimeError, match="orphan_evidence_kinds"):
        _enforce_predicted_graph_evidence_contract(broken, reasoning)


def test_predicted_graph_evidence_contract_rejects_relations_without_evidence():
    from wise_n.utterance_meaning_v1 import (
        EntityNode,
        SemanticRelation,
        UtteranceMeaning,
    )
    from wise_n.utterance_rulebook_v1 import UtteranceRuleReasoner

    meaning = UtteranceMeaning(
        utterance_id="relation-without-evidence",
        text="Alpha beta",
        entities=(
            EntityNode("entity-alpha", "Alpha"),
            EntityNode("entity-beta", "beta"),
        ),
        relations=(
            SemanticRelation(
                relation_id="relation-alpha-beta",
                source_id="entity-alpha",
                label="associated_with",
                target_id="entity-beta",
                relation_type="semantic_relation",
                claim_status="hypothesized",
            ),
        ),
    )
    reasoning = UtteranceRuleReasoner().reason(meaning)

    with pytest.raises(RuntimeError, match="relations_without_source_evidence"):
        _enforce_predicted_graph_evidence_contract(meaning, reasoning)


def test_predicted_graph_evidence_contract_rejects_promoted_unreviewed_roles():
    from wise_n.utterance_meaning_v1 import (
        EventFrame,
        MeaningEvidence,
        MeaningMention,
        PredicateNode,
        RoleAssignment,
        UtteranceMeaning,
    )
    from wise_n.utterance_rulebook_v1 import UtteranceRuleReasoner

    meaning = UtteranceMeaning(
        utterance_id="role-promotion-contract",
        text="Ruth",
        mentions=(
            MeaningMention(
                "mention-ruth-contract",
                "Ruth",
                0,
                4,
                evidence_ids=("ev-role-contract",),
            ),
        ),
        predicates=(PredicateNode("predicate-give-contract", "give"),),
        events=(
            EventFrame(
                event_id="event-give-contract",
                predicate_id="predicate-give-contract",
                participants=(
                    RoleAssignment(
                        mention_id="mention-ruth-contract",
                        semantic_role="giver",
                        grammatical_role="nsubj",
                        evidence_ids=("ev-role-contract",),
                    ),
                ),
                status="selected",
                claim_status="asserted",
                evidence_ids=("ev-event-contract",),
            ),
        ),
        evidence=(
            MeaningEvidence(
                "ev-role-contract", "human_role_review",
                "Ruth is giver", "reviewer",
            ),
            MeaningEvidence(
                "ev-event-contract", "human_event_review",
                "give event is asserted", "reviewer",
            ),
        ),
    )
    reasoning = UtteranceRuleReasoner().reason(meaning)
    assert len(reasoning.semantic_roles) == 1

    with pytest.raises(RuntimeError, match="unreviewed_semantic_roles_promoted"):
        _enforce_predicted_graph_evidence_contract(meaning, reasoning)



def test_shared_semantic_system_connects_semcor_and_role_frame_candidates():
    graph = _graph()
    analyzer = _analyzer(graph)
    examples = [
        WordSenseExample(
            document_id=f"bank-finance-{index}", genre="press_reportage",
            sentence_id=f"bank-finance-{index}-s1", token_index=1,
            lemma="bank", part_of_speech="n", gold_synset_id="n-bank-finance",
            context_terms=("deposit", "loan"),
            context_features=("w:deposit", "w:loan", "L1:deposit", "R1:loan"),
        )
        for index in range(3)
    ] + [
        WordSenseExample(
            document_id=f"bank-river-{index}", genre="fiction_general",
            sentence_id=f"bank-river-{index}-s1", token_index=1,
            lemma="bank", part_of_speech="n", gold_synset_id="n-bank-river",
            context_terms=("water", "shore"),
            context_features=("w:water", "w:shore", "L1:water", "R1:shore"),
        )
        for index in range(3)
    ]
    sense_model = SparseSenseDisambiguator()
    sense_model.fit(examples, graph)
    parameters = {
        "feature_alpha": 0.5,
        "prior_weight": 0.35,
        "context_scale": 0.3,
        "word_weight": 0.65,
        "position_weight": 1.25,
        "pos_weight": 0.75,
        "wide_context_weight": 0.0,
        "syntactic_weight": 0.0,
        "semantic_weight": 0.0,
        "role_relation_weight": 0.0,
    }
    role_frames = PredicateRoleFrameLearner(min_support_documents=2)
    for document in ("repair-a", "repair-b"):
        role_frames.observe(
            lemma="repair", roleset="repair.01", role="ARG0",
            grammatical_relation="nsubj", participant_upos="PROPN",
            document_id=document,
        )
        role_frames.observe(
            lemma="repair", roleset="repair.01", role="ARG1",
            grammatical_relation="obj", participant_upos="NOUN",
            document_id=document,
        )

    system = SharedSemanticSystemV1(
        analyzer, role_frames=role_frames,
        sense_disambiguator=sense_model,
        sense_model_parameters=parameters,
    )
    result = system.interpret_utterance("Nora repairs bank")
    assert any(
        item.kind == "semcor_contextual_sense_candidate"
        for item in result.meaning.evidence
    )
    assert any(
        item.label.startswith("candidate_propbank_role:repair.01:")
        for item in result.meaning.relations
    )
    assert all(item.semantic_role == "unresolved" for event in result.meaning.events
               for item in event.participants)
    assert result.executable is False


def test_marker_conditioned_role_frames_take_precedence_and_roundtrip():
    learner = PredicateRoleFrameLearner(min_support_documents=2)
    for doc in ("d1", "d2", "d3"):
        learner.observe(
            lemma="send", roleset="send.01", role="ARG1",
            grammatical_relation="obl", participant_upos="NOUN", document_id=doc,
        )
    for doc in ("d1", "d2"):
        learner.observe(
            lemma="send", roleset="send.01", role="ARG2",
            grammatical_relation="obl", participant_upos="NOUN", document_id=doc,
            marker="to",
        )
    generic = learner.candidates("send", "obl", "NOUN")
    marked = learner.candidates("send", "obl", "NOUN", marker="to")
    assert {item.role for item in generic} == {"ARG1", "ARG2"}
    assert [item.role for item in marked] == ["ARG2"]
    assert marked[0].match_level == "exact_marker"
    assert marked[0].marker == "to"
    restored = PredicateRoleFrameLearner.from_compact_dict(learner.to_compact_dict())
    assert restored.candidates("send", "obl", "NOUN", marker="to") == marked


def test_fit_gold_sentences_extracts_single_ud_case_marker():
    from types import SimpleNamespace
    sentence = SimpleNamespace(
        document_id="doc-marker",
        tokens=("Nora", "sent", "parcel", "to", "customer"),
        pos=("NNP", "VBD", "NN", "IN", "NN"),
        heads=(1, -1, 1, 4, 1),
        dependency_relations=("nsubj", "root", "obj", "case", "obl"),
        predicates=(SimpleNamespace(
            token_index=1, lemma="send", roleset="send.01",
            arguments=(SimpleNamespace(start_token=4, end_token=4, grammatical_relation="obl", role="ARG1"),),
        ),),
    )
    learner = PredicateRoleFrameLearner(min_support_documents=1)
    learner.fit_gold_sentences((sentence,))
    assert learner._marker_counts[("send", "obl", "NOUN", "to")][("send.01", "ARG1")] == 1


def test_marker_conditioned_role_frames_are_opt_in_at_meaning_builder():
    training = ConlluSentence((
        ConlluToken(1, "Nora", "Nora", "PROPN", "_", 2, "nsubj"),
        ConlluToken(2, "sends", "send", "VERB", "Tense=Pres", 0, "root"),
        ConlluToken(3, "parcel", "parcel", "NOUN", "_", 2, "obj"),
        ConlluToken(4, "to", "to", "ADP", "_", 5, "case"),
        ConlluToken(5, "customer", "customer", "NOUN", "_", 2, "obl"),
    ))
    training2 = ConlluSentence((
        ConlluToken(1, "Maya", "Maya", "PROPN", "_", 2, "nsubj"),
        ConlluToken(2, "sends", "send", "VERB", "Tense=Pres", 0, "root"),
        ConlluToken(3, "package", "package", "NOUN", "_", 2, "obj"),
        ConlluToken(4, "to", "to", "ADP", "_", 5, "case"),
        ConlluToken(5, "buyer", "buyer", "NOUN", "_", 2, "obl"),
    ))
    analyzer = EnglishLinguisticTransfer().fit((training, training2))
    analysis = analyzer.analyze("Nora sends parcel to customer")
    assert any(item.relation == "obl" and item.marker == "to" for item in analysis.arguments)
    frames = PredicateRoleFrameLearner(min_support_documents=2)
    for doc in ("role-doc-1", "role-doc-2"):
        frames.observe(
            lemma="send", roleset="send.01", role="ARG1",
            grammatical_relation="obl", participant_upos="NOUN", document_id=doc,
        )
        frames.observe(
            lemma="send", roleset="send.01", role="ARG2",
            grammatical_relation="obl", participant_upos="NOUN", document_id=doc,
            marker="to",
        )
    generic = build_utterance_meaning_v2(
        "Nora sends parcel to customer", analyzer, role_frames=frames
    )
    marker_conditioned = build_utterance_meaning_v2(
        "Nora sends parcel to customer", analyzer, role_frames=frames,
        use_marker_conditioned_role_frames=True,
    )
    generic_labels = {item.label for item in generic.relations}
    marked_labels = {item.label for item in marker_conditioned.relations}
    assert "candidate_propbank_role:send.01:ARG1" in generic_labels
    assert "candidate_propbank_role:send.01:ARG2" in generic_labels
    assert "candidate_propbank_role:send.01:ARG2" in marked_labels
    assert "candidate_propbank_role:send.01:ARG1" not in marked_labels
    with pytest.raises(TypeError):
        build_utterance_meaning_v2(
            "Nora sends parcel to customer", analyzer,
            use_marker_conditioned_role_frames="yes",
        )
