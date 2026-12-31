from __future__ import annotations

from wise_n.english_meaning_graph_v2 import (
    PredicateRoleFrameLearner,
    build_utterance_meaning_v2,
)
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
