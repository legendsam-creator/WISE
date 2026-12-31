from __future__ import annotations

from types import SimpleNamespace

from wise_n.grammar_chart_parser_v1 import (
    Alternative, GrammarChartParser, PackedForest,
)
from wise_n.grammar_composition_v1 import (
    compose_grammar_meaning,
    parse_and_compose_grammar_meaning,
)
from wise_n.linguistic_transfer_v17 import (
    LINGUISTIC_TRANSFER_SCHEMA,
    LinguisticTransferAnalysis,
    TransferToken,
)
from wise_n.utterance_meaning_v1 import (
    EventFrame, MeaningMention, PredicateNode, UtteranceMeaning,
)


def _analysis(text, words):
    tokens = []
    cursor = 0
    for index, (surface, upos, lemma) in enumerate(words):
        start = text.index(surface, cursor)
        end = start + len(surface)
        cursor = end
        tokens.append(TransferToken(
            index=index, surface=surface, lemma=lemma, upos=upos,
            start=start, end=end, morphology="unknown",
            lemma_confidence=1.0, pos_confidence=1.0,
        ))
    return LinguisticTransferAnalysis(
        schema=LINGUISTIC_TRANSFER_SCHEMA, text=text, tokens=tuple(tokens),
        arguments=(), features=(), morphology_coverage=1.0,
        pos_coverage=1.0, semantic_grounding_coverage=0.0,
    )


def _mention(text, identifier, surface, kind="entity"):
    start = text.index(surface)
    return MeaningMention(
        mention_id=identifier, surface=surface, start=start,
        end=start + len(surface), mention_type=kind,
        grounding_status="not_required" if kind == "predicate" else "unresolved",
    )


def _meaning(text, entities, predicates):
    mentions = []
    predicate_nodes = []
    for identifier, surface in entities:
        mentions.append(_mention(text, identifier, surface))
    for identifier, surface, lemma in predicates:
        mention_id = f"m-{identifier}"
        mentions.append(_mention(text, mention_id, surface, "predicate"))
        predicate_nodes.append(PredicateNode(
            predicate_id=identifier, lemma=lemma, mention_id=mention_id,
        ))
    return UtteranceMeaning(
        utterance_id="test-utterance", text=text,
        mentions=tuple(mentions), predicates=tuple(predicate_nodes),
    )


def _alt(identifier, symbol, start, end, head, left=None, right=None, score=0.0):
    return Alternative(
        alternative_id=identifier, symbol=symbol, start=start, end=end,
        score=score, rule_id=f"rule-{identifier}",
        left_id=left.alternative_id if left else None,
        right_id=right.alternative_id if right else None,
        left=left, right=right, head_index=head,
    )


def _forest(tokens, root, nodes):
    return PackedForest(
        schema="WISE.GrammarChartParser.v1", tokens=tuple(tokens),
        alternatives=tuple((root, *nodes)), roots=(root.alternative_id,),
        complete=True, truncated=False,
    )


def test_embedded_xcomp_preserves_multiple_controller_candidates():
    text = "The team persuaded researchers to leave."
    words = [
        ("The", "DET", "the"), ("team", "NOUN", "team"),
        ("persuaded", "VERB", "persuade"), ("researchers", "NOUN", "researcher"),
        ("to", "PART", "to"), ("leave", "VERB", "leave"),
        (".", "PUNCT", "."),
    ]
    analysis = _analysis(text, words)
    meaning = _meaning(
        text,
        (("m-team", "team"), ("m-researchers", "researchers")),
        (("p-persuade", "persuaded", "persuade"), ("p-leave", "leave", "leave")),
    )

    team = _alt("team", "NP|nsubj", 0, 2, 1)
    researchers = _alt("researchers", "NP|obj", 3, 4, 3)
    mark = _alt("mark-to", "FRAG|mark", 4, 5, 4)
    leave_word = _alt("leave-word", "VERB", 5, 6, 5)
    xcomp = _alt("xcomp", "S|xcomp", 4, 6, 5, mark, leave_word)
    verb = _alt("persuaded-word", "VERB", 2, 3, 2)
    vp = _alt("matrix-vp", "VP", 2, 6, 2, verb, xcomp)
    matrix = _alt("matrix", "S", 0, 7, 2, team, vp)
    forest = _forest([word[0] for word in words], matrix, [
        team, researchers, mark, leave_word, xcomp, verb, vp,
    ])

    # The object belongs to the matrix predicate, not the xcomp. Add it as
    # a separate relation-marked child in a packed path for the test fixture.
    matrix_left = _alt("matrix-left", "@matrix-left", 0, 4, 2, team, researchers)
    matrix_with_object = _alt(
        "matrix-with-object", "S", 0, 7, 2, matrix_left, vp,
    )
    forest = _forest([word[0] for word in words], matrix_with_object, [
        team, researchers, mark, leave_word, xcomp, verb, vp, matrix_left,
    ])
    result = compose_grammar_meaning(meaning, analysis, forest)

    xcomp_links = [
        item for item in result.meaning.relations
        if item.relation_type == "open_complement_candidate"
    ]
    assert any(item.source_id == "p-persuade" and item.target_id == "p-leave"
               for item in xcomp_links)
    controllers = [
        item for item in result.meaning.relations
        if item.relation_type == "control_or_raising_subject_candidate"
    ]
    assert {item.source_id for item in controllers} == {"m-team", "m-researchers"}
    assert all(item.label == "nsubj:xsubj" for item in controllers)
    assert all(item.claim_status == "hypothesized" for item in controllers)
    assert result.control_candidates == 2
    assert result.executable is False


def test_relative_clause_builds_antecedent_link_and_relative_ref_candidate():
    text = "The pilot who arrived waved."
    words = [
        ("The", "DET", "the"), ("pilot", "NOUN", "pilot"),
        ("who", "PRON", "who"), ("arrived", "VERB", "arrive"),
        ("waved", "VERB", "wave"), (".", "PUNCT", "."),
    ]
    analysis = _analysis(text, words)
    meaning = _meaning(
        text, (("m-pilot", "pilot"),),
        (("p-arrive", "arrived", "arrive"), ("p-wave", "waved", "wave")),
    )
    who = _mention(text, "m-who", "who")
    meaning = UtteranceMeaning(
        utterance_id=meaning.utterance_id, text=text,
        mentions=(*meaning.mentions, who),
        predicates=meaning.predicates,
    )

    relative_subject = _alt("relative-subject", "NP|nsubj", 2, 3, 2)
    arrive_word = _alt("arrive-word", "VERB", 3, 4, 3)
    relative = _alt(
        "relative-clause", "S|acl:relcl", 2, 4, 3,
        relative_subject, arrive_word,
    )
    pilot_word = _alt("pilot-word", "NOUN", 1, 2, 1)
    pilot_phrase = _alt(
        "pilot-phrase", "NP|nsubj", 1, 4, 1,
        pilot_word, relative,
    )
    wave_word = _alt("wave-word", "VERB", 4, 5, 4)
    root = _alt("relative-root", "S", 1, 6, 4, pilot_phrase, wave_word)
    forest = _forest([word[0] for word in words], root, [
        relative_subject, arrive_word, relative, pilot_word,
        pilot_phrase, wave_word,
    ])
    result = compose_grammar_meaning(meaning, analysis, forest)

    relative_links = [
        item for item in result.meaning.relations
        if item.relation_type == "relative_clause_candidate"
    ]
    assert any(item.source_id == "m-pilot" and item.target_id == "p-arrive"
               for item in relative_links)
    ref_links = [
        item for item in result.meaning.relations
        if item.relation_type == "relative_reference_candidate"
    ]
    assert any(item.source_id == "m-pilot" and item.target_id == "m-who"
               and item.label == "ref" for item in ref_links)
    assert result.executable is False



def test_non_relative_acl_builds_adnominal_clause_candidate():
    text = "The aircraft damaged landed."
    words = [
        ("The", "DET", "the"), ("aircraft", "NOUN", "aircraft"),
        ("damaged", "VERB", "damage"), ("landed", "VERB", "land"),
        (".", "PUNCT", "."),
    ]
    analysis = _analysis(text, words)
    meaning = _meaning(
        text, (("m-aircraft", "aircraft"),),
        (("p-damaged", "damaged", "damage"), ("p-landed", "landed", "land")),
    )
    damaged_word = _alt("damaged-word", "VERB", 2, 3, 2)
    acl = _alt("adnominal-clause", "S|acl", 2, 3, 2, damaged_word)
    aircraft_word = _alt("aircraft-word", "NOUN", 1, 2, 1)
    aircraft_phrase = _alt("aircraft-phrase", "NP|nsubj", 1, 3, 1, aircraft_word, acl)
    landed_word = _alt("landed-word", "VERB", 3, 4, 3)
    root = _alt("adnominal-root", "S", 1, 5, 3, aircraft_phrase, landed_word)
    forest = _forest([word[0] for word in words], root, [
        damaged_word, acl, aircraft_word, aircraft_phrase, landed_word,
    ])
    result = compose_grammar_meaning(meaning, analysis, forest)
    adnominal = [
        item for item in result.meaning.relations
        if item.relation_type == "adnominal_clause_candidate"
    ]
    assert any(
        item.source_id == "m-aircraft" and item.target_id == "p-damaged"
        and item.label == "acl" for item in adnominal
    )
    assert not any(item.relation_type == "relative_clause_candidate"
                   for item in result.meaning.relations)
    assert result.executable is False


def test_adverbial_attachment_uses_marker_evidence_without_forcing_ambiguous_markers():
    text = "Researchers left because it rained."
    words = [
        ("Researchers", "NOUN", "researcher"), ("left", "VERB", "leave"),
        ("because", "SCONJ", "because"), ("it", "PRON", "it"),
        ("rained", "VERB", "rain"), (".", "PUNCT", "."),
    ]
    analysis = _analysis(text, words)
    meaning = _meaning(
        text, (("m-researchers", "Researchers"), ("m-it", "it")),
        (("p-left", "left", "leave"), ("p-rain", "rained", "rain")),
    )
    main_subject = _alt("main-subject", "NP|nsubj", 0, 1, 0)
    because = _alt("because", "FRAG|mark", 2, 3, 2)
    subordinate_subject = _alt("sub-subject", "NP|nsubj", 3, 4, 3)
    rain_word = _alt("rain-word", "VERB", 4, 5, 4)
    advcl = _alt(
        "advcl", "S|advcl", 2, 5, 4,
        _alt("advcl-left", "@advcl-left", 2, 4, 4, because, subordinate_subject),
        rain_word,
    )
    left_word = _alt("left-word", "VERB", 1, 2, 1)
    main = _alt("main", "S", 0, 6, 1, main_subject, left_word)
    root = _alt("root", "S", 0, 5, 1, main_subject, advcl)
    advcl_left = advcl.left
    forest = _forest([word[0] for word in words], root, [
        main_subject, because, subordinate_subject, rain_word, advcl,
        advcl_left, left_word, main,
    ])
    result = compose_grammar_meaning(meaning, analysis, forest)
    adverbial = [
        item for item in result.meaning.relations
        if item.relation_type == "causal_adverbial_candidate"
    ]
    assert any(item.label == "because" and item.source_id == "p-left"
               and item.target_id == "p-rain" for item in adverbial)


def test_coordination_proposes_shared_subject_only_when_conjunct_lacks_one():
    text = "Researchers tested and published results."
    words = [
        ("Researchers", "NOUN", "researcher"), ("tested", "VERB", "test"),
        ("and", "CCONJ", "and"), ("published", "VERB", "publish"),
        ("results", "NOUN", "result"), (".", "PUNCT", "."),
    ]
    analysis = _analysis(text, words)
    meaning = _meaning(
        text, (("m-researchers", "Researchers"), ("m-results", "results")),
        (("p-test", "tested", "test"), ("p-publish", "published", "publish")),
    )
    subject = _alt("subject", "NP|nsubj", 0, 1, 0)
    cc = _alt("and", "FRAG|cc", 2, 3, 2)
    published_word = _alt("published-word", "VERB", 3, 4, 3)
    result = _alt("result-object", "NP|obj", 4, 5, 4)
    conjunct_left = _alt("conjunct-left", "@conjunct-left", 2, 4, 3, cc, published_word)
    conjunct = _alt(
        "conjunct", "S|conj", 2, 5, 3, conjunct_left, result,
    )
    tested_word = _alt("tested-word", "VERB", 1, 2, 1)
    root = _alt("coord-root", "S", 0, 6, 1, subject, conjunct)
    forest = _forest([word[0] for word in words], root, [
        subject, cc, published_word, result, conjunct, conjunct_left, tested_word,
    ])
    result = compose_grammar_meaning(meaning, analysis, forest)

    shared = [
        item for item in result.meaning.relations
        if item.relation_type == "coordination_shared_argument_candidate"
    ]
    assert any(item.source_id == "m-researchers" and item.target_id == "p-publish"
               and item.label == "nsubj:shared" for item in shared)
    assert result.shared_argument_candidates == 1


def test_chart_attachments_remain_ambiguous_and_evidence_backed():
    text = "Ruth said that Ben left."
    words = [
        ("Ruth", "PROPN", "Ruth"), ("said", "VERB", "say"),
        ("that", "SCONJ", "that"), ("Ben", "PROPN", "Ben"),
        ("left", "VERB", "leave"), (".", "PUNCT", "."),
    ]
    analysis = _analysis(text, words)
    meaning = _meaning(
        text, (("m-ruth", "Ruth"), ("m-ben", "Ben")),
        (("p-say", "said", "say"), ("p-leave", "left", "leave")),
    )
    subordinate = _alt("sub", "S|ccomp", 2, 5, 4)
    alt_a = _alt("root-a", "S", 0, 6, 1, _alt("ruth-a", "NP|nsubj", 0, 1, 0), subordinate)
    alt_b = _alt("root-b", "S", 0, 6, 1, _alt("ruth-b", "NP|obj", 0, 1, 0), subordinate)
    forest = PackedForest(
        schema="WISE.GrammarChartParser.v1",
        tokens=tuple(word[0] for word in words),
        alternatives=(alt_a, alt_b, subordinate, alt_a.left, alt_b.left),
        roots=("root-a", "root-b"),
        complete=True,
        truncated=False,
    )
    result = compose_grammar_meaning(meaning, analysis, forest)

    assert any(item.reason.startswith("multiple_chart_attachment_candidates")
               for item in result.meaning.unresolved)
    assert all(item.claim_status == "hypothesized" for item in result.meaning.relations)
    assert result.executable is False



def test_controller_candidates_must_share_the_same_complete_parse_path():
    text = "Researchers plan to leave."
    words = [
        ("Researchers", "NOUN", "researcher"), ("plan", "VERB", "plan"),
        ("to", "PART", "to"), ("leave", "VERB", "leave"),
        (".", "PUNCT", "."),
    ]
    analysis = _analysis(text, words)
    meaning = _meaning(
        text, (("m-researchers", "Researchers"),),
        (("p-plan", "plan", "plan"), ("p-leave", "leave", "leave")),
    )

    plan_a = _alt("plan-a", "VERB", 1, 2, 1)
    mark_a = _alt("to-a", "PARTP|mark", 2, 3, 2)
    leave_a = _alt("leave-a", "VERB", 3, 4, 3)
    xcomp_a = _alt("xcomp-a", "S|xcomp", 2, 4, 3, mark_a, leave_a)
    sentence_a = _alt("sentence-a", "S", 0, 5, 1, plan_a, xcomp_a)
    root_a = _alt("root-a", "START", 0, 5, 1, sentence_a)

    subject_b = _alt("subject-b", "NP|nsubj", 0, 1, 0)
    plan_b = _alt("plan-b", "VERB", 1, 2, 1)
    sentence_b = _alt("sentence-b", "S", 0, 5, 1, subject_b, plan_b)
    root_b = _alt("root-b", "START", 0, 5, 1, sentence_b)
    forest = PackedForest(
        schema="WISE.GrammarChartParser.v1",
        tokens=tuple(word[0] for word in words),
        alternatives=(
            root_a, sentence_a, plan_a, mark_a, leave_a, xcomp_a,
            root_b, sentence_b, subject_b, plan_b,
        ),
        roots=("root-a", "root-b"),
        complete=True,
        truncated=False,
    )

    result = compose_grammar_meaning(meaning, analysis, forest)
    assert any(
        item.relation_type == "open_complement_candidate"
        for item in result.meaning.relations
    )
    assert not any(
        item.relation_type == "control_or_raising_subject_candidate"
        for item in result.meaning.relations
    )



def test_public_parse_and_compose_entry_point_uses_fitted_chart_parser():
    text = "Ruth arrived."
    words = [
        ("Ruth", "PROPN", "Ruth"),
        ("arrived", "VERB", "arrive"),
        (".", "PUNCT", "."),
    ]
    analysis = _analysis(text, words)
    meaning = _meaning(
        text, (("m-ruth", "Ruth"),),
        (("p-arrive", "arrived", "arrive"),),
    )
    subject = _alt("api-subject", "NP|nsubj", 0, 1, 0)
    predicate = _alt("api-predicate", "VERB", 1, 2, 1)
    root = _alt("api-root", "START", 0, 3, 1, subject, predicate)
    forest = _forest([item[0] for item in words], root, [subject, predicate])

    class FakeFittedParser:
        def __init__(self):
            self.calls = 0

        def parse_transfer(self, source_analysis):
            assert source_analysis is analysis
            self.calls += 1
            return forest

    parser = FakeFittedParser()
    result = parse_and_compose_grammar_meaning(parser, meaning, analysis)

    assert parser.calls == 1
    assert result.forest is forest
    assert result.meaning.utterance_id == meaning.utterance_id
    assert result.executable is False



def test_real_binarized_chart_recovers_all_siblings_under_the_true_lexical_head():
    text = "Ruth persuaded Ben to leave."
    words = [
        ("Ruth", "PROPN", "Ruth"),
        ("persuaded", "VERB", "persuade"),
        ("Ben", "PROPN", "Ben"),
        ("to", "PART", "to"),
        ("leave", "VERB", "leave"),
        (".", "PUNCT", "."),
    ]
    training = SimpleNamespace(
        document_id="train-controller-tree",
        sentence_id="train-controller-tree:1",
        tokens=tuple(item[0] for item in words),
        pos=tuple(item[1] for item in words),
        heads=(1, -1, 1, 4, 1, 1),
        dependency_relations=("nsubj", "root", "obj", "mark", "xcomp", "punct"),
        split="train",
    )
    parser = GrammarChartParser().fit((training,))
    forest = parser.parse(training.tokens)
    assert forest.complete

    analysis = _analysis(text, words)
    meaning = _meaning(
        text,
        (("m-ruth-real", "Ruth"), ("m-ben-real", "Ben")),
        (("p-persuade-real", "persuaded", "persuade"),
         ("p-leave-real", "leave", "leave")),
    )
    composed = compose_grammar_meaning(meaning, analysis, forest)
    arcs = {
        (item.governor_index, item.dependent_index, item.relation)
        for item in composed.attachments.candidates
    }

    assert (1, 0, "nsubj") in arcs
    assert (1, 2, "obj") in arcs
    assert (1, 4, "xcomp") in arcs
    assert (4, 3, "mark") in arcs
    controllers = {
        item.source_id for item in composed.meaning.relations
        if item.relation_type == "control_or_raising_subject_candidate"
    }
    assert controllers == {"m-ruth-real", "m-ben-real"}
