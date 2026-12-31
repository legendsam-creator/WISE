from __future__ import annotations

from wise_n.utterance_meaning_v1 import (
    EntityNode,
    EventFrame,
    MeaningCandidate,
    MeaningEvidence,
    MeaningMention,
    PredicateNode,
    RoleAssignment,
    SemanticRelation,
    UtteranceMeaning,
)
from wise_n.utterance_rulebook_v1 import (
    UtteranceRuleReasoner,
    meaning_to_rule_facts,
    wordnet_relation_candidates,
)


def _taxonomy_meaning(*, include_hypothesis=False):
    evidence = (
        MeaningEvidence("ev-zm", "human_relation", "zorbit is a mammal", "reviewed_fixture"),
        MeaningEvidence("ev-ma", "human_relation", "mammal is an animal", "reviewed_fixture"),
        MeaningEvidence("ev-al", "human_relation", "animal is living", "reviewed_fixture"),
    )
    relations = (
        SemanticRelation("r-zm", "zorbit", "subclass_of", "mammal",
                         claim_status="asserted", evidence_ids=("ev-zm",)),
        SemanticRelation("r-ma", "mammal", "subclass_of", "animal",
                         claim_status="asserted", evidence_ids=("ev-ma",)),
        SemanticRelation("r-al", "animal", "subclass_of", "living",
                         claim_status="asserted", evidence_ids=("ev-al",)),
    )
    if include_hypothesis:
        evidence += (
            MeaningEvidence("ev-zx", "unreviewed", "zorbit is a dragon", "model_hypothesis"),
        )
        relations += (
            SemanticRelation("r-zx", "zorbit", "subclass_of", "dragon",
                             claim_status="hypothesized", evidence_ids=("ev-zx",)),
        )
    return UtteranceMeaning(
        "zorbit-chain",
        "A zorbit is a mammal; mammals are animals; animals are living.",
        entities=(
            EntityNode("zorbit", "zorbit"),
            EntityNode("mammal", "mammal"),
            EntityNode("animal", "animal"),
            EntityNode("living", "living thing"),
            EntityNode("dragon", "dragon"),
        ),
        relations=relations,
        evidence=evidence,
    )


def test_unfamiliar_concept_inherits_only_supported_category_relations():
    meaning = _taxonomy_meaning(include_hypothesis=True)
    result = UtteranceRuleReasoner().reason(meaning)
    claims = {(item.predicate, item.arguments) for item in result.derived_facts}

    assert ("subclass_of", ("zorbit", "animal")) in claims
    assert ("subclass_of", ("zorbit", "living")) in claims
    assert ("is_a", ("zorbit", "living")) in claims
    assert ("subclass_of", ("zorbit", "dragon")) not in claims
    assert result.executable is False

    inherited = next(
        item for item in result.derived_facts
        if item.predicate == "subclass_of" and item.arguments == ("zorbit", "living")
    )
    assert {"r-zm", "r-ma", "r-al"}.issubset(inherited.source_ids)
    assert {"ev-zm", "ev-ma", "ev-al"}.issubset(inherited.evidence_ids)
    assert {item.evidence_id for item in inherited.evidence} == set(inherited.evidence_ids)
    assert {item.relation_id for item in inherited.source_relations} == {
        "r-zm", "r-ma", "r-al"
    }
    assert result.evidence_audit.referenced_evidence_count == len(meaning.evidence)
    assert result.evidence_audit.orphan_evidence_ids == ()
    assert result.evidence_audit.orphan_evidence_kinds == ()
    assert result.evidence_audit.derived_fact_count == len(result.derived_facts)
    assert result.evidence_audit.derived_facts_without_evidence_count == 0
    assert set(result.evidence_audit.derived_evidence_ids) == {
        evidence_id
        for fact in result.derived_facts
        for evidence_id in fact.evidence_ids
    }
    assert "ev-zx" in result.evidence_audit.candidate_evidence_ids
    hypothesis = next(
        item for item in result.candidate_claims
        if item.source_id == "r-zx"
    )
    assert hypothesis.source_relation is meaning.relations[-1]
    assert hypothesis.evidence[0].evidence_id == "ev-zx"
    assert meaning.relations[-1].claim_status == "hypothesized"  # input was not mutated


def test_negative_and_hypothesized_relations_are_not_promoted_to_positive_facts():
    meaning = UtteranceMeaning(
        "polarity-test",
        "",
        entities=(EntityNode("a", "a"), EntityNode("b", "b")),
        relations=(
            SemanticRelation("negative", "a", "subclass_of", "b",
                             polarity="negative", claim_status="asserted",
                             evidence_ids=("ev-negative",)),
            SemanticRelation("hypothesis", "b", "subclass_of", "a",
                             claim_status="hypothesized"),
            SemanticRelation("cause", "a", "causes", "b",
                             claim_status="asserted", evidence_ids=("ev-cause",)),
        ),
        evidence=(
            MeaningEvidence("ev-negative", "reviewed_negative", "a is not a subtype of b", "reviewer"),
            MeaningEvidence("ev-cause", "human_assertion", "a causes b", "reviewer"),
        ),
    )
    projected = meaning_to_rule_facts(meaning)
    assert ("-subclass_of", next(k for k, v in projected.atom_to_node_id.items() if v == "a"),
            next(k for k, v in projected.atom_to_node_id.items() if v == "b")) in projected.facts
    assert not any(fact[0] == "subclass_of" for fact in projected.facts)
    assert {item.reason for item in projected.candidate_claims} >= {
        "claim_not_asserted_or_inferred", "non_transitive_relation"
    }
    result = UtteranceRuleReasoner().reason(meaning)
    assert not any(item.predicate == "subclass_of" for item in result.derived_facts)


def test_synonym_and_antonym_are_symmetric_but_not_transitive():
    meaning = UtteranceMeaning(
        "lexical-relations",
        "",
        entities=(
            EntityNode("a", "alpha"), EntityNode("b", "beta"),
            EntityNode("c", "gamma"),
        ),
        relations=(
            SemanticRelation("s1", "a", "synonym", "b", claim_status="asserted", evidence_ids=("ev-s1",)),
            SemanticRelation("s2", "b", "synonym", "c", claim_status="asserted", evidence_ids=("ev-s2",)),
            SemanticRelation("a1", "a", "antonym", "c", claim_status="asserted", evidence_ids=("ev-a1",)),
        ),
        evidence=(
            MeaningEvidence("ev-s1", "human_review", "alpha is a synonym of beta", "reviewer"),
            MeaningEvidence("ev-s2", "human_review", "beta is a synonym of gamma", "reviewer"),
            MeaningEvidence("ev-a1", "human_review", "alpha is an antonym of gamma", "reviewer"),
        ),
    )
    result = UtteranceRuleReasoner().reason(meaning)
    claims = {(item.predicate, item.arguments) for item in result.derived_facts}
    assert ("synonym", ("b", "a")) in claims
    assert ("synonym", ("c", "b")) in claims
    assert ("synonym", ("a", "c")) not in claims
    assert ("antonym", ("c", "a")) in claims


def test_grammatical_subject_is_not_promoted_to_semantic_agent():
    text = "Ruth gave Ben a book."
    ruth_start = text.index("Ruth")
    meaning = UtteranceMeaning(
        "role-separation",
        text,
        mentions=(
            MeaningMention("m-ruth", "Ruth", ruth_start, ruth_start + 4,
                           grounding_status="unresolved"),
        ),
        predicates=(PredicateNode("p-give", "give"),),
        events=(
            EventFrame(
                "e-give", "p-give",
                (RoleAssignment("m-ruth", "unresolved", "nsubj", evidence_ids=("ev-ruth-syntax",)),),
                status="candidate",
                evidence_ids=("ev-give-frame",),
            ),
        ),
        evidence=(
            MeaningEvidence("ev-ruth-syntax", "dependency_parse", "Ruth is nsubj of give", "reviewed_fixture"),
            MeaningEvidence("ev-give-frame", "predicate_anchor", "give predicate", "reviewed_fixture"),
        ),
    )
    projected = meaning_to_rule_facts(meaning)
    assert len(projected.grammatical_roles) == 1
    assert projected.semantic_roles == ()
    assert any(fact[0] == "grammatical_role" for fact in projected.facts)
    assert not any(fact[0] == "semantic_role" for fact in projected.facts)


def test_selected_semantic_role_keeps_a_separate_evidence_path():
    text = "Ruth gave Ben a book."
    meaning = UtteranceMeaning(
        "selected-role",
        text,
        mentions=(
            MeaningMention("m-ruth", "Ruth", 0, 4, grounding_status="unresolved"),
        ),
        predicates=(PredicateNode("p-give", "give"),),
        events=(
            EventFrame(
                "e-give", "p-give",
                (RoleAssignment("m-ruth", "giver", "nsubj",
                                evidence_ids=("ev-role",)),),
                status="selected",
                claim_status="asserted",
                evidence_ids=("ev-event",),
            ),
        ),
        evidence=(
            MeaningEvidence("ev-role", "role_review", "Ruth is the giver", "annotator"),
            MeaningEvidence("ev-event", "event_review", "selected event", "annotator"),
        ),
    )
    projected = meaning_to_rule_facts(meaning)
    assert len(projected.semantic_roles) == 1
    assert len(projected.grammatical_roles) == 1
    result = UtteranceRuleReasoner().reason(meaning)
    record = next(
        item for item in result.derived_facts
        if item.predicate == "recorded_semantic_role"
    )
    assert record.arguments[2] == "giver"
    assert {"ev-role", "ev-event"}.issubset(record.evidence_ids)


def test_ambiguous_lexical_senses_remain_candidates():
    candidate_a = MeaningCandidate("sense-bank-river", "river bank", "sense", "wordnet", 0.52)
    candidate_b = MeaningCandidate("sense-bank-finance", "financial bank", "sense", "wordnet", 0.48)
    text = "bank"
    meaning = UtteranceMeaning(
        "ambiguous-bank",
        text,
        mentions=(
            MeaningMention(
                "m-bank", "bank", 0, 4, grounding_status="ambiguous",
                candidates=(candidate_a, candidate_b),
            ),
        ),
    )
    result = UtteranceRuleReasoner().reason(meaning)
    assert result.unresolved_mention_ids == ("m-bank",)
    assert not result.derived_facts
    assert {item.target_id for item in result.candidate_claims if item.kind == "mention_candidate"} == {
        "sense-bank-river", "sense-bank-finance"
    }


def test_wordnet_lookup_is_bounded_and_candidate_only():
    from wise_n.wordnet_semantics_v15 import (
        LexicalEntry, LexicalSense, WordNetLexicalGraph, WordNetRelation, WordNetSynset,
    )

    graph = WordNetLexicalGraph(
        version="test",
        license="test",
        entries=(
            LexicalEntry("entry-cat", "cat", "n"),
            LexicalEntry("entry-animal", "animal", "n"),
        ),
        senses=(
            LexicalSense("sense-cat", "cat%1", "entry-cat", "cat", "n", "synset-cat"),
            LexicalSense("sense-animal", "animal%1", "entry-animal", "animal", "n", "synset-animal"),
        ),
        synsets=(
            WordNetSynset("synset-cat", "n", None, ("feline animal",), (), ("entry-cat",)),
            WordNetSynset("synset-animal", "n", None, ("living organism",), (), ("entry-animal",)),
        ),
        relations=(
            WordNetRelation("synset-cat", "synset-animal", "hypernym", "synset"),
        ),
    )
    meaning = UtteranceMeaning(
        "cat-lookup", "cat",
        mentions=(MeaningMention("m-cat", "cat", 0, 3),),
    )
    found = wordnet_relation_candidates(meaning, graph, max_relations=1)
    assert len(found) == 1
    assert found[0].relation == "hypernym"
    assert found[0].source_version == "test"
    assert not hasattr(found[0], "accepted")


def test_part_whole_temporal_and_entailment_rules_keep_relation_types_separate():
    meaning = UtteranceMeaning(
        "typed-relations",
        "",
        entities=tuple(EntityNode(name, name) for name in (
            "wheel", "car", "vehicle", "event-a", "event-b", "event-c",
            "claim-a", "claim-b", "claim-c",
        )),
        relations=(
            SemanticRelation("p1", "wheel", "part_of", "car", claim_status="asserted", evidence_ids=("ev-p1",)),
            SemanticRelation("p2", "car", "part_of", "vehicle", claim_status="asserted", evidence_ids=("ev-p2",)),
            SemanticRelation("t1", "event-a", "before", "event-b", claim_status="asserted", evidence_ids=("ev-t1",)),
            SemanticRelation("t2", "event-b", "before", "event-c", claim_status="asserted", evidence_ids=("ev-t2",)),
            SemanticRelation("e1", "claim-a", "entails", "claim-b", claim_status="asserted", evidence_ids=("ev-e1",)),
            SemanticRelation("e2", "claim-b", "entails", "claim-c", claim_status="asserted", evidence_ids=("ev-e2",)),
        ),
        evidence=tuple(
            MeaningEvidence(f"ev-{key}", "human_review", key, "reviewer")
            for key in ("p1", "p2", "t1", "t2", "e1", "e2")
        ),
    )
    result = UtteranceRuleReasoner().reason(meaning)
    claims = {(item.predicate, item.arguments) for item in result.derived_facts}
    assert ("part_of", ("wheel", "vehicle")) in claims
    assert ("has_part", ("vehicle", "wheel")) in claims
    assert ("before", ("event-a", "event-c")) in claims
    assert ("after", ("event-c", "event-a")) in claims
    assert ("entails", ("claim-a", "claim-c")) in claims
    assert not any(item.predicate == "causes" for item in result.derived_facts)


def test_positive_and_negative_evidence_produces_an_explicit_conflict():
    meaning = UtteranceMeaning(
        "conflicting-taxonomy",
        "",
        entities=(
            EntityNode("a", "a"), EntityNode("b", "b"), EntityNode("c", "c"),
        ),
        relations=(
            SemanticRelation("ab", "a", "subclass_of", "b", claim_status="asserted", evidence_ids=("ev-ab",)),
            SemanticRelation("bc", "b", "subclass_of", "c", claim_status="asserted", evidence_ids=("ev-bc",)),
            SemanticRelation("not-ac", "a", "subclass_of", "c",
                             polarity="negative", claim_status="asserted",
                             evidence_ids=("ev-not-ac",)),
        ),
        evidence=(
            MeaningEvidence("ev-ab", "human_review", "a subtype of b", "reviewer"),
            MeaningEvidence("ev-bc", "human_review", "b subtype of c", "reviewer"),
            MeaningEvidence("ev-not-ac", "human_review", "a not subtype of c", "reviewer"),
        ),
    )
    result = UtteranceRuleReasoner().reason(meaning)
    assert any(
        conflict.predicate == "subclass_of" and conflict.arguments == ("a", "c")
        for conflict in result.conflicts
    )


def test_selected_but_unknown_event_role_is_never_promoted_to_a_fact():
    meaning = UtteranceMeaning(
        "selected-unknown-role",
        "Ruth gave Ben a book.",
        mentions=(
            MeaningMention("m-ruth-unknown", "Ruth", 0, 4),
        ),
        predicates=(PredicateNode("p-give-unknown", "give"),),
        events=(
            EventFrame(
                "e-give-unknown", "p-give-unknown",
                (RoleAssignment(
                    "m-ruth-unknown", "giver", "nsubj",
                    evidence_ids=("ev-role-unknown",),
                ),),
                status="selected",
                claim_status="unknown",
                evidence_ids=("ev-event-unknown",),
            ),
        ),
        evidence=(
            MeaningEvidence("ev-role-unknown", "role_candidate", "candidate giver role", "parser"),
            MeaningEvidence("ev-event-unknown", "event_candidate", "candidate event", "parser"),
        ),
    )
    projected = meaning_to_rule_facts(meaning)
    assert not any(fact[0] == "semantic_role" for fact in projected.facts)
    assert projected.semantic_roles == ()
    candidate = next(
        item for item in projected.candidate_claims
        if item.kind == "semantic_role"
    )
    assert candidate.reason == "event_claim_not_asserted_or_inferred"
    assert {item.evidence_id for item in candidate.evidence} == {
        "ev-role-unknown", "ev-event-unknown"
    }


def test_semantic_role_requires_both_event_and_role_evidence():
    meaning = UtteranceMeaning(
        "missing-role-evidence",
        "Ruth gave Ben a book.",
        mentions=(MeaningMention("m-ruth-missing", "Ruth", 0, 4),),
        predicates=(PredicateNode("p-give-missing", "give"),),
        events=(
            EventFrame(
                "e-give-missing", "p-give-missing",
                (RoleAssignment("m-ruth-missing", "giver", "nsubj"),),
                status="selected",
                claim_status="asserted",
                evidence_ids=("ev-event-missing",),
            ),
        ),
        evidence=(
            MeaningEvidence("ev-event-missing", "human_review", "event accepted", "reviewer"),
        ),
    )
    projected = meaning_to_rule_facts(meaning)
    assert not any(fact[0] == "semantic_role" for fact in projected.facts)
    candidate = next(
        item for item in projected.candidate_claims
        if item.kind == "semantic_role"
    )
    assert candidate.reason == "missing_role_evidence"


def test_asserted_relation_without_evidence_remains_a_candidate():
    meaning = UtteranceMeaning(
        "assertion-without-evidence",
        "",
        entities=(EntityNode("a-no-evidence", "a"), EntityNode("b-no-evidence", "b")),
        relations=(
            SemanticRelation(
                "r-no-evidence", "a-no-evidence", "subclass_of", "b-no-evidence",
                claim_status="asserted",
            ),
        ),
    )
    projected = meaning_to_rule_facts(meaning)
    assert projected.facts == frozenset()
    candidate = projected.candidate_claims[0]
    assert candidate.reason == "missing_source_evidence"
    assert candidate.source_relation is meaning.relations[0]
    assert candidate.evidence == ()


def test_reasoning_result_records_stable_english_rulebook_fingerprint():
    meaning = _taxonomy_meaning()
    first = UtteranceRuleReasoner().reason(meaning)
    second = UtteranceRuleReasoner().reason(meaning)

    assert first.rulebook_version == "WISE.EnglishSemanticsRules.v1"
    assert len(first.rulebook_fingerprint) == 64
    assert first.rulebook_fingerprint == second.rulebook_fingerprint
    assert first.evidence_audit.input_evidence_count == len(meaning.evidence)
