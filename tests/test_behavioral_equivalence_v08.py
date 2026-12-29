from __future__ import annotations

from dataclasses import replace

import pytest

from wise_n.behavioral_data_v08 import (
    ALIAS_RELATIONS,
    DECOY_RELATION,
    add_incomplete_and_noisy_evidence,
    make_alias_component_dataset,
)
from wise_n.behavioral_equivalence_v08 import (
    BehavioralEquivalenceInducer,
    canonical_relation_map,
    canonicalize_labeled_examples,
    canonicalize_partial_examples,
)
from wise_n.robust_induction import PartiallyObservedExample
from wise_n.robust_induction_v06 import PathConceptInducer


def _discovery(seed: int = 811):
    clean = make_alias_component_dataset(
        positives=72, negatives=72, seed=seed, domain="v08_test"
    )
    partial = add_incomplete_and_noisy_evidence(
        clean, seed=seed + 1, unknown_rate=0.08,
        label_noise_rate=0.04, label_missing_rate=0.04,
    )
    result = BehavioralEquivalenceInducer().induce(partial)
    return clean, partial, result


def test_discovers_behaviorally_equivalent_aliases_and_rejects_same_context_decoy():
    _, _, result = _discovery()
    alias_group = next(
        (group for group in result.groups if set(ALIAS_RELATIONS).issubset(group.relations)),
        None,
    )
    assert alias_group is not None
    assert all(DECOY_RELATION not in group.relations for group in result.groups)


def test_canonicalization_unifies_aliases_for_existing_symbolic_path_inducer():
    train = make_alias_component_dataset(
        positives=48, negatives=48, seed=812, domain="v08_train"
    )
    observations = add_incomplete_and_noisy_evidence(
        train, seed=813, unknown_rate=0.05,
        label_noise_rate=0.0, label_missing_rate=0.0,
    )
    discovery = BehavioralEquivalenceInducer().induce(observations)
    canonical = canonicalize_labeled_examples(train, discovery.groups)
    concept = PathConceptInducer(
        max_depth=3, max_predicates=3, max_patterns=512
    ).induce("alpha_after_alias_canonicalization", canonical)

    heldout = make_alias_component_dataset(
        positives=48, negatives=48, seed=814, domain="v08_heldout"
    )
    canonical_heldout = canonicalize_labeled_examples(heldout, discovery.groups)
    predictions = [
        concept.matches(item.world, item.node_id) for item in canonical_heldout
    ]
    assert predictions == [item.positive for item in heldout]


def test_unknown_relation_evidence_is_excluded_not_counted_as_absence():
    clean = make_alias_component_dataset(
        positives=24, negatives=24, seed=815, domain="v08_unknown"
    )
    partial = add_incomplete_and_noisy_evidence(
        clean, seed=816, unknown_rate=0.30,
        label_noise_rate=0.0, label_missing_rate=0.0,
    )
    result = BehavioralEquivalenceInducer().induce(partial)
    profiles = {profile.relation: profile for profile in result.profiles}
    assert profiles[ALIAS_RELATIONS[0]].observed_positive < len(clean) // 2
    assert result.labeled_examples == len(clean)


def test_missing_labels_are_skipped_and_counted():
    clean = make_alias_component_dataset(
        positives=24, negatives=24, seed=817, domain="v08_missing"
    )
    partial = add_incomplete_and_noisy_evidence(
        clean, seed=818, unknown_rate=0.0,
        label_noise_rate=0.0, label_missing_rate=0.25,
    )
    result = BehavioralEquivalenceInducer().induce(partial)
    assert result.skipped_unlabeled_examples > 0
    assert result.labeled_examples + result.skipped_unlabeled_examples == len(clean)


def test_low_support_symbols_do_not_form_equivalence_groups():
    clean = make_alias_component_dataset(
        positives=8, negatives=8, seed=819, domain="v08_low_support"
    )
    partial = add_incomplete_and_noisy_evidence(
        clean, seed=820, unknown_rate=0.0,
        label_noise_rate=0.0, label_missing_rate=0.0,
    )
    result = BehavioralEquivalenceInducer(
        min_support=100, min_observed_per_class=2
    ).induce(partial)
    assert result.groups == ()


def test_canonicalization_preserves_unknown_evidence_under_the_alias_map():
    _, partial, result = _discovery(seed=821)
    canonical = canonicalize_partial_examples(partial, result.groups)
    mapping = canonical_relation_map(result.groups)
    assert canonical
    for before, after in zip(partial, canonical):
        expected = {mapping.get(rel, rel) for rel in before.unknown_relations}
        assert after.unknown_relations == frozenset(expected)


def test_equivalence_discovery_is_deterministic():
    clean = make_alias_component_dataset(
        positives=48, negatives=48, seed=822, domain="v08_repeat"
    )
    partial = add_incomplete_and_noisy_evidence(clean, seed=823)
    first = BehavioralEquivalenceInducer().induce(partial)
    second = BehavioralEquivalenceInducer().induce(partial)
    assert first.groups == second.groups
    assert first.pair_scores == second.pair_scores


def test_relation_inventory_and_depth_are_bounded():
    clean = make_alias_component_dataset(
        positives=24, negatives=24, seed=824, domain="v08_caps"
    )
    partial = add_incomplete_and_noisy_evidence(clean, seed=825)
    with pytest.raises(ValueError, match="inventory exceeded cap"):
        BehavioralEquivalenceInducer(max_relations=2).induce(partial)



def test_alias_fixture_counterbalances_aliases_within_each_label_class():
    examples = make_alias_component_dataset(
        positives=30, negatives=21, seed=827, domain="v08_counterbalance"
    )
    for positive in (True, False):
        rows = [item for item in examples if item.positive is positive]
        counts = {relation: 0 for relation in ALIAS_RELATIONS}
        for item in rows:
            for edge in item.world.edges:
                if edge.source == item.node_id and edge.relation in counts:
                    counts[edge.relation] += 1
        # Every actually-present target relation receives a counterbalanced
        # alias; negative near-miss examples may have no target relation.
        assert sum(counts.values()) > 0
        assert max(counts.values()) - min(counts.values()) <= 1

def test_inducer_requires_labeled_examples():
    clean = make_alias_component_dataset(
        positives=8, negatives=8, seed=826, domain="v08_empty_labels"
    )
    unlabeled = [
        PartiallyObservedExample(
            item.world, item.node_id, None, frozenset()
        )
        for item in clean
    ]
    with pytest.raises(ValueError, match="at least one labeled"):
        BehavioralEquivalenceInducer().induce(unlabeled)
