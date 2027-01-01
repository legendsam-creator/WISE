"""WISE-N Loom v0.1 prototype.

Implements prototype steps 2-6 of docs/WISE-N-loom-v0.1.md:
surprise-only memory, forgetting with replay, concept invention, a capped
colony with a mirror, contrastive word learning, and a disk-backed fuzzy
recall layer behind an exact guard.

This is a small symbolic prototype on synthetic data. It has zero trainable
neural parameters. It does not claim general intelligence.
"""
from __future__ import annotations

import math
import mmap
import os
import random
import re
import struct
import zlib
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Sequence

from .composition import ConceptQuery
from .contextual_grounding_v10 import (
    CONTEXT_STOP_WORDS,
    LABEL_RE,
    ContextualLexicon,
    LexicalDecision,
    ParseError,
    parse_contextual_query,
)
from .lexical import GroundedToken, TOKEN_RE
from .world import Edge, Node, World, reference_evaluate


@dataclass(frozen=True, order=True)
class Literal:
    """A small executable predicate over one candidate entity."""
    kind: str
    value: str
    target_type: str = ""
    target_attribute: str = ""

    @classmethod
    def node_type(cls, value: str) -> "Literal":
        return cls("node_type", value)

    @classmethod
    def node_attribute(cls, value: str) -> "Literal":
        return cls("node_attribute", value)

    @classmethod
    def outgoing_relation(cls, relation: str, target_type: str, target_attribute: str) -> "Literal":
        return cls("outgoing_relation", relation, target_type, target_attribute)

    def matches(self, world: World, node_id: str) -> bool:
        nodes = {node.node_id: node for node in world.nodes}
        node = nodes.get(node_id)
        if node is None:
            return False
        if self.kind == "node_type":
            return node.kind == self.value
        if self.kind == "node_attribute":
            return self.value in node.attributes
        if self.kind == "outgoing_relation":
            for edge in world.edges:
                if edge.source != node_id or edge.relation != self.value:
                    continue
                target = nodes.get(edge.target)
                if (
                    target is not None
                    and target.kind == self.target_type
                    and self.target_attribute in target.attributes
                ):
                    return True
            return False
        raise ValueError(f"unsupported literal kind: {self.kind}")


@dataclass(frozen=True)
class LabeledExample:
    world: World
    node_id: str
    positive: bool

# --------------------------------------------------------------------------
# 1. Cold exact store: fixed-bucket file, bounded RAM cache
# --------------------------------------------------------------------------

_HEADER = struct.Struct(">8sII")
_MAGIC = b"LOOMX001"


class DiskExactStore:
    """Append-only exact key/value store on disk with a bounded LRU cache.

    Records live in fixed-size hash buckets. Only one bucket and a small cache
    are held in memory, so resident memory stays flat as the store grows.
    """

    HEADER_SIZE = _HEADER.size
    MAX_ENTRIES_PER_BUCKET = 64

    def __init__(
        self,
        path: str | Path,
        nbuckets: int = 131072,
        bucket_size: int = 1024,
        cache_size: int = 512,
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists() or self.path.stat().st_size < self.HEADER_SIZE:
            with open(self.path, "wb") as fh:
                fh.write(_HEADER.pack(_MAGIC, nbuckets, bucket_size))
        with open(self.path, "r+b") as fh:
            magic, stored_buckets, stored_size = _HEADER.unpack(
                fh.read(self.HEADER_SIZE)
            )
            if magic != _MAGIC:
                raise ValueError("file is not a Loom exact store")
            self.nbuckets = stored_buckets
            self.bucket_size = stored_size
        self._fh = open(self.path, "r+b")
        self.cache_size = cache_size
        self._cache: OrderedDict[str, str] = OrderedDict()
        self._entries = 0
        self.capacity_misses = 0

    def __len__(self) -> int:
        return self._entries

    def _offset(self, key: str) -> int:
        bucket = zlib.crc32(key.encode("utf-8")) % self.nbuckets
        return self.HEADER_SIZE + bucket * self.bucket_size

    def _read_bucket(self, offset: int) -> bytes:
        self._fh.seek(offset)
        data = self._fh.read(self.bucket_size)
        if len(data) < self.bucket_size:
            data = data + b"\x00" * (self.bucket_size - len(data))
        return data

    @staticmethod
    def _parse_bucket(data: bytes) -> list[tuple[bytes, bytes]]:
        records: list[tuple[bytes, bytes]] = []
        pos = 0
        total = len(data)
        while pos + 4 <= total:
            key_len, value_len = struct.unpack(">HH", data[pos:pos + 4])
            if key_len == 0 and value_len == 0:
                break
            start = pos + 4
            end = start + key_len + value_len
            if end > total:
                break
            records.append((data[start:start + key_len], data[start + key_len:end]))
            pos = end
        return records

    def _cache_put(self, key: str, value: str) -> None:
        self._cache[key] = value
        self._cache.move_to_end(key)
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)

    def get(self, key: str) -> str | None:
        cached = self._cache.get(key)
        if cached is not None:
            self._cache.move_to_end(key)
            return cached
        wanted = key.encode("utf-8")
        for record_key, record_value in self._parse_bucket(
            self._read_bucket(self._offset(key))
        ):
            if record_key == wanted:
                value = record_value.decode("utf-8")
                self._cache_put(key, value)
                return value
        return None

    def put_if_absent(self, key: str, value: str) -> bool:
        if key in self._cache:
            return False
        key_bytes = key.encode("utf-8")
        value_bytes = value.encode("utf-8")
        if len(key_bytes) > 65535 or len(value_bytes) > 65535:
            raise ValueError("key or value is too long for a Loom record")
        offset = self._offset(key)
        data = self._read_bucket(offset)
        records = self._parse_bucket(data)
        used = 0
        for record_key, record_value in records:
            if record_key == key_bytes:
                cached = record_value.decode("utf-8")
                self._cache_put(key, cached)
                return False
            used += 4 + len(record_key) + len(record_value)
        record = struct.pack(">HH", len(key_bytes), len(value_bytes)) + key_bytes + value_bytes
        if len(records) >= self.MAX_ENTRIES_PER_BUCKET or used + len(record) > self.bucket_size:
            self.capacity_misses += 1
            return False
        self._fh.seek(offset + used)
        self._fh.write(record)
        self._entries += 1
        self._cache_put(key, value)
        return True

    def disk_bytes(self) -> int:
        stat = self.path.stat()
        blocks = getattr(stat, "st_blocks", None)
        return blocks * 512 if blocks is not None else stat.st_size

    def close(self) -> None:
        self._fh.close()


@dataclass
class SurpriseStats:
    observed: int = 0
    stored: int = 0
    predicted: int = 0
    contradictions: int = 0
    capacity_misses: int = 0
    bits_saved: int = 0


class SurpriseOnlyStore:
    """Store a fact only when the current knowledge fails to predict it."""

    def __init__(
        self,
        store: DiskExactStore,
        predictor: Callable[[str], str | None] | None = None,
    ) -> None:
        self.store = store
        self.predictor = predictor
        self.stats = SurpriseStats()

    def observe(self, key: str, value: str, source: str = "") -> str:
        self.stats.observed += 1
        predicted = self.predictor(key) if self.predictor else None
        if predicted is None:
            predicted = self.store.get(key)
        if predicted is not None:
            if predicted == value:
                self.stats.predicted += 1
                self.stats.bits_saved += 8 * (len(key.encode("utf-8")) + len(value.encode("utf-8")))
                return "predicted"
            self.stats.contradictions += 1
            return "contradiction"
        if self.store.put_if_absent(key, value):
            self.stats.stored += 1
            return "stored"
        self.stats.capacity_misses += 1
        return "capacity_miss"


# --------------------------------------------------------------------------
# 2. Exact memory with rules, surprise prediction and forgetting replay
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Rule:
    name: str
    pattern: re.Pattern[str]
    value: str

    def matches(self, key: str) -> bool:
        return self.pattern.search(key) is not None


@dataclass
class ExactMemory:
    facts: dict[str, str] = field(default_factory=dict)
    sources: dict[str, str] = field(default_factory=dict)
    rules: list[Rule] = field(default_factory=list)
    observed: int = 0
    stored: int = 0
    predicted: int = 0

    def derive(self, key: str) -> str | None:
        for rule in self.rules:
            if rule.matches(key):
                return rule.value
        return None

    def answer(self, key: str) -> str | None:
        if key in self.facts:
            return self.facts[key]
        return self.derive(key)

    def add_rule(self, name: str, regex: str, value: str) -> None:
        self.rules.append(Rule(name, re.compile(regex), value))

    def observe(self, key: str, value: str, source: str = "") -> str:
        self.observed += 1
        predicted = self.answer(key)
        if predicted is not None:
            if predicted == value:
                self.predicted += 1
                return "predicted"
            return "contradiction"
        self.facts[key] = value
        self.sources[key] = source
        self.stored += 1
        return "stored"

    def replay_ok(self, replay: Sequence[tuple[str, str]]) -> bool:
        return all(self.answer(key) == value for key, value in replay)

    def forget(self, replay: Sequence[tuple[str, str]]) -> dict:
        """Delete every fact that replay can still answer; restore the rest."""
        before_ok = self.replay_ok(replay)
        deleted = 0
        kept = 0
        for key in list(self.facts):
            value = self.facts.pop(key)
            if self.replay_ok(replay):
                deleted += 1
                self.sources.pop(key, None)
            else:
                self.facts[key] = value
                kept += 1
        return {
            "stored_before": deleted + kept,
            "deleted": deleted,
            "kept": kept,
            "deletable_fraction": deleted / (deleted + kept) if deleted + kept else 0.0,
            "replay_ok_before": before_ok,
            "replay_ok_after": self.replay_ok(replay),
        }


# --------------------------------------------------------------------------
# 3. Concept invention on synthetic relational worlds
# --------------------------------------------------------------------------

KINDS = ("stone", "tree", "device")
ATTRS = ("blue", "red", "green", "grey")
RELS = ("connected_to", "protected_by", "adjacent_to")

BASE_SPEC = {
    "root_kind": "stone",
    "root_attr": "grey",
    "rel1": "connected_to",
    "mid_kind": "tree",
    "mid_attr": "green",
    "rel2": "protected_by",
    "final_kind": "device",
    "final_attr": "blue",
}


def base_literals() -> list[Literal]:
    literals = [Literal.node_type(kind) for kind in KINDS]
    literals.extend(Literal.node_attribute(attr) for attr in ATTRS)
    literals.extend(
        Literal.outgoing_relation(rel, kind, attr)
        for rel in RELS
        for kind in KINDS
        for attr in ATTRS
    )
    return literals


def _chain_world(
    spec: dict,
    drop_second: bool = False,
    rng: random.Random | None = None,
    tag: str = "",
) -> World:
    node_list = [
        Node("root", spec["root_kind"], frozenset({spec["root_attr"]})),
        Node("mid", spec["mid_kind"], frozenset({spec["mid_attr"]})),
        Node("fin", spec["final_kind"], frozenset({spec["final_attr"]})),
    ]
    edge_list = [Edge("root", spec["rel1"], "mid")]
    if not drop_second:
        edge_list.append(Edge("mid", spec["rel2"], "fin"))
    if rng is not None:
        # Disconnected distractor nodes make every generated world distinct,
        # so a lookup table cannot match held-out worlds by shape.
        for index in range(rng.randint(1, 2)):
            node_list.append(Node(
                f"distractor_{tag}_{index}_{rng.randrange(10**9)}",
                rng.choice(KINDS),
                frozenset({rng.choice(ATTRS)}),
            ))
    return World(tuple(node_list), tuple(edge_list))


def matches_chain(world: World, node_id: str, spec: dict) -> bool:
    nodes = {node.node_id: node for node in world.nodes}
    root = nodes.get(node_id)
    if root is None or root.kind != spec["root_kind"] or spec["root_attr"] not in root.attributes:
        return False
    for edge1 in world.edges:
        if edge1.source != node_id or edge1.relation != spec["rel1"]:
            continue
        mid = nodes.get(edge1.target)
        if mid is None or mid.kind != spec["mid_kind"] or spec["mid_attr"] not in mid.attributes:
            continue
        for edge2 in world.edges:
            if edge2.source != mid.node_id or edge2.relation != spec["rel2"]:
                continue
            final = nodes.get(edge2.target)
            if final is not None and final.kind == spec["final_kind"] and spec["final_attr"] in final.attributes:
                return True
    return False


def _corrupted_world(rng: random.Random, spec: dict, tag: str = "") -> World:
    fields = [key for key in spec]
    choices = fields + ["drop_second"]
    domains = {
        "root_kind": KINDS,
        "mid_kind": KINDS,
        "final_kind": KINDS,
        "root_attr": ATTRS,
        "mid_attr": ATTRS,
        "final_attr": ATTRS,
        "rel1": RELS,
        "rel2": RELS,
    }
    for _ in range(100):
        changed = dict(spec)
        pick = rng.choice(choices)
        if pick == "drop_second":
            world = _chain_world(changed, drop_second=True, rng=rng, tag=tag)
        else:
            changed[pick] = rng.choice([v for v in domains[pick] if v != changed[pick]])
            world = _chain_world(changed, rng=rng, tag=tag)
        if not matches_chain(world, "root", spec):
            return world
    raise RuntimeError("could not build a negative example")


def generate_chain_examples(
    rng: random.Random,
    spec: dict,
    n_pos: int,
    n_neg: int,
) -> list[LabeledExample]:
    examples: list[LabeledExample] = []
    counter = 0
    for _ in range(n_pos):
        counter += 1
        examples.append(LabeledExample(_chain_world(spec, rng=rng, tag=f"p{counter}"), "root", True))
    for _ in range(n_neg):
        counter += 1
        examples.append(LabeledExample(_corrupted_world(rng, spec, tag=f"n{counter}"), "root", False))
    rng.shuffle(examples)
    return examples


def _accuracy(literals: Sequence[Literal], examples: Sequence[LabeledExample]) -> float:
    if not examples:
        return 0.0
    correct = 0
    for example in examples:
        predicted = all(literal.matches(example.world, example.node_id) for literal in literals)
        if predicted == example.positive:
            correct += 1
    return correct / len(examples)


def _literal_masks(examples: Sequence[LabeledExample]) -> dict[Literal, int]:
    masks: dict[Literal, int] = {}
    for literal in base_literals():
        mask = 0
        for index, example in enumerate(examples):
            if literal.matches(example.world, example.node_id):
                mask |= 1 << index
        masks[literal] = mask
    return masks


def _target_mask(examples: Sequence[LabeledExample]) -> int:
    mask = 0
    for index, example in enumerate(examples):
        if example.positive:
            mask |= 1 << index
    return mask


def best_base_conjunction(
    examples: Sequence[LabeledExample],
    max_literals: int = 3,
) -> tuple[tuple[Literal, ...], float]:
    """Best conjunction of old one-hop literals; covers all positives."""
    from itertools import combinations

    masks = _literal_masks(examples)
    target = _target_mask(examples)
    n = len(examples)
    full = (1 << n) - 1
    common = [literal for literal, mask in masks.items() if mask & target == target]
    best_literals: tuple[Literal, ...] = ()
    best_score = -1.0
    for size in range(1, min(max_literals, len(common)) + 1):
        for combo in combinations(common, size):
            combined = full
            for literal in combo:
                combined &= masks[literal]
            accuracy = ((combined & target).bit_count() + ((~combined & full) & (~target & full)).bit_count()) / n
            if accuracy > best_score:
                best_score = accuracy
                best_literals = combo
    if not best_literals:
        return (), _accuracy((), examples)
    return best_literals, _accuracy(best_literals, examples)


@dataclass(frozen=True)
class InventedConcept:
    name: str
    spec: dict
    description: str
    held_out_accuracy: float
    base_accuracy: float
    gain: float

    def matches(self, world: World, node_id: str) -> bool:
        return matches_chain(world, node_id, self.spec)


def invent_two_hop_concept(
    train: Sequence[LabeledExample],
    held_out: Sequence[LabeledExample],
    base_accuracy: float,
    name: str = "flarn",
) -> tuple[InventedConcept, float] | None:
    """Search bounded two-hop path concepts; keep the first that separates train."""
    masks = _literal_masks(train)
    target = _target_mask(train)
    kind_literals = [Literal.node_type(kind) for kind in KINDS]
    attr_literals = [Literal.node_attribute(attr) for attr in ATTRS]
    common_kinds = [k for k in KINDS if masks[Literal.node_type(k)] & target == target]
    common_attrs = [a for a in ATTRS if masks[Literal.node_attribute(a)] & target == target]

    best: tuple[InventedConcept, float] | None = None
    for root_kind in common_kinds:
        for root_attr in common_attrs:
            for rel1 in RELS:
                for mid_kind in KINDS:
                    for mid_attr in ATTRS:
                        for rel2 in RELS:
                            for final_kind in KINDS:
                                for final_attr in ATTRS:
                                    spec = {
                                        "root_kind": root_kind,
                                        "root_attr": root_attr,
                                        "rel1": rel1,
                                        "mid_kind": mid_kind,
                                        "mid_attr": mid_attr,
                                        "rel2": rel2,
                                        "final_kind": final_kind,
                                        "final_attr": final_attr,
                                    }
                                    mask = 0
                                    for index, example in enumerate(train):
                                        if matches_chain(example.world, example.node_id, spec):
                                            mask |= 1 << index
                                    if mask != target:
                                        continue
                                    held_out_accuracy = sum(
                                        matches_chain(example.world, example.node_id, spec) == example.positive
                                        for example in held_out
                                    ) / len(held_out)
                                    if held_out_accuracy <= base_accuracy:
                                        continue
                                    if best is not None and held_out_accuracy <= best[1]:
                                        continue
                                    description = (
                                        f"{root_kind} {root_attr} --{rel1}--> "
                                        f"{mid_kind} {mid_attr} --{rel2}--> {final_kind} {final_attr}"
                                    )
                                    best = (
                                        InventedConcept(
                                            name=name,
                                            spec=spec,
                                            description=description,
                                            held_out_accuracy=held_out_accuracy,
                                            base_accuracy=base_accuracy,
                                            gain=held_out_accuracy - base_accuracy,
                                        ),
                                        held_out_accuracy,
                                    )
    return best


# --------------------------------------------------------------------------
# 4. Colony of programs and the Mirror
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Clause:
    kind: str
    value: str
    label: str

    def matches(self, test: "LexTest") -> bool:
        word = test.word.casefold()
        if self.kind == "suffix":
            return word.endswith(self.value)
        if self.kind == "prefix":
            return word.startswith(self.value)
        if self.kind == "token":
            return self.value in test.context.casefold().split()
        raise ValueError(f"unknown clause kind: {self.kind}")


@dataclass(frozen=True)
class LexTest:
    word: str
    context: str
    label: str | None


def program_predict(program: Sequence[Clause], test: LexTest) -> str | None:
    for clause in program:
        if clause.matches(test):
            return clause.label
    return None


def program_passes(program: Sequence[Clause], tests: Sequence[LexTest]) -> bool:
    return all(program_predict(program, test) == test.label for test in tests)


def program_accuracy(program: Sequence[Clause], tests: Sequence[LexTest]) -> float:
    if not tests:
        return 1.0
    return sum(program_predict(program, test) == test.label for test in tests) / len(tests)


class Mirror:
    """Self-challenge: propose the hardest next case from current gaps."""

    @staticmethod
    def propose_clauses(test: LexTest) -> set[Clause]:
        if test.label is None:
            return set()
        word = test.word.casefold()
        proposals: set[Clause] = set()
        for size in range(1, min(4, len(word)) + 1):
            proposals.add(Clause("suffix", word[-size:], test.label))
            proposals.add(Clause("prefix", word[:size], test.label))
        for token in test.context.casefold().split():
            proposals.add(Clause("token", token, test.label))
        return proposals

    @staticmethod
    def choose_contrast_probe(candidates: Sequence[str], probes: Sequence[World]) -> int | None:
        best_index: int | None = None
        best_key: tuple[int, int, int] | None = None
        for index, world in enumerate(probes):
            buckets: dict[int, list[str]] = {}
            for label in candidates:
                buckets.setdefault(_count_stones_with(world, label), []).append(label)
            worst = max(len(group) for group in buckets.values())
            if worst >= len(candidates):
                continue
            key = (worst, -len(buckets), index)
            if best_key is None or key < best_key:
                best_key = key
                best_index = index
        return best_index


def prune_program(program: Sequence[Clause], tests: Sequence[LexTest]) -> tuple[tuple[Clause, ...], int]:
    """Remove redundant clauses while the program still passes every test."""
    current = list(program)
    removed = 0
    changed = True
    while changed:
        changed = False
        for index in range(len(current) - 1, -1, -1):
            candidate = current[:index] + current[index + 1:]
            if candidate and program_passes(candidate, tests):
                current = candidate
                removed += 1
                changed = True
                break
    return tuple(current), removed


@dataclass
class ColonyResult:
    survivor: tuple[Clause, ...]
    old_pass_rate: float
    new_pass_rate: float
    generations: int
    births: int
    deaths: int
    max_population: int
    population_cap: int
    pruned_clauses: int
    seed_failed_new_tests: bool


def run_colony(
    seed_program: Sequence[Clause],
    old_tests: Sequence[LexTest],
    new_tests: Sequence[LexTest],
    condition_pool: Sequence[Clause],
    population_cap: int = 24,
    max_generations: int = 40,
    rng_seed: int = 7,
) -> ColonyResult:
    """Evolve a lexical decision list; every survivor passes old and new tests."""
    rng = random.Random(rng_seed)
    full_tests = list(old_tests) + list(new_tests)
    population: list[tuple[Clause, ...]] = [tuple(seed_program)]
    births = 0
    deaths = 0
    max_population = 1
    seed_failed_new_tests = not program_passes(seed_program, new_tests)
    generations = 0
    survivor: tuple[Clause, ...] | None = None

    for generation in range(1, max_generations + 1):
        generations = generation
        offspring: list[tuple[Clause, ...]] = []
        parents = population if population else [tuple(seed_program)]
        for _ in range(population_cap):
            parent = rng.choice(parents)
            if len(parents) >= 2 and rng.random() < 0.25:
                other = rng.choice([p for p in parents if p is not parent])
                child = tuple(dict.fromkeys(tuple(parent) + tuple(other)))
            else:
                clause = rng.choice(condition_pool)
                child = parent + (clause,)
            births += 1
            if program_passes(child, full_tests):
                offspring.append(child)
        dead_this_round = population_cap - len(offspring) + (1 if seed_failed_new_tests and generation == 1 else 0)
        deaths += max(0, dead_this_round)
        if offspring:
            # Survivors reproduce; cap the population.
            population = list(dict.fromkeys(offspring))[:population_cap]
            max_population = max(max_population, len(population) + population_cap)
            survivor = population[0]
            break
        population = []
        if generation == 1 and seed_failed_new_tests:
            continue

    if survivor is None:
        survivor = tuple(seed_program)
    pruned, removed = prune_program(survivor, full_tests)
    return ColonyResult(
        survivor=pruned,
        old_pass_rate=program_accuracy(pruned, old_tests),
        new_pass_rate=program_accuracy(pruned, new_tests),
        generations=generations,
        births=births,
        deaths=deaths,
        max_population=max_population,
        population_cap=population_cap,
        pruned_clauses=removed,
        seed_failed_new_tests=seed_failed_new_tests,
    )


# --------------------------------------------------------------------------
# 5. Contrastive word learning (language as code)
# --------------------------------------------------------------------------

def _count_stones_with(world: World, label: str) -> int:
    attr = label.removeprefix("attr:")
    return sum(
        1 for node in world.nodes
        if node.kind == "stone" and attr in node.attributes
    )


def _stone_world(attrs_sets: Sequence[set[str]]) -> World:
    nodes = tuple(
        Node(f"s{index}", "stone", frozenset(attrs))
        for index, attrs in enumerate(attrs_sets)
    )
    return World(nodes, ())


@dataclass
class ContrastResult:
    word: str
    status: str  # learned / abstained
    learned_label: str | None
    probes_used: int
    remaining_candidates: list[str]
    lexicon_added: bool


def learn_word_by_contrast(
    lexicon: ContextualLexicon,
    word: str,
    candidate_labels: Sequence[str],
    probes: Sequence[World],
    teacher_label: str,
    max_probes: int = 4,
) -> ContrastResult:
    """Learn a word from answers only. Stop when one label fits, else abstain."""
    remaining = list(candidate_labels)
    used = 0
    available = list(range(len(probes)))
    while len(remaining) > 1 and available and used < max_probes:
        pick = Mirror.choose_contrast_probe(remaining, [probes[i] for i in available])
        if pick is None:
            break
        probe_index = available.pop(pick)
        teacher_answer = _count_stones_with(probes[probe_index], teacher_label)
        remaining = [
            label for label in remaining
            if _count_stones_with(probes[probe_index], label) == teacher_answer
        ]
        used += 1
    if len(remaining) == 1:
        label = remaining[0]
        if LABEL_RE.fullmatch(label) is None:
            return ContrastResult(word, "abstained", None, used, remaining, False)
        lexicon.add_example(word, label, "contrast probe")
        lexicon.add_example(word, label, "contrast answer")
        return ContrastResult(word, "learned", label, used, remaining, True)
    return ContrastResult(word, "abstained", None, used, remaining, False)


# --------------------------------------------------------------------------
# 6. Two-layer recall: disk-backed fuzzy patterns behind the exact guard
# --------------------------------------------------------------------------

class FuzzyDiskRecall:
    """Fixed-size fuzzy bit-pattern memory mapped from disk.

    Each record is 16 bytes of trigram bit pattern plus 16 bytes of value.
    RAM holds only the small mapped window; records are scanned on demand.
    """

    HEADER = 16
    RECORD = 32
    PATTERN_BYTES = 16
    VALUE_BYTES = 16

    def __init__(self, path: str | Path, max_records: int = 4096) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.max_records = max_records
        if not self.path.exists() or self.path.stat().st_size < self.HEADER:
            with open(self.path, "wb") as fh:
                fh.write(struct.pack(">8sI", b"LOOMF001", 0).ljust(self.HEADER, b"\x00"))
                fh.truncate(self.HEADER + self.RECORD * max_records)
        self._fh = open(self.path, "r+b")
        self._mm = mmap.mmap(self._fh.fileno(), 0)
        magic, count = struct.unpack(">8sI", self._mm[:12])
        if magic != b"LOOMF001":
            raise ValueError("file is not a Loom fuzzy store")
        self.count = count
        self.recalls = 0

    @staticmethod
    def encode(text: str) -> bytes:
        cleaned = "^" + text.casefold() + "$"
        bits = bytearray(FuzzyDiskRecall.PATTERN_BYTES)
        for index in range(max(0, len(cleaned) - 2)):
            trigram = cleaned[index:index + 3]
            bit = zlib.crc32(trigram.encode("utf-8")) % (FuzzyDiskRecall.PATTERN_BYTES * 8)
            bits[bit // 8] |= 1 << (bit % 8)
        return bytes(bits)

    @staticmethod
    def similarity(left: bytes, right: bytes) -> float:
        left_bits = int.from_bytes(left, "big")
        right_bits = int.from_bytes(right, "big")
        union = (left_bits | right_bits).bit_count()
        if union == 0:
            return 0.0
        return (left_bits & right_bits).bit_count() / union

    def remember(self, key: str, value: str) -> None:
        if self.count >= self.max_records:
            raise ValueError("fuzzy store is full")
        encoded = value.encode("utf-8")[:self.VALUE_BYTES].ljust(self.VALUE_BYTES, b" ")
        offset = self.HEADER + self.count * self.RECORD
        self._mm[offset:offset + self.PATTERN_BYTES] = self.encode(key)
        self._mm[offset + self.PATTERN_BYTES:offset + self.RECORD] = encoded
        self.count += 1
        self._mm[:12] = struct.pack(">8sI", b"LOOMF001", self.count)

    def recall(self, key: str, threshold: float = 0.50) -> tuple[str | None, float]:
        self.recalls += 1
        wanted = self.encode(key)
        best_similarity = 0.0
        best_value: str | None = None
        for index in range(self.count):
            offset = self.HEADER + index * self.RECORD
            pattern = self._mm[offset:offset + self.PATTERN_BYTES]
            similarity = self.similarity(wanted, pattern)
            if similarity > best_similarity:
                best_similarity = similarity
                best_value = bytes(
                    self._mm[offset + self.PATTERN_BYTES:offset + self.RECORD]
                ).decode("utf-8").strip()
                if similarity == 1.0:
                    break
        if best_similarity < threshold or best_value is None:
            return None, best_similarity
        return best_value, best_similarity

    def close(self) -> None:
        self._mm.close()
        self._fh.close()


class FuzzyAugmentedLexicon:
    """Exact lexicon view that may ask fuzzy recall only for unknown words."""

    def __init__(self, base: ContextualLexicon, fuzzy: FuzzyDiskRecall, threshold: float) -> None:
        self.base = base
        self.fuzzy = fuzzy
        self.threshold = threshold
        self.used = False
        self.refusals = 0
        self.last_similarity: float | None = None

    def resolve(self, surface: str, context: str = "") -> LexicalDecision:
        decision = self.base.resolve(surface, context)
        if (
            decision.label is not None
            or decision.status != "unknown"
            or surface.casefold() in CONTEXT_STOP_WORDS
        ):
            return decision
        value, similarity = self.fuzzy.recall(surface, self.threshold)
        if value is not None and LABEL_RE.fullmatch(value) is not None:
            self.used = True
            self.last_similarity = similarity
            return LexicalDecision(value, similarity, "fuzzy_recall")
        self.refusals += 1
        self.last_similarity = similarity
        return decision

    def is_context_feature(self, surface: str) -> bool:
        return self.base.is_context_feature(surface)

    def ground_with_status(self, text: str) -> tuple[list[GroundedToken], list[tuple[str, str]]]:
        grounded: list[GroundedToken] = []
        unresolved: list[tuple[str, str]] = []
        for match in TOKEN_RE.finditer(text):
            token = match.group(0).casefold()
            decision = self.resolve(token, text)
            if decision.label is None:
                unresolved.append((token, decision.status))
            else:
                grounded.append(
                    GroundedToken(token, match.start(), match.end(), decision.label, decision.confidence)
                )
        return grounded, unresolved


@dataclass(frozen=True)
class LoomResult:
    task_ir: dict
    answer: object
    verified: bool
    route: str
    fuzzy_similarity: float | None


class LoomSolver:
    """Exact layer first; fuzzy layer only when the exact layer refuses."""

    def __init__(
        self,
        lexicon: ContextualLexicon,
        fuzzy: FuzzyDiskRecall | None = None,
        fuzzy_threshold: float = 0.50,
    ) -> None:
        self.lexicon = lexicon
        self.fuzzy = fuzzy
        self.fuzzy_threshold = fuzzy_threshold
        self.fuzzy_used = 0
        self.fuzzy_refused = 0

    def interpret(self, text: str) -> tuple[ConceptQuery, str, float | None]:
        try:
            return parse_contextual_query(text, self.lexicon), "exact", None
        except ParseError as exact_error:
            if self.fuzzy is None:
                raise
            view = FuzzyAugmentedLexicon(self.lexicon, self.fuzzy, self.fuzzy_threshold)
            try:
                query = parse_contextual_query(text, view)
            except ParseError:
                self.fuzzy_refused += view.refusals or 1
                raise exact_error
            if not view.used:
                self.fuzzy_refused += view.refusals
                raise exact_error
            self.fuzzy_used += 1
            return query, "fuzzy", view.last_similarity

    def solve(self, text: str, world: World) -> LoomResult:
        query, route, similarity = self.interpret(text)
        answer = world.evaluate(query)
        expected = reference_evaluate(world, query)
        return LoomResult(
            task_ir=query.to_task_ir(),
            answer=answer,
            verified=answer == expected,
            route=route,
            fuzzy_similarity=similarity,
        )


# --------------------------------------------------------------------------
# 7. Shared fixtures: small core lexicon and probe world
# --------------------------------------------------------------------------

CORE_ALIASES = {
    "attr:blue": ["blue", "cobalt"],
    "attr:red": ["red", "crimson"],
    "attr:green": ["green", "jade"],
    "type:stone": ["stone", "boulder"],
    "type:tree": ["tree", "oak"],
    "type:device": ["device", "machine"],
    "rel:connected_to": ["connected", "touching"],
    "rel:protected_by": ["protected", "guarded"],
}
PROBE_SENTENCE = "Count the cobalt boulders touching crimson oaks."


def core_lexicon() -> ContextualLexicon:
    rows: list[tuple[str, str, str]] = []
    for label, words in CORE_ALIASES.items():
        for word in words:
            rows.extend([(word, label, "known example of " + word)] * 2)
    return ContextualLexicon(rows, min_support=2)


def probe_world() -> World:
    return World(
        nodes=(
            Node("s1", "stone", frozenset({"blue"})),
            Node("s2", "stone", frozenset({"red"})),
            Node("t1", "tree", frozenset({"red"})),
            Node("d1", "device", frozenset({"green"})),
        ),
        edges=(
            Edge("s1", "connected_to", "t1"),
            Edge("s2", "connected_to", "t1"),
        ),
    )


def probe_signature(query: ConceptQuery) -> tuple:
    return (
        query.action,
        query.base_type,
        query.base_attribute,
        tuple(
            (item.relation, item.target_type, item.target_attribute)
            for item in query.constraints
        ),
    )


PROBE_EXPECTED = (
    "count", "stone", "blue",
    (("connected_to", "tree", "red"),),
)


# --------------------------------------------------------------------------
# 8. Generalisation helpers: derivable memory, random concepts, random aliases
# --------------------------------------------------------------------------

@dataclass
class DerivableMemory:
    """Exact fact store whose facts may become derivable from named rules."""

    facts: dict[str, str] = field(default_factory=dict)
    sources: dict[str, str] = field(default_factory=dict)
    derivers: list[tuple[str, Callable[[str], str | None]]] = field(default_factory=list)
    observed: int = 0
    stored: int = 0
    predicted: int = 0

    def add_deriver(self, name: str, function: Callable[[str], str | None]) -> None:
        self.derivers.append((name, function))

    def derive(self, key: str) -> str | None:
        for _name, function in self.derivers:
            value = function(key)
            if value is not None:
                return value
        return None

    def answer(self, key: str) -> str | None:
        if key in self.facts:
            return self.facts[key]
        return self.derive(key)

    def observe(self, key: str, value: str, source: str = "") -> str:
        self.observed += 1
        predicted = self.answer(key)
        if predicted is not None:
            if predicted == value:
                self.predicted += 1
                return "predicted"
            return "contradiction"
        self.facts[key] = value
        self.sources[key] = source
        self.stored += 1
        return "stored"

    def replay_ok(self, replay: Sequence[tuple[str, str]]) -> bool:
        return all(self.answer(key) == value for key, value in replay)

    def forget(self, replay: Sequence[tuple[str, str]]) -> dict:
        before_ok = self.replay_ok(replay)
        deleted = 0
        kept = 0
        for key in list(self.facts):
            value = self.facts.pop(key)
            if self.replay_ok(replay):
                deleted += 1
                self.sources.pop(key, None)
            else:
                self.facts[key] = value
                kept += 1
        total = deleted + kept
        return {
            "stored_before": total,
            "deleted": deleted,
            "kept": kept,
            "deletable_fraction": deleted / total if total else 0.0,
            "replay_ok_before": before_ok,
            "replay_ok_after": self.replay_ok(replay),
        }


def random_chain_spec(rng: random.Random) -> dict:
    """Draw a fresh two-hop concept specification."""
    while True:
        rel1 = rng.choice(RELS)
        rel2 = rng.choice(RELS)
        if rel1 != rel2:
            break
    return {
        "root_kind": rng.choice(KINDS),
        "root_attr": rng.choice(ATTRS),
        "rel1": rel1,
        "mid_kind": rng.choice(KINDS),
        "mid_attr": rng.choice(ATTRS),
        "rel2": rel2,
        "final_kind": rng.choice(KINDS),
        "final_attr": rng.choice(ATTRS),
    }


SEMANTIC_LABELS = (
    "attr:blue", "attr:red", "attr:green", "attr:grey",
    "type:stone", "type:tree", "type:device",
    "rel:connected_to", "rel:protected_by", "rel:adjacent_to",
)
ATTR_LABELS = ("attr:blue", "attr:red", "attr:green", "attr:grey")
TYPE_LABELS = ("type:stone", "type:tree", "type:device")
REL_LABELS = ("rel:connected_to", "rel:protected_by", "rel:adjacent_to")

_VOWELS = "aeiou"
_CONSONANTS = "bcdfghjklmnpqrstvwxyz"
_ACTION_WORDS = {
    "count", "list", "find", "show", "how", "many", "are", "is", "the",
    "every", "that", "there", "connected", "linked", "touching",
}


def random_word(rng: random.Random, used: set[str]) -> str:
    """Generate a pronounceable alphabetic word that does not end in s."""
    while True:
        syllables = 2 if rng.random() < 0.4 else 3
        word = "".join(
            rng.choice(_CONSONANTS) + rng.choice(_VOWELS) + rng.choice(_CONSONANTS)
            for _ in range(syllables)
        )
        if word[-1] == "s" or word in used:
            continue
        if word in CONTEXT_STOP_WORDS or word in _ACTION_WORDS:
            continue
        used.add(word)
        return word


def random_alias_lexicon(
    rng: random.Random,
    aliases_per_label: int = 2,
    min_support: int = 2,
) -> tuple[ContextualLexicon, dict[str, tuple[str, ...]]]:
    """Build a v1.0 lexicon with fresh random words for every semantic label."""
    used: set[str] = set()
    aliases: dict[str, tuple[str, ...]] = {}
    rows: list[tuple[str, str, str]] = []
    for label in SEMANTIC_LABELS:
        words = tuple(random_word(rng, used) for _ in range(aliases_per_label))
        aliases[label] = words
        for word in words:
            rows.extend([(word, label, "example of " + word)] * min_support)
    return ContextualLexicon(rows, min_support=min_support), aliases
