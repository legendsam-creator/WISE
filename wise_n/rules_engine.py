"""WISE rule engine: reasons and plans from saved rules. Nothing is learned.

Rule files use a small Datalog-style language:

    % comment
    kind(tweety, bird).                          fact
    isa(X, T) :- kind(X, T).                     rule
    flies(X) :- isa(X, bird), not -flies(X).     default with an exception
    -flies(X) :- isa(X, penguin).                explicit "is not"
    closed locked/1.                             if not derived, the answer is "no"
    action walk(A, F, T) when at(A, F), path(F, T) add at(A, T) del at(A, F).

Variables start with a capital letter or "_". Standard library only.
"""

from __future__ import annotations

import heapq
import itertools
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

RULEBOOK_DIR = Path(__file__).with_name("rulebook")

Fact = tuple  # ("at", "robot", "kitchen"); a predicate "-p" means "p is false"

COMPARISONS = {
    "!=": lambda a, b: a != b,
    "=": lambda a, b: a == b,
}
TOKEN = re.compile(r"\s+|%[^\n]*|(:-|!=|[(),.=/\-]|[A-Za-z0-9_]+)|(.)")


class RuleError(ValueError):
    """A rule file or fact is malformed or unsafe."""


class UnknownSymbol(RuleError):
    """A word the rulebook has no rule about. WISE refuses instead of guessing."""


class BudgetExceeded(RuntimeError):
    pass


def is_var(term: str) -> bool:
    return term[0] == "_" or term[0].isupper()


@dataclass(frozen=True)
class Literal:
    pred: str
    args: tuple[str, ...]
    naf: bool = False  # "not p": p cannot be derived

    @property
    def is_comparison(self) -> bool:
        return self.pred in COMPARISONS

    def variables(self) -> set[str]:
        return {a for a in self.args if is_var(a)}

    def __str__(self) -> str:
        if self.is_comparison:
            return f"{self.args[0]} {self.pred} {self.args[1]}"
        body = f"{self.pred}({', '.join(self.args)})" if self.args else self.pred
        return "not " + body if self.naf else body


@dataclass(frozen=True)
class Rule:
    head: Literal
    body: tuple[Literal, ...]

    def __str__(self) -> str:
        return f"{self.head} :- {', '.join(map(str, self.body))}."


@dataclass(frozen=True)
class Action:
    head: Literal
    when: tuple[Literal, ...]
    add: tuple[Literal, ...]
    delete: tuple[Literal, ...]


class _Parser:
    def __init__(self, text: str) -> None:
        self.tokens: list[str] = []
        for match in TOKEN.finditer(text):
            if match.group(2):
                raise RuleError(f"unexpected character {match.group(2)!r}")
            if match.group(1):
                self.tokens.append(match.group(1))
        self.pos = 0
        self.anonymous = itertools.count()

    def peek(self) -> str | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def take(self, expected: str | None = None) -> str:
        token = self.peek()
        if token is None or (expected is not None and token != expected):
            raise RuleError(f"expected {expected or 'more input'!r}, got {token!r}")
        self.pos += 1
        return token

    def accept(self, expected: str) -> bool:
        if self.peek() == expected:
            self.pos += 1
            return True
        return False

    def term(self) -> str:
        token = self.take()
        if not re.fullmatch(r"[A-Za-z0-9_]+", token):
            raise RuleError(f"expected a name, got {token!r}")
        if token == "_":
            return f"_{next(self.anonymous)}"
        return token

    def atom(self) -> Literal:
        sign = "-" if self.accept("-") else ""
        name = self.term()
        args: list[str] = []
        if self.accept("("):
            args.append(self.term())
            while self.accept(","):
                args.append(self.term())
            self.take(")")
        return Literal(sign + name, tuple(args))

    def literal(self) -> Literal:
        if self.accept("not"):
            atom = self.atom()
            return Literal(atom.pred, atom.args, naf=True)
        start = self.pos
        if self.peek() != "-":
            left = self.term()
            if self.peek() in COMPARISONS:
                op = self.take()
                return Literal(op, (left, self.term()))
            self.pos = start
        return self.atom()

    def literals(self) -> tuple[Literal, ...]:
        items = [self.literal()]
        while self.accept(","):
            items.append(self.literal())
        return tuple(items)


def parse_goal(text: str) -> tuple[Literal, ...]:
    parser = _Parser(text.strip().rstrip("."))
    goal = parser.literals()
    if parser.peek() is not None:
        raise RuleError(f"unexpected {parser.peek()!r} in goal")
    return goal


def parse_facts(text: str) -> set[Fact]:
    parser, facts = _Parser(text), set()
    while parser.peek() is not None:
        atom = parser.atom()
        parser.take(".")
        if atom.variables():
            raise RuleError(f"a fact cannot contain variables: {atom}")
        facts.add((atom.pred, *atom.args))
    return facts


def _bind(args: tuple[str, ...], values: tuple[str, ...], env: dict) -> dict | None:
    out = env
    for arg, value in zip(args, values):
        if is_var(arg):
            bound = out.get(arg)
            if bound is None:
                if out is env:
                    out = dict(env)
                out[arg] = value
            elif bound != value:
                return None
        elif arg != value:
            return None
    return out


def _ground(literal: Literal, env: dict) -> Fact:
    return (literal.pred, *(env.get(a, a) for a in literal.args))


class Store:
    """Facts indexed by predicate and by (predicate, first argument)."""

    def __init__(self, facts: Iterable[Fact] = ()) -> None:
        self.facts: set[Fact] = set()
        self.by_pred: dict[str, list[Fact]] = {}
        self.by_first: dict[tuple, list[Fact]] = {}
        self.proofs: dict[Fact, tuple] = {}
        for fact in sorted(facts):
            self.add(fact)

    def add(self, fact: Fact) -> bool:
        if fact in self.facts:
            return False
        self.facts.add(fact)
        self.by_pred.setdefault(fact[0], []).append(fact)
        if len(fact) > 1:
            self.by_first.setdefault((fact[0], fact[1]), []).append(fact)
        return True

    def candidates(self, literal: Literal, env: dict) -> list[Fact]:
        if literal.args:
            first = env.get(literal.args[0], literal.args[0])
            if not is_var(first):
                return self.by_first.get((literal.pred, first), [])
        return self.by_pred.get(literal.pred, [])

    def solve(
        self, body: tuple[Literal, ...], env: dict | None = None,
        delta: tuple[int, "Store"] | None = None,
    ) -> Iterator[tuple[dict, tuple]]:
        """Yield (bindings, supporting facts) for every way to satisfy body."""
        def walk(remaining: list[int], env: dict, used: tuple):
            if not remaining:
                yield env, used
                return
            # Tests run as soon as their variables are bound; otherwise join
            # the positive literal with the most bound arguments.
            chosen, best = None, -1
            for index in remaining:
                lit = body[index]
                if lit.naf or lit.is_comparison:
                    anonymous_ok = lit.naf
                    if all(v in env or (anonymous_ok and v.startswith("_")) for v in lit.variables()):
                        chosen = index
                        break
                    continue
                bound = sum(1 for a in lit.args if not is_var(a) or a in env)
                if delta and delta[0] == index:
                    bound += 100
                if bound > best:
                    chosen, best = index, bound
            if chosen is None:
                raise RuleError("unsafe body: " + ", ".join(map(str, body)))
            lit = body[chosen]
            rest = [i for i in remaining if i != chosen]
            if lit.is_comparison:
                left, right = (env.get(a, a) for a in lit.args)
                if COMPARISONS[lit.pred](left, right):
                    yield from walk(rest, env, used)
            elif lit.naf:
                if not any(_bind(lit.args, f[1:], env) is not None for f in self.candidates(lit, env)):
                    yield from walk(rest, env, used + (("not", str(lit.pred), tuple(env.get(a, a) for a in lit.args)),))
            else:
                source = delta[1] if delta and delta[0] == chosen else self
                for fact in source.candidates(lit, env):
                    if len(fact) - 1 != len(lit.args):
                        continue
                    extended = _bind(lit.args, fact[1:], env)
                    if extended is not None:
                        yield from walk(rest, extended, used + (fact,))

        yield from walk(list(range(len(body))), env or {}, ())


@dataclass
class Plan:
    status: str  # solved | impossible | budget | missing_rule
    steps: tuple[str, ...] = ()
    states_expanded: int = 0
    missing: tuple[str, ...] = ()
    states_generated: int = 0


class Rulebook:
    def __init__(
        self, text: str = "", max_facts: int = 100_000,
        max_rule_matches: int = 50_000,
    ) -> None:
        if isinstance(max_facts, bool) or not isinstance(max_facts, int) or max_facts < 1:
            raise ValueError("max_facts must be a positive integer")
        if (
            isinstance(max_rule_matches, bool)
            or not isinstance(max_rule_matches, int)
            or max_rule_matches < 1
        ):
            raise ValueError("max_rule_matches must be a positive integer")
        self.rules: list[Rule] = []
        self.actions: list[Action] = []
        self.facts: set[Fact] = set()
        self.closed: set[str] = set()
        self.arity: dict[str, int] = {}
        self.max_facts = max_facts
        self.max_rule_matches = max_rule_matches
        self._parse(text)
        self._check()
        if len(self.facts) > self.max_facts:
            raise BudgetExceeded(f"more than {self.max_facts} base facts")

    @classmethod
    def load(
        cls, *packs: str, max_facts: int = 100_000,
        max_rule_matches: int = 50_000,
    ) -> "Rulebook":
        """Load named rule packs from this directory only."""
        if packs:
            paths = []
            root = RULEBOOK_DIR.resolve()
            for pack in packs:
                if not isinstance(pack, str) or not re.fullmatch(r"[a-z0-9_-]+", pack):
                    raise RuleError(f"invalid rule-pack name: {pack!r}")
                path = (RULEBOOK_DIR / f"{pack}.rules").resolve()
                if path.parent != root:
                    raise RuleError(f"rule pack escapes the rulebook directory: {pack!r}")
                paths.append(path)
        else:
            paths = sorted(RULEBOOK_DIR.glob("*.rules"))
        return cls(
            "\n".join(p.read_text(encoding="utf-8") for p in paths),
            max_facts=max_facts, max_rule_matches=max_rule_matches,
        )

    def _parse(self, text: str) -> None:
        parser = _Parser(text)
        while parser.peek() is not None:
            if parser.accept("closed"):
                name = parser.term()
                parser.take("/")
                self._register(Literal(name, ("x",) * int(parser.take())))
                self.closed.add(name)
            elif parser.accept("action"):
                head = parser.atom()
                parser.take("when")
                when = parser.literals()
                add = parser.literals() if parser.accept("add") else ()
                delete = parser.literals() if parser.accept("del") else ()
                self.actions.append(Action(head, when, add, delete))
            else:
                head = parser.atom()
                if parser.accept(":-"):
                    self.rules.append(Rule(head, parser.literals()))
                elif head.variables():
                    raise RuleError(f"a fact cannot contain variables: {head}")
                else:
                    self._register(head)
                    self.facts.add((head.pred, *head.args))
                    if len(self.facts) > self.max_facts:
                        raise BudgetExceeded(f"more than {self.max_facts} base facts")
            parser.take(".")

    def _register(self, literal: Literal) -> None:
        if literal.is_comparison:
            return
        name = literal.pred.lstrip("-")
        if self.arity.setdefault(name, len(literal.args)) != len(literal.args):
            raise RuleError(f"{name!r} is used with {len(literal.args)} and {self.arity[name]} arguments")

    def _check(self) -> None:
        def safe(body, needed, label):
            bound = set().union(*[l.variables() for l in body if not l.naf and not l.is_comparison], set())
            for lit in body:
                if lit.naf or lit.is_comparison:
                    needed = needed | {v for v in lit.variables() if not (lit.naf and v.startswith("_"))}
            if needed - bound:
                raise RuleError(f"unbound variables {sorted(needed - bound)} in {label}")

        for rule in self.rules:
            for lit in (rule.head, *rule.body):
                self._register(lit)
            safe(rule.body, rule.head.variables(), rule)
        derived = {r.head.pred.lstrip("-") for r in self.rules}
        for action in self.actions:
            for lit in (*action.when, *action.add, *action.delete):
                self._register(lit)
            effects = (*action.add, *action.delete)
            safe(action.when, action.head.variables().union(*[e.variables() for e in effects]), action.head)
            clash = [e.pred for e in effects if e.pred.lstrip("-") in derived]
            if clash:
                raise RuleError(f"{action.head.pred} changes derived predicate(s) {clash}")
            added = {(item.pred, item.args) for item in action.add}
            deleted = {(item.pred, item.args) for item in action.delete}
            if added & deleted:
                raise RuleError(f"{action.head.pred} adds and deletes the same fact")
            signed_effects = {
                (item.pred[1:] if item.pred.startswith("-") else "-" + item.pred, item.args)
                for item in effects
            }
            effect_keys = {(item.pred, item.args) for item in effects}
            if any(key in signed_effects for key in effect_keys):
                raise RuleError(f"{action.head.pred} has contradictory positive/negative effects")
        # Stratify: a predicate under "not" must be complete before it is tested.
        level = {p: 0 for r in self.rules for p in (r.head.pred, *(l.pred for l in r.body))}
        changed = True
        while changed:
            changed = False
            for rule in self.rules:
                for lit in rule.body:
                    if lit.is_comparison:
                        continue
                    need = level[lit.pred] + (1 if lit.naf else 0)
                    if level[rule.head.pred] < need:
                        if need > len(level):
                            raise RuleError(f"'not' goes round in a circle through {rule.head.pred!r}")
                        level[rule.head.pred] = need
                        changed = True
        self.strata = [
            [r for r in self.rules if level[r.head.pred] == n]
            for n in sorted({level[r.head.pred] for r in self.rules})
        ]

    def _known(self, pred: str, args: int) -> None:
        name = pred.lstrip("-")
        if name not in self.arity:
            raise UnknownSymbol(f"no rule mentions {name!r}")
        if self.arity[name] != args:
            raise RuleError(f"{name!r} takes {self.arity[name]} arguments, got {args}")

    # ----- reasoning -------------------------------------------------------

    def infer(self, facts: Iterable[Fact] = ()) -> Store:
        """Apply every rule until nothing new follows, under a fact-count cap."""
        provided: set[Fact] = set()
        additional = 0
        try:
            for fact in facts:
                if not isinstance(fact, tuple) or not fact:
                    raise RuleError(f"fact must be a non-empty tuple: {fact!r}")
                if not isinstance(fact[0], str) or not fact[0]:
                    raise RuleError(f"fact predicate must be non-empty text: {fact!r}")
                if any(not isinstance(term, str) or not term for term in fact[1:]):
                    raise RuleError(f"fact arguments must be non-empty strings: {fact!r}")
                self._known(fact[0], len(fact) - 1)
                if fact not in provided and fact not in self.facts:
                    additional += 1
                    if len(self.facts) + additional > self.max_facts:
                        raise BudgetExceeded(f"more than {self.max_facts} base facts")
                provided.add(fact)
        except TypeError as exc:
            raise RuleError("facts must be an iterable of fact tuples") from exc
        combined = self.facts | provided
        if len(combined) > self.max_facts:
            raise BudgetExceeded(f"more than {self.max_facts} base facts")
        store = Store(combined)
        rule_matches = 0
        for rules in self.strata:
            delta: Store | None = None
            while delta is None or delta.facts:
                new: dict[Fact, tuple] = {}
                for rule in rules:
                    if delta is None:
                        passes = [None]
                    else:
                        passes = [
                            (i, delta) for i, l in enumerate(rule.body)
                            if not l.naf and not l.is_comparison and l.pred in delta.by_pred
                        ]
                    for chosen in passes:
                        for env, used in store.solve(rule.body, delta=chosen):
                            rule_matches += 1
                            if rule_matches > self.max_rule_matches:
                                raise BudgetExceeded(
                                    f"more than {self.max_rule_matches} rule matches in one inference"
                                )
                            fact = _ground(rule.head, env)
                            if fact not in store.facts and fact not in new:
                                new[fact] = (rule, used)
                                if len(store.facts) + len(new) > self.max_facts:
                                    raise BudgetExceeded(f"more than {self.max_facts} facts")
                for fact, proof in new.items():
                    store.add(fact)
                    store.proofs[fact] = proof
                delta = Store(new)
        return store

    def _validate_query(self, literals: tuple[Literal, ...], *, allow_variables: bool) -> None:
        if not literals:
            raise RuleError("query must contain at least one literal")
        positive_bound: set[str] = set()
        for lit in literals:
            if not lit.is_comparison:
                self._known(lit.pred, len(lit.args))
            if not lit.naf and not lit.is_comparison:
                positive_bound.update(lit.variables())
            if not allow_variables and lit.variables():
                raise RuleError("query must be ground")
        required = set().union(*(
            lit.variables() for lit in literals if lit.naf or lit.is_comparison
        ), set())
        unbound = required - positive_bound
        if unbound:
            raise RuleError(f"query contains unbound variables: {sorted(unbound)}")

    def ask(self, question: str, facts: Iterable[Fact] = ()) -> str:
        """Answer a ground question: yes, no, unknown or conflict."""
        goal = parse_goal(question)
        if len(goal) != 1 or goal[0].is_comparison or goal[0].naf:
            raise RuleError("ask takes one ground fact without variables or 'not'")
        self._validate_query(goal, allow_variables=False)
        lit = goal[0]
        store = self.infer(facts)
        if lit.pred.startswith("-"):
            base_pred = lit.pred[1:]
            positive = (base_pred, *lit.args)
            negative = (lit.pred, *lit.args)
            if positive in store.facts and negative in store.facts:
                return "conflict"
            if negative in store.facts:
                return "yes"
            if positive in store.facts:
                return "no"
            if base_pred in self.closed:
                return "yes"
            return "unknown"

        negative = ("-" + lit.pred, *lit.args)
        positive = (lit.pred, *lit.args)
        if positive in store.facts and negative in store.facts:
            return "conflict"
        if positive in store.facts:
            return "yes"
        if negative in store.facts or lit.pred in self.closed:
            return "no"
        return "unknown"

    def find(self, goal: str, facts: Iterable[Fact] = ()) -> list[dict]:
        """All bindings of the named variables that satisfy the goal, under a match cap."""
        literals = parse_goal(goal)
        self._validate_query(literals, allow_variables=True)
        store = self.infer(facts)
        rows = set()
        matches = 0
        for env, _ in store.solve(literals):
            matches += 1
            if matches > self.max_rule_matches:
                raise BudgetExceeded(
                    f"more than {self.max_rule_matches} query matches"
                )
            rows.add(tuple(sorted(
                (key, value) for key, value in env.items() if not key.startswith("_")
            )))
        return [dict(row) for row in sorted(rows)]

    def explain(self, question: str, facts: Iterable[Fact] = ()) -> list[str]:
        """Explain one ground literal without silently dropping query structure."""
        literals = parse_goal(question)
        if len(literals) != 1 or literals[0].is_comparison or literals[0].variables():
            raise RuleError("explain takes exactly one ground fact literal")
        lit = literals[0]
        self._validate_query(literals, allow_variables=False)
        store = self.infer(facts)
        lines: list[str] = []

        def show(fact: Fact, depth: int, visited: set[Fact]) -> None:
            if fact in visited:
                lines.append("  " * depth + str(Literal(fact[0], tuple(fact[1:]))) + "   [cycle]")
                return
            visited.add(fact)
            text = str(Literal(fact[0], tuple(fact[1:])))
            proof = store.proofs.get(fact)
            if proof is None:
                lines.append("  " * depth + text + "   [fact]")
                return
            lines.append("  " * depth + text + f"   [rule: {proof[0]}]")
            for support in proof[1]:
                if support[0] == "not":
                    lines.append(
                        "  " * (depth + 1)
                        + f"not {Literal(support[1], support[2])}   [NAF: no supporting fact]"
                    )
                else:
                    show(support, depth + 1, visited)

        target = (lit.pred, *lit.args)
        if lit.naf:
            positive_target = (lit.pred, *lit.args)
            if positive_target in store.facts:
                lines.append(f"not {Literal(lit.pred, lit.args)}   [not satisfied: positive fact exists]")
            else:
                lines.append(f"not {Literal(lit.pred, lit.args)}   [NAF: no positive fact derived]")
            return lines

        if target in store.facts:
            show(target, 0, set())
            return lines

        if lit.pred.startswith("-"):
            positive = (lit.pred[1:], *lit.args)
            if positive in store.facts:
                lines.append(f"{Literal(lit.pred, lit.args)}   [not supported: positive fact exists]")
            elif lit.pred[1:] in self.closed:
                lines.append(f"{Literal(lit.pred, lit.args)}   [closed-world absence of positive fact]")
            else:
                lines.append(f"{Literal(lit.pred, lit.args)}   [unknown: no explicit negative fact]")
            return lines

        negative = ("-" + lit.pred, *lit.args)
        if negative in store.facts:
            lines.append(f"{Literal(lit.pred, lit.args)}   [no: explicit negative fact]")
        elif lit.pred in self.closed:
            lines.append(f"{Literal(lit.pred, lit.args)}   [no: predicate is closed and no fact was derived]")
        else:
            lines.append(f"{Literal(lit.pred, lit.args)}   [unknown: no supporting fact or rule]")
        return lines

    # ----- planning --------------------------------------------------------

    def missing_rules(self, goal: tuple[Literal, ...], facts: Iterable[Fact]) -> tuple[str, ...]:
        """Goal predicates that no fact, rule or action could ever produce."""
        possible = {f[0] for f in self.facts | set(facts)}
        producers = [(r.head.pred, r.body) for r in self.rules]
        producers += [(e.pred, a.when) for a in self.actions for e in a.add]
        changed = True
        while changed:
            changed = False
            for pred, body in producers:
                if pred not in possible and all(
                    l.naf or l.is_comparison or l.pred in possible for l in body
                ):
                    possible.add(pred)
                    changed = True
        missing: list[str] = []
        seen: set[str] = set()

        def trace(pred: str) -> None:
            if pred in possible or pred in seen:
                return
            seen.add(pred)
            bodies = [body for head, body in producers if head == pred]
            if not bodies:
                missing.append(pred)
            for body in bodies:
                for lit in body:
                    if not lit.naf and not lit.is_comparison:
                        trace(lit.pred)

        for lit in goal:
            if not lit.naf and not lit.is_comparison:
                trace(lit.pred)
        return tuple(missing)

    def _successors(self, state: frozenset, store: Store) -> Iterator[tuple[str, frozenset]]:
        matches = 0
        for action in self.actions:
            for env, _ in store.solve(action.when):
                matches += 1
                if matches > self.max_rule_matches:
                    raise BudgetExceeded(
                        f"more than {self.max_rule_matches} action matches in one state"
                    )
                nxt = set(state)
                nxt.difference_update(_ground(e, env) for e in action.delete)
                nxt.update(_ground(e, env) for e in action.add)
                name = str(Literal(action.head.pred, tuple(env.get(a, a) for a in action.head.args)))
                yield name, frozenset(nxt)

    def _estimate(self, store: Store, goal: tuple[Literal, ...]) -> int:
        """Rough distance to the goal, ignoring what actions destroy (h_add)."""
        relaxed = Store(store.facts)
        cost = {fact: 0 for fact in relaxed.facts}
        steps = [(a.when, a.add, 1) for a in self.actions]
        steps += [(r.body, (r.head,), 0) for r in self.rules]
        positive = [(tuple(l for l in body if not l.naf and not l.is_comparison),
                     tuple(l for l in body if l.is_comparison), effects, price)
                    for body, effects, price in steps]
        work = 0
        changed = True
        while changed:
            changed = False
            for body, tests, effects, price in positive:
                for env, used in relaxed.solve(body + tests):
                    work += 1
                    if work > self.max_rule_matches:
                        return 0
                    total = price + sum(cost.get(f, 0) for f in used)
                    for effect in effects:
                        fact = _ground(effect, env)
                        if total < cost.get(fact, 1 << 30):
                            cost[fact] = total
                            relaxed.add(fact)
                            changed = True
        if any(lit.naf for lit in goal):
            return 0
        best = 1 << 20
        wanted = tuple(l for l in goal if not l.is_comparison) + tuple(
            l for l in goal if l.is_comparison
        )
        for _, used in relaxed.solve(wanted):
            work += 1
            if work > self.max_rule_matches:
                return 0
            best = min(best, sum(cost.get(f, 0) for f in used))
        return best

    def plan(
        self, goal: str, facts: Iterable[Fact], max_states: int = 50_000,
        shortest: bool = True,
    ) -> Plan:
        """Search for actions under a cap on *all discovered states*.

        BFS returns a shortest plan. Goal-directed mode uses a relaxed estimate.
        Parent pointers keep path storage linear in the number of discovered states.
        """
        if isinstance(max_states, bool) or not isinstance(max_states, int) or max_states < 1:
            raise ValueError("max_states must be a positive integer")
        if not isinstance(shortest, bool):
            raise ValueError("shortest must be a boolean")
        literals = parse_goal(goal)
        self._validate_query(literals, allow_variables=True)
        start_values = set(self.facts)
        for fact in facts:
            start_values.add(fact)
            if len(start_values) > self.max_facts:
                return Plan("budget", states_generated=1)
        start = frozenset(start_values)
        # Validate the initial state and enforce max_facts before search begins.
        try:
            self.infer(start)
        except BudgetExceeded:
            return Plan("budget", states_generated=1)
        missing = self.missing_rules(literals, start)
        if missing:
            return Plan("missing_rule", missing=missing)

        order = itertools.count()
        queue: list = [(0, next(order), start)]
        parent: dict[frozenset, tuple[frozenset, str] | None] = {start: None}
        depth: dict[frozenset, int] = {start: 0}
        expanded = 0

        def reconstruct(state: frozenset) -> tuple[str, ...]:
            steps: list[str] = []
            current = state
            while parent[current] is not None:
                previous, action_name = parent[current]  # type: ignore[misc]
                steps.append(action_name)
                current = previous
            steps.reverse()
            return tuple(steps)

        while queue:
            _priority, _sequence, state = heapq.heappop(queue)
            try:
                store = self.infer(state)
            except BudgetExceeded:
                return Plan("budget", states_expanded=expanded, states_generated=len(parent))
            if next(store.solve(literals), None) is not None:
                return Plan(
                    "solved", reconstruct(state), expanded,
                    states_generated=len(parent),
                )
            if expanded >= max_states:
                return Plan("budget", states_expanded=expanded, states_generated=len(parent))
            expanded += 1

            try:
                for name, nxt in self._successors(state, store):
                    if nxt in parent:
                        continue
                    # The cap includes the start state and every queued/frontier state.
                    if len(parent) >= max_states:
                        return Plan(
                            "budget", states_expanded=expanded,
                            states_generated=len(parent),
                        )
                    parent[nxt] = (state, name)
                    depth[nxt] = depth[state] + 1
                    if shortest:
                        priority = depth[nxt]
                    else:
                        try:
                            estimate_store = self.infer(nxt)
                        except BudgetExceeded:
                            return Plan(
                                "budget", states_expanded=expanded,
                                states_generated=len(parent),
                            )
                        priority = self._estimate(estimate_store, literals)
                    heapq.heappush(queue, (priority, next(order), nxt))
            except BudgetExceeded:
                return Plan(
                    "budget", states_expanded=expanded,
                    states_generated=len(parent),
                )

        return Plan("impossible", states_expanded=expanded, states_generated=len(parent))
