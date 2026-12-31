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
                for fact in list(source.candidates(lit, env)):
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


class Rulebook:
    def __init__(self, text: str = "", max_facts: int = 100_000) -> None:
        self.rules: list[Rule] = []
        self.actions: list[Action] = []
        self.facts: set[Fact] = set()
        self.closed: set[str] = set()
        self.arity: dict[str, int] = {}
        self.max_facts = max_facts
        self._parse(text)
        self._check()

    @classmethod
    def load(cls, *packs: str, max_facts: int = 100_000) -> "Rulebook":
        """Load saved rule files by name; with no names, load every one."""
        paths = [RULEBOOK_DIR / f"{p}.rules" for p in packs] or sorted(RULEBOOK_DIR.glob("*.rules"))
        return cls("\n".join(p.read_text(encoding="utf-8") for p in paths), max_facts=max_facts)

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
        derived = {r.head.pred for r in self.rules}
        for action in self.actions:
            for lit in (*action.when, *action.add, *action.delete):
                self._register(lit)
            effects = (*action.add, *action.delete)
            safe(action.when, action.head.variables().union(*[e.variables() for e in effects]), action.head)
            clash = [e.pred for e in effects if e.pred in derived]
            if clash:
                raise RuleError(f"{action.head.pred} changes derived predicate(s) {clash}")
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
        """Apply every rule until nothing new follows."""
        facts = set(facts)
        for fact in facts:
            self._known(fact[0], len(fact) - 1)
        store = Store(self.facts | facts)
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

    def ask(self, question: str, facts: Iterable[Fact] = ()) -> str:
        """Answer a ground question: yes, no, unknown or conflict."""
        goal = parse_goal(question)
        if len(goal) != 1 or goal[0].variables() or goal[0].naf:
            raise RuleError("ask takes one fact without variables or 'not'")
        lit = goal[0]
        self._known(lit.pred, len(lit.args))
        store = self.infer(facts)
        other = lit.pred[1:] if lit.pred.startswith("-") else "-" + lit.pred
        yes, no = (lit.pred, *lit.args) in store.facts, (other, *lit.args) in store.facts
        if yes and no:
            return "conflict"
        if yes:
            return "yes"
        if no or lit.pred in self.closed:
            return "no"
        return "unknown"

    def find(self, goal: str, facts: Iterable[Fact] = ()) -> list[dict]:
        """All bindings of the named variables that satisfy the goal."""
        literals = parse_goal(goal)
        for lit in literals:
            if not lit.is_comparison:
                self._known(lit.pred, len(lit.args))
        rows = {
            tuple(sorted((k, v) for k, v in env.items() if not k.startswith("_")))
            for env, _ in self.infer(facts).solve(literals)
        }
        return [dict(row) for row in sorted(rows)]

    def explain(self, question: str, facts: Iterable[Fact] = ()) -> list[str]:
        """The chain of saved rules and given facts behind a conclusion."""
        lit = parse_goal(question)[0]
        store = self.infer(facts)
        lines: list[str] = []

        def show(fact: Fact, depth: int) -> None:
            text = str(Literal(fact[0], tuple(fact[1:])))
            proof = store.proofs.get(fact)
            if proof is None:
                lines.append("  " * depth + text + "   [fact]")
                return
            lines.append("  " * depth + text + f"   [rule: {proof[0]}]")
            for support in proof[1]:
                if support[0] == "not":
                    lines.append("  " * (depth + 1) + f"not {Literal(support[1], support[2])}   [nothing shows it]")
                else:
                    show(support, depth + 1)

        target = (lit.pred, *lit.args)
        if target in store.facts:
            show(target, 0)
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
        for action in self.actions:
            for env, _ in store.solve(action.when):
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
        changed = True
        while changed:
            changed = False
            for body, tests, effects, price in positive:
                found = list(relaxed.solve(body + tests))
                for env, used in found:
                    total = price + sum(cost.get(f, 0) for f in used)
                    for effect in effects:
                        fact = _ground(effect, env)
                        if total < cost.get(fact, 1 << 30):
                            cost[fact] = total
                            relaxed.add(fact)
                            changed = True
        best = 1 << 20
        wanted = tuple(l for l in goal if not l.naf)
        for _, used in relaxed.solve(wanted):
            best = min(best, sum(cost.get(f, 0) for f in used))
        return best

    def plan(
        self, goal: str, facts: Iterable[Fact], max_states: int = 50_000,
        shortest: bool = True,
    ) -> Plan:
        """Search for actions that make the goal true.

        shortest=True searches breadth first and returns a shortest plan.
        shortest=False is goal directed: far fewer states, maybe a longer plan.
        """
        literals = parse_goal(goal)
        for lit in literals:
            if not lit.is_comparison:
                self._known(lit.pred, len(lit.args))
        start = frozenset(facts) | frozenset(self.facts)
        missing = self.missing_rules(literals, start)
        if missing:
            return Plan("missing_rule", missing=missing)
        order = itertools.count()
        queue: list = [(0, next(order), start, ())]
        seen = {start}
        expanded = 0
        while queue:
            _, _, state, path = heapq.heappop(queue)
            store = self.infer(state)
            if next(store.solve(literals), None) is not None:
                return Plan("solved", path, expanded)
            if expanded >= max_states:
                return Plan("budget", states_expanded=expanded)
            expanded += 1
            for name, nxt in self._successors(state, store):
                if nxt in seen:
                    continue
                seen.add(nxt)
                if shortest:
                    priority = len(path) + 1
                else:
                    priority = self._estimate(self.infer(nxt), literals)
                heapq.heappush(queue, (priority, next(order), nxt, path + (name,)))
        return Plan("impossible", states_expanded=expanded)
