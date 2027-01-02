"""PCFG chart parser with exhaustive research defaults and optional deployment bounds.

Grammar induction uses training-only MASC dependency trees. Constituents are
contiguous dependency-subtree projections, not independent constituency gold.
"""
from __future__ import annotations
import hashlib
import math
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from typing import Iterable, Sequence

POS = frozenset("NOUN PROPN PRON VERB AUX ADJ ADV ADP DET CCONJ SCONJ NUM PART INTJ PUNCT X".split())
CLAUSAL = frozenset({"ccomp", "xcomp", "csubj", "advcl", "acl"})
START_SYMBOL = "START"
PHRASE_CATEGORIES = {
    "NOUN": "NP", "PROPN": "NP", "PRON": "NP",
    "VERB": "VP", "AUX": "VP",
    "ADJ": "ADJP", "ADV": "ADVP", "ADP": "PP",
    "DET": "DP", "NUM": "NUMP",
    "CCONJ": "CONJP", "SCONJ": "CP",
    "PART": "PARTP", "INTJ": "INTJP",
    "PUNCT": "PUNCTP", "X": "XP",
}

def upos(value: str) -> str:
    tag = (value or "X").upper()
    if tag in POS: return tag
    if tag in {"NN", "NNS"}: return "NOUN"
    if tag in {"NNP", "NNPS"}: return "PROPN"
    if tag in {"PRP", "PRP$", "WP", "WP$"}: return "PRON"
    if tag.startswith("VB"): return "VERB"
    if tag == "MD": return "AUX"
    if tag.startswith("JJ"): return "ADJ"
    if tag.startswith("RB") or tag == "WRB": return "ADV"
    if tag in {"IN", "TO"}: return "ADP"
    if tag in {"DT", "PDT", "WDT"}: return "DET"
    if tag == "CC": return "CCONJ"
    if tag == "CD": return "NUM"
    if tag == "RP": return "PART"
    if tag in {".", ",", ":", "''", "-LRB-", "-RRB-", "#", "$"}: return "PUNCT"
    return "X"

def base_category(symbol: str) -> str:
    """Remove the grammatical-function annotation from a phrase symbol."""
    return symbol.split("|", 1)[0]


def phrase_category(tag: str, relation: str) -> str:
    """Return a constituent type, preserving clausal dependency projections."""
    normalized = upos(tag)
    rel = (relation or "dep").casefold()
    rel_base = rel.split(":", 1)[0]
    if rel_base in CLAUSAL or rel == "parataxis":
        base = "S"
    else:
        base = PHRASE_CATEGORIES.get(normalized, "XP")
    # Grammatical function is an explicit feature, not part of the phrase type.
    # Keeping it in the symbol prevents nsubj/obj/obl and clause functions from
    # being collapsed during grammar induction and chart construction.
    return f"{base}|{rel}"


def sentence_root_category(tag: str, relation: str) -> str:
    """Give each sentence-root production a category conditioned on head POS."""
    normalized = upos(tag)
    if normalized in {"VERB", "AUX"}:
        base = "S"
    else:
        base = "FRAG_" + base_category(phrase_category(normalized, relation))
    # The ROOT_ feature distinguishes root productions by lexical head POS.
    # base_category() deliberately strips this suffix for coarse span labels.
    return f"{base}|ROOT_{normalized}"


def category(tag: str, relation: str, root: bool) -> str:
    """Map a dependency head to a phrase category or typed sentence-root type."""
    return sentence_root_category(tag, relation) if root else phrase_category(tag, relation)

def ident(*parts: object) -> str:
    return hashlib.sha256(repr(parts).encode("utf-8")).hexdigest()[:20]

@dataclass(frozen=True)
class Rule:
    rule_id: str
    lhs: str
    rhs: tuple[str, ...]
    count: int
    probability: float
    head_side: str = "left"

@dataclass(frozen=True)
class Alternative:
    alternative_id: str
    symbol: str
    start: int
    end: int
    score: float
    rule_id: str
    split: int | None = None
    left_id: str | None = None
    right_id: str | None = None
    # Lexical POS of the constituent's propagated lexical head.
    pos_tag: str | None = None
    # Direct child references preserve derivations after chart-cell pruning.
    left: "Alternative | None" = field(default=None, compare=False, repr=False)
    right: "Alternative | None" = field(default=None, compare=False, repr=False)
    # Lexical head position propagated through the induced head-percolation rule.
    head_index: int | None = None

@dataclass(frozen=True)
class PackedForest:
    schema: str
    tokens: tuple[str, ...]
    alternatives: tuple[Alternative, ...]
    roots: tuple[str, ...]
    complete: bool
    truncated: bool
    top_k_pruned: bool = False
    budget_exhausted: bool = False

    def spans(self) -> frozenset[tuple[int, int, str]]:
        """Union of phrase spans across every retained derivation."""
        return frozenset(
            (a.start, a.end, base_category(a.symbol)) for a in self.alternatives
            if a.symbol not in POS and a.symbol != START_SYMBOL
            and not a.symbol.startswith("@")
        )

    def best_spans(self) -> frozenset[tuple[int, int, str]]:
        """Phrase spans in the highest-scoring complete derivation."""
        by_id = {item.alternative_id: item for item in self.alternatives}
        if not self.roots:
            return frozenset()
        spans = set()
        visited = set()
        def visit(item):
            if item is None or item.alternative_id in visited:
                return
            visited.add(item.alternative_id)
            if (item.symbol not in POS and item.symbol != START_SYMBOL
                    and not item.symbol.startswith("@")):
                spans.add((item.start, item.end, base_category(item.symbol)))
            visit(item.left or by_id.get(item.left_id))
            visit(item.right or by_id.get(item.right_id))
        visit(by_id.get(self.roots[0]))
        return frozenset(spans)

@dataclass(frozen=True)
class Evaluation:
    sentences: int
    complete_parses: int
    gold_spans: int
    predicted_spans: int
    exact_matches: int
    precision: float
    recall: float
    f1: float
    oracle_span_recall: float
    document_overlap: tuple[str, ...]
    truncated_sentences: int = 0
    best_missed_by_label: tuple[tuple[str, int], ...] = ()
    forest_missed_by_label: tuple[tuple[str, int], ...] = ()
    best_extra_by_label: tuple[tuple[str, int], ...] = ()
    top_k_pruned_sentences: int = 0
    budget_exhausted_sentences: int = 0

class GrammarChartParser:
    schema = "WISE.GrammarChartParser.v1"

    def __init__(self, top_k: int | None = None, max_tokens: int | None = None,
                 max_chart_items: int | None = None,
                 lexical_weight: float = 1.0,
                 grammar_weight: float = 1.0):
        if ((top_k is not None and not 1 <= top_k <= 64)
                or (max_tokens is not None and max_tokens < 1)
                or (max_chart_items is not None and max_chart_items < 1)
                or not math.isfinite(lexical_weight) or lexical_weight < 0
                or not math.isfinite(grammar_weight) or grammar_weight < 0
                or lexical_weight + grammar_weight == 0):
            raise ValueError("invalid chart bounds or ranking weights")
        # Research defaults are exhaustive. A deployment profile must provide
        # measured top_k and max_chart_items bounds for the 2 GiB device gate.
        self.top_k, self.max_tokens = top_k, max_tokens
        self.max_chart_items = max_chart_items
        self.lexical_weight = float(lexical_weight)
        self.grammar_weight = float(grammar_weight)
        self.counts = Counter()
        self.lhs_counts = Counter()
        self.lexicon = defaultdict(Counter)
        self.pos_counts = Counter()
        self.documents = set()
        self.rules = ()
        self.binary = {}
        self.binary_by_left = {}
        self.binary_by_right = {}
        self.unary = {}
        self.start_counts = Counter()
        self.start_total = 0
        self.start_pos_counts = Counter()
        self.rootless_training_sentences = 0
        self.multi_root_training_sentences = 0
        self.start_rules = ()
        self.start_by_symbol = {}
        self.reachable_symbols = frozenset()
        self.reachable_rule_ids = frozenset()
        self.fitted = False

    @staticmethod
    def _binarize(lhs: str, rhs: tuple[str, ...], head_position: int):
        """Binarize while preserving the source tree's lexical-head direction."""
        if not rhs or not 0 <= head_position < len(rhs):
            raise ValueError("production head position is outside the RHS")
        if len(rhs) == 1:
            return ((lhs, rhs, "left"),)
        if len(rhs) == 2:
            return ((lhs, rhs, "left" if head_position == 0 else "right"),)
        result, current = [], rhs[0]
        for i in range(1, len(rhs) - 1):
            suffix = rhs[i:]
            intermediate = "@" + lhs + ":" + ident(*suffix)
            # If the real lexical head is still in a later suffix, the
            # intermediate node uses a temporary left head; the final
            # production will select the branch that actually contains it.
            if head_position == i:
                head_side = "right"
            else:
                head_side = "left"
            result.append((intermediate, (current, suffix[0]), head_side))
            current = intermediate
        result.append((
            lhs, (current, rhs[-1]),
            "left" if head_position < len(rhs) - 1 else "right",
        ))
        return tuple(result)

    def fit(self, sentences: Sequence[object], allowed_split: str = "train"):
        if not sentences: raise ValueError("training sentences required")
        # Validate the complete input split before changing fitted state. A
        # failed refit must not destroy a previously usable grammar.
        for sentence in sentences:
            if getattr(sentence, "split", allowed_split) != allowed_split:
                raise ValueError("non-training document passed to grammar induction")

        # fit() is replacement training, not implicit incremental training.
        # Reusing an instance must produce the same model as a fresh instance.
        self.counts = Counter()
        self.lhs_counts = Counter()
        self.lexicon = defaultdict(Counter)
        self.pos_counts = Counter()
        self.documents = set()
        self.rules = ()
        self.binary = {}
        self.binary_by_left = {}
        self.binary_by_right = {}
        self.unary = {}
        self.start_counts = Counter()
        self.start_total = 0
        self.start_pos_counts = Counter()
        self.rootless_training_sentences = 0
        self.multi_root_training_sentences = 0
        self.start_rules = ()
        self.start_by_symbol = {}
        self.reachable_symbols = frozenset()
        self.reachable_rule_ids = frozenset()
        self.fitted = False

        for sentence in sentences:
            doc = str(getattr(sentence, "document_id", ""))
            if doc: self.documents.add(doc)
            words, tags = tuple(sentence.tokens), tuple(upos(x) for x in sentence.pos)
            if not words or len(words) != len(tags): continue
            for word, tag in zip(words, tags):
                self.lexicon[word.casefold()][tag] += 1
                self.pos_counts[tag] += 1
            children = defaultdict(list)
            roots = set()
            for child, head in enumerate(sentence.heads):
                if head < 0 or head >= len(words): roots.add(child)
                else: children[head].append(child)
            if len(roots) == 1:
                root_index = next(iter(roots))
                root_symbol = category(
                    tags[root_index], sentence.dependency_relations[root_index], True
                )
                root_pos = tags[root_index]
                self.start_counts[root_symbol] += 1
                self.start_total += 1
                self.start_pos_counts[(root_symbol, root_pos)] += 1
            elif not roots:
                self.rootless_training_sentences += 1
            else:
                self.multi_root_training_sentences += 1
            memo = {}
            def visit(node, active=frozenset()):
                if node in memo: return memo[node]
                if node in active: return (node,)
                values = {node}
                for child in children[node]: values.update(visit(child, active | {node}))
                memo[node] = tuple(sorted(values))
                return memo[node]
            for node in range(len(words)):
                positions = visit(node)
                if not positions or positions[-1]-positions[0]+1 != len(positions):
                    continue
                rel = "root" if node in roots else sentence.dependency_relations[node]
                lhs = category(tags[node], rel, node in roots)
                parts = [
                    (
                        visit(child)[0],
                        category(tags[child], sentence.dependency_relations[child], False),
                        False,
                    )
                    for child in children[node]
                    if visit(child)[-1] - visit(child)[0] + 1 == len(visit(child))
                ]
                parts.append((node, tags[node], True))
                ordered_parts = sorted(parts, key=lambda item: item[0])
                rhs = tuple(symbol for _start, symbol, _is_head in ordered_parts)
                head_position = next(
                    index for index, item in enumerate(ordered_parts) if item[2]
                )
                for rule_lhs, rule_rhs, head_side in self._binarize(
                    lhs, rhs, head_position
                ):
                    self.counts[(rule_lhs, rule_rhs, head_side)] += 1
                    self.lhs_counts[rule_lhs] += 1
        built = []
        for (lhs, rhs, head_side), count in self.counts.items():
            built.append(Rule(
                "r-" + ident(lhs, rhs, head_side), lhs, rhs, count,
                count / self.lhs_counts[lhs], head_side,
            ))
        self.rules = tuple(sorted(
            built, key=lambda rule: (rule.lhs, rule.rhs, rule.head_side)
        ))
        binary, unary = defaultdict(list), defaultdict(list)
        for rule in self.rules:
            if len(rule.rhs) == 2: binary[rule.rhs].append(rule)
            elif len(rule.rhs) == 1: unary[rule.rhs[0]].append(rule)
        self.binary = {k:tuple(v) for k,v in binary.items()}
        self.unary = {k:tuple(v) for k,v in unary.items()}
        self.start_rules = tuple(
            Rule(
                "start-" + ident(START_SYMBOL, symbol),
                START_SYMBOL,
                (symbol,),
                count,
                count / self.start_total,
            )
            for symbol, count in sorted(self.start_counts.items())
        ) if self.start_total else ()
        self.start_by_symbol = {rule.rhs[0]: rule for rule in self.start_rules}
        # Exact root-conditioned grammar closure. A production is retained
        # only if its LHS is reachable from a learned START category and all
        # RHS symbols are independently productive from lexical POS leaves.
        # This removes grammar islands that can never occur in a complete
        # licensed derivation; it does not rank, cap, or sample alternatives.
        rules_by_lhs = defaultdict(list)
        productive = set(POS)
        for rule in self.rules:
            rules_by_lhs[rule.lhs].append(rule)
        changed = True
        while changed:
            changed = False
            for rule in self.rules:
                if all(symbol in productive for symbol in rule.rhs):
                    if rule.lhs not in productive:
                        productive.add(rule.lhs)
                        changed = True

        reachable = {
            symbol for symbol in self.start_by_symbol
            if symbol in productive
        }
        reachable_rule_ids = set()
        changed = True
        while changed:
            changed = False
            for lhs in tuple(reachable):
                for rule in rules_by_lhs.get(lhs, ()):
                    if not all(symbol in productive for symbol in rule.rhs):
                        continue
                    reachable_rule_ids.add(rule.rule_id)
                    for symbol in rule.rhs:
                        if symbol not in reachable:
                            reachable.add(symbol)
                            changed = True

        self.reachable_symbols = frozenset(reachable)
        self.reachable_rule_ids = frozenset(reachable_rule_ids)
        binary, unary = defaultdict(list), defaultdict(list)
        for rule in self.rules:
            if rule.rule_id not in self.reachable_rule_ids:
                continue
            if len(rule.rhs) == 2:
                binary[rule.rhs].append(rule)
            elif len(rule.rhs) == 1:
                unary[rule.rhs[0]].append(rule)
        self.binary = {
            key: tuple(sorted(values, key=lambda rule: rule.rule_id))
            for key, values in binary.items()
        }
        self.unary = {
            key: tuple(sorted(values, key=lambda rule: rule.rule_id))
            for key, values in unary.items()
        }
        binary_by_left = defaultdict(set)
        binary_by_right = defaultdict(set)
        for left_symbol, right_symbol in self.binary:
            binary_by_left[left_symbol].add(right_symbol)
            binary_by_right[right_symbol].add(left_symbol)
        self.binary_by_left = {
            symbol: tuple(sorted(right_symbols))
            for symbol, right_symbols in binary_by_left.items()
        }
        self.binary_by_right = {
            symbol: tuple(sorted(left_symbols))
            for symbol, left_symbols in binary_by_right.items()
        }
        self.fitted = bool(self.rules) and bool(self.start_rules) and bool(self.reachable_rule_ids)
        return self


    def pos_candidates(self, word: str, limit: int | None = None):
        """Return every learned POS candidate unless an explicit limit is supplied.

        Research is exhaustive by default: lexical ambiguity must not be
        truncated before the chart search begins. A measured deployment profile
        may pass an explicit limit after evaluating its accuracy/memory tradeoff.
        """
        counts = self.lexicon.get(word.casefold())
        if counts:
            total = sum(counts.values())
            ordered = sorted(counts.items(), key=lambda x:(-x[1],x[0]))
        else:
            total = sum(self.pos_counts.values()) or 1
            ordered = sorted(self.pos_counts.items(), key=lambda x:(-x[1],x[0]))
        if limit is not None:
            if limit < 1:
                raise ValueError("POS candidate limit must be positive")
            ordered = ordered[:limit]
        return tuple((tag, count / total) for tag, count in ordered)

    def parse_transfer(self, analysis) -> PackedForest:
        """Parse transfer tokens while retaining grammar-supported POS alternatives."""
        rows = []
        for token in analysis.tokens:
            candidates = dict(self.pos_candidates(token.surface))
            if token.upos != "X":
                prior = max(0.08, float(token.pos_confidence))
                candidates[token.upos] = max(candidates.get(token.upos, 0.0), prior)
            total = sum(candidates.values()) or 1.0
            rows.append(tuple(
                (tag, score / total)
                for tag, score in sorted(
                    candidates.items(), key=lambda item:(-item[1],item[0])
                )
            ))
        return self.parse([token.surface for token in analysis.tokens], pos_candidates=rows)

    def parse(self, tokens: Sequence[str], pos_candidates=None) -> PackedForest:
        if not self.fitted: raise RuntimeError("fit parser before parsing")
        words = tuple(tokens)
        if self.max_tokens is not None and len(words) > self.max_tokens:
            raise ValueError("sentence exceeds chart token limit")
        if pos_candidates is not None and len(pos_candidates) != len(words):
            raise ValueError("POS candidates must align with tokens")

        # Count every admitted node, including nodes later pruned from a cell:
        # a parent may still reference a pruned child. This bounds the entire
        # reachable packed forest, not merely the visible chart cells.
        chart = defaultdict(lambda: defaultdict(list))
        seen = defaultdict(set)
        created_item_count = 0
        next_id = 0
        top_k_pruned = False
        budget_exhausted = False

        def new_id(prefix):
            nonlocal next_id
            next_id += 1
            return f"{prefix}{next_id:x}"

        def add(item):
            nonlocal created_item_count, top_k_pruned, budget_exhausted
            cell_key = (item.start, item.end, item.symbol)
            cell = chart[(item.start, item.end)][item.symbol]
            signature = (
                item.rule_id, item.split, item.left_id, item.right_id, item.pos_tag
            )
            if signature in seen[cell_key]:
                return False
            if (self.max_chart_items is not None
                    and created_item_count >= self.max_chart_items):
                budget_exhausted = True
                return False
            if self.top_k is not None and len(cell) >= self.top_k:
                top_k_pruned = True
                if item.score <= cell[-1].score:
                    return False
                cell.pop()
            cell.append(item)
            seen[cell_key].add(signature)
            if self.top_k is not None:
                cell.sort(key=lambda x: (-x.score, x.alternative_id))
            created_item_count += 1
            return True

        def unary_close(start, end):
            # Worklist closure has no arbitrary depth limit. Prevent unary
            # cycles per derivation path: a same-span symbol may not recur in
            # its own unary ancestry. This retains arbitrarily deep acyclic
            # chains while guaranteeing termination for cyclic grammars.
            pending = deque(chart[(start, end)].keys())
            queued = set(pending)
            while pending and not budget_exhausted:
                child_sym = pending.popleft()
                queued.discard(child_sym)
                values = tuple(chart[(start, end)].get(child_sym, ()))
                for rule in self.unary.get(child_sym, ()):
                    for child in values:
                        ancestor = child
                        cyclic = False
                        while (ancestor is not None
                               and ancestor.start == start
                               and ancestor.end == end):
                            if ancestor.symbol == rule.lhs:
                                cyclic = True
                                break
                            ancestor = ancestor.left
                        if cyclic:
                            continue
                        item = Alternative(
                            new_id("a"), rule.lhs, start, end,
                            child.score + self.grammar_weight * math.log(max(rule.probability, 1e-12)),
                            rule.rule_id, left_id=child.alternative_id,
                            pos_tag=child.pos_tag,
                            left=child, head_index=child.head_index,
                        )
                        if add(item) and rule.lhs not in queued:
                            pending.append(rule.lhs)
                            queued.add(rule.lhs)
                        if budget_exhausted:
                            return

        for i, word in enumerate(words):
            candidates = (tuple(pos_candidates[i]) if pos_candidates is not None
                          else self.pos_candidates(word))
            for tag, prob in candidates:
                tag = upos(tag)
                if tag not in self.reachable_symbols:
                    continue
                if prob <= 0 or prob > 1: continue
                add(Alternative(new_id("l"), tag, i, i + 1,
                    self.lexical_weight * math.log(max(float(prob), 1e-12)),
                    "LEX", pos_tag=tag, head_index=i))
                if budget_exhausted:
                    break
            unary_close(i, i + 1)
            if budget_exhausted:
                break

        n = len(words)
        if not budget_exhausted:
            for width in range(2, n + 1):
                if budget_exhausted:
                    break
                for start in range(n - width + 1):
                    if budget_exhausted:
                        break
                    end = start + width
                    for split in range(start + 1, end):
                        if budget_exhausted:
                            break
                        left_cell = chart[(start, split)]
                        right_cell = chart[(split, end)]
                        if not left_cell or not right_cell:
                            continue
                        for left_symbol, left_alternatives in tuple(left_cell.items()):
                            if budget_exhausted:
                                break
                            # Probe only symbols actually present in the right
                            # chart cell; do not scan every grammar continuation.
                            for right_symbol in self.binary_by_left.get(left_symbol, ()):
                                right_alternatives = right_cell.get(right_symbol, ())
                                if not right_alternatives:
                                    continue
                                rules = self.binary.get((left_symbol, right_symbol), ())
                                if not rules:
                                    continue
                                for left in tuple(left_alternatives):
                                    for right in tuple(right_alternatives):
                                        for rule in rules:
                                            item = Alternative(
                                                new_id("a"), rule.lhs, start, end,
                                                left.score + right.score
                                                + self.grammar_weight * math.log(max(rule.probability, 1e-12)),
                                                rule.rule_id, split,
                                                left.alternative_id, right.alternative_id,
                                                left=left, right=right,
                                                pos_tag=(
                                                    right.pos_tag
                                                    if rule.head_side == "right"
                                                    else left.pos_tag
                                                ),
                                                head_index=(
                                                    right.head_index
                                                    if rule.head_side == "right"
                                                    else left.head_index
                                                ),
                                            )
                                            add(item)
                                            if budget_exhausted:
                                                break
                                        if budget_exhausted:
                                            break
                                    if budget_exhausted:
                                        break
                                if budget_exhausted:
                                    break
                    unary_close(start, end)

        # Complete parses require a learned START production. This prevents
        # arbitrary full-span phrase categories from competing as sentence roots.
        if n and not budget_exhausted:
            full_span = chart[(0, n)]
            for child_symbol, rule in self.start_by_symbol.items():
                for child in tuple(full_span.get(child_symbol, ())):
                    item = Alternative(
                        new_id("s"), START_SYMBOL, 0, n,
                        child.score + self.grammar_weight
                        * math.log(max(rule.probability, 1e-12)),
                        rule.rule_id, left_id=child.alternative_id,
                        pos_tag=child.pos_tag,
                        left=child, head_index=child.head_index,
                    )
                    add(item)
                    if budget_exhausted:
                        break
                if budget_exhausted:
                    break
        root_items = list(chart[(0, n)].get(START_SYMBOL, ()))
        root_items.sort(key=lambda item: (-item.score, item.alternative_id))
        retained_roots = (
            root_items if self.top_k is None else root_items[:self.top_k]
        )
        # Keep only derivations reachable from learned START roots. Without a
        # complete root, expose partial chart evidence for candidate generation.
        retained = []
        if root_items:
            stack = list(retained_roots)
            visited = set()
            while stack:
                item = stack.pop()
                if item.alternative_id in visited:
                    continue
                visited.add(item.alternative_id)
                retained.append(item)
                if item.left is not None:
                    stack.append(item.left)
                if item.right is not None:
                    stack.append(item.right)
        else:
            stack = [item for cell in chart.values()
                     for values in cell.values() for item in values]
            visited = set()
            while stack:
                item = stack.pop()
                if item.alternative_id in visited:
                    continue
                visited.add(item.alternative_id)
                retained.append(item)
                if item.left is not None:
                    stack.append(item.left)
                if item.right is not None:
                    stack.append(item.right)
        retained.sort(key=lambda a: (
            a.start, a.end, a.symbol, -a.score, a.alternative_id
        ))
        return PackedForest(
            self.schema, words, tuple(retained),
            tuple(item.alternative_id for item in retained_roots),
            bool(root_items), top_k_pruned or budget_exhausted,
            top_k_pruned, budget_exhausted,
        )


    def parse_viterbi(self, tokens: Sequence[str], pos_candidates=None) -> PackedForest:
        """Return exact best derivations per category/head-index/head-POS state.

        This is not a search budget or candidate truncation. With root POS
        likelihoods, a parent observes child span, symbol, lexical head index,
        head POS, and score. The best derivation for each such state is therefore
        sufficient to recover the exact best parse. All lexical POS candidates,
        grammar rules, spans, splits, root categories, and head states remain
        eligible.
        """
        if not self.fitted:
            raise RuntimeError("fit parser before parsing")
        words = tuple(tokens)
        if self.max_tokens is not None and len(words) > self.max_tokens:
            raise ValueError("sentence exceeds chart token limit")
        if pos_candidates is not None and len(pos_candidates) != len(words):
            raise ValueError("POS candidates must align with tokens")

        chart = defaultdict(lambda: defaultdict(dict))
        next_id = 0

        def new_id():
            nonlocal next_id
            next_id += 1
            return f"v{next_id:x}"

        def add_best(item):
            cell = chart[(item.start, item.end)][item.symbol]
            head_state = (item.head_index, item.pos_tag)
            current = cell.get(head_state)
            if current is not None and item.score <= current.score:
                return False
            cell[head_state] = item
            return True

        def add_derived(symbol, start, end, score, rule_id, head,
                        left=None, right=None, split=None):
            """Insert only a genuinely better state, avoiding losing-node allocations."""
            cell = chart[(start, end)][symbol]
            head_state = (head.head_index, head.pos_tag)
            current = cell.get(head_state)
            if current is not None and score <= current.score:
                return False
            item = Alternative(
                new_id(), symbol, start, end, score, rule_id, split,
                left_id=left.alternative_id if left is not None else None,
                right_id=right.alternative_id if right is not None else None,
                pos_tag=head.pos_tag, left=left, right=right,
                head_index=head.head_index,
            )
            cell[head_state] = item
            return True

        def unary_close(start, end):
            """Propagate only newly improved states through unary productions."""
            cell = chart[(start, end)]
            pending = deque(cell)
            queued = set(cell)
            while pending:
                child_symbol = pending.popleft()
                queued.discard(child_symbol)
                values = tuple(cell.get(child_symbol, {}).values())
                if not values:
                    continue
                for rule in self.unary.get(child_symbol, ()):
                    rule_score = self.grammar_weight * math.log(
                        max(rule.probability, 1e-12)
                    )
                    improved = False
                    for child in values:
                        improved = add_derived(
                            rule.lhs, start, end, child.score + rule_score,
                            rule.rule_id, head=child, left=child,
                        ) or improved
                    if improved and rule.lhs not in queued:
                        pending.append(rule.lhs)
                        queued.add(rule.lhs)

        for index, word in enumerate(words):
            candidates = (
                tuple(pos_candidates[index])
                if pos_candidates is not None
                else self.pos_candidates(word)
            )
            for tag, probability in candidates:
                tag = upos(tag)
                if tag not in self.reachable_symbols or probability <= 0 or probability > 1:
                    continue
                add_best(Alternative(
                    new_id(), tag, index, index + 1,
                    self.lexical_weight * math.log(max(float(probability), 1e-12)),
                    "LEX", pos_tag=tag, head_index=index,
                ))
            unary_close(index, index + 1)

        size = len(words)
        for width in range(2, size + 1):
            for start in range(size - width + 1):
                end = start + width
                for split in range(start + 1, end):
                    left_cell = chart[(start, split)]
                    right_cell = chart[(split, end)]
                    if not left_cell or not right_cell:
                        continue
                    left_cache = {}
                    right_cache = {}

                    def cached_states(cell, cache, symbol):
                        result = cache.get(symbol)
                        if result is None:
                            values = tuple(cell[symbol].values())
                            result = (
                                values,
                                max(values, key=lambda item: item.score),
                            )
                            cache[symbol] = result
                        return result

                    def combine_pair(left_symbol, right_symbol):
                        left_states = left_cell.get(left_symbol)
                        right_states = right_cell.get(right_symbol)
                        if not left_states or not right_states:
                            return
                        rules = self.binary.get((left_symbol, right_symbol), ())
                        if not rules:
                            return
                        left_values, best_left = cached_states(
                            left_cell, left_cache, left_symbol
                        )
                        right_values, best_right = cached_states(
                            right_cell, right_cache, right_symbol
                        )
                        for rule in rules:
                            grammar_score = self.grammar_weight * math.log(
                                max(rule.probability, 1e-12)
                            )
                            if rule.head_side == "right":
                                for right in right_values:
                                    add_derived(
                                        rule.lhs, start, end,
                                        best_left.score + right.score + grammar_score,
                                        rule.rule_id, head=right,
                                        left=best_left, right=right, split=split,
                                    )
                            else:
                                for left in left_values:
                                    add_derived(
                                        rule.lhs, start, end,
                                        left.score + best_right.score + grammar_score,
                                        rule.rule_id, head=left,
                                        left=left, right=best_right, split=split,
                                    )

                    # The grammar is sparse but has thousands of distinct
                    # relation-marked symbols. Traverse whichever index scans
                    # fewer edges; fall back to active-cell intersection when
                    # that is cheaper than either adjacency list.
                    left_scan_cost = sum(
                        len(self.binary_by_left.get(symbol, ()))
                        for symbol in left_cell
                    )
                    right_scan_cost = sum(
                        len(self.binary_by_right.get(symbol, ()))
                        for symbol in right_cell
                    )
                    active_pair_cost = len(left_cell) * len(right_cell)
                    if left_scan_cost <= right_scan_cost and left_scan_cost <= active_pair_cost:
                        for left_symbol in left_cell:
                            for right_symbol in self.binary_by_left.get(left_symbol, ()):
                                if right_symbol in right_cell:
                                    combine_pair(left_symbol, right_symbol)
                    elif right_scan_cost <= active_pair_cost:
                        for right_symbol in right_cell:
                            for left_symbol in self.binary_by_right.get(right_symbol, ()):
                                if left_symbol in left_cell:
                                    combine_pair(left_symbol, right_symbol)
                    else:
                        for left_symbol in left_cell:
                            for right_symbol in right_cell:
                                if (left_symbol, right_symbol) in self.binary:
                                    combine_pair(left_symbol, right_symbol)
                unary_close(start, end)

        root_items = []
        if size:
            full_span = chart[(0, size)]
            for child_symbol, rule in self.start_by_symbol.items():
                for child in tuple(full_span.get(child_symbol, {}).values()):
                    root_items.append(Alternative(
                        new_id(), START_SYMBOL, 0, size,
                        child.score + self.grammar_weight
                        * math.log(max(rule.probability, 1e-12)),
                        rule.rule_id, left_id=child.alternative_id,
                        pos_tag=child.pos_tag,
                        left=child, head_index=child.head_index,
                    ))
        root_items.sort(key=lambda item: (
            -item.score, item.left.symbol if item.left else "",
            item.head_index if item.head_index is not None else -1,
        ))

        retained = []
        stack = list(root_items) if root_items else [
            item for cell in chart.values()
            for states in cell.values() for item in states.values()
        ]
        visited = set()
        while stack:
            item = stack.pop()
            if item.alternative_id in visited:
                continue
            visited.add(item.alternative_id)
            retained.append(item)
            if item.left is not None:
                stack.append(item.left)
            if item.right is not None:
                stack.append(item.right)
        retained.sort(key=lambda item: (
            item.start, item.end, item.symbol, -item.score, item.alternative_id
        ))
        return PackedForest(
            self.schema, words, tuple(retained),
            tuple(item.alternative_id for item in root_items),
            bool(root_items), False, False, False,
        )

    def summary(self):
        return {
            "schema": self.schema,
            "training_documents": len(self.documents),
            "rules": len(self.rules),
            "lexical_forms": len(self.lexicon),
            "top_k": self.top_k,
            "max_tokens": self.max_tokens,
            "max_chart_items": self.max_chart_items,
            "research_search_unbounded": (
                self.top_k is None and self.max_chart_items is None
                and self.max_tokens is None
            ),
            "lexical_weight": self.lexical_weight,
            "grammar_weight": self.grammar_weight,
            "function_marked_grammatical_relations": True,
            "lexical_head_propagation": True,
            "root_productions_conditioned_on_head_pos": True,
            "root_pos_counts_by_root_subtype": {
                category_symbol: {
                    pos: count
                    for (symbol, pos), count in sorted(self.start_pos_counts.items())
                    if symbol == category_symbol
                }
                for category_symbol in sorted(self.start_counts)
            },
            "lexical_pos_candidates_unpruned_by_default": True,
            "start_symbol": START_SYMBOL,
            "start_rule_count": len(self.start_rules),
            "root_reachable_symbol_count": len(self.reachable_symbols),
            "root_reachable_rule_count": len(self.reachable_rule_ids),
            "root_unreachable_rule_count": len(self.rules) - len(self.reachable_rule_ids),
            "binary_left_index_symbols": len(self.binary_by_left),
            "root_reachable_lexical_pos": sorted(
                symbol for symbol in self.reachable_symbols if symbol in POS
            ),
            "start_rule_probabilities": {
                rule.rhs[0]: rule.probability for rule in self.start_rules
            },
            "single_root_training_sentences": self.start_total,
            "rootless_training_sentences": self.rootless_training_sentences,
            "multi_root_training_sentences": self.multi_root_training_sentences,
        }


def projected_gold_spans(sentence) -> frozenset[tuple[int,int,str]]:
    n = len(sentence.tokens)
    children = defaultdict(list)
    roots = set()
    for child,head in enumerate(sentence.heads):
        if head < 0 or head >= n: roots.add(child)
        else: children[head].append(child)
    memo = {}
    def visit(node,active=frozenset()):
        if node in memo: return memo[node]
        if node in active: return (node,)
        values={node}
        for child in children[node]: values.update(visit(child,active|{node}))
        memo[node]=tuple(sorted(values)); return memo[node]
    spans=set()
    for node in range(n):
        positions=visit(node)
        if not positions or positions[-1]-positions[0]+1 != len(positions): continue
        rel="root" if node in roots else sentence.dependency_relations[node]
        spans.add((
            positions[0], positions[-1] + 1,
            base_category(category(upos(sentence.pos[node]), rel, node in roots)),
        ))
    return frozenset(spans)


def evaluate_projected_spans(parser: GrammarChartParser, sentences: Iterable[object]) -> Evaluation:
    count=complete=gold_n=pred_n=match=oracle=truncated=topk_pruned=budget_exhausted=0
    best_missed, forest_missed, best_extra = Counter(), Counter(), Counter()
    for sentence in sentences:
        count+=1
        forest=parser.parse(sentence.tokens)
        complete+=int(forest.complete)
        truncated+=int(forest.truncated)
        topk_pruned+=int(forest.top_k_pruned)
        budget_exhausted+=int(forest.budget_exhausted)
        gold=projected_gold_spans(sentence)
        predicted=forest.best_spans()
        oracle_spans=forest.spans()
        gold_n+=len(gold); pred_n+=len(predicted)
        match+=len(gold & predicted); oracle+=len(gold & oracle_spans)
        for _start, _end, label in gold - predicted:
            best_missed[label] += 1
        for _start, _end, label in gold - oracle_spans:
            forest_missed[label] += 1
        for _start, _end, label in predicted - gold:
            best_extra[label] += 1
    precision=match/pred_n if pred_n else 0.0
    recall=match/gold_n if gold_n else 0.0
    f1=2*precision*recall/(precision+recall) if precision+recall else 0.0
    return Evaluation(
        count, complete, gold_n, pred_n, match, precision, recall, f1,
        oracle/gold_n if gold_n else 0.0, (), truncated,
        tuple(sorted(best_missed.items())),
        tuple(sorted(forest_missed.items())),
        tuple(sorted(best_extra.items())),
        topk_pruned,
        budget_exhausted,
    )
