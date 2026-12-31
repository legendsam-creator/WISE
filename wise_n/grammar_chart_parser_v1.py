"""PCFG chart parser with bounded packed alternatives.

Grammar induction uses training-only MASC dependency trees. Constituents are
contiguous dependency-subtree projections, not independent constituency gold.
"""
from __future__ import annotations
import hashlib
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Iterable, Sequence

POS = frozenset("NOUN PROPN PRON VERB AUX ADJ ADV ADP DET CCONJ SCONJ NUM PART INTJ PUNCT X".split())
CLAUSAL = frozenset({"ccomp", "xcomp", "csubj", "advcl", "acl"})
ROOTS = ("S", "FRAG", "NP", "VP", "ADJP", "ADVP")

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

def category(tag: str, relation: str, root: bool) -> str:
    rel = relation.split(":", 1)[0].casefold()
    if root: return "S" if tag in {"VERB", "AUX"} else "FRAG"
    if rel in CLAUSAL or relation.casefold() == "parataxis": return "S"
    return {"NOUN":"NP","PROPN":"NP","PRON":"NP","VERB":"VP","AUX":"VP",
            "ADJ":"ADJP","ADV":"ADVP","ADP":"PP"}.get(tag, "FRAG")

def ident(*parts: object) -> str:
    return hashlib.sha256(repr(parts).encode("utf-8")).hexdigest()[:20]

@dataclass(frozen=True)
class Rule:
    rule_id: str
    lhs: str
    rhs: tuple[str, ...]
    count: int
    probability: float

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
    pos_tag: str | None = None

@dataclass(frozen=True)
class PackedForest:
    schema: str
    tokens: tuple[str, ...]
    alternatives: tuple[Alternative, ...]
    roots: tuple[str, ...]
    complete: bool
    truncated: bool

    def spans(self) -> frozenset[tuple[int, int, str]]:
        """Union of phrase spans across every retained derivation."""
        return frozenset((a.start, a.end, a.symbol) for a in self.alternatives
                         if a.symbol not in POS and not a.symbol.startswith("@"))

    def best_spans(self) -> frozenset[tuple[int, int, str]]:
        """Phrase spans in the highest-scoring complete derivation."""
        by_id = {item.alternative_id: item for item in self.alternatives}
        if not self.roots:
            return frozenset()
        spans = set()
        visited = set()
        def visit(identifier):
            if identifier in visited:
                return
            visited.add(identifier)
            item = by_id.get(identifier)
            if item is None:
                return
            if item.symbol not in POS and not item.symbol.startswith("@"):
                spans.add((item.start, item.end, item.symbol))
            if item.left_id:
                visit(item.left_id)
            if item.right_id:
                visit(item.right_id)
        visit(self.roots[0])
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
    argument_candidate_coverage: dict

class GrammarChartParser:
    schema = "WISE.GrammarChartParser.v1"

    def __init__(self, top_k: int = 8, max_tokens: int = 120):
        if not 1 <= top_k <= 64 or max_tokens < 1:
            raise ValueError("invalid chart bounds")
        self.top_k, self.max_tokens = top_k, max_tokens
        self.counts = Counter()
        self.lhs_counts = Counter()
        self.lexicon = defaultdict(Counter)
        self.pos_counts = Counter()
        self.documents = set()
        self.rules = ()
        self.binary = {}
        self.binary_by_left = {}
        self.unary = {}
        self.fitted = False

    @staticmethod
    def _binarize(lhs: str, rhs: tuple[str, ...]):
        if len(rhs) <= 2: return ((lhs, rhs),)
        result, current = [], rhs[0]
        for i in range(1, len(rhs)-1):
            suffix = rhs[i:]
            intermediate = "@" + lhs + ":" + ident(*suffix)
            result.append((intermediate, (current, suffix[0])))
            current = intermediate
        result.append((lhs, (current, rhs[-1])))
        return tuple(result)

    def fit(self, sentences: Sequence[object], allowed_split: str = "train"):
        if not sentences: raise ValueError("training sentences required")
        for sentence in sentences:
            if getattr(sentence, "split", allowed_split) != allowed_split:
                raise ValueError("non-training document passed to grammar induction")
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
                if not positions or positions[-1]-positions[0]+1 != len(positions): continue
                rel = "root" if node in roots else sentence.dependency_relations[node]
                lhs = category(tags[node], rel, node in roots)
                parts = [(visit(ch)[0], category(tags[ch], sentence.dependency_relations[ch], False))
                         for ch in children[node]
                         if visit(ch)[-1]-visit(ch)[0]+1 == len(visit(ch))]
                parts.append((node, tags[node]))
                rhs = tuple(sym for _, sym in sorted(parts))
                for rule_lhs, rule_rhs in self._binarize(lhs, rhs):
                    self.counts[(rule_lhs, rule_rhs)] += 1
                    self.lhs_counts[rule_lhs] += 1
        built = []
        for (lhs, rhs), count in self.counts.items():
            built.append(Rule("r-"+ident(lhs, rhs), lhs, rhs, count, count/self.lhs_counts[lhs]))
        self.rules = tuple(sorted(built, key=lambda r:(r.lhs,r.rhs)))
        binary, unary = defaultdict(list), defaultdict(list)
        for rule in self.rules:
            if len(rule.rhs) == 2: binary[rule.rhs].append(rule)
            elif len(rule.rhs) == 1: unary[rule.rhs[0]].append(rule)
        self.binary = {k:tuple(v) for k,v in binary.items()}
        by_left = defaultdict(list)
        for (left_symbol, right_symbol), values in self.binary.items():
            by_left[left_symbol].append((right_symbol, values))
        self.binary_by_left = {
            key: tuple(sorted(values, key=lambda item:item[0]))
            for key, values in by_left.items()
        }
        self.unary = {k:tuple(v) for k,v in unary.items()}
        self.fitted = bool(self.rules)
        return self

    def pos_candidates(self, word: str, limit: int = 4):
        counts = self.lexicon.get(word.casefold())
        if counts:
            total = sum(counts.values())
            return tuple((tag, count/total) for tag,count in
                         sorted(counts.items(), key=lambda x:(-x[1],x[0]))[:limit])
        total = sum(self.pos_counts.values()) or 1
        return tuple((tag,count/total) for tag,count in
                     sorted(self.pos_counts.items(), key=lambda x:(-x[1],x[0]))[:limit])

    def parse_transfer(self, analysis) -> PackedForest:
        """Parse transfer tokens while retaining grammar-supported POS alternatives."""
        rows = []
        for token in analysis.tokens:
            candidates = dict(self.pos_candidates(token.surface))
            if token.upos != "X":
                prior = max(0.08, float(token.pos_confidence))
                candidates[token.upos] = max(candidates.get(token.upos, 0.0), prior)
            total = sum(candidates.values()) or 1.0
            rows.append(tuple((tag, score / total) for tag, score in
                              sorted(candidates.items(), key=lambda item:(-item[1],item[0]))[:6]))
        return self.parse([token.surface for token in analysis.tokens], pos_candidates=rows)

    def parse(self, tokens: Sequence[str], pos_candidates=None) -> PackedForest:
        if not self.fitted: raise RuntimeError("fit parser before parsing")
        words = tuple(tokens)
        if len(words) > self.max_tokens: raise ValueError("sentence exceeds chart token limit")
        if pos_candidates is not None and len(pos_candidates) != len(words):
            raise ValueError("POS candidates must align with tokens")
        chart = defaultdict(lambda: defaultdict(list))
        kept = {}
        truncated = False
        def add(item):
            nonlocal truncated
            cell = chart[(item.start,item.end)][item.symbol]
            if any(x.alternative_id == item.alternative_id for x in cell): return False
            cell.append(item)
            cell.sort(key=lambda x:(-x.score,x.alternative_id))
            if len(cell) > self.top_k:
                del cell[self.top_k:]
                truncated = True
            if item in cell:
                kept[item.alternative_id] = item
                return True
            return False
        def unary_close(start,end):
            changed, rounds = True, 0
            while changed and rounds < 32:
                changed, rounds = False, rounds+1
                snapshot = [(sym,tuple(vals)) for sym,vals in chart[(start,end)].items()]
                for child_sym, vals in snapshot:
                    for rule in self.unary.get(child_sym,()):
                        for child in vals:
                            item = Alternative("a-"+ident(rule.rule_id,start,end,child.alternative_id),
                                rule.lhs,start,end,child.score+math.log(max(rule.probability,1e-12)),
                                rule.rule_id,left_id=child.alternative_id)
                            changed = add(item) or changed
        for i, word in enumerate(words):
            candidates = tuple(pos_candidates[i]) if pos_candidates is not None else self.pos_candidates(word)
            for tag, prob in candidates:
                tag = upos(tag)
                if prob <= 0 or prob > 1: continue
                add(Alternative("l-"+ident(i,word,tag),tag,i,i+1,
                    math.log(max(float(prob),1e-12)),"LEX",pos_tag=tag))
            unary_close(i,i+1)
        n = len(words)
        for width in range(2,n+1):
            for start in range(n-width+1):
                end = start+width
                for split in range(start+1,end):
                    left_cell = chart[(start,split)]
                    right_cell = chart[(split,end)]
                    if not left_cell or not right_cell:
                        continue
                    for left_symbol, left_alternatives in left_cell.items():
                        for right_symbol, right_alternatives in right_cell.items():
                            rules = self.binary.get((left_symbol, right_symbol), ())
                            if not rules:
                                continue
                            for left in tuple(left_alternatives):
                                for right in tuple(right_alternatives):
                                    for rule in rules:
                                        item = Alternative("a-"+ident(rule.rule_id,start,end,split,
                                            left.alternative_id,right.alternative_id),rule.lhs,start,end,
                                            left.score+right.score+math.log(max(rule.probability,1e-12)),
                                            rule.rule_id,split,left.alternative_id,right.alternative_id)
                                        add(item)
                unary_close(start,end)
        roots = [a.alternative_id for sym in ROOTS for a in chart[(0,n)].get(sym,())]
        roots.sort(key=lambda x:(-kept[x].score,x))
        roots = roots[:self.top_k]
        if roots:
            reachable = set()
            def collect(identifier):
                if identifier in reachable:
                    return
                item = kept.get(identifier)
                if item is None:
                    return
                reachable.add(identifier)
                if item.left_id:
                    collect(item.left_id)
                if item.right_id:
                    collect(item.right_id)
            for root_id in roots:
                collect(root_id)
            forest_items = [kept[identifier] for identifier in reachable]
        else:
            # Keep partial chart constituents visible when no full-sentence
            # derivation exists; complete-parse oracle metrics remain zero.
            forest_items = list(kept.values())
        return PackedForest(self.schema,words,tuple(sorted(forest_items,
            key=lambda a:(a.start,a.end,a.symbol,-a.score,a.alternative_id))),
            tuple(roots),bool(roots),truncated)

    def summary(self):
        return {"schema":self.schema,"training_documents":len(self.documents),
                "rules":len(self.rules),"lexical_forms":len(self.lexicon),"top_k":self.top_k}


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
        spans.add((positions[0],positions[-1]+1,category(upos(sentence.pos[node]),rel,node in roots)))
    return frozenset(spans)


def evaluate_projected_spans(parser: GrammarChartParser, sentences: Iterable[object]) -> Evaluation:
    count=complete=gold_n=pred_n=match=oracle=0
    arg_gold=arg_best=arg_forest=0
    arg_by_relation=Counter()
    arg_best_by_relation=Counter()
    arg_forest_by_relation=Counter()
    for sentence in sentences:
        count+=1
        forest=parser.parse(sentence.tokens)
        complete+=int(forest.complete)
        gold=projected_gold_spans(sentence)
        predicted=forest.best_spans()
        oracle_spans=forest.spans()
        gold_n+=len(gold); pred_n+=len(predicted)
        match+=len(gold & predicted); oracle+=len(gold & oracle_spans)

        forest_phrases={(start,end) for start,end,label in oracle_spans
                        if label in {"NP","PP","ADJP","ADVP"}}
        best_phrases={(start,end) for start,end,label in predicted
                      if label in {"NP","PP","ADJP","ADVP"}}
        forest_clauses=sorted(
            ((start,end) for start,end,label in oracle_spans if label=="S"),
            key=lambda span:(span[1]-span[0],span[0]),
        )
        best_clauses=sorted(
            ((start,end) for start,end,label in predicted if label=="S"),
            key=lambda span:(span[1]-span[0],span[0]),
        )
        for predicate in getattr(sentence,"predicates",()):
            index=predicate.token_index
            forest_clause=next((span for span in forest_clauses
                                if span[0] <= index < span[1]),None)
            best_clause=next((span for span in best_clauses
                              if span[0] <= index < span[1]),None)
            for argument in predicate.arguments:
                arg_gold+=1
                relation=argument.grammatical_relation or "unknown"
                arg_by_relation[relation]+=1
                span=(argument.start_token,argument.end_token+1)
                best_hit=(best_clause is not None and span in best_phrases
                          and best_clause[0] <= span[0] and span[1] <= best_clause[1])
                forest_hit=(forest_clause is not None and span in forest_phrases
                            and forest_clause[0] <= span[0] and span[1] <= forest_clause[1])
                arg_best+=int(best_hit); arg_forest+=int(forest_hit)
                arg_best_by_relation[relation]+=int(best_hit)
                arg_forest_by_relation[relation]+=int(forest_hit)
    precision=match/pred_n if pred_n else 0.0
    recall=match/gold_n if gold_n else 0.0
    f1=2*precision*recall/(precision+recall) if precision+recall else 0.0
    coverage={
        "gold_argument_spans":arg_gold,
        "best_parse_predicate_conditioned_span_hits":arg_best,
        "packed_forest_predicate_conditioned_span_hits":arg_forest,
        "best_parse_argument_candidate_recall":arg_best/arg_gold if arg_gold else 0.0,
        "packed_forest_argument_candidate_recall":arg_forest/arg_gold if arg_gold else 0.0,
        "by_grammatical_relation":{
            relation:{
                "gold":number,
                "best_parse_hits":arg_best_by_relation[relation],
                "packed_forest_hits":arg_forest_by_relation[relation],
                "best_parse_recall":arg_best_by_relation[relation]/number if number else 0.0,
                "packed_forest_recall":arg_forest_by_relation[relation]/number if number else 0.0,
            } for relation,number in sorted(arg_by_relation.items())
        },
        "note":(
            "A hit requires an exact gold argument span to occur as a chart phrase "
            "inside the smallest chart clause containing its gold predicate. "
            "This is candidate coverage, not semantic-role accuracy."
        ),
    }
    return Evaluation(count,complete,gold_n,pred_n,match,precision,recall,f1,
                      oracle/gold_n if gold_n else 0.0,(),coverage)
