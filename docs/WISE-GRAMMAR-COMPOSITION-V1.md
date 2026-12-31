# WISE grammar-driven clause composition v1

**Status:** Research implementation on `research/grammar-chart-parser-v1`,
stacked in draft PR #20. This extends the existing WISE PCFG/CKY packed chart
parser. It does not replace WISE's parser with an external grammar, and it
does not claim unrestricted English comprehension.

## Architecture changes

### Function-marked packed grammar

`wise_n/grammar_chart_parser_v1.py` retains the base constituent category and
the dependent's grammatical function in the same nonterminal. Examples:

- `NP|nsubj`, `NP|obj`, `NP|iobj`;
- `S|ccomp`, `S|xcomp`, `S|csubj`;
- `S|advcl`, `S|acl:relcl`, `S|conj`, `S|parataxis`;
- `ADVP|advmod`, `PP|obl`.

The lexical head index now propagates through every binary and unary rule.
This allows the packed forest to expose the governor token and dependent
constituent without reconstructing them from word proximity. Start-symbol
categories remain distinct from phrase categories, and incomplete forests
remain partial evidence rather than being treated as complete parses.

The research parser remains exhaustive by default. No 2 GiB process cap or
chart-search cap is added to training or development evaluation. Explicit
inference bounds belong to a later measured deployment profile.

### Candidate composition

`wise_n/grammar_composition_v1.py` exposes:

- `build_grammar_attachment_forest(forest, analysis)`
- `compose_grammar_meaning(meaning, analysis, forest)`
- `parse_and_compose_grammar_meaning(parser, meaning, analysis)`

The one-call entry point runs the already-fitted WISE chart parser with the
supplied source-aligned transfer analysis and returns both the packed forest
and its composition result. The public classes and functions are exposed
lazily through `wise_n` so the older import paths do not eagerly load the
chart-parser research modules.

The attachment forest extracts function-marked parent/child hypotheses from
all retained chart alternatives. Every candidate keeps its supporting
alternative IDs, source token span, lexical governor/dependent indices and
search score. Scores are not calibrated probabilities.

The composer projects those hypotheses into the existing
`UtteranceMeaning.v1` graph as evidence-backed `hypothesized` semantic
relations. It leaves the lexical, event, role, scope and discourse layers
intact. It does not select a parse, promote grammatical functions into
semantic roles, or authorize execution.

Construction coverage:

| Construction | Current composition behavior |
|---|---|
| Embedded predicates | Candidate links for ccomp, xcomp and csubj |
| Control and raising | For xcomp without an overt child subject, retain matrix nsubj/obj/iobj candidates as possible controllers; control versus raising remains unresolved |
| Relative clauses | Link an acl:relcl antecedent mention to its clause predicate; propose a separate ref candidate for source-aligned relative expressions |
| Adverbial attachment | Compose advcl and modifier candidates; use overt markers as evidence; keep every marker reading and do not force ambiguous as/since/while |
| Coordination | Link conj/parataxis predicates; propose inherited argument candidates only when the conjunct has no same-function argument in the same packed parse path |

Control and shared-argument candidates are now constrained to a common
complete packed root. A subject candidate from one unrelated parse alternative
cannot be combined with an xcomp or conjunct from another path. Partial forests
still expose local attachments but do not create cross-node controller or
shared-argument claims without a complete common path.

Relative/coreference candidates remain distinct from identity resolution.
No candidate relation automatically merges entities or selects antecedents.

## Independent external evaluation

The new evaluator is
`benchmarks/evaluate_grammar_composition_pud_v1.py`. It uses the pinned
Universal Dependencies English-PUD test release:

- Commit: `a697bab43d4111073356de0df5802488bca3de7e`
- File: `en_pud-ud-test.conllu`
- Git blob SHA-1: `828f827759e7a9f89a8c42bfe79402dd65db71c3`
- License: CC BY-SA 3.0
- Corpus inventory at the pinned release: 1,000 sentences, 397 documents and
  21,180 surface-token rows.

The grammar is fitted only on MASC-CONLL training documents. No PUD sentence
or document is used for grammar induction, model selection or tuning. The
workflow verifies the pinned PUD file by its Git blob hash and uploads only
aggregate metrics; it does not upload PUD text or token rows.

### What the PUD annotations can validate

The main external score compares predicted function-marked attachments with
PUD's manually corrected basic DEPREL edges. It reports overall and per-family
precision, recall and F1 for embedded predicates, relative clauses,
adverbials and coordination, alongside complete-parse coverage and
truncation status.

Control and raising require a more careful annotation boundary:

- Human basic xcomp, nsubj, obj and iobj annotations define a permissible set
  of matrix controller alternatives when an xcomp has no overt child subject.
  The evaluator measures candidate-set coverage, not exact controller
  selection or subject-control-versus-raising accuracy.
- Coordination shared-argument alternatives are projected from manually
  annotated basic conj and argument relations. This is a candidate-coverage
  diagnostic, not a manually adjudicated enhanced graph.
- Relative ref candidates are projected only when a manually annotated
  acl:relcl edge and one relative-form argument token identify a unique
  antecedent candidate.

PUD's README notes that enhanced DEPS arcs were automatically added and not
manually checked. Therefore enhanced `nsubj:xsubj` and `ref` counts are
reported only as exploratory diagnostics and are **not** treated as human
ground truth.

This is an independent test for basic syntactic composition, not a complete
test of natural-language understanding. PUD is a parallel corpus with
Wikipedia-derived sentences; it does not cover the full range of English
registers, dialects, idioms, discourse and pragmatics.

## Verification and deployment boundary

The focused tests cover function-marked chart categories, head propagation,
embedded complements, multiple control alternatives, relative-reference
candidates, adverbial markers, coordination inheritance, parse-path
consistency, PUD loading, and the manual-annotation projection helpers.

Training, grammar induction, corpus ingestion and evaluation are not limited
to 2 GiB. The 2 GiB requirement applies only to the finished on-device WISE
inference runtime. No complete-application Windows memory acceptance test is
claimed by this work.

## Remaining research gates

1. Use MASC validation—not the reserved PUD external test—to refine grammar
   rules or ranking. Do not adjust rules based on the PUD test errors.
2. Acquire or commission a genuinely human-reviewed, independent enhanced
   annotation set for exact control/raising links and shared-argument edges.
   The current PUD enhanced layer is not suitable as gold for those decisions.
3. Add further coverage for complement selection, control/raising lexical
   classes, reduced relatives, nested relative clauses, non-finite adverbials,
   coordination with argument ellipsis, and discontinuous dependencies.
4. Evaluate false commitments and ambiguity retention separately from
   candidate coverage. A larger candidate set is not automatically a better
   interpretation.
5. Freeze the grammar representation and benchmark before building the final
   bounded 2 GiB runtime profile.
