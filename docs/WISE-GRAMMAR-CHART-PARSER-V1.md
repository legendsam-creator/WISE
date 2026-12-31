# WISE grammar chart parser v1

**Status:** initial PCFG chart-parser research gate; validation-only tuning until freeze. This branch is stacked on
`research/compositional-parser-v1`; it is not merged into development.

## What is implemented

- A probabilistic context-free grammar is induced from training-only MASC-CONLL
  dependency trees.
- Dependency subtrees are converted into contiguous phrase-span projections.
  Non-projective/discontinuous subtrees are excluded rather than coerced into
  false contiguous constituents.
- Variable-length productions are binarized and parsed with a CKY chart.
- Lexical POS alternatives are retained; unseen forms receive bounded
  corpus-prior POS alternatives instead of a forced single tag.
- Each chart cell retains up to K alternatives per nonterminal, and a global
  `max_chart_items` budget (default 250,000) caps every admitted packed node,
  including nodes later evicted from a cell but still referenced by a parent.
  Structural duplicate checks avoid repeated recursive-repr hashing; parse-local
  compact IDs replace SHA-256 construction for every alternative. Direct child
  references preserve derivations after cell pruning. Complete forests expose
  only nodes reachable from retained roots; when no complete root exists,
  partial chart evidence remains available for high-recall candidate generation.
  The truncation flag reports either per-cell pruning or global-budget exhaustion.
- Transfer-analysis POS hypotheses can be combined with grammar lexical
  alternatives through `parse_transfer`.
- A separate coreference candidate generator uses chart-derived NP spans and
  quotation boundaries to produce broad antecedent lists. It does not select
  a link; its scores are ranking heuristics, not calibrated probabilities.

## Evaluation contract

`benchmarks/evaluate_grammar_chart_parser_v1.py` loads the official
MASC-CONLL archive, induces grammar only from train documents, and evaluates
on the held-out validation documents by default. The reserved test split is
not parsed by the chart parser or used for tuning. It reports complete-parse
coverage, best-derivation span precision/recall/F1, packed-forest oracle span
recall, truncation rate, and missed/extra phrase-label categories. It rejects
train/evaluation document overlap. Reports contain aggregate diagnostics only.

`benchmarks/tune_grammar_chart_parser_v1.py` compares a fixed, documented grid
of per-sentence packed-node budgets, beam sizes, and lexical/grammar score
weights on a deterministic sample stratified across validation documents. It
then evaluates the selected configuration over the full validation split.
Selection prioritizes best-parse F1, then packed-forest recall, then fewer
truncated sentences, then the smaller budget. This is development tuning, not
an independent final result; the test split remains reserved.

**Important annotation boundary:** MASC-CONLL provides human-annotated
dependency trees and PropBank/NomBank argument spans, not independent
constituency trees. The phrase-span target is therefore a deterministic
projection of held-out human dependency annotations, not a separately
annotated constituency benchmark. It measures whether the chart grammar
recovers dependency-supported phrase groupings; it does not prove complete
constituency understanding.

The MASC-CONLL source does not contain coreference chains. The initial
coreference candidate generator is therefore unit-tested only, not
human-validated. It cannot be tuned against MASC or presented as measured
coreference accuracy. A document-level corpus with explicit antecedent
annotations must be acquired, split by document, and evaluated independently.

## Current limitations

- The grammar is an induced PCFG over coarse phrase categories, not a complete
  hand-authored English grammar or a lexicalized CCG/HPSG grammar.
- POS candidate priors are corpus-derived; unseen-word ambiguity remains broad.
- Dependency-projected phrase labels are coarse and inherit dependency
  annotation limitations.
- The parser currently scores phrase-span recovery. Predicate/argument
  attachment and coreference need their own metrics and source-aligned gold.
- Per-cell top-K pruning and the global packed-node budget are explicit. Oracle
  coverage, top-K pruning rate, and global-budget exhaustion rate are reported
  separately alongside best-parse metrics. Expected per-cell pruning is not
  conflated with hitting the hard global node cap. Lexical and
  grammar log-probability contributions have separately tunable weights; these
  weights are selected only on validation data.
- No test-set errors may be used to update grammar rules or thresholds. Rule
  changes must be justified using training/development documents, followed by
  one independent test evaluation.

## Next gates

1. Run the validation-only budget/ranking sweep and inspect missed/extra span
   categories and truncation by configuration.
2. Use validation-only errors to improve grammar induction and attachment
   hypotheses; preserve high-recall alternatives and abstention.
3. Acquire a licensed, human-annotated document-level coreference corpus
   (for example, GUM) and add quotation/speaker-aware evaluation before
   promoting coreference heuristics.
4. Add predicate-specific dependency attachment evaluation against held-out
   MASC gold separately from phrase-span evaluation.
5. Freeze the grammar, run the independent MASC test split exactly once, and
   profile inference memory/runtime on long paragraphs.
