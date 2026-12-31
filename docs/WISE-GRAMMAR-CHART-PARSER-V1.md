# WISE grammar chart parser v1

**Status:** grammar-chart research branch, stacked on
`research/compositional-parser-v1`; draft and unmerged. The branch is not
merged into `development`.

## Root and constituent category model

The parser now distinguishes sentence roots from ordinary constituents.

- Grammar induction learns sentence-level productions such as
  `START -> S|ROOT_VERB`, `START -> S|ROOT_AUX`, and
  `START -> FRAG_NP|ROOT_NOUN` from single-root training documents. Each
  start-production probability is its training frequency divided by the
  number of eligible single-root training sentences.
- A full-span chart item is a complete parse only when it is licensed by one
  of these learned start productions. A full-span NP, VP, or other phrase does
  not become a sentence merely because it covers all tokens.
- Verbal and auxiliary dependency roots map to coarse clause category `S`,
  but grammar induction separates their root productions as `S|ROOT_VERB`
  and `S|ROOT_AUX`. Non-verbal roots likewise retain their coarse fragment
  class and head POS, for example `FRAG_NP|ROOT_NOUN` and
  `FRAG_NP|ROOT_PROPN`. Evaluation strips this root-only subtype when
  reporting coarse phrase/root-category accuracy. This keeps the full root
  production distribution conditioned on lexical head POS instead of merely
  applying a post-hoc POS likelihood to a pooled grammar.
- Constituent types are head-driven and explicit: NP, VP, ADJP, ADVP, PP, DP,
  NUMP, CONJP, CP, PARTP, INTJP, PUNCTP, and XP. Clausal dependency relations
  such as ccomp, xcomp, csubj, advcl, acl, and parataxis project to S.
- Grammatical function remains represented on dependent symbols (for example
  `NP|nsubj`, `NP|obj`, `PP|obl`, and `S|xcomp`). The base constituent
  category and its dependency function therefore remain distinguishable.
- Training sentences with no root or multiple dependency roots are counted
  separately and do not contribute a fabricated single-root start rule.

The start-symbol prior is added to the inside score when a full-span child is
wrapped in `START`. Root alternatives are consequently ranked under an
explicit sentence-level model rather than by comparing unrelated phrase
categories with no root prior.

## Grammar and chart

- A probabilistic context-free grammar is induced only from training documents
  in MASC-CONLL dependency trees.
- Dependency subtrees are converted into contiguous phrase-span projections.
  Non-projective/discontinuous subtrees are excluded rather than coerced into
  false contiguous constituents.
- Variable-length productions are binarized with lexical-head direction
  propagated through the binary chart.
- Lexical POS alternatives are exhaustive by default: every POS class
  observed for a known word is retained, and unseen forms receive the full
  corpus POS inventory as prior-weighted candidates. No implicit four/six-tag
  truncation is applied; an explicit limit is reserved for deployment profiling.
- Structural signatures deduplicate alternatives using a per-cell set instead
  of rescanning cell contents.
- The research parser defaults to exhaustive chart search: no per-cell top-K
  cap, global packed-node cap, or sentence-length cap is applied unless a
  caller explicitly supplies one. Optional bounds remain available for later
  deployment profiling.
- Grammar induction computes an exact root-reachability closure from learned
  `START` categories. Only productive productions reachable in a complete
  licensed derivation are expanded; lexical POS leaves and all derivations
  inside that closure remain exhaustive. This removes disconnected grammar
  islands without a top-K, packed-node, token, or search budget.
- Complete forests expose derivations reachable from learned `START` roots.
  When no complete root exists, partial chart evidence remains available for
  candidate generation from root-reachable grammar categories. Partial
  candidate coverage is not complete-parse accuracy.
- The CI research workflow does not impose an operating-system memory limit.
  The 2 GiB constraint is a final-product deployment requirement and will be
  enforced only in a separate runtime profiling/release gate after model
  quality and representation are stabilized.

## Evaluation contract

`benchmarks/diagnose_grammar_chart_ranking_v1.py` induces the grammar only
from training documents and diagnoses held-out validation documents. It
separates complete-parse ranking gaps from partial-chart candidate coverage,
reports missed/extra span labels, winning root categories, start-rule priors,
and root score margins. The reserved test split is not parsed or scored.

`benchmarks/evaluate_grammar_chart_parser_v1.py` reports complete-parse
coverage, best-derivation span precision/recall/F1, packed-forest candidate
span recall, truncation rates, and missed/extra phrase-label categories. It
rejects train/evaluation document overlap.

**Important annotation boundary:** MASC-CONLL provides human-annotated
dependency trees and PropBank/NomBank argument spans, not independent
constituency trees. The phrase-span target is a deterministic projection of
held-out human dependency annotations, not a separately annotated
constituency benchmark. It measures recovery of dependency-supported phrase
groupings; it does not prove complete constituency understanding.

The MASC-CONLL source does not contain coreference chains. The coreference
candidate generator is therefore unit-tested only, not human-validated. A
document-level corpus with explicit antecedent annotations is required before
claiming coreference accuracy.

## Current limitations

- The START prior is estimated over observed root-category/head-POS subtypes.
  Root productions are induced separately for each head-POS subtype. The
  lexicalized START probability is further conditioned on the root-head word,
  with its Dirichlet backoff strength calibrated by leave-one-training-document-
  out likelihood. Unseen root-head words revert to the global root-subtype
  prior. Validation and test documents do not contribute to this calibration.
  This remains incomplete for clause mood, coordination, discourse function,
  and ellipsis.
- Head-driven phrase categories and grammatical-function features are induced
  from the coarse UPOS and dependency labels available in MASC. They inherit
  the source annotation's limitations and do not constitute a complete
  hand-authored English grammar.
- POS candidate priors for unseen forms are corpus-derived.
- Predicate/argument attachment, scope, coordination, and coreference require
  their own source-aligned gold and metrics.
- The deployment profile has deliberately not been optimized yet. Once the
  representation and ranking model are stable, benchmark peak memory and
  latency under a 2 GiB device budget, then select explicit inference bounds
  without weakening abstention or high-recall candidate generation.

## Next gates

1. Inspect the full-resource validation results for the learned root and typed
   category model, including the distribution of valid and invalid roots.
2. Use validation errors to improve root-conditioned grammar/category
   learning and relation-sensitive ranking.
3. Preserve an unbounded research configuration while measuring memory,
   runtime, alternative counts, and coverage.
4. Acquire a licensed, human-annotated document-level coreference corpus and
   add quote/speaker-aware evaluation.
5. Freeze grammar/model selection before running the independent test split.
6. Only then build and measure a separate production inference profile against
   the 2 GiB device target.
