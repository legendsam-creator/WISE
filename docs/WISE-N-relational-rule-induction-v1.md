# WISE-N Relational Rule Induction v1

## Purpose
A non-neural inductive-logic-programming baseline that learns conjunctions of
existential relational path and attribute predicates from labelled examples
over a WISE World graph.

## Method
1. Enumerate relation paths observed in the graph up to a declared depth.
2. Combine each path with observed node types and attributes.
3. Retain predicates that cover every positive training example.
4. Represent each predicate by the negative examples it excludes.
5. Search for a smallest conjunction whose combined exclusions cover all
   negative examples.

The result is an immutable conjunction evaluated against a World. No generated
source code is executed. Search has explicit path, feature and candidate caps.

## Limitations
This is a narrow ILP baseline, not open-ended concept learning or natural
language understanding. It learns only from the supplied graph vocabulary and
labels. It cannot invent unseen relations, infer causal mechanisms, express
negation-as-failure, recursive rules, disjunctions or probabilistic predicates.
A perfect fit to supplied labels is not evidence of generalization.

## Validation
Evaluate learned rules on held-out node IDs, graph perturbations, unseen
relation combinations and counterexamples. Compare against majority,
single-feature and exhaustive-conjunction baselines. Report coverage,
precision, recall, rule length, candidate count and search truncation.
