# WISE compositional clause reasoning v1

**Status:** first implementation gate; research branch only. The dedicated CI
workflow validates focused tests and full regression on this branch. This is
not a complete English parser and does not establish unrestricted understanding.

## Scope

`wise_n/clause_composition_v1.py` consumes the existing
`LinguisticTransferAnalysis` and `UtteranceMeaning` objects. It composes
explicit predicate dependencies into typed relations and adds local scope
operators when a negator or modal is attached by an explicit dependency.

Implemented relation families:

- `ccomp`: complement clause;
- `xcomp`: open complement;
- `csubj`: subject clause;
- `advcl`: adverbial subordination, with a conservative marker mapping for
  causal, conditional, concessive and temporal markers; ambiguous `while`,
  `since` and `as` readings retain a neutral ambiguous-subordination type;
- `acl:relcl`: relative clause linked to the explicit antecedent mention;
- `conj`: coordination;
- `parataxis`: paratactic clause relation.

Implemented scope:

- negation from an explicit `neg` or UD-style `advmod` dependency for
  `not`, `n't` or `never`;
- modality from explicit `aux` / `aux:pass` attachment for modal auxiliaries;
- event polarity is marked negative only for one unambiguous negation operator;
- event modality is normalized only for one unambiguous modal whose class is
  supported. The original modal token remains in the scope operator.

## Evidence and uncertainty contract

- A clause relation is never inferred from token proximity alone.
- Predicate-to-predicate composition requires an explicit dependency whose
  head and child resolve to predicate anchors.
- A relative clause can attach to a source-aligned antecedent mention only
  when the dependency explicitly links that mention to the relative predicate.
- Negation and modality require explicit dependency attachment. A modal may
  be resolved through one explicit auxiliary-to-predicate edge.
- Every new relation and operator has evidence with source, confidence and
  source span.
- Repeated application is deterministic and idempotent.
- Conflicting or multiple negation/modal evidence is not collapsed into a
  confident event property.
- Existing event participants, unresolved semantic roles, predicate senses,
  alternatives and non-executable status are preserved.

## Validation

`tests/test_clause_composition_v1.py` covers complement clauses, causal and
conditional subordination, relative-clause attachment, negation, modality,
ambiguous subordinators, competing attachment alternatives, rejection of
adjacency-only links, source-text mismatch and idempotence. `tests/test_clause_dependency_hypotheses_v1.py`
covers transfer-generated complement, adverbial, subject, relative, infinitive,
coordination and parataxis hypotheses, including conservative abstention.
The integrated adapter and quality-metric tests verify that clause composition
does not contaminate nominal argument-attachment scores.
Workflow Run #45 (`52949582528`, commit
`7bf046d2118a038eb884430c6a8c2ea40c099631`) passed 37 focused clause,
dependency, adapter and metric tests, followed by the full WISE regression
suite: 349 passed. Both stages ran under a 2 GiB virtual-memory limit.
The workflow
`.github/workflows/wise-compositional-clause-reasoning-v1.yml` now runs
those focused suites and the complete regression suite on the research branch.

## What this does not solve

The upstream transfer analyzer remains a bounded learned/heuristic dependency
hypothesis generator, not a full grammar-driven parser. Marker rules do not
resolve all attachment ambiguity: for example, object relatives after complex
noun phrases and noun-complement clauses can remain unresolved. The packed
forest preserves competing incoming clause attachments but is not yet a full
chart parse forest spanning all token/POS and constituent alternatives. Clause
hypotheses are reported separately from nominal argument-attachment F1 so
they cannot inflate or contaminate that metric. It does not yet
produce a packed parse forest, resolve arbitrary attachment ambiguity, infer
long-distance dependencies, identify every clause boundary, resolve
predicate-specific semantic roles, disambiguate all predicate senses, or
build document-level coreference and discourse state.

## Next gates

1. Build a grammar-driven parser with token/POS alternatives and a packed
   parse forest learned from training documents only.
2. Evaluate exact predicate and clause-span recovery, attachment precision
   and recall, and parse-forest oracle coverage on held-out MASC/UD material.
3. Add document-level entity tracking and coreference candidates with
   quotation/speaker boundaries; abstain when antecedents remain ambiguous.
4. Extend scope to quantification, conditionals, modality, tense and aspect,
   and test scope nesting with human-annotated minimal pairs.
5. Evaluate compositional meaning on unseen human-written paragraphs and
   genres. Keep the final test split out of rule selection and tuning.
6. Profile the exported inference runtime under the 2 GiB target after
   correctness gates; training and corpus analysis may use more memory.
