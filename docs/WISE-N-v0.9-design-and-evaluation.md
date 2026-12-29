# WISE-N v0.9 — symbolic language-to-TaskIR grounding

## Research question

Can WISE translate controlled natural-language instructions into its existing typed query representation using only a small, auditable lexicon and grammar, without loading a neural language model?

## Architecture

1. **Finite supervised lexicon.** Individual one-word surface forms are associated with existing primitive labels (`attr:*`, `type:*`, `rel:*`). Repeated evidence is counted. Conflicting labels quarantine a token; insufficient support leaves it unresolved.
2. **Strict token validation.** The symbolic path permits a bounded list of grammar/control words. Unknown content words cause a parse refusal.
3. **Typed compositional parser.** The existing query grammar creates `ConceptQuery` / `WISE.ConceptQuery.v1` TaskIR from the grounded primitives.
4. **Unattached-token check.** Every recognized semantic token must be consumed as the selected entity type/attribute or a relation/target pair. Unused semantic tokens cause refusal.
5. **Independent execution verification.** The symbolic system compares the optimized world evaluator with the independent reference evaluator.

## Non-neural and dependency constraints

The v0.9 route does not import NumPy, instantiate `TinyLexicalGrounder`, or load model weights. It has zero trainable numeric parameters. The lexical store is a finite Python mapping from observed word forms to ontology labels. The legacy v0.3 neural route remains available separately and is not removed by this stage.

## Evaluation

The default benchmark trains on individual word-to-primitive pairs only (no complete queries). The test set contains 1,200 generated instructions, each with three or four relational constraints, across the existing controlled-English templates. The exact-query memorizer sees 240 one/two-constraint query signatures as a narrow composition baseline.

The CI job runs the entire repository test suite and the benchmark under a 2 GiB per-process virtual-address-space limit. The benchmark reports exact TaskIR rate, answer accuracy, reference-verification rate, latency, process RSS, unknown-word refusals, and whether NumPy was imported.

## Safety and uncertainty behaviour

- A token associated with conflicting primitive labels is rejected.
- Tokens below the support threshold are rejected.
- Unknown content words are rejected rather than silently discarded.
- Recognized primitives not consumed by the grammar are rejected.
- The plural fallback is intentionally limited to a single trailing `s`.

## What this does not prove

This is **supervised lexical association plus a controlled parser**, not unrestricted natural-language understanding. It does not infer unseen word meanings from raw context, resolve polysemy with context, understand arbitrary sentence syntax, or acquire new relation operators. The ontology, lexical training pairs, grammar, and query templates are fixed by the experiment. Synthetic language/world accuracy is not a real-world language benchmark, and hosted process RSS is not a physical Raspberry Pi memory test.
