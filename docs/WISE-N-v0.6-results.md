# WISE-N v0.6 results

**GitHub Actions run:** 52599712388 — completed successfully  
**Pull-request check:** 52599720236 — completed successfully  
**Run:** https://github.com/legendsam-creator/WISE/actions/runs/52599712388  
**Artifact:** wise-n-v06-relational-logic-report  
**Artifact SHA-256:** 0b0e7ff6832bc6dd78be3073c2dd6214d65e4779b228c8e11502af58270cfee4

## Protocol

Five independent seeds (23, 47, 89, 131, 197) were evaluated. For each seed:
- Three separate component concepts were induced: alpha (three-hop typed path), beta (two-hop typed path), and blocker (two-hop typed path).
- Each component used 72 positive and 72 negative examples (432 component-labeled examples total per seed).
- The combined Boolean expression was (alpha OR beta) AND NOT blocker.
- No combined-expression examples were supplied during induction.
- A held-out graph environment used new identifiers, varied distractor counts, and all eight component truth-value combinations.
- 512 held-out examples were evaluated per seed.

The matched baseline trained a path-feature Gini decision tree separately on each component's same labeled examples. Both approaches used the same Boolean expression structure at inference time.

## Results

| Metric | Result |
|---|---:|
| Independent seeds | 5 |
| Component concepts learned | 15 total |
| Exact component-rule recovery | 15/15 |
| Independently labeled examples | 2,160 total |
| Combined-expression training examples | 0 |
| Held-out composition examples | 2,560 |
| WISE accuracy | 100% |
| WISE balanced accuracy | 100% |
| Path-tree baseline accuracy | 100% |
| Path-tree baseline balanced accuracy | 100% |
| Mean induction time for all three components | 8.10 ms per seed |
| Peak process RSS | 38.43 MiB |

## Interpretation

WISE recovered all three component path rules in every seed, then correctly evaluated a Boolean expression that had never been supplied as a labeled training task. The matched decision-tree baseline reached the same held-out accuracy. This establishes successful controlled compositional transfer and parity with this baseline, not an advantage for WISE.

The held-out relation paths themselves were not completely novel: each component path was represented in its own labeled training examples. What was held out was their final OR/AND/NOT combination.

## Limits

- Synthetic relational graphs and a fixed relation/type/attribute vocabulary.
- Maximum path depth of three; candidate paths are mined from observed training graphs.
- Each component is a conjunction with one root type, one root attribute and signed existential path predicates.
- AND, OR and NOT are explicit engineered operators; this does not show that WISE autonomously invents Boolean operators.
- No novel primitive relation meaning, unrestricted natural-language grounding, unbounded recursion, or frontier-level reasoning is demonstrated.
- The Gini path-tree baseline is one matched comparator, not an extensive comparison against inductive-logic-programming systems, Bayesian program learning or neural models.
- The 2 GiB setting is a single-process virtual-address-space limit on a hosted x86-64 runner. The RSS figure is not a physical Raspberry Pi whole-device memory measurement.
