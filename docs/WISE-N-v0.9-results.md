# WISE-N v0.9 results

**Status: validated by GitHub Actions.**

- Validation commit: `868e8d0727fb57881bb9329ee120a825fb066190`
- Workflow run: [52607926707](https://github.com/legendsam-creator/WISE/actions/runs/52607926707)
- Full repository test suite: **60 passed** under a 2 GiB per-process virtual-address-space limit.
- Symbolic language-grounding benchmark: passed; artifact: `wise-n-v09-symbolic-language-grounding-report`.

## Measured results

| Measure | Result |
|---|---:|
| Lexical training examples | 122 |
| Distinct word-to-primitive entries | 61 |
| Complete query examples used for lexicon training | 0 |
| Trainable numeric parameters | 0 |
| Held-out instructions | 1,200 |
| Held-out constraints per instruction | 3–4 |
| Exact TaskIR | 1,200 / 1,200 |
| Correct answers | 1,200 / 1,200 |
| Independent verification | 1,200 / 1,200 |
| Mean parser latency | 0.0753 ms |
| P95 parser latency | 0.0926 ms |
| Mean execution latency | 0.0315 ms |
| Lexicon fitting time | 0.161 ms |
| Peak hosted-process RSS | 102.73 MiB |
| NumPy imported by symbolic route | No |

The full-query memorizer baseline stored 238 one/two-constraint signatures and accepted 0 of the 1,200 three/four-constraint test queries. This is a narrow signature-memorization control, not a strong general semantic parser baseline.

All three explicit unsupported/malformed request controls were refused. Tests also covered contradictory lexical evidence, insufficient lexical support, unknown content words, plural token handling, and unconsumed semantic tokens.

## Interpretation and limitations

The results support a narrow claim: WISE can use a supervised finite word-to-primitive lexicon and a controlled compositional grammar to map generated instructions into exact `WISE.ConceptQuery.v1` TaskIR. It recombined primitive lexical units into 1,200 held-out 3–4-constraint query structures and verified the resulting answers against an independent evaluator.

This is **not unrestricted natural-language understanding**. The ontology, lexical associations, grammar, and language templates are predefined. The test does not ask WISE to infer new word meanings from unlabelled context, resolve genuine contextual polysemy, or understand arbitrary prose. The memorizer is only a narrow composition baseline.

The 102.73 MiB value is a hosted Linux x86-64 process RSS measurement. The 2 GiB CI limit applies to one process's virtual address space, not whole-device physical RAM. No physical Raspberry Pi test was performed.

The v0.9 symbolic route has zero trainable neural parameters and did not import NumPy. The older v0.3 neural route remains separately available; this stage neither expands nor removes it.
