# WISE-N v0.3 — compositional concept learning

**Status:** experimental research prototype. This version changes the learning target from one task label to reusable semantic primitives and supports runtime definitions of new named concepts that can be composed and queried.

## Research question

Can a compact learned lexical grounder recognise primitive concepts, then compose them into nested structures and solve combinations never observed as complete training examples? Can a user define a new concept by describing it in terms of existing concepts, and then use that new name in subsequent instructions without retraining the neural component?

## Architecture

1. **TinyLexicalGrounder** — a compact supervised softmax classifier over hashed word and character features. It maps lexical forms (e.g. `azure`, `boulder`, `touching`) to canonical semantic atoms (`attr:blue`, `type:stone`, `rel:connected_to`).
2. **Compositional parser** — creates typed TaskIR trees from recognised atoms. Action parsing is anchored to the start of the instruction; each relation is paired within its own clause.
3. **Runtime concept library** — accepts definitions such as `define flarn as azure boulder connected to crimson oak`, and later definitions may refer to earlier named concepts (`define zindle as metallic keeper guarded by flarn`). Definitions are structurally expanded, so forward references and cycles are rejected.
4. **Recursive typed evaluator** — matches nodes against nested concept expressions and conjunctive relation constraints.
5. **Independent reference evaluator** — a separate recursive implementation checks the selected answers.

The grounder is trained on primitive word-to-meaning examples only. It sees **zero complete query examples**. The composition benchmark includes 240 memorized complete query signatures with 1–2 constraints, while WISE-N is tested on 3–4-constraint combinations. A second test defines entirely new concept names at runtime, composes them to depth three, and queries them in randomized worlds.

### What is and is not learned

The neural component learns lexical grounding of known primitive words. The parser and typed composition operators are engineered. New compound concepts are acquired from explicit definitions and stored as nested expressions; the system does not yet autonomously invent definitions, discover new primitive meanings, or learn an unrestricted semantic grammar. This is evidence of systematic recombination, not general intelligence.

## Install and run

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python -m benchmarks.compositional_benchmark --train-compositions 240 --test 1200 --output results/compositional_report.json
```

Train and save the primitive grounder:

```bash
python -m wise_n.train --output artifacts/wise_primitive_grounder.npz
```

## Benchmark design

- Primitive meanings: 16 classes across attributes, entity types and relations, plus `OTHER`.
- Grounder training: individual lexical aliases only; no complete queries or nested compositions.
- Memorizer baseline: 240 complete query signatures with at most two constraints.
- Main test: 1,200 independently generated queries with 3–4 constraints, randomized worlds and multiple surface forms.
- Runtime concept test: four newly named concepts composed to depth three, then queried across randomized worlds. The names do not appear in the primitive training vocabulary.
- Correctness: exact TaskIR comparison, exact answers and independent reference evaluation.
- Metrics: parse success, exact TaskIR rate, answer accuracy, verification rate, latency, parameter count and hosted-process RSS.

## Limitations and next research gates

- Controlled English grammar, not unrestricted natural-language understanding.
- The learned component grounds words from a fixed primitive ontology; unseen primitive meanings are not learned yet.
- Composition and the definition parser are symbolic; the system does not yet learn new operators or infer definitions from arbitrary prose.
- Synthetic relational-world accuracy is not equivalent to natural-language reasoning benchmarks.
- Hosted x86-64 measurements are not a physical Raspberry Pi measurement. The CI benchmark uses `ulimit -v 2097152`, a 2 GiB per-process virtual-address-space cap, and records peak RSS. This is not a whole-device physical-RAM cap and does not prove Raspberry Pi deployment.
- BitNet and conventional small language model baselines are not run in this CI job; they need reproducible pinned checkpoints and matched runtime configurations.

## CI

`.github/workflows/wise-n-v03.yml` runs tests and the compositional/concept-acquisition benchmark on GitHub Actions for pushes, pull requests and manual dispatch.
