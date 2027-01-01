# WISE-N Loom v0.1 — prototype results

**Status:** prototype of steps 1-6 in `docs/WISE-N-loom-v0.1.md`, with
hardened, randomized, multi-seed checks and baselines. All nine checks pass.
This is **not general intelligence**, not a real-corpus result, and not a
physical 2 GiB device test. No neural model or trainable weights are used.

**Branch:** `research/wise-loom-v0.1` (not merged into `main` or `development`).

## Reproduce

```bash
python3 -m benchmarks.loom_v01_benchmark
python3 -m unittest tests.test_loom_v01 -v
python3 -m benchmarks.contextual_grounding_v10_benchmark
```

The full machine-readable report is written to
`results/loom_v01_report.json` (ignored by git; the numbers are copied below).

## What changed from the first prototype

The first checks were too easy: fixed words, one fixed concept, one-node
worlds, and one-round rule updates. A lookup table or hard-coded word list
could pass some of them. The new checks:

- generate **fresh random words, worlds and concept specs per seed** and run
  **multiple seeds** per check;
- cover **structured graph facts and composed queries**, not only a word
  list: flat memory streams kind, attribute and edge facts and answers
  composed queries over them;
- give every generated world **unique distractor nodes**, so a lookup table
  cannot match held-out examples by world shape;
- inherit **lookup-table, majority-class and WISE v1.0 baselines** where each
  applies, plus property baselines (no-transfer, no-replay, fuzzy-first);
- test **held-out generalisation** of the colony on words it never saw.

A compact prebuilt neural model baseline was **not run**: no checkpoint is
available in this offline environment. This is recorded in every check.

## What was built

- `wise_n/loom_v01.py`
  - `DiskExactStore`: fixed-bucket exact key/value file with a bounded LRU cache.
  - `SurpriseOnlyStore`: stores an item only when current knowledge cannot
    predict it; counts contradictions instead of storing them silently.
  - `DerivableMemory`: exact facts plus named derivations, with a forgetting
    pass that deletes a fact only when replay still passes.
  - Concept invention: bounded search for a best two-hop path concept over
    random graph specs; compared with the best old one-hop conjunction,
    lookup table and majority class.
  - `run_colony` and `Mirror`: capped population of lexical decision-list
    programs, mutation and crossover, strict replay of old and new tests,
    multi-round upgrades.
  - `learn_word_by_contrast`: learns a word's label from scalar answers only,
    choosing probes that split remaining candidate labels; abstains when
    unresolved.
  - `FuzzyDiskRecall`: memory-mapped fixed-size bit patterns on disk, addressed
    by trigram-bit Jaccard similarity, capped records.
  - `LoomSolver`: exact layer first; fuzzy layer used only when the exact
    parser refuses an unknown word. Fuzzy is never asked about known words.
- `wise_n/loom_v01_checks.py`: the hardened checks and child-process baselines.
- `benchmarks/loom_v01_benchmark.py`: runner and report writer.
- `tests/test_loom_v01.py`: unittest wrapper for the checks.

## Measured results: Loom vs baselines

All memory values are fresh x86-64 Linux child processes and vary slightly
between runs. Every test passed on every seed.

| Test | Loom result | Baselines |
|---|---|---|
| Flat-memory growth | 6,000 to 60,000 stored facts (10x): peak RSS 25.48 to 25.48 MiB (0.00%, limit ±10%). Composed graph queries and language probe 100% at both sizes | Lookup table: 27.90 to 44.00 MiB (+57.71%), breaks growth law. WISE v1.0 lexicon: 25.48 to 44.71 MiB (+75.47%), breaks growth law. Compact prebuilt model: not run |
| Invention test | 3 random seeds, 2-hop concepts: held-out accuracy 100% on all seeds; gain over best baseline +16.67 to +23.33 points; 13-19 surprise errors before invention | Best old one-hop conjunction: 76.67-83.33% held-out. Lookup table: 0%. Majority: 50%. WISE v1.0: not applicable (no graph concept learner) |
| Forgetting test | 2 seeds: 40 of 55 facts deleted (72.7%), 15 non-derivable facts kept; replay and 20 held-out rule queries pass after deletion | Keep-all: 0% deletable. Random delete of 60%: replay fails. WISE v1.0: not applicable |
| Surprise-only test | 2 seeds: 30 residual examples stored out of 600 observations (5.0%); 560 predicted by the learned rule; 10 label-noise events filtered and not stored; 0 wrong; validation 100% | Lookup table: stores 600/600 (100%), 0% held-out accuracy. Majority: 50%. WISE v1.0: not applicable |
| Exact/fuzzy guard | 2 seeds, 100 random tasks each: 0 parse/verify errors, 0 answer changes with adversarial fuzzy layer on, 0 fuzzy calls for exact tasks; 10/10 typo recalls verified; 10/10 unrelated unknown words refused | Fuzzy-first solver with the same adversarial store: 100/100 tasks corrupted, 0 correct. WISE v1.0 exact route: 0 errors |
| Self-rewrite regression | 2 seeds, 3 upgrade rounds (suffix `ide`, `ion`, `ium`): old 24/24 tests pass after every round; all round tests pass; 12 unseen held-out words 100% | Lookup table: 0% held-out. WISE v1.0 lexicon: 0% held-out. No-replay overwrite: only 79.17% old tests (breaks replay) |
| Transfer test | 2 random seeds, 80 held-out composites with zero composite training examples and distractor nodes: 100% with transfer; gain +20 points over best baseline | No-transfer (concept A only): 80%. Lookup table: 0%. Majority: 50%. WISE v1.0: not applicable |
| Language-as-code test | 2 seeds, fresh random words: learned `attr:blue` from 2 contrast answers; correct in 2 unseen templates (count and list) on a held-out world; unclear word abstained after 1 probe with 2 labels left | Lookup table: 0% held-out (predicts first probe answer). WISE v1.0 answer-only: abstains 2/2. WISE v1.0 supervised (given explicit labels): 100%, upper baseline with more information |
| Isolation test | `RLIMIT_AS=2 GiB`, 250 varied tasks, 0 errors, peak RSS 28.73 MiB; inside the 2 GiB cap and the 40 MiB runtime line | WISE v1.0 contextual solver: 250 tasks, 0 errors, 28.73 MiB. Lookup table memory: breaks flat-memory growth above |

## Seed detail

- Invention seeds 2, 5, 11: base held-out 80.0%, 76.67%, 83.33%; invented
  100%, 100%, 100%.
- Flat-memory seeds: alias lexicon seed 101; small corpus 2,000 entities
  (6,000 facts, 12,000 observations), large 20,000 entities (60,000 facts,
  120,000 observations).
- Self-rewrite seeds 1 and 2: round generations 2/1/1 and 1/1/1; the final
  program keeps the three seed token rules and adds one suffix rule per round.
- Guard seeds 6 and 12: 100 exact tasks each; fuzzy-first baseline corrupted
  every task.

## First baseline context

The earlier Loom harness showed the old v1.0 route breaking the growth law on
plain word lists: 400 to 40,000 extra words changed peak RSS from 23.95 to
116.91 MiB (+388%). The hardened flat-memory check repeats the finding on
structured facts for both the lookup table (+57.71%) and WISE v1.0 (+75.47%),
while the Loom store stays flat.

`python3 -m benchmarks.contextual_grounding_v10_benchmark` still passes: 8/8
human-written instructions. The Loom module does not change the v1.0 route and
does not import NumPy.

## What the results do not show

- **Not general intelligence.** All worlds are synthetic graphs in a fixed
  ontology of three kinds, four attributes and three relations. Only words,
  worlds, concept specs and seeds are randomized. Passing these checks is not
  evidence of working on everything.
- **No real corpus or neural front end.** Step 7 of the design is not built.
- **Invention search is narrow.** It searches a bounded set of two-hop path
  features, not arbitrary primitives or open-ended programs.
- **Forgetting derivation is a single graph rule.** It deletes facts covered by
  one learned rule; it does not yet manage a large interacting rule set.
- **Surprise-only uses a warm-up residual batch.** The first 30 residuals are
  stored before a rule is induced; the check tests that later observations are
  predicted, not that induction works from one example.
- **Colony is a lexical decision list.** It learns suffix rules with regression
  replay, not arbitrary program synthesis.
- **Fuzzy layer is tiny.** Large memory-mapped stores and hard page-cache
  limits were not tested.
- **Device test is process-level.** `RLIMIT_AS=2 GiB` on a hosted x86-64
  process is not a whole-device memory test or a physical 2 GiB device.
- **Compact prebuilt neural baseline was not run.** No checkpoint is available
  offline.
- **WISE v1.0 is not applicable to graph-concept checks.** It has no labeled
  graph concept learner; the report records this instead of inventing a score.

## Open next steps

1. Replace synthetic graph worlds with a general fact and query stream from
   real data, and test rule induction from one or two residuals.
2. Make invention learn multi-hop and relational features from surprise without
   a declared two-hop search template.
3. Let the colony evolve rules in the real WISE rule language over graph
   queries, not only lexical decision lists.
4. Give the fuzzy layer a large disk store with a hard page-cache cap.
5. Run on the target 2 GiB device profile, and add a compact prebuilt model
   baseline when a pinned checkpoint is available.
