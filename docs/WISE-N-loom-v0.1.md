# WISE-N Loom v0.1 — a compression-driven mind under a 2 GiB memory cap

**Status:** design plus prototype. Prototype steps 1-6 are implemented with
hardened, randomized, multi-seed checks and baselines on
`research/wise-loom-v0.1`; see `docs/WISE-N-loom-v0.1-results.md`. This is not
general intelligence and not a claim of it. Step 7 (a compact language front
end) is not built.

**Branch:** `research/wise-loom-v0.1`. Nothing is merged into `main` or
`development`.

## Objective

Build a system that gets broader without its resident memory growing. The
target device has 2 GiB of memory. Inside that limit, WISE should learn new
concepts, remember useful facts, forget what it can re-derive, and improve its
own rules — all from experience, with no large neural model.

The design rests on one bet: **if intelligence is mostly compression, then a
hard memory limit forces abstraction instead of blocking it.** This bet is
unproven. The tests in this document exist to break it quickly.

## Starting laws

1. **Memory caps space, not time.** The mind may read from disk, re-derive and
   think longer. It may not hold more in memory.
2. **Anything that cannot grow must be compressed.** Trainable model weights
   stay fixed and small. New ability must come from compressed rules,
   concepts, programs and indexes.
3. **A mind with no drive does nothing.** Curiosity, mastery and the wish to
   understand language are built-in drives, not optional extras.

## Architecture — four organs

The Loom has four parts. The Compressor is the body, the Colony is how it
learns, the Mirror is what drives it, and the two-layer store is its recall.

### 1. Need-born concepts

WISE has no fixed ontology. The system starts with a tiny base vocabulary and
adds a new primitive only when surprise cannot be explained by current
concepts. It then names the new primitive, writes its test and keeps it only
if it compresses later experience.

This reverses the current v1.0–v1.8 direction, where humans or corpora supply
the labels. A concept record holds:

- name and kind (`attr:`, `type:`, `rel:`, `op:`);
- the example set that caused the invention;
- the shortest program that decides when it applies;
- measured compression gain on held-out experience;
- support count and the date it was last used.

A concept that stops paying for its own memory is demoted, then removed.

**First falsification gate:** the system must invent at least one concept that
predicts held-out data better than any combination of old concepts. Renaming
old concepts does not count.

### 2. Surprise-only memory

Every observation goes through a prediction step. If the current rules
predict it, nothing is stored. Only the prediction error is kept, compressed
into one of three forms: a new rule, a new concept, or a fact in the exact
store.

A stored item must pass the forgetting test: delete it and replay the old
tasks. If the tasks still pass, the item stays deleted. This keeps stored
memory proportional to real novelty, not to raw experience.

Rules:

- No item is stored if it can be re-derived within a fixed time budget.
- Raw experience is never kept by default. Only its compressed residual.
- Every stored item carries a source and a value estimate (bits saved).

### 3. Two-layer recall

Hard logic and fuzzy recall are separated.

- **Exact layer.** A small graph of facts, rules and concepts. It answers only
  exact queries and is checked by the existing independent reference
  evaluator. Fuzzy recall is never allowed to change an exact answer.
- **Fuzzy layer.** Broad memory stored as compact fixed-size bit patterns,
  addressed by similarity, not by exact keys. It lives on disk and is
  memory-mapped in pages. RAM holds only the active page set.

The exact layer can refuse an answer from the fuzzy layer when the evidence
is weak. Abstention stays a valid result.

### 4. Self-rewrite and the Colony

Learning is an ecology of programs in a capped population.

- Each program is a small rule, skill or notation change written in WISE's own
  rule language.
- New programs come from mutation or from combining two parents.
- Each program must pass all old regression tests plus new self-made tests.
- Failures die and free their memory. Survivors reproduce.
- A surviving program may add a shorter internal notation, so the "language
  of thought" compresses over time.

The **Mirror** half generates the hardest next case from gaps in the system's
own confidence. Language enters by contrast: a word matters only when swapping
it changes a prediction. Teaching is then cracking a code, not memorizing
labels.

## Memory budget (device target: 2 GiB)

These are provisional targets. The first working prototype must measure its
real peak memory, then this table is revised. The exact-layer and fuzzy-layer
split exists to keep the resident set flat as the disk store grows.

| Component | Target | Notes |
|---|---:|---|
| Python runtime and WISE code | 40 MiB | measured base in v1.0/v1.9 smoke runs was 13–24 MiB |
| Working set (active task, parse state) | 256 MiB | released after each task |
| Exact concept/rule graph (resident) | 128 MiB | stored by ID, latest versions only |
| Fuzzy recall hot pages | 768 MiB | memory-mapped from disk; capped page cache |
| Colony population (active programs) | 128 MiB | hard population cap, eviction allowed |
| Fragment and allocator headroom | 256 MiB | reserved, never allocated by design |
| OS and other device services | 384 MiB | outside the WISE process |
| **Total** | **2048 MiB** | |

**Growth invariant:** after 10× more stored experience, peak resident memory
must stay within ±10% of the first measurement. If it grows with data, the
compression law has failed.

**Cold store:** facts, skills, fuzzy vectors and archived programs live on disk.
Disk size is bounded by the device, not by this table. No neural weights are
required in v0.1. A compact language front end, if added later, gets its own
budget line and must still fit the 2 GiB total.

## Tests that prove or break it

Each test has a pass condition and a break condition. A break condition ends
the design line; do not tune thresholds to hide it.

| Test | Question | Pass | Break |
|---|---|---|---|
| Flat-memory growth | Stream a growing corpus. Does breadth rise while peak RAM stays flat? | Peak RAM within ±10% across a 10× corpus increase; task success rises | RAM grows with corpus size |
| Invention test | Can it invent a concept that beats old combinations on held data? | At least one invented concept with a measured held-out gain | Only renames; zero inventions after a fixed budget |
| Forgetting test | Are stored items needed? | ≥60% of stored items can be deleted with no task loss | <10% deletable, or tasks break after any deletion |
| Surprise-only test | Is stored memory mostly novelty? | Stored items ≤10% of observed events on redundant input | Stored items scale with input repetition |
| Exact/fuzzy guard | Can fuzzy recall corrupt exact answers? | Zero exact-answer changes with the fuzzy layer on or off | Any silent corruption |
| Self-rewrite regression | Does an upgrade keep old ability? | 100% of old regression tests pass plus new ones | Regression on any old test |
| Transfer test | Do old skills compose into new unseen tasks? | Measured gain over a no-transfer baseline on held-out compositions | No gain, or gain only on trained templates |
| Language-as-code test | Does it learn a word from contrast, with few labels? | Correct word use from a small contrastive set, with abstention on unclear cases | Word learned only by memorizing its templates |
| Isolation test | Does it still run on the constrained profile? | Device profile under the budget in this table, 250 repeated tasks | Any OOM or budget overrun |

Baselines are mandatory: a lookup table, WISE v1.0, and a compact prebuilt
model where hardware allows. A result without a baseline is not evidence.

## What this does not claim

- It does not claim general intelligence, or that compression equals
  intelligence. That is the bet under test.
- It does not claim a new primitive is a true meaning. It is a program that
  pays for its memory on held data.
- It does not replace the v1.0–v1.9 gates. Those folds measure exact
  interpretation, abstention and resource use and stay in force.
- It does not put neuro-symbolic or language-front-end choices first. The
  core loop must show flat-memory growth before any neural component is added.
- No result here is measured yet. The design is falsifiable; the claims are
  not earned.

## Risks

- **Search blow-up.** Program search can explode in time. Bound search by
  CPU time and population size, never by resident memory.
- **Noise surprise.** Real input is noisy; raw surprise can drown. Surprise
  must be filtered by value (bits saved per byte stored).
- **Bad inventions.** A concept that fits training noise can fail held data.
  Every invention needs a held-out check before promotion.
- **Self-rewrite drift.** A notation change can make old rules unreadable.
  Keep the latest accepted grammar with its tests; refuse upgrades that fail
  replay.
- **Disk as hidden memory.** Disk is not RAM, but a seek-heavy loop is still
  slow. Measure time per task, not just memory.

## Prototype order

1. **Flat-memory harness** on the current WISE code: a script that streams a
   growing corpus and records peak resident memory and task success. No new
   learning yet. This tests law 1 first.
2. **Surprise-only store** over the existing exact graph and evaluator.
3. **Forgetting pass** with replay.
4. **Concept invention** in a synthetic world with a small base ontology.
5. **Colony and Mirror** on a capped population.
6. **Fuzzy recall layer** behind the exact guard.
7. **Only then** a compact language front end, under its own budget.

Each step must pass its test above before the next step starts. Any break
condition stops the line and is recorded in a results doc, not hidden.

## Relationship to existing WISE parts

- `wise_n/world.py` exact evaluator and `reference_evaluate` stay the
  independent check for exact answers.
- `wise_n/contextual_grounding_v10.py` is the first candidate for contrast-
  based word learning, not a final design.
- v1.3 agent and v1.4 operator discovery are seeds for the Colony and Mirror.
- The 2 GiB device profile in `WISE-N-2GIB-device-profile-v1.md` applies only
  to the finished runtime. Training, corpus ingestion and analysis remain
  unrestricted, as they do there.
