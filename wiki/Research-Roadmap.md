# WISE research roadmap

> These are research objectives, not current capabilities or guaranteed outcomes. Each stage requires independent, reproducible evidence.

## Destination

Build WISE into a system that can interpret what an utterance means, preserve uncertainty and competing readings, reason from evidence, and transfer those abilities to unfamiliar human-written language.

The target is not merely a larger vocabulary or a better word-sense score. WISE must connect predicates to their participants, compose those meanings into events and propositions, track meaning across discourse, and explain which evidence supports its conclusions.

## Current foundations

| Research component | What it contributes | What it does not establish |
|---|---|---|
| v1.7 linguistic transfer | Morphology, POS and bounded argument hypotheses | A complete dependency or semantic parser |
| v1.8 connection learning | Reusable participant-role patterns and bounded relation composition | Autonomous meaning discovery from arbitrary English |
| v1.8 linguistic integration | Connects entity mentions, linguistic evidence and relation learning on annotated text | Full end-to-end entity and predicate understanding |
| v1.9 Lenticular Semantic Engine | Preserves competing role/attachment views for one predicate and can rank supplied evidence probes | Correct natural-text view selection; current SciER does not supply gold attachment/view labels |
| UtteranceMeaning.v1 | A shared typed contract for evidence-carrying sentence meaning | Automatic parsing or general understanding by itself |

## Staged roadmap

### 1. Shared utterance meaning representation

**Initial implementation exists on research/utterance-meaning-v1.**

Introduce WISE.UtteranceMeaning.v1 as a non-executable graph. It separates:
- mentions from canonical entities;
- predicates from events;
- semantic roles from grammatical roles;
- event frames from relations;
- polarity from modality;
- asserted claims from inferred, hypothesized and unknown claims;
- selected readings from ambiguous alternatives;
- evidence and provenance from the claims they support.

It also provides scope operators, discourse links, and unresolved spans.

**Exit gate:** strict serialization/reference/span validation, ambiguity preservation, non-executable semantics and backwards compatibility with existing TaskIR.

### 2. Predicate and participant grounding

**Adapter implemented on research/utterance-meaning-adapter-v1; evaluation gate still open.**

The adapter connects v1.8 prepared sentences and predicate-scoped LSE views to the shared meaning graph. It preserves exact spans, creates distinct events for distinct dependency heads, retains unresolved participant mentions, and records dependency edges as grammatical rather than confirmed semantic roles. Competing LSE role mappings remain alternatives for one predicate and one participant pair; mirrored views are de-duplicated, and other coexisting participants are retained.

Active/passive, multiple-predicate, shared-participant, LSE ambiguity, unresolved-argument and provenance tests are included. No interpretation is auto-selected and the graph remains non-executable.

**Exit gate:** document-separated human annotations of predicate anchors, argument attachment and semantic roles are required before accuracy can be claimed. Current SciER labels cannot certify LSE view-selection correctness.

Implementation details: docs/WISE-N-utterance-meaning-adapter-v1.md.

### 3. Compositional semantics

Compose events, participants, modifiers, clauses, negation, modality, quantification, time and causal relations. Preserve scope and attachment alternatives.

**Exit gate:** robust exact-meaning and semantic-role performance on unseen combinations and constructions, compared with fair baselines.

### 4. Discourse understanding

Resolve coreference, anaphora and selected ellipsis across sentences. Maintain context while retaining competing referents when evidence is insufficient.

**Exit gate:** human-written multi-sentence, document-separated evaluation measuring correct links, ambiguity, retention and false-link rates.

### 5. Evidence-carrying reasoning

Add entailment, contradiction, temporal reasoning, carefully qualified causal reasoning, and quantifier/scope reasoning. Every conclusion must retain premises, operator, provenance, confidence and whether it is asserted, inferred, hypothesized or unknown.

**Exit gate:** independent proof/counterexample checks, held-out operator compositions, adversarial negatives and calibrated abstention.

### 6. Independent generalisation

Evaluate on independently authored English across new domains, vocabulary, paraphrases, grammar, discourse contexts and reasoning combinations. Include ambiguous, unknown, contradictory and out-of-scope inputs.

Measure exact meaning-graph accuracy, predicate detection, semantic-role F1, scope and discourse accuracy, inference correctness, calibration, coverage, selective risk and unsupported-claim rates.

**Exit gate:** preregistered performance thresholds on untouched human-written test data across multiple genres and domains. Synthetic tests remain mechanism tests, not proof of open-domain understanding.

## Research integrity

1. Implement one stage at a time; pass focused tests and evaluation gates before advancing.
2. Keep train, validation and final test documents separate.
3. Do not convert an unlinked participant pair into a negative semantic fact.
4. Do not collapse different predicates into alternative readings of one predicate.
5. Do not turn predictions or hypotheses into observed facts.
6. Do not execute an uncertain or partially interpreted meaning graph.
7. Report precision and coverage together, including failures and abstentions.
8. Do not claim general or human-level understanding from word-sense scores, synthetic relational worlds or structural recurrence alone.

## Implementation status

- Stage 1 contract: implemented on research/utterance-meaning-v1; regression validation pending.
- Stage 2 predicate/participant adapter: implemented on research/utterance-meaning-adapter-v1; independent evaluation gate remains open.
- Stages 3–6: planned research gates.

Detailed design and implementation notes: docs/WISE-N-utterance-meaning-v1.md and docs/WISE-N-research-roadmap.md.
