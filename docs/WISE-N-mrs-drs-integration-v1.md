# WISE MRS/DRS Integration v1

**Status:** Initial evidence-preserving projection layer on
`research/rulebook-meaning-integration-v1`. This is a partial, non-executable
semantic representation. It is not an ERG parse, a complete MRS, a complete
DRS interpreter, or evidence of unrestricted English understanding.

## Architecture decision

WISE keeps its existing sources of truth:

- `UtteranceMeaning.v1` remains the sentence-level graph for entities,
  mentions, predicate anchors, candidate events, participant roles, scope
  operators, interpretation alternatives, evidence, and unresolved spans.
- `DocumentMeaning.v1` remains the document-level graph for paragraph
  boundaries, clause candidates, discourse-reference candidates, speech acts,
  quotation boundaries, and evidence.
- The existing rule engine still accepts only evidence-backed facts according
  to its explicit promotion rules. Neither projection authorizes execution.

The new `wise_n/mrs_drs_v1.py` module adds two derived views over those graphs.
It does not introduce a competing parser, duplicate the lexical model, or
change the existing graph schemas.

## MRS-inspired sentence composition

`UtteranceMeaning.to_mrs()` / `build_mrs()` creates a flat set of:

- variables for entity-like mentions, predicates, events, and handles; lexical
  modifiers are not incorrectly represented as individual entities;
- elementary predications linked to existing predicate, event, participant,
  and semantic-relation nodes;
- event-variable properties for tense, aspect, polarity, modality, and claim
  status;
- explicit scope candidates, including parent-scope references where the
  source graph supplies them; operator handles are pre-registered so nested
  scope is independent of tuple order, and scopal targets use an EP handle
  when the source node has one;
- composition candidates for an overt connective only when exactly one
  recognized connective occurs between two adjacent predicate anchors;
- unresolved source IDs and all source evidence references.

Semantic and grammatical participant roles remain separate. The projection
does not select a lexical sense, turn a grammatical label into an agent or
patient, or convert a connective cue into a truth-bearing relation.

An adjacent surface quantifier such as `every student` is recorded as a
candidate scope cue only. It is not emitted as a complete quantifier EP:
WISE has not yet established the restrictor/body attachment needed to build
valid generalized-quantifier semantics.

**Important MRS boundary:** the result is a WISE MRS-inspired projection, not
an ERG/DELPH-IN MRS. Its handle-constraint set is intentionally empty until
the parser can provide justified handle topology. In particular, it never
invents `qeq`, `lheq`, or `outscopes` constraints merely to make a graph
look complete. True ambiguity remains underspecified.

## DRS-inspired document meaning

`DocumentMeaning.to_drs()` / `build_drs()` builds:

- a document root, explicit paragraph contexts, and one ordered utterance
  context nested under its paragraph;
- nested contexts for existing negation, modality, quantifier, and other
  explicit WISE scope operators, with the deepest unambiguous operator owning
  its target event; scope order does not depend on tuple serialization;
- reported-speech contexts for quote boundaries already present in
  `DocumentMeaning`; an explicit scope targeting an event inside a quote is
  nested under that quote context;
- discourse referents for source mentions and event variables;
- conditions for events, semantic relations, clause relations, speech acts,
  quote boundaries, and candidate discourse references;
- an accessibility table for every box.

The accessibility model follows the core DRT direction: a parent context is
accessible in a subordinate context, but a subordinate context does not
automatically export its referents to the parent. Paragraph boxes preserve the
source paragraph partition. For document progression,
referents in an earlier main-utterance context are offered to later contexts
as **candidate memory**, while referents confined to quote or explicit scope
boxes are not exported. This is a conservative candidate-memory policy, not
a full model-theoretic DRT evaluator.

Ambiguous/unresolved mentions retain distinct referent variables.
Only identity already grounded by the source `UtteranceMeaning` graph shares a
canonical entity ID. Discourse-reference candidates never merge variables or
select antecedents.

Surface quantifier detections remain in the MRS candidate layer until the
parser can establish their scope and accessibility behavior. DRS box placement
requires an explicit `ScopeOperator`, avoiding guessed quantifier scope.

## What is implemented and what remains

| Capability | Current status |
|---|---|
| Flat predicate/event/argument composition | Projected from existing WISE nodes |
| Explicit tense/aspect/polarity/modality | Preserved as event-variable properties |
| Nested scope relationships | Preserved only where explicit scope operators exist |
| Overt coordination/causal/conditional/temporal cue | Candidate link only, with exact cue span |
| Quantifier cue | Narrow adjacent-determiner candidate; no RSTR/BODY construction |
| Document referents and event conditions | Candidate DRS records |
| Paragraph contexts | Explicit boxes; utterance boxes preserve paragraph parentage |
| Quote and explicit operator contexts | Nested candidate boxes with order-independent scope ownership |
| Forward accessibility | Earlier main-context candidates only |
| Coreference resolution | Not implemented; links remain candidates |
| Model-theoretic truth evaluation | Not implemented |
| Full English syntax, pragmatics, idioms, ellipsis, and world knowledge | Not implemented |

## Why not replace WISE with ACE/ERG or Boxer

A full ERG+ACE pipeline can provide high-quality MRS analyses for covered
constructions, and Boxer can build DRSs from CCG derivations. Those systems
are valuable future benchmarks and optional analysis providers. They should
not replace WISE's current lexical learning, corpus-trained transfer,
document memory, evidence provenance, abstention, or shared representation.

The current projection is deliberately dependency-light and adds little
inference memory. It provides a stable adapter boundary: a future external
parser can submit candidate EPs, handles, quantifiers, and DRS conditions only
after alignment to WISE source spans, evidence IDs, uncertainty, and the
existing schemas. External parser output must not be silently trusted.

## Next research gates

1. Extend the grammar learner to generate compositional attachments for
   infinitival predicates, complement clauses, reduced relatives, adverbials,
   coordination, control/raising, and discontinuous constructions. Keep
   competing analyses and abstain where evidence is insufficient.
2. Annotate and evaluate quantifier restrictor/body scope, negation/modality
   scope, argument attachment, clause composition, and accessibility on
   document-disjoint human-authored examples.
3. Add model-theoretic DRS evaluation and explicit consistency/entailment
   checks only after the corresponding conditions are grounded and validated.
4. Benchmark ACE/ERG and Boxer as optional external proposal sources against
   the same WISE annotations; measure coverage, exact structure, ambiguity,
   false commitments, latency, dependency footprint, licensing, and
   commercial-use constraints.
5. Re-run independent held-out evaluation without tuning on the reserved test
   split. GUM and GAP results currently in the project remain post-hoc or
   narrowly scoped diagnostics, not proof of broad language understanding.

Training and evaluation remain unrestricted by the 2 GiB deployment budget.
Only the finished operational WISE runtime must meet the 2 GiB target. The new
projection uses standard Python data structures and no new runtime package,
but the existing synthetic 23.85 MiB document smoke is not a full-system
acceptance test. A fresh integrated cold-start and sustained-workload test
must include the new projections and all shipped assets before making a
device-fit claim.


## Component memory check

The focused CI workflow runs `benchmarks/mrs_drs_runtime_smoke_v1.py` for 250
iterations under a 1.5 GiB virtual-address-space ceiling and a 512 MiB RSS
ceiling. On the current research-branch run, the component measured
**21.164 MiB peak process RSS**.

This smoke repeatedly projects two small, prebuilt meaning graphs and one
prebuilt document. It excludes the upstream parser, trained lexical assets,
the rest of the WISE application, Windows background services, and realistic
long-document workloads. It is evidence only for the projection component,
not the complete device runtime. A fresh integrated cold-start and
sustained-workload test must include the new projections and all shipped
assets before making a full 2 GiB device-fit claim.
