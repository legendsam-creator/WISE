# WISE-N v1.8 — example-driven semantic connection learning

**Status:** experimental research subsystem, isolated on
\`feature/wise-v18-connection-learning\`. It is not merged into the development
line and does not replace the v1.7 linguistic-transfer analyzer.

## Research objective

Move beyond retrieving a pre-recorded lexical relation. Learn reusable
participant-role patterns from labeled examples, combine observed relations
through validated composition rules, and test each learned pattern on
document-separated data with unseen entity IDs and labels.

WordNet is deliberately not a dependency. A caller may provide concept
categories from WordNet, another lexicon, a domain ontology, a learned
classifier, or human annotation. The learner uses the supplied category
evidence; it does not infer meaning from spelling.

## Architecture

1. **Concept profiles.** Each participant is represented by grounded
   categories plus source provenance. The display label and entity ID are
   deliberately excluded from matching.
2. **Participant-role pattern learner.** Positive and negative
   subject–relation–object examples are used to induce a bounded disjunction
   of category-pair patterns. A candidate pattern needs support from at least
   two distinct documents and is rejected if it matches a training
   counterexample.
3. **Independent validation gate.** Validation documents must be disjoint
   from training documents. Precision, recall and counterexample rejection
   must meet configured thresholds before a rule can be promoted.
4. **Two-edge composition learner.** Labeled paths such as
   \`person --assigned_to--> team --located_at--> facility\` can support a
   supervised composition rule such as \`works_at\`. Endpoint and intermediate
   participant categories are part of the learned pattern.
5. **Evidence-preserving derivation.** A composed connection cites both
   premise evidence IDs and the rule-support evidence. It is emitted as
   \`hypothesis_not_asserted_fact\`; the learner does not modify the knowledge
   graph or claim that an inference is an observed fact.

Unpromoted proposals cannot predict or derive connections. Validation
certificates are tied to the learner instance. Held-out evaluation rejects
document overlap with either training or validation.

## Reproduce

\`\`\`bash
python -m pytest -q tests/test_connection_learning_v18.py
python -m benchmarks.connection_learning_v18_benchmark --output results/wise_v18_connection_learning_report.json
\`\`\`

The dedicated GitHub Actions workflow also runs the complete regression suite
under the repository's 2 GiB process virtual-memory cap before running this
benchmark. GitHub-hosted RSS is reported separately and is not a physical
low-memory device certification.

## What this version demonstrates

- Reusable subject/object role patterns can generalize across unseen entity
  names and IDs when the same grounded categories are available.
- A learned two-edge composition can generate a new relation hypothesis for
  an unseen path instance.
- Counterexamples, provenance, split separation, and a promotion gate are
  enforced by the learning API.
- The learner itself neither imports nor depends on WordNet.

## Limitations and next gates

This is a connection-learning core, not yet an autonomous English learner.
It consumes structured, labeled semantic examples and grounded category
profiles; it does not parse arbitrary English or create reliable concept
categories from raw text. The first version supports category-pair relation
patterns and two-edge composition, not arbitrary relation induction,
unbounded recursive reasoning, or autonomous invention of predicate names.
The benchmark uses synthetic examples and cannot establish open-domain
language understanding.

Next work should add a reviewed adapter from linguistic argument frames to
these examples, preserve uncertainty for unresolved participants, acquire
contrastive negative evidence without treating missing data as false, test
naturally authored document-separated examples, and compare against simple
category-pair and path-only baselines. WordNet should remain one optional
evidence provider, not the architecture's central learning strategy.
