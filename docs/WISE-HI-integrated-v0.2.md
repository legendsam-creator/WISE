# WISE-HI v0.2 — contextual semantic adapter

## Purpose

Connect the existing English meaning-graph constructor, including its optional
SemCor-trained contextual sense disambiguator, to the v0.1 bidirectional hybrid
reasoner through one explicit API.

## Data flow

1. HybridSemanticAdapter receives the existing fitted linguistic-transfer
   analyzer and optional fitted contextual sense model / predicate-role frames.
2. It calls build_utterance_meaning_v2, preserving WordNet and contextual
   sense candidates as evidence-backed hypotheses.
3. It passes the validated UtteranceMeaning to HybridReasoningEngine.
4. The reasoner returns evidence-grounded candidate feedback.
5. An optional caller-supplied refiner can consume feedback and return a revised
   graph for another bounded round.
6. The v0.1 validation contract rejects changes to source text, existing
   evidence, asserted/inferred relations, accepted event frames, or promotion
   of hypotheses to truth.

## API

    from wise_n.hybrid_semantic_adapter_v1 import HybridSemanticAdapter

    adapter = HybridSemanticAdapter(
        fitted_analyzer,
        sense_disambiguator=fitted_semcor_model,
        sense_model_parameters={"context_scale": 0.3},
    )
    result = adapter.analyze("A sentence not used during training.")
    for signal in result.feedback:
        print(signal.disposition, signal.reason, signal.evidence_ids)

A refiner is optional and must be explicit. It may revise candidate-level
information only. The adapter does not auto-select lexical senses or semantic
roles, promote hypotheses, manufacture evidence, or make outputs executable.

## Research limits

- This is an integration layer, not a newly trained neural-symbolic model.
- Contextual WSD predictions remain candidate rankings, not selected senses.
- Symbolic feedback is available only for relation policies supported by the
  v0.1 reasoner. Unsupported relations remain unresolved.
- A nonempty feedback signal is not evidence of improved understanding.
- Controlled unit tests establish interface integrity, not independent
  human-authored generalization.
- The next evaluation gate requires document-disjoint human-authored contrastive
  examples and a comparison against the same graph constructor without feedback.

## Validation

    python -m pytest -q tests/test_hybrid_reasoning_v1.py tests/test_english_meaning_graph_v2.py
    python -m pytest -q
