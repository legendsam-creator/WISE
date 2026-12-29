# WISE-N v1.0 — contextual vocabulary learning

## Research objective

Advance beyond v0.9's exact fixed lexicon by learning word-to-concept associations from small explicit examples, disambiguating words using context, and interpreting human-written paraphrases. This is a research gate, not a claim of general language intelligence.

## Architecture

- ContextualLexicon accepts new surface words and dynamically named typed labels. It does not import the v0.9 primitive inventory.
- Single-sense terms use explicit supervised association after the configured support threshold.
- Multiple senses are stored separately and resolved using sparse context-feature likelihoods. Weak or conflicting evidence produces abstention.
- A shallow semantic parser maps learned attribute, type and relation labels to the existing ConceptQuery and WISE.ConceptQuery.v1 TaskIR.
- The WISENContextual route executes against the existing world and checks answers with the independent reference evaluator.

## v1.0 criteria

1. Context-sensitive ambiguity: the same surface form bank is trained with river and finance senses and evaluated in two different contexts. A context-poor example must remain unresolved.
2. New vocabulary acquisition: glimmerstone, ceruleaf and snarled are introduced through a few explicit examples and used in a held-out instruction.
3. Paraphrase robustness: eight human-authored instructions use varied count/list/existence wording, adjective/noun order and relation phrasing; exact TaskIR is checked.
4. Real-language evaluation: prompts are written as ordinary English rather than generated from the previous benchmark templates. They are authored by the project and are not an independently collected corpus.
5. Conservative uncertainty: unsupported words, ambiguous meanings without distinguishing evidence and detached semantic tokens are rejected.

## Non-neural/resource properties

The route uses Python's standard library and the existing token data structure. It has no neural weights, pretrained model, embeddings, external LLM, or NumPy dependency. It does store learned integer frequency counts for word labels and context features; these are statistical state, not neural weights. The sparse context-count store grows with examples and vocabulary; memory still needs measurement on target hardware. The implementation is not parameter-free: it stores discrete association and context counts.

## Known limitations

- Contextual disambiguation is sparse bag-of-context Naive Bayes. It is not deep syntactic or discourse understanding.
- The parser still recognizes a bounded set of query actions and a shallow entity-relation structure. It is not unrestricted language comprehension.
- Word-to-label acquisition is supervised from explicit examples. Autonomous meaning induction from raw unlabelled text is not implemented.
- The eight natural-language prompts are hand-authored by the project, not externally authored or independently adjudicated.
- CI RSS is a hosted Linux x86-64 process measurement, not a physical Raspberry Pi whole-device test. The CI virtual-memory cap is per-process.

## Reproduction

Run the complete repository suite and benchmark:

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python -m benchmarks.contextual_grounding_v10_benchmark
```
