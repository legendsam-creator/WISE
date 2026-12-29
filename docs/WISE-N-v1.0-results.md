# WISE-N v1.0 contextual grounding — evaluation results

**Status: validated by GitHub Actions on the research branch.**

- Commit tested: `8ccbc9414f283ba57886ff8077d636018ec004c5`
- Workflow run: [52610714115](https://github.com/legendsam-creator/WISE/actions/runs/52610714115)
- Full repository test suite: **68 passed** under the workflow's 2 GiB per-process virtual-address-space limit.
- Contextual grounding benchmark: passed; artifact: `wise-n-v10-contextual-grounding-report`.

## Measured results

| Measure | Result |
|---|---:|
| Explicit lexical/context examples | 80 |
| Learned vocabulary items | 40 |
| Newly taught words beyond v0.9 | 3 |
| Human-authored instruction examples | 8 |
| Exact TaskIR | 8 / 8 |
| Context-specific ambiguity resolutions | 2 / 2 |
| Low-context ambiguity abstention | Passed |
| Unknown content word refusal | Passed |
| Trainable neural weights | 0 |
| Stored discrete count values | 1,018 |
| NumPy imported by v1.0 route | No |
| Peak hosted-process RSS | 13.34 MiB |

The eight instructions cover count, list and existence actions; varied relation wording; alternative aliases; newly taught vocabulary; and a query without a relation clause. The ambiguous word bank is evaluated in river and financial contexts.

## Interpretation

The result supports a bounded claim: this version can learn word-to-label associations from a small number of explicit examples, retain more than one learned sense for a word, use sparse surrounding-context statistics to choose between those senses, and map a small set of human-authored English paraphrases to exact TaskIR. It abstains when context evidence does not distinguish the available senses.

The memory footprint is small on the hosted runner. The learner does retain discrete numeric frequency counts; it is not literally parameter-free. It has zero neural weights and does not load a neural model or NumPy.

## Limitations

- The eight natural-language prompts are authored by the project, not independently collected or annotated.
- Context is represented using sparse local word and adjacent-bigram counts with a Naive Bayes score. This is not deep syntax, discourse or world-knowledge reasoning.
- Vocabulary acquisition is supervised from explicit word-to-label examples. Autonomous meaning induction from raw unlabelled text is not implemented.
- The parser remains a bounded shallow action/entity/relation parser, not unrestricted language comprehension.
- RSS is a hosted Linux x86-64 process measurement, not a Raspberry Pi whole-device physical-memory result. The 2 GiB CI setting limits per-process virtual address space.

The next evaluation should use an independently sourced and annotated natural-language instruction set, test out-of-domain paraphrases, and measure incremental-learning retention and interference as vocabulary grows.
