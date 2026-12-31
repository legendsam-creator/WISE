# SQuAD 2.0 validation: first compact-analyzer baseline

## Run identity

- Workflow: `WISE SQuAD 2.0 compact-analyzer validation`
- Run: [53000953694](https://github.com/legendsam-creator/WISE/actions/runs/53000953694)
- Evaluated commit: `b0993c9ba107703a95c60e031728d17c9cbe1a39`
- Branch: `research/human-instruction-meaning-v1`
- Result: workflow and full repository regression suite passed.
- Split: official SQuAD 2.0 development set, mapped to WISE `validation`; no SQuAD test labels were used.

## Reproducible analyzer export

The workflow exported `WISE.EnglishLinguisticTransferModel.v1` as a 1,896,049-byte compact JSON model.

- Training corpus: Universal Dependencies English Web Treebank, pinned revision `491be069d36e378f67c29f183699eea88308ea42`.
- Training partition: `train` only.
- Training size: 12,544 sentences and 173,137 tokens.
- Training-file SHA-256: `fa6b2c9fc048273ee52f9609bcdc5880df366b6b72847e01a353259ea78c2a37`.
- WordNet graph attached: no.
- SQuAD passages/questions were not used to fit the analyzer.

The workflow artifact contains the compact analyzer and aggregate report. It does not contain source passages, question text, document IDs, or annotator IDs.

## Dataset

| Measure | Count |
|---|---:|
| Passages | 1,204 |
| Questions | 11,873 |
| Answerable | 5,928 |
| Unanswerable | 5,945 |

The adapter validated answer offsets against the original context and ignored plausible answers for unanswerable questions.

## Results

| Metric | Result |
|---|---:|
| Exact decision accuracy, all questions | 50.07% |
| Answerable exact match | 0.00% |
| Answerable coverage | 0.00% |
| Overall answer coverage | 0.00% |
| Unanswerable abstention accuracy | 100.00% |
| False answers on unanswerable questions | 0 |
| Evidence traceability | 0.00% |

The 50.07% overall decision accuracy is the result of abstaining on every question in a nearly balanced answerable/unanswerable set. It is **not** evidence of useful passage QA. The key result is zero answerable coverage.

## Abstention/error breakdown

| Status | Questions | Share |
|---|---:|---:|
| `insufficient_passage_evidence` | 8,558 | 72.11% |
| `unsupported_inference` | 1,429 | 12.04% |
| `unresolved_reference` | 1,212 | 10.21% |
| `unsupported_question_form` | 674 | 5.68% |
| **Total** | **11,873** | **100%** |

Question-type detail:

- **What:** 5,819 questions; 5,106 insufficient-evidence abstentions and 713 unresolved-reference abstentions. This is the largest target for direct argument extraction and predicate matching.
- **Who:** 984 questions; 865 insufficient-evidence and 119 unresolved-reference abstentions.
- **Where:** 430 questions; 395 insufficient-evidence and 35 unresolved-reference abstentions.
- **When:** 736 questions; 636 insufficient-evidence and 100 unresolved-reference abstentions.
- **How:** 1,133 questions; 1,112 unsupported-inference abstentions. The current reasoner explicitly does not perform manner inference.
- **Why:** 187 questions; 182 unsupported-inference abstentions. The current reasoner explicitly does not perform causal inference.
- **Other:** 2,584 questions; 674 unsupported-question-form abstentions, alongside insufficient-evidence and unresolved-reference abstentions.

No wrong answers were produced because no answers were produced. That is safe behavior, but it does not satisfy the benchmark.

## Root-cause analysis

This run measures the current **graph-free compact-analyzer configuration**, not the full intended semantic stack.

1. The evaluator constructs `SharedSemanticSystemV1(analyzer)` without a `role_frames` model or a `sense_disambiguator`. The analyzer was exported with `graph=None`, so no Open English WordNet lexical graph was available at inference.
2. The meaning builder keeps event frames as candidates, participant semantic roles as unresolved, and claim status as hypothesized. The shared reasoner requires a selected event, a resolved predicate, resolved evidence-backed participant roles, and an asserted claim before it accepts a finding.
3. The passage reasoner requires those same selected/resolved semantic structures. With this configuration, it has no route to a supported answer. The all-abstain result is therefore primarily an integration/configuration failure, not a measurement of the best possible WISE capability.
4. The SQuAD adapter currently places each entire paragraph into one `utterance`. The transfer parser is sentence-oriented, while document composition expects caller-delimited utterances. Multi-sentence paragraphs therefore introduce a segmentation mismatch. The current report must be treated as a preliminary integration baseline until sentence boundaries and original character offsets are preserved.

## Next semantic improvements, in order

### P0 — Correct passage segmentation and offset preservation

Add sentence-level segmentation to the SQuAD adapter and preserve each sentence's exact `[start, end)` span in the original paragraph. Extend document composition and the passage reasoner to use those offsets rather than rebuilding text with newline separators. Add tests for abbreviations, quoted text, decimals, paragraph edges, and exact source-span round trips. Do not tune grammar or semantic thresholds against the hidden SQuAD test split.

### P1 — Run the actual lexical-semantic path

Load the pinned Open English WordNet graph and a SemCor-trained, calibrated `SparseSenseDisambiguator`. Keep the SemCor train/development/test document partitions separate. Pass the disambiguator through `SharedSemanticSystemV1` and report predicate-sense coverage, selected-sense precision, and abstention by lexical ambiguity before measuring QA.

### P2 — Add evidence-calibrated predicate-role selection

Train `PredicateRoleFrameLearner` only on the verified document-disjoint MASC-CONLL/CoNLL-2008 training partition. Add a separate selector calibrated on development data. A role may become resolved only when predicate-specific frame evidence is sufficiently supported and the selector meets a predeclared precision/coverage gate. Do not convert `nsubj`, `obj`, or `obl` directly into semantic roles such as agent, patient, or recipient.

### P3 — Improve reference resolution

The unresolved-reference status accounts for 1,212 questions. Add a separate coreference/bridging selector with document-level evidence and calibrated abstention. Candidate links must remain candidates until validated.

### P4 — Expand question interpretation

The current reasoner intentionally abstains on most `how` and `why` questions and does not recognize many other question forms. Add manner and causal inference only with explicit evidence structures and separate validation slices. Improve predicate matching beyond literal lemma overlap, with ambiguity and lexical substitution measured independently.

## Decision

Do not tune the parser from the current aggregate QA score. First fix sentence segmentation and connect the missing lexical-sense and predicate-role components. Then rerun the same validation split and compare answerable coverage, exact match, selective risk, evidence traceability, and per-question-type errors. The reserved SQuAD test split remains untouched.
