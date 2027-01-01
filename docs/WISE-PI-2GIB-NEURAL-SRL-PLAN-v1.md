# WISE: 2 GiB Raspberry Pi intelligence target and compact neural SRL plan

**Status:** research design gate; not a claim of frontier parity or a deployable release.
**Branch:** `research/pi-2gib-neural-srl-design-v1`
**Baseline:** `research/grammar-chart-parser-v1`
**Primary deployment constraint:** Raspberry Pi with 2 GiB installed RAM; local inference; no mandatory cloud inference or third-party LLM service.

## 1. Product-level objective

WISE is intended to become a broadly capable artificial intelligence whose inference system can run locally on a Raspberry Pi with 2 GiB RAM. Frontier-level intelligence is the research target, not an achieved result. Every proposed capability must be measured against strong external baselines and held-out tasks. A compact model size, high benchmark score on one corpus, or successful Raspberry Pi launch is not evidence of frontier-level general intelligence.

Kaggle GPU/TPU resources may be used for optional training and experiments. The deployed system must not require Kaggle, a remote model API, or cloud inference to understand or solve tasks.

## 2. Engineering constraints and provisional budgets

The 2 GiB figure is installed physical RAM, not an allowance for the model alone. Linux, services, file cache, runtime, knowledge retrieval, and reasoning all share it.

Initial engineering gates (to be measured on actual target hardware):

| Resource | Initial target |
|---|---:|
| WISE process steady-state RSS | <= 384 MiB |
| WISE process peak RSS during inference | <= 512 MiB |
| Model weights on disk | <= 100 MiB for first compact encoder |
| Inference batch size | 1 |
| Maximum encoder sequence | 128 wordpieces initially |
| Concurrent model instances | 1 |
| Inference device | CPU |
| Required network access at inference | none |
| Cloud dependency | none |

These are conservative project targets, not measured results. If a component exceeds them, profile and redesign it rather than silently increasing the budget. Measure cold start, warm latency, peak RSS, CPU time, model file size, and energy where hardware instrumentation permits.

## 3. Architectural direction

Use a hybrid system. Do not attempt to place a frontier-scale dense language model inside 2 GiB.

1. **Compact learned language encoder:** contextual token representations for lexical ambiguity, predicate/argument context, and generalization beyond memorized strings.
2. **Small task-specific heads:** predicate-conditioned span boundary and semantic-role scoring. Avoid a separate large classifier per role.
3. **Symbolic reasoning fabric:** grammar, typed semantic frames, constraints, deterministic algorithms, and explicit operator composition.
4. **Externalized knowledge fabric:** indexed documents, vocabulary/ontology, and reusable learned facts stored outside model weights. Retrieve only relevant slices.
5. **Adaptive computation:** cheap first pass; invoke deeper symbolic or neural processing only when needed; stop when evidence is sufficient or abstain.
6. **Independent verification:** validate proposed interpretations and operations before acceptance. Classification must never directly execute an action.
7. **Incremental learning:** store validated updates as compact, inspectable data; do not require full model retraining for every new fact.

The encoder proposes contextual evidence. WISE's symbolic layer represents, checks, and composes that evidence. The verifier controls acceptance. This division is a hypothesis to test, not an assumption that symbolic reasoning automatically supplies missing knowledge.

## 4. First neural experiment: predicate-conditioned semantic roles

### Why this experiment

The current parser-discovered role experiments expose a severe failure mode: high negative-candidate accuracy but very low exact role-span precision. In the eight-document exact-Viterbi run, exact role-span F1 was 2.89% (1.51% precision, 33.46% recall). Scaling the same Naive Bayes model is not justified.

### Candidate model

Start with a compact encoder in the MiniLM class (approximately 20–25 million parameters; exact checkpoint, tokenizer, license, and model card must be verified before use). Fine-tune a small predicate-conditioned span scorer:

- Encode the sentence once.
- Represent the predicate token from its contextual hidden state.
- Score candidate argument spans using start, end, pooled-span, and predicate representations.
- Predict PropBank/NomBank roles plus an explicit NO_ROLE outcome.
- Train with deterministic negative sampling and class-aware loss; report the sampling policy.
- Keep the output as ranked hypotheses. No uncalibrated score may be auto-accepted.
- Convert the final model to a CPU-friendly ONNX representation and evaluate dynamic INT8 quantization. Quantization is accepted only if quality degradation is measured and bounded.

Do not add a large generative decoder. Do not use a general-purpose cloud LLM as a hidden inference dependency.

### Data and leakage controls

- Begin with the existing MASC-CONLL / CoNLL-2008 predicate-argument annotations.
- Preserve document-level train/validation/test separation. The existing 603-sentence test partition remains sealed.
- Use the same six validation documents for comparisons with prior baselines where the data protocol is identical.
- Do not tune thresholds, epochs, or architecture against the reserved test partition.
- MASC POS tags may be used only where explicitly declared. The first experiment is not raw-text end-to-end if it depends on gold POS.
- SemCor is sense-annotated, not a substitute for direct semantic-role labels.
- Add other human-annotated SRL corpora only after confirming license, annotation compatibility, and document identity. Never merge overlapping or derived copies across splits.

### Required evaluation

Report, at minimum:

- Predicate detection precision, recall, and F1.
- Candidate coverage upper bound.
- Exact predicate-role-span precision, recall, and F1.
- Per-role precision, recall, F1, and support.
- NO_ROLE false-positive rate and predicted-span/gold-span ratio.
- Seen versus unseen predicate lemmas and contexts.
- Calibration/error curves and abstention coverage-risk curve.
- Document-level results, not only pooled averages.
- Training/inference runtime, peak RSS, checkpoint size, and quantized-vs-float quality.

Compare against the existing Naive Bayes and grammar/exact-Viterbi baselines on identical splits and candidate conditions. A model is not an improvement if recall rises only by flooding the output with false spans.

## 5. Training and deployment split

### Training

Use Kaggle GPU as the initial accelerator for neural experiments. Start with a single GPU and mixed precision only after checking numerical stability. A TPU is not required for this architecture; test TPU only if a concrete training bottleneck and compatible implementation justify it.

Kaggle is an optional training environment. Pin package versions, record the exact dataset/checkpoint revisions, save seeds and configuration, and export a self-contained inference artifact. Do not claim a Kaggle run until its logs and artifacts have been inspected.

### Raspberry Pi inference

The deployment path must be CPU-only and offline:

1. Load one quantized encoder instance.
2. Use bounded sequence length and batch size 1.
3. Keep knowledge indexes on disk and retrieve only relevant records.
4. Run symbolic parsing/verification with explicit time and memory budgets.
5. Release intermediate tensors and caches after each request.
6. If the model cannot fit the measured budget, reduce architecture or use sparse/on-demand components; do not assume swap makes it acceptable.

Test on the actual 2 GiB Pi. A desktop simulation is only a preliminary profile.

## 6. Promotion gates

1. **Reproducibility:** same split, fixed seeds, complete run metadata, and reproducible artifact.
2. **Quality:** beat the strongest relevant baseline on exact role-span F1 without unacceptable precision collapse; improve rare-role coverage.
3. **Generalization:** maintain performance on unseen document sources and predicate contexts.
4. **Reliability:** calibration and abstention must improve or remain defensible; no silent auto-acceptance.
5. **Efficiency:** meet measured 2 GiB Pi budgets for peak RSS, latency, and offline operation.
6. **Integration:** only after all gates, connect predictions to the shared semantic-frame interface behind verification.

Failure at any gate is recorded as a useful negative result. No test-set tuning and no promotion based on a single aggregate score.

## 7. Current known baseline and next actions

The current eight-document exact-Viterbi validation result is 12,045 predicted role spans against 544 gold spans; exact precision 1.51%, recall 33.46%, F1 2.89%. This is a rejected role model, not a deployable capability. The parser completed 107/148 validation sentences. The reserved 603-sentence test partition was not evaluated.

Next implementation sequence:

1. Add a compact neural SRL training/evaluation implementation that consumes the existing parsed corpus format and reproduces document splits.
2. Add a Kaggle GPU notebook that obtains the licensed dataset from a user-provided Kaggle input, trains, evaluates, and exports the artifact. It must not redistribute source annotations.
3. Add CPU/ONNX INT8 inference and memory profiling.
4. Run the neural model against the exact same validation documents and report every required metric.
5. Only then decide whether the encoder/head design deserves Pi deployment work.

## 8. Explicit non-goals

- No claim that 2 GiB alone guarantees frontier-level intelligence.
- No mandatory cloud inference or remote API.
- No giant dense model loaded on the Pi.
- No TPU-first development.
- No weakening abstention thresholds to inflate coverage.
- No use of reserved test documents for training, tuning, or model selection.
- No semantic-role prediction directly triggering execution.
