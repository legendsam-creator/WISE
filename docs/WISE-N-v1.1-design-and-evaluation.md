# WISE-N v1.1 — real-language sparse learning

## Objective

Test whether WISE can acquire task labels and contextual slot meanings from independently authored and localized natural-language examples, generalize to the official held-out split, and retain earlier knowledge after incremental updates—without adding a neural model.

This gate moves beyond the project-authored controlled-English prompts in v1.0. It does not claim that one dataset represents unrestricted language or general intelligence.

## Primary dataset

- Dataset: AmazonScience **MASSIVE 1.1**
- Pinned dataset revision: \`94958ebe4ab780f71b185b8be505c1ef8e60dbd2\`
- Licence: CC BY 4.0; attribution and the dataset paper are recorded in the benchmark report.
- Locales: \`en-US\` and \`sw-KE\`.
- Fields used: \`utt\`, \`intent\`, \`scenario\`, and \`annot_utt\`.
- Official train, validation, and test partitions are kept separate.
- The benchmark downloads Parquet files from the pinned Hugging Face revision. It does not commit the dataset itself.

MASSIVE is a parallel, professionally localized voice-assistant NLU dataset. It covers 18 domains, 60 intents, 55 slot types and 52 languages. This gives WISE real English and Kenyan Swahili data, but its single-turn assistant-command distribution is a limitation; it is not open-domain dialogue.

## Learning method

The new v1.1 route is an incremental, non-neural sparse label memory:

- Unicode-aware word unigrams and ordered word bigrams.
- Character 3-grams and 4-grams to share evidence between related forms and handle some unseen spellings.
- Per-label feature counters, class counts, and inverse-document-frequency weights computed from per-example document frequency.
- TF-IDF cosine similarity between an instruction and each label prototype.
- Incremental updates add counts to existing state; they do not reset or retrain a neural network.
- An evidence and margin threshold permits abstention.

The label inventory is open: labels are strings supplied by training observations, not a predefined WISE ontology. The core module uses only the Python standard library. The evaluation-only Parquet reader is isolated behind \`requirements-benchmark.txt\`.

The model has zero neural weights, zero embeddings, no pretrained checkpoint, and no external LLM. Its learned state is explicit sparse counts; these are still learned statistical values and must be included in memory measurements.

## Evaluations

1. **Intent generalisation:** train on the official training split and evaluate the official validation and test splits separately, reporting accuracy, macro-F1, coverage and selective accuracy.
2. **Slot-context classification:** use the dataset's gold span markers only to isolate each entity phrase. Train on phrase plus left/right raw sentence context; evaluate slot-type prediction on unseen utterance spans. This is not end-to-end span detection, and the report names it accordingly.
3. **Contextual ambiguity:** measure the subset of test slot values that appeared with multiple slot labels during training. Report subset size and accuracy separately.
4. **Unseen vocabulary:** report the test-token OOV rate against the training word vocabulary. Character n-grams may share evidence with unseen words; they do not create a pretrained language vocabulary.
5. **Continual learning:** train each learner on a stratified 60% first portion of the official training data, record held-out test scores, add the remaining 40% incrementally, then evaluate the same held-out test rows again.
6. **Cross-lingual diagnostic:** train English intent memory and evaluate it on Kenyan Swahili test data. This is reported separately from each locale's supervised result and is not a release threshold.
7. **Baselines:** compare intent and slot predictions against train-only majority-label baselines on validation and test splits.
8. **Resource accounting:** report sparse vocabulary, stored count entries, serialized state bytes, process RSS and neural-weight count.

## Falsification and interpretation

- Compare against a train-only majority-label baseline. Also compare raw candidate accuracy, abstention coverage and selective accuracy. High selective accuracy with very low coverage is not a general solution.
- Report results by domain, not only one aggregate score.
- The gold-span slot task does not measure boundary detection; it isolates slot type and context disambiguation.
- MASSIVE is translated/localized from an English source. English-to-Swahili transfer is informative but not equivalent to independent cross-cultural or open-domain language learning.
- The benchmark is a real-language evaluation, not proof of broad reasoning or general intelligence.
- No success threshold is pre-claimed. Actual scores must be generated from the pinned files and inspected before merging.

## Reproduction

\`\`\`bash
python -m pip install -r requirements.txt
python -m pytest -q
python -m pip install -r requirements-benchmark.txt
python -m benchmarks.massive_v11_benchmark
\`\`\`

The CI job uploads \`results/massive_v11_report.json\` as an artifact. Dataset downloads are cached outside the repository; no corpus files are committed.
