# WISE-N v1.6-B — SemCor contextual word-sense-selection prototype

**Status:** initial non-neural WSD prototype; the held-out CI report determines whether the current model meets its proposed acceptance threshold. This is not a claim of reliable word-sense selection across all English.

## Source and license

- Corpus: [Global WordNet SemCor](https://github.com/globalwordnet/semcor), a reannotated SemCor fork aligned to current Open English WordNet releases.
- Pinned repository revision: `8512d600358e22e383a777d22872b42f4487bcaf`.
- Format: Teanga YAML, one file per Brown Corpus source document; `oewn_key` is a sparse list of zero-based token-index / OEWN synset-ID pairs.
- Corpus license notice: CC BY 4.0 for the reannotation, with underlying Princeton WordNet license terms. Attribute both Princeton WordNet/SemCor contributors and the Open English WordNet team.
- The source says the text is a subset of the Brown Corpus. Do not treat the annotation license as blanket permission to redistribute all source text. CI processes the pinned corpus transiently and uploads aggregate metrics only.

## Implemented baseline

`wise_n/word_sense_v16.py` implements:
- Penn Treebank POS to OEWN POS mapping for nouns, verbs, adjectives and adverbs.
- Candidate generation from the current OEWN 2026 lexical graph. A gold label is eligible only when it is among the lemma/POS candidates; mismatches are reported as candidate-coverage failures.
- A most-frequent-sense (MFS) baseline.
- The existing WordNet gloss-overlap ranker, reported as a heuristic baseline rather than a probability.
- A transparent sparse Naive Bayes/log-odds context model over local lexical, positional, POS and skip-bigram features. It has no embedding, pretrained checkpoint or neural parameters.
- An experimental symbolic-context scorer with a separately weighted wider sentence window, shallow POS-derived subject/object/preposition/modifier hypotheses, and candidate-specific WordNet gloss plus discounted hypernym/instance-hypernym evidence. These syntactic templates are not a full dependency parse.
- A separate optional verb-role score matches observed subject/object/passive-agent/prepositional argument lemmas against OEWN 2026 sense-level role links (agent, undergoer, instrument, by_means_of, result, location, destination). Links are indexed once in reverse from participant-noun source sense to target verb sense. Exact argument lemmas are required; absent links contribute neutral zero evidence rather than a penalty. Its weight is ablated only on the document-held-out development selection partition and is kept at zero unless it does not reduce overall development accuracy.
- Separate train, development and test partitions assigned by stable SHA-256 hashes of source-document IDs. Sentences from one Brown document cannot leak between partitions.
- Confidence threshold selection on the development split only. The frozen test split is never used to select the threshold.
- Explicit abstention when there is no candidate or no learned evidence for the lemma/POS.

The output prediction is a lexical result only. It is not executable TaskIR and does not authorize an action.

## Tokenisation and linguistic-skill boundary

The v1.5 EnglishLinguisticAnalyzer tokenises raw text with the regular-expression TOKEN_RE scanner in wise_n/lexical.py, then applies learned suffix-to-lemma rules and lexical evidence. This is a lightweight word-boundary scanner, not a full tokenizer or POS tagger.

The v1.6 SemCor benchmark does not invoke that analyzer or retokenise raw sentences. The corpus supplies aligned token-level lemmas and Penn POS arrays; the sparse oewn_key labels refer to those existing token indices. The benchmark's selective YAML loader reads only these fields.

The v1.5 parse_conllu function reads already annotated CoNLL-U tokens, including HEAD and DEPREL, while SyntacticConstructionMemory counts observed head/POS/relation patterns. It learns an inventory from annotated dependency trees; it does not produce dependency parses. The v1.6 WSD scorer does not consume that inventory or CoNLL-U arcs. Its verb-role features are inferred from nearby lemma/POS sequences, so they remain hypotheses rather than gold or parser-generated dependencies. The bounded frame scanner records up to three nearby prepositional arguments, but does not claim syntactic attachment. A real parser and a tested dependency-to-WSD adapter remain separate work.

## Metrics

The report includes document and annotation counts, target-synset candidate coverage, seen/unseen lemma/POS counts, top-1 accuracy, macro-F1, mean reciprocal rank, POS/genre slices, expected calibration error, and selective precision/coverage after development-only threshold selection.

The proposed WSD release gate remains at least 90% precision at 50% coverage, measured on held-out data. It is reported honestly as met or not met; the CI integrity test does not force an artificially high score. A result below the gate means the prototype remains research-only.

## Role-relation evidence boundary

The role score is a small lexical lookup channel, not a learned parser or neural semantic-role labeler. It uses the noun-participant-to-verb direction of OEWN sense relations, exact normalized lemmas, and conservative preposition-to-role hypotheses. It cannot prove that a nearby noun is syntactically attached to the target verb. The ablation report records whether the channel was selected; if development evidence does not justify it, the selected weight remains zero.

## Limitations

- SemCor is a finite Brown Corpus sample and is not representative of all English domains, dialects, conversational speech or modern technical text.
- This stage predicts annotated content-word senses. It does not understand complete sentences or resolve discourse/coreference.
- The model's syntactic evidence is a set of conservative POS-derived relation hypotheses, not a full syntactic parser or discourse model.
- WordNet candidate coverage is not guaranteed for every SemCor label. Missing target synsets are reported, not silently mapped.
- Gloss overlap is not calibrated. Sparse Naive Bayes is a baseline, not a universal or human-level disambiguator.
- No corpus sentence text or raw dataset file is committed or uploaded.

## Reproduction

Install the ordinary WISE requirements and `requirements-wsd.txt`, then run:

```bash
python -m benchmarks.semcor_wsd_v16 \
  --semcor-root /path/to/semcor/data \
  --wordnet /path/to/english-wordnet-2026.xml.gz \
  --output results/wise_v16_semcor_wsd_report.json
```

### Accelerated SemCor parsing

The benchmark selects PyYAML `CSafeLoader` (LibYAML C implementation) when available, retaining `SafeLoader` as a safe fallback. The original profiling run showed 161.5 seconds spent parsing 352 files with the pure-Python loader, versus 14.4 seconds for WordNet load, fitting and all prediction/metric passes combined. The selected loader is printed in CI and recorded in the JSON report.

### Selective YAML field construction

The benchmark now uses a custom safe PyYAML loader that constructs only the `lemmas`, `pos`, and `oewn_key` layers. It skips materializing raw text, paragraph metadata, and token-offset lists, which are irrelevant to lexical WSD. The C-backed loader remains preferred, with a pure-Python safe fallback. The WSD parser no longer requires token offsets because they are not used in its feature extraction.