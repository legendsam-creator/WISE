# WISE-N v1.5 — linguistic structure and unfamiliar-domain transfer

**Status:** research implementation; the pinned external audit now separates morphology from learner-English grammar evidence.

## Motivation

The v1.4 language route uses a supervised contextual lexicon and a bounded English query grammar. It can learn new domain labels from examples, but it does not systematically normalize unseen inflected forms or record reusable grammatical structure from annotated language.

v1.5 adds a lightweight language-analysis layer without pretrained language models, embeddings, neural parameters, or large runtime dependencies.

## Implemented layers

1. **Inflectional morphology.** `MorphemeRuleLearner` learns suffix rewrites from annotated surface-form/lemma pairs. It retains competing candidates and exposes confidence/support so the caller can abstain when evidence is weak.
2. **Morpheme segmentation.** The analyzer emits lemma and observed inflectional morpheme segments, including spelling alternations such as `studies` → `study` + plural `-ies`. This is not character-level tokenization or phoneme recognition.
3. **Morphology-aware lexical grounding.** `MorphologyAwareLexicon` tries exact contextual grounding first. When exact grounding is absent, it tests learned lemma candidates against domain-specific lexical evidence. Conflicting senses remain unresolved.
4. **Lexical relations.** `LexicalRelationGraph` stores separately evidenced inflection, derivation, synonym, antonym, hypernym, hyponym, meronym, holonym, and etymological-origin edges. Etymology requires an explicit source URL. Spelling similarity never creates semantic or historical links automatically.
5. **Syntactic construction inventory.** `SyntacticConstructionMemory` learns counts for observed Universal Dependencies head/POS/relation patterns. This is an evidence inventory, not a dependency parser.
6. **TaskIR integration.** `LinguisticLogicInterpreter` feeds morphology-aware tokens into the existing v1.4 logic interpreter and preserves inferred lemma evidence in the shared `SemanticFrame`. Existing planning, read-only execution, independent evaluation, and verified-memory contracts remain unchanged.

## Unfamiliar-domain example

The tests teach domain-specific meanings for `airworthy`, `aerostat`, `service`, `certified`, and `crew`. They then interpret:

`List airworthy aerostats serviced by certified crews.`

Forms such as `aerostats` and `crews` can be normalized to a learned root when the morphology evidence supports it. The lexical layer must still have evidence for what those roots mean in the domain. This is generalisation across word forms, not inference of an entirely unknown concept.

## External linguistic evaluation

The audit uses two pinned Universal Dependencies sources because the learner-English dataset intentionally redacts its word forms.

### Morphology: English Web Treebank

- Repository: https://github.com/UniversalDependencies/UD_English-EWT
- Pinned revision: `491be069d36e378f67c29f183699eea88308ea42`
- Annotation/database license: CC BY-SA 4.0.
- Train/test are the published CoNLL-U splits. Rules are fitted only on train. Evaluation is restricted to alphabetic test tokens whose lemma is absent from the training lemmas.
- The underlying source texts come from multiple sources and retain their own rights. CI downloads them transiently and uploads aggregate metrics only; no sentence text or corpus files are committed or bundled.

### Learner grammar: English-ESL / Treebank of Learner English

- Repository: https://github.com/UniversalDependencies/UD_English-ESL
- Pinned revision: `c5a0fbc001a5582f2c5e4c26e9f22a060e277aca`
- Annotation license: CC BY-SA 4.0.
- The distributed annotation deliberately sets FORM and LEMMA to `_` because the underlying Cambridge Learner Corpus source texts are not included. It still provides UPOS, morphological features and dependency trees.
- WISE therefore uses this source only to learn syntax-construction patterns on the learner-English training split and measure held-out pattern coverage on its test split. It is not used for morphology.

The report distinguishes morphology coverage, selective accuracy and exact accuracy from learner-grammar construction coverage. Dependency-pattern coverage is not parsing accuracy. Neither corpus evaluates full natural-language instruction-to-TaskIR interpretation.

## Limitations

- Suffixal rewrites do not cover all English morphology, including suppletion, many irregular forms, allomorphy, compounding or every orthographic alternation.
- Word-family relations are not interchangeable: inflection, derivation, synonymy, antonymy, taxonomy and etymology are separate edge types.
- The external corpora do not provide a complete semantic ontology. New domain meanings still need lexical/relational evidence.
- Syntactic construction counts are not a full syntactic parser.
- No phoneme, grapheme-to-phoneme, stress or speech-recognition layer is implemented.
- This milestone does not establish unrestricted English understanding or open-domain reasoning.
- No GPU, TPU, pretrained model, embedding model or external LLM is required.

The v1.5 release gate is the full test suite plus the two-source external audit. Review both metric groups and the uploaded Actions report before interpreting this as validated language generalisation.

## Open English WordNet 2026 lexical-semantic layer

v1.5 also integrates the **core Open English WordNet 2026** release through its WN-LMF 1.5 XML export.

- Official release: https://github.com/globalwordnet/english-wordnet/releases/tag/2026-edition
- Release commit: 31eff7383c1e4e23e795047ee6ffa5299cc21155
- XML asset: https://github.com/globalwordnet/english-wordnet/releases/download/2026-edition/english-wordnet-2026.xml.gz
- SHA-256: 4be64823834af267cb311995bcd46fca7a64f1c7d5b5f21c3fd747f78b861c5c
- Published core inventory: 136,018 words, 107,535 synsets and 348,517 relations.
- License and attribution: Open English WordNet is released under CC BY 4.0; the release incorporates Princeton WordNet 3.1 material, so its applicable original license terms must also be respected. Cite the Open English WordNet contributors and Princeton WordNet 3.1.

The loader is standard-library-only and reads compressed XML incrementally. It retains lexical entries, multiword forms, pronunciation metadata, senses, synset definitions/examples and typed sense/synset relations. The graph preserves all senses of an ambiguous lemma. Gloss overlap can rank candidates, but its status explicitly says that it has not disambiguated the word. The 2026 exemplifies relation is represented as a sense-to-synset reference, matching the release format change.

The real-data CI gate downloads the pinned release, verifies the official asset checksum, parses it under a 2 GiB virtual-memory cap, checks the release inventory and dangling references, and uploads aggregate counts plus a fixed vocabulary probe only. The lexical database itself is not committed or bundled.

WordNet is a lexical resource, not a complete semantic ontology. It does not supply general historical etymology, prove domain-specific meanings, or replace contextual validation. A missing lemma remains missing; the system does not invent a sense from spelling similarity. The audit tests source fidelity and graph integrity, not end-to-end sentence understanding.
