# WISE-N v1.6 research plan — open-domain English, word senses and etymology

**Status:** research program. The first v1.6-B SemCor word-sense-selection prototype and document-held-out CI harness are implemented on `development`; its measured results and acceptance-gate status are produced by Actions. The parser, discourse/meaning graph and etymology layers remain research objectives.

## 1. What “unrestricted English understanding” can and cannot mean

No finite benchmark can prove that a system understands every possible English utterance. English is open-ended: new words and senses appear, sentences can be ambiguous, context can be missing, and speakers use idioms, fragments, irony, ellipsis and references to shared knowledge.

WISE will therefore target **open-domain English generalisation**, not claim literal unrestricted understanding. The claim must be tied to a named evaluation distribution, task, genre, coverage and error rate. Unknown or under-supported input must remain unresolved or trigger clarification; it must not be converted into a confident executable action.

The intended progression is:

1. Analyse a broad range of ordinary written English, not only a fixed command grammar.
2. Produce an explicit, inspectable meaning representation for supported utterances.
3. Preserve ambiguity and uncertainty when the evidence does not determine one reading.
4. Map to executable TaskIR only when the meaning and requested operation pass separate validation gates.
5. Report performance separately for new vocabulary, new syntax, new domains, discourse context and out-of-scope inputs.

This remains compatible with the project's current non-neural direction: no imported pretrained language model, embedding model, external LLM or GPU is required for the proposed first stages. It does not imply that a symbolic-only approach will necessarily reach human-level coverage.

## 2. Target architecture

The current v1.5 system has morphology rules, a lexical relation graph, WordNet sense candidates and a syntax-pattern inventory. The latter is not yet a syntactic parser, and the WordNet gloss-overlap function is a candidate-ranking heuristic rather than a validated word-sense disambiguator.

The next architecture should separate the following layers and make each one independently testable:

| Layer | Required capability | Output contract |
|---|---|---|
| Text and form analysis | Sentence boundaries, tokens, punctuation, multiword expressions, spelling variants and inflection | Token/form records with offsets and provenance |
| Morphology | Inflection, derivation, compounds, irregular forms and allomorphy | Candidate analyses; no form-similarity claims about meaning |
| Lexical knowledge | Lemmas, parts of speech, senses, definitions, examples and typed lexical relations | Multiple sense candidates with source IDs |
| Syntax | A real dependency/constituency analysis, including clause boundaries and grammatical functions | A parse tree with confidence and unresolved spans |
| Contextual sense selection | Use local context, syntax, predicate argument structure, selectional preferences and discourse context | Ranked sense candidates plus calibrated confidence and abstention |
| Compositional semantics | Events, participants, modifiers, scope, negation, quantifiers, tense/aspect, modality and speech acts | A non-executable utterance meaning graph |
| Discourse | Coreference, anaphora, ellipsis, turn context, quotation and topic continuity | Links to prior discourse entities with provenance |
| Etymology | Historically evidenced origins, borrowing paths, inheritance, cognates and semantic change | Source-backed historical claims, not inferred from modern spelling |

Create a versioned, non-executable representation such as `WISE.UtteranceMeaning.v1`. It should represent what an utterance says before the system decides what to do. An adapter may project a fully supported meaning into the existing `WISE.SemanticFrame` and TaskIR schemas. A word-sense guess, intent classification or partial parse must never be sufficient by itself to authorize execution.

## 3. Reliable contextual word-sense selection

### Data and baselines

- Use the reannotated [Global WordNet SemCor corpus](https://github.com/globalwordnet/semcor), whose sense labels are aligned to current Open English WordNet releases. Its README describes content-word annotations for lemma, POS and WordNet sense and identifies its CC BY 4.0 attribution requirements. It is derived from the Brown Corpus; review the underlying text/source terms before redistributing or bundling any sentence text.
- Keep the current [Open English WordNet 2026](https://github.com/globalwordnet/english-wordnet/releases/tag/2026-edition) inventory as the target sense identifier space.
- Evaluate on document-separated held-out material and, where source terms permit, independent all-words WSD test sets. Do not randomly split adjacent sentences from the same source document between training and test.
- Compare at least: most-frequent-sense, POS-filtered most-frequent-sense, current gloss-overlap ranking, and the improved WISE method. Publish per-POS, per-genre and seen/unseen-lemma results.

### Candidate scoring

Start with transparent, auditable evidence rather than a hidden score:
- compatibility between the candidate sense's definition/examples and the context;
- grammatical POS and morphology;
- dependency role and the governing predicate;
- observed predicate–argument and selectional-preference evidence;
- multiword-expression matches;
- discourse referents and prior turns, when available;
- source reliability and the amount of independent support.

Keep each feature contribution inspectable. Do not let WordNet synonymy or a shared spelling collapse distinct senses. Do not treat a gloss-overlap score as a probability unless it has been calibrated on held-out data.

### Acceptance gates

Report precision, recall, macro-F1, candidate ranking quality, calibration and a risk-versus-coverage curve. Report **selective precision and coverage together**: a system that answers only a few easy cases must not be described as generally reliable.

Provisional automatic-selection gate: at least 90% precision at 50% or greater coverage on a held-out all-words set, with no major POS/genre slice below 85% precision. These are proposed release thresholds, not current WISE results. They must be preregistered before the final test is run. When the gate is not met, preserve multiple candidates or abstain.


### Implemented symbolic role evidence and SemanticFrame bridge

The v1.6 WSD route now normalizes participant-role relations across both sense-level and synset-level WordNet edges, including inverse `involved_*` labels. A sentence participant is mapped to its available noun synset candidates rather than requiring the surface lemma to equal one lexical relation endpoint. Participant observations that have no matching role edge for any candidate sense are excluded from score normalization, so missing lexical links do not dilute supported evidence. Direct noun-synset matches retain full support; one-hop noun hypernyms contribute discounted 0.35 support and second-hop hypernyms contribute 0.18 support. Traversal is capped at two edges; the report separates second-hop matches so broader evidence can be audited. Development diagnostics report direct/hypernym coverage, candidate-score discrimination, top-1 changes and reciprocal-rank effects. This preserves ambiguity: a polysemous participant can support a role link, but its contribution is conservatively discounted.

The verb-frame extractor remains a bounded Penn-POS sequence heuristic. It now skips nominal complements of prepositions when selecting a likely subject head, distinguishes active subjects, passive patients and passive `by` agents, and records bounded prepositional, aspect, modality, polarity and particle cues. These are evidence hypotheses, not dependency arcs or a complete parse.

`SemanticFrame.from_word_sense_prediction` carries ranked synsets, status and calibrated acceptance metadata into `WISE.SemanticFrame.v1`. A WSD task is deliberately non-executable, including when it is accepted and carried through the UnifiedWISE SemanticFrame interface; the world task executor rejects it as evidence rather than an action. Raw model confidence is not promoted to frame confidence; callers must provide a calibrated confidence and an explicit acceptance threshold. The adapter derives acceptance only when calibrated confidence meets that threshold. Unaccepted predictions can be preserved as unresolved evidence.

The role index reports recognized and indexed relations by level, relation name and direction in the SemCor benchmark output. Role weights continue to be selected only on document-disjoint development data. No role or grammar feature is assumed beneficial until that ablation supports it.

## 4. General English syntax and meaning

The current construction inventory counts observed dependency patterns. It must not be described as a parser. Build and test a parser as a separate component.

- Train and evaluate on pinned Universal Dependencies English treebanks, beginning with [English Web Treebank](https://github.com/UniversalDependencies/UD_English-EWT) and adding other English genres and annotation sources after rights and compatibility review.
- Keep train, development and test splits separate by document/source.
- Report UAS, LAS, sentence-level exact match, token coverage, parser abstention and error slices for clause type, coordination, subordination, passives, questions, fragments and punctuation.
- Do not let success on one treebank stand in for all English. The UD English overview reports multiple English treebanks; the current EWT source itself is a finite collection of web genres, not a sample of every register or communicative setting.
- Add semantic roles and predicate frames only from traceable, versioned resources whose licenses have been checked for the intended use. VerbNet, FrameNet and PropBank are candidate resources, not approved bundled dependencies in this milestone.

The meaning layer must separately handle:
- who did what to whom, when, where, why and how;
- active/passive alternations and omitted arguments;
- negation and its scope;
- quantifiers, comparatives and superlatives;
- tense, aspect, modality, conditionals and counterfactuals;
- coordination, subordination and embedded clauses;
- idioms and multiword expressions;
- pronouns, coreference, quoted speech, ellipsis and conversational references.

For each phenomenon, include positive examples, minimal pairs and counterexamples. For instance, a negation test must distinguish “not every device passed” from “every device did not pass”; those are not interchangeable meanings.

## 5. General etymology as a sourced historical graph

WordNet is not a general etymological database. WISE must not infer historical origin from spelling, sound resemblance, a shared prefix or a semantic relation.

A candidate source is the English [Wiktionary dump](https://dumps.wikimedia.org/enwiktionary/) parsed using [Wiktextract](https://github.com/tatuylonen/wiktextract). Wiktextract exposes `etymology_text`, `etymology_links` and `etymology_templates`, which can help convert structured etymology templates into graph assertions. The parser code is MIT-licensed; that does **not** change the license of its Wiktionary-derived output. Wiktionary entry text is dual-licensed under CC BY-SA 4.0 and GFDL, and its copyright guidance warns that some embedded external material can have separate terms. Maintain attribution and revision provenance, filter entries with unclear source rights, and complete a separate distribution/license review before bundling derived data in a commercial release.

Use typed edges such as:
- `inherited_from` — historically inherited from an ancestral form;
- `borrowed_from` — borrowed from another language;
- `derived_from` — formed from an existing word or affix;
- `compound_of` — formed from multiple historical components;
- `calque_of` — translated component-by-component from another language;
- `cognate_with` — historically related, without asserting direct borrowing;
- `semantic_development_from` — documented change of meaning;
- `attested_in` — a dated form or sense supported by a cited source.

Each assertion must preserve the source page and revision, source language, target form/language, relation type, original template or text, any attestation/date, and review status. Distinguish a reconstructed proto-form (marked as reconstructed), a directly attested form, a proposed etymology and an uncertain derivation. Preserve multiple competing analyses rather than choosing one without evidence.

### Etymology acceptance gate

Build a manually reviewed gold set spanning inherited words, loans, compounds, derivations, calques, cognates, reconstructed forms and semantic changes. Measure edge-level precision and coverage separately by relation type. Require at least 95% precision for automatically asserted edges on the held-out gold set, complete source traceability for every edge, and zero invented or dangling references. When evidence is insufficient or sources disagree, store the competing claims or abstain. The coverage achieved at this precision must be published; do not hide low coverage.

## 6. Open-domain English evaluation

Build a separate, human-authored and human-reviewed instruction/meaning benchmark. It must not be generated solely from WISE's own grammar templates.

Hold out combinations across:
- domains and technical vocabularies;
- sentence structures and paraphrases;
- genre/register (conversation, email, prose, instructions, questions and fragments);
- ambiguous words and multiword expressions;
- coreference and multi-turn context;
- negation, quantification, temporal expressions and modality;
- misleading but plausible near-miss readings;
- unknown words and out-of-scope tasks.

Use at least two independent annotators for a meaningful subset, record disagreements and adjudicate gold meanings. Measure exact meaning-graph accuracy, semantic-role F1, sense-selection metrics, task accuracy where execution is appropriate, abstention coverage, selective risk, calibration and unsupported-action rate. Report every dimension separately, as well as an overall score.

A release claim must name the benchmark version, number of examples, source/genre distribution, annotation agreement, train/test separation, baseline scores, failure rate and coverage. No synthetic or template-only result can establish open-domain understanding.

## 7. Milestones and release gates

| Milestone | Deliverable | Exit condition |
|---|---|---|
| v1.6-A: evaluation foundation | Pinned sources, license/provenance manifest, independent test protocol and baselines | All inputs have documented source/version/rights; test split is frozen before model changes |
| v1.6-B: contextual WSD | Candidate scorer with syntax/context evidence and safe abstention | Meets the preregistered WSD precision/coverage gate and beats published baselines on held-out slices |
| v1.6-C: English parser | Real parser and parse-confidence contract | UAS/LAS and slice-level reports beat the selected non-neural baseline; no parser claim based on pattern coverage |
| v1.6-D: compositional meaning | `WISE.UtteranceMeaning.v1`, semantic roles and scope representation | Independently authored benchmark shows robust meaning analysis for the covered phenomena; unsupported meanings remain non-executable |
| v1.6-E: etymology graph | Source-backed historical relation importer and validator | Meets the 95% held-out precision gate, preserves alternatives and reports coverage |
| v1.6-F: integrated open-domain gate | End-to-end evaluation across genres, domains, discourse and out-of-scope cases | Full regression plus independent benchmark; no unsupported claims and no execution from uncertain frames |

## 8. Research integrity and project constraints

- No statement that WISE has unrestricted English understanding, reliable universal WSD or complete etymology until the corresponding independent gates pass.
- Keep candidate senses, selected senses, verified historical claims and executable meanings as distinct objects.
- Keep data provenance and license metadata attached to each imported resource and each derived relation.
- Do not bundle third-party text or databases just because a parsing tool is MIT-licensed.
- Preserve the v1.5 non-neural route and backward-compatible TaskIR. Any future model-based comparison must be separate, pinned, optional and explicitly approved.
- Report failed experiments, errors, memory, runtime, coverage and abstention. Do not adjust thresholds after observing the final test set.

### First v1.6-B implementation on the development branch

The initial non-neural prototype is in `wise_n/word_sense_v16.py` and `benchmarks/semcor_wsd_v16.py`. It uses the reannotated Global WordNet SemCor `oewn_key` layer aligned to OEWN synset IDs. Source documents are split deterministically into train/development/test partitions before fitting; all sentences from one Brown source document remain in one partition.

It compares most-frequent-sense, the existing gloss-overlap ranking, and a sparse contextual Naive Bayes scorer over local lemma/POS features. Confidence thresholds are chosen on development documents only, then applied unchanged to the held-out test documents. The report includes candidate coverage, top-1 accuracy, MRR, macro-F1, POS/genre slices, calibration, and selective precision/coverage. The model can abstain when it lacks a trained candidate.

This is an initial WSD research baseline, not reliable universal sense selection. SemCor text is fetched transiently in CI, and only aggregate metrics are uploaded; its CC BY 4.0 reannotation notice and underlying Princeton WordNet license are preserved, while source-text redistribution rights remain a separate review item.
