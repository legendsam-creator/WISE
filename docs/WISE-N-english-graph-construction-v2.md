# WISE raw-English meaning graph construction v2

**Status:** research implementation. This constructs a provisional, evidence-carrying graph from ordinary English text. It is not a complete English parser, calibrated semantic-role labeler, or unrestricted language-understanding system.

## 1. Public entry point

```python
from wise_n import (
    EnglishLinguisticTransfer,
    PredicateRoleFrameLearner,
    WordNetLexicalGraph,
    build_utterance_meaning_v2,
)

wordnet = WordNetLexicalGraph.from_gwn_lmf("english-wordnet-2026.xml.gz")
analyzer = EnglishLinguisticTransfer(graph=wordnet).fit(ud_english_train_sentences)

# Optional: train only on the human-annotated MASC training-document split.
role_frames = PredicateRoleFrameLearner(min_support_documents=2)
role_frames.fit_gold_sentences(masc_training_sentences)

meaning = build_utterance_meaning_v2(
    "Nora repaired the engine with a compact tool.",
    analyzer,
    role_frames=role_frames,
)
```

The function returns the existing `WISE.UtteranceMeaning.v1` contract. The implementation is in `wise_n/english_meaning_graph_v2.py`. When a SemCor-trained `SparseSenseDisambiguator` and development-selected parameters are supplied, it adds contextual sense candidates without selecting one.

## 2. Graph construction stages

1. **Token and morphology evidence.** Each supported content token retains its exact source span, surface form, lemma hypothesis, POS hypothesis and morphology evidence from `EnglishLinguisticTransfer`. If morphology is ambiguous, the analyzer preserves the surface form.
2. **Lexical sense candidates.** Open English WordNet supplies POS-compatible synsets and gloss/context-overlap rankings. All candidate senses remain visible. Gloss overlap is not treated as calibrated probability and does not select a sense.
3. **Lexical relation candidates.** Synset/sense relations such as hypernymy and other OEWN edges are projected as `SemanticRelation` candidates with source-version and edge provenance. The link from a word occurrence to a possible synset is itself marked `hypothesized`. A trained SemCor `SparseSenseDisambiguator` can add a second contextual ranking with independent evidence IDs; its per-lemma sparse log-odds scores are recorded as raw ranking evidence, not calibrated probabilities.
4. **Predicate and event anchors.** VERB tokens become predicate anchors. Copular constructions are anchored on their predicative noun/adjective complement while the AUX head supplies local tense/scope evidence. One event candidate is built per supported predicate head.
5. **Grammatical argument hypotheses.** Subject, object and oblique attachments come from the bounded transfer analyzer. The grammatical dependency label is stored separately from semantic roles. Copular attributes and coordination hypotheses retain their source labels.
6. **Predicate-specific role proposals.** A `PredicateRoleFrameLearner` can learn roleset-specific labels from the MASC training split. It keys evidence by predicate lemma, dependency relation and participant POS, and requires support across multiple documents. It does not equate PropBank `ARG0` with agent or `ARG1` with patient.
7. **WordNet semantic-role proposals.** When OEWN contains `involved_agent`, `involved_patient`, `involved_instrument`, location or related links, the builder matches compatible syntactic hypotheses against bounded verb/noun synset lineages. It emits candidate role edges only; unresolved senses cannot become accepted roles.
8. **Scope and uncertainty.** A small local pattern pass preserves nearby negation and modality as scope hypotheses. It does not claim to solve long-distance negation, quantifier scope, embedded-clause scope or counterfactual interpretation.

## 3. Safety and verification contract

The builder never writes to the world and returns the non-executable `UtteranceMeaning.v1` graph. In particular:

- No noun or verb with an unknown lemma is assigned a dictionary meaning from spelling.
- No unresolved lexical sense is selected by WordNet gloss overlap alone.
- No grammatical subject is automatically converted into an agent.
- No PropBank role is generalized across unrelated predicates.
- No WordNet relation candidate is promoted to an asserted fact.
- All automatically generated semantic and lexical relation edges are marked `hypothesized`.
- A rulebook reasoner therefore cannot consume these candidates as truth-bearing facts under the existing projection policy.

Human-validated and calibrated components may later promote selected evidence under a separately versioned decision contract. This milestone does not change `SemanticFrame.v1`, `UnifiedWISE` or `WorldTaskExecutor`.

## 4. Predicate-specific role learning

`PredicateRoleFrameLearner` is trained from MASC-CONLL/CoNLL-2008 gold predicate frames. It uses the training-document split only. Candidate labels retain the complete roleset, for example `repair.01:ARG1`, rather than assuming an argument number has one universal meaning. Candidate support counts and independent-document support are retained in evidence. A role with insufficient document support is not proposed. A predicate lemma absent from training yields abstention from this frame learner.

The independent OEWN role-link path is separate. Its coarse candidate labels (agent, patient, instrument, source, destination, location and result) are conditioned on lexical sense candidates and syntactic compatibility. These are not asserted roles and can be wrong when the sense or attachment is wrong.

## 5. Human-authored evaluation

The new benchmark `benchmarks/english_meaning_graph_eval_v1.py` reads three temporary, pinned sources:

- **MASC-CONLL / CoNLL-2008:** human-annotated predicate anchors, argument spans, syntactic dependency labels and predicate-specific PropBank/NomBank role labels. A stable SHA-256 split assigns whole source documents to 70% train, 15% validation and 15% test. The role-frame learner sees the training documents only. Test metrics separately report predicate anchors, argument attachment and exact predicate-specific role-candidate coverage.
- **SemCor / Global WordNet reannotation:** lexical-sense labels only. Whole Brown documents are split independently. The benchmark fits WISE's sparse contextual sense model on SemCor training documents, selects a small set of parameters on development documents, and tests on untouched documents. It reports candidate coverage, top-1 accuracy, MRR, abstention and unseen-lemma performance separately from the OEWN gloss-overlap baseline. These labels are never reported as semantic-role gold.
  - Training documents are streamed one at a time into the sparse learner. The loader retains only development/test examples and a compact train-lemma set; it does not hold the full training example feature tuples in memory during fitting. Repeated immutable context features are interned and shared with the model's sparse counters.
- **Universal Dependencies English Web Treebank:** the pinned training split fits morphology, POS and predicate-argument transfer patterns. MASC and SemCor test examples do not train the analyzer.

The benchmark reports precision, recall, F1, coverage and resource usage. It also reports unseen predicate-lemma abstention rather than filling missing frames with guesses. On the MASC graph-construction test, the SemCor-trained lexical model may contribute only sense candidates; it never sees MASC gold roles or MASC test annotations. Corpus sentences, full document IDs and annotation files are not committed or uploaded. CI artifacts contain aggregate metrics, hashes, archive inventories and opaque counts only.

## 6. What the evaluation does and does not show

MASC tests whether the graph constructor recovers human-annotated predicate anchors, participant attachments and predicate-specific role candidates on held-out documents. SemCor tests contextual lexical-sense ranking against human labels. Neither corpus covers every English genre, dialect, discourse structure or domain.

The test set is not used to set training rules. The benchmark is a realistic, finite evaluation, not proof of generality. It cannot establish that the system understands an arbitrary unfamiliar word without evidence. The separate unfamiliar-concept tests demonstrate only that, once a reviewed graph supplies relationships such as `zorbit subclass_of mammal` and `mammal subclass_of animal`, the rule engine can derive the consequences licensed by the taxonomy rules.

## 7. Known limitations and next work

- The transfer component is a bounded shallow analyzer, not a full dependency parser. Exact offsets that cannot be aligned are omitted from exact attachment scoring.
- Entity spans are currently token-level hypotheses, not full noun-phrase or named-entity resolution.
- Pronoun/coreference and cross-sentence discourse linking are not solved.
- Multiword predicates, idioms, ellipsis, questions, coordination and subordination need broader source-backed annotation and separate evaluation slices.
- WordNet gloss overlap and sparse contextual scores are candidate-ranking signals, not calibrated probabilities. The contextual model cannot choose a sense for a lemma with no training sense counts; the builder preserves its abstention and keeps WordNet evidence separate.
- The PropBank frame memory abstains on unseen predicate lemmas. A safe zero-shot semantic-role generalizer remains an open research objective.
- Local scope rules do not resolve quantifier scope or long-distance negation.
- MASC annotation rights and underlying text rights must be reviewed separately before any redistribution. The current CI workflow fetches data transiently and publishes aggregate metrics only.

Do not promote the builder to a trusted parser until an independently reviewed test set shows the required precision/coverage and calibration, with explicit error slices for passive voice, argument swaps, PP attachment, copulas, coordinated clauses, negation scope and unseen predicates.


## 8. Evidence-layer contract

The graph's evidence records are not decorative metadata. They link a claim to its source and to the text or training annotation supporting it.

- Each token-level candidate records its own evidence IDs. A word occurrence and a proposed lexical sense are separate claims: token evidence proves the occurrence, while a WordNet or SemCor model evidence record supports the specific sense proposal. Evidence identity includes the exact source-token span, so repeated occurrences of the same word in one utterance cannot collide or share occurrence evidence.
- Each graph records a deterministic fingerprint of the complete fitted linguistic-transfer state: morphology suffix rewrites and exact-form mappings, POS/lemma counts, dependency-edge counts, verb-frame statistics, training sentence/token counts and the WordNet release. When a SemCor model is supplied, its fingerprint covers the complete sparse scorer state, including per-sense features, document frequencies, genre-conditioned counts, vocabulary, training keys and model parameters. These snapshots are computed once per fitted model, cached for reuse across sentences, and invalidated when the model is refitted. They are model-state references, not claims that corpus sentences are embedded in the graph.
- The schema validates evidence IDs inside nested mention and predicate candidates, as well as on the containing nodes and relations. Missing candidate evidence references reject the graph. Candidate evidence survives JSON serialization and revalidation.
- Automatically generated WordNet, SemCor and PropBank/NomBank relationships remain hypothesized. Evidence explains why a candidate was proposed; it does not itself turn a proposal into an accepted fact.
- Human role-frame candidates include opaque fingerprints for each independent supporting training document. They are linked to the current candidate relation alongside the current sentence's syntactic evidence. Gold MASC source references also use opaque document/sentence fingerprints. Raw document IDs and training sentences are not included in these graph references.
- The rule projection retains the original MeaningEvidence objects, source relations, confidence fields, evidence IDs and proof chains. Derived facts carry evidence collected recursively from their premises.
- Every reasoning result includes the version and SHA-256 fingerprint of the exact loaded English rule pack. This distinguishes conclusions produced by different saved-rule revisions even when the sentence and source evidence are unchanged.
- Evidence audits report input assertions, derived conclusions and the evidence supporting those derived conclusions as separate quantities. They also report derived conclusions without evidence; the promotion gate expects that count to remain zero. WordNet role links and synset hypernym lineages are indexed and cached per immutable WordNet graph so thousands of utterances reuse the same lexical evidence index.
- A relation cannot enter truth-bearing inference without an asserted or inferred claim status, a supported relation policy and at least one valid evidence reference.
- A semantic-role fact additionally requires a selected event, an asserted/inferred event claim, event-level evidence and participant-role evidence. Selected by itself is insufficient.
- Grammatical relations remain a separate syntax layer. They may support statements about grammatical attachment, but are never converted to agent, patient or other semantic roles by a generic subject/object rule.
- The reasoning result includes an evidence audit: total and referenced evidence, source/kind counts, evidence supporting truth-bearing facts, evidence attached to candidate claims and orphan evidence IDs.

No numerical confidence is manufactured by the evidence aggregator. Source confidences and raw model ranking scores remain distinguishable; the rule reasoner does not calibrate them or average them. An inferred result retains its original supporting records and logical proof. It still cannot execute a task.


## 9. Evaluation resource reporting

The benchmark records peak resident memory after MASC archive load, SemCor split load, WordNet/UD load, SemCor model fit, MASC graph evaluation and SemCor held-out scoring. This makes it possible to identify which stage dominates the memory budget rather than reporting only a single maximum. The training stream and string interning are specifically intended to reduce the SemCor fitting peak; promotion requires the measured peak to be appropriate for the intended deployment hardware.
