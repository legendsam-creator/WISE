# WISE-N v1.5 — linguistic structure and unfamiliar-domain transfer

**Status:** research implementation; external evaluation runs in the v1.5 Actions workflow.

## Motivation

The v1.4 language route uses a supervised contextual lexicon and a deliberately bounded English query grammar. It can learn new domain labels from examples, but it does not systematically normalize inflected forms, expose morphological structure, or record grammar patterns from annotated language.

v1.5 adds a language-analysis layer without pretrained language models, embeddings, neural parameters, or large runtime dependencies.

## Implemented layers

1. **Inflectional morphology.** \`MorphemeRuleLearner\` learns suffix rewrites from annotated surface-form/lemma pairs. It preserves competing lemma candidates and abstains when no rule has adequate support and margin.
2. **Morpheme segmentation.** The analyzer emits the lemma plus the observed inflectional morpheme and its spelling alternation (for example, \`studies\` with \`-ies\` mapping to lemma ending \`-y\`). This is not character-level tokenization or phoneme recognition.
3. **Morphology-aware lexical grounding.** \`MorphologyAwareLexicon\` tries exact contextual grounding first. Only when exact grounding fails does it test learned inflectional lemma candidates against domain-specific lexical evidence. If candidates resolve to conflicting concepts, it abstains.
4. **Lexical relations.** \`LexicalRelationGraph\` stores separately evidenced inflection, derivation, synonym, antonym, hypernym, hyponym, meronym, holonym, and etymological-origin edges. Etymology requires an explicit source URL. Orthographic similarity never creates semantic or historical edges automatically.
5. **Syntactic construction inventory.** \`SyntacticConstructionMemory\` learns counts for observed Universal Dependencies head/POS/relation patterns. This inventory records grammar evidence; it is not itself a dependency parser.
6. **TaskIR integration.** \`LinguisticLogicInterpreter\` feeds morphology-aware tokens into the existing v1.4 logic interpreter and preserves inferred lemma evidence in the shared \`SemanticFrame\`. Existing planning, read-only execution, independent evaluation, and verified memory contracts remain unchanged.

## Unfamiliar-domain example

The test learns domain-specific meanings for \`airworthy\`, \`aerostat\`, \`service\`, \`certified\`, and \`crew\`. The instruction uses inflected forms not directly entered into the domain lexicon:

\`List airworthy aerostats serviced by certified crews.\`

The morphology layer can map \`aerostats\` to the learned lemma \`aerostat\`, \`serviced\` to \`service\`, and \`crews\` to \`crew\` when supported by learned suffix rules. The lexical layer still needs evidence for what those lemmas mean in the new domain. Thus the system generalizes word form, not an unobserved domain concept.

## External corpus protocol

The CI audit uses the Universal Dependencies English-ESL treebank at commit:

\`c5a0fbc001a5582f2c5e4c26e9f22a060e277aca\`

Repository: https://github.com/UniversalDependencies/UD_English-ESL

License reported by the repository: CC BY-SA 4.0. The workflow downloads only the train and test CoNLL-U files; it fits morphology and syntax counts on train and evaluates lemma rules on held-out test tokens whose lemmas were not observed in training. It uploads aggregate metrics only, not the sentence corpus.

Metrics include unseen-lemma morphology coverage, accuracy among accepted predictions, accuracy over all eligible cases, and held-out coverage of dependency patterns learned from training. Dependency-pattern coverage is not parsing accuracy. Any redistributed corpus-derived data must respect the treebank's attribution/share-alike terms.

## Important boundaries

- Suffixal rules do not cover all English morphology, including suppletion, many irregular forms, and allomorphy.
- Word-family relations are not interchangeable: inflection, derivation, synonymy, antonymy, taxonomy, and etymology are distinct edge types.
- The treebank does not provide a full semantic ontology. Domain meanings still require explicit lexical or relational evidence.
- A syntactic construction inventory is not a full syntactic parser.
- This milestone does not establish unrestricted English understanding or open-domain reasoning.
- No GPU, TPU, pretrained model, or neural parameter is required.
