"""Training-example contracts built only from labelled or sourced evidence.

This module does not invent negative lexical relations, graded semantic scales,
or sentence meanings. Every example retains its source and a stable source
reference. Corpus sentence text is held only in memory through an optional
payload and is never written to reports by this package.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
import re
from typing import Any, Iterable, Sequence

from ..linguistic_analysis_v15 import ConlluSentence
from ..word_sense_v16 import WordSenseExample, candidate_synset_ids, document_split
from ..wordnet_semantics_v15 import WordNetLexicalGraph, normalize_lemma

OBJECTIVE_KINDS = frozenset({
    "lexical_retrieval",
    "sense_discrimination",
    "morphological_analysis",
    "linguistic_structure",
    "lexical_relation",
    "contextual_substitution",
    "semantic_scale_ordering",
    "compositional_semantics",
})
_SPLITS = frozenset({"train", "dev", "test"})
_WORD = re.compile(r"^[a-z]+$")


@dataclass(frozen=True)
class SemanticTrainingExample:
    """One auditable objective-specific training item.

    The payload is a transient in-memory reference to the original structured
    annotation. It is intentionally excluded from equality and representation.
    """

    example_id: str
    objective: str
    input_text: str
    target: str
    candidates: tuple[str, ...]
    source: str
    source_ref: str
    split: str = "train"
    confidence: float = 1.0
    metadata: tuple[tuple[str, str], ...] = ()
    payload: Any = field(default=None, compare=False, repr=False)

    def __post_init__(self) -> None:
        for name in ("example_id", "objective", "input_text", "target", "source", "source_ref"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if self.objective not in OBJECTIVE_KINDS:
            raise ValueError(f"unsupported objective: {self.objective}")
        if self.split not in _SPLITS:
            raise ValueError("split must be train, dev, or test")
        if not 0.0 <= float(self.confidence) <= 1.0:
            raise ValueError("confidence must be between 0 and 1")
        if len(set(self.candidates)) != len(self.candidates):
            raise ValueError("candidate labels must be unique")
        if self.objective == "contextual_substitution":
            if self.candidates and self.target not in self.candidates:
                raise ValueError("the gold target must be present in its candidate set")
        # Sense-discrimination examples may have a gold sense missing from the
        # current OEWN candidate inventory. Preserve them for coverage reporting;
        # they are not silently relabelled or filtered using that target.
        if tuple(sorted(self.metadata)) != self.metadata:
            raise ValueError("metadata must be a sorted tuple of key/value pairs")

    @property
    def metadata_map(self) -> dict[str, str]:
        return dict(self.metadata)

    @property
    def lemma_key(self) -> str:
        values = self.metadata_map
        return f"{values.get('lemma', '')}/{values.get('pos', '')}"

    @property
    def candidate_count(self) -> int:
        return len(self.candidates)


def _stable_id(objective: str, source: str, source_ref: str, target: str) -> str:
    material = "\0".join((objective, source, source_ref, target))
    return sha256(material.encode("utf-8")).hexdigest()[:24]


def _metadata(**values: object) -> tuple[tuple[str, str], ...]:
    return tuple(sorted((key, str(value)) for key, value in values.items() if value is not None))


def build_word_sense_training_examples(
    examples: Iterable[WordSenseExample],
    graph: WordNetLexicalGraph,
) -> tuple[SemanticTrainingExample, ...]:
    """Adapt labelled WSD examples without moving documents across split boundaries."""
    built: list[SemanticTrainingExample] = []
    for example in examples:
        candidates = candidate_synset_ids(
            graph, example.lemma, example.part_of_speech
        )
        # Keep candidate misses: coverage is a benchmark outcome, not a
        # pre-filtering condition. Queryability is determined by candidate_count
        # alone, which is available before a label is revealed.
        split = document_split(example.document_id, example.genre)
        source_ref = (
            f"{example.genre}/{example.document_id}/"
            f"{example.sentence_id}/{example.token_index}"
        )
        context = " ".join(example.context_terms)
        built.append(SemanticTrainingExample(
            # IDs must not encode the gold sense: active selection uses them
            # for deterministic tie-breaking before labels are revealed.
            example_id=_stable_id(
                "sense_discrimination", "Global WordNet SemCor", source_ref,
                "context-only",
            ),
            objective="sense_discrimination",
            input_text=(
                f"lemma={example.lemma}; pos={example.part_of_speech}; "
                f"context={context}"
            ),
            target=example.gold_synset_id,
            candidates=candidates,
            source="Global WordNet SemCor",
            source_ref=source_ref,
            split=split,
            confidence=1.0,
            metadata=_metadata(
                lemma=example.lemma,
                pos=example.part_of_speech,
                genre=example.genre,
                document_id=example.document_id,
            ),
            payload=example,
        ))
    return tuple(built)


def build_wordnet_lexical_examples(
    graph: WordNetLexicalGraph,
) -> tuple[SemanticTrainingExample, ...]:
    """Build lexical sense-inventory tasks from the pinned WordNet graph."""
    candidates_by_lemma: dict[tuple[str, str], set[str]] = {}
    for sense in graph.senses.values():
        candidates_by_lemma.setdefault(
            (normalize_lemma(sense.lemma), sense.part_of_speech), set()
        ).add(sense.synset_id)

    built: list[SemanticTrainingExample] = []
    for sense in sorted(
        graph.senses.values(),
        key=lambda item: (normalize_lemma(item.lemma), item.part_of_speech, item.sense_id),
    ):
        candidates = tuple(sorted(candidates_by_lemma[
            (normalize_lemma(sense.lemma), sense.part_of_speech)
        ]))
        if sense.synset_id not in graph.synsets:
            continue
        source_ref = f"OEWN-{graph.version}/sense/{sense.sense_id}"
        built.append(SemanticTrainingExample(
            example_id=_stable_id(
                "lexical_retrieval", "Open English WordNet", source_ref,
                sense.synset_id,
            ),
            objective="lexical_retrieval",
            input_text=f"lemma={sense.lemma}; pos={sense.part_of_speech}",
            target=sense.synset_id,
            candidates=candidates,
            source="Open English WordNet",
            source_ref=source_ref,
            metadata=_metadata(
                lemma=sense.lemma,
                pos=sense.part_of_speech,
                inventory_release=graph.version,
            ),
        ))
    return tuple(built)


def build_wordnet_relation_examples(
    graph: WordNetLexicalGraph,
) -> tuple[SemanticTrainingExample, ...]:
    """Represent observed OEWN edges as positive typed-relation evidence only.

    Absence of an edge is not converted into a negative training label.
    """
    relation_labels = tuple(sorted({edge.relation for edge in graph.relations}))
    built: list[SemanticTrainingExample] = []
    for edge in graph.relations:
        if edge.level == "synset":
            if edge.source_id not in graph.synsets or edge.target_id not in graph.synsets:
                continue
        elif edge.level == "sense":
            if edge.source_id not in graph.senses:
                continue
            if edge.target_level == "synset":
                if edge.target_id not in graph.synsets:
                    continue
            elif edge.target_id not in graph.senses:
                continue
        else:
            continue
        source_ref = (
            f"OEWN-{graph.version}/{edge.level}/{edge.source_id}/"
            f"{edge.relation}/{edge.target_id}"
        )
        built.append(SemanticTrainingExample(
            example_id=_stable_id(
                "lexical_relation", "Open English WordNet", source_ref, edge.relation
            ),
            objective="lexical_relation",
            input_text=(
                f"source={edge.source_id}; target={edge.target_id}; "
                f"level={edge.level}"
            ),
            target=edge.relation,
            candidates=relation_labels,
            source="Open English WordNet",
            source_ref=source_ref,
            metadata=_metadata(
                level=edge.level,
                target_level=edge.target_level or edge.level,
                inventory_release=graph.version,
            ),
        ))
    return tuple(built)


def build_ud_morphology_examples(
    sentences: Sequence[ConlluSentence],
    *,
    source: str,
    source_revision: str,
    split: str = "train",
    source_ref_prefix: str = "ud-en",
) -> tuple[SemanticTrainingExample, ...]:
    """Build inflectional form-to-lemma tasks from annotated UD tokens."""
    if not source.strip() or not source_revision.strip():
        raise ValueError("source and source_revision are required for provenance")
    if split not in _SPLITS:
        raise ValueError("split must be train, dev, or test")
    built: list[SemanticTrainingExample] = []
    for sentence_index, sentence in enumerate(sentences):
        for token in sentence.tokens:
            form = token.form.casefold()
            lemma = token.lemma.casefold()
            if not _WORD.fullmatch(form) or not _WORD.fullmatch(lemma) or form == lemma:
                continue
            source_ref = (
                f"{source_ref_prefix}/{sentence_index}/token-{token.token_id}"
            )
            built.append(SemanticTrainingExample(
                example_id=_stable_id(
                    "morphological_analysis", source, source_ref, lemma
                ),
                objective="morphological_analysis",
                input_text=(
                    f"form={form}; upos={token.upos}; features={token.features}"
                ),
                target=lemma,
                candidates=(),
                source=source,
                source_ref=f"{source_revision}:{source_ref}",
                split=split,
                metadata=_metadata(
                    form=form,
                    lemma=lemma,
                    features=token.features,
                    upos=token.upos,
                ),
                payload=(form, lemma, token.features),
            ))
    return tuple(built)


@dataclass(frozen=True)
class CuratedSemanticAnnotation:
    """Human-reviewed labels for tasks WordNet/UD cannot safely infer."""

    objective: str
    input_text: str
    target: str
    candidates: tuple[str, ...]
    source: str
    source_ref: str
    reviewer: str
    split: str = "train"
    confidence: float = 1.0

    def __post_init__(self) -> None:
        if self.objective not in {
            "contextual_substitution",
            "semantic_scale_ordering",
            "compositional_semantics",
        }:
            raise ValueError("curated annotation objective is not supported")
        if not self.reviewer.strip():
            raise ValueError("reviewer/adjudicator is required")
        if not self.source_ref.strip():
            raise ValueError("source_ref is required")
        if self.objective == "contextual_substitution":
            if not self.candidates or self.target not in self.candidates:
                raise ValueError("substitution target must be in the reviewed candidate set")
        if self.split not in _SPLITS:
            raise ValueError("split must be train, dev, or test")
        if not 0.0 <= float(self.confidence) <= 1.0:
            raise ValueError("confidence must be between 0 and 1")


def build_curated_semantic_examples(
    annotations: Iterable[CuratedSemanticAnnotation],
) -> tuple[SemanticTrainingExample, ...]:
    """Adapt explicitly reviewed scale, substitution and composition judgments."""
    built = []
    for item in annotations:
        built.append(SemanticTrainingExample(
            example_id=_stable_id(
                item.objective, item.source, item.source_ref, item.target
            ),
            objective=item.objective,
            input_text=item.input_text,
            target=item.target,
            candidates=item.candidates,
            source=item.source,
            source_ref=item.source_ref,
            split=item.split,
            confidence=item.confidence,
            metadata=_metadata(reviewer=item.reviewer),
            payload=item,
        ))
    return tuple(built)



def build_ud_linguistic_examples(
    sentences: Sequence[ConlluSentence],
    *,
    source: str,
    source_revision: str,
    split: str = "train",
    source_ref_prefix: str = "ud-en",
) -> tuple[SemanticTrainingExample, ...]:
    """Create sentence-level tasks for the v1.7 POS, syntax and argument learner.

    The payload is the annotated CoNLL-U sentence, not a generated parse. The
    v1.7 learner consumes its gold FORM/LEMMA/UPOS/HEAD/DEPREL evidence.
    """
    if not source.strip() or not source_revision.strip():
        raise ValueError("source and source_revision are required for provenance")
    if split not in _SPLITS:
        raise ValueError("split must be train, dev, or test")
    built: list[SemanticTrainingExample] = []
    for sentence_index, sentence in enumerate(sentences):
        if not sentence.tokens:
            continue
        source_ref = f"{source_ref_prefix}/{sentence_index}"
        dependency_count = sum(token.head > 0 for token in sentence.tokens)
        built.append(SemanticTrainingExample(
            example_id=_stable_id(
                "linguistic_structure", source, source_ref,
                str(len(sentence.tokens)),
            ),
            objective="linguistic_structure",
            input_text=(
                f"annotated UD sentence; tokens={len(sentence.tokens)}; "
                f"dependency_edges={dependency_count}"
            ),
            target="annotated_linguistic_structure",
            candidates=(),
            source=source,
            source_ref=f"{source_revision}:{source_ref}",
            split=split,
            metadata=_metadata(
                token_count=len(sentence.tokens),
                dependency_edges=dependency_count,
            ),
            payload=sentence,
        ))
    return tuple(built)
