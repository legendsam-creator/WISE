"""Sentence-to-connection adapter for WISE-N v1.8.

This adapter uses WISE's English linguistic analysis to align entity mentions,
propose argument/context evidence, and create contrastive relation examples.
Concept grounding combines a train-fitted entity-type learner, WISE UD/POS and
morphology evidence, and optional Open English WordNet taxonomy evidence.
WordNet is optional and never required for a profile to be grounded.

SciER's gold entity spans are used to isolate relation learning from named-
entity detection. Its gold relation labels supervise training/validation/test;
they are not exposed as prediction features. Training-time entity typing uses
document-excluded counts to prevent a document from teaching its own features.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

from .connection_learning_v18 import (
    CompositionExample,
    ConceptProfile,
    ConnectionExample,
    RelationPath,
)
from .linguistic_transfer_v17 import EnglishLinguisticTransfer, LinguisticTransferAnalysis
from .wordnet_semantics_v15 import WordNetLexicalGraph, normalize_lemma


_WORD_RE = re.compile(r"[^\W_]+(?:['’][^\W_]+)?", re.UNICODE)
_STOP = frozenset(
    "a an the and or but if then of to in on at by for from with without "
    "is are was were be been being do does did has have had can could would "
    "should will shall may might must this that these those it its they them "
    "their he she we you i me my our as not very more most all any each every "
    "some such than so too also".split()
)


def _phrase_key(value: str) -> str:
    return " ".join(match.group(0).casefold().replace("’", "'") for match in _WORD_RE.finditer(value))


def _word_features(value: str) -> tuple[str, ...]:
    terms = _phrase_key(value).split()
    features = [f"u:{term}" for term in terms if term not in _STOP]
    features.extend(
        f"b:{left}_{right}"
        for left, right in zip(terms, terms[1:])
        if left not in _STOP and right not in _STOP
    )
    return tuple(dict.fromkeys(features))


@dataclass(frozen=True)
class SciERRelation:
    subject: str
    relation: str
    object: str
    evidence_id: str


@dataclass(frozen=True)
class SciERMention:
    text: str
    entity_type: str
    mention_id: str


@dataclass(frozen=True)
class SciERRecord:
    document_id: str
    sentence_id: str
    sentence: str
    mentions: tuple[SciERMention, ...]
    relations: tuple[SciERRelation, ...]


@dataclass(frozen=True)
class AlignedMention:
    mention: SciERMention
    token_indices: tuple[int, ...]
    char_start: int
    char_end: int
    head_index: int


@dataclass(frozen=True)
class TypePrediction:
    label: str
    confidence: float
    margin: float
    support_documents: int


@dataclass
class GroundingDiagnostics:
    mentions: int = 0
    aligned_mentions: int = 0
    lexical_type_predictions: int = 0
    ud_pos_evidence: int = 0
    morphology_evidence: int = 0
    wordnet_taxonomy_evidence: int = 0
    profiles_with_multiple_sources: int = 0
    arguments_aligned_to_mentions: int = 0
    dependency_argument_hypotheses: int = 0
    mentions_with_argument_roles: int = 0
    gold_relations: int = 0
    gold_relations_with_argument_pair_alignment: int = 0

    def to_dict(self) -> dict:
        sources = {
            "train_fitted_entity_type_lexicon": self.lexical_type_predictions,
            "wise_ud_pos": self.ud_pos_evidence,
            "wise_morphology": self.morphology_evidence,
            "open_english_wordnet": self.wordnet_taxonomy_evidence,
        }
        return {
            "mentions": self.mentions,
            "aligned_mentions": self.aligned_mentions,
            "alignment_coverage": self.aligned_mentions / self.mentions if self.mentions else 0.0,
            "lexical_type_predictions": self.lexical_type_predictions,
            "ud_pos_evidence": self.ud_pos_evidence,
            "morphology_evidence": self.morphology_evidence,
            "wordnet_taxonomy_evidence": self.wordnet_taxonomy_evidence,
            "profiles_with_multiple_sources": self.profiles_with_multiple_sources,
            "multi_source_profile_coverage": (
                self.profiles_with_multiple_sources / self.aligned_mentions
                if self.aligned_mentions else 0.0
            ),
            "dependency_argument_hypotheses": self.dependency_argument_hypotheses,
            "arguments_aligned_to_mentions": self.arguments_aligned_to_mentions,
            "argument_to_entity_alignment_coverage": (
                self.arguments_aligned_to_mentions / self.dependency_argument_hypotheses
                if self.dependency_argument_hypotheses else 0.0
            ),
            "mentions_with_argument_roles": self.mentions_with_argument_roles,
            "argument_role_assignment_coverage": (
                self.mentions_with_argument_roles / self.aligned_mentions
                if self.aligned_mentions else 0.0
            ),
            "gold_relations": self.gold_relations,
            "gold_relations_with_argument_pair_alignment": self.gold_relations_with_argument_pair_alignment,
            "gold_relation_argument_pair_alignment_coverage": (
                self.gold_relations_with_argument_pair_alignment / self.gold_relations
                if self.gold_relations else 0.0
            ),
            "evidence_sources": sources,
        }


@dataclass(frozen=True)
class PreparedMention:
    aligned: AlignedMention
    profile: ConceptProfile


@dataclass(frozen=True)
class PreparedSentence:
    record: SciERRecord
    analysis: LinguisticTransferAnalysis
    mentions: tuple[PreparedMention, ...]
    relation_indices: tuple[tuple[int, str, int, str], ...]
    pair_context: dict[tuple[int, int], tuple[str, ...]]


@dataclass(frozen=True)
class _Candidate:
    subject: ConceptProfile
    object: ConceptProfile
    context: tuple[str, ...]
    document_id: str
    evidence_id: str
    positive_relations: frozenset[str]


class DocumentAwareEntityTypeLearner:
    """Transparent lexical entity-type evidence with leave-document-out counts."""

    def __init__(self, *, min_support_documents: int = 2,
                 min_confidence: float = 0.48, min_margin: float = 0.08) -> None:
        self.min_support_documents = min_support_documents
        self.min_confidence = min_confidence
        self.min_margin = min_margin
        self._counts: dict[str, Counter[str]] = defaultdict(Counter)
        self._documents: dict[str, dict[str, set[str]]] = defaultdict(
            lambda: defaultdict(set)
        )
        self._per_document: dict[str, dict[str, Counter[str]]] = defaultdict(
            lambda: defaultdict(Counter)
        )
        self.labels: tuple[str, ...] = ()

    def fit(self, records: Sequence[SciERRecord]) -> "DocumentAwareEntityTypeLearner":
        if not records:
            raise ValueError("entity-type learner needs training records")
        observed_labels: set[str] = set()
        for record in records:
            for mention in record.mentions:
                label = mention.entity_type.strip().casefold()
                if not label:
                    continue
                observed_labels.add(label)
                for feature in _word_features(mention.text):
                    self._counts[feature][label] += 1
                    self._documents[feature][label].add(record.document_id)
                    self._per_document[feature][record.document_id][label] += 1
        self.labels = tuple(sorted(observed_labels))
        if len(self.labels) < 2:
            raise ValueError("entity-type learner needs at least two entity types")
        return self

    def predict(
        self, phrase: str, *, exclude_document_id: str | None = None
    ) -> TypePrediction | None:
        features = _word_features(phrase)
        scores: Counter[str] = Counter()
        supporting_documents: dict[str, set[str]] = defaultdict(set)
        for feature in features:
            all_counts = self._counts.get(feature)
            if not all_counts:
                continue
            excluded = (
                self._per_document[feature].get(exclude_document_id, Counter())
                if exclude_document_id else Counter()
            )
            adjusted = {
                label: count - excluded.get(label, 0)
                for label, count in all_counts.items()
            }
            total = sum(value for value in adjusted.values() if value > 0)
            if total <= 0:
                continue
            weight = 1.0 / (total ** 0.5)
            for label, count in adjusted.items():
                if count <= 0:
                    continue
                scores[label] += weight * count / total
                docs = self._documents[feature].get(label, set())
                supporting_documents[label].update(
                    doc for doc in docs if doc != exclude_document_id
                )
        if not scores:
            return None
        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        top_label, top_score = ranked[0]
        total_score = sum(value for _, value in ranked)
        confidence = top_score / total_score if total_score else 0.0
        second_score = ranked[1][1] if len(ranked) > 1 else 0.0
        margin = (top_score - second_score) / total_score if total_score else 0.0
        support_docs = len(supporting_documents[top_label])
        if (
            support_docs < self.min_support_documents
            or confidence < self.min_confidence
            or margin < self.min_margin
        ):
            return None
        return TypePrediction(top_label, confidence, margin, support_docs)


def load_scier_jsonl(path: str | Path, *, split_name: str) -> tuple[SciERRecord, ...]:
    """Read SciER's sentence-level LLM JSONL format, preserving document IDs."""
    source = Path(path)
    records: list[SciERRecord] = []
    for line_number, line in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{source}:{line_number}: invalid JSONL row") from exc
        document_id = str(row.get("doc_id", "")).strip()
        sentence = row.get("sentence")
        if not document_id or not isinstance(sentence, str) or not sentence.strip():
            raise ValueError(f"{source}:{line_number}: missing doc_id or sentence")
        mentions = []
        for index, item in enumerate(row.get("ner", [])):
            if not isinstance(item, list) or len(item) != 2:
                raise ValueError(f"{source}:{line_number}: malformed NER item")
            surface, entity_type = str(item[0]).strip(), str(item[1]).strip()
            if surface and entity_type:
                mentions.append(SciERMention(
                    surface, entity_type, f"{document_id}:{split_name}:{line_number}:m{index}"
                ))
        phrase_to_indices: dict[str, list[int]] = defaultdict(list)
        for index, mention in enumerate(mentions):
            phrase_to_indices[_phrase_key(mention.text)].append(index)
        relations = []
        for index, item in enumerate(row.get("rel", [])):
            if not isinstance(item, list) or len(item) != 3:
                raise ValueError(f"{source}:{line_number}: malformed relation item")
            subject, relation, object = (str(value).strip() for value in item)
            if (
                subject and relation and object
                and _phrase_key(subject) in phrase_to_indices
                and _phrase_key(object) in phrase_to_indices
            ):
                relations.append(SciERRelation(
                    subject, relation.casefold(), object,
                    f"{document_id}:{split_name}:{line_number}:r{index}",
                ))
        records.append(SciERRecord(
            document_id=document_id,
            sentence_id=f"{split_name}:{line_number}",
            sentence=sentence,
            mentions=tuple(mentions),
            relations=tuple(relations),
        ))
    if not records:
        raise ValueError(f"{source}: no records found")
    return tuple(records)


def _align_mentions(
    record: SciERRecord, analysis: LinguisticTransferAnalysis
) -> tuple[AlignedMention | None, ...]:
    word_tokens = [
        token for token in analysis.tokens
        if _WORD_RE.search(token.surface) is not None
    ]
    used: set[tuple[int, ...]] = set()
    aligned: list[AlignedMention | None] = []
    for mention in record.mentions:
        expected = tuple(_phrase_key(mention.text).split())
        candidates: list[tuple[int, ...]] = []
        if expected:
            for start in range(0, len(word_tokens) - len(expected) + 1):
                window = word_tokens[start:start + len(expected)]
                surfaces = tuple(_phrase_key(token.surface) for token in window)
                lemmas = tuple(_phrase_key(token.lemma) for token in window)
                if surfaces == expected or lemmas == expected:
                    indices = tuple(token.index for token in window)
                    if indices not in used:
                        candidates.append(indices)
        if not candidates:
            aligned.append(None)
            continue
        selected = candidates[0]
        used.add(selected)
        token_by_index = {token.index: token for token in analysis.tokens}
        candidates_for_head = [
            token_by_index[index] for index in selected
            if token_by_index[index].upos in {"NOUN", "PROPN"}
        ]
        head = candidates_for_head[-1] if candidates_for_head else token_by_index[selected[-1]]
        aligned.append(AlignedMention(
            mention=mention,
            token_indices=selected,
            char_start=token_by_index[selected[0]].start,
            char_end=token_by_index[selected[-1]].end,
            head_index=head.index,
        ))
    return tuple(aligned)


class MultiSourceMentionGrounder:
    """Ground mention concepts from lexical, UD/morphology, and optional WordNet evidence."""

    def __init__(
        self,
        entity_type_learner: DocumentAwareEntityTypeLearner,
        wordnet: WordNetLexicalGraph | None = None,
    ) -> None:
        self.entity_type_learner = entity_type_learner
        self.wordnet = wordnet
        self._wordnet_cache: dict[str, tuple[str, ...]] = {}

    def _wordnet_categories(self, lemma: str) -> tuple[str, ...]:
        if self.wordnet is None:
            return ()
        normalized = normalize_lemma(lemma)
        if normalized in self._wordnet_cache:
            return self._wordnet_cache[normalized]
        senses = self.wordnet.senses_for(normalized, "n")
        # Ambiguous senses are not merged. WordNet contributes only when the
        # lexical lookup is unambiguous; other evidence sources remain active.
        if len(senses) != 1:
            self._wordnet_cache[normalized] = ()
            return ()
        ancestors = self.wordnet.related_synsets(
            senses[0].sense_id, relation="hypernym", max_hops=2
        )
        categories: set[str] = set()
        for synset, _depth in ancestors[:8]:
            for entry_id in synset.member_entry_ids:
                entry = self.wordnet.entries.get(entry_id)
                if entry is not None:
                    lemma_value = normalize_lemma(entry.lemma)
                    if lemma_value and len(lemma_value) <= 40:
                        categories.add(f"wn_taxon:{lemma_value}")
        result = tuple(sorted(categories)[:12])
        self._wordnet_cache[normalized] = result
        return result

    def ground(
        self,
        record: SciERRecord,
        aligned: AlignedMention,
        analysis: LinguisticTransferAnalysis,
        *,
        exclude_current_document: bool,
    ) -> ConceptProfile:
        head = next(
            token for token in analysis.tokens if token.index == aligned.head_index
        )
        provenance: set[str] = set()
        categories: set[str] = set()

        prediction = self.entity_type_learner.predict(
            aligned.mention.text,
            exclude_document_id=record.document_id if exclude_current_document else None,
        )
        if prediction is not None:
            categories.add(f"entity_type:{prediction.label}")
            provenance.add("train_fitted_entity_type_lexicon")

        if head.upos in {"NOUN", "PROPN"}:
            categories.add("syntax:nominal")
            provenance.add("wise_ud_pos")
        elif head.upos in {"VERB", "AUX"}:
            categories.add("syntax:verbal")
            provenance.add("wise_ud_pos")
        if head.upos == "PROPN":
            categories.add("syntax:proper_noun")
            provenance.add("wise_ud_pos")

        for index in aligned.token_indices:
            token = next(item for item in analysis.tokens if item.index == index)
            if token.morphology not in {"unspecified", "ambiguous"}:
                categories.add(f"morphology:{token.morphology}")
                provenance.add("wise_morphology")

        wordnet_categories = self._wordnet_categories(head.lemma)
        if wordnet_categories:
            categories.update(wordnet_categories)
            provenance.add("open_english_wordnet")

        # A conservative typed fallback keeps unresolved nominal mentions
        # representable without inventing a specific semantic class.
        if not categories:
            categories.add("grounding:unresolved")
            provenance.add("explicit_abstention")
        concept_id = (
            f"{record.document_id}:{record.sentence_id}:"
            f"{aligned.mention.mention_id}"
        )
        return ConceptProfile(
            concept_id=concept_id,
            label=aligned.mention.text,
            categories=frozenset(categories),
            provenance=tuple(sorted(provenance)),
        )



def _participant_learning_profile(
    profile: ConceptProfile, *, include_argument_roles: bool = True
) -> ConceptProfile:
    """Project rich mention evidence onto a compact, stable role vocabulary.

    Inflectional morphology and raw lexical cues remain available as grounding
    diagnostics but are excluded from participant-type pattern generation.
    """
    entity_types = sorted(
        category for category in profile.categories
        if category.startswith("entity_type:")
    )
    roles = sorted(
        (category for category in profile.categories
         if category.startswith("argument_role:")),
        key=lambda value: (
            {"nsubj": 0, "obj": 1, "obl": 2}.get(value.split(":", 1)[1], 9),
            value,
        ),
    ) if include_argument_roles else []
    selected = set(entity_types[:1]) | set(roles[:3])
    if not selected:
        selected.add(
            "participant:untyped_nominal"
            if "syntax:nominal" in profile.categories
            else "participant:unresolved"
        )
    return ConceptProfile(
        profile.concept_id, profile.label, frozenset(selected), profile.provenance
    )


def _bounded_role_contexts(context_categories: Sequence[str]) -> tuple[str, ...]:
    """Keep bounded structural and lexical evidence for relation-role induction.

    Ordered predicate-marker paths preserve constructions such as
    "evaluate with", "use for", and "method of" that are lost when cues are
    treated as unrelated words. These remain candidate features only;
    document-disjoint validation still controls rule promotion.
    """
    argument_pairs = sorted(
        item for item in context_categories if item.startswith("argpair:")
    )
    syntax = sorted(item for item in context_categories if item in {
        "syntax:svo", "syntax:subject_oblique", "syntax:reverse_svo",
    })
    markers = sorted(item for item in context_categories if item in {
        "marker:for", "marker:with", "marker:by", "marker:as",
        "marker:from", "marker:to", "marker:into", "marker:on",
        "marker:in", "marker:of", "marker:at",
    })
    predicates = sorted(
        item for item in context_categories if item.startswith("predicate:")
    )
    cue_paths = sorted(
        item for item in context_categories if item.startswith("cue_path:")
    )
    cues = sorted(
        item for item in context_categories if item.startswith("cue:")
    )
    # Keep at most seven candidate dimensions. Fill unused capacity with
    # additional lexical cues rather than discarding them unconditionally.
    selected = (
        argument_pairs[:2] + syntax[:1] + markers[:1]
        + predicates[:1] + cue_paths[:2]
    )
    selected.extend(cues[:max(0, 7 - len(selected))])
    return tuple(selected[:7])


def _context_for_pair(
    first: AlignedMention,
    second: AlignedMention,
    analysis: LinguisticTransferAnalysis,
) -> tuple[str, ...]:
    first_set = set(first.token_indices)
    second_set = set(second.token_indices)
    left_end = min(first.char_end, second.char_end)
    right_start = max(first.char_start, second.char_start)
    between = [
        token for token in analysis.tokens
        if token.start >= left_end and token.end <= right_start
        and token.index not in first_set and token.index not in second_set
    ]
    context: set[str] = set()
    for token in between:
        lemma = normalize_lemma(token.lemma)
        if (
            lemma and (token.upos == "ADP" or lemma not in _STOP) and token.upos in
            {"VERB", "AUX", "ADP", "ADJ", "ADV"}
        ):
            context.add(f"cue:{lemma}")
    arguments_by_head: dict[int, list] = defaultdict(list)
    for argument in analysis.arguments:
        arguments_by_head[argument.head_index].append(argument)
    token_by_index = {token.index: token for token in analysis.tokens}
    for head_index, arguments in arguments_by_head.items():
        first_arguments = [
            item for item in arguments if item.child_index in first_set
        ]
        second_arguments = [
            item for item in arguments if item.child_index in second_set
        ]
        for first_argument in first_arguments:
            for second_argument in second_arguments:
                if first_argument.child_index == second_argument.child_index:
                    continue
                context.add(
                    f"argpair:{first_argument.relation}_{second_argument.relation}"
                )
                if first_argument.marker:
                    context.add(f"marker:{normalize_lemma(first_argument.marker)}")
                if second_argument.marker:
                    context.add(f"marker:{normalize_lemma(second_argument.marker)}")
        subject_roles = [
            item for item in arguments
            if item.child_index in first_set and item.relation == "nsubj"
        ]
        object_roles = [
            item for item in arguments
            if item.child_index in second_set and item.relation == "obj"
        ]
        oblique_roles = [
            item for item in arguments
            if item.child_index in second_set and item.relation == "obl"
        ]
        reverse_subject = [
            item for item in arguments
            if item.child_index in second_set and item.relation == "nsubj"
        ]
        reverse_object = [
            item for item in arguments
            if item.child_index in first_set and item.relation == "obj"
        ]

        # A copular AUX is only the grammatical carrier. Its attr/acomp child
        # is the semantic predicate ("method", "part", "similar"), so use that
        # lemma for relation context rather than the generic lemma "be".
        complement = next((
            token_by_index[item.child_index]
            for item in arguments
            if item.relation in {"attr", "acomp"}
            and item.child_index in token_by_index
        ), None)
        head = token_by_index[head_index]
        predicate = complement or head
        predicate_lemma = normalize_lemma(predicate.lemma)

        if subject_roles and object_roles:
            context.add("syntax:svo")
            context.add(f"predicate:{predicate_lemma}")
        elif subject_roles and oblique_roles:
            context.add("syntax:subject_oblique")
            context.add(f"predicate:{predicate_lemma}")
            for item in oblique_roles:
                if item.marker:
                    marker = normalize_lemma(item.marker)
                    context.add(f"marker:{marker}")
                    if predicate_lemma and marker:
                        context.add(f"cue_path:{predicate_lemma}_{marker}")
        elif reverse_subject and reverse_object:
            context.add("syntax:reverse_svo")
            context.add(f"predicate:{predicate_lemma}")

        # Preserve ordered verb/adjective/adposition pairs from the surface
        # span. Copular complement nouns are added from the analysed frame.
        cue_sequence: list[str] = []
        complement_indices = {
            item.child_index for item in arguments
            if item.relation in {"attr", "acomp"}
        }
        for token in between:
            lemma = normalize_lemma(token.lemma)
            if not lemma or (token.upos == "AUX" and lemma == "be"):
                continue
            if token.upos in {"VERB", "ADJ", "ADV", "ADP"}:
                cue_sequence.append(lemma)
            elif token.index in complement_indices:
                cue_sequence.append(lemma)
        for left_cue, right_cue in zip(cue_sequence, cue_sequence[1:]):
            context.add(f"cue_path:{left_cue}_{right_cue}")
    if not context:
        distance = abs(first.char_start - second.char_start)
        context.add("distance:near" if distance < 48 else "distance:far")
    return tuple(sorted(context))


def prepare_records(
    records: Sequence[SciERRecord],
    analyzer: EnglishLinguisticTransfer,
    grounder: MultiSourceMentionGrounder,
    *,
    exclude_current_document: bool,
    diagnostics: GroundingDiagnostics | None = None,
) -> tuple[PreparedSentence, ...]:
    prepared: list[PreparedSentence] = []
    for record in records:
        analysis = analyzer.analyze(record.sentence)
        aligned_options = _align_mentions(record, analysis)
        compact_mentions: list[PreparedMention] = []
        old_to_new: dict[int, int] = {}
        mention_index_by_key: dict[str, list[int]] = defaultdict(list)
        for old_index, (mention, aligned) in enumerate(zip(record.mentions, aligned_options)):
            if diagnostics is not None:
                diagnostics.mentions += 1
            if aligned is None:
                continue
            profile = grounder.ground(
                record, aligned, analysis,
                exclude_current_document=exclude_current_document,
            )
            new_index = len(compact_mentions)
            old_to_new[old_index] = new_index
            compact_mentions.append(PreparedMention(aligned, profile))
            mention_index_by_key[_phrase_key(mention.text)].append(old_index)
            if diagnostics is not None:
                diagnostics.aligned_mentions += 1
                sources = set(profile.provenance)
                diagnostics.lexical_type_predictions += int(
                    "train_fitted_entity_type_lexicon" in sources
                )
                diagnostics.ud_pos_evidence += int("wise_ud_pos" in sources)
                diagnostics.morphology_evidence += int("wise_morphology" in sources)
                diagnostics.wordnet_taxonomy_evidence += int(
                    "open_english_wordnet" in sources
                )
                diagnostics.profiles_with_multiple_sources += int(len(sources) >= 2)

        relation_indices: list[tuple[int, str, int, str]] = []
        for relation in record.relations:
            left = mention_index_by_key.get(_phrase_key(relation.subject), [])
            right = mention_index_by_key.get(_phrase_key(relation.object), [])
            if not left or not right or left[0] == right[0]:
                continue
            if left[0] not in old_to_new or right[0] not in old_to_new:
                continue
            relation_indices.append((
                old_to_new[left[0]], relation.relation, old_to_new[right[0]],
                relation.evidence_id,
            ))

        # Attach grammatical roles to the exact entity mention occurrence.
        # Prefer a dependency child that is the mention head; otherwise allow
        # token-span overlap for multiword mentions.
        role_categories: list[set[str]] = [set() for _ in compact_mentions]
        for argument in analysis.arguments:
            if argument.confidence < 0.42:
                continue
            exact_heads = [
                index for index, mention in enumerate(compact_mentions)
                if mention.aligned.head_index == argument.child_index
            ]
            matches = exact_heads or [
                index for index, mention in enumerate(compact_mentions)
                if argument.child_index in mention.aligned.token_indices
            ]
            if matches:
                selected = min(
                    matches,
                    key=lambda index: (
                        len(compact_mentions[index].aligned.token_indices), index
                    ),
                )
                role_categories[selected].add(
                    f"argument_role:{argument.relation}"
                )
        for index, roles in enumerate(role_categories):
            if roles:
                mention = compact_mentions[index]
                compact_mentions[index] = PreparedMention(
                    mention.aligned,
                    ConceptProfile(
                        mention.profile.concept_id,
                        mention.profile.label,
                        frozenset(mention.profile.categories | roles),
                        tuple(sorted(set(mention.profile.provenance) | {
                            "wise_argument_structure"
                        })),
                    ),
                )

        valid_mentions = tuple(compact_mentions)
        pair_context: dict[tuple[int, int], tuple[str, ...]] = {}
        for left_index, left in enumerate(valid_mentions):
            for right_index, right in enumerate(valid_mentions):
                if left_index == right_index:
                    continue
                pair_context[(left_index, right_index)] = _context_for_pair(
                    left.aligned, right.aligned, analysis
                )
        if diagnostics is not None:
            diagnostics.dependency_argument_hypotheses += len(analysis.arguments)
            token_to_mention = {
                token_index: mention_index
                for mention_index, mention in enumerate(valid_mentions)
                for token_index in mention.aligned.token_indices
            }
            diagnostics.arguments_aligned_to_mentions += sum(
                item.child_index in token_to_mention for item in analysis.arguments
            )
            diagnostics.mentions_with_argument_roles += sum(bool(item) for item in role_categories)
            diagnostics.gold_relations += len(relation_indices)
            diagnostics.gold_relations_with_argument_pair_alignment += sum(
                any(
                    context.startswith("argpair:")
                    for context in pair_context.get((left, right), ())
                )
                for left, _relation, right, _evidence_id in relation_indices
            )
        prepared.append(PreparedSentence(
            record, analysis, valid_mentions, tuple(relation_indices), pair_context
        ))
    return tuple(prepared)

def build_relation_examples(
    prepared: Sequence[PreparedSentence],
    relation_labels: Sequence[str],
    *,
    training: bool,
    max_training_negatives_per_document: int = 6,
) -> dict[str, tuple[ConnectionExample, ...]]:
    """Build relation examples; negatives are unlinked entity pairs in the same sentence."""
    labels = tuple(sorted({_phrase_key(label).replace(" ", "-") for label in relation_labels}))
    rows_by_relation: dict[str, list[ConnectionExample]] = {
        label: [] for label in labels
    }
    negative_candidates: dict[str, list[ConnectionExample]] = {
        label: [] for label in labels
    }
    positive_category_signatures: dict[str, set[tuple[str, str]]] = defaultdict(set)

    for sentence in prepared:
        gold: dict[tuple[int, int], set[str]] = defaultdict(set)
        evidence: dict[tuple[int, int, str], str] = {}
        for left, relation, right, evidence_id in sentence.relation_indices:
            normalized = relation.casefold().replace(" ", "-")
            gold[(left, right)].add(normalized)
            evidence[(left, right, normalized)] = evidence_id
        for (left, right), relations in gold.items():
            subject = _participant_learning_profile(
                sentence.mentions[left].profile, include_argument_roles=True
            )
            object = _participant_learning_profile(
                sentence.mentions[right].profile, include_argument_roles=True
            )
            for relation in relations:
                if relation in rows_by_relation:
                    positive_category_signatures[relation].add(
                        (subject.label.casefold(), object.label.casefold())
                    )
                    rows_by_relation[relation].append(ConnectionExample(
                        relation, subject, object, True,
                        sentence.record.document_id,
                        evidence[(left, right, relation)],
                        frozenset(_bounded_role_contexts(
                            sentence.pair_context[(left, right)]
                        )),
                    ))
        for relation in labels:
            for left in range(len(sentence.mentions)):
                for right in range(len(sentence.mentions)):
                    if left == right or (left, right) in gold:
                        continue
                    negative_candidates[relation].append(ConnectionExample(
                        relation,
                        _participant_learning_profile(
                            sentence.mentions[left].profile, include_argument_roles=True
                        ),
                        _participant_learning_profile(
                            sentence.mentions[right].profile, include_argument_roles=True
                        ),
                        False,
                        sentence.record.document_id,
                        (
                            f"{sentence.record.document_id}:{sentence.record.sentence_id}:"
                            f"negative:{left}:{right}:{relation}"
                        ),
                        frozenset(_bounded_role_contexts(
                            sentence.pair_context[(left, right)]
                        )),
                    ))

    if not training:
        return {
            label: tuple(rows_by_relation[label] + negative_candidates[label])
            for label in labels
        }

    sampled: dict[str, tuple[ConnectionExample, ...]] = {}
    for relation in labels:
        positives = rows_by_relation[relation]
        negatives = negative_candidates[relation]
        by_document: dict[str, list[ConnectionExample]] = defaultdict(list)
        for example in negatives:
            by_document[example.document_id].append(example)
        positive_signatures: set[tuple[str, str]] = set()
        positive_contexts: set[str] = set()
        for positive in positives:
            for source_category in positive.subject.categories:
                for target_category in positive.object.categories:
                    positive_signatures.add((source_category, target_category))
            positive_contexts.update(positive.context_categories)
        positives_by_document: Counter[str] = Counter(
            item.document_id for item in positives
        )
        selected: list[ConnectionExample] = []
        for document_id in sorted(by_document):
            candidates = by_document[document_id]
            def hardness(candidate: ConnectionExample) -> int:
                score = 0
                if any(
                    (source_category, target_category) in positive_signatures
                    for source_category in candidate.subject.categories
                    for target_category in candidate.object.categories
                ):
                    score += 2
                if candidate.context_categories & positive_contexts:
                    score += 1
                return score
            candidates.sort(key=lambda item: (-hardness(item), item.evidence_id))
            positive_count = positives_by_document.get(document_id, 0)
            limit = min(
                max_training_negatives_per_document,
                max(2, positive_count * 3),
            )
            selected.extend(candidates[:limit])
        sampled[relation] = tuple(positives + selected)
    return sampled


def build_composition_examples(
    prepared: Sequence[PreparedSentence],
    output_relations: Sequence[str],
    *,
    training: bool,
    max_training_negatives_per_document: int = 24,
) -> dict[str, tuple[CompositionExample, ...]]:
    """Build document-local two-edge paths from annotated relation graphs."""
    labels = tuple(sorted({_phrase_key(label).replace(" ", "-") for label in output_relations}))
    documents: dict[str, dict] = {}
    for sentence in prepared:
        doc = documents.setdefault(sentence.record.document_id, {
            "profiles": {}, "edges": {}, "edge_evidence": {},
        })
        for mention in sentence.mentions:
            key = _phrase_key(mention.aligned.mention.text)
            if not key:
                continue
            current = doc["profiles"].get(key)
            profile = _participant_learning_profile(
                mention.profile, include_argument_roles=False
            )
            canonical_id = f"{sentence.record.document_id}:{key}"
            if current is None:
                doc["profiles"][key] = ConceptProfile(
                    canonical_id, profile.label, profile.categories, profile.provenance
                )
            else:
                doc["profiles"][key] = ConceptProfile(
                    canonical_id,
                    current.label,
                    frozenset(current.categories | profile.categories),
                    tuple(sorted(set(current.provenance) | set(profile.provenance))),
                )
        for left, relation, right, evidence_id in sentence.relation_indices:
            source_key = _phrase_key(sentence.mentions[left].aligned.mention.text)
            target_key = _phrase_key(sentence.mentions[right].aligned.mention.text)
            if not source_key or not target_key or source_key == target_key:
                continue
            normalized = relation.casefold().replace(" ", "-")
            if normalized not in labels:
                continue
            edge = (source_key, normalized, target_key)
            doc["edges"][edge] = True
            doc["edge_evidence"].setdefault(edge, evidence_id)
            if normalized in {"compare", "conjunction", "synonym-of"}:
                reverse_edge = (target_key, normalized, source_key)
                doc["edges"][reverse_edge] = True
                doc["edge_evidence"].setdefault(reverse_edge, evidence_id)

    by_relation: dict[str, list[CompositionExample]] = {label: [] for label in labels}
    for document_id in sorted(documents):
        doc = documents[document_id]
        edges = sorted(doc["edges"])
        outgoing: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
        direct: dict[tuple[str, str], set[str]] = defaultdict(set)
        for edge in edges:
            source_key, relation, target_key = edge
            outgoing[source_key].append(edge)
            direct[(source_key, target_key)].add(relation)
        negatives: dict[str, list[CompositionExample]] = defaultdict(list)
        for first in edges:
            source_key, first_relation, middle_key = first
            for second in outgoing.get(middle_key, ()):
                _mid_key, second_relation, target_key = second
                if source_key == target_key:
                    continue
                direct_relations = direct.get((source_key, target_key), set())
                if direct_relations:
                    # A pair with an existing direct label is not used as a
                    # negative for other labels; avoid ambiguous multi-labels.
                    output_labels = direct_relations
                else:
                    output_labels = set()
                source_profile = doc["profiles"].get(source_key)
                middle_profile = doc["profiles"].get(middle_key)
                target_profile = doc["profiles"].get(target_key)
                if not all((source_profile, middle_profile, target_profile)):
                    continue
                path_id = f"{document_id}:{source_key}:{first_relation}:{middle_key}:{second_relation}:{target_key}"
                path = RelationPath(
                    path_id=path_id,
                    source_id=source_profile.concept_id,
                    middle_id=middle_profile.concept_id,
                    target_id=target_profile.concept_id,
                    first_relation=first_relation,
                    second_relation=second_relation,
                    source=source_profile,
                    middle=middle_profile,
                    target=target_profile,
                    evidence_ids=(
                        doc["edge_evidence"][first],
                        doc["edge_evidence"][second],
                    ),
                )
                for output_relation in labels:
                    if output_labels and output_relation not in output_labels:
                        continue
                    positive = output_relation in output_labels
                    example = CompositionExample(
                        path, output_relation, positive, document_id
                    )
                    if positive:
                        by_relation[output_relation].append(example)
                    else:
                        negatives[output_relation].append(example)
        for relation in labels:
            if training:
                negatives[relation].sort(
                    key=lambda item: hashlib.sha256(
                        item.path.path_id.encode("utf-8")
                    ).hexdigest()
                )
                limit = max_training_negatives_per_document
                by_relation[relation].extend(negatives[relation][:limit])
            else:
                by_relation[relation].extend(negatives[relation])

    return {label: tuple(rows) for label, rows in by_relation.items()}


def split_document_summary(splits: dict[str, Sequence[SciERRecord]]) -> dict:
    output = {}
    seen: dict[str, set[str]] = {}
    for name, records in splits.items():
        docs = {record.document_id for record in records}
        output[name] = {
            "sentences": len(records),
            "documents": len(docs),
            "document_ids": len(docs),
        }
        seen[name] = docs
    names = list(seen)
    overlaps = {}
    for index, left in enumerate(names):
        for right in names[index + 1:]:
            common = sorted(seen[left] & seen[right])
            overlaps[f"{left}__{right}"] = common
            if common:
                raise ValueError(f"SciER document leakage between {left} and {right}")
    return {"splits": output, "document_overlap": overlaps}
