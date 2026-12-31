"""Convert trusted, selected WISE meaning graphs into learning experiences.

Candidate interpretations and model-generated dependency hypotheses are excluded
unless their evidence source is explicitly trusted by the caller.
"""

from __future__ import annotations

from typing import Mapping, Iterable

from .learning_memory_v1 import LearningEvidence, LearningExperience, stable_digest
from .utterance_meaning_v1 import UtteranceMeaning


def experiences_from_utterance_meaning(
    meaning: UtteranceMeaning,
    *,
    source: str,
    source_ref: str,
    document_id: str,
    split: str,
    trusted_evidence_sources: Iterable[str],
    roleset_by_predicate: Mapping[str, str],
    participant_upos_by_mention_id: Mapping[str, str] | None = None,
    objective: str = "predicate_role",
) -> tuple[LearningExperience, ...]:
    """Extract predicate-role labels only from explicitly trusted evidence.

    A role is eligible only when its event is selected and asserted/inferred,
    the predicate has a lemma, the caller supplies its frame/roleset ID, and
    every evidence record supporting the event/role is in the trusted source
    allowlist. Unknown participant POS is represented as X rather than
    inferred from syntax or guessed from the surface string.
    """
    if not isinstance(meaning, UtteranceMeaning):
        raise TypeError("meaning must be a validated UtteranceMeaning object")
    trusted = frozenset(str(item).strip() for item in trusted_evidence_sources if str(item).strip())
    if not trusted:
        raise ValueError("trusted_evidence_sources must not be empty")
    if split not in {"train", "dev", "test"}:
        raise ValueError("split must be train, dev, or test")

    evidence_by_id = {item.evidence_id: item for item in meaning.evidence}
    predicates = {item.predicate_id: item for item in meaning.predicates}
    mentions = {item.mention_id: item for item in meaning.mentions}
    upos_by_mention = dict(participant_upos_by_mention_id or {})
    output: list[LearningExperience] = []

    for event in meaning.events:
        if event.status != "selected" or event.claim_status not in {"asserted", "inferred"}:
            continue
        predicate = predicates.get(event.predicate_id)
        if predicate is None or not predicate.lemma:
            continue
        roleset = roleset_by_predicate.get(predicate.predicate_id)
        if not roleset or not str(roleset).strip():
            # A WordNet sense ID is not silently treated as a PropBank/NomBank roleset.
            continue

        for participant in event.participants:
            role = str(participant.semantic_role).strip()
            grammatical = str(participant.grammatical_role or "").strip()
            if not role or role in {"unresolved", "unknown"} or not grammatical:
                continue
            mention = mentions.get(participant.mention_id)
            if mention is None:
                continue

            evidence_ids = tuple(sorted(set(
                (*event.evidence_ids, *predicate.evidence_ids,
                 *participant.evidence_ids, *mention.evidence_ids)
            )))
            if not evidence_ids or any(item_id not in evidence_by_id for item_id in evidence_ids):
                continue
            evidence_rows = tuple(evidence_by_id[item_id] for item_id in evidence_ids)
            if any(item.source not in trusted for item in evidence_rows):
                continue

            participant_upos = str(upos_by_mention.get(mention.mention_id, "X")).upper()
            if not participant_upos:
                participant_upos = "X"
            refs = tuple(LearningEvidence(
                evidence_id=item.evidence_id,
                kind=item.kind,
                source=item.source,
                source_ref=item.source_ref or f"{source_ref}#{item.evidence_id}",
                confidence=item.confidence,
            ) for item in evidence_rows)

            row_ref = f"{source_ref}#{event.event_id}:{mention.mention_id}"
            example_id = "meaning-role-" + stable_digest({
                "objective": objective, "source": source,
                "source_ref": row_ref, "document_id": document_id,
            })[:24]
            output.append(LearningExperience(
                example_id=example_id,
                objective=objective,
                inputs={
                    "text": meaning.text,
                    "predicate_lemma": predicate.lemma,
                    "lemma": predicate.lemma,
                    "participant_surface": mention.surface,
                    "grammatical_relation": grammatical,
                    "participant_upos": participant_upos,
                },
                target={"roleset": str(roleset).strip(), "role": role},
                source=source,
                source_ref=row_ref,
                document_id=document_id,
                split=split,
                evidence=refs,
                metadata={
                    "utterance_id": meaning.utterance_id,
                    "event_id": event.event_id,
                    "predicate_id": predicate.predicate_id,
                    "mention_id": mention.mention_id,
                    "claim_status": event.claim_status,
                    "selection_status": event.status,
                },
            ))

    return tuple(sorted(output, key=lambda item: item.example_id))
