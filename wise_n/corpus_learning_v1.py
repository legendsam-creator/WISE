"""Corpus-to-shared-learning adapters for SemCor, MASC, UD and GUM.

Annotation schemes stay separate: UD dependencies are syntax, PropBank/NomBank
roles are predicate-specific, SemCor labels are WordNet synsets, and GUM
coreference, bridging and eRST relations are distinct objectives.
"""
from __future__ import annotations

import hashlib
import json
import re
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Iterable

from .learning_memory_v1 import LearningEvidence, LearningExperience, canonical_json, stable_digest


def _evidence(source: str, ref: str) -> tuple[LearningEvidence, ...]:
    return (LearningEvidence(
        evidence_id="ev-" + stable_digest([source, ref])[:24],
        kind="human_corpus_annotation", source=source, source_ref=ref,
        confidence=1.0,
    ),)


def _row(*, objective: str, inputs: Mapping[str, Any], target: Any,
         source: str, ref: str, document_id: str, split: str,
         metadata: Mapping[str, Any] | None = None) -> LearningExperience:
    return LearningExperience(
        example_id="exp-" + stable_digest([objective, source, ref])[:24],
        objective=objective, inputs=dict(inputs), target=target,
        source=source, source_ref=ref, document_id=document_id, split=split,
        evidence=_evidence(source, ref), metadata=dict(metadata or {}),
    )


def _tokens(text: str) -> tuple[str, ...]:
    return tuple(x.casefold() for x in re.findall(r"[^\W_]+(?:['’][^\W_]+)?", text))


def _feature_set(*items: Iterable[str]) -> list[str]:
    return sorted({str(x) for group in items for x in group if str(x)})


def semcor_experiences_from_document(
    document: Mapping[str, Any], *, document_id: str, genre: str, split: str,
    source: str = "Global-WordNet-SemCor",
) -> tuple[LearningExperience, ...]:
    """Use WISE's existing SemCor token/lemma/POS/context featurizer."""
    from .word_sense_v16 import document_split, examples_from_semcor_document

    if split not in {"train", "dev", "test"}:
        raise ValueError("split must be train, dev, or test")
    expected = document_split(document_id, genre)
    if split != expected:
        raise ValueError(f"SemCor document belongs to {expected}, not {split}")
    examples, stats = examples_from_semcor_document(
        dict(document), document_id=document_id, genre=genre,
    )
    if stats.get("malformed_sentences") or stats.get("malformed_annotations"):
        raise ValueError("SemCor document has malformed rows")
    output = []
    for item in examples:
        ref = f"{genre}/{document_id}/{item.sentence_id}/token-{item.token_index}"
        output.append(_row(
            objective="word_sense",
            inputs={
                "lemma": item.lemma, "part_of_speech": item.part_of_speech,
                "genre": item.genre, "document_id": item.document_id,
                "sentence_id": item.sentence_id, "token_index": item.token_index,
                "context_terms": list(item.context_terms),
                "context_features": list(item.context_features),
            },
            target={"synset_id": item.gold_synset_id},
            source=source, ref=ref, document_id=f"{genre}/{document_id}",
            split=split,
            metadata={"annotation_scheme": "WordNet synset / OEWN key",
                      "sentence_id": item.sentence_id,
                      "token_index": item.token_index},
        ))
    return tuple(sorted(output, key=lambda x: x.example_id))


def _distance_bucket(distance: int) -> str:
    return "1" if distance <= 1 else "2-3" if distance <= 3 else "4-7" if distance <= 7 else "8+"


def _position_bucket(index: int, length: int) -> str:
    if length <= 1:
        return "only"
    if index == 0:
        return "first"
    if index == length - 1:
        return "last"
    return "middle"


def _arc_features(head: Mapping[str, Any], dep: Mapping[str, Any],
                  head_id: int, dep_id: int,
                  sentence_rows: list[dict[str, Any]] | None = None) -> list[str]:
    direction = "root" if head_id == 0 else "left" if head_id < dep_id else "right"
    distance = 0 if head_id == 0 else abs(head_id - dep_id)
    hl, dl = str(head["lemma"]).casefold(), str(dep["lemma"]).casefold()
    hu, du = str(head["upos"]), str(dep["upos"])
    features = [
        f"head_upos={hu}", f"dependent_upos={du}",
        f"direction={direction}", f"distance={_distance_bucket(distance)}",
        f"head_lemma={hl}", f"dependent_lemma={dl}",
        f"lexical_pair={hl}:{dl}", f"upos_pair={hu}:{du}",
    ]
    if not sentence_rows:
        return _feature_set(features)
    ordered = sorted(sentence_rows, key=lambda row: int(row["id"]))
    position = {int(row["id"]): index for index, row in enumerate(ordered)}
    sentence_length = len(ordered)
    dep_position = position.get(dep_id)
    head_position = position.get(head_id)
    features.extend([
        f"sentence_length={_distance_bucket(sentence_length)}",
        f"dependent_position={_position_bucket(dep_position or 0, sentence_length)}",
    ])
    if head_id == 0 or head_position is None:
        features.append("head_position=root")
    else:
        features.append(f"head_position={_position_bucket(head_position, sentence_length)}")
    for role, token_id in (("head", head_id), ("dependent", dep_id)):
        token_position = position.get(token_id)
        if token_position is None:
            continue
        for offset in (-2, -1, 1, 2):
            neighbour_position = token_position + offset
            if 0 <= neighbour_position < sentence_length:
                neighbour = ordered[neighbour_position]
                features.extend([
                    f"{role}_context_{offset}_upos={neighbour['upos']}",
                    f"{role}_context_{offset}_lemma={str(neighbour['lemma']).casefold()}",
                ])
        morph = str(ordered[token_position].get("features", ""))
        if morph not in {"", "_"}:
            features.extend(f"{role}_morph={value}" for value in morph.split("|") if value)
        secondary_upos = str(ordered[token_position].get("secondary_upos", ""))
        if secondary_upos not in {"", "_"}:
            features.append(f"{role}_secondary_upos={secondary_upos}")
    if head_position is not None and dep_position is not None:
        low, high = sorted((head_position, dep_position))
        between = ordered[low + 1:high]
        features.extend([
            f"between_length={_distance_bucket(len(between))}",
            f"between_upos={'+'.join(str(row['upos']) for row in between[:4]) or 'none'}",
        ])
    return _feature_set(features)


def _dependency_examples(rows: list[dict[str, Any]], *, source: str,
                         document_id: str, sentence_id: str, split: str,
                         objective: str, prefix: str,
                         negatives_per_token: int = 2) -> list[LearningExperience]:
    by_id = {int(x["id"]): x for x in rows}
    output = []
    relation_objective = objective.removesuffix("_attachment") + "_relation"
    for dep in rows:
        dep_id, gold_head = int(dep["id"]), int(dep["head"])
        if gold_head and gold_head not in by_id:
            raise ValueError("dependency HEAD refers to a missing token")
        gold_head_row = by_id.get(gold_head, {
            "form": "ROOT", "lemma": "ROOT", "upos": "ROOT", "id": 0,
        })
        gold_features = _arc_features(
            gold_head_row, dep, gold_head, dep_id, sentence_rows=rows,
        )
        relation_ref = f"{prefix}/dependent-{dep_id}/gold-relation"
        output.append(_row(
            objective=relation_objective,
            inputs={
                "features": gold_features,
                "head_id": gold_head, "dependent_id": dep_id,
                "annotation_scheme": objective.removesuffix("_attachment"),
            },
            target={"relation": str(dep["relation"])},
            source=source, ref=relation_ref, document_id=document_id, split=split,
            metadata={"sentence_id": sentence_id, "gold_head_id": gold_head,
                      "dependent_id": dep_id, "gold_arc_only": True},
        ))
        distractors = sorted(
            (x for x in by_id if x != dep_id and x != gold_head),
            key=lambda x: (abs(x - dep_id),
                           hashlib.sha256(f"{prefix}:{dep_id}:{x}".encode()).hexdigest()),
        )
        # The negative budget includes ROOT, rather than adding ROOT in
        # addition to the requested budget. This bounds corpus expansion.
        negative_candidates = ([0] if gold_head != 0 else []) + distractors
        candidates = [gold_head, *negative_candidates[:negatives_per_token]]
        for head_id in candidates:
            head = by_id.get(head_id, {
                "form": "ROOT", "lemma": "ROOT", "upos": "ROOT", "id": 0,
            })
            positive = head_id == gold_head
            ref = f"{prefix}/dependent-{dep_id}/candidate-head-{head_id}"
            output.append(_row(
                objective=objective,
                inputs={
                    "features": _arc_features(head, dep, head_id, dep_id, sentence_rows=rows),
                    "head_id": head_id, "dependent_id": dep_id,
                    "annotation_scheme": objective.removesuffix("_attachment"),
                },
                target={"attached": positive},
                source=source, ref=ref, document_id=document_id, split=split,
                metadata={"sentence_id": sentence_id, "gold_head_id": gold_head,
                          "candidate_head_id": head_id, "dependent_id": dep_id},
            ))
    return output


def ud_conllu_experiences(
    text: str, *, source: str, split: str, document_namespace: str,
    negatives_per_token: int = 2,
) -> tuple[LearningExperience, ...]:
    """Convert official UD train/dev/test CoNLL-U; honour newdoc grouping."""
    if split not in {"train", "dev", "test"} or negatives_per_token < 1:
        raise ValueError("invalid split or negative-candidate budget")
    output: list[LearningExperience] = []
    current: list[dict[str, Any]] = []
    document_id: str | None = None
    sentence_id = "sentence-unknown"

    def flush():
        nonlocal current
        if not current:
            return
        doc = document_id or f"{document_namespace}/{sentence_id}"
        prefix = f"{doc}/{sentence_id}"
        for token in current:
            form, lemma = str(token["form"]), str(token["lemma"])
            feats = str(token["features"])
            if (form.isascii() and lemma.isascii() and form.isalpha()
                    and lemma.isalpha() and form.casefold() != lemma.casefold()
                    and feats not in {"", "_"}):
                ref = f"{prefix}/token-{token['id']}"
                output.append(_row(
                    objective="morphology",
                    inputs={"form": form, "features": feats, "upos": token["upos"]},
                    target={"lemma": lemma.casefold()},
                    source=source, ref=ref, document_id=doc, split=split,
                    metadata={"sentence_id": sentence_id, "annotation_scheme": "UD FEATS"},
                ))
        output.extend(_dependency_examples(
            current, source=source, document_id=doc, sentence_id=sentence_id,
            split=split, objective="ud_dependency_attachment", prefix=prefix,
            negatives_per_token=negatives_per_token,
        ))
        current = []

    for line in text.splitlines() + [""]:
        if line.startswith("# newdoc id = "):
            flush()
            document_id = line.split("=", 1)[1].strip()
            if not document_id:
                raise ValueError("empty CoNLL-U newdoc ID")
        elif line.startswith("# sent_id = "):
            sentence_id = line.split("=", 1)[1].strip()
        elif not line.strip():
            flush()
        elif line.startswith("#"):
            continue
        else:
            fields = line.split("\t")
            if len(fields) != 10:
                raise ValueError("CoNLL-U row must have ten columns")
            if not fields[0].isdigit():
                continue
            try:
                token_id = int(fields[0])
                head_id = int(fields[6]) if fields[6] != "_" else 0
            except ValueError as exc:
                raise ValueError("invalid CoNLL-U token ID or HEAD") from exc
            current.append({
                "id": token_id, "form": fields[1], "lemma": fields[2],
                "upos": fields[3], "features": fields[5],
                "head": head_id, "relation": fields[7],
            })
    return tuple(sorted(output, key=lambda x: x.example_id))


def _penn_upos(tag: str) -> str:
    value = tag.upper()
    if value.startswith("NNP"):
        return "PROPN"
    if value.startswith("NN"):
        return "NOUN"
    if value.startswith("VB"):
        return "VERB"
    if value.startswith("JJ"):
        return "ADJ"
    if value.startswith("RB"):
        return "ADV"
    if value in {"PRP", "PRP$", "WP", "WP$"}:
        return "PRON"
    if value == "IN":
        return "ADP"
    if value == "TO":
        return "PART"
    if value.startswith("DT"):
        return "DET"
    if value == "CC":
        return "CCONJ"
    if value == "MD":
        return "AUX"
    if value == "CD":
        return "NUM"
    return "X"


def masc_conll2008_experiences(
    text: str, *, document_id: str, split: str,
    source: str = "MASC-PropBank-NomBank-CoNLL", negatives_per_token: int = 2,
) -> tuple[LearningExperience, ...]:
    """Import the 12-column-base CoNLL-2008 MASC syntax and predicate ARG tags.

    Base fields: ID, FORM, LEMMA, GPOS, PPOS, SPLIT_FORM, SPLIT_LEMMA,
    PPOSS, HEAD, DEPREL, PRED. One ARG column follows for each predicate
    declared in PRED. Tabs are preserved so empty PRED/ARG cells never shift.
    """
    if split not in {"train", "dev", "test"} or negatives_per_token < 1:
        raise ValueError("invalid split or negative-candidate budget")
    output: list[LearningExperience] = []
    current: list[list[str]] = []
    sentence_id: str | None = None
    sentence_ordinal = 0

    def flush():
        nonlocal current, sentence_id, sentence_ordinal
        if not current:
            return
        if any(len(row) < 10 for row in current):
            widths = dict(sorted(Counter(len(row) for row in current).items()))
            raise ValueError(
                f"MASC CoNLL row is missing a required gold dependency column; "
                f"observed tab-column widths={widths}"
            )
        predicates = []
        for index, row in enumerate(current):
            roleset = row[10].strip() if len(row) > 10 else "_"
            if roleset not in {"", "_", "*"}:
                predicates.append((index, roleset))
        required_width = 11 + len(predicates)
        observed_width = max(len(row) for row in current)
        if observed_width > required_width:
            raise ValueError(
                "MASC CoNLL sentence has more ARG columns than declared PRED rolesets"
            )
        for row in current:
            row.extend(["_"] * (required_width - len(row)))

        sentence_ordinal += 1
        resolved_sentence_id = sentence_id or f"sentence-{sentence_ordinal}"
        arc_rows = []
        for row in current:
            try:
                token_id = int(row[0])
                head = int(row[8]) if row[8] != "_" else 0
            except ValueError as exc:
                raise ValueError("invalid MASC token ID or gold HEAD") from exc
            arc_rows.append({
                "id": token_id, "form": row[1], "lemma": row[2],
                "upos": _penn_upos(row[3]),
                "secondary_upos": _penn_upos(row[7]),
                "head": head, "relation": row[9],
            })
        prefix = f"{document_id}/{sentence_ordinal}/{resolved_sentence_id}"
        output.extend(_dependency_examples(
            arc_rows, source=source, document_id=document_id,
            sentence_id=resolved_sentence_id, split=split,
            objective="masc_dependency_attachment", prefix=prefix,
            negatives_per_token=negatives_per_token,
        ))
        for pred_col, (pred_index, roleset) in enumerate(predicates):
            pred = current[pred_index]
            lemma = pred[2] if pred[2] not in {"", "_"} else roleset.split(".", 1)[0]
            for arg_index, arg in enumerate(current):
                if pred_index == arg_index:
                    continue
                role = arg[11 + pred_col].strip()
                if role in {"", "_", "*", "V"}:
                    continue
                ref = f"{prefix}/predicate-{pred[0]}-{roleset}/argument-{arg[0]}"
                predicate_lemma = lemma.casefold()
                grammatical_relation = arg[9] if arg[9] != "_" else "unknown"
                participant_upos = _penn_upos(arg[3])
                predicate_upos = _penn_upos(pred[3])
                relative_distance = abs(pred_index - arg_index)
                role_features = _feature_set(
                    [f"predicate_lemma={predicate_lemma}",
                     f"grammatical_relation={grammatical_relation}",
                     f"participant_upos={participant_upos}",
                     f"predicate_upos={predicate_upos}",
                     f"predicate_position={_position_bucket(pred_index, len(current))}",
                     f"argument_position={_position_bucket(arg_index, len(current))}",
                     f"predicate_argument_order={'predicate_before_argument' if pred_index < arg_index else 'argument_before_predicate'}",
                     f"predicate_argument_distance={_distance_bucket(relative_distance)}",
                     f"sentence_length={_distance_bucket(len(current))}"],
                    [f"participant_token={token}" for token in _tokens(arg[1])],
                    [f"predicate_left_context={token}" for token in _tokens(" ".join(x[1] for x in current[max(0, pred_index-2):pred_index]))],
                    [f"predicate_right_context={token}" for token in _tokens(" ".join(x[1] for x in current[pred_index+1:pred_index+3]))],
                    [f"argument_left_context={token}" for token in _tokens(" ".join(x[1] for x in current[max(0, arg_index-2):arg_index]))],
                    [f"argument_right_context={token}" for token in _tokens(" ".join(x[1] for x in current[arg_index+1:arg_index+3]))],
                )
                output.append(_row(
                    objective="masc_predicate_role",
                    inputs={
                        "features": role_features,
                        "lemma": predicate_lemma,
                        "grammatical_relation": grammatical_relation,
                        "participant_upos": participant_upos,
                        "participant_surface": arg[1],
                        "predicate_upos": predicate_upos,
                    },
                    target={"roleset": roleset, "role": role},
                    source=source, ref=ref, document_id=document_id, split=split,
                    metadata={
                        "sentence_id": resolved_sentence_id,
                        "predicate_id": pred[0],
                        "argument_id": arg[0],
                        "annotation_scheme": "MASC CoNLL-2008 PropBank/NomBank ARG",
                    },
                ))
        current = []
        sentence_id = None

    for line in text.splitlines() + [""]:
        if line.startswith("# sent_id = "):
            if current:
                flush()
            sentence_id = line.split("=", 1)[1].strip()
        elif not line.strip():
            flush()
        elif line.startswith("#"):
            continue
        else:
            if "\t" not in line:
                raise ValueError("MASC CoNLL-2008 rows must be tab-separated")
            current.append(line.rstrip("\r\n").split("\t"))
    return tuple(sorted(output, key=lambda x: x.example_id))

def read_corpus_split_manifest(path: str | Path, split: str) -> tuple[str, ...]:
    if split not in {"train", "dev", "test"}:
        raise ValueError("split must be train, dev, or test")
    active, documents = None, []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            active = line[3:].strip().casefold()
        elif active == split and line.strip().startswith("* "):
            documents.append(line.strip()[2:])
    if not documents or len(documents) != len(set(documents)):
        raise ValueError(f"split {split!r} is empty or contains duplicate documents")
    return tuple(documents)


def gum_coreference_experiences(
    gum_root: str | Path, *, document_id: str, split: str,
    max_negative_antecedents: int = 8,
) -> tuple[LearningExperience, ...]:
    """Import explicit WebAnno coreference and bridging links from one GUM document."""
    from benchmarks.gum_document_eval_v1 import (
        ALLOWED_GENRES, ENTITY_ID_RE, TARGET_RE, _mention_records,
        _read_tei_sentence_structure, _read_webanno, _coreference_clusters,
    )
    if split not in {"train", "dev", "test"} or max_negative_antecedents < 1:
        raise ValueError("invalid split or negative-antecedent budget")
    parts = document_id.split("_", 2)
    genre = parts[1] if len(parts) > 1 else ""
    if genre not in ALLOWED_GENRES:
        raise ValueError(f"GUM genre is not in the explicit license allowlist: {document_id}")
    root = Path(gum_root)
    if document_id not in read_corpus_split_manifest(root / "splits.md", split):
        raise ValueError("GUM document is not assigned to the requested official split")
    tsv = root / "_build" / "src" / "tsv" / f"{document_id}.tsv"
    tei = root / "_build" / "src" / "xml" / f"{document_id}.xml"
    if not tsv.is_file() or not tei.is_file():
        raise FileNotFoundError(f"missing GUM TSV/XML pair for {document_id}")
    blocks, structure = _read_webanno(tsv), _read_tei_sentence_structure(tei)
    if len(blocks) != len(structure):
        raise ValueError("GUM sentence alignment mismatch")
    mentions, token_mentions, identity_groups = _mention_records(blocks)
    coref_edges, bridge_edges = set(), []
    for block in blocks:
        for token in block["rows"]:
            types, targets = token["coref_types"].split("|"), token["coref_targets"].split("|")
            if len(types) != len(targets):
                raise ValueError("GUM relation types and targets are misaligned")
            for relation, target_ref in zip(types, targets):
                if relation == "_" and target_ref == "_":
                    continue
                match = TARGET_RE.fullmatch(target_ref)
                if not match:
                    raise ValueError("invalid GUM relation target")
                target_token, target_id, source_id = match.groups()
                if source_id not in ENTITY_ID_RE.findall(token["entity"]):
                    raise ValueError("GUM source mention does not match annotated token")
                if target_id not in token_mentions.get(target_token, set()):
                    raise ValueError("GUM target mention does not match referenced token")
                if relation == "coref":
                    coref_edges.add((source_id, target_id))
                elif relation.startswith("bridge:"):
                    bridge_edges.append((source_id, target_id, relation.split(":", 1)[1]))
    clusters = _coreference_clusters(mentions, identity_groups, coref_edges)
    cluster_for = {mention: cluster for cluster, members in clusters.items() for mention in members}
    paragraph_for = {index: paragraph for index, (_, paragraph) in enumerate(structure)}
    ordered = sorted(mentions.items(), key=lambda x: (x[1]["utterance_index"], x[1]["span"][0], x[0]))
    surfaces = {}
    for mention_id, record in ordered:
        s = record["utterance_index"]
        a, b = record["span"]
        surfaces[mention_id] = blocks[s]["text"][a:b]
    pronouns = {"he", "him", "his", "she", "her", "hers", "it", "its",
                "they", "them", "their", "theirs", "this", "that", "these", "those",
                "who", "whom", "which"}
    output = []
    for index, (source_id, source_record) in enumerate(ordered):
        prior = ordered[:index]
        positives = [(mid, rec) for mid, rec in prior if cluster_for[mid] == cluster_for[source_id]]
        negatives = [(mid, rec) for mid, rec in prior if cluster_for[mid] != cluster_for[source_id]][-max_negative_antecedents:]
        for target_id, target_record in positives + negatives:
            src, tgt = surfaces[source_id], surfaces[target_id]
            distance = source_record["utterance_index"] - target_record["utterance_index"]
            same_para = paragraph_for[source_record["utterance_index"]] == paragraph_for[target_record["utterance_index"]]
            ref = f"{document_id}/coref/{source_id}/{target_id}"
            feats = _feature_set(
                [f"source_pronoun={str(src.casefold() in pronouns).lower()}",
                 f"source_surface={src.casefold()}", f"target_surface={tgt.casefold()}",
                 f"same_paragraph={str(same_para).lower()}",
                 f"same_sentence={str(distance == 0).lower()}",
                 f"sentence_distance={_distance_bucket(distance)}"],
                [f"source_token={x}" for x in _tokens(src)],
                [f"target_token={x}" for x in _tokens(tgt)],
            )
            output.append(_row(
                objective="coreference_link",
                inputs={"features": feats, "source_mention": source_id, "target_mention": target_id},
                target={"coreferent": cluster_for[source_id] == cluster_for[target_id]},
                source="GUM-WebAnno-Coreference", ref=ref,
                document_id=document_id, split=split,
                metadata={"annotation_scheme": "GUM typed WebAnno coreference",
                          "human_gold": True, "source_mention_id": source_id,
                          "target_mention_id": target_id},
            ))
    bridge_by_source: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    for source_id, target_id, relation in bridge_edges:
        if source_id not in mentions or target_id not in mentions:
            raise ValueError("GUM bridging edge references an unknown mention")
        bridge_by_source[source_id][target_id].update(
            value.strip() for value in relation.split(";") if value.strip()
        )
    ordered_ids = [mention_id for mention_id, _ in ordered]
    mention_position = {mention_id: index for index, mention_id in enumerate(ordered_ids)}
    for source_id, source_record in ordered:
        source_index = mention_position[source_id]
        prior_ids = ordered_ids[:source_index]
        positive_targets = bridge_by_source.get(source_id, {})
        negative_ids = [
            target_id for target_id in prior_ids
            if target_id not in positive_targets
        ]
        # Identical deterministic candidate policy in train and development.
        # This prevents the classifier's positive/negative prior being distorted
        # by split-specific negative downsampling.
        negative_ids = negative_ids[-max_negative_antecedents:]
        candidates = [
            (target_id, ";".join(sorted(relations)))
            for target_id, relations in positive_targets.items()
        ]
        candidates.extend((target_id, "__NO_BRIDGE__") for target_id in negative_ids)
        for target_id, relation in candidates:
            src, tgt = surfaces[source_id], surfaces[target_id]
            source_utterance = source_record["utterance_index"]
            target_utterance = mentions[target_id]["utterance_index"]
            distance = source_utterance - target_utterance
            same_para = (
                paragraph_for[source_utterance] == paragraph_for[target_utterance]
            )
            source_tokens, target_tokens = set(_tokens(src)), set(_tokens(tgt))
            overlap = source_tokens.intersection(target_tokens)
            features = _feature_set(
                [f"source_surface={src.casefold()}",
                 f"target_surface={tgt.casefold()}",
                 f"sentence_distance={_distance_bucket(abs(distance))}",
                 f"same_paragraph={str(same_para).lower()}",
                 f"source_pronoun={str(src.casefold() in pronouns).lower()}",
                 f"source_target_token_overlap={str(bool(overlap)).lower()}",
                 f"source_target_order={'source_after_target' if distance >= 0 else 'source_before_target'}"],
                [f"source_token={x}" for x in source_tokens],
                [f"target_token={x}" for x in target_tokens],
            )
            ref = f"{document_id}/bridge/{source_id}/{target_id}/{relation}"
            output.append(_row(
                objective="bridging_relation",
                inputs={"features": features,
                        "source_mention": source_id, "target_mention": target_id},
                target={"relation": relation},
                source="GUM-WebAnno-Bridging", ref=ref,
                document_id=document_id, split=split,
                metadata={"annotation_scheme": "GUM typed bridging relation",
                          "source_mention_id": source_id, "target_mention_id": target_id,
                          "negative_candidate": relation == "__NO_BRIDGE__"},
            ))
    return tuple(sorted(output, key=lambda x: x.example_id))


def gum_erst_experiences(
    content: str | bytes, *, document_id: str, split: str,
    split_manifest: str | Path,
    source: str = "GUM-eRST",
) -> tuple[LearningExperience, ...]:
    """Import GUM native .rs4 segment/group rhetorical relations and signal features."""
    if split not in {"train", "dev", "test"}:
        raise ValueError("split must be train, dev, or test")
    if document_id not in read_corpus_split_manifest(split_manifest, split):
        raise ValueError("GUM eRST document is not assigned to the requested official split")
    raw = content.decode("utf-8") if isinstance(content, bytes) else content
    root = ET.fromstring(raw)
    body = root.find(".//body")
    if body is None:
        raise ValueError("GUM eRST document has no body")
    rel_types = {e.get("name", ""): e.get("type", "unknown")
                 for e in root.findall(".//header/relations/rel")}
    nodes, order = {}, []
    for element in list(body):
        kind = element.tag.rsplit("}", 1)[-1]
        if kind not in {"segment", "group"}:
            continue
        node_id = element.get("id")
        if not node_id or node_id in nodes:
            raise ValueError("GUM eRST node IDs must be unique and non-empty")
        nodes[node_id] = {
            "kind": kind, "text": (element.text or "").strip(),
            "parent": element.get("parent"), "relation": element.get("relname", "span"),
            "nuclearity": element.get("type", "segment") if kind == "group" else "segment",
        }
        order.append(node_id)
    if not nodes:
        raise ValueError("GUM eRST document has no segments or groups")

    def node_text(node_id: str, seen: set[str] | None = None) -> str:
        seen = set() if seen is None else seen
        if node_id in seen:
            raise ValueError("cycle in GUM eRST node hierarchy")
        seen.add(node_id)
        node = nodes[node_id]
        if node["kind"] == "segment":
            return node["text"]
        children = [child for child in order if nodes[child]["parent"] == node_id]
        return " ".join(node_text(child, seen.copy()) for child in children)

    signals: dict[str, list[str]] = defaultdict(list)
    for signal in root.findall(".//signals/signal"):
        if signal.get("source"):
            signals[signal.get("source")].append(
                f"signal={signal.get('type', 'unknown')}:{signal.get('subtype', 'unknown')}"
            )
    leaves = [x for x in order if nodes[x]["kind"] == "segment"]
    children_by_parent: dict[str, list[str]] = defaultdict(list)
    for child_id in order:
        parent = nodes[child_id]["parent"]
        if parent in nodes:
            children_by_parent[str(parent)].append(child_id)
    child_positions = {
        child_id: (index, len(children))
        for children in children_by_parent.values()
        for index, child_id in enumerate(children)
    }
    leaf_positions = {leaf_id: index for index, leaf_id in enumerate(leaves)}

    def depth(node_id: str) -> int:
        seen: set[str] = set()
        value, result = node_id, 0
        while value in nodes and nodes[value]["parent"] in nodes:
            value = str(nodes[value]["parent"])
            if value in seen:
                raise ValueError("cycle in GUM eRST node hierarchy")
            seen.add(value)
            result += 1
        return result

    output = []
    for node_id in order:
        node = nodes[node_id]
        parent_id, relation = node["parent"], str(node["relation"])
        if relation in {"", "span"} or not parent_id:
            continue
        if parent_id not in nodes:
            raise ValueError("GUM eRST node refers to missing parent")
        unit, parent = node_text(node_id), node_text(parent_id)
        if not unit:
            continue
        siblings = children_by_parent.get(parent_id, [])
        child_index, child_count = child_positions.get(node_id, (0, 1))
        previous_sibling = nodes[siblings[child_index - 1]] if child_index > 0 else None
        next_sibling = nodes[siblings[child_index + 1]] if child_index + 1 < len(siblings) else None
        leaf_position = leaf_positions.get(node_id, -1)
        neighbours = (
            leaves[max(0, leaf_position - 1):leaf_position]
            + leaves[leaf_position + 1:leaf_position + 2]
        ) if leaf_position >= 0 else []
        structure_features = [
            f"unit_kind={node['kind']}",
            f"parent_kind={nodes[parent_id]['kind']}",
            f"parent_nuclearity={nodes[parent_id]['nuclearity']}",
            f"unit_depth={_distance_bucket(depth(node_id))}",
            f"parent_child_count={_distance_bucket(child_count)}",
            f"child_position={_position_bucket(child_index, child_count)}",
            f"previous_sibling_kind={previous_sibling['kind'] if previous_sibling else 'none'}",
            f"next_sibling_kind={next_sibling['kind'] if next_sibling else 'none'}",
        ]
        relation_features = _feature_set(
            structure_features,
            [f"unit_token={x}" for x in _tokens(unit)],
            [f"parent_token={x}" for x in _tokens(parent)],
            [f"previous_sibling_token={x}" for x in _tokens(previous_sibling["text"] if previous_sibling else "")],
            [f"next_sibling_token={x}" for x in _tokens(next_sibling["text"] if next_sibling else "")],
            [f"context_token={t}" for n in neighbours for t in _tokens(nodes[n]["text"])],
            signals.get(node_id, []),
        )
        nuclearity_features = _feature_set(
            structure_features,
            [f"parent_context_token={x}" for x in _tokens(parent)],
            [f"sibling_context_token={x}" for sibling in (previous_sibling, next_sibling)
             if sibling for x in _tokens(sibling["text"])],
            signals.get(node_id, []),
        )
        ref = f"{document_id}/erst/{node_id}"
        output.append(_row(
            objective="discourse_relation",
            inputs={
                "features": relation_features,
                "relation_features": relation_features,
                "nuclearity_features": nuclearity_features,
            },
            target={"relation": relation, "relation_type": rel_types.get(relation, "unknown"),
                    "nuclearity": node["nuclearity"]},
            source=source, ref=ref, document_id=document_id, split=split,
            metadata={"annotation_scheme": "GUM eRST .rs4",
                      "node_id": node_id, "parent_id": parent_id,
                      "signal_count": len(signals.get(node_id, [])),
                      "tree_depth": depth(node_id), "parent_child_count": child_count},
        ))
    return tuple(sorted(output, key=lambda x: x.example_id))


class SparseCategoricalCorpusAdapter:
    """Conservative sparse categorical learner over explicit corpus features."""
    def __init__(self, *, name: str, objective: str,
                 min_support_documents: int = 2, min_confidence: float = 0.55,
                 min_margin: float = 0.08, alpha: float = 0.5):
        if min_support_documents < 1 or not 0.5 < min_confidence <= 1.0:
            raise ValueError("invalid support or confidence threshold")
        if not 0.0 <= min_margin < 1.0 or not 0.0 < alpha <= 10.0:
            raise ValueError("invalid margin or smoothing")
        self.name, self.objective = name, objective
        self.min_support_documents = min_support_documents
        self.min_confidence, self.min_margin, self.alpha = min_confidence, min_margin, alpha

    def fit(self, examples: tuple[LearningExperience, ...]) -> dict[str, Any]:
        labels: Counter[str] = Counter()
        counts: dict[str, Counter[str]] = defaultdict(Counter)
        feature_totals: Counter[str] = Counter()
        docs: dict[str, set[str]] = defaultdict(set)
        vocabulary: set[str] = set()
        for item in examples:
            label = json.dumps(item.target, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            labels[label] += 1
            docs[label].add(f"{item.source}\x1f{item.document_id}")
            features = set(str(x) for x in item.inputs.get("features", []))
            feature_totals[label] += len(features)
            for feature in features:
                vocabulary.add(feature)
                counts[label][feature] += 1
        return {
            "labels": dict(sorted(labels.items())),
            "counts": {k: dict(sorted(v.items())) for k, v in sorted(counts.items())},
            "feature_totals": dict(sorted(feature_totals.items())),
            "documents": {k: len(v) for k, v in sorted(docs.items())},
            "vocabulary": sorted(vocabulary),
            "scoring": "multinomial_naive_bayes_binary_features_v2",
        }

    def predict(self, model: dict[str, Any], inputs: Mapping[str, Any]) -> Any | None:
        labels = model["labels"]
        if not labels:
            return None
        features = set(str(x) for x in inputs.get("features", []))
        total = sum(labels.values())
        scores = []
        for label, count in labels.items():
            if model["documents"].get(label, 0) < self.min_support_documents:
                continue
            score = __import__("math").log(
                (count + self.alpha) / (total + self.alpha * len(labels))
            )
            observed = model["counts"].get(label, {})
            feature_total = int(model.get("feature_totals", {}).get(label, count))
            vocabulary_size = max(1, len(model.get("vocabulary", ())))
            for feature in features:
                score += __import__("math").log(
                    (observed.get(feature, 0) + self.alpha) /
                    (feature_total + self.alpha * vocabulary_size)
                )
            scores.append((label, score))
        if not scores:
            return None
        scores.sort(key=lambda x: (-x[1], x[0]))
        peak = scores[0][1]
        weights = [__import__("math").exp(max(-700.0, score - peak)) for _, score in scores]
        denominator = sum(weights)
        confidence = weights[0] / denominator
        runner = weights[1] / denominator if len(weights) > 1 else 0.0
        if confidence < self.min_confidence or confidence - runner < self.min_margin:
            return None
        return json.loads(scores[0][0])

    @staticmethod
    def fingerprint(model: dict[str, Any]) -> dict[str, Any]:
        return model


class UDDependencyAttachmentAdapter(SparseCategoricalCorpusAdapter):
    def __init__(self, **kwargs):
        super().__init__(name="ud-dependency-attachment-v1",
                         objective="ud_dependency_attachment", **kwargs)


class UDDependencyRelationAdapter(SparseCategoricalCorpusAdapter):
    def __init__(self, **kwargs):
        super().__init__(name="ud-dependency-relation-v1",
                         objective="ud_dependency_relation", **kwargs)


class MASCDependencyAttachmentAdapter(SparseCategoricalCorpusAdapter):
    def __init__(self, **kwargs):
        super().__init__(name="masc-dependency-attachment-v1",
                         objective="masc_dependency_attachment", **kwargs)


class MASCDependencyRelationAdapter(SparseCategoricalCorpusAdapter):
    def __init__(self, **kwargs):
        super().__init__(name="masc-dependency-relation-v1",
                         objective="masc_dependency_relation", **kwargs)


class CoreferenceLinkAdapter(SparseCategoricalCorpusAdapter):
    def __init__(self, **kwargs):
        super().__init__(name="document-coreference-link-v1",
                         objective="coreference_link", **kwargs)


class BridgingRelationAdapter(SparseCategoricalCorpusAdapter):
    """Two-stage bridging learner with independent multi-label relation heads."""

    def __init__(self, **kwargs):
        super().__init__(name="document-bridging-relation-v1",
                         objective="bridging_relation", **kwargs)

    @staticmethod
    def _relations(item: LearningExperience) -> set[str]:
        raw = str(item.target.get("relation", ""))
        if raw in {"", "__NO_BRIDGE__"}:
            return set()
        return {value.strip() for value in raw.split(";") if value.strip()}

    def fit(self, examples: tuple[LearningExperience, ...]) -> dict[str, Any]:
        link_examples = tuple(
            replace(item, target={"has_bridge": bool(self._relations(item))})
            for item in examples
        )
        positive_examples = tuple(item for item in examples if self._relations(item))
        relation_names = sorted({
            relation for item in positive_examples for relation in self._relations(item)
        })
        relation_models = {}
        for relation in relation_names:
            projected = tuple(
                replace(item, target={"present": relation in self._relations(item)})
                for item in positive_examples
            )
            relation_models[relation] = SparseCategoricalCorpusAdapter.fit(self, projected)
        return {
            "link_model": SparseCategoricalCorpusAdapter.fit(self, link_examples),
            "relation_models": relation_models,
            "relation_names": relation_names,
            "representation": "binary_link_plus_independent_typed_relations_v1",
        }

    def predict(self, model: dict[str, Any], inputs: Mapping[str, Any]) -> Any | None:
        link = SparseCategoricalCorpusAdapter.predict(self, model["link_model"], inputs)
        if link is None:
            return None
        if not link["has_bridge"]:
            return {"relation": "__NO_BRIDGE__"}
        predicted_relations = []
        for relation in model["relation_names"]:
            prediction = SparseCategoricalCorpusAdapter.predict(
                self, model["relation_models"][relation], inputs,
            )
            if prediction is not None and prediction["present"]:
                predicted_relations.append(relation)
        if not predicted_relations:
            return None
        return {"relation": ";".join(sorted(predicted_relations))}

    def validation_diagnostics(
        self, model: Mapping[str, Any],
        examples: tuple[LearningExperience, ...],
    ) -> dict[str, Any]:
        gold_positive = predicted_positive = true_positive = 0
        per_relation = {}
        answered = correct = 0
        for item in examples:
            gold_relations = self._relations(item)
            gold_positive += bool(gold_relations)
            prediction = self.predict(model, item.inputs)
            if prediction is not None:
                answered += 1
                correct += canonical_json(prediction) == canonical_json(item.target)
                predicted_relations = self._relations(
                    replace(item, target=prediction)
                )
                predicted_positive += bool(predicted_relations)
                true_positive += bool(gold_relations and predicted_relations)
            predicted_relations = (
                self._relations(replace(item, target=prediction))
                if prediction is not None else set()
            )
            for relation in gold_relations | predicted_relations:
                stats = per_relation.setdefault(
                    relation, {"gold": 0, "predicted": 0, "true_positive": 0}
                )
                if relation in gold_relations:
                    stats["gold"] += 1
                if relation in predicted_relations:
                    stats["predicted"] += 1
                if relation in gold_relations and relation in predicted_relations:
                    stats["true_positive"] += 1
        link_threshold_sweep = []
        original_confidence = self.min_confidence
        try:
            for threshold in (0.55, 0.65, 0.75, 0.85, 0.90, 0.95, 0.98):
                self.min_confidence = threshold
                predicted = answered_links = true_positive_links = 0
                for item in examples:
                    gold = bool(self._relations(item))
                    link = SparseCategoricalCorpusAdapter.predict(
                        self, model["link_model"], item.inputs,
                    )
                    if link is None:
                        continue
                    answered_links += 1
                    if link["has_bridge"]:
                        predicted += 1
                        true_positive_links += int(gold)
                link_threshold_sweep.append({
                    "min_confidence": threshold,
                    "min_margin": self.min_margin,
                    "examples": len(examples),
                    "answered": answered_links,
                    "coverage": answered_links / len(examples) if examples else 0.0,
                    "gold_positive": gold_positive,
                    "predicted_positive": predicted,
                    "true_positive": true_positive_links,
                    "precision": true_positive_links / predicted if predicted else 0.0,
                    "recall": true_positive_links / gold_positive if gold_positive else 0.0,
                    "threshold_selected": False,
                })
        finally:
            self.min_confidence = original_confidence

        return {
            "representation": model["representation"],
            "link_threshold_sweep": link_threshold_sweep,
            "typed_relation_classes": len(model["relation_names"]),
            "training_link_label_counts": [
                {"target": json.loads(label), "count": count}
                for label, count in sorted(model["link_model"]["labels"].items())
            ],
            "typed_relation_metrics": {
                relation: {
                    **stats,
                    "recall": stats["true_positive"] / stats["gold"] if stats["gold"] else 0.0,
                    "precision": stats["true_positive"] / stats["predicted"] if stats["predicted"] else 0.0,
                }
                for relation, stats in sorted(per_relation.items())
            },
            "positive_link_precision": true_positive / predicted_positive if predicted_positive else 0.0,
            "positive_link_recall": true_positive / gold_positive if gold_positive else 0.0,
            "positive_link_gold": gold_positive,
            "positive_link_predicted": predicted_positive,
            "examples": len(examples), "answered": answered, "correct": correct,
            "accuracy": correct / len(examples) if examples else 0.0,
            "coverage": answered / len(examples) if examples else 0.0,
            "selective_accuracy": correct / answered if answered else 0.0,
            "link_min_support_documents": self.min_support_documents,
            "link_min_confidence": self.min_confidence,
            "link_min_margin": self.min_margin,
            "source_text_exported": False,
            "feature_values_exported": False,
        }

    @staticmethod
    def fingerprint(model: dict[str, Any]) -> dict[str, Any]:
        return model


class DiscourseRelationAdapter(SparseCategoricalCorpusAdapter):
    """Hierarchical eRST learner: relation family, relation within family, nuclearity."""

    def __init__(self, **kwargs):
        super().__init__(name="document-discourse-relation-v1",
                         objective="discourse_relation", **kwargs)

    @staticmethod
    def _project(examples, field: str, feature_key: str):
        return tuple(
            replace(
                item,
                inputs={
                    **item.inputs,
                    "features": item.inputs.get(feature_key, item.inputs.get("features", ())),
                },
                target=item.target[field],
            )
            for item in examples
        )

    def fit(self, examples: tuple[LearningExperience, ...]) -> dict[str, Any]:
        type_examples = self._project(examples, "relation_type", "relation_features")
        nuclearity_examples = self._project(examples, "nuclearity", "nuclearity_features")
        relation_type_model = super().fit(type_examples)
        nuclearity_model = super().fit(nuclearity_examples)
        by_type: dict[str, list[LearningExperience]] = defaultdict(list)
        for item in examples:
            by_type[str(item.target["relation_type"])].append(item)
        relation_models = {
            relation_type: SparseCategoricalCorpusAdapter.fit(
                self, self._project(tuple(rows), "relation", "relation_features"),
            )
            for relation_type, rows in sorted(by_type.items())
        }
        return {
            "relation_type": relation_type_model,
            "relation_by_type": relation_models,
            "nuclearity": nuclearity_model,
            "hierarchy": "relation_type_then_relation_v1",
        }

    def predict(self, model: dict[str, Any], inputs: Mapping[str, Any]) -> Any | None:
        relation_features = {
            **inputs, "features": inputs.get("relation_features", inputs.get("features", ())),
        }
        nuclearity_features = {
            **inputs, "features": inputs.get("nuclearity_features", inputs.get("features", ())),
        }
        relation_type = super().predict(model["relation_type"], relation_features)
        if relation_type is None:
            return None
        relation_model = model["relation_by_type"].get(str(relation_type))
        if relation_model is None:
            return None
        relation = super().predict(relation_model, relation_features)
        nuclearity = super().predict(model["nuclearity"], nuclearity_features)
        if relation is None or nuclearity is None:
            return None
        return {"relation": relation, "relation_type": relation_type, "nuclearity": nuclearity}

    def validation_diagnostics(
        self, model: Mapping[str, Any],
        examples: tuple[LearningExperience, ...],
    ) -> dict[str, Any]:
        total = len(examples)
        type_correct = type_answered = 0
        nuclearity_correct = nuclearity_answered = 0
        relation_conditional_correct = relation_conditional_answered = 0
        relation_e2e_correct = relation_e2e_answered = 0
        for item in examples:
            relation_features = {
                **item.inputs,
                "features": item.inputs.get("relation_features", item.inputs.get("features", ())),
            }
            nuclearity_features = {
                **item.inputs,
                "features": item.inputs.get("nuclearity_features", item.inputs.get("features", ())),
            }
            predicted_type = super().predict(model["relation_type"], relation_features)
            predicted_nuclearity = super().predict(model["nuclearity"], nuclearity_features)
            conditional_model = model["relation_by_type"].get(str(item.target["relation_type"]))
            if conditional_model is not None:
                conditional_relation = super().predict(conditional_model, relation_features)
                if conditional_relation is not None:
                    relation_conditional_answered += 1
                    relation_conditional_correct += conditional_relation == item.target["relation"]
            if predicted_type is not None:
                type_answered += 1
                type_correct += predicted_type == item.target["relation_type"]
                predicted_model = model["relation_by_type"].get(str(predicted_type))
                if predicted_model is not None:
                    predicted_relation = super().predict(predicted_model, relation_features)
                    if predicted_relation is not None:
                        relation_e2e_answered += 1
                        relation_e2e_correct += (
                            predicted_type == item.target["relation_type"]
                            and predicted_relation == item.target["relation"]
                        )
            if predicted_nuclearity is not None:
                nuclearity_answered += 1
                nuclearity_correct += predicted_nuclearity == item.target["nuclearity"]
        output = {
            "relation_type": {
                "examples": total, "answered": type_answered, "correct": type_correct,
                "accuracy": type_correct / total if total else 0.0,
                "coverage": type_answered / total if total else 0.0,
                "selective_accuracy": type_correct / type_answered if type_answered else 0.0,
            },
            "relation": {
                "examples": total, "answered": relation_e2e_answered,
                "correct": relation_e2e_correct,
                "accuracy": relation_e2e_correct / total if total else 0.0,
                "coverage": relation_e2e_answered / total if total else 0.0,
                "selective_accuracy": relation_e2e_correct / relation_e2e_answered if relation_e2e_answered else 0.0,
                "gold_type_conditional_answered": relation_conditional_answered,
                "gold_type_conditional_correct": relation_conditional_correct,
                "gold_type_conditional_accuracy": relation_conditional_correct / total if total else 0.0,
            },
            "nuclearity": {
                "examples": total, "answered": nuclearity_answered,
                "correct": nuclearity_correct,
                "accuracy": nuclearity_correct / total if total else 0.0,
                "coverage": nuclearity_answered / total if total else 0.0,
                "selective_accuracy": nuclearity_correct / nuclearity_answered if nuclearity_answered else 0.0,
            },
            "relation_type_classes": len(model["relation_type"]["labels"]),
            "fine_relation_classes_by_type": {
                key: len(value["labels"]) for key, value in model["relation_by_type"].items()
            },
            "feature_values_exported": False,
            "source_text_exported": False,
        }
        return output

    @staticmethod
    def fingerprint(model: dict[str, Any]) -> dict[str, Any]:
        return model


class SemCorWordSenseAdapter:
    """Use WISE's WordNet-constrained contextual log-odds WSD learner.

    The default feature weights were selected using the separate SemCor
    development protocol. Predictions remain evaluation hypotheses; this
    adapter does not promote raw ranking confidence to calibrated certainty.
    """
    name = "semcor-contextual-wsd-v1"
    objective = "word_sense"

    _DEFAULT_LOG_ODDS_OPTIONS = {
        "feature_alpha": 0.25,
        "prior_weight": 0.75,
        "context_scale": 0.3,
        "word_weight": 0.65,
        "position_weight": 1.25,
        "pos_weight": 0.75,
        "wide_context_weight": 0.0,
        "syntactic_weight": 0.75,
        "semantic_weight": 2.0,
        "role_relation_weight": 2.0,
    }
    _ALLOWED_PREDICTION_OPTIONS = frozenset(_DEFAULT_LOG_ODDS_OPTIONS)

    def __init__(
        self, wordnet_graph: Any, *, method: str = "contextual_log_odds",
        min_confidence: float = 0.0,
        prediction_options: Mapping[str, Any] | None = None,
    ):
        if method not in {"contextual_nb", "contextual_log_odds", "mfs"}:
            raise ValueError("unsupported WSD method")
        if not 0.0 <= min_confidence <= 1.0:
            raise ValueError("min_confidence must be between 0 and 1")
        options = (
            dict(self._DEFAULT_LOG_ODDS_OPTIONS)
            if method == "contextual_log_odds" else {}
        )
        if prediction_options is not None:
            unknown = set(prediction_options) - self._ALLOWED_PREDICTION_OPTIONS
            if unknown:
                raise ValueError(
                    "unsupported WSD prediction options: "
                    + ", ".join(sorted(str(item) for item in unknown))
                )
            options.update(prediction_options)
        self.graph = wordnet_graph
        self.method = method
        self.min_confidence = min_confidence
        self.prediction_options = options

    @staticmethod
    def _example(inputs: Mapping[str, Any], gold: str = ""):
        from .word_sense_v16 import WordSenseExample
        return WordSenseExample(
            document_id=str(inputs["document_id"]), genre=str(inputs["genre"]),
            sentence_id=str(inputs["sentence_id"]), token_index=int(inputs["token_index"]),
            lemma=str(inputs["lemma"]), part_of_speech=str(inputs["part_of_speech"]),
            gold_synset_id=gold,
            context_terms=tuple(str(x) for x in inputs.get("context_terms", [])),
            context_features=tuple(str(x) for x in inputs.get("context_features", [])),
        )

    def fit(self, examples: tuple[LearningExperience, ...]) -> Any:
        from .word_sense_v16 import SparseSenseDisambiguator
        model = SparseSenseDisambiguator()
        model.fit((self._example(item.inputs, str(item.target["synset_id"])) for item in examples),
                  self.graph)
        return model

    def predict(self, model: Any, inputs: Mapping[str, Any]) -> Any | None:
        prediction = model.predict(
            self._example(inputs), self.graph,
            method=self.method, **self.prediction_options,
        )
        if prediction.top_synset_id is None:
            return None
        if prediction.confidence is not None and prediction.confidence < self.min_confidence:
            return None
        return {"synset_id": prediction.top_synset_id}

    def fingerprint(self, model: Any) -> dict[str, Any]:
        def counter_map(values):
            return {"|".join(map(str, key)): dict(sorted(counter.items()))
                    for key, counter in sorted(values.items(), key=lambda item: str(item[0]))}
        return {
            "method": self.method,
            "min_confidence": self.min_confidence,
            "prediction_options": dict(sorted(self.prediction_options.items())),
            "wordnet": self.graph.integrity_report(),
            "sense_counts": counter_map(model.sense_counts),
            "feature_counts": counter_map(model.feature_counts),
            "feature_totals": {"|".join(map(str, k)): v for k, v in sorted(model.feature_totals.items())},
            "document_feature_counts": counter_map(model.document_feature_counts),
            "document_feature_totals": {"|".join(map(str, k)): v for k, v in sorted(model.document_feature_totals.items())},
            "global_document_feature_counts": counter_map(model.global_document_feature_counts),
            "global_document_totals": {"|".join(map(str, k)): v for k, v in sorted(model.global_document_totals.items())},
            "genre_sense_counts": counter_map(model.genre_sense_counts),
            "genre_document_totals": {"|".join(map(str, k)): v for k, v in sorted(model.genre_document_totals.items())},
            "genre_feature_counts": counter_map(model.genre_feature_counts),
            "genre_sense_feature_counts": counter_map(model.genre_sense_feature_counts),
            "vocabularies": {"|".join(map(str, k)): sorted(v) for k, v in sorted(model.vocabularies.items())},
            "training_keys": sorted(model.training_keys),
        }
