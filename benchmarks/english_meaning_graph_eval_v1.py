"""Document-separated raw-English graph evaluation on human-authored corpora.

MASC-CONLL supplies syntax and predicate-specific PropBank/NomBank arguments.
SemCor supplies lexical-sense labels only. Corpus text is read transiently and
never written to reports. Metrics distinguish predicate, attachment, role
candidate coverage and contextual sense ranking.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import resource
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from typing import Iterable

from benchmarks.fetch_human_authored_eval_sources import (
    AnnotationDecodeError,
    _decode_annotation_bytes,
)
from benchmarks.human_authored_meaning_eval_v1 import (
    GoldSentence,
    parse_masc_conll08,
)
from wise_n.english_meaning_graph_v2 import (
    PredicateRoleFrameLearner,
    build_utterance_meaning_v2,
)
from wise_n.utterance_rulebook_v1 import UtteranceRuleReasoner
from wise_n.linguistic_analysis_v15 import read_conllu
from wise_n.linguistic_transfer_v17 import EnglishLinguisticTransfer
from wise_n.wordnet_semantics_v15 import WordNetLexicalGraph, normalize_lemma
from wise_n.role_selection_v1 import (
    CalibratedPredicateRoleSelectorV1,
    RoleCandidateCalibrationRow,
)

SCHEMA = "WISE.EnglishMeaningGraphEvaluation.v1"
_PENN_POS = {"N": "n", "V": "v", "J": "a", "R": "r"}


def _looks_like_masc_conll_annotation(text: str) -> bool:
    """Reject archive documentation and format guides before CoNLL parsing."""
    for line in text.splitlines():
        value = line.strip()
        if not value or value.startswith("#"):
            continue
        fields = value.split()
        return len(fields) >= 11 and fields[0].isdigit()
    return False


def _load_masc_archive(path: Path, diagnostics: dict | None = None) -> tuple[GoldSentence, ...]:
    parsed: list[GoldSentence] = []
    failures: list[tuple[str, str]] = []
    skipped_documentation = 0
    candidate_files = 0
    with zipfile.ZipFile(path) as archive:
        for item in archive.infolist():
            if item.is_dir():
                continue
            name = PurePosixPath(item.filename).as_posix()
            basename = PurePosixPath(name).name.casefold()
            if "__MACOSX/" in name or basename.startswith("._"):
                continue
            if PurePosixPath(name).suffix.casefold() not in {".conll", ".txt", ".tsv", ".dep"}:
                continue
            candidate_files += 1
            # The official package includes a format guide with a .txt suffix.
            if any(marker in basename for marker in (
                "format", "readme", "license", "licence", "documentation", "guide",
            )):
                skipped_documentation += 1
                continue
            raw = archive.read(item)
            try:
                decoded, _info = _decode_annotation_bytes(raw, name)
            except AnnotationDecodeError as exc:
                failures.append((name, f"decode: {exc.detected_encoding}: {exc.reason[:160]}"))
                continue
            if not _looks_like_masc_conll_annotation(decoded):
                skipped_documentation += 1
                continue
            try:
                parsed.extend(parse_masc_conll08(decoded, source_path=name))
            except (ValueError, IndexError) as exc:
                failures.append((name, f"{type(exc).__name__}: {str(exc)[:180]}"))
    if diagnostics is not None:
        diagnostics.clear()
        diagnostics.update({
            "candidate_files": candidate_files,
            "parsed_sentences": len(parsed),
            "skipped_documentation_or_non_annotation": skipped_documentation,
            "failed_annotation_files": len(failures),
            "failure_categories": tuple(sorted({
                message.split(":", 1)[0] for _name, message in failures
            })),
        })
    if not parsed:
        raise RuntimeError(
            f"MASC-CONLL archive contained no parseable annotation sentences; "
            f"candidate_files={candidate_files}; skipped_non_annotation={skipped_documentation}; "
            f"failed_annotation_files={len(failures)}"
        )
    return tuple(parsed)


def _load_semcor_model_splits(
    path: Path,
) -> tuple[dict[str, Iterable], dict, frozenset[str]]:
    """Stream SemCor train documents; retain only dev/test sentence examples."""
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML is required for SemCor model fitting") from exc
    from benchmarks.semcor_wsd_v16 import _selective_semcor_loader
    from wise_n.word_sense_v16 import (
        document_split,
        examples_from_semcor_document,
    )

    loader = _selective_semcor_loader(yaml)
    stats = Counter()
    document_sets = {name: set() for name in ("train", "dev", "test")}
    example_counts = Counter()
    dev_examples = []
    test_examples = []
    train_lemmas: set[str] = set()

    def annotation_members(archive):
        for item in archive.infolist():
            if item.is_dir() or not item.filename.casefold().endswith((".yaml", ".yml")):
                continue
            name = PurePosixPath(item.filename).as_posix()
            if "/data/" not in f"/{name}/" and not name.startswith("data/"):
                continue
            yield item, name

    with zipfile.ZipFile(path) as archive:
        for item, name in annotation_members(archive):
            document_id = PurePosixPath(name).stem
            genre = PurePosixPath(name).parent.name
            split = document_split(document_id, genre)
            document = yaml.load(archive.read(item).decode("utf-8"), Loader=loader)
            rows, file_stats = examples_from_semcor_document(
                document, document_id=document_id, genre=genre
            )
            stats.update(file_stats)
            stats["documents"] += 1
            document_sets[split].add((genre, document_id))
            example_counts[split] += len(rows)

            if split == "train":
                train_lemmas.update(row.lemma for row in rows)
            elif split == "dev":
                dev_examples.extend(rows)
            else:
                test_examples.extend(rows)

            # Do not retain the decoded YAML mapping or the temporary
            # per-document list after its examples have been aggregated.
            del document, rows

    if not example_counts["train"] or not dev_examples or not test_examples:
        raise RuntimeError("SemCor train/dev/test split must all contain examples")
    names = ("train", "dev", "test")
    if any(
        document_sets[left] & document_sets[right]
        for index, left in enumerate(names)
        for right in names[index + 1:]
    ):
        raise ValueError("SemCor source documents overlap between splits")

    # Reopen the archive during fitting and yield one training document at a
    # time. SparseSenseDisambiguator.fit consumes this iterator in one pass.
    def iter_training_examples():
        train_loader = _selective_semcor_loader(yaml)
        with zipfile.ZipFile(path) as archive:
            for item, name in annotation_members(archive):
                document_id = PurePosixPath(name).stem
                genre = PurePosixPath(name).parent.name
                if document_split(document_id, genre) != "train":
                    continue
                document = yaml.load(
                    archive.read(item).decode("utf-8"), Loader=train_loader
                )
                rows, _file_stats = examples_from_semcor_document(
                    document, document_id=document_id, genre=genre
                )
                yield from rows
                del document, rows

    splits = {
        "train": iter_training_examples(),
        "dev": dev_examples,
        "test": test_examples,
    }
    stats_report = {
        "documents": stats["documents"],
        "sentences": stats["sentences"],
        "annotations": stats["annotations"],
        "usable_examples": sum(example_counts.values()),
        "split": {
            split: {
                "documents": len(document_sets[split]),
                "examples": example_counts[split],
            }
            for split in names
        },
        "no_document_overlap": True,
        "train_examples_streamed": True,
        "train_examples_retained_in_memory": 0,
    }
    return splits, stats_report, frozenset(train_lemmas)


def _fit_semcor_context_model(splits: dict[str, list], graph: WordNetLexicalGraph):
    """Train only on SemCor train documents; choose a small scorer on dev."""
    from wise_n.word_sense_v16 import SparseSenseDisambiguator

    model = SparseSenseDisambiguator()
    fit_stats = model.fit(splits["train"], graph)
    validation = splits["dev"]
    if not validation:
        raise ValueError("SemCor development split is empty")
    configurations = (
        {
            "feature_alpha": 0.25, "prior_weight": 0.75, "context_scale": 0.30,
            "word_weight": 0.65, "position_weight": 1.25, "pos_weight": 0.75,
            "wide_context_weight": 0.0, "syntactic_weight": 0.75,
            "semantic_weight": 1.0, "role_relation_weight": 0.0,
        },
        {
            "feature_alpha": 1.0, "prior_weight": 0.75, "context_scale": 0.30,
            "word_weight": 0.65, "position_weight": 1.25, "pos_weight": 0.75,
            "wide_context_weight": 0.0, "syntactic_weight": 0.75,
            "semantic_weight": 1.0, "role_relation_weight": 0.0,
        },
        {
            "feature_alpha": 0.25, "prior_weight": 1.25, "context_scale": 0.03,
            "word_weight": 0.65, "position_weight": 1.25, "pos_weight": 0.75,
            "wide_context_weight": 0.0, "syntactic_weight": 0.0,
            "semantic_weight": 0.0, "role_relation_weight": 0.0,
        },
        {
            "feature_alpha": 0.25, "prior_weight": 0.75, "context_scale": 0.30,
            "word_weight": 0.65, "position_weight": 1.25, "pos_weight": 0.75,
            "wide_context_weight": 0.0, "syntactic_weight": 0.75,
            "semantic_weight": 1.0, "role_relation_weight": 0.5,
        },
    )
    mfs_correct = sum(
        model.predict(row, graph, method="mfs").top_synset_id == row.gold_synset_id
        for row in validation
    )
    mfs_accuracy = mfs_correct / len(validation)
    trials = []
    best_rank = None
    selected = None
    for parameters in configurations:
        correct = predicted = 0
        for row in validation:
            prediction = model.predict(
                row, graph, method="contextual_log_odds", **parameters
            )
            if prediction.top_synset_id is not None:
                predicted += 1
                correct += int(prediction.top_synset_id == row.gold_synset_id)
        accuracy = correct / len(validation)
        coverage = predicted / len(validation)
        beats_mfs = accuracy > mfs_accuracy + 1e-12
        trials.append({
            "parameters": dict(parameters),
            "development_top1_accuracy": accuracy,
            "development_coverage": coverage,
            "beats_mfs": beats_mfs,
        })
        rank = (float(beats_mfs), accuracy, coverage)
        if best_rank is None or rank > best_rank:
            best_rank, selected = rank, dict(parameters)
    if selected is None:
        raise RuntimeError("SemCor contextual parameter selection returned no model")
    return model, selected, {
        "fit": fit_stats,
        "development_documents": len({
            (row.genre, row.document_id) for row in validation
        }),
        "development_examples": len(validation),
        "mfs_development_top1_accuracy": mfs_accuracy,
        "selected_parameters": selected,
        "trials": trials,
        "test_documents_used_for_selection": 0,
    }


def _evaluate_semcor_context_model(
    splits: dict[str, list],
    graph: WordNetLexicalGraph,
    model,
    parameters: dict,
    train_lemmas: frozenset[str],
) -> dict:
    test = splits["test"]
    counters = Counter()
    reciprocal_ranks = []
    unseen = Counter()
    for row in test:
        prediction = model.predict(
            row, graph, method="contextual_log_odds", **parameters
        )
        candidates = [synset for synset, _score in prediction.ranked_synsets]
        counters["examples"] += 1
        counters["abstained"] += int(prediction.top_synset_id is None)
        if row.gold_synset_id in candidates:
            counters["covered"] += 1
            reciprocal_ranks.append(1.0 / (candidates.index(row.gold_synset_id) + 1))
        else:
            reciprocal_ranks.append(0.0)
        counters["top1"] += int(bool(candidates) and candidates[0] == row.gold_synset_id)
        if row.lemma not in train_lemmas:
            unseen["examples"] += 1
            unseen["covered"] += int(row.gold_synset_id in candidates)
            unseen["top1"] += int(bool(candidates) and candidates[0] == row.gold_synset_id)
    total, novel_total = counters["examples"], unseen["examples"]
    return {
        "test_examples": total,
        "candidate_coverage": counters["covered"] / total if total else 0.0,
        "top1_accuracy": counters["top1"] / total if total else 0.0,
        "mrr": sum(reciprocal_ranks) / len(reciprocal_ranks) if reciprocal_ranks else 0.0,
        "abstained": counters["abstained"],
        "unseen_lemma_test": {
            "examples": novel_total,
            "candidate_coverage": unseen["covered"] / novel_total if novel_total else 0.0,
            "top1_accuracy": unseen["top1"] / novel_total if novel_total else 0.0,
            "policy": "model abstains when SemCor training has no sense counts for that lemma",
        },
        "training": "SemCor train documents only",
        "parameter_selection": "SemCor development documents only",
        "selected_parameters": parameters,
    }


def _document_split_report(sentences: Iterable[GoldSentence]) -> dict:
    documents = {name: set() for name in ("train", "validation", "test")}
    counts = Counter()
    for sentence in sentences:
        documents[sentence.split].add(sentence.document_id)
        counts[(sentence.split, "sentences")] += 1
        counts[(sentence.split, "predicates")] += len(sentence.predicates)
        counts[(sentence.split, "arguments")] += sum(
            len(predicate.arguments) for predicate in sentence.predicates
        )
    overlaps = {}
    names = ("train", "validation", "test")
    for index, left in enumerate(names):
        for right in names[index + 1:]:
            overlap = documents[left] & documents[right]
            overlaps[f"{left}__{right}"] = len(overlap)
            if overlap:
                raise ValueError(f"document leakage between {left} and {right}")
    return {
        "policy": "stable SHA-256 document split: 70% train / 15% validation / 15% test",
        "document_counts": {name: len(documents[name]) for name in names},
        "example_counts": {
            name: {
                "sentences": counts[(name, "sentences")],
                "predicates": counts[(name, "predicates")],
                "arguments": counts[(name, "arguments")],
            }
            for name in names
        },
        "document_overlap_counts": overlaps,
    }


def _token_offsets(sentence: GoldSentence) -> tuple[tuple[int, int], ...]:
    result = []
    cursor = 0
    for token in sentence.tokens:
        start, end = cursor, cursor + len(token)
        result.append((start, end))
        cursor = end + 1
    return tuple(result)


def _normalize_gold_relation(value: str) -> str:
    raw = str(value or "").strip().casefold()
    base = raw.split(":", 1)[0]
    return {
        "sbj": "nsubj", "subj": "nsubj", "subject": "nsubj",
        "dobj": "obj", "direct_object": "obj",
        "indirect_object": "iobj",
        "adv": "obl", "advmod": "obl", "nmod": "obl", "pobj": "obl",
        "loc": "obl", "tmp": "obl", "dir": "obl",
    }.get(base, base)


def _gold_argument_head(sentence: GoldSentence, argument: object) -> int | None:
    start, end = int(argument.start_token), int(argument.end_token)
    roots = [
        index for index in range(start, end + 1)
        if sentence.heads[index] < start or sentence.heads[index] > end
    ]
    return roots[0] if len(roots) == 1 else None


def _scores(gold: set, predicted: set) -> dict:
    true_positive = len(gold & predicted)
    precision = true_positive / len(predicted) if predicted else 0.0
    recall = true_positive / len(gold) if gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "gold": len(gold),
        "predicted": len(predicted),
        "true_positive": true_positive,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def _graph_predictions(sentence: GoldSentence, meaning) -> tuple[set, set, set]:
    offsets = _token_offsets(sentence)
    offset_to_index = {span: index for index, span in enumerate(offsets)}
    mentions = {item.mention_id: item for item in meaning.mentions}
    predicates = {item.predicate_id: item for item in meaning.predicates}
    predicate_index: dict[str, int] = {}
    for predicate in meaning.predicates:
        mention = mentions.get(predicate.mention_id) if predicate.mention_id else None
        if mention is not None:
            predicate_index[predicate.predicate_id] = offset_to_index.get(
                (mention.start, mention.end), -1
            )

    predicted_predicates = {
        (index,)
        for index in predicate_index.values()
        if index >= 0
    }
    predicted_attachments = set()
    event_to_predicate = {}
    for event in meaning.events:
        pred_index = predicate_index.get(event.predicate_id, -1)
        event_to_predicate[event.event_id] = pred_index
        if pred_index < 0:
            continue
        for participant in event.participants:
            mention = mentions.get(participant.mention_id)
            if mention is None:
                continue
            participant_index = offset_to_index.get((mention.start, mention.end))
            if participant_index is None:
                continue
            relation = str(participant.grammatical_role or "").split(":", 1)[0]
            predicted_attachments.add((pred_index, participant_index, relation))

    predicted_roles = set()
    for relation in meaning.relations:
        if relation.relation_type != "predicate_specific_role_candidate":
            continue
        predicate_index_value = event_to_predicate.get(relation.source_id, -1)
        participant = mentions.get(relation.target_id)
        if predicate_index_value < 0 or participant is None:
            continue
        participant_index = offset_to_index.get((participant.start, participant.end))
        if participant_index is None:
            continue
        prefix = "candidate_propbank_role:"
        if not relation.label.startswith(prefix):
            continue
        roleset_and_role = relation.label[len(prefix):]
        if ":" not in roleset_and_role:
            continue
        roleset, role = roleset_and_role.rsplit(":", 1)
        predicted_roles.add((predicate_index_value, participant_index, roleset, role))
    return predicted_predicates, predicted_attachments, predicted_roles


def _role_candidate_calibration_rows(sentence: GoldSentence, meaning) -> tuple[RoleCandidateCalibrationRow, ...]:
    """Align parser-discovered role proposals to gold only for offline scoring."""
    offsets = _token_offsets(sentence)
    offset_to_index = {span: index for index, span in enumerate(offsets)}
    mentions = {item.mention_id: item for item in meaning.mentions}
    predicates = {item.predicate_id: item for item in meaning.predicates}
    predicate_index = {}
    for predicate in meaning.predicates:
        mention = mentions.get(predicate.mention_id) if predicate.mention_id else None
        if mention is not None:
            predicate_index[predicate.predicate_id] = offset_to_index.get(
                (mention.start, mention.end), -1
            )
    event_to_predicate = {
        event.event_id: predicate_index.get(event.predicate_id, -1)
        for event in meaning.events
    }
    evidence = {item.evidence_id: item for item in meaning.evidence}
    gold = set()
    for predicate in sentence.predicates:
        for argument in predicate.arguments:
            head = _gold_argument_head(sentence, argument)
            if head is not None:
                gold.add((
                    predicate.token_index, head, predicate.roleset, argument.role
                ))

    grouped = defaultdict(list)
    for relation in meaning.relations:
        if relation.relation_type != "predicate_specific_role_candidate":
            continue
        predicate_token = event_to_predicate.get(relation.source_id, -1)
        participant = mentions.get(relation.target_id)
        if predicate_token < 0 or participant is None:
            continue
        participant_token = offset_to_index.get((participant.start, participant.end))
        if participant_token is None:
            continue
        prefix = "candidate_propbank_role:"
        if not relation.label.startswith(prefix):
            continue
        roleset_and_role = relation.label[len(prefix):]
        if ":" not in roleset_and_role:
            continue
        roleset, role = roleset_and_role.rsplit(":", 1)
        support = next((
            evidence[evidence_id]
            for evidence_id in relation.evidence_ids
            if evidence_id in evidence
            and evidence[evidence_id].kind == "predicate_specific_role_frame_candidate"
        ), None)
        if support is None:
            continue
        fields = dict(
            part.split("=", 1) for part in support.value.split(";")
            if "=" in part
        )
        try:
            support_documents = int(fields["support_documents"])
            support_count = int(fields["support_count"])
        except (KeyError, ValueError):
            continue
        group_id = (
            f"{sentence.document_id}:{sentence.sentence_id}:"
            f"{predicate_token}:{participant_token}"
        )
        grouped[group_id].append({
            "candidate_id": relation.relation_id,
            "roleset": roleset,
            "role": role,
            "support_documents": support_documents,
            "support_count": support_count,
            "match_level": fields.get("participant_pos_match", "exact"),
            "gold_key": (predicate_token, participant_token, roleset, role),
        })

    rows = []
    for group_id, candidates in grouped.items():
        ordered = sorted(candidates, key=lambda item: (
            -item["support_documents"], -item["support_count"],
            item["roleset"], item["role"], item["candidate_id"],
        ))
        for rank, item in enumerate(ordered, 1):
            rows.append(RoleCandidateCalibrationRow(
                document_id=sentence.document_id,
                group_id=group_id,
                candidate_id=item["candidate_id"],
                roleset=item["roleset"],
                role=item["role"],
                support_documents=item["support_documents"],
                support_count=item["support_count"],
                match_level=item["match_level"],
                rank=rank,
                is_correct=item["gold_key"] in gold,
            ))
    return tuple(rows)


def _top_role_candidates(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row.group_id].append(row)
    for candidates in grouped.values():
        ordered = sorted(candidates, key=lambda item: (
            item.rank, -item.support_documents, -item.support_count,
            item.roleset, item.role, item.candidate_id,
        ))
        if not ordered:
            continue
        best = ordered[0]
        tied = [
            item for item in ordered
            if item.support_documents == best.support_documents
            and item.support_count == best.support_count
        ]
        yield best, len(tied) == 1


def _enforce_predicted_graph_evidence_contract(meaning, reasoning) -> None:
    """Fail the corpus benchmark if a runtime graph violates evidence safeguards."""
    audit = reasoning.evidence_audit
    relation_without_evidence = sum(
        not relation.evidence_ids for relation in meaning.relations
    )
    violations = {}
    if audit.orphan_evidence_ids:
        violations["orphan_evidence_kinds"] = dict(audit.orphan_evidence_kinds)
    if audit.derived_facts_without_evidence_count:
        violations["derived_facts_without_evidence"] = (
            audit.derived_facts_without_evidence_count
        )
    if relation_without_evidence:
        violations["relations_without_source_evidence"] = relation_without_evidence
    if reasoning.executable:
        violations["executable_result"] = True
    if reasoning.semantic_roles:
        violations["unreviewed_semantic_roles_promoted"] = len(reasoning.semantic_roles)
    if violations:
        raise RuntimeError(
            "predicted English graph violated the evidence contract: "
            + json.dumps(violations, sort_keys=True)
        )


def evaluate_masc(
    sentences: tuple[GoldSentence, ...],
    analyzer: EnglishLinguisticTransfer,
    sense_disambiguator=None,
    sense_model_parameters: dict | None = None,
) -> dict:
    train = tuple(item for item in sentences if item.split == "train")
    validation = tuple(item for item in sentences if item.split == "validation")
    test = tuple(item for item in sentences if item.split == "test")
    role_frames = PredicateRoleFrameLearner(
        min_support_documents=2, max_candidates=8
    ).fit_gold_sentences(train)
    masc_document_split = _document_split_report(sentences)
    evidence_reasoner = UtteranceRuleReasoner()
    evidence_totals = Counter()

    gold_predicates: set = set()
    predicted_predicates: set = set()
    gold_attachments: set = set()
    predicted_attachments: set = set()
    gold_attachments_by_relation: dict[str, set] = defaultdict(set)
    predicted_attachments_by_relation: dict[str, set] = defaultdict(set)
    gold_roles: set = set()
    predicted_roles: set = set()
    train_lemmas = {
        normalize_lemma(predicate.lemma)
        for sentence in train for predicate in sentence.predicates
    }
    test_lemmas = {
        normalize_lemma(predicate.lemma)
        for sentence in test for predicate in sentence.predicates
    }
    unseen_predicate_lemmas = test_lemmas - train_lemmas
    unseen_gold_roles = set()
    unseen_role_candidates = set()
    per_sentence = 0
    role_selection_test_candidates = 0
    role_selection_test_selected = 0
    role_selection_test_correct = 0
    role_selection_test_abstentions = Counter()
    # Calibrate only on parser-discovered candidates from document-disjoint
    # MASC validation documents. Gold spans are used only to label proposals.
    validation_role_rows = []
    for sentence in validation:
        validation_meaning = build_utterance_meaning_v2(
            sentence.text, analyzer, role_frames=role_frames,
            sense_disambiguator=sense_disambiguator,
            sense_model_parameters=sense_model_parameters,
        )
        validation_role_rows.extend(
            _role_candidate_calibration_rows(sentence, validation_meaning)
        )
    role_selector = CalibratedPredicateRoleSelectorV1(
        target_precision=0.95, confidence_z=1.96,
        minimum_calibration_examples=20,
        minimum_calibration_documents=10,
    ).fit(validation_role_rows)
    validation_candidate_groups = len({row.group_id for row in validation_role_rows})
    # Keep only the compact selector calibration state; source validation
    # sentences and temporary meaning graphs are released before held-out test.
    del sentences, train, validation, validation_role_rows, validation_meaning
    gc.collect()
    for sentence in test:
        meanings = build_utterance_meaning_v2(
            sentence.text, analyzer, role_frames=role_frames,
            sense_disambiguator=sense_disambiguator,
            sense_model_parameters=sense_model_parameters,
        )
        pred, attach, roles = _graph_predictions(sentence, meanings)
        test_role_rows = _role_candidate_calibration_rows(sentence, meanings)
        for row, unique_top in _top_role_candidates(test_role_rows):
            decision = role_selector.decide(
                candidate_id=row.candidate_id,
                support_documents=row.support_documents,
                match_level=row.match_level,
                uniquely_top_ranked=unique_top,
                evidence_linked=bool(next((
                    relation.evidence_ids for relation in meanings.relations
                    if relation.relation_id == row.candidate_id
                ), ())),
            )
            role_selection_test_candidates += 1
            if decision.selected:
                role_selection_test_selected += 1
                role_selection_test_correct += int(row.is_correct)
            else:
                role_selection_test_abstentions[decision.status] += 1
        reasoning = evidence_reasoner.reason(meanings)
        _enforce_predicted_graph_evidence_contract(meanings, reasoning)
        audit = reasoning.evidence_audit
        evidence_totals["graphs_audited"] += 1
        evidence_totals["evidence_records"] += audit.input_evidence_count
        evidence_totals["evidence_referenced"] += audit.referenced_evidence_count
        evidence_totals["truth_bearing_input_facts"] += audit.truth_bearing_fact_count
        evidence_totals["derived_facts"] += audit.derived_fact_count
        evidence_totals["derived_facts_without_evidence"] += (
            audit.derived_facts_without_evidence_count
        )
        evidence_totals["derived_evidence_references"] += len(
            audit.derived_evidence_ids
        )
        evidence_totals["candidate_claims"] += audit.candidate_claim_count
        evidence_totals["orphan_evidence_ids"] += len(audit.orphan_evidence_ids)
        evidence_totals["graphs_with_orphan_evidence"] += int(
            bool(audit.orphan_evidence_ids)
        )
        for kind, count in audit.orphan_evidence_kinds:
            evidence_totals[f"orphan_evidence_kind::{kind}"] += count
        evidence_totals["accepted_semantic_roles"] += len(reasoning.semantic_roles)
        evidence_totals["recorded_semantic_role_proofs"] += sum(
            item.predicate == "recorded_semantic_role"
            for item in reasoning.derived_facts
        )
        evidence_totals["generated_syntax_participant_facts"] += sum(
            item.predicate == "participant_in" for item in reasoning.derived_facts
        )
        evidence_totals["semantic_role_candidates"] += sum(
            item.relation_type in {
                "predicate_specific_role_candidate",
                "wordnet_semantic_role_candidate",
            }
            for item in meanings.relations
        )
        evidence_totals["predicate_specific_role_candidates"] += sum(
            item.relation_type == "predicate_specific_role_candidate"
            for item in meanings.relations
        )
        evidence_totals["wordnet_semantic_role_candidates"] += sum(
            item.relation_type == "wordnet_semantic_role_candidate"
            for item in meanings.relations
        )
        evidence_totals["relations_without_source_evidence"] += sum(
            not item.evidence_ids for item in meanings.relations
        )
        evidence_totals["executable_results"] += int(reasoning.executable)
        offsets = _token_offsets(sentence)
        local_gold_predicates = set()
        local_gold_attachments = set()
        local_gold_roles = set()
        for predicate in sentence.predicates:
            local_gold_predicates.add((predicate.token_index,))
            for argument in predicate.arguments:
                head_index = _gold_argument_head(sentence, argument)
                if head_index is None:
                    continue
                raw_relation = (
                    argument.grammatical_relation
                    or sentence.dependency_relations[head_index]
                )
                grammatical_relation = _normalize_gold_relation(raw_relation)
                local_gold_attachments.add((
                    predicate.token_index, head_index, grammatical_relation
                ))
                local_gold_roles.add((
                    predicate.token_index, head_index,
                    predicate.roleset, argument.role,
                ))
        gold_predicates.update(local_gold_predicates)
        predicted_predicates.update(pred)
        gold_attachments.update(local_gold_attachments)
        predicted_attachments.update(attach)
        for item in local_gold_attachments:
            gold_attachments_by_relation[item[2]].add(item)
        for item in attach:
            predicted_attachments_by_relation[item[2]].add(item)
        gold_roles.update(local_gold_roles)
        predicted_roles.update(roles)
        unseen_indices = {
            predicate.token_index for predicate in sentence.predicates
            if normalize_lemma(predicate.lemma) in unseen_predicate_lemmas
        }
        unseen_gold_roles.update(
            item for item in local_gold_roles if item[0] in unseen_indices
        )
        unseen_role_candidates.update(
            item for item in roles if item[0] in unseen_indices
        )
        per_sentence += 1

    return {
        "source": "MASC-CONLL / CoNLL-2008 human annotations",
        "split_policy": "document-disjoint stable SHA-256; test split is never used for fitting",
        "document_split": masc_document_split,
        "role_frame_training": role_frames.summary(),
        "compact_role_frame_model": role_frames.to_compact_dict(),
        "evidence_layer_audit": {
            **dict(evidence_totals),
            "evidence_reference_coverage": (
                evidence_totals["evidence_referenced"] / evidence_totals["evidence_records"]
                if evidence_totals["evidence_records"] else 0.0
            ),
            "derived_fact_evidence_coverage": (
                1.0 if evidence_totals["derived_facts_without_evidence"] == 0 else 0.0
            ),
            "all_graphs_non_executable": evidence_totals["executable_results"] == 0,
            "runtime_semantic_roles_accepted": evidence_totals["accepted_semantic_roles"],
            "semantic_roles_remain_candidates": (
                evidence_totals["accepted_semantic_roles"] == 0
            ),
            "candidate_and_syntax_evidence_are_audited": True,
        },
        "lexical_sense_model": "SemCor train document split only",
        "lexical_sense_model_parameters": sense_model_parameters or {},
        "test_sentences": per_sentence,
        "predicate_anchors": _scores(gold_predicates, predicted_predicates),
        "grammatical_argument_attachment": _scores(gold_attachments, predicted_attachments),
        "grammatical_argument_attachment_by_relation": {
            relation: _scores(
                gold_attachments_by_relation.get(relation, set()),
                predicted_attachments_by_relation.get(relation, set()),
            )
            for relation in sorted(
                set(gold_attachments_by_relation) | set(predicted_attachments_by_relation)
            )
        },
        "predicate_specific_role_candidates": _scores(gold_roles, predicted_roles),
        "semantic_role_selection_calibration": {
            **role_selector.summary(),
            "validation_candidate_groups": validation_candidate_groups,
            "calibration_source": "MASC document-disjoint validation split",
            "test_split_used_for_calibration": False,
        },
        "semantic_role_selection_test": {
            "top_candidate_groups": role_selection_test_candidates,
            "selected_roles": role_selection_test_selected,
            "correct_selected_roles": role_selection_test_correct,
            "precision": (
                role_selection_test_correct / role_selection_test_selected
                if role_selection_test_selected else 0.0
            ),
            "coverage_of_gold_roles": (
                role_selection_test_correct / len(gold_roles) if gold_roles else 0.0
            ),
            "abstentions_by_reason": dict(role_selection_test_abstentions),
            "unseen_predicates_remain_unselected": True,
        },
        "unseen_predicate_lemmas": {
            "count": len(unseen_predicate_lemmas),
            "gold_role_count_for_sentences_containing_unseen_predicates": len(unseen_gold_roles),
            "candidate_role_count_for_sentences_containing_unseen_predicates": len(unseen_role_candidates),
            "note": "Exact PropBank/NomBank rolesets are not guessed for unseen predicate lemmas; the frame learner abstains.",
        },
        "limitations": [
            "MASC-ConLL is a human-annotated subset and not a representative sample of all English.",
            "The shallow transfer analyzer is not a full dependency parser; unmatched tokenizations are omitted from exact span metrics.",
            "PropBank/NomBank role labels are predicate-specific. The benchmark does not map ARG0 to agent or ARG1 to patient.",
            "This tier evaluates role-frame candidate coverage only where predicate-specific training evidence exists.",
        ],
    }


def evaluate_semcor(
    splits: dict[str, list],
    graph: WordNetLexicalGraph,
    train_lemmas: frozenset[str],
) -> dict:
    """Evaluate contextualized WordNet gloss ranking on held-out SemCor documents."""
    test_rows = splits["test"]
    counters = Counter()
    reciprocal_ranks = []
    novel = Counter()
    for item in test_rows:
        ranking = graph.rank_senses_by_context(
            item.lemma, " ".join(item.context_terms), item.part_of_speech
        )
        candidates = [candidate.sense.synset_id for candidate in ranking.candidates]
        gold = item.gold_synset_id
        counters["examples"] += 1
        if gold in candidates:
            counters["candidate_coverage"] += 1
            reciprocal_ranks.append(1.0 / (candidates.index(gold) + 1))
        else:
            reciprocal_ranks.append(0.0)
        if candidates and candidates[0] == gold:
            counters["top1_correct"] += 1
        if not candidates:
            counters["no_candidate"] += 1
        if item.lemma not in train_lemmas:
            novel["examples"] += 1
            if gold in candidates:
                novel["candidate_coverage"] += 1
            if candidates and candidates[0] == gold:
                novel["top1_correct"] += 1

    total = counters["examples"]
    novel_total = novel["examples"]
    return {
        "source": "SemCor / Global WordNet reannotation",
        "annotation_scope": "lexical word sense only; not semantic role or predicate attachment",
        "document_split": "stable SHA-256 Brown source-document split; independent train/dev/test documents",
        "test_examples": total,
        "candidate_coverage": counters["candidate_coverage"] / total if total else 0.0,
        "top1_accuracy": counters["top1_correct"] / total if total else 0.0,
        "mrr": sum(reciprocal_ranks) / len(reciprocal_ranks) if reciprocal_ranks else 0.0,
        "no_candidate": counters["no_candidate"],
        "unseen_lemma_test": {
            "examples": novel_total,
            "candidate_coverage": novel["candidate_coverage"] / novel_total if novel_total else 0.0,
            "top1_accuracy": novel["top1_correct"] / novel_total if novel_total else 0.0,
            "note": "Unseen means absent from SemCor training documents; WordNet gloss evidence remains available.",
        },
        "limitations": [
            "Gloss overlap is a transparent, uncalibrated candidate-ranking baseline.",
            "The graph builder never auto-selects a sense from this ranking.",
        ],
    }


def run(
    masc_archive: Path,
    semcor_archive: Path,
    ud_train: Path,
    wordnet_path: Path,
    *,
    linguistic_model_output: Path | None = None,
    role_frame_model_output: Path | None = None,
    sense_model_output: Path | None = None,
) -> dict:
    started = time.perf_counter()
    peak_memory_by_stage: dict[str, float] = {}

    def record_peak(stage: str) -> None:
        peak_memory_by_stage[stage] = round(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 2
        )

    masc_archive_diagnostics: dict = {}
    sentences = _load_masc_archive(masc_archive, masc_archive_diagnostics)
    masc_sentence_count = len(sentences)
    record_peak("after_masc_archive_load")

    semcor_splits, semcor_model_stats, semcor_train_lemmas = (
        _load_semcor_model_splits(semcor_archive)
    )
    record_peak("after_semcor_split_load")
    ud_sentences = read_conllu(ud_train)
    if not ud_sentences:
        raise ValueError("pinned UD English Web Treebank training split is empty")
    ud_training_sentence_count = len(ud_sentences)
    graph = WordNetLexicalGraph.from_gwn_lmf(
        wordnet_path, expected_version="2026"
    )
    integrity = graph.integrity_report()
    if integrity["senses_missing_synset"] or integrity["synset_relations_missing_target"]:
        raise ValueError("Open English WordNet failed graph integrity validation")
    record_peak("after_wordnet_and_ud_load")
    analyzer = EnglishLinguisticTransfer(graph=graph).fit(ud_sentences)
    linguistic_training_sentences = analyzer.training_sentences
    linguistic_training_tokens = analyzer.training_tokens
    if linguistic_model_output is not None:
        if analyzer.graph is not None:
            # A device pack must not accidentally serialize the full lexical graph.
            analyzer.graph = None
        linguistic_model_output.parent.mkdir(parents=True, exist_ok=True)
        with linguistic_model_output.open("w", encoding="utf-8") as stream:
            json.dump(
                analyzer.to_compact_dict(), stream, ensure_ascii=False, sort_keys=True
            )
            stream.write("\n")
        # Restore the graph for the cloud-side held-out evaluation.
        analyzer.graph = graph
    sense_model, sense_parameters, sense_training_report = _fit_semcor_context_model(
        semcor_splits, graph
    )
    record_peak("after_semcor_model_fit")
    if sense_model_output is not None:
        sense_model_output.parent.mkdir(parents=True, exist_ok=True)
        bundle = {
            "schema": "WISE.SemCorSenseModelBundle.v1",
            "semcor_commit": "8512d600358e22e383a777d22872b42f4487bcaf",
            "wordnet_release": graph.version,
            "training_split": "SemCor train documents",
            "selection_split": "SemCor development documents",
            "test_documents_used_for_training_or_selection": 0,
            "fit_stats": sense_training_report["fit"],
            "selected_parameters": sense_parameters,
            "model": sense_model.to_compact_dict(),
        }
        with sense_model_output.open("w", encoding="utf-8") as stream:
            json.dump(bundle, stream, ensure_ascii=False, sort_keys=True)
            stream.write("\n")
    semcor_document_split = semcor_model_stats["split"]
    # The fitted model contains aggregated training statistics. Retain only
    # held-out test examples after training and parameter selection.
    semcor_splits["train"] = ()
    semcor_splits["dev"] = []
    gc.collect()

    masc_report = evaluate_masc(
        sentences, analyzer, sense_disambiguator=sense_model,
        sense_model_parameters=sense_parameters,
    )
    compact_role_frame_model = masc_report.pop("compact_role_frame_model")
    if role_frame_model_output is not None:
        role_frame_model_output.parent.mkdir(parents=True, exist_ok=True)
        with role_frame_model_output.open("w", encoding="utf-8") as stream:
            json.dump(
                compact_role_frame_model, stream, ensure_ascii=False, sort_keys=True
            )
            stream.write("\n")
    del compact_role_frame_model
    record_peak("after_masc_graph_evaluation")
    del sentences, ud_sentences
    gc.collect()

    semcor_report = evaluate_semcor(
        semcor_splits, graph, semcor_train_lemmas
    )
    semcor_report["contextual_model"] = _evaluate_semcor_context_model(
        semcor_splits, graph, sense_model, sense_parameters,
        semcor_train_lemmas,
    )
    record_peak("after_semcor_heldout_evaluation")
    del semcor_splits, semcor_train_lemmas, sense_model, analyzer
    gc.collect()
    return {
        "schema": SCHEMA,
        "resources": {
            "ud_training_sentences": ud_training_sentence_count,
            "wordnet_release": graph.version,
            "wordnet_integrity": integrity,
            "masc_sentences": masc_sentence_count,
            "masc_archive_ingestion": masc_archive_diagnostics,
            "semcor_sense_annotations": semcor_model_stats["annotations"],
            "semcor_usable_examples": semcor_model_stats["usable_examples"],
            "semcor_split": semcor_model_stats["split"],
            "elapsed_seconds": round(time.perf_counter() - started, 3),
            "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            "peak_rss_by_stage_mib": peak_memory_by_stage,
        },
        "masc_predicate_argument_graph": masc_report,
        "semcor_lexical_sense_graph": semcor_report,
        "semcor_context_model_training": sense_training_report,
        "deployment_assets": {
            "linguistic_transfer": {
                "schema": "WISE.EnglishLinguisticTransferModel.v1",
                "exported": linguistic_model_output is not None,
                "training_sentences": linguistic_training_sentences,
                "training_tokens": linguistic_training_tokens,
            },
            "predicate_role_frames": {
                "schema": "WISE.PredicateRoleFrameModel.v1",
                "exported": role_frame_model_output is not None,
            },
            "raw_training_document_ids_exported": False,
        },
        "data_handling": {
            "raw_corpus_text_committed": False,
            "raw_corpus_text_exported": False,
            "document_ids_exported": False,
            "opaque_role_frame_support_references_exported": True,
            "only_aggregate_metrics_exported": False,
        },
        "claim_boundary": (
            "This measures candidate graph construction against held-out human annotation. "
            "It does not establish unrestricted English understanding or execution safety."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--masc-conll", type=Path, required=True)
    parser.add_argument("--semcor", type=Path, required=True)
    parser.add_argument("--ud-train", type=Path, required=True)
    parser.add_argument("--wordnet", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path,
        default=Path("results/wise_english_meaning_graph_v1.json"),
    )
    parser.add_argument("--role-frame-model-output", type=Path, default=None)
    parser.add_argument("--linguistic-model-output", type=Path, default=None)
    parser.add_argument("--sense-model-output", type=Path, default=None)
    args = parser.parse_args()
    report = run(
        args.masc_conll, args.semcor, args.ud_train, args.wordnet,
        linguistic_model_output=args.linguistic_model_output,
        role_frame_model_output=args.role_frame_model_output,
        sense_model_output=args.sense_model_output,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "schema": report["schema"],
        "resources": report["resources"],
        "masc": report["masc_predicate_argument_graph"],
        "semcor": report["semcor_lexical_sense_graph"],
        "output": str(args.output),
        "raw_text_exported": False,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
