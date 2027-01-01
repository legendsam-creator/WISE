"""Run real SemCor, UD EWT, MASC-CONLL and GUM through WISE shared learning.

Only training and development examples are ingested. Reserved test partitions are
counted from stable assignments or official manifests, never parsed or scored.
The report contains aggregate metadata and metrics only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping

from wise_n.learning_memory_v1 import LearningExperience, LearningStore, canonical_json
from wise_n.shared_learning_v1 import (
    SharedLearningCoordinator, ValidationPolicy,
)
from wise_n.corpus_learning_v1 import (
    SemCorWordSenseAdapter, SparseCategoricalCorpusAdapter, gum_coreference_experiences,
    gum_erst_experiences, masc_conll2008_experiences,
    read_corpus_split_manifest, semcor_experiences_from_document,
    ud_conllu_experiences,
)
from wise_n.word_sense_v16 import document_split
from wise_n.wordnet_semantics_v15 import WordNetLexicalGraph, WORDNET_RELEASE


SEM_COR_COMMIT = "8512d600358e22e383a777d22872b42f4487bcaf"
UD_EWT_COMMIT = "491be069d36e378f67c29f183699eea88308ea42"
MASC_RELEASE = "datasets-2026-09-25"
MASC_ARCHIVE_SHA256 = "e688db4e825edb0438f50d3c00b07ccf5b16e72065650cb9f13bb26c1decf5cd"
GUM_COMMIT = "1d999e5a0327ecb83015007774f6a9be23ecbc41"
MASC_SPLIT_SALT = "WISE-MASC-CONLL-document-split-v1"
INGEST_BATCH_SIZE = 12000


def stable_document_split(namespace: str, document_id: str) -> str:
    digest = hashlib.sha256(
        f"{namespace}\x1f{document_id}".encode("utf-8")
    ).digest()
    bucket = int.from_bytes(digest[:4], "big") % 100
    if bucket < 70:
        return "train"
    if bucket < 85:
        return "dev"
    return "test"


def _flush(store: LearningStore, batch: list[LearningExperience]) -> int:
    if not batch:
        return 0
    result = store.add_many(batch)
    inserted = result["inserted"]
    batch.clear()
    return inserted


def _ingest_rows(
    store: LearningStore, rows: Iterable[LearningExperience],
    batch: list[LearningExperience],
) -> int:
    inserted = 0
    for row in rows:
        batch.append(row)
        if len(batch) >= INGEST_BATCH_SIZE:
            inserted += _flush(store, batch)
    return inserted


def _iter_ud_documents(path: Path) -> Iterator[tuple[str, str]]:
    """Yield one CoNLL-U document at a time, preserving # newdoc boundaries."""
    current: list[str] = []
    current_id: str | None = None
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if line.startswith("# newdoc id = "):
                if current:
                    if not current_id:
                        raise ValueError(f"missing # newdoc id in {path.name}")
                    yield current_id, "".join(current)
                current = [line]
                current_id = line.split("=", 1)[1].strip()
                if not current_id:
                    raise ValueError(f"empty # newdoc id in {path.name}")
            elif current:
                current.append(line)
            elif line.strip():
                raise ValueError(
                    f"content appears before the first # newdoc id in {path.name}"
                )
    if current:
        if not current_id:
            raise ValueError(f"missing final # newdoc id in {path.name}")
        yield current_id, "".join(current)


def _reserved_ud_document_ids(path: Path) -> tuple[str, ...]:
    """Count only #newdoc identifiers; do not parse held-out tokens or labels."""
    ids = []
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if line.startswith("# newdoc id = "):
                value = line.split("=", 1)[1].strip()
                if not value:
                    raise ValueError("empty reserved UD test document ID")
                ids.append(value)
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("reserved UD test document IDs are empty or duplicated")
    return tuple(ids)


def _read_semcor(root: Path, store: LearningStore) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("SemCor ingestion requires PyYAML") from exc
    from benchmarks.semcor_wsd_v16 import _selective_semcor_loader

    loader = _selective_semcor_loader(yaml)
    files = sorted(root.rglob("*.yaml"))
    if len(files) < 300:
        raise ValueError(f"expected full pinned SemCor; found {len(files)} YAML documents")
    docs = Counter()
    annotations = Counter()
    examples = Counter()
    malformed = Counter()
    batch: list[LearningExperience] = []
    inserted = 0
    for path in files:
        genre, document_id = path.parent.name, path.stem
        split = document_split(document_id, genre)
        docs[split] += 1
        if split == "test":
            continue
        with path.open("r", encoding="utf-8") as stream:
            document = yaml.load(stream, Loader=loader)
        source_annotations = sum(
            len(sentence.get("oewn_key", []))
            for sentence in document.values()
            if isinstance(sentence, dict)
        )
        rows = semcor_experiences_from_document(
            document, document_id=document_id, genre=genre, split=split,
        )
        annotations[split] += source_annotations
        examples[split] += len(rows)
        inserted += _ingest_rows(store, rows, batch)
    inserted += _flush(store, batch)
    if not docs["train"] or not docs["dev"]:
        raise ValueError("SemCor train or development document split is empty")
    return {
        "release": SEM_COR_COMMIT,
        "format": "Teanga YAML",
        "documents": {key: docs[key] for key in ("train", "dev", "test")},
        "source_sense_annotations": {
            key: annotations[key] for key in ("train", "dev")
        },
        "imported_experiences": {
            key: examples[key] for key in ("train", "dev")
        },
        "annotation_to_experience_coverage": {
            key: examples[key] / annotations[key] if annotations[key] else 0.0
            for key in ("train", "dev")
        },
        "rows_inserted": inserted,
        "test_documents_parsed": 0,
        "test_examples_imported": 0,
        "license_note": (
            "CC BY 4.0 reannotation plus underlying Princeton WordNet terms; "
            "source text is transient and not redistributed."
        ),
    }


def _read_ud(
    train_path: Path, dev_path: Path, test_path: Path, store: LearningStore,
) -> dict[str, Any]:
    documents = {"train": set(), "dev": set()}
    reserved_test_documents = set(_reserved_ud_document_ids(test_path))
    objective_counts = {"train": Counter(), "dev": Counter()}
    sentence_counts = Counter()
    token_counts = Counter()
    batch: list[LearningExperience] = []
    inserted = 0
    for split, path in (("train", train_path), ("dev", dev_path)):
        for document_id, text in _iter_ud_documents(path):
            if document_id in documents[split]:
                raise ValueError(f"duplicate UD document ID {document_id}")
            documents[split].add(document_id)
            sentence_counts[split] += sum(
                line.startswith("# sent_id = ") for line in text.splitlines()
            )
            token_counts[split] += sum(
                bool(line) and line.split("\t", 1)[0].isdigit()
                for line in text.splitlines()
                if not line.startswith("#")
            )
            rows = ud_conllu_experiences(
                text, source="UD-English-EWT", split=split,
                document_namespace=f"UD-EWT-{split}", negatives_per_token=2,
            )
            objective_counts[split].update(row.objective for row in rows)
            inserted += _ingest_rows(store, rows, batch)
    inserted += _flush(store, batch)
    overlap = documents["train"].intersection(documents["dev"])
    if overlap:
        raise ValueError(f"UD train/dev share {len(overlap)} source documents")
    if documents["train"].intersection(reserved_test_documents):
        raise ValueError("UD train and reserved test document IDs overlap")
    if documents["dev"].intersection(reserved_test_documents):
        raise ValueError("UD development and reserved test document IDs overlap")
    if not documents["train"] or not documents["dev"]:
        raise ValueError("UD EWT train or development document set is empty")
    return {
        "release": UD_EWT_COMMIT,
        "license": "CC BY-SA 4.0 annotations; source text retains source-specific rights",
        "documents": {
            "train": len(documents["train"]), "dev": len(documents["dev"]),
            "test_reserved_ids_only": len(reserved_test_documents),
        },
        "sentences": {
            "train": sentence_counts["train"], "dev": sentence_counts["dev"],
        },
        "syntactic_tokens": {"train": token_counts["train"], "dev": token_counts["dev"]},
        "document_overlap": 0,
        "source_sha256": {
            "train": hashlib.sha256(train_path.read_bytes()).hexdigest(),
            "dev": hashlib.sha256(dev_path.read_bytes()).hexdigest(),
        },
        "imported_experiences": {
            split: dict(objective_counts[split]) for split in ("train", "dev")
        },
        "negative_candidate_budget": 2,
        "dependency_supervision": {
            "attachment": "binary candidate-head examples with deterministic ROOT and lexical distractors",
            "relation": "one example per dependent conditioned on the gold HEAD",
        },
        "test_split_imported": False,
        "test_document_handling": "counted #newdoc IDs only; no tokens, heads, labels, or examples read",
        "annotation_boundary": (
            "UD DEPREL is grammatical syntax, not semantic-role supervision."
        ),
    }


def _masc_conll_member_names(names: Iterable[str]) -> tuple[str, ...]:
    """Select real CoNLL files, excluding macOS AppleDouble sidecars."""
    selected = (
        name for name in names
        if not name.endswith("/")
        and name.casefold().endswith(".conll")
        and "__MACOSX/" not in name
        and not Path(name).name.startswith("._")
    )
    return tuple(sorted(selected))


def _read_masc(path: Path, store: LearningStore) -> dict[str, Any]:
    if not zipfile.is_zipfile(path):
        raise ValueError("MASC-CONLL archive is not a ZIP file")
    archive_digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if archive_digest != MASC_ARCHIVE_SHA256:
        raise ValueError("MASC-CONLL archive SHA-256 does not match the pinned release asset")
    with zipfile.ZipFile(path) as archive:
        names = _masc_conll_member_names(archive.namelist())
        if len(names) < 10:
            raise ValueError(f"MASC-CONLL archive contains only {len(names)} .conll documents")
        docs, examples = Counter(), {"train": Counter(), "dev": Counter()}
        batch: list[LearningExperience] = []
        inserted = 0
        for name in names:
            split = stable_document_split(MASC_SPLIT_SALT, name)
            docs[split] += 1
            if split == "test":
                continue
            text = archive.read(name).decode("iso-8859-1")
            rows = masc_conll2008_experiences(
                text, document_id=name, split=split,
                source="MASC-CONLL-2008", negatives_per_token=2,
            )
            if not rows:
                raise ValueError(f"MASC-CONLL document produced no labels: {name}")
            examples[split].update(row.objective for row in rows)
            inserted += _ingest_rows(store, rows, batch)
        inserted += _flush(store, batch)
    if not docs["train"] or not docs["dev"]:
        raise ValueError("MASC document-held-out train or development set is empty")
    return {
        "release": MASC_RELEASE,
        "archive": path.name,
        "archive_sha256": archive_digest,
        "encoding": "ISO-8859-1",
        "documents": {key: docs[key] for key in ("train", "dev", "test")},
        "document_split": "stable SHA-256 by source document (70/15/15)",
        "imported_experiences": {
            key: dict(examples[key]) for key in ("train", "dev")
        },
        "rows_inserted": inserted,
        "negative_candidate_budget": 2,
        "dependency_supervision": {
            "attachment": "binary candidate-head examples with deterministic ROOT and lexical distractors",
            "relation": "one example per dependent conditioned on the gold HEAD",
        },
        "test_documents_parsed": 0,
        "annotation_scheme": (
            "CoNLL-2008 gold HEAD/DEPREL + predicate-indexed PropBank/NomBank ARG"
        ),
        "license_note": "Attribute MASC/ANC; source archive and sentence text are not redistributed.",
    }


def _read_gum(root: Path, store: LearningStore) -> dict[str, Any]:
    from benchmarks.gum_document_eval_v1 import ALLOWED_GENRES

    selected_docs: dict[str, tuple[str, ...]] = {}
    objective_counts = {"train": Counter(), "dev": Counter()}
    rst_docs = Counter()
    missing_rst = Counter()
    batch: list[LearningExperience] = []
    inserted = 0
    for split in ("train", "dev"):
        manifest = read_corpus_split_manifest(root / "splits.md", split)
        selected = tuple(
            doc for doc in manifest
            if len(doc.split("_", 2)) > 1 and doc.split("_", 2)[1] in ALLOWED_GENRES
        )
        if not selected:
            raise ValueError(f"GUM has no license-allowlisted documents in {split}")
        selected_docs[split] = selected
        for document_id in selected:
            rows = list(gum_coreference_experiences(
                root, document_id=document_id, split=split,
            ))
            rst_path = root / "_build" / "src" / "rst" / f"{document_id}.rs4"
            if rst_path.is_file():
                rows.extend(gum_erst_experiences(
                    rst_path.read_bytes(), document_id=document_id, split=split,
                    split_manifest=root / "splits.md",
                ))
                rst_docs[split] += 1
            else:
                missing_rst[split] += 1
            objective_counts[split].update(row.objective for row in rows)
            inserted += _ingest_rows(store, rows, batch)
    inserted += _flush(store, batch)
    overlap = set(selected_docs["train"]).intersection(selected_docs["dev"])
    if overlap:
        raise ValueError(f"GUM official train/dev share {len(overlap)} documents")
    test_manifest = read_corpus_split_manifest(root / "splits.md", "test")
    test_selected = [
        doc for doc in test_manifest
        if len(doc.split("_", 2)) > 1 and doc.split("_", 2)[1] in ALLOWED_GENRES
    ]
    return {
        "release": GUM_COMMIT,
        "format": "WebAnno TSV3 + TEI + eRST .rs4",
        "eligible_genres": sorted(ALLOWED_GENRES),
        "eligible_documents": {
            "train": len(selected_docs["train"]),
            "dev": len(selected_docs["dev"]),
            "test_reserved": len(test_selected),
        },
        "eRST_documents_imported": {
            "train": rst_docs["train"], "dev": rst_docs["dev"],
        },
        "documents_missing_eRST": {
            "train": missing_rst["train"], "dev": missing_rst["dev"],
        },
        "document_overlap": 0,
        "imported_experiences": {
            split: dict(objective_counts[split]) for split in ("train", "dev")
        },
        "rows_inserted": inserted,
        "test_documents_parsed": 0,
    }


class MajorityCorpusBaseline:
    """Training-only majority baseline; SemCor uses lemma/POS MFS."""

    def __init__(self, objective: str):
        self.objective = objective
        self.name = f"majority-baseline-{objective}-v1"

    def fit(self, examples: tuple[LearningExperience, ...]) -> dict:
        global_counts: Counter[str] = Counter()
        conditional: dict[str, Counter[str]] = defaultdict(Counter)
        for item in examples:
            label = canonical_json(item.target)
            global_counts[label] += 1
            if self.objective == "word_sense":
                key = canonical_json([
                    str(item.inputs["lemma"]), str(item.inputs["part_of_speech"]),
                ])
                conditional[key][label] += 1
        return {
            "global": dict(global_counts),
            "conditional": {key: dict(value) for key, value in conditional.items()},
        }

    def predict(self, model: dict, inputs: Mapping[str, Any]) -> Any | None:
        counts = model["global"]
        if self.objective == "word_sense":
            key = canonical_json([
                str(inputs["lemma"]), str(inputs["part_of_speech"]),
            ])
            counts = model["conditional"].get(key, {})
        if not counts:
            return None
        best = min(counts, key=lambda label: (-counts[label], label))
        return json.loads(best)

    @staticmethod
    def fingerprint(model: dict) -> dict:
        return model


def _store_split_summary(store: LearningStore) -> dict[str, dict[str, dict[str, int]]]:
    rows = store._conn.execute(
        """
        SELECT objective, split, COUNT(*) AS examples,
               COUNT(DISTINCT source || char(31) || document_id) AS documents
        FROM learning_experiences
        GROUP BY objective, split
        ORDER BY objective, split
        """
    ).fetchall()
    result: dict[str, dict[str, dict[str, int]]] = defaultdict(dict)
    for row in rows:
        result[str(row["objective"])][str(row["split"])] = {
            "examples": int(row["examples"]),
            "documents": int(row["documents"]),
        }
    return {key: dict(value) for key, value in result.items()}




def _coreference_confidence_threshold_sweep(
    adapter: SparseCategoricalCorpusAdapter,
    model: Mapping[str, Any],
    examples: tuple[LearningExperience, ...],
) -> list[dict[str, Any]]:
    """Measure precision/coverage trade-offs without selecting a threshold."""
    candidate_thresholds = sorted({
        float(adapter.min_confidence), 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95,
    })
    output = []
    gold_positive = sum(bool(item.target.get("coreferent")) for item in examples)
    gold_negative = len(examples) - gold_positive
    for threshold in candidate_thresholds:
        candidate = SparseCategoricalCorpusAdapter(
            name=adapter.name,
            objective=adapter.objective,
            min_support_documents=adapter.min_support_documents,
            min_confidence=threshold,
            min_margin=adapter.min_margin,
            alpha=adapter.alpha,
        )
        answered = correct = true_positive = false_positive = true_negative = 0
        for item in examples:
            prediction = candidate.predict(dict(model), item.inputs)
            if prediction is None:
                continue
            answered += 1
            gold = bool(item.target.get("coreferent"))
            predicted = bool(prediction.get("coreferent"))
            correct += predicted == gold
            if gold and predicted:
                true_positive += 1
            elif not gold and predicted:
                false_positive += 1
            elif not gold and not predicted:
                true_negative += 1
        output.append({
            "min_confidence": threshold,
            "min_margin": adapter.min_margin,
            "examples": len(examples),
            "answered": answered,
            "coverage": answered / len(examples) if examples else 0.0,
            "selective_accuracy": correct / answered if answered else 0.0,
            "positive_precision": (
                true_positive / (true_positive + false_positive)
                if true_positive + false_positive else 0.0
            ),
            "positive_recall": true_positive / gold_positive if gold_positive else 0.0,
            "negative_recall": true_negative / gold_negative if gold_negative else 0.0,
            "true_positive": true_positive,
            "false_positive": false_positive,
            "false_negative_or_abstained_positive": gold_positive - true_positive,
            "true_negative": true_negative,
            "threshold_selected": False,
        })
    return output


def _sparse_categorical_validation_diagnostics(
    adapter: SparseCategoricalCorpusAdapter,
    model: Mapping[str, Any],
    examples: tuple[LearningExperience, ...],
    training_examples: tuple[LearningExperience, ...] = (),
) -> dict[str, Any]:
    """Report label confusion and exact-feature collisions without exporting features."""
    train_labels = model.get("labels", {})
    train_documents = model.get("documents", {})
    supported = {
        label for label in train_labels
        if int(train_documents.get(label, 0)) >= adapter.min_support_documents
    }
    vocabulary = set(str(x) for x in model.get("vocabulary", ()))
    by_label: dict[str, Counter[str]] = defaultdict(Counter)
    confusion: Counter[tuple[str, str]] = Counter()
    feature_signatures: dict[str, Counter[str]] = defaultdict(Counter)
    feature_occurrences = seen_feature_occurrences = 0
    examples_with_seen_features = 0

    for item in training_examples:
        signature = canonical_json(sorted({
            str(value) for value in item.inputs.get("features", ()) if str(value)
        }))
        feature_signatures[signature][canonical_json(item.target)] += 1

    for item in examples:
        gold = canonical_json(item.target)
        stats = by_label[gold]
        stats["examples"] += 1
        features = {str(x) for x in item.inputs.get("features", ()) if str(x)}
        seen = features.intersection(vocabulary)
        feature_occurrences += len(features)
        seen_feature_occurrences += len(seen)
        examples_with_seen_features += bool(seen)
        if gold not in train_labels:
            stats["unseen_label_examples"] += 1
        elif gold not in supported:
            stats["below_support_examples"] += 1

        prediction = adapter.predict(model, item.inputs)
        if prediction is not None:
            predicted = canonical_json(prediction)
            stats["answered"] += 1
            confusion[(gold, predicted)] += 1
            if predicted == gold:
                stats["correct"] += 1

    per_label = []
    unseen_examples = below_support_examples = 0
    for label, stats in sorted(by_label.items()):
        train_examples = int(train_labels.get(label, 0))
        train_docs = int(train_documents.get(label, 0))
        dev_examples = int(stats["examples"])
        answered = int(stats["answered"])
        unseen_examples += int(stats["unseen_label_examples"])
        below_support_examples += int(stats["below_support_examples"])
        per_label.append({
            "target": json.loads(label),
            "train_examples": train_examples,
            "train_documents": train_docs,
            "development_examples": dev_examples,
            "answered": answered,
            "correct": int(stats["correct"]),
            "coverage": answered / dev_examples if dev_examples else 0.0,
            "selective_accuracy": (
                int(stats["correct"]) / answered if answered else 0.0
            ),
        })

    collision_signatures = [
        (signature, labels) for signature, labels in feature_signatures.items()
        if len(labels) > 1
    ]
    confusion_pairs = [
        {"gold": json.loads(gold), "predicted": json.loads(predicted), "count": count}
        for (gold, predicted), count in confusion.most_common(40)
        if gold != predicted
    ]

    return {
        "training_label_classes": len(train_labels),
        "training_labels_meeting_document_support": len(supported),
        "development_label_classes": len(by_label),
        "development_labels_unseen_in_training": sum(
            1 for label in by_label if label not in train_labels
        ),
        "development_labels_below_document_support": sum(
            1 for label in by_label
            if label in train_labels and label not in supported
        ),
        "development_examples_with_unseen_labels": unseen_examples,
        "development_examples_with_labels_below_document_support": below_support_examples,
        "development_feature_occurrences": feature_occurrences,
        "development_feature_occurrences_seen_in_training": seen_feature_occurrences,
        "development_feature_occurrence_coverage": (
            seen_feature_occurrences / feature_occurrences
            if feature_occurrences else 0.0
        ),
        "development_examples_with_no_seen_features": (
            len(examples) - examples_with_seen_features
        ),
        "per_label": per_label,
        "answered_confusion_pairs_top40": confusion_pairs,
        **({
            "confidence_threshold_sweep": _coreference_confidence_threshold_sweep(
                adapter, model, examples,
            )
        } if adapter.objective == "coreference_link" else {}),
        "training_exact_feature_signature_count": len(feature_signatures),
        "training_exact_feature_signature_collision_count": len(collision_signatures),
        "training_examples_in_colliding_signatures": sum(
            sum(labels.values()) for _, labels in collision_signatures
        ),
        "feature_values_exported": False,
        "source_text_exported": False,
    }


def _objective_comparisons(
    store: LearningStore, coordinator: SharedLearningCoordinator,
) -> dict[str, Any]:
    adapter_names = {
        "word_sense": "semcor-contextual-wsd-v1",
        "morphology": "morpheme-rules-v1",
        "ud_dependency_attachment": "ud-dependency-attachment-v1",
        "ud_dependency_relation": "ud-dependency-relation-v1",
        "masc_dependency_attachment": "masc-dependency-attachment-v1",
        "masc_dependency_relation": "masc-dependency-relation-v1",
        "masc_predicate_role": "masc-propbank-role-frames-v1",
        "coreference_link": "document-coreference-link-v1",
        "bridging_relation": "document-bridging-relation-v1",
        "discourse_relation": "document-discourse-relation-v1",
    }
    summary = _store_split_summary(store)
    registry = dict(coordinator.adapters())
    output = {}
    policy = ValidationPolicy()
    for objective, adapter_name in adapter_names.items():
        counts = summary.get(objective, {})
        train_counts, dev_counts = counts.get("train", {}), counts.get("dev", {})
        record: dict[str, Any] = {
            "adapter": adapter_name,
            "training_examples": train_counts.get("examples", 0),
            "training_documents": train_counts.get("documents", 0),
            "development_examples": dev_counts.get("examples", 0),
            "development_documents": dev_counts.get("documents", 0),
            "document_overlap": 0,
            "test_data_loaded": False,
            "promoted": False,
        }
        if not record["training_examples"] or not record["development_examples"]:
            record.update({
                "status": "insufficient_corpus_coverage",
                "reason": "no usable train or development examples",
            })
            output[objective] = record
            continue
        if adapter_name not in registry:
            record.update({"status": "adapter_not_registered"})
            output[objective] = record
            continue

        baseline = MajorityCorpusBaseline(objective)
        coordinator.register(baseline)
        baseline_run = coordinator.fit(baseline.name)
        baseline_receipt = coordinator.validate(baseline_run, policy=policy)
        baseline_metrics = dict(baseline_receipt.metrics)
        del baseline_run

        learner_run = coordinator.fit(adapter_name)
        learner_receipt = coordinator.validate(learner_run, policy=policy)
        learner_metrics = dict(learner_receipt.metrics)
        fit_diagnostics = getattr(learner_run.model, "fit_stats", None)
        learner_adapter = coordinator._adapter(adapter_name, objective)
        development_examples = store.experiences(objective, "dev")
        diagnostics_method = getattr(learner_adapter, "validation_diagnostics", None)
        if callable(diagnostics_method):
            fit_diagnostics = diagnostics_method(learner_run.model, development_examples)
        elif isinstance(learner_adapter, SparseCategoricalCorpusAdapter):
            fit_diagnostics = _sparse_categorical_validation_diagnostics(
                learner_adapter, learner_run.model, development_examples,
                store.experiences(objective, "train"),
            )
        record.update({
            "status": "evaluated",
            "baseline": {"name": baseline.name, "metrics": baseline_metrics},
            "wise": {
                "name": adapter_name,
                "run_id": learner_run.run_id,
                "model_fingerprint": learner_run.model_fingerprint,
                "metrics": learner_metrics,
                "fit_diagnostics": dict(fit_diagnostics or {}),
                "development_gate_accepted": learner_receipt.accepted,
                "development_gate_reason": learner_receipt.reason,
            },
            "delta_vs_baseline": {
                key: round(float(learner_metrics[key]) - float(baseline_metrics[key]), 6)
                for key in (
                    "accuracy", "coverage", "selective_accuracy",
                    "selective_error_rate",
                )
            },
            "test_partition_touched": False,
        })
        del learner_run
        output[objective] = record
    return output


def run(
    *, semcor_root: Path, wordnet_path: Path, ud_train: Path, ud_dev: Path, ud_test: Path,
    masc_archive: Path, gum_root: Path, output_path: Path,
) -> dict[str, Any]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    store = LearningStore(output_path.with_suffix(".sqlite3"))
    # This database is a disposable CI scratch store, not a durable user store.
    # WAL + NORMAL keeps SQLite crash consistency while avoiding a full sync
    # for every 12k-row ingestion transaction; failed runs are rebuilt from
    # pinned sources and never publish the scratch database.
    store._conn.execute("PRAGMA synchronous = NORMAL")
    try:
        semcor_report = _read_semcor(semcor_root, store)
        ud_report = _read_ud(ud_train, ud_dev, ud_test, store)
        masc_report = _read_masc(masc_archive, store)
        gum_report = _read_gum(gum_root, store)

        graph = WordNetLexicalGraph.from_gwn_lmf(
            wordnet_path, expected_version=WORDNET_RELEASE,
        )
        integrity = graph.integrity_report()
        if integrity["senses_missing_synset"] or not graph.synsets:
            raise ValueError("Open English WordNet graph failed integrity validation")
        coordinator = SharedLearningCoordinator(store)
        coordinator.register(SemCorWordSenseAdapter(graph))
        comparisons = _objective_comparisons(store, coordinator)

        report = {
            "schema": "WISE.RealCorpusSharedLearningReport.v1",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "source_revisions": {
                "semcor": SEM_COR_COMMIT,
                "wordnet": WORDNET_RELEASE,
                "ud_english_ewt": UD_EWT_COMMIT,
                "masc": MASC_RELEASE,
                "gum": GUM_COMMIT,
            },
            "corpora": {
                "semcor": semcor_report,
                "ud_english_ewt": ud_report,
                "masc_conll": masc_report,
                "gum": gum_report,
            },
            "wordnet_integrity": {
                "entries": integrity["entries"],
                "senses": integrity["senses"],
                "synsets": integrity["synsets"],
                "senses_missing_synset": integrity["senses_missing_synset"],
            },
            "ingestion": {
                "total_experiences": sum(store.summary()["experiences_by_split"].values()),
                "objectives": _store_split_summary(store),
                "source_text_or_annotation_rows_exported": False,
                "sqlite_database_uploaded": False,
            },
            "development_comparisons": comparisons,
            "heldout_policy": {
                "test_data_imported": False,
                "test_data_scored": False,
                "test_data_used_for_model_selection": False,
                "models_promoted": False,
                "description": (
                    "Only train and document-disjoint development experiences were "
                    "ingested. Reserved test documents were not parsed, scored, or fitted."
                ),
            },
        }
        output_path.write_text(
            json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        return report
    finally:
        store.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--semcor-root", type=Path, required=True)
    parser.add_argument("--wordnet", type=Path, required=True)
    parser.add_argument("--ud-train", type=Path, required=True)
    parser.add_argument("--ud-dev", type=Path, required=True)
    parser.add_argument("--ud-test", type=Path, required=True)
    parser.add_argument("--masc-conll-archive", type=Path, required=True)
    parser.add_argument("--gum-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run(
        semcor_root=args.semcor_root, wordnet_path=args.wordnet,
        ud_train=args.ud_train, ud_dev=args.ud_dev, ud_test=args.ud_test,
        masc_archive=args.masc_conll_archive, gum_root=args.gum_root,
        output_path=args.output,
    )
    print(json.dumps({
        "schema": report["schema"],
        "corpora": {
            name: (
                value.get("documents") or value.get("eligible_documents")
            )
            for name, value in report["corpora"].items()
        },
        "development_comparisons": {
            name: {
                "status": value["status"],
                "training_documents": value["training_documents"],
                "development_documents": value["development_documents"],
                "baseline": value.get("baseline", {}).get("metrics", {}),
                "wise": value.get("wise", {}).get("metrics", {}),
                "delta_vs_baseline": value.get("delta_vs_baseline", {}),
                "development_gate_accepted": value.get("wise", {}).get(
                    "development_gate_accepted"
                ),
            }
            for name, value in report["development_comparisons"].items()
        },
        "heldout_policy": report["heldout_policy"],
        "output": str(args.output),
    }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
