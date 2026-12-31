from __future__ import annotations

import hashlib
import json
import os
import random
import re
import resource
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from wise_n.sparse_language_v11 import (
    SparseLabelMemory,
    extract_slot_mentions,
    slot_context_text,
    sparse_features,
)

DATASET = "AmazonScience/massive"
REVISION = "94958ebe4ab780f71b185b8be505c1ef8e60dbd2"
LOCALES = ("en-US", "sw-KE")
SPLITS = ("train", "validation", "test")
BASE_URL = "https://huggingface.co/datasets/AmazonScience/massive/resolve"
USER_AGENT = "WISE-N-v1.1-research-benchmark/1.0"
RESULT_PATH = Path("results/massive_v11_report.json")


@dataclass(frozen=True)
class Utterance:
    locale: str
    split: str
    scenario: str
    intent: str
    text: str
    annotated_text: str


@dataclass(frozen=True)
class LoadedSplit:
    rows: tuple[Utterance, ...]
    sha256: str
    bytes_downloaded: int


def _download_parquet(locale: str, split: str, cache_dir: Path) -> tuple[Path, str, int]:
    if locale not in LOCALES or split not in SPLITS:
        raise ValueError("unsupported MASSIVE locale or split")
    filename = f"{split}-00000-of-00001.parquet"
    url = f"{BASE_URL}/{REVISION}/{locale}/{filename}"
    destination = cache_dir / locale / filename
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists() or destination.stat().st_size == 0:
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        temporary = destination.with_suffix(destination.suffix + ".part")
        try:
            with urllib.request.urlopen(request, timeout=90) as response, temporary.open("wb") as stream:
                while chunk := response.read(1024 * 1024):
                    stream.write(chunk)
            temporary.replace(destination)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise
    digest = hashlib.sha256(destination.read_bytes()).hexdigest()
    return destination, digest, destination.stat().st_size


def _decode_label(value: Any, names: list[str] | None) -> str:
    if isinstance(value, int) and names is not None and 0 <= value < len(names):
        return str(names[value])
    return str(value)


def _class_names(schema: Any, column: str) -> list[str] | None:
    for raw in (schema.metadata or {}).values():
        try:
            document = json.loads(raw.decode("utf-8"))
        except Exception:
            continue
        candidates = [
            document.get("features", {}),
            document.get("info", {}).get("features", {}),
        ]
        for features in candidates:
            feature = features.get(column) if isinstance(features, dict) else None
            if isinstance(feature, dict) and isinstance(feature.get("names"), list):
                return [str(value) for value in feature["names"]]
    field = schema.field(column)
    for raw in (field.metadata or {}).values():
        try:
            feature = json.loads(raw.decode("utf-8"))
        except Exception:
            continue
        if isinstance(feature, dict) and isinstance(feature.get("names"), list):
            return [str(value) for value in feature["names"]]
    return None


def load_split(locale: str, split: str, cache_dir: Path) -> LoadedSplit:
    try:
        import pyarrow.parquet as parquet
    except ImportError as exc:
        raise RuntimeError(
            "Install the evaluation-only dependency from requirements-benchmark.txt; "
            "pyarrow is not a WISE runtime dependency"
        ) from exc
    path, digest, size = _download_parquet(locale, split, cache_dir)
    table = parquet.read_table(path)
    required = {"scenario", "intent", "utt", "annot_utt"}
    missing = required.difference(table.column_names)
    if missing:
        raise ValueError(f"MASSIVE {locale}/{split} missing columns: {sorted(missing)}")
    intent_names = _class_names(table.schema, "intent")
    scenario_names = _class_names(table.schema, "scenario")
    rows: list[Utterance] = []
    for row in table.to_pylist():
        text = str(row.get("utt") or "").strip()
        if text:
            rows.append(Utterance(
                locale=locale,
                split=split,
                scenario=_decode_label(row.get("scenario"), scenario_names),
                intent=_decode_label(row.get("intent"), intent_names),
                text=text,
                annotated_text=str(row.get("annot_utt") or ""),
            ))
    if not rows:
        raise ValueError(f"MASSIVE {locale}/{split} contained no usable utterances")
    return LoadedSplit(tuple(rows), digest, size)


def _stratified_incremental_parts(rows: tuple[Utterance, ...], fraction: float = 0.60):
    grouped: dict[str, list[Utterance]] = defaultdict(list)
    for row in rows:
        grouped[row.intent].append(row)
    first: list[Utterance] = []
    second: list[Utterance] = []
    rng = random.Random(1101)
    for label in sorted(grouped):
        group = grouped[label][:]
        rng.shuffle(group)
        cutoff = max(1, int(len(group) * fraction))
        first.extend(group[:cutoff])
        second.extend(group[cutoff:])
    rng.shuffle(first)
    rng.shuffle(second)
    return first, second


def _slot_examples(rows: list[Utterance]):
    for row in rows:
        for mention in extract_slot_mentions(row.text, row.annotated_text):
            yield slot_context_text(mention), mention.label, mention.value


def _metrics(labels: list[str], candidates: list[str | None], accepted: list[str | None]):
    total = len(labels)
    if not total:
        return {
            "examples": 0, "accuracy": None, "macro_f1": None,
            "coverage": 0.0, "selective_accuracy": None, "refused": 0,
        }
    correct = sum(prediction == gold for gold, prediction in zip(labels, candidates))
    classes = sorted(set(labels) | {label for label in candidates if label is not None})
    f1_values = []
    for klass in classes:
        tp = sum(gold == klass and pred == klass for gold, pred in zip(labels, candidates))
        fp = sum(gold != klass and pred == klass for gold, pred in zip(labels, candidates))
        fn = sum(gold == klass and pred != klass for gold, pred in zip(labels, candidates))
        denominator = 2 * tp + fp + fn
        f1_values.append((2 * tp / denominator) if denominator else 0.0)
    answered = [(gold, pred) for gold, pred in zip(labels, accepted) if pred is not None]
    return {
        "examples": total,
        "accuracy": correct / total,
        "macro_f1": sum(f1_values) / len(f1_values) if f1_values else 0.0,
        "coverage": len(answered) / total,
        "selective_accuracy": (
            sum(gold == pred for gold, pred in answered) / len(answered)
            if answered else None
        ),
        "refused": total - len(answered),
    }



def evaluate_majority_baseline(training_labels: list[str], evaluation_labels: list[str]) -> dict:
    """Evaluate a train-only majority-label baseline on a held-out split."""
    if not training_labels:
        raise ValueError("majority baseline needs training labels")
    majority_label, majority_count = Counter(training_labels).most_common(1)[0]
    predictions = [majority_label] * len(evaluation_labels)
    metrics = _metrics(evaluation_labels, predictions, predictions)
    metrics["majority_label"] = majority_label
    metrics["majority_training_examples"] = majority_count
    metrics["training_classes"] = len(set(training_labels))
    return metrics


def _slot_labels(rows: list[Utterance]) -> list[str]:
    return [label for _, label, _ in _slot_examples(rows)]

def evaluate_intents(model: SparseLabelMemory, rows: list[Utterance]):
    gold: list[str] = []
    candidates: list[str | None] = []
    accepted: list[str | None] = []
    per_domain: dict[str, list[tuple[str, str | None]]] = defaultdict(list)
    for row in rows:
        prediction = model.predict(row.text)
        gold.append(row.intent)
        candidates.append(prediction.candidate)
        accepted.append(prediction.label)
        per_domain[row.scenario].append((row.intent, prediction.candidate))
    metrics = _metrics(gold, candidates, accepted)
    metrics["domain_accuracy"] = {
        domain: sum(actual == predicted for actual, predicted in values) / len(values)
        for domain, values in sorted(per_domain.items())
    }
    return metrics


def evaluate_slots(
    model: SparseLabelMemory,
    rows: list[Utterance],
    training_surface_labels: dict[str, set[str]],
):
    gold: list[str] = []
    candidates: list[str | None] = []
    accepted: list[str | None] = []
    ambiguous_gold: list[str] = []
    ambiguous_candidates: list[str | None] = []
    for row in rows:
        for mention in extract_slot_mentions(row.text, row.annotated_text):
            prediction = model.predict(slot_context_text(mention))
            gold.append(mention.label)
            candidates.append(prediction.candidate)
            accepted.append(prediction.label)
            if len(training_surface_labels.get(mention.value.casefold(), set())) > 1:
                ambiguous_gold.append(mention.label)
                ambiguous_candidates.append(prediction.candidate)
    metrics = _metrics(gold, candidates, accepted)
    metrics["gold_span_slot_type_accuracy"] = metrics["accuracy"]
    metrics["observed_slot_types"] = len(set(gold))
    metrics["ambiguous_surface_examples"] = len(ambiguous_gold)
    metrics["ambiguous_surface_accuracy"] = (
        sum(gold_label == predicted for gold_label, predicted in zip(ambiguous_gold, ambiguous_candidates))
        / len(ambiguous_gold) if ambiguous_gold else None
    )
    return metrics


def _surface_inventory(rows: list[Utterance]) -> dict[str, set[str]]:
    inventory: dict[str, set[str]] = defaultdict(set)
    for _, label, value in _slot_examples(rows):
        inventory[value.casefold()].add(label)
    return inventory


def _token_set(rows: list[Utterance]) -> set[str]:
    vocabulary: set[str] = set()
    for row in rows:
        vocabulary.update(
            feature[2:] for feature in sparse_features(row.text)
            if feature.startswith("w:")
        )
    return vocabulary


def _oov_rate(training_rows: list[Utterance], test_rows: list[Utterance]) -> float:
    known = _token_set(training_rows)
    tokens = [
        match.group(0).casefold()
        for row in test_rows
        for match in re.finditer(r"[^\W_]+(?:['’][^\W_]+)?", row.text, re.UNICODE)
    ]
    return sum(token not in known for token in tokens) / len(tokens) if tokens else 0.0


def _fit_intent(rows: list[Utterance]) -> SparseLabelMemory:
    return SparseLabelMemory().fit((row.text, row.intent) for row in rows)


def _fit_slots(rows: list[Utterance]) -> SparseLabelMemory:
    return SparseLabelMemory().fit((text, label) for text, label, _ in _slot_examples(rows))


def _evaluate_locale(locale: str, splits: dict[str, list[Utterance]]) -> dict:
    training, validation, testing = splits["train"], splits["validation"], splits["test"]
    first, second = _stratified_incremental_parts(tuple(training))
    intent_model = _fit_intent(first)
    slot_model = _fit_slots(first)
    stage_one = {
        "intent": evaluate_intents(intent_model, testing),
        "slots": evaluate_slots(slot_model, testing, _surface_inventory(first)),
    }
    intent_model.fit((row.text, row.intent) for row in second)
    slot_model.fit((text, label) for text, label, _ in _slot_examples(second))
    final = {
        "validation": {
            "intent": evaluate_intents(intent_model, validation),
            "slots": evaluate_slots(slot_model, validation, _surface_inventory(training)),
        },
        "test": {
            "intent": evaluate_intents(intent_model, testing),
            "slots": evaluate_slots(slot_model, testing, _surface_inventory(training)),
        },
    }
    baselines = {
        "validation": {
            "intent_majority": evaluate_majority_baseline(
                [row.intent for row in training], [row.intent for row in validation]
            ),
            "slot_majority": evaluate_majority_baseline(
                _slot_labels(training), _slot_labels(validation)
            ),
        },
        "test": {
            "intent_majority": evaluate_majority_baseline(
                [row.intent for row in training], [row.intent for row in testing]
            ),
            "slot_majority": evaluate_majority_baseline(
                _slot_labels(training), _slot_labels(testing)
            ),
        },
    }
    return {
        "locale": locale,
        "training_examples": len(training),
        "validation_examples": len(validation),
        "test_examples": len(testing),
        "intent_classes": len({row.intent for row in training}),
        "domains_in_train": len({row.scenario for row in training}),
        "incremental_learning": {
            "initial_fraction": 0.60,
            "initial_examples": len(first),
            "additional_examples": len(second),
            "stage_one_test": stage_one,
            "after_incremental_update_test": final["test"],
            "test_accuracy_change": {
                "intent": final["test"]["intent"]["accuracy"] - stage_one["intent"]["accuracy"],
                "slot_type": final["test"]["slots"]["accuracy"] - stage_one["slots"]["accuracy"],
            },
        },
        "final_evaluation": final,
        "majority_baselines": baselines,
        "intent_memory": {
            "labels": len(intent_model.labels),
            "vocabulary_features": intent_model.vocabulary_size,
            "stored_feature_values": intent_model.stored_feature_values,
            "serialized_bytes": intent_model.serialized_size_bytes,
            "trainable_neural_parameters": intent_model.trainable_neural_parameter_count,
            "test_word_oov_rate": _oov_rate(training, testing),
        },
        "slot_memory": {
            "labels": len(slot_model.labels),
            "vocabulary_features": slot_model.vocabulary_size,
            "stored_feature_values": slot_model.stored_feature_values,
            "serialized_bytes": slot_model.serialized_size_bytes,
            "trainable_neural_parameters": slot_model.trainable_neural_parameter_count,
        },
    }


def main() -> None:
    cache_dir = Path(os.environ.get(
        "WISE_MASSIVE_CACHE", "~/.cache/wise/massive-v11"
    )).expanduser()
    rows_by_locale: dict[str, dict[str, list[Utterance]]] = {}
    manifest: dict[str, dict[str, dict[str, Any]]] = {}
    started = time.perf_counter()
    for locale in LOCALES:
        rows_by_locale[locale] = {}
        manifest[locale] = {}
        for split in SPLITS:
            loaded = load_split(locale, split, cache_dir)
            rows_by_locale[locale][split] = list(loaded.rows)
            manifest[locale][split] = {
                "sha256": loaded.sha256,
                "bytes": loaded.bytes_downloaded,
                "examples": len(loaded.rows),
            }

    locale_reports = {
        locale: _evaluate_locale(locale, rows_by_locale[locale])
        for locale in LOCALES
    }
    english = rows_by_locale["en-US"]["train"]
    swahili_test = rows_by_locale["sw-KE"]["test"]
    cross_language_model = _fit_intent(english)
    cross_language = evaluate_intents(cross_language_model, swahili_test)

    elapsed = time.perf_counter() - started
    peak_rss_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report = {
        "version": "WISE-N-v1.1",
        "dataset": DATASET,
        "dataset_revision": REVISION,
        "license": "CC-BY-4.0",
        "source": "https://huggingface.co/datasets/AmazonScience/massive",
        "dataset_citation": (
            "FitzGerald et al. (2023), MASSIVE: A 1M-example multilingual natural "
            "language understanding dataset with 51 typologically-diverse languages, ACL."
        ),
        "method": {
            "learner": "incremental sparse TF-IDF class prototypes",
            "features": ["unicode word unigrams", "ordered word bigrams", "character 3-grams", "character 4-grams"],
            "updates": "incremental sparse count accumulation; no full retraining required",
            "slot_evaluation": "gold-span slot-type classification; gold spans isolate the phrase",
            "neural_weights": 0,
            "pretrained_models": 0,
            "embeddings": 0,
            "external_llm": 0,
            "runtime_dependencies": "Python standard library only",
            "benchmark_only_dependency": "pyarrow reads pinned Parquet files; it is not a WISE runtime dependency",
        },
        "download_manifest": manifest,
        "locales": locale_reports,
        "cross_language_intent": {
            "train_locale": "en-US",
            "test_locale": "sw-KE",
            "train_examples": len(english),
            "test_examples": len(swahili_test),
            "metrics": cross_language,
            "interpretation": "diagnostic transfer result, separate from each locale's supervised score",
        },
        "process": {
            "elapsed_seconds": elapsed,
            "peak_process_rss_mib": peak_rss_kib / 1024.0,
            "python": sys.version.split()[0],
            "numpy_loaded_by_benchmark_process": "numpy" in sys.modules,
            "torch_loaded_by_benchmark_process": "torch" in sys.modules,
            "tensorflow_loaded_by_benchmark_process": "tensorflow" in sys.modules,
        },
    }
    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
