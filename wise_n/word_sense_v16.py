"""Non-neural contextual word-sense selection for WISE-N v1.6.

This module keeps candidate senses, ranked predictions and accepted selections
separate. It never turns a sense prediction into executable TaskIR.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from math import exp, log
from time import perf_counter
from typing import Any, Iterable

from .wordnet_semantics_v15 import WordNetLexicalGraph, normalize_lemma

SEMANTIC_WSD_SCHEMA = "WISE.WordSensePrediction.v1"
SEM_COR_SOURCE = "https://github.com/globalwordnet/semcor"
SEM_COR_COMMIT = "8512d600358e22e383a777d22872b42f4487bcaf"

_PENN_POS = {"N": "n", "V": "v", "J": "a", "R": "r"}
_POS_ALLOWED = {
    "n": frozenset({"n"}),
    "v": frozenset({"v"}),
    "a": frozenset({"a", "s"}),
    "r": frozenset({"r"}),
}
_STOP = frozenset(
    "a an the and or but if then of to in on at by for from with without "
    "is are was were be been being do does did has have had can could would "
    "should will shall may might must this that these those it its they them "
    "their he she we you i me my your our as not very more most all any each "
    "every some such than so too also".split()
)


def penn_to_wordnet_pos(tag: str) -> str | None:
    """Map a Penn Treebank tag to an OEWN POS; unsupported tags abstain."""
    if not isinstance(tag, str) or not tag:
        return None
    return _PENN_POS.get(tag[0].upper())


def _context_for_token(
    lemmas: list[str],
    pos_tags: list[str],
    target_index: int,
    window: int,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    terms: list[str] = []
    features: list[str] = []
    for index in range(max(0, target_index - window), min(len(lemmas), target_index + window + 1)):
        if index == target_index:
            continue
        lemma = normalize_lemma(lemmas[index])
        if not lemma or lemma in _STOP or not any(char.isalpha() for char in lemma):
            continue
        terms.append(lemma)
        tag = penn_to_wordnet_pos(pos_tags[index])
        side = "L" if index < target_index else "R"
        distance = abs(index - target_index)
        features.append("w:" + lemma)
        features.append(f"{side}{distance}:{lemma}")
        if tag is not None:
            features.append(f"p:{tag}:{lemma}")
    return tuple(terms), tuple(features)


@dataclass(frozen=True)
class WordSenseExample:
    document_id: str
    genre: str
    sentence_id: str
    token_index: int
    lemma: str
    part_of_speech: str
    gold_synset_id: str
    context_terms: tuple[str, ...]
    context_features: tuple[str, ...]

    @property
    def lemma_key(self) -> tuple[str, str]:
        return self.lemma, self.part_of_speech


def examples_from_semcor_document(
    document: dict[str, Any],
    *,
    document_id: str,
    genre: str,
    window: int = 5,
) -> tuple[list[WordSenseExample], dict[str, int]]:
    """Convert one Teanga SemCor document mapping into WSD examples."""
    if not isinstance(document, dict):
        raise ValueError("SemCor document must be a YAML mapping")
    examples: list[WordSenseExample] = []
    stats = Counter()
    for sentence_id, sentence in document.items():
        if sentence_id == "_meta":
            continue
        stats["sentences"] += 1
        if not isinstance(sentence, dict):
            stats["malformed_sentences"] += 1
            continue
        lemmas = sentence.get("lemmas")
        pos_tags = sentence.get("pos")
        annotations = sentence.get("oewn_key", [])
        # Token offsets and raw text are intentionally omitted by the
        # evaluation-only selective YAML loader; WSD only needs aligned lemma
        # and POS sequences plus the sparse sense annotation layer.
        if not isinstance(lemmas, list) or not isinstance(pos_tags, list):
            stats["malformed_sentences"] += 1
            continue
        if len(lemmas) != len(pos_tags):
            stats["malformed_sentences"] += 1
            continue
        if not isinstance(annotations, list):
            stats["malformed_annotations"] += 1
            continue
        clean_lemmas = [str(value) for value in lemmas]
        clean_pos = [str(value) for value in pos_tags]
        for annotation in annotations:
            stats["annotations"] += 1
            if not isinstance(annotation, (list, tuple)) or len(annotation) != 2:
                stats["malformed_annotations"] += 1
                continue
            try:
                index = int(annotation[0])
            except (TypeError, ValueError):
                stats["malformed_annotations"] += 1
                continue
            synset_id = annotation[1]
            if index < 0 or index >= len(lemmas) or not isinstance(synset_id, str) or not synset_id:
                stats["malformed_annotations"] += 1
                continue
            lemma = normalize_lemma(clean_lemmas[index])
            part_of_speech = penn_to_wordnet_pos(clean_pos[index])
            if not lemma or part_of_speech is None:
                stats["unsupported_pos_or_lemma"] += 1
                continue
            context_terms, context_features = _context_for_token(
                clean_lemmas, clean_pos, index, window
            )
            examples.append(WordSenseExample(
                document_id=document_id,
                genre=genre,
                sentence_id=str(sentence_id),
                token_index=index,
                lemma=lemma,
                part_of_speech=part_of_speech,
                gold_synset_id=synset_id,
                context_terms=context_terms,
                context_features=context_features,
            ))
    return examples, dict(stats)


def document_split(document_id: str, genre: str) -> str:
    """Stable source-document split: 70% train, 15% dev, 15% test."""
    key = f"{genre}/{document_id}"
    bucket = int.from_bytes(
        sha256(("WISE-SemCor-v1.6:" + key).encode("utf-8")).digest()[:4],
        "big",
    ) % 100
    if bucket < 15:
        return "test"
    if bucket < 30:
        return "dev"
    return "train"


def split_examples_by_document(
    examples: Iterable[WordSenseExample],
) -> dict[str, list[WordSenseExample]]:
    splits: dict[str, list[WordSenseExample]] = {
        "train": [], "dev": [], "test": []
    }
    for example in examples:
        splits[document_split(example.document_id, example.genre)].append(example)
    return splits


def candidate_synset_ids(
    graph: WordNetLexicalGraph,
    lemma: str,
    part_of_speech: str,
) -> tuple[str, ...]:
    key = (normalize_lemma(lemma), part_of_speech)
    cached = graph._candidate_synset_cache.get(key)
    if cached is not None:
        return cached
    allowed = _POS_ALLOWED.get(part_of_speech, frozenset())
    candidates = tuple(sorted({
        sense.synset_id
        for sense in graph.senses_for(lemma)
        if sense.part_of_speech in allowed and sense.synset_id in graph.synsets
    }))
    if len(graph._candidate_synset_cache) < 32_768:
        graph._candidate_synset_cache[key] = candidates
    return candidates


@dataclass(frozen=True)
class SensePrediction:
    method: str
    lemma: str
    part_of_speech: str
    top_synset_id: str | None
    ranked_synsets: tuple[tuple[str, float], ...]
    confidence: float | None
    status: str


class SparseSenseDisambiguator:
    """Per-lemma sparse Naive Bayes with an explicit MFS baseline.

    It learns discrete counts from annotated contexts. No embeddings, pretrained
    models or neural parameters are used. Only WordNet candidate synsets for the
    current lemma/POS can be returned.
    """

    def __init__(self, alpha: float = 0.25) -> None:
        if not 0.0 < alpha <= 10.0:
            raise ValueError("alpha must be in (0, 10]")
        self.alpha = float(alpha)
        self.sense_counts: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
        self.feature_counts: dict[tuple[str, str, str], Counter[str]] = defaultdict(Counter)
        self.feature_totals: Counter[tuple[str, str, str]] = Counter()
        self.vocabularies: dict[tuple[str, str], set[str]] = defaultdict(set)
        self.training_keys: set[tuple[str, str]] = set()
        self.fit_stats: dict[str, int] = {}

    def fit(
        self,
        examples: Iterable[WordSenseExample],
        graph: WordNetLexicalGraph,
    ) -> dict[str, int]:
        stats = Counter()
        for example in examples:
            stats["training_annotations_seen"] += 1
            candidates = candidate_synset_ids(graph, example.lemma, example.part_of_speech)
            if example.gold_synset_id not in candidates:
                stats["training_labels_not_in_wordnet_candidates"] += 1
                continue
            key = example.lemma_key
            self.sense_counts[key][example.gold_synset_id] += 1
            self.training_keys.add(key)
            feature_key = (example.lemma, example.part_of_speech, example.gold_synset_id)
            self.feature_counts[feature_key].update(example.context_features)
            self.feature_totals[feature_key] += len(example.context_features)
            self.vocabularies[key].update(example.context_features)
            stats["training_annotations_used"] += 1
        stats["trained_lemma_pos_pairs"] = len(self.training_keys)
        self.fit_stats = dict(stats)
        return self.fit_stats

    def _empty(
        self,
        example: WordSenseExample,
        method: str,
        status: str,
    ) -> SensePrediction:
        return SensePrediction(
            method, example.lemma, example.part_of_speech, None, (), None, status
        )

    @staticmethod
    def _softmax(scored: list[tuple[str, float]]) -> tuple[tuple[str, float], ...]:
        if not scored:
            return ()
        maximum = max(score for _, score in scored)
        values = [
            (synset, exp(max(-700.0, min(0.0, score - maximum))))
            for synset, score in scored
        ]
        total = sum(value for _, value in values)
        normalized = ((synset, value / total) for synset, value in values)
        # The first item is the chosen sense, so rank by posterior probability
        # rather than preserving the lexical candidate order.
        return tuple(sorted(
            normalized,
            key=lambda item: (-item[1], item[0]),
        ))

    def predict(
        self,
        example: WordSenseExample,
        graph: WordNetLexicalGraph,
        *,
        method: str = "contextual_nb",
    ) -> SensePrediction:
        candidates = candidate_synset_ids(graph, example.lemma, example.part_of_speech)
        if not candidates:
            return self._empty(example, method, "no_wordnet_candidate")
        key = example.lemma_key

        if method == "gloss_overlap":
            ranking = graph.rank_senses_by_context(
                example.lemma,
                " ".join(example.context_terms),
                example.part_of_speech,
            )
            scores: dict[str, float] = {}
            for item in ranking.candidates:
                synset_id = item.sense.synset_id
                if synset_id in candidates:
                    scores[synset_id] = max(scores.get(synset_id, 0.0), item.score)
            ranked = tuple(sorted(scores.items(), key=lambda item: (-item[1], item[0])))
            if not ranked:
                return self._empty(example, method, "no_gloss_candidates")
            return SensePrediction(
                method, example.lemma, example.part_of_speech,
                ranked[0][0], ranked, None, ranking.status,
            )

        counts = self.sense_counts.get(key)
        if not counts:
            return self._empty(example, method, "no_training_examples")
        known = [synset_id for synset_id in candidates if counts.get(synset_id, 0) > 0]
        if not known:
            return self._empty(example, method, "no_trained_candidate_sense")

        if method == "mfs":
            total = sum(counts[synset_id] for synset_id in known)
            ranked = tuple(sorted(
                ((synset_id, counts[synset_id] / total) for synset_id in known),
                key=lambda item: (-item[1], item[0]),
            ))
            return SensePrediction(
                method, example.lemma, example.part_of_speech,
                ranked[0][0], ranked, ranked[0][1], "most_frequent_sense",
            )

        if method != "contextual_nb":
            raise ValueError(f"unsupported WSD method: {method!r}")

        alpha = self.alpha
        vocabulary = self.vocabularies.get(key, set())
        vocabulary_size = max(1, len(vocabulary))
        total_senses = sum(counts[synset_id] for synset_id in known)
        scored: list[tuple[str, float]] = []
        for synset_id in known:
            feature_key = (example.lemma, example.part_of_speech, synset_id)
            feature_counts = self.feature_counts.get(feature_key, Counter())
            feature_total = self.feature_totals.get(feature_key, 0)
            score = log((counts[synset_id] + alpha) / (
                total_senses + alpha * len(known)
            ))
            denominator = feature_total + alpha * vocabulary_size
            for feature in example.context_features:
                if feature in vocabulary:
                    score += log((feature_counts.get(feature, 0) + alpha) / denominator)
            scored.append((synset_id, score))

        ranked = self._softmax(scored)
        if not ranked:
            return self._empty(example, method, "no_contextual_scores")
        return SensePrediction(
            method, example.lemma, example.part_of_speech,
            ranked[0][0], ranked, ranked[0][1], "ranked_candidate_senses",
        )


def choose_precision_threshold(
    examples: list[WordSenseExample],
    predictions: list[SensePrediction],
    *,
    target_precision: float = 0.90,
    min_predictions: int = 100,
) -> dict[str, Any]:
    """Choose a threshold on development data only, maximizing covered cases."""
    if len(examples) != len(predictions):
        raise ValueError("examples and predictions must have equal length")
    ranked = sorted(
        (
            (
                float(prediction.confidence),
                int(prediction.top_synset_id == example.gold_synset_id),
            )
            for example, prediction in zip(examples, predictions)
            if prediction.top_synset_id is not None and prediction.confidence is not None
        ),
        key=lambda item: item[0],
        reverse=True,
    )
    # Sweep confidence groups from highest to lowest once. A threshold accepts
    # the complete group at that score, so tied scores are never split.
    best: dict[str, Any] | None = None
    accepted = 0
    correct = 0
    index = 0
    while index < len(ranked):
        threshold = ranked[index][0]
        while index < len(ranked) and ranked[index][0] == threshold:
            correct += ranked[index][1]
            accepted += 1
            index += 1
        if accepted < min_predictions:
            continue
        precision = correct / accepted
        if precision + 1e-12 < target_precision:
            continue
        if best is None or accepted > best["accepted"]:
            best = {
                "threshold": threshold,
                "accepted": accepted,
                "precision": precision,
                "coverage": accepted / len(examples) if examples else 0.0,
            }
    if best is None:
        return {
            "target_precision": target_precision,
            "min_predictions": min_predictions,
            "threshold": None,
            "accepted": 0,
            "precision": None,
            "coverage": 0.0,
            "target_met": False,
        }
    return {
        "target_precision": target_precision,
        "min_predictions": min_predictions,
        **best,
        "target_met": True,
    }


def _ece(
    examples: list[WordSenseExample],
    predictions: list[SensePrediction],
    bins: int = 10,
) -> float | None:
    rows = [
        (prediction.confidence, prediction.top_synset_id == example.gold_synset_id)
        for example, prediction in zip(examples, predictions)
        if prediction.top_synset_id is not None and prediction.confidence is not None
    ]
    if not rows:
        return None
    error = 0.0
    for bin_index in range(bins):
        lower, upper = bin_index / bins, (bin_index + 1) / bins
        bucket = [
            (confidence, correct)
            for confidence, correct in rows
            if lower <= confidence < upper or (bin_index == bins - 1 and confidence == 1.0)
        ]
        if not bucket:
            continue
        mean_confidence = sum(value for value, _ in bucket) / len(bucket)
        accuracy = sum(correct for _, correct in bucket) / len(bucket)
        error += len(bucket) / len(rows) * abs(mean_confidence - accuracy)
    return error


def _macro_f1(rows: list[tuple[str, str]]) -> float | None:
    if not rows:
        return None
    gold_counts: Counter[str] = Counter()
    predicted_counts: Counter[str] = Counter()
    true_positive: Counter[str] = Counter()
    for gold, predicted in rows:
        gold_counts[gold] += 1
        predicted_counts[predicted] += 1
        if gold == predicted:
            true_positive[gold] += 1
    labels = set(gold_counts) | set(predicted_counts)
    scores = []
    for label in labels:
        tp = true_positive[label]
        fp = predicted_counts[label] - tp
        fn = gold_counts[label] - tp
        denominator = 2 * tp + fp + fn
        if denominator:
            scores.append((2 * tp) / denominator)
    return sum(scores) / len(scores) if scores else None


def _top_level_metrics(
    examples: list[WordSenseExample],
    predictions: list[SensePrediction],
    graph: WordNetLexicalGraph,
    training_keys: set[tuple[str, str]],
) -> dict[str, Any]:
    total = len(examples)
    if len(examples) != len(predictions):
        raise ValueError("examples and predictions must have equal length")

    answered = 0
    correct = 0
    reciprocal_rank_total = 0.0
    gold_candidate_count = 0
    pairs: list[tuple[str, str]] = []
    pos_counts: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    genre_counts: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    candidate_cache: dict[tuple[str, str], frozenset[str]] = {}

    # One pass over examples replaces a complete scan for every POS and genre.
    for example, prediction in zip(examples, predictions):
        key = example.lemma_key
        candidates = candidate_cache.get(key)
        if candidates is None:
            candidates = frozenset(candidate_synset_ids(
                graph, example.lemma, example.part_of_speech
            ))
            candidate_cache[key] = candidates
        gold_candidate_count += int(example.gold_synset_id in candidates)

        pos_row = pos_counts[example.part_of_speech]
        genre_row = genre_counts[example.genre]
        pos_row[0] += 1
        genre_row[0] += 1

        if prediction.top_synset_id is None:
            continue
        answered += 1
        is_correct = prediction.top_synset_id == example.gold_synset_id
        correct += int(is_correct)
        pos_row[1] += 1
        genre_row[1] += 1
        pos_row[2] += int(is_correct)
        genre_row[2] += int(is_correct)
        pairs.append((example.gold_synset_id, prediction.top_synset_id))

        for rank, (synset_id, _) in enumerate(prediction.ranked_synsets, start=1):
            if synset_id == example.gold_synset_id:
                reciprocal_rank_total += 1.0 / rank
                break

    def slice_metrics(counts: dict[str, list[int]]) -> dict[str, Any]:
        return {
            key: {
                "examples": values[0],
                "answered": values[1],
                "coverage": values[1] / values[0] if values[0] else 0.0,
                "top1_accuracy": values[2] / values[1] if values[1] else None,
            }
            for key, values in sorted(counts.items())
        }

    return {
        "examples": total,
        "answered": answered,
        "coverage": answered / total if total else 0.0,
        "top1_accuracy": correct / answered if answered else None,
        "accuracy_over_all_annotations": correct / total if total else 0.0,
        "candidate_sense_coverage": gold_candidate_count / total if total else 0.0,
        "candidate_sense_examples": gold_candidate_count,
        "seen_lemma_pos_examples": sum(example.lemma_key in training_keys for example in examples),
        "unseen_lemma_pos_examples": sum(example.lemma_key not in training_keys for example in examples),
        "mean_reciprocal_rank": reciprocal_rank_total / answered if answered else None,
        "macro_f1": _macro_f1(pairs),
        "expected_calibration_error": _ece(examples, predictions),
        "by_pos": slice_metrics(pos_counts),
        "by_genre": slice_metrics(genre_counts),
    }


def evaluate_methods(
    train: list[WordSenseExample],
    dev: list[WordSenseExample],
    test: list[WordSenseExample],
    graph: WordNetLexicalGraph,
    *,
    target_precision: float = 0.90,
) -> dict[str, Any]:
    timings: dict[str, float] = {}
    phase_started = perf_counter()
    model = SparseSenseDisambiguator()
    fit_stats = model.fit(train, graph)
    timings["training"] = perf_counter() - phase_started
    print(
        f"[semcor-wsd] model trained on {fit_stats.get('training_annotations_used', 0)} "
        f"annotations in {timings['training']:.2f}s",
        flush=True,
    )

    results: dict[str, Any] = {}
    for method in ("mfs", "gloss_overlap", "contextual_nb"):
        print(f"[semcor-wsd] scoring method={method}", flush=True)
        phase_started = perf_counter()
        dev_predictions = [
            model.predict(example, graph, method=method) for example in dev
        ]
        dev_seconds = perf_counter() - phase_started

        phase_started = perf_counter()
        test_predictions = [
            model.predict(example, graph, method=method) for example in test
        ]
        test_seconds = perf_counter() - phase_started

        phase_started = perf_counter()
        metrics = _top_level_metrics(
            test, test_predictions, graph, model.training_keys
        )
        metrics_seconds = perf_counter() - phase_started

        if method == "gloss_overlap":
            calibration: dict[str, Any] = {
                "status": "not_calibrated",
                "reason": "gloss-overlap scores are heuristic ranking scores, not probabilities",
                "target_precision": target_precision,
            }
        else:
            phase_started = perf_counter()
            calibration = choose_precision_threshold(
                dev, dev_predictions, target_precision=target_precision
            )
            timings[f"{method}_threshold_selection"] = perf_counter() - phase_started

        threshold = calibration.get("threshold")
        if threshold is not None:
            accepted = [
                (example, prediction)
                for example, prediction in zip(test, test_predictions)
                if prediction.top_synset_id is not None
                and prediction.confidence is not None
                and prediction.confidence >= threshold
            ]
        else:
            accepted = []
        selective_correct = sum(
            prediction.top_synset_id == example.gold_synset_id
            for example, prediction in accepted
        )
        metrics["selective"] = {
            "threshold": threshold,
            "accepted": len(accepted),
            "coverage": len(accepted) / len(test) if test else 0.0,
            "precision": selective_correct / len(accepted) if accepted else None,
            "target_precision": target_precision,
            "target_met_on_test": (
                bool(accepted)
                and selective_correct / len(accepted) >= target_precision
            ),
            "threshold_selected_on": "development_split_only",
        }
        results[method] = {
            "metrics": metrics,
            "development_calibration": calibration,
        }
        timings[f"{method}_dev_scoring"] = dev_seconds
        timings[f"{method}_test_scoring"] = test_seconds
        timings[f"{method}_metrics"] = metrics_seconds
        print(
            f"[semcor-wsd] method={method} done: "
            f"dev={dev_seconds:.2f}s test={test_seconds:.2f}s "
            f"metrics={metrics_seconds:.2f}s",
            flush=True,
        )

    return {
        "training": fit_stats,
        "methods": results,
        "timings_seconds": {
            key: round(value, 3) for key, value in timings.items()
        },
        "workload": {
            "train_examples": len(train),
            "development_examples": len(dev),
            "test_examples": len(test),
        },
    }


def corpus_split_summary(
    splits: dict[str, list[WordSenseExample]],
    document_splits: dict[str, set[str]],
) -> dict[str, Any]:
    return {
        name: {
            "documents": len(document_splits[name]),
            "sense_annotations": len(splits[name]),
            "genres": sorted({example.genre for example in splits[name]}),
        }
        for name in ("train", "dev", "test")
    }
