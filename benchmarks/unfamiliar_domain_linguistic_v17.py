from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path

from wise_n.linguistic_analysis_v15 import read_conllu
from wise_n.linguistic_transfer_v17 import EnglishLinguisticTransfer
from wise_n.sparse_language_v11 import SparseLabelMemory
from wise_n.wordnet_semantics_v15 import WORDNET_RELEASE, WordNetLexicalGraph

CLINC_COMMIT = "828f8093932c8fe6ca7936c3d2e52903b1c523de"
EWT_REVISION = "491be069d36e378f67c29f183699eea88308ea42"
HELD_OUT_DOMAINS = ("auto_and_commute", "travel")
FEATURE_VARIANTS = {
    "morphology_pos": frozenset({"morphology_pos"}),
    "argument_structure": frozenset({"argument_structure"}),
    "argument_reasoning": frozenset({"argument_reasoning"}),
    "semantic_argument_composition": frozenset({"semantic_argument_composition"}),
    "argument_reasoning_with_semantics": frozenset({
        "argument_reasoning", "semantic_argument_composition",
    }),
    "semantic_roles": frozenset({"semantic_roles"}),
    "lexical_semantics": frozenset({"lexical_semantics"}),
    "all_linguistic": frozenset({
        "morphology_pos", "argument_structure", "argument_reasoning",
        "semantic_argument_composition", "semantic_roles", "lexical_semantics",
    }),
}

# All available CLINC150 seen training domains become cross-validation proxies.


def _rows(payload: dict, key: str) -> list[tuple[str, str]]:
    value = payload.get(key)
    if not isinstance(value, list):
        raise ValueError(f"CLINC150 dataset is missing list {key!r}")
    rows = []
    for row in value:
        if not isinstance(row, list) or len(row) != 2:
            raise ValueError(f"invalid row in CLINC150 split {key!r}")
        text, label = row
        if not isinstance(text, str) or not isinstance(label, str):
            raise ValueError(f"invalid text/label in CLINC150 split {key!r}")
        rows.append((text, label))
    return rows


def _choose_threshold(scores: list[float], max_far: float) -> float:
    if not scores or not 0.0 <= max_far < 1.0:
        raise ValueError("invalid unknown-validation scores or false-accept target")
    for threshold in sorted(set(float(score) for score in scores)):
        if sum(score >= threshold for score in scores) / len(scores) <= max_far:
            return threshold
    return math.nextafter(max(scores), math.inf)


def _score_metrics(
    scores: list[float],
    margins: list[float],
    threshold: float,
    margin_threshold: float,
) -> dict:
    if len(scores) != len(margins):
        raise ValueError("score and margin arrays must have equal length")
    accepted = sum(
        score >= threshold and margin >= margin_threshold
        for score, margin in zip(scores, margins)
    )
    count = len(scores)
    return {
        "count": count,
        "accepted": accepted,
        "false_accept_rate": accepted / count if count else 0.0,
        "rejection_rate": 1.0 - accepted / count if count else 0.0,
    }


def _choose_margin_threshold(
    scores: list[float],
    margins: list[float],
    score_threshold: float,
    max_far: float,
) -> float:
    """Choose the least restrictive margin gate meeting the proxy FAR target."""
    if not scores or len(scores) != len(margins) or not 0.0 <= max_far < 1.0:
        raise ValueError("invalid proxy calibration scores, margins or FAR target")
    candidates = sorted({0.0, *(float(value) for value in margins)})
    for threshold in candidates:
        metrics = _score_metrics(scores, margins, score_threshold, threshold)
        if metrics["false_accept_rate"] <= max_far:
            return threshold
    return math.nextafter(max(margins), math.inf)


def _known_metrics(
    memory: SparseLabelMemory,
    rows: list[tuple[str, str]],
    threshold: float,
    margin_threshold: float = 0.0,
) -> dict:
    predictions = [memory.predict(text) for text, _ in rows]
    accepted = [
        item.candidate is not None
        and item.score >= threshold
        and item.margin >= margin_threshold
        for item in predictions
    ]
    count = len(rows)
    accepted_count = sum(accepted)
    correct = sum(int(predictions[i].candidate == rows[i][1]) for i in range(count))
    accepted_correct = sum(
        int(accepted[i] and predictions[i].candidate == rows[i][1])
        for i in range(count)
    )
    return {
        "count": count,
        "raw_candidate_accuracy": correct / count if count else 0.0,
        "coverage": accepted_count / count if count else 0.0,
        "selective_accuracy": accepted_correct / accepted_count if accepted_count else 0.0,
        "accepted": accepted_count,
    }


def _unknown_metrics(
    memory: SparseLabelMemory,
    rows: list[tuple[str, str]],
    threshold: float,
    margin_threshold: float = 0.0,
) -> dict:
    predictions = [memory.predict(text) for text, _ in rows]
    return _score_metrics(
        [item.score for item in predictions],
        [item.margin for item in predictions],
        threshold,
        margin_threshold,
    )


def _split_proxy_domain_rows(
    rows: list[tuple[str, str]],
    label_to_domain: dict[str, str],
    proxy_domains: tuple[str, ...],
) -> dict[str, dict[str, list[tuple[str, str]]]]:
    """Split proxy-domain training rows per intent into disjoint calibration/eval halves."""
    partitions = {
        domain: {"calibration": [], "validation": []}
        for domain in proxy_domains
    }
    seen_per_label: Counter[tuple[str, str]] = Counter()
    for row in rows:
        text, label = row
        domain = label_to_domain.get(label)
        if domain not in partitions:
            continue
        key = (domain, label)
        bucket = "calibration" if seen_per_label[key] % 2 == 0 else "validation"
        partitions[domain][bucket].append((text, label))
        seen_per_label[key] += 1
    for domain, split in partitions.items():
        if not split["calibration"] or not split["validation"]:
            raise ValueError(f"proxy domain {domain!r} needs both calibration and validation rows")
    return partitions


def _proxy_domain_predictions(
    train: list[tuple[str, str]],
    partitions: dict[str, dict[str, list[tuple[str, str]]]],
    label_to_domain: dict[str, str],
    encode,
) -> dict[str, dict]:
    """Collect leave-one-domain-out score/margin pairs without fitting on that domain."""
    per_domain = {}
    for domain, split in partitions.items():
        fold_train = [
            (encode(text), label)
            for text, label in train
            if label_to_domain[label] != domain
        ]
        fold_model = SparseLabelMemory(min_score=0.0, min_margin=0.0).fit(fold_train)

        def predict(rows):
            return [
                (item.score, item.margin)
                for item in (fold_model.predict(encode(text)) for text, _ in rows)
            ]

        domain_calibration = predict(split["calibration"])
        domain_validation = predict(split["validation"])
        per_domain[domain] = {
            "calibration": domain_calibration,
            "validation": domain_validation,
            "calibration_examples": len(domain_calibration),
            "validation_examples": len(domain_validation),
            "fold_training_examples": len(fold_train),
            "fold_training_labels": len({label for _, label in fold_train}),
        }
    return per_domain


def _analysis_summary(analyzer: EnglishLinguisticTransfer, rows: list[tuple[str, str]]) -> dict:
    tokens = pos = morphology = semantic = arguments = 0
    reasoning_feature_count = reasoning_sentences = role_candidate_count = 0
    upos_counts: Counter[str] = Counter()
    relation_counts: Counter[str] = Counter()
    argument_source_counts: Counter[str] = Counter()
    before_role_counts = analyzer.summary().get("semantic_role_matching_diagnostics", {})
    for text, _ in rows:
        result = analyzer.analyze(text)
        reasoning_features = [
            feature for feature in result.features if feature.startswith("reason_")
        ]
        reasoning_feature_count += len(reasoning_features)
        reasoning_sentences += bool(reasoning_features)
        role_candidate_count += sum(
            feature.startswith("reason_role_") for feature in reasoning_features
        )
        words = [token for token in result.tokens if token.upos != "PUNCT"]
        tokens += len(words)
        pos += sum(token.upos != "X" for token in words)
        morphology += sum(
            token.morphology not in {"unspecified", "ambiguous"} for token in words
        )
        semantic += round(result.semantic_grounding_coverage * len(words))
        arguments += len(result.arguments)
        upos_counts.update(token.upos for token in words)
        relation_counts.update(item.relation for item in result.arguments)
        argument_source_counts.update(item.source for item in result.arguments)
    after_role_counts = analyzer.summary().get("semantic_role_matching_diagnostics", {})
    role_diagnostic_delta = {
        key: after_role_counts.get(key, 0) - before_role_counts.get(key, 0)
        for key in sorted(set(before_role_counts) | set(after_role_counts))
        if after_role_counts.get(key, 0) != before_role_counts.get(key, 0)
    }
    return {
        "sentences": len(rows),
        "tokens": tokens,
        "pos_coverage": pos / tokens if tokens else 0.0,
        "morphology_coverage": morphology / tokens if tokens else 0.0,
        "wordnet_semantic_grounding_coverage": semantic / tokens if tokens else 0.0,
        "argument_hypotheses": arguments,
        "argument_reasoning_feature_count": reasoning_feature_count,
        "argument_reasoning_sentence_coverage": (
            reasoning_sentences / len(rows) if rows else 0.0
        ),
        "semantic_role_reasoning_feature_count": role_candidate_count,
        "semantic_role_matching_diagnostics": role_diagnostic_delta,
        "upos_counts": dict(upos_counts),
        "argument_relation_counts": dict(relation_counts),
        "argument_source_counts": dict(argument_source_counts),
    }



def _morphology_metrics(analyzer: EnglishLinguisticTransfer, test_sentences) -> dict:
    eligible = []
    for sentence in test_sentences:
        for token in sentence.tokens:
            form, lemma = token.form.casefold(), token.lemma.casefold()
            if (
                form.isascii() and form.isalpha()
                and lemma.isascii() and lemma.isalpha()
                and form != lemma
                and lemma not in analyzer.morphology.training_lemmas
            ):
                eligible.append((form, lemma))
    accepted = correct = 0
    for form, expected in eligible:
        prediction = analyzer.morphology.predict(form)
        if prediction is not None:
            accepted += 1
            correct += int(prediction.lemma == expected)
    return {
        "eligible_unseen_lemma_forms": len(eligible),
        "accepted": accepted,
        "correct": correct,
        "coverage": accepted / len(eligible) if eligible else 0.0,
        "selective_accuracy": correct / accepted if accepted else 0.0,
    }


def _linguistic_quality_metrics(analyzer: EnglishLinguisticTransfer, sentences) -> dict:
    """Score UPOS and bounded argument hypotheses against held-out UD annotations."""
    aligned = total_tokens = pos_covered = pos_correct = 0
    gold_arguments: set[tuple[int, int, int, str]] = set()
    predicted_arguments: set[tuple[int, int, int, str]] = set()
    gold_edges_by_distance: Counter[str] = Counter()
    gold_edges_with_unknown_predicate_pos = 0
    gold_edges_with_non_nominal_participant_pos = 0
    inferred_coordination_arguments = 0
    clause_dependency_hypotheses = 0
    clause_dependency_counts: Counter[str] = Counter()
    clause_dependency_sources: Counter[str] = Counter()
    clause_relations = {"ccomp", "xcomp", "csubj", "advcl", "acl", "conj", "parataxis"}

    def distance_bucket(distance: int) -> str:
        if distance <= 2:
            return "adjacent_1_2"
        if distance <= 5:
            return "near_3_5"
        if distance <= 8:
            return "far_6_8"
        return "beyond_8"

    for sentence_index, sentence in enumerate(sentences):
        forms = [token.form for token in sentence.tokens]
        analysis = analyzer.analyze(" ".join(forms))
        if [item.surface.casefold() for item in analysis.tokens] != [
            item.casefold() for item in forms
        ]:
            continue
        aligned += 1
        total_tokens += len(sentence.tokens)
        for gold, predicted in zip(sentence.tokens, analysis.tokens):
            if predicted.upos != "X":
                pos_covered += 1
                pos_correct += int(predicted.upos == gold.upos)
        token_index = {token.token_id: index for index, token in enumerate(sentence.tokens)}
        for child in sentence.tokens:
            relation = child.deprel.split(":", 1)[0]
            if relation not in {"nsubj", "obj", "obl"}:
                continue
            head = token_index.get(child.head)
            child_index = token_index.get(child.token_id)
            if head is None or child_index is None:
                continue
            if sentence.tokens[head].upos != "VERB":
                continue
            gold_arguments.add((sentence_index, head, child_index, relation))
            gold_edges_by_distance[distance_bucket(abs(head - child_index))] += 1
            gold_edges_with_unknown_predicate_pos += int(
                analysis.tokens[head].upos != "VERB"
            )
            gold_edges_with_non_nominal_participant_pos += int(
                analysis.tokens[child_index].upos not in {"NOUN", "PROPN", "PRON"}
            )
        for item in analysis.arguments:
            if item.source == "clause_coordination_inheritance":
                inferred_coordination_arguments += 1
                continue
            base_relation = item.relation.split(":", 1)[0]
            if base_relation in clause_relations:
                clause_dependency_hypotheses += 1
                clause_dependency_counts[item.relation] += 1
                clause_dependency_sources[item.source] += 1
                continue
            predicted_arguments.add((
                sentence_index, item.head_index, item.child_index,
                item.relation.split(":", 1)[0],
            ))

    tp = len(gold_arguments & predicted_arguments)
    fp = len(predicted_arguments - gold_arguments)
    fn = len(gold_arguments - predicted_arguments)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    false_negative_by_distance: Counter[str] = Counter(
        distance_bucket(abs(head - child))
        for _sentence_index, head, child, _relation in gold_arguments - predicted_arguments
    )
    per_relation = {}
    for relation in ("nsubj", "obj", "obl"):
        gold = {item for item in gold_arguments if item[3] == relation}
        predicted = {item for item in predicted_arguments if item[3] == relation}
        rtp = len(gold & predicted)
        rfp = len(predicted - gold)
        rfn = len(gold - predicted)
        rp = rtp / (rtp + rfp) if rtp + rfp else 0.0
        rr = rtp / (rtp + rfn) if rtp + rfn else 0.0
        per_relation[relation] = {
            "gold": len(gold), "predicted": len(predicted),
            "true_positive": rtp, "precision": rp, "recall": rr,
            "f1": 2 * rp * rr / (rp + rr) if rp + rr else 0.0,
        }
    return {
        "sentences": len(sentences),
        "aligned_sentences": aligned,
        "sentence_alignment_coverage": aligned / len(sentences) if sentences else 0.0,
        "tokens": total_tokens,
        "pos_coverage": pos_covered / total_tokens if total_tokens else 0.0,
        "pos_accuracy_on_covered_tokens": pos_correct / pos_covered if pos_covered else 0.0,
        "pos_accuracy_over_all_aligned_tokens": pos_correct / total_tokens if total_tokens else 0.0,
        "argument_relation_metrics": {
            "gold": len(gold_arguments), "predicted": len(predicted_arguments),
            "true_positive": tp, "false_positive": fp, "false_negative": fn,
            "precision": precision, "recall": recall, "f1": f1,
            "per_relation": per_relation,
        },
        "argument_error_diagnostics": {
            "gold_edges_by_distance": dict(sorted(gold_edges_by_distance.items())),
            "false_negative_edges_by_distance": dict(sorted(false_negative_by_distance.items())),
            "gold_edges_with_unrecognized_predicate_POS": gold_edges_with_unknown_predicate_pos,
            "gold_edges_with_non_nominal_participant_POS": gold_edges_with_non_nominal_participant_pos,
            "inferred_coordination_arguments_excluded_from_basic_ud_f1": inferred_coordination_arguments,
            "clause_dependency_hypotheses_excluded_from_argument_f1": clause_dependency_hypotheses,
        },
        "clause_dependency_hypotheses": {
            "count": clause_dependency_hypotheses,
            "by_relation": dict(sorted(clause_dependency_counts.items())),
            "by_source": dict(sorted(clause_dependency_sources.items())),
            "note": "Clause-structure hypotheses are reported separately from nominal argument attachment F1.",
        },
    }


def run(
    dataset_path: Path,
    domains_path: Path,
    ud_train_path: Path,
    ud_test_path: Path,
    wordnet_path: Path,
    target_far: float = 0.05,
) -> dict:
    started = time.perf_counter()
    payload = json.loads(dataset_path.read_text(encoding="utf-8"))
    domains = json.loads(domains_path.read_text(encoding="utf-8"))
    train_all = _rows(payload, "train")
    validation_all = _rows(payload, "val")
    test_all = _rows(payload, "test")
    oos_validation = _rows(payload, "oos_val")
    oos_test = _rows(payload, "oos_test")
    if not all((train_all, validation_all, test_all, oos_validation, oos_test)):
        raise ValueError("CLINC150 splits must all be non-empty")

    label_to_domain = {
        label: domain for domain, labels in domains.items() for label in labels
    }
    if set(HELD_OUT_DOMAINS) - set(domains):
        raise ValueError("configured held-out domains are absent from CLINC150 metadata")

    def held_out(row: tuple[str, str]) -> bool:
        domain = label_to_domain.get(row[1])
        if domain is None:
            raise ValueError(f"intent has no domain mapping: {row[1]}")
        return domain in HELD_OUT_DOMAINS

    train = [row for row in train_all if not held_out(row)]
    seen_validation = [row for row in validation_all if not held_out(row)]
    heldout_validation = [row for row in validation_all if held_out(row)]
    seen_test = [row for row in test_all if not held_out(row)]
    heldout_test = [row for row in test_all if held_out(row)]
    if not all((train, seen_validation, heldout_validation, seen_test, heldout_test)):
        raise ValueError("domain-held-out evaluation splits must all be non-empty")
    proxy_validation_domains = tuple(sorted(set(domains) - set(HELD_OUT_DOMAINS)))
    if not proxy_validation_domains:
        raise ValueError("no non-held-out CLINC150 domains are available for proxy validation")
    proxy_partitions = _split_proxy_domain_rows(
        train, label_to_domain, proxy_validation_domains
    )

    ud_train = read_conllu(ud_train_path)
    ud_test = read_conllu(ud_test_path)
    if not ud_train or not ud_test:
        raise ValueError("pinned UD EWT splits must be non-empty")
    graph = WordNetLexicalGraph.from_gwn_lmf(
        wordnet_path, expected_version=WORDNET_RELEASE
    )
    integrity = graph.integrity_report()
    if integrity["senses_missing_synset"] or integrity["synset_relations_missing_target"]:
        raise ValueError("Open English WordNet graph failed integrity validation")
    analyzer = EnglishLinguisticTransfer(graph=graph).fit(ud_train)

    analysis_cache = {}

    def analysis_for(text: str):
        result = analysis_cache.get(text)
        if result is None:
            result = analyzer.analyze(text)
            if len(analysis_cache) < 50000:
                analysis_cache[text] = result
        return result

    def enrich(text: str, families: frozenset[str] | None = None):
        return analysis_for(text).feature_text(
            set(families) if families is not None else None
        )

    def calibrate_model(memory, encode):
        oos_scores = [
            memory.predict(encode(text)).score for text, _ in oos_validation
        ]
        oos_threshold = _choose_threshold(oos_scores, target_far)
        proxy_domain_predictions = _proxy_domain_predictions(
            train, proxy_partitions, label_to_domain, encode
        )

        # Calibrate to the hardest proxy domain rather than the pooled average.
        proxy_score_thresholds = {
            domain: _choose_threshold(
                [score for score, _ in values["calibration"]], target_far
            )
            for domain, values in proxy_domain_predictions.items()
        }
        proxy_score_threshold = max(proxy_score_thresholds.values())
        score_threshold = max(oos_threshold, proxy_score_threshold)
        proxy_margin_thresholds = {
            domain: _choose_margin_threshold(
                [score for score, _ in values["calibration"]],
                [margin for _, margin in values["calibration"]],
                score_threshold,
                target_far,
            )
            for domain, values in proxy_domain_predictions.items()
        }
        margin_threshold = max(proxy_margin_thresholds.values())

        proxy_validation_by_domain = {
            domain: _score_metrics(
                [score for score, _ in values["validation"]],
                [margin for _, margin in values["validation"]],
                score_threshold,
                margin_threshold,
            )
            for domain, values in proxy_domain_predictions.items()
        }
        proxy_calibration_by_domain = {
            domain: _score_metrics(
                [score for score, _ in values["calibration"]],
                [margin for _, margin in values["calibration"]],
                score_threshold,
                margin_threshold,
            )
            for domain, values in proxy_domain_predictions.items()
        }
        all_proxy_validation = [
            pair for values in proxy_domain_predictions.values()
            for pair in values["validation"]
        ]
        all_proxy_calibration = [
            pair for values in proxy_domain_predictions.values()
            for pair in values["calibration"]
        ]
        proxy_validation_metrics = _score_metrics(
            [score for score, _ in all_proxy_validation],
            [margin for _, margin in all_proxy_validation],
            score_threshold,
            margin_threshold,
        )
        proxy_calibration_metrics = _score_metrics(
            [score for score, _ in all_proxy_calibration],
            [margin for _, margin in all_proxy_calibration],
            score_threshold,
            margin_threshold,
        )
        oos_validation_metrics = _unknown_metrics(
            memory,
            [(encode(text), label) for text, label in oos_validation],
            score_threshold,
            margin_threshold,
        )
        return {
            "score_threshold": score_threshold,
            "oos_score_threshold": oos_threshold,
            "proxy_score_threshold": proxy_score_threshold,
            "proxy_score_threshold_by_domain": proxy_score_thresholds,
            "margin_threshold": margin_threshold,
            "proxy_margin_threshold_by_domain": proxy_margin_thresholds,
            "proxy_calibration": proxy_calibration_metrics,
            "proxy_calibration_by_domain": proxy_calibration_by_domain,
            "proxy_validation": proxy_validation_metrics,
            "proxy_validation_by_domain": proxy_validation_by_domain,
            "proxy_domain_counts": {
                domain: {
                    "calibration_examples": values["calibration_examples"],
                    "validation_examples": values["validation_examples"],
                    "fold_training_examples": values["fold_training_examples"],
                    "fold_training_labels": values["fold_training_labels"],
                }
                for domain, values in proxy_domain_predictions.items()
            },
            "oos_validation": oos_validation_metrics,
        }

    baseline = SparseLabelMemory(min_score=0.0, min_margin=0.0).fit(train)
    baseline_calibration = calibrate_model(baseline, lambda text: text)
    baseline_threshold = baseline_calibration["score_threshold"]
    baseline_margin_threshold = baseline_calibration["margin_threshold"]
    baseline_validation = _known_metrics(
        baseline, seen_validation, baseline_threshold, baseline_margin_threshold
    )
    baseline_results = {
        "seen_domain": _known_metrics(
            baseline, seen_test, baseline_threshold, baseline_margin_threshold
        ),
        "heldout_domain": _unknown_metrics(
            baseline, heldout_test, baseline_threshold, baseline_margin_threshold
        ),
        "oos": _unknown_metrics(
            baseline, oos_test, baseline_threshold, baseline_margin_threshold
        ),
        "threshold_from_oos_and_proxy_validation": baseline_threshold,
        "margin_threshold_from_proxy_validation": baseline_margin_threshold,
        "proxy_domain_validation": baseline_calibration["proxy_validation"],
        "proxy_domain_validation_by_domain": baseline_calibration["proxy_validation_by_domain"],
        "memory_bytes": baseline.serialized_size_bytes,
    }

    models = {}
    thresholds = {}
    margin_thresholds = {}
    validation_metrics = {}
    variant_fit_stats = {}
    variant_proxy_metrics = {}
    variant_proxy_metrics_by_domain = {}
    for variant, families in FEATURE_VARIANTS.items():
        encode = lambda text, families=families: enrich(text, families)
        model = SparseLabelMemory(min_score=0.0, min_margin=0.0).fit(
            (encode(text), label) for text, label in train
        )
        calibration = calibrate_model(model, encode)
        threshold = calibration["score_threshold"]
        margin_threshold = calibration["margin_threshold"]
        metrics = _known_metrics(
            model,
            [(encode(text), label) for text, label in seen_validation],
            threshold,
            margin_threshold,
        )
        models[variant] = model
        thresholds[variant] = threshold
        margin_thresholds[variant] = margin_threshold
        validation_metrics[variant] = metrics
        variant_proxy_metrics[variant] = calibration["proxy_validation"]
        variant_proxy_metrics_by_domain[variant] = calibration["proxy_validation_by_domain"]
        variant_fit_stats[variant] = {
            "threshold_from_oos_and_proxy_validation": threshold,
            "oos_score_threshold": calibration["oos_score_threshold"],
            "proxy_score_threshold": calibration["proxy_score_threshold"],
            "margin_threshold_from_proxy_validation": margin_threshold,
            "oos_validation": calibration["oos_validation"],
            "proxy_calibration": calibration["proxy_calibration"],
            "proxy_calibration_by_domain": calibration["proxy_calibration_by_domain"],
            "proxy_domain_validation": calibration["proxy_validation"],
            "proxy_domain_validation_by_domain": calibration["proxy_validation_by_domain"],
            "proxy_score_threshold_by_domain": calibration["proxy_score_threshold_by_domain"],
            "proxy_margin_threshold_by_domain": calibration["proxy_margin_threshold_by_domain"],
            "proxy_domain_fold_counts": calibration["proxy_domain_counts"],
            "seen_validation": metrics,
            "memory_bytes": model.serialized_size_bytes,
        }

    # Rank by worst-case false acceptance across proxy domains, then average
    # proxy-domain FAR, then seen-domain accuracy. No real held-out domain is used.
    def proxy_selection_key(name):
        domain_metrics = variant_proxy_metrics_by_domain[name]
        rates = [item["false_accept_rate"] for item in domain_metrics.values()]
        return (
            max(rates),
            sum(rates) / len(rates),
            -validation_metrics[name]["raw_candidate_accuracy"],
            -validation_metrics[name]["selective_accuracy"],
            -list(FEATURE_VARIANTS).index(name),
        )

    selected_variant = min(FEATURE_VARIANTS, key=proxy_selection_key)
    selected_families = FEATURE_VARIANTS[selected_variant]
    selected = models[selected_variant]
    selected_threshold = thresholds[selected_variant]
    selected_margin_threshold = margin_thresholds[selected_variant]
    variant_test_results = {}
    for variant, families in FEATURE_VARIANTS.items():
        model = models[variant]
        threshold = thresholds[variant]
        margin_threshold = margin_thresholds[variant]
        encode = lambda text, families=families: enrich(text, families)
        variant_test_results[variant] = {
            "seen_domain": _known_metrics(
                model, [(encode(text), label) for text, label in seen_test],
                threshold, margin_threshold,
            ),
            "heldout_domain": _unknown_metrics(
                model, [(encode(text), label) for text, label in heldout_test],
                threshold, margin_threshold,
            ),
            "oos": _unknown_metrics(
                model, [(encode(text), label) for text, label in oos_test],
                threshold, margin_threshold,
            ),
            "proxy_domain_validation": variant_proxy_metrics[variant],
            "proxy_domain_validation_by_domain": variant_proxy_metrics_by_domain[variant],
        }

    linguistic = selected
    linguistic_threshold = selected_threshold
    linguistic_results = {
        **variant_test_results[selected_variant],
        "selected_variant": selected_variant,
        "threshold_from_oos_and_proxy_validation": selected_threshold,
        "margin_threshold_from_proxy_validation": selected_margin_threshold,
        "memory_bytes": selected.serialized_size_bytes,
    }
    heldout_analysis = _analysis_summary(analyzer, heldout_test)
    morphology = _morphology_metrics(analyzer, ud_test)
    linguistic_quality = _linguistic_quality_metrics(analyzer, ud_test)
    seen_delta = (
        linguistic_results["seen_domain"]["raw_candidate_accuracy"]
        - baseline_results["seen_domain"]["raw_candidate_accuracy"]
    )
    heldout_far_delta = (
        linguistic_results["heldout_domain"]["false_accept_rate"]
        - baseline_results["heldout_domain"]["false_accept_rate"]
    )
    argument_reasoning_results = variant_test_results["argument_reasoning"]
    argument_reasoning_seen_delta = (
        argument_reasoning_results["seen_domain"]["raw_candidate_accuracy"]
        - baseline_results["seen_domain"]["raw_candidate_accuracy"]
    )
    argument_reasoning_heldout_far_delta = (
        argument_reasoning_results["heldout_domain"]["false_accept_rate"]
        - baseline_results["heldout_domain"]["false_accept_rate"]
    )
    argument_reasoning_uplift = (
        argument_reasoning_heldout_far_delta <= -0.01
        or argument_reasoning_seen_delta >= 0.01
    )
    gates = {
        "heldout_pos_coverage": heldout_analysis["pos_coverage"] >= 0.70,
        "argument_reasoning_feature_coverage": (
            heldout_analysis["argument_reasoning_sentence_coverage"] >= 0.50
        ),
        "argument_reasoning_measurable_uplift": argument_reasoning_uplift,
        "proxy_domain_validation_false_accept_target": all(
            item["false_accept_rate"] <= target_far
            for item in linguistic_results["proxy_domain_validation_by_domain"].values()
        ),
        "seen_accuracy_non_regression": seen_delta >= -0.01,
        "heldout_false_accept_target": (
            linguistic_results["heldout_domain"]["false_accept_rate"] <= target_far
        ),
        "oos_false_accept_target": linguistic_results["oos"]["false_accept_rate"] <= target_far,
        "measurable_uplift": (
            heldout_far_delta <= -0.01 or seen_delta >= 0.01
        ),
        "heldout_UPOS_accuracy": (
            linguistic_quality["pos_accuracy_on_covered_tokens"] >= 0.85
            and linguistic_quality["pos_coverage"] >= 0.70
        ),
        "argument_relation_F1": (
            linguistic_quality["argument_relation_metrics"]["f1"] >= 0.70
            and linguistic_quality["sentence_alignment_coverage"] >= 0.70
        ),
    }

    per_domain = {}
    for domain in HELD_OUT_DOMAINS:
        rows = [row for row in heldout_test if label_to_domain[row[1]] == domain]
        per_domain[domain] = {
            "count": len(rows),
            "analysis": _analysis_summary(analyzer, rows),
            "baseline_false_accept_rate": _unknown_metrics(
                baseline, rows, baseline_threshold, baseline_margin_threshold
            )["false_accept_rate"],
            "selected_linguistic_false_accept_rate": _unknown_metrics(
                selected,
                [(enrich(text, selected_families), label) for text, label in rows],
                selected_threshold,
                selected_margin_threshold,
            )["false_accept_rate"],
        }

    return {
        "schema": "WISE.UnfamiliarDomainLinguisticTransfer.v9",
        "sources": {
            "clinc150": {
                "commit": CLINC_COMMIT, "license": "CC BY 3.0",
                "role": "seen-intent training and held-out-domain test",
            },
            "ud_english_web_treebank": {
                "revision": EWT_REVISION, "license": "CC BY-SA 4.0",
                "role": "morphology, UPOS and dependency-pattern learning",
                "train_sentences": len(ud_train), "test_sentences": len(ud_test),
            },
            "open_english_wordnet": {
                "release": WORDNET_RELEASE,
                "license": "CC BY 4.0 plus Princeton WordNet license terms",
                "entries": integrity["entries"], "senses": integrity["senses"],
                "synsets": integrity["synsets"], "relations": integrity["total_relations"],
            },
        },
        "training": {
            "seen_domain_examples": len(train),
            "heldout_domains": list(HELD_OUT_DOMAINS),
            "heldout_domain_labels_in_training": 0,
            "oos_validation_examples": len(oos_validation),
            "linguistic_resources_fit_on": "UD EWT train only",
            "analyzed_unique_texts": len(analysis_cache),
            "feature_families": sorted({
                family for families in FEATURE_VARIANTS.values() for family in families
            }),
            "proxy_domain_validation": {
                "domains": list(proxy_validation_domains),
                "calibration_examples": sum(
                    len(split["calibration"]) for split in proxy_partitions.values()
                ),
                "validation_examples": sum(
                    len(split["validation"]) for split in proxy_partitions.values()
                ),
                "method": (
                    "for every seen training domain, fit a fold model on all other seen training "
                    "domains; split that domain's training rows per intent into disjoint calibration "
                    "and validation halves; calibrate to the hardest proxy-domain distribution"
                ),
            },
            "selection_policy": (
                "calibrate score using OOS validation and leave-one-domain-out proxy calibration; "
                "calibrate minimum top-score margin on proxy calibration; prefer variants meeting "
                "proxy-domain and OOS validation false-accept targets, then maximize seen-domain "
                "validation accuracy; real held-out domains are never used for selection"
            ),
            "selected_variant": selected_variant,
            "variant_fit_stats": variant_fit_stats,
            "baseline_seen_validation": baseline_validation,
            "analyzer": analyzer.summary(),
        },
        "morphology_unseen_lemma_transfer": morphology,
        "heldout_UD_linguistic_quality": linguistic_quality,
        "unfamiliar_domain_analysis": heldout_analysis,
        "per_heldout_domain": per_domain,
        "comparison": {
            "baseline": baseline_results,
            "linguistic_transfer": linguistic_results,
            "variant_test_ablations": variant_test_results,
            "deltas": {
                "seen_accuracy": seen_delta,
                "heldout_false_accept_rate": heldout_far_delta,
                "heldout_false_accept_reduction": -heldout_far_delta,
                "argument_reasoning_seen_accuracy": argument_reasoning_seen_delta,
                "argument_reasoning_heldout_false_accept_rate": (
                    argument_reasoning_heldout_far_delta
                ),
                "argument_reasoning_heldout_false_accept_reduction": (
                    -argument_reasoning_heldout_far_delta
                ),
                "argument_reasoning_uplift_gate": argument_reasoning_uplift,
            },
        },
        "acceptance_criteria": {
            "minimum_heldout_POS_coverage": 0.70,
            "maximum_seen_accuracy_regression": 0.01,
            "maximum_heldout_false_accept_rate": target_far,
            "maximum_OOS_false_accept_rate": target_far,
            "minimum_UPOS_accuracy_on_covered_tokens": 0.85,
            "minimum_argument_relation_F1": 0.70,
            "minimum_argument_reasoning_sentence_coverage": 0.50,
            "minimum_argument_reasoning_uplift": (
                "at least 1 percentage point lower held-out false-accept rate "
                "or 1 percentage point higher seen-domain accuracy than baseline"
            ),
            "minimum_sentence_alignment_coverage": 0.70,
            "required_uplift": (
                "at least 1 percentage point lower held-out false-accept rate "
                "or 1 percentage point higher seen-domain accuracy"
            ),
            "selection_data": (
                "seen-domain validation, dedicated OOS validation, and leave-one-domain-out "
                "proxy validation drawn only from CLINC150 training domains"
            ),
            "proxy_validation_domains": list(proxy_validation_domains),
            "maximum_proxy_domain_false_accept_rate": target_far,
            "proxy_validation_gate_is_per_domain": True,
            "heldout_domain_validation_used": False,
            "heldout_domain_test_used_for_selection": False,
            "gates": gates,
            "adoption_gate_met": all(gates.values()),
        },
        "limitations": [
            "CLINC150 held-out domains measure conservative rejection of unseen intents, not complete understanding of new domains.",
            "Argument structures are bounded subject/object/oblique hypotheses, not full dependency parses.",
            "WordNet senses remain candidates unless context overlap separates them; ambiguity is preserved.",
            "Morphology covers learned suffixal inflection, not complete derivation, suppletion or pronunciation.",
            "Etymology is not inferred from spelling or semantic similarity.",
            "Only aggregate metrics are uploaded; third-party corpus rows and sentences are not redistributed.",
        ],
        "elapsed_seconds": time.perf_counter() - started,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--domains", type=Path, required=True)
    parser.add_argument("--ud-train", type=Path, required=True)
    parser.add_argument("--ud-test", type=Path, required=True)
    parser.add_argument("--wordnet", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target-far", type=float, default=0.05)
    args = parser.parse_args()
    report = run(
        args.dataset, args.domains, args.ud_train, args.ud_test,
        args.wordnet, args.target_far,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "schema": report["schema"],
        "morphology_unseen_lemma_transfer": report["morphology_unseen_lemma_transfer"],
        "unfamiliar_domain_analysis": report["unfamiliar_domain_analysis"],
        "comparison_deltas": report["comparison"]["deltas"],
        "acceptance_criteria": report["acceptance_criteria"],
        "output": str(args.output),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
