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
    "semantic_roles": frozenset({"semantic_roles"}),
    "lexical_semantics": frozenset({"lexical_semantics"}),
    "all_linguistic": frozenset({
        "morphology_pos", "argument_structure", "semantic_roles",
        "lexical_semantics",
    }),
}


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


def _known_metrics(memory: SparseLabelMemory, rows: list[tuple[str, str]], threshold: float) -> dict:
    predictions = [memory.predict(text) for text, _ in rows]
    accepted = [
        item.candidate is not None and item.score >= threshold for item in predictions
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


def _unknown_metrics(memory: SparseLabelMemory, rows: list[tuple[str, str]], threshold: float) -> dict:
    predictions = [memory.predict(text) for text, _ in rows]
    accepted_count = sum(
        item.candidate is not None and item.score >= threshold for item in predictions
    )
    count = len(rows)
    return {
        "count": count,
        "accepted": accepted_count,
        "false_accept_rate": accepted_count / count if count else 0.0,
        "rejection_rate": 1.0 - accepted_count / count if count else 0.0,
    }


def _analysis_summary(analyzer: EnglishLinguisticTransfer, rows: list[tuple[str, str]]) -> dict:
    tokens = pos = morphology = semantic = arguments = 0
    upos_counts: Counter[str] = Counter()
    relation_counts: Counter[str] = Counter()
    for text, _ in rows:
        result = analyzer.analyze(text)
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
    return {
        "sentences": len(rows),
        "tokens": tokens,
        "pos_coverage": pos / tokens if tokens else 0.0,
        "morphology_coverage": morphology / tokens if tokens else 0.0,
        "wordnet_semantic_grounding_coverage": semantic / tokens if tokens else 0.0,
        "argument_hypotheses": arguments,
        "upos_counts": dict(upos_counts),
        "argument_relation_counts": dict(relation_counts),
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
    gold_arguments: set[tuple[int, int, str]] = set()
    predicted_arguments: set[tuple[int, int, str]] = set()
    for sentence in sentences:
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
            gold_arguments.add((head, child_index, relation))
        for item in analysis.arguments:
            predicted_arguments.add((
                item.head_index, item.child_index, item.relation.split(":", 1)[0]
            ))

    tp = len(gold_arguments & predicted_arguments)
    fp = len(predicted_arguments - gold_arguments)
    fn = len(gold_arguments - predicted_arguments)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    per_relation = {}
    for relation in ("nsubj", "obj", "obl"):
        gold = {item for item in gold_arguments if item[2] == relation}
        predicted = {item for item in predicted_arguments if item[2] == relation}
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

    baseline = SparseLabelMemory(min_score=0.0, min_margin=0.0).fit(train)
    baseline_threshold = _choose_threshold(
        [baseline.predict(text).score for text, _ in oos_validation], target_far
    )
    baseline_validation = _known_metrics(baseline, seen_validation, baseline_threshold)
    baseline_results = {
        "seen_domain": _known_metrics(baseline, seen_test, baseline_threshold),
        "heldout_domain": _unknown_metrics(baseline, heldout_test, baseline_threshold),
        "oos": _unknown_metrics(baseline, oos_test, baseline_threshold),
        "threshold_from_oos_validation": baseline_threshold,
        "memory_bytes": baseline.serialized_size_bytes,
    }

    models = {}
    thresholds = {}
    validation_metrics = {}
    variant_fit_stats = {}
    for variant, families in FEATURE_VARIANTS.items():
        model = SparseLabelMemory(min_score=0.0, min_margin=0.0)
        model.fit((enrich(text, families), label) for text, label in train)
        threshold = _choose_threshold(
            [model.predict(enrich(text, families)).score for text, _ in oos_validation],
            target_far,
        )
        metrics = _known_metrics(
            model,
            [(enrich(text, families), label) for text, label in seen_validation],
            threshold,
        )
        models[variant] = model
        thresholds[variant] = threshold
        validation_metrics[variant] = metrics
        variant_fit_stats[variant] = {
            "threshold_from_oos_validation": threshold,
            "oos_validation_false_accept_rate": _unknown_metrics(
                model,
                [(enrich(text, families), label) for text, label in oos_validation],
                threshold,
            )["false_accept_rate"],
            "seen_validation": metrics,
            "memory_bytes": model.serialized_size_bytes,
        }

    # Variant selection uses seen-domain and dedicated OOS validation only.
    # Held-out-domain validation/test examples never select features or thresholds.
    selected_variant = max(
        FEATURE_VARIANTS,
        key=lambda name: (
            validation_metrics[name]["raw_candidate_accuracy"],
            validation_metrics[name]["selective_accuracy"],
            validation_metrics[name]["coverage"],
            -list(FEATURE_VARIANTS).index(name),
        ),
    )
    selected_families = FEATURE_VARIANTS[selected_variant]
    selected = models[selected_variant]
    selected_threshold = thresholds[selected_variant]
    variant_test_results = {}
    for variant, families in FEATURE_VARIANTS.items():
        model = models[variant]
        threshold = thresholds[variant]
        variant_test_results[variant] = {
            "seen_domain": _known_metrics(
                model, [(enrich(text, families), label) for text, label in seen_test],
                threshold,
            ),
            "heldout_domain": _unknown_metrics(
                model, [(enrich(text, families), label) for text, label in heldout_test],
                threshold,
            ),
            "oos": _unknown_metrics(
                model, [(enrich(text, families), label) for text, label in oos_test],
                threshold,
            ),
        }

    linguistic = selected
    linguistic_threshold = selected_threshold
    linguistic_results = {
        **variant_test_results[selected_variant],
        "selected_variant": selected_variant,
        "threshold_from_oos_validation": selected_threshold,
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
    gates = {
        "heldout_pos_coverage": heldout_analysis["pos_coverage"] >= 0.70,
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
            linguistic_quality["argument_relation_metrics"]["f1"] >= 0.50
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
                baseline, rows, baseline_threshold
            )["false_accept_rate"],
            "selected_linguistic_false_accept_rate": _unknown_metrics(
                selected,
                [(enrich(text, selected_families), label) for text, label in rows],
                selected_threshold,
            )["false_accept_rate"],
        }

    return {
        "schema": "WISE.UnfamiliarDomainLinguisticTransfer.v2",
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
            "selection_policy": (
                "choose the feature family with highest seen-domain validation raw accuracy; "
                "each variant threshold is calibrated on dedicated oos_val; "
                "held-out-domain validation and test rows are not used for selection"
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
            },
        },
        "acceptance_criteria": {
            "minimum_heldout_POS_coverage": 0.70,
            "maximum_seen_accuracy_regression": 0.01,
            "maximum_heldout_false_accept_rate": target_far,
            "maximum_OOS_false_accept_rate": target_far,
            "minimum_UPOS_accuracy_on_covered_tokens": 0.85,
            "minimum_argument_relation_F1": 0.50,
            "minimum_sentence_alignment_coverage": 0.70,
            "required_uplift": (
                "at least 1 percentage point lower held-out false-accept rate "
                "or 1 percentage point higher seen-domain accuracy"
            ),
            "selection_data": "seen-domain validation plus dedicated OOS validation only",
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
