"""Document-held-out evaluation of WISE's compositional argument hypotheses.

The analyzer is fitted only on UD English EWT train sentences. Development
sentences are passed to analyze() as surface text; gold heads and relations are
consulted only by the scorer after predictions have been produced. The final
test split is never opened by this benchmark.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

from wise_n.linguistic_analysis_v15 import ConlluSentence, parse_conllu
from wise_n.linguistic_transfer_v17 import EnglishLinguisticTransfer

TARGET_RELATIONS = frozenset({"nsubj", "nsubj:pass", "obj", "obl", "obl:agent"})


def _surface_text(sentence: ConlluSentence) -> str:
    """Reconstruct a token-preserving input string without exposing annotations."""
    parts: list[str] = []
    no_space_before = {".", ",", "!", "?", ";", ":", "%", ")", "]", "}"}
    no_space_after = {"(", "[", "{"}
    for token in sentence.tokens:
        form = token.form
        if not parts:
            parts.append(form)
        elif form in no_space_before:
            parts[-1] += form
        elif parts[-1] in no_space_after:
            parts[-1] += form
        else:
            parts.append(form)
    return " ".join(parts)


def _alignment_failure_kind(gold_forms: list[str], predicted_forms: list[str]) -> str:
    """Classify tokenization disagreement without changing or repairing it."""
    if gold_forms == predicted_forms:
        return "aligned"
    normalize = lambda value: unicodedata.normalize("NFKC", value).replace("’", "'").casefold()
    gold_joined = "".join(normalize(value) for value in gold_forms)
    predicted_joined = "".join(normalize(value) for value in predicted_forms)
    if gold_joined == predicted_joined:
        return "token_boundary_or_segmentation"
    if len(gold_forms) != len(predicted_forms):
        return "token_count_and_surface_difference"
    punctuation_only = all(
        left == right or (not any(ch.isalnum() for ch in left + right))
        for left, right in zip(gold_forms, predicted_forms)
    )
    return "punctuation_boundary_difference" if punctuation_only else "surface_token_difference"


def _token_alignment(gold: ConlluSentence, predicted) -> tuple[dict[int, int], str]:
    """Map only tokens with identical normalized character spans.

    This supports partial scoring across token-boundary differences without
    giving WISE gold token boundaries or guessing how a split token attaches.
    """
    normalize = lambda value: unicodedata.normalize("NFKC", value).replace("’", "'").casefold()
    gold_spans = []
    cursor = 0
    for index, token in enumerate(gold.tokens):
        value = normalize(token.form)
        gold_spans.append((cursor, cursor + len(value), value, index))
        cursor += len(value)
    predicted_spans = []
    cursor = 0
    for index, token in enumerate(predicted.tokens):
        value = normalize(token.surface)
        predicted_spans.append((cursor, cursor + len(value), value, index))
        cursor += len(value)
    gold_text = "".join(item[2] for item in gold_spans)
    predicted_text = "".join(item[2] for item in predicted_spans)
    if gold_text != predicted_text:
        return {}, _alignment_failure_kind(
            [token.form.casefold() for token in gold.tokens],
            [token.surface.casefold() for token in predicted.tokens],
        )
    gold_by_span = {(start, end, value): index for start, end, value, index in gold_spans}
    mapping = {}
    for start, end, value, predicted_index in predicted_spans:
        gold_index = gold_by_span.get((start, end, value))
        if gold_index is not None:
            mapping[predicted_index] = gold_index
    exact = len(mapping) == len(gold.tokens) == len(predicted.tokens)
    return mapping, "aligned" if exact else "token_boundary_or_segmentation"


def _score_sentence(
    gold: ConlluSentence, predicted, predicted_to_gold: dict[int, int] | None = None,
    analyzer: EnglishLinguisticTransfer | None = None,
) -> dict:
    """Score exact dependency arcs after conservative one-to-one token alignment."""
    if predicted_to_gold is None:
        predicted_to_gold = {index: index for index in range(len(predicted.tokens))}
    gold_edges = set()
    gold_oblique_markers = {}
    gold_oblique_predicate_markers = {}
    gold_pp_attachment_by_child = {}
    gold_pp_marker_attachment = defaultdict(Counter)
    children_by_head = defaultdict(list)
    for token in gold.tokens:
        if token.head:
            children_by_head[token.head].append(token)
    for dep_position, token in enumerate(gold.tokens):
        if token.head == 0 or token.upos not in {"NOUN", "PROPN", "PRON"}:
            continue
        head_position = next(
            (i for i, candidate in enumerate(gold.tokens)
             if candidate.token_id == token.head),
            None,
        )
        if head_position is None:
            continue
        case_marker_children = [
            child for child in children_by_head.get(token.token_id, ())
            if child.deprel.split(":", 1)[0] == "case"
        ]
        case_markers = [child.lemma.casefold() for child in case_marker_children]
        if case_markers and token.deprel in {"obl", "obl:agent", "nmod"}:
            marker = "+".join(sorted(case_markers))
            governor_pos = gold.tokens[head_position].upos
            gold_pp_attachment_by_child[dep_position] = {
                "head": head_position,
                "relation": token.deprel,
                "governor_pos": governor_pos,
                "marker": marker,
                "head_lemma": gold.tokens[head_position].lemma.casefold(),
                "head_relation": gold.tokens[head_position].deprel.split(":", 1)[0],
                "case_marker_positions": [
                    position for position, candidate in enumerate(gold.tokens)
                    if candidate.token_id in {
                        marker_child.token_id for marker_child in case_marker_children
                    }
                ],
            }
            gold_pp_marker_attachment[marker][f"{governor_pos}:{token.deprel}"] += 1
        if token.deprel not in TARGET_RELATIONS:
            continue
        if gold.tokens[head_position].upos != "VERB":
            continue
        edge = (head_position, dep_position, token.deprel)
        gold_edges.add(edge)
        if token.deprel in {"obl", "obl:agent"} and case_markers:
            marker = "+".join(sorted(case_markers))
            gold_oblique_markers[edge] = marker
            gold_oblique_predicate_markers[edge] = (
                f"{gold.tokens[head_position].lemma.casefold()}|{marker}"
            )

    predicted_edges = set()
    predicted_oblique_markers = {}
    predicted_oblique_predicate_markers = {}
    for item in predicted.arguments:
        if item.relation not in TARGET_RELATIONS:
            continue
        if item.head_index not in predicted_to_gold or item.child_index not in predicted_to_gold:
            continue
        head_position = predicted_to_gold[item.head_index]
        child_position = predicted_to_gold[item.child_index]
        if gold.tokens[head_position].upos != "VERB":
            continue
        if gold.tokens[child_position].upos not in {"NOUN", "PROPN", "PRON"}:
            continue
        edge = (head_position, child_position, item.relation)
        predicted_edges.add(edge)
        if item.relation in {"obl", "obl:agent"} and item.marker:
            marker = item.marker.casefold()
            predicted_oblique_markers[edge] = marker
            predicted_oblique_predicate_markers[edge] = (
                f"{gold.tokens[head_position].lemma.casefold()}|{marker}"
            )

    pp_attachment_diagnostics = Counter()
    object_nmod_pair_diagnostics = Counter()
    pp_marker_attachment_diagnostics: dict[str, Counter] = defaultdict(Counter)
    if analyzer is not None:
        for details in gold_pp_attachment_by_child.values():
            if details["relation"] != "nmod" or details["head_relation"] != "obj":
                continue
            support = analyzer.nominal_nmod_marker_counts.get(
                (details["head_lemma"], details["marker"]), 0
            )
            bucket = (
                "0" if support == 0 else "1" if support == 1
                else "2-4" if support <= 4 else "5-9" if support <= 9 else "10+"
            )
            object_nmod_pair_diagnostics[f"gold_object_nmod_nominal_pair_support_{bucket}"] += 1
    gold_verb_obliques = {
        child: details for child, details in gold_pp_attachment_by_child.items()
        if details["governor_pos"] == "VERB"
        and details["relation"] in {"obl", "obl:agent"}
    }
    for marker, relation_counts in gold_pp_marker_attachment.items():
        for relation_name, count in relation_counts.items():
            pp_marker_attachment_diagnostics[marker][f"gold_{relation_name}"] += count
    for edge, marker in predicted_oblique_markers.items():
        head, child, _ = edge
        pp_attachment_diagnostics["predicted_oblique"] += 1
        pp_marker_attachment_diagnostics[marker]["predicted_oblique"] += 1
        gold_attachment = gold_pp_attachment_by_child.get(child)
        if gold_attachment is None:
            pp_attachment_diagnostics["predicted_without_gold_case_attachment"] += 1
            pp_marker_attachment_diagnostics[marker]["predicted_without_gold_case_attachment"] += 1
        elif gold_attachment["relation"] == "nmod":
            pp_attachment_diagnostics["predicted_on_gold_nmod"] += 1
            pp_marker_attachment_diagnostics[marker]["predicted_on_gold_nmod"] += 1
            if (
                analyzer is not None
                and gold_attachment["head_relation"] == "obj"
            ):
                support = analyzer.nominal_nmod_marker_counts.get(
                    (gold_attachment["head_lemma"], gold_attachment["marker"]), 0
                )
                bucket = (
                    "0" if support == 0 else "1" if support == 1
                    else "2-4" if support <= 4 else "5-9" if support <= 9 else "10+"
                )
                object_nmod_pair_diagnostics[
                    f"predicted_false_positive_on_object_nmod_nominal_pair_support_{bucket}"
                ] += 1
        elif (
            gold_attachment["governor_pos"] == "VERB"
            and gold_attachment["relation"] in {"obl", "obl:agent"}
        ):
            if gold_attachment["head"] == head:
                pp_attachment_diagnostics["correct_verb_attachment"] += 1
                pp_marker_attachment_diagnostics[marker]["correct_verb_attachment"] += 1
            else:
                pp_attachment_diagnostics["wrong_verb_head"] += 1
                pp_marker_attachment_diagnostics[marker]["wrong_verb_head"] += 1
        else:
            pp_attachment_diagnostics["predicted_on_other_gold_relation"] += 1
            pp_marker_attachment_diagnostics[marker]["predicted_on_other_gold_relation"] += 1
    for child, details in gold_verb_obliques.items():
        if not any(edge[1] == child for edge in predicted_oblique_markers):
            pp_attachment_diagnostics["gold_verb_oblique_missed"] += 1
            marker = details["marker"]
            pp_marker_attachment_diagnostics[marker]["gold_verb_oblique_missed"] += 1
            marker_predicted_indices = [
                predicted_index
                for predicted_index, gold_index in predicted_to_gold.items()
                if gold_index in details["case_marker_positions"]
            ]
            if not marker_predicted_indices:
                pp_attachment_diagnostics["missed_marker_unaligned"] += 1
            elif not any(
                predicted.tokens[index].upos in {"ADP", "PART"}
                for index in marker_predicted_indices
            ):
                pp_attachment_diagnostics["missed_marker_wrong_pos"] += 1
                for index in marker_predicted_indices:
                    pp_attachment_diagnostics[
                        f"missed_marker_wrong_pos_{predicted.tokens[index].upos}"
                    ] += 1
            else:
                same_child_relations = [
                    item.relation for item in predicted.arguments
                    if item.child_index in predicted_to_gold
                    and predicted_to_gold[item.child_index] == child
                ]
                if same_child_relations:
                    pp_attachment_diagnostics["missed_same_child_wrong_relation"] += 1
                elif any(
                    item.relation in {"obl", "obl:agent"}
                    and item.marker
                    and item.marker.casefold() == marker
                    and item.child_index in predicted_to_gold
                    and predicted_to_gold[item.child_index] != child
                    for item in predicted.arguments
                ):
                    pp_attachment_diagnostics["missed_marker_attached_to_other_child"] += 1
                else:
                    pp_attachment_diagnostics["missed_marker_recognized_no_edge"] += 1
                    marker_index = marker_predicted_indices[0]
                    nominal_candidates = []
                    for candidate_index in range(marker_index + 1, len(predicted.tokens)):
                        candidate = predicted.tokens[candidate_index]
                        if candidate.upos in {"PUNCT", "CCONJ", "SCONJ", "ADP", "VERB"}:
                            break
                        if candidate.upos in {"NOUN", "PROPN", "PRON"}:
                            nominal_candidates.append(candidate_index)
                    if not nominal_candidates:
                        pp_attachment_diagnostics["missed_marker_no_nominal_target"] += 1
                        next_pos = (
                            predicted.tokens[marker_index + 1].upos
                            if marker_index + 1 < len(predicted.tokens) else "END"
                        )
                        pp_attachment_diagnostics[
                            f"missed_marker_no_nominal_target_next_pos_{next_pos}"
                        ] += 1
                        # Aggregate only POS tags (never token text) over a
                        # short bounded window. This distinguishes unknown
                        # heads, determiner/adjective sequences and clause
                        # boundaries without exposing corpus sentences.
                        pos_window = ">".join(
                            token.upos
                            for token in predicted.tokens[
                                marker_index + 1:marker_index + 6
                            ]
                        ) or "END"
                        pp_attachment_diagnostics[
                            f"missed_marker_no_nominal_target_pos_window_{pos_window}"
                        ] += 1
                    else:
                        selected_target = nominal_candidates[-1]
                        selected_gold = predicted_to_gold.get(selected_target)
                        if selected_gold == child:
                            pp_attachment_diagnostics["missed_target_selected_but_no_edge"] += 1
                        elif child in {
                            predicted_to_gold[index]
                            for index in nominal_candidates
                            if index in predicted_to_gold
                        }:
                            pp_attachment_diagnostics["missed_gold_child_not_selected_by_target_rule"] += 1
                            pp_attachment_diagnostics[
                                f"missed_gold_child_not_selected_candidate_count_{len(nominal_candidates)}"
                            ] += 1
                        else:
                            pp_attachment_diagnostics["missed_gold_child_not_in_candidate_span"] += 1
                            pp_attachment_diagnostics[
                                f"missed_gold_child_not_in_candidate_span_selected_pos_{predicted.tokens[selected_target].upos}"
                            ] += 1
    for child, details in gold_pp_attachment_by_child.items():
        if details["relation"] == "nmod":
            pp_attachment_diagnostics["gold_nominal_modifier"] += 1
        elif details["governor_pos"] == "VERB" and details["relation"] in {"obl", "obl:agent"}:
            pp_attachment_diagnostics["gold_verb_oblique"] += 1

    true_positive = gold_edges & predicted_edges
    attachment_gold = {(head, child) for head, child, _ in gold_edges}
    attachment_pred = {(head, child) for head, child, _ in predicted_edges}
    attachment_tp = attachment_gold & attachment_pred
    by_relation = {}
    for relation in sorted(TARGET_RELATIONS):
        g = {edge for edge in gold_edges if edge[2] == relation}
        p = {edge for edge in predicted_edges if edge[2] == relation}
        tp = len(g & p)
        by_relation[relation] = {"gold": len(g), "predicted": len(p), "true_positive": tp}
    marker_names = set(gold_oblique_markers.values()) | set(predicted_oblique_markers.values())
    by_oblique_marker = {}
    for marker in sorted(marker_names):
        g = {edge for edge, value in gold_oblique_markers.items() if value == marker}
        p = {edge for edge, value in predicted_oblique_markers.items() if value == marker}
        by_oblique_marker[marker] = {
            "gold": len(g), "predicted": len(p), "true_positive": len(g & p)
        }
    predicate_marker_names = (
        set(gold_oblique_predicate_markers.values())
        | set(predicted_oblique_predicate_markers.values())
    )
    by_oblique_predicate_marker = {}
    for key_name in sorted(predicate_marker_names):
        g = {edge for edge, value in gold_oblique_predicate_markers.items() if value == key_name}
        p = {edge for edge, value in predicted_oblique_predicate_markers.items() if value == key_name}
        by_oblique_predicate_marker[key_name] = {
            "gold": len(g), "predicted": len(p), "true_positive": len(g & p)
        }
    return {
        "gold": gold_edges,
        "predicted": predicted_edges,
        "true_positive": true_positive,
        "attachment_gold": attachment_gold,
        "attachment_predicted": attachment_pred,
        "attachment_true_positive": attachment_tp,
        "by_relation": by_relation,
        "by_oblique_marker": by_oblique_marker,
        "by_oblique_predicate_marker": by_oblique_predicate_marker,
        "pp_attachment_diagnostics": dict(pp_attachment_diagnostics),
        "object_nmod_pair_diagnostics": dict(object_nmod_pair_diagnostics),
        "pp_marker_attachment_diagnostics": {
            marker: dict(values)
            for marker, values in sorted(pp_marker_attachment_diagnostics.items())
        },
    }


def _predicate_marker_support_bucket(support: int, predicate_total: int) -> str:
    """Separate unseen pairs from unseen predicates, without test leakage."""
    if support <= 0:
        return "0_pair_seen_predicate" if predicate_total > 0 else "0_predicate_unseen"
    if support == 1:
        return "1"
    if support <= 4:
        return "2-4"
    if support <= 9:
        return "5-9"
    return "10+"


def _prf(tp: int, predicted: int, gold: int) -> dict:
    precision = tp / predicted if predicted else 0.0
    recall = tp / gold if gold else 0.0
    return {
        "precision": precision, "recall": recall,
        "f1": 2 * precision * recall / (precision + recall)
        if precision + recall else 0.0,
        "true_positive": tp, "predicted": predicted, "gold": gold,
    }


def evaluate(train: tuple[ConlluSentence, ...], dev: tuple[ConlluSentence, ...],
             *, train_sha256: str, dev_sha256: str) -> dict:
    if not train or not dev:
        raise ValueError("UD train and development partitions must both be non-empty")
    fit_started = perf_counter()
    analyzer = EnglishLinguisticTransfer().fit(train)
    fit_seconds = perf_counter() - fit_started
    analysis_seconds = 0.0
    totals = Counter()
    relation_totals: dict[str, Counter] = defaultdict(Counter)
    oblique_marker_totals: dict[str, Counter] = defaultdict(Counter)
    oblique_predicate_marker_totals: dict[str, Counter] = defaultdict(Counter)
    pp_attachment_totals = Counter()
    object_nmod_pair_totals = Counter()
    pp_marker_attachment_totals: dict[str, Counter] = defaultdict(Counter)
    confidence_bins = Counter()
    source_counts = Counter()
    aligned = 0
    character_aligned = 0
    scored_sentences = 0
    mapped_gold_tokens = 0
    mapped_predicted_tokens = 0
    gold_token_total = 0
    predicted_token_total = 0
    token_mismatches = 0
    alignment_kinds = Counter()
    alignment_shapes = Counter()
    for sentence in dev:
        text = _surface_text(sentence)
        analysis_started = perf_counter()
        result = analyzer.analyze(text)
        analysis_seconds += perf_counter() - analysis_started
        gold_forms = [token.form.casefold() for token in sentence.tokens]
        predicted_forms = [token.surface.casefold() for token in result.tokens]
        gold_token_total += len(gold_forms)
        predicted_token_total += len(predicted_forms)
        mapping, kind = _token_alignment(sentence, result)
        if kind != "aligned":
            token_mismatches += 1
            alignment_kinds[kind] += 1
            alignment_shapes[f"{kind}:gold={len(gold_forms)}:predicted={len(predicted_forms)}"] += 1
        else:
            aligned += 1
        if not mapping:
            continue
        character_aligned += 1
        scored_sentences += 1
        mapped_gold_tokens += len(set(mapping.values()))
        mapped_predicted_tokens += len(mapping)
        scored = _score_sentence(sentence, result, mapping, analyzer)
        totals["gold"] += len(scored["gold"])
        totals["predicted"] += len(scored["predicted"])
        totals["tp"] += len(scored["true_positive"])
        totals["attachment_gold"] += len(scored["attachment_gold"])
        totals["attachment_predicted"] += len(scored["attachment_predicted"])
        totals["attachment_tp"] += len(scored["attachment_true_positive"])
        for relation, values in scored["by_relation"].items():
            for key, value in values.items():
                relation_totals[relation][key] += value
        for marker, values in scored["by_oblique_marker"].items():
            for key, value in values.items():
                oblique_marker_totals[marker][key] += value
        for key_name, values in scored["by_oblique_predicate_marker"].items():
            for key, value in values.items():
                oblique_predicate_marker_totals[key_name][key] += value
        pp_attachment_totals.update(scored["pp_attachment_diagnostics"])
        for marker, values in scored["pp_marker_attachment_diagnostics"].items():
            pp_marker_attachment_totals[marker].update(values)
        object_nmod_pair_totals.update(scored["object_nmod_pair_diagnostics"])
        for item in result.arguments:
            if item.relation not in TARGET_RELATIONS:
                continue
            bucket = min(9, int(item.confidence * 10))
            confidence_bins[f"{bucket / 10:.1f}-{(bucket + 1) / 10:.1f}"] += 1
            source_counts[item.source] += 1

    if not scored_sentences:
        raise ValueError("no development sentences could be character-aligned")
    marker_counts: dict[str, Counter] = defaultdict(Counter)
    for (marker, governor_pos), count in analyzer.case_marker_governor_pos_counts.items():
        marker_counts[marker][governor_pos] += count
    marker_prior_diagnostics = {}
    for marker, counts in sorted(marker_counts.items()):
        adjustment, source, observations = analyzer._case_marker_attachment_adjustment(marker)
        total = sum(counts.values())
        marker_prior_diagnostics[marker] = {
            "observations": observations,
            "verb_governor_count": counts.get("VERB", 0),
            "nominal_governor_count": sum(
                count for pos, count in counts.items()
                if pos in {"NOUN", "PROPN", "ADJ", "PRON"}
            ),
            "verb_governor_share": counts.get("VERB", 0) / total if total else 0.0,
            "adjustment": adjustment,
            "source": source,
        }
    context_marker_counts: dict[str, dict[str, Counter]] = defaultdict(
        lambda: defaultdict(Counter)
    )
    for (marker, context, governor_pos), count in (
        analyzer.case_marker_context_governor_pos_counts.items()
    ):
        context_marker_counts[marker][context][governor_pos] += count
    case_marker_context_prior_diagnostics = {}
    for marker, contexts in sorted(context_marker_counts.items()):
        case_marker_context_prior_diagnostics[marker] = {}
        for context, counts in sorted(contexts.items()):
            adjustment, source, observations = (
                analyzer._case_marker_context_attachment_adjustment(marker, context)
            )
            total = sum(counts.values())
            case_marker_context_prior_diagnostics[marker][context] = {
                "observations": observations,
                "verb_governor_count": counts.get("VERB", 0),
                "nominal_governor_count": sum(
                    count for pos, count in counts.items()
                    if pos in {"NOUN", "PROPN", "ADJ", "PRON"}
                ),
                "verb_governor_share": counts.get("VERB", 0) / total if total else 0.0,
                "adjustment": adjustment,
                "source": source,
            }
    predicate_marker_training_support = {}
    predicate_marker_context_training_support = {}
    support_bucket_totals: dict[str, Counter] = defaultdict(Counter)
    for key_name in sorted(oblique_predicate_marker_totals):
        predicate, marker = key_name.split("|", 1)
        support = analyzer.verb_oblique_marker_counts.get((predicate, marker), 0)
        total = analyzer.verb_oblique_marker_totals.get(predicate, 0)
        predicate_marker_training_support[key_name] = {
            "training_pair_support": support,
            "training_predicate_oblique_total": total,
            "training_marker_share": support / total if total else 0.0,
        }
        predicate_marker_context_training_support[key_name] = {
            context: analyzer.verb_oblique_marker_context_counts.get(
                (predicate, marker, context), 0
            )
            for context in ("no_object", "post_object", "pre_object")
        }
        bucket = _predicate_marker_support_bucket(support, total)
        for metric, value in oblique_predicate_marker_totals[key_name].items():
            support_bucket_totals[bucket][metric] += value
    predicate_marker_support_buckets = {}
    for bucket, values in sorted(support_bucket_totals.items()):
        predicate_marker_support_buckets[bucket] = _prf(
            values["true_positive"], values["predicted"], values["gold"]
        )
    return {
        "schema": "WISE.UDCompositionalSyntaxEvaluation.v1",
        "training": {
            "sentences": len(train), "tokens": sum(len(s.tokens) for s in train),
            "sha256": train_sha256,
        },
        "development": {
            "sentences": len(dev), "aligned_sentences": aligned,
            "character_aligned_sentences": character_aligned,
            "scored_sentences": scored_sentences,
            "tokenization_mismatches": token_mismatches,
            "alignment_coverage": aligned / len(dev),
            "exact_token_alignment_coverage": aligned / len(dev),
            "gold_token_alignment_coverage": mapped_gold_tokens / gold_token_total if gold_token_total else 0.0,
            "predicted_token_alignment_coverage": mapped_predicted_tokens / predicted_token_total if predicted_token_total else 0.0,
            "tokens": sum(len(s.tokens) for s in dev),
            "sha256": dev_sha256,
        },
        "alignment_diagnostics": {
            "failure_kinds": dict(sorted(alignment_kinds.items())),
            "character_aligned_sentences": character_aligned,
            "scored_sentences": scored_sentences,
            "gold_token_alignment_coverage": mapped_gold_tokens / gold_token_total if gold_token_total else 0.0,
            "predicted_token_alignment_coverage": mapped_predicted_tokens / predicted_token_total if predicted_token_total else 0.0,
            "most_common_shapes": [
                {"shape": shape, "sentences": count}
                for shape, count in alignment_shapes.most_common(20)
            ],
            "policy": "conservative character-span alignment; only exact one-to-one token spans are mapped, while split or merged tokens remain unscored",
        },
        "performance": {
            "fit_seconds": round(fit_seconds, 6),
            "development_analysis_seconds": round(analysis_seconds, 6),
            "development_sentences_per_second": round(len(dev) / analysis_seconds, 3) if analysis_seconds else None,
        },
        "evaluation_contract": {
            "training_partition": "UD English EWT train only",
            "scored_partition": "UD English EWT development only",
            "final_test_opened": False,
            "gold_dependencies_passed_to_analyzer": False,
            "exact_relation_subtypes_preserved": True,
            "target_relations": sorted(TARGET_RELATIONS),
            "pp_attachment_diagnostic_contract": (
                "case-marked nominal dependents with gold governor relations "
                "obl, obl:agent, or nmod are classified separately; these "
                "gold-derived diagnostics are never passed to the analyzer"
            ),
            "unit": "exact token-indexed head/dependent/relation arc after conservative one-to-one character-span alignment",
            "note": "This measures syntactic argument hypotheses, not semantic roles or unrestricted comprehension.",
        },
        "exact_arc": _prf(totals["tp"], totals["predicted"], totals["gold"]),
        "attachment_only": _prf(
            totals["attachment_tp"], totals["attachment_predicted"],
            totals["attachment_gold"],
        ),
        "by_relation": {
            relation: _prf(values["true_positive"], values["predicted"], values["gold"])
            for relation, values in sorted(relation_totals.items())
        },
        "by_oblique_marker": {
            marker: _prf(values["true_positive"], values["predicted"], values["gold"])
            for marker, values in sorted(oblique_marker_totals.items())
        },
        "by_oblique_predicate_marker": {
            key_name: _prf(values["true_positive"], values["predicted"], values["gold"])
            for key_name, values in sorted(oblique_predicate_marker_totals.items())
        },
        "pp_attachment_diagnostics": dict(sorted(pp_attachment_totals.items())),
        "pp_attachment_decision_diagnostics": dict(sorted(analyzer.pp_attachment_decision_counts.items())),
        "pp_attachment_decisions_by_marker": [
            {"decision": decision, "marker": marker, "count": count}
            for (decision, marker), count
            in analyzer.pp_attachment_decisions_by_marker.most_common(100)
        ],
        "pp_attachment_decisions_by_predicate_marker": [
            {"decision": decision, "predicate": predicate, "marker": marker, "count": count}
            for (decision, predicate, marker), count
            in analyzer.pp_attachment_decisions_by_predicate_marker.most_common(150)
        ],
        "object_nmod_pair_diagnostics": dict(sorted(object_nmod_pair_totals.items())),
        "nominal_nmod_marker_training_support": {
            "unique_pairs": len(analyzer.nominal_nmod_marker_counts),
            "observations": sum(analyzer.nominal_nmod_marker_counts.values()),
            "top_pairs": [
                {"nominal_head_lemma": lemma, "marker": marker, "support": count}
                for (lemma, marker), count in analyzer.nominal_nmod_marker_counts.most_common(30)
            ],
        },
        "object_nmod_marker_training_support": {
            "unique_pairs": len(analyzer.object_nmod_marker_counts),
            "observations": sum(analyzer.object_nmod_marker_counts.values()),
        },
        "pp_marker_attachment_diagnostics": {
            marker: dict(sorted(values.items()))
            for marker, values in sorted(pp_marker_attachment_totals.items())
        },
        "predicate_marker_training_support": predicate_marker_training_support,
        "predicate_marker_context_training_support": predicate_marker_context_training_support,
        "predicate_marker_support_buckets": predicate_marker_support_buckets,
        "case_marker_prior_diagnostics": marker_prior_diagnostics,
        "case_marker_context_prior_diagnostics": case_marker_context_prior_diagnostics,
        "prediction_sources": dict(sorted(source_counts.items())),
        "confidence_prediction_counts": dict(sorted(confidence_bins.items())),
        "promotion": {
            "promoted": False,
            "reason": "measurement-only benchmark; no threshold or production policy selected",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ud-train", required=True, type=Path)
    parser.add_argument("--ud-dev", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    train_bytes = args.ud_train.read_bytes()
    dev_bytes = args.ud_dev.read_bytes()
    report = evaluate(
        parse_conllu(train_bytes.decode("utf-8")),
        parse_conllu(dev_bytes.decode("utf-8")),
        train_sha256=hashlib.sha256(train_bytes).hexdigest(),
        dev_sha256=hashlib.sha256(dev_bytes).hexdigest(),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "training_sentences": report["training"]["sentences"],
        "development_sentences": report["development"]["sentences"],
        "exact_token_alignment_coverage": report["development"]["exact_token_alignment_coverage"],
        "character_aligned_sentences": report["development"]["character_aligned_sentences"],
        "gold_token_alignment_coverage": report["development"]["gold_token_alignment_coverage"],
        "predicted_token_alignment_coverage": report["development"]["predicted_token_alignment_coverage"],
        "exact_arc": report["exact_arc"],
        "attachment_only": report["attachment_only"],
        "by_relation": report["by_relation"],
        "by_oblique_marker": report["by_oblique_marker"],
        "by_oblique_predicate_marker": report["by_oblique_predicate_marker"],
        "pp_attachment_diagnostics": report["pp_attachment_diagnostics"],
        "pp_marker_attachment_diagnostics": report["pp_marker_attachment_diagnostics"],
        "predicate_marker_training_support": report["predicate_marker_training_support"],
        "predicate_marker_context_training_support": report["predicate_marker_context_training_support"],
        "predicate_marker_support_buckets": report["predicate_marker_support_buckets"],
        "case_marker_prior_diagnostics": report["case_marker_prior_diagnostics"],
        "case_marker_context_prior_diagnostics": report["case_marker_context_prior_diagnostics"],
        "performance": report["performance"],
        "final_test_opened": False,
        "output": str(args.output),
    }, sort_keys=True))


if __name__ == "__main__":
    main()
