"""Held-out document meaning evaluation for externally human-annotated JSONL.

The input is test-only: one record per document, with source/annotator metadata
and token-independent character spans. Reports contain aggregate metrics only.
No source sentences or document identifiers are exported.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Iterable

from wise_n.document_meaning_v1 import compose_document
from wise_n.english_meaning_graph_v2 import build_utterance_meaning_v2
from wise_n.linguistic_transfer_v17 import EnglishLinguisticTransfer

SCHEMA = "WISE.DocumentMeaningHeldoutEvaluation.v2"
PRONOUNS = {"he", "him", "his", "she", "her", "hers", "it", "its", "they", "them", "their", "theirs", "this", "that", "these", "those", "who", "whom", "which"}


def _prf(predicted: set, gold: set) -> dict:
    true_positive = len(predicted & gold)
    precision = true_positive / len(predicted) if predicted else 0.0
    recall = true_positive / len(gold) if gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"predicted": len(predicted), "gold": len(gold),
            "true_positive": true_positive, "precision": precision,
            "recall": recall, "f1": f1}


def _read_test_jsonl(path: Path) -> tuple[dict, ...]:
    records = []
    seen = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        item = json.loads(line)
        if not isinstance(item, dict):
            raise ValueError(f"line {line_number}: each record must be an object")
        document_id = str(item.get("document_id", "")).strip()
        if not document_id or document_id in seen:
            raise ValueError(f"line {line_number}: missing or duplicate document_id")
        seen.add(document_id)
        if item.get("split") not in {"dev", "test"}:
            raise ValueError(f"line {line_number}: evaluation input must contain one held-out GUM split only")
        if not str(item.get("source", "")).strip() or not str(item.get("annotator_id", "")).strip():
            raise ValueError(f"line {line_number}: source and annotator_id are required")
        if not isinstance(item.get("utterances"), list) or not item["utterances"]:
            raise ValueError(f"line {line_number}: utterances must be a non-empty list")
        records.append(item)
    if not records:
        raise ValueError("held-out input contains no documents")
    return tuple(records)


def evaluate(records: Iterable[dict], analyzer: EnglishLinguisticTransfer) -> dict:
    coref_pred: set[tuple] = set()
    ranked_coref_pred: dict[int, set[tuple]] = {1: set(), 3: set(), 5: set(), 7: set()}
    coref_gold: set[tuple] = set()
    pronominal_gold: set[tuple] = set()
    clause_pred: set[tuple] = set()
    clause_gold: set[tuple] = set()
    unseen_clause_pred: set[tuple] = set()
    unseen_clause_gold: set[tuple] = set()
    seen_clause_pred: set[tuple] = set()
    seen_clause_gold: set[tuple] = set()
    speech_correct = speech_total = 0
    ambiguous_gold: set[tuple] = set()
    ambiguous_sources: set[tuple] = set()
    gold_sources: set[tuple] = set()
    pronominal_sources: set[tuple] = set()
    bridge_edge_count = split_edge_count = 0
    cataphoric_pronoun_count = unresolved_pronoun_count = 0
    cataphora_candidate_link_count = 0
    utterance_index_by_id: dict[str, int] = {}
    paragraph_index_by_id: dict[str, int] = {}
    document_count = utterance_count = paragraph_count = 0

    for record in records:
        document_count += 1
        paragraph_breaks = tuple(record.get("paragraph_breaks", ()))
        paragraph_count += len(paragraph_breaks) + 1
        texts = [str(item["text"]) for item in record["utterances"]]
        meanings = [
            build_utterance_meaning_v2(
                text, analyzer,
                utterance_id=f"heldout-{document_count}-{index}",
            )
            for index, text in enumerate(texts)
        ]
        utterance_count += len(meanings)
        document = compose_document(
            meanings, document_id="heldout",
            paragraph_breaks=paragraph_breaks,
        )
        utterance_index = {
            meaning.utterance_id: index for index, meaning in enumerate(meanings)
        }
        utterance_index_by_id.update(utterance_index)
        paragraph_index = []
        current_paragraph = 0
        break_set = set(paragraph_breaks)
        for index in range(len(meanings)):
            if index in break_set:
                current_paragraph += 1
            paragraph_index.append(current_paragraph)
            paragraph_index_by_id[meanings[index].utterance_id] = current_paragraph

        for link in document.discourse_references:
            if link.relation == "cataphora_candidate":
                # GUM's current antecedent score is prior-mention-only; keep
                # future-reference hypotheses out of that metric.
                cataphora_candidate_link_count += 1
                continue
            source_index = utterance_index[link.source_utterance_id]
            target_index = utterance_index[link.target_utterance_id]
            source = next(
                item for item in meanings[source_index].mentions
                if item.mention_id == link.source_mention_id
            )
            target = next(
                item for item in meanings[target_index].mentions
                if item.mention_id == link.target_mention_id
            )
            edge = (
                link.source_utterance_id, source.start, source.end,
                link.target_utterance_id, target.start, target.end,
            )
            coref_pred.add(edge)
            for cutoff in ranked_coref_pred:
                if link.rank <= cutoff:
                    ranked_coref_pred[cutoff].add(edge)

        for index, item in enumerate(record["utterances"]):
            uid = meanings[index].utterance_id
            for gold_link in item.get("gold_coreference", ()):
                src = tuple(gold_link["source"])
                source_key = (uid, src[0], src[1])
                gold_sources.add(source_key)
                source_text = texts[index][src[0]:src[1]].strip().casefold()
                if source_text in PRONOUNS:
                    pronominal_sources.add(source_key)
                targets_for_source = set()
                for antecedent in gold_link.get("antecedents", ()):
                    target_index = int(antecedent["utterance_index"])
                    target_span = tuple(antecedent["span"])
                    if not (0 <= target_index < len(meanings)):
                        raise ValueError("gold antecedent utterance index is out of range")
                    edge = (
                        uid, src[0], src[1], meanings[target_index].utterance_id,
                        target_span[0], target_span[1],
                    )
                    coref_gold.add(edge)
                    targets_for_source.add(edge)
                    if source_text in PRONOUNS:
                        pronominal_gold.add(edge)
                if targets_for_source and len(targets_for_source) > 1:
                    ambiguous_sources.add(source_key)
                    ambiguous_gold.update(targets_for_source)

            gold_act = item.get("speech_act")
            if gold_act:
                speech_total += 1
                predicted_act = next(
                    (act.act for act in document.speech_acts if act.utterance_id == uid),
                    "unknown",
                )
                speech_correct += predicted_act == gold_act

            base = sum(len(texts[i]) + 1 for i in range(index))
            for clause in document.clauses:
                if clause.utterance_id != uid or clause.relation == "root_or_unattached":
                    continue
                local_span = (clause.start - base, clause.end - base)
                key = (uid, local_span[0], local_span[1], clause.relation)
                clause_pred.add(key)
                mention = next((m for m in meanings[index].mentions
                                if (m.start, m.end) == local_span), None)
                pred = next((p for p in meanings[index].predicates
                             if mention is not None and p.mention_id == mention.mention_id), None)
                is_unseen = pred is not None and pred.lemma.casefold() not in analyzer.lemma_pos
                (unseen_clause_pred if is_unseen else seen_clause_pred).add(key)

            for gold_clause in item.get("gold_clauses", ()):
                span = tuple(gold_clause["predicate"])
                relation = str(gold_clause["relation"])
                key = (uid, span[0], span[1], relation)
                clause_gold.add(key)
                mention = next((m for m in meanings[index].mentions
                                if (m.start, m.end) == span), None)
                pred = next((p for p in meanings[index].predicates
                             if mention is not None and p.mention_id == mention.mention_id), None)
                is_unseen = pred is not None and pred.lemma.casefold() not in analyzer.lemma_pos
                (unseen_clause_gold if is_unseen else seen_clause_gold).add(key)

        bridge_edge_count += int(record.get("gold_bridging_edges", 0))
        split_edge_count += int(record.get("gold_split_edges", 0))
        cataphoric_pronoun_count += int(record.get("gold_cataphoric_pronouns", 0))
        unresolved_pronoun_count += int(record.get("gold_unresolved_pronouns", 0))

    predicted_sources = {(edge[0], edge[1], edge[2]) for edge in coref_pred}
    pronominal_covered = predicted_sources & pronominal_sources
    gold_antecedent_covered = {(edge[0], edge[1], edge[2]) for edge in (coref_pred & coref_gold)} & pronominal_sources

    candidate_ranking = {}
    for cutoff, edges in ranked_coref_pred.items():
        covered_at_cutoff = {(edge[0], edge[1], edge[2]) for edge in edges} & pronominal_sources
        correct_at_cutoff = {(edge[0], edge[1], edge[2]) for edge in (edges & coref_gold)} & pronominal_sources
        candidate_ranking["top_" + str(cutoff)] = {
            **_prf(edges, coref_gold),
            "source_candidate_coverage": len(covered_at_cutoff) / len(pronominal_sources) if pronominal_sources else 0.0,
            "source_gold_antecedent_coverage": len(correct_at_cutoff) / len(pronominal_sources) if pronominal_sources else 0.0,
        }

    ambiguous_pred = {
        edge for edge in coref_pred
        if (edge[0], edge[1], edge[2]) in ambiguous_sources
    }
    ambiguous_tp = len(ambiguous_pred & ambiguous_gold)
    ambiguous_precision = ambiguous_tp / len(ambiguous_pred) if ambiguous_pred else 0.0
    ambiguous_recall = ambiguous_tp / len(ambiguous_gold) if ambiguous_gold else 0.0

    def edge_direction(edge: tuple) -> str:
        source_index = utterance_index_by_id[edge[0]]
        target_index = utterance_index_by_id[edge[3]]
        if target_index < source_index:
            return "prior_sentence"
        if target_index > source_index:
            return "future_sentence"
        return "same_sentence"

    def direction_counts(edges: set[tuple]) -> dict:
        return {
            direction: sum(edge_direction(edge) == direction for edge in edges)
            for direction in ("prior_sentence", "same_sentence", "future_sentence")
        }

    def cross_paragraph(edges: set[tuple]) -> set[tuple]:
        return {
            edge for edge in edges
            if paragraph_index_by_id[edge[0]] != paragraph_index_by_id[edge[3]]
        }

    # Direction and paragraph breakdowns are aggregated over all documents;
    # utterance IDs are unique within each evaluation call.
    direction_tp = {
        direction: len({
            edge for edge in (coref_pred & coref_gold)
            if edge_direction(edge) == direction
        })
        for direction in ("prior_sentence", "same_sentence", "future_sentence")
    }
    direction_gold = direction_counts(coref_gold)
    direction_pred = direction_counts(coref_pred)
    cross_gold = cross_paragraph(coref_gold)
    cross_pred = cross_paragraph(coref_pred)
    cross_tp = cross_gold & cross_pred

    generalisation = {
        "clause_attachment": _prf(clause_pred, clause_gold),
        "seen_predicate_clause_attachment": _prf(seen_clause_pred, seen_clause_gold),
        "unseen_predicate_clause_attachment": _prf(unseen_clause_pred, unseen_clause_gold),
    } if clause_gold else {
        "clause_attachment": None,
        "seen_predicate_clause_attachment": None,
        "unseen_predicate_clause_attachment": None,
        "reason": "no human clause gold labels supplied for this corpus",
    }
    return {
        "schema": SCHEMA,
        "documents": document_count,
        "utterances": utterance_count,
        "paragraphs": paragraph_count,
        "generalisation": generalisation,
        "ambiguity": {
            "multi_antecedent_gold_edges": len(ambiguous_gold),
            "candidate_edges": len(ambiguous_pred),
            "true_positive": ambiguous_tp,
            "candidate_precision": ambiguous_precision,
            "candidate_recall": ambiguous_recall,
            "candidate_f1": (
                2 * ambiguous_precision * ambiguous_recall /
                (ambiguous_precision + ambiguous_recall)
                if ambiguous_precision + ambiguous_recall else 0.0
            ),
        },
        "coreference": _prf(coref_pred, coref_gold),
        "candidate_ranking": candidate_ranking,
        "pronominal_coreference": _prf(
            {edge for edge in coref_pred if edge[0:3] in pronominal_sources},
            pronominal_gold,
        ),
        "coreference_error_categories": {
            "gold_source_mentions": len(gold_sources),
            "predicted_source_mentions": len(predicted_sources),
            "gold_pronominal_source_mentions": len(pronominal_sources),
            "pronominal_sources_with_candidates": len(pronominal_covered),
            "non_pronominal_gold_edges": len(coref_gold - pronominal_gold),
            "gold_edges_by_target_position": direction_gold,
            "candidate_edges_by_target_position": direction_pred,
            "true_positive_edges_by_target_position": direction_tp,
            "gold_cross_paragraph_edges": len(cross_gold),
            "candidate_cross_paragraph_edges": len(cross_pred),
            "true_positive_cross_paragraph_edges": len(cross_tp),
            "false_positive_edges": len(coref_pred - coref_gold),
            "false_negative_edges": len(coref_gold - coref_pred),
            "bridge_edges_excluded_from_coreference": bridge_edge_count,
            "split_edges_excluded_from_coreference": split_edge_count,
            "cataphoric_pronouns_outside_prior_antecedent_scope": cataphoric_pronoun_count,
            "cataphora_candidate_links_excluded_from_prior_coreference_scoring": (
                cataphora_candidate_link_count
            ),
            "pronouns_without_same_entity_mentions": unresolved_pronoun_count,
        },
        "abstention": {
            "gold_anaphoric_pronominal_sources": len(pronominal_sources),
            "pronominal_sources_with_any_candidate": len(pronominal_covered),
            "pronominal_sources_with_a_gold_antecedent_candidate": len(gold_antecedent_covered),
            "abstained_pronominal_sources": len(pronominal_sources - pronominal_covered),
            "candidate_generation_coverage": (
                len(pronominal_covered) / len(pronominal_sources)
                if pronominal_sources else 0.0
            ),
            "gold_antecedent_candidate_coverage": (
                len(gold_antecedent_covered) / len(pronominal_sources)
                if pronominal_sources else 0.0
            ),
            "candidates_only_wrong_for_source_count": len(
                pronominal_covered - gold_antecedent_covered
            ),
            "automatic_selections": 0,
        },
        "speech_act": {
            "labelled_utterances": speech_total,
            "correct": speech_correct,
            "accuracy": speech_correct / speech_total if speech_total else 0.0,
        },
        "data_policy": {
            "heldout_split_only": True,
            "raw_text_exported": False,
            "document_ids_exported": False,
            "candidate_links_auto_selected": False,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--compact-model", type=Path, required=True)
    parser.add_argument("--heldout-jsonl", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = json.loads(args.compact_model.read_text(encoding="utf-8"))
    analyzer = EnglishLinguisticTransfer.from_compact_dict(payload)
    report = evaluate(_read_test_jsonl(args.heldout_jsonl), analyzer)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                           encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
