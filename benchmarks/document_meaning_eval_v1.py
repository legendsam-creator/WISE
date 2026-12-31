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

SCHEMA = "WISE.DocumentMeaningHeldoutEvaluation.v1"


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
        if item.get("split") != "test":
            raise ValueError(f"line {line_number}: evaluation input must contain test split only")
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
    coref_gold: set[tuple] = set()
    clause_pred: set[tuple] = set()
    clause_gold: set[tuple] = set()
    unseen_clause_pred: set[tuple] = set()
    unseen_clause_gold: set[tuple] = set()
    seen_clause_pred: set[tuple] = set()
    seen_clause_gold: set[tuple] = set()
    speech_correct = speech_total = 0
    ambiguous_pred: set[tuple] = set()
    ambiguous_gold: set[tuple] = set()
    ambiguous_sources: set[tuple] = set()
    pronoun_total = pronoun_covered = 0
    document_count = utterance_count = paragraph_count = 0

    for record in records:
        document_count += 1
        paragraph_count += len(record.get("paragraph_breaks", ())) + 1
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
            paragraph_breaks=tuple(record.get("paragraph_breaks", ())),
        )
        mention_maps = []
        for meaning in meanings:
            mention_maps.append({
                mention.mention_id: (mention.start, mention.end, mention.surface)
                for mention in meaning.mentions
            })
        for link in document.discourse_references:
            source = mention_maps[next(
                i for i, item in enumerate(meanings)
                if item.utterance_id == link.source_utterance_id
            )][link.source_mention_id]
            target = mention_maps[next(
                i for i, item in enumerate(meanings)
                if item.utterance_id == link.target_utterance_id
            )][link.target_mention_id]
            key = (link.source_utterance_id, source[0], source[1],
                   link.target_utterance_id, target[0], target[1])
            coref_pred.add(key)

        for utterance_index, item in enumerate(record["utterances"]):
            uid = meanings[utterance_index].utterance_id
            for gold_link in item.get("gold_coreference", ()):
                src = tuple(gold_link["source"])
                for antecedent in gold_link.get("antecedents", ()):
                    target_index = int(antecedent["utterance_index"])
                    target_span = tuple(antecedent["span"])
                    if not (0 <= target_index < len(meanings)):
                        raise ValueError("gold antecedent utterance index is out of range")
                    coref_gold.add((
                        uid, src[0], src[1], meanings[target_index].utterance_id,
                        target_span[0], target_span[1],
                    ))
                if gold_link.get("antecedents"):
                    pronoun_total += 1
                    if any(
                        edge[0] == uid and edge[1:3] == src
                        for edge in coref_pred
                    ):
                        pronoun_covered += 1
                    if len(gold_link["antecedents"]) > 1:
                        ambiguous_sources.add((uid, src[0], src[1]))
                        for antecedent in gold_link["antecedents"]:
                            target_index = int(antecedent["utterance_index"])
                            target_span = tuple(antecedent["span"])
                            ambiguous_gold.add((
                                uid, src[0], src[1], meanings[target_index].utterance_id,
                                target_span[0], target_span[1],
                            ))
            gold_act = item.get("speech_act")
            if gold_act:
                speech_total += 1
                predicted_act = next(
                    (act.act for act in document.speech_acts if act.utterance_id == uid),
                    "unknown",
                )
                speech_correct += predicted_act == gold_act

            base = sum(len(texts[i]) + 1 for i in range(utterance_index))
            for clause in document.clauses:
                if clause.utterance_id != uid or clause.relation == "root_or_unattached":
                    continue
                local_span = (clause.start - base, clause.end - base)
                key = (uid, local_span[0], local_span[1], clause.relation)
                clause_pred.add(key)
                mention = next((m for m in meanings[utterance_index].mentions
                                if (m.start, m.end) == local_span), None)
                pred = next((p for p in meanings[utterance_index].predicates
                             if mention is not None and p.mention_id == mention.mention_id), None)
                is_unseen = pred is not None and pred.lemma.casefold() not in analyzer.lemma_pos
                (unseen_clause_pred if is_unseen else seen_clause_pred).add(key)

            for gold_clause in item.get("gold_clauses", ()):
                span = tuple(gold_clause["predicate"])
                relation = str(gold_clause["relation"])
                key = (uid, span[0], span[1], relation)
                clause_gold.add(key)
                mention = next((m for m in meanings[utterance_index].mentions
                                if (m.start, m.end) == span), None)
                pred = next((p for p in meanings[utterance_index].predicates
                             if mention is not None and p.mention_id == mention.mention_id), None)
                is_unseen = pred is not None and pred.lemma.casefold() not in analyzer.lemma_pos
                (unseen_clause_gold if is_unseen else seen_clause_gold).add(key)

    ambiguous_pred = {
        edge for edge in coref_pred
        if (edge[0], edge[1], edge[2]) in ambiguous_sources
    }
    ambiguous_tp = len(ambiguous_pred & ambiguous_gold)
    ambiguous_precision = ambiguous_tp / len(ambiguous_pred) if ambiguous_pred else 0.0
    ambiguous_recall = ambiguous_tp / len(ambiguous_gold) if ambiguous_gold else 0.0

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
        "abstention": {
            "gold_anaphors": pronoun_total,
            "anaphors_with_any_candidate": pronoun_covered,
            "abstained_anaphors": pronoun_total - pronoun_covered,
            "candidate_coverage": pronoun_covered / pronoun_total if pronoun_total else 0.0,
            "automatic_selections": 0,
        },
        "speech_act": {
            "labelled_utterances": speech_total,
            "correct": speech_correct,
            "accuracy": speech_correct / speech_total if speech_total else 0.0,
        },
        "data_policy": {
            "test_split_only": True,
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
