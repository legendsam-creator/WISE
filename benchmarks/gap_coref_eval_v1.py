"""Independent GAP pronoun-coreference benchmark for WISE.

The benchmark consumes one GAP split transiently and exports aggregate metrics
only. It evaluates candidate generation/ranking; it never selects an antecedent.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable, Iterable

from wise_n.document_meaning_v1 import (
    CANDIDATE_RANKER_FEATURES, _mention_role_prominence, compose_document,
)
from wise_n.english_meaning_graph_v2 import build_utterance_meaning_v2
from wise_n.linguistic_transfer_v17 import EnglishLinguisticTransfer

SCHEMA = "WISE.GAPCoreferenceEvaluation.v1"
FIELDS = (
    "ID", "Text", "Pronoun", "Pronoun-offset", "A", "A-offset",
    "A-coref", "B", "B-offset", "B-coref", "URL",
)


def _boolean(value: str, field: str, row_number: int) -> bool:
    normalized = value.strip().casefold()
    if normalized == "true":
        return True
    if normalized == "false":
        return False
    raise ValueError(f"row {row_number}: {field} must be TRUE or FALSE")


def _span(text: str, surface: str, offset_value: str,
          field: str, row_number: int) -> tuple[int, int]:
    try:
        start = int(offset_value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"row {row_number}: {field} offset is not an integer") from exc
    end = start + len(surface)
    if start < 0 or end > len(text) or text[start:end] != surface:
        raise ValueError(f"row {row_number}: {field} offset does not align to source text")
    return start, end


def read_gap_tsv(path: Path, split: str) -> tuple[dict, ...]:
    if split not in {"validation", "development", "test"}:
        raise ValueError("GAP split must be validation, development or test")
    records = []
    seen = set()
    with path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError("GAP TSV header does not match the pinned 11-column schema")
        for row_number, row in enumerate(reader, 2):
            if None in row or any(row.get(field) is None for field in FIELDS):
                raise ValueError(f"row {row_number}: malformed or truncated TSV row")
            identifier = row["ID"].strip()
            if not identifier or identifier in seen:
                raise ValueError(f"row {row_number}: missing or duplicate GAP ID")
            seen.add(identifier)
            text = row["Text"]
            pronoun, candidate_a, candidate_b = (
                row["Pronoun"], row["A"], row["B"]
            )
            if not all(value for value in (text, pronoun, candidate_a, candidate_b)):
                raise ValueError(f"row {row_number}: text and mention strings must be non-empty")
            pronoun_span = _span(text, pronoun, row["Pronoun-offset"], "Pronoun", row_number)
            a_span = _span(text, candidate_a, row["A-offset"], "A", row_number)
            b_span = _span(text, candidate_b, row["B-offset"], "B", row_number)
            if max(a_span[0], b_span[0]) < min(a_span[1], b_span[1]):
                raise ValueError(f"row {row_number}: GAP candidate spans overlap")
            records.append({
                "id": identifier,
                "text": text,
                "pronoun": pronoun,
                "pronoun_span": pronoun_span,
                "a_span": a_span,
                "a_coref": _boolean(row["A-coref"], "A-coref", row_number),
                "b_span": b_span,
                "b_coref": _boolean(row["B-coref"], "B-coref", row_number),
            })
    if not records:
        raise ValueError("GAP input contains no examples")
    return tuple(records)


def _overlaps(left: tuple[int, int], right: tuple[int, int]) -> bool:
    return max(left[0], right[0]) < min(left[1], right[1])


def _prf(predicted: set[tuple], gold: set[tuple]) -> dict:
    true_positive = len(predicted & gold)
    precision = true_positive / len(predicted) if predicted else 0.0
    recall = true_positive / len(gold) if gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "predicted_candidate_pairs": len(predicted),
        "gold_candidate_pairs": len(gold),
        "true_positive_candidate_pairs": true_positive,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def _model_candidate_links(text: str, analyzer: EnglishLinguisticTransfer,
                           identifier: str, *, candidate_budget: int = 7,
                           candidate_ranker: dict | bool | None = None) -> dict:
    meaning = build_utterance_meaning_v2(
        text, analyzer, utterance_id=f"gap-{identifier}"
    )
    document = compose_document(
        (meaning,), document_id=f"gap-{identifier}",
        candidate_budget=candidate_budget, candidate_ranker=candidate_ranker,
        offline_diagnostics=candidate_budget > 7,
    )
    mentions = {item.mention_id: item for item in meaning.mentions}
    evidence_by_id = {item.evidence_id: item.value for item in document.evidence}
    output, feature_rows = [], []
    for link in document.discourse_references:
        source = mentions[link.source_mention_id]
        target = mentions[link.target_mention_id]
        output.append((
            source.start, source.end, target.start, target.end, link.rank, link.relation
        ))
        evidence_value = evidence_by_id[link.evidence_ids[0]]
        marker = "rank_features="
        if marker in evidence_value:
            encoded = evidence_value.split(marker, 1)[1].split(";", 1)[0]
            features = {}
            for item in encoded.split(","):
                name, value = item.split(":", 1)
                features[name] = float(value)
            if set(features) != set(CANDIDATE_RANKER_FEATURES):
                raise ValueError("document candidate feature schema mismatch")
            feature_rows.append((
                source.start, source.end, target.start, target.end, features,
            ))
    mention_details = []
    for mention in meaning.mentions:
        role, role_score = _mention_role_prominence(meaning, mention.mention_id)
        mention_details.append({
            "span": (mention.start, mention.end),
            "mention_type": mention.mention_type,
            "role": role,
            "role_score": role_score,
            "grounding_status": mention.grounding_status,
        })
    return {
        "mention_spans": tuple((item.start, item.end) for item in meaning.mentions),
        "mention_details": tuple(mention_details),
        "links": tuple(output),
        "link_features": tuple(feature_rows),
    }


def evaluate(records: Iterable[dict],
             candidate_provider: Callable[[str, str], dict]) -> dict:
    predicted_pairs: set[tuple[str, str]] = set()
    gold_pairs: set[tuple[str, str]] = set()
    ranked_gold_hits: dict[int, set[tuple[str, str]]] = {
        1: set(), 3: set(), 5: set(), 7: set()
    }
    pronoun_source_count = source_with_any_candidate = 0
    source_with_gold_candidate = source_abstained = source_only_wrong = 0
    both_true = neither_true = source_span_missing = 0
    pronoun_forms: dict[str, Counter] = defaultdict(Counter)
    gold_pair_directions: Counter = Counter()
    gold_covered_by_direction: Counter = Counter()
    gold_pair_rank_counts: Counter = Counter()
    candidate_links_by_relation: Counter = Counter()
    candidate_name_mentions_total = 0
    candidate_name_mentions_detected = 0
    gold_candidate_mentions_detected = 0
    gold_candidate_mentions_not_detected = 0
    gold_candidate_mentions_detected_but_unlinked = 0
    row_count = 0

    for record in records:
        row_count += 1
        identifier = str(record["id"])
        model_output = candidate_provider(record["text"], identifier)
        mention_spans = set(tuple(span) for span in model_output["mention_spans"])
        links = tuple(model_output["links"])
        pronoun_span = tuple(record["pronoun_span"])
        source_detected = pronoun_span in mention_spans
        source_links = [
            link for link in links
            if (link[0], link[1]) == pronoun_span
        ]
        candidate_links_by_relation.update(str(link[5]) for link in source_links)
        pronoun_source_count += 1
        pronoun = str(record["pronoun"]).casefold()
        stats = pronoun_forms[pronoun]
        stats["examples"] += 1
        if not source_detected:
            source_span_missing += 1
            stats["source_not_detected"] += 1
        else:
            stats["source_detected"] += 1
        if source_links:
            source_with_any_candidate += 1
        else:
            source_abstained += 1
            stats["abstained"] += 1

        row_gold = set()
        row_predicted = set()
        for label, span, is_gold in (
            ("A", tuple(record["a_span"]), bool(record["a_coref"])),
            ("B", tuple(record["b_span"]), bool(record["b_coref"])),
        ):
            pair = (identifier, label)
            candidate_name_mentions_total += 1
            mention_detected = any(
                _overlaps(span, tuple(mention_span))
                for mention_span in mention_spans
            )
            if mention_detected:
                candidate_name_mentions_detected += 1
            direction = (
                "prior" if span[1] <= pronoun_span[0]
                else "future" if span[0] >= pronoun_span[1]
                else "overlap"
            )
            if is_gold:
                gold_pairs.add(pair)
                row_gold.add(pair)
                gold_pair_directions[direction] += 1
                if mention_detected:
                    gold_candidate_mentions_detected += 1
                else:
                    gold_candidate_mentions_not_detected += 1
            ranks = [
                int(link[4]) for link in source_links
                if _overlaps((int(link[2]), int(link[3])), span)
            ]
            if ranks:
                rank = min(ranks)
                predicted_pairs.add(pair)
                row_predicted.add(pair)
                if is_gold:
                    gold_covered_by_direction[direction] += 1
                    gold_pair_rank_counts[str(rank)] += 1
                for cutoff in ranked_gold_hits:
                    if is_gold and rank <= cutoff:
                        ranked_gold_hits[cutoff].add(pair)
            elif is_gold:
                gold_pair_rank_counts["not_generated"] += 1
                if mention_detected:
                    gold_candidate_mentions_detected_but_unlinked += 1

        if row_gold:
            if row_gold & row_predicted:
                source_with_gold_candidate += 1
                stats["gold_candidate_present"] += 1
            elif source_links:
                source_only_wrong += 1
                stats["only_wrong_candidates"] += 1
        if record["a_coref"] and record["b_coref"]:
            both_true += 1
        if not record["a_coref"] and not record["b_coref"]:
            neither_true += 1

    candidate_ranking = {}
    for cutoff, hits in ranked_gold_hits.items():
        candidate_ranking[f"top_{cutoff}_gold_pair_coverage"] = {
            "covered_gold_pairs": len(hits),
            "gold_pairs": len(gold_pairs),
            "recall": len(hits) / len(gold_pairs) if gold_pairs else 0.0,
        }

    pronoun_breakdown = {}
    for form, stats in sorted(pronoun_forms.items()):
        examples = stats["examples"]
        pronoun_breakdown[form] = {
            "examples": examples,
            "source_detected": stats["source_detected"],
            "source_not_detected": stats["source_not_detected"],
            "gold_candidate_present": stats["gold_candidate_present"],
            "only_wrong_candidates": stats["only_wrong_candidates"],
            "abstained": stats["abstained"],
        }

    return {
        "schema": SCHEMA,
        "examples": row_count,
        "pronoun_sources": pronoun_source_count,
        "candidate_pairs": _prf(predicted_pairs, gold_pairs),
        "candidate_ranking": candidate_ranking,
        "candidate_mention_detection": {
            "candidate_name_mentions": candidate_name_mentions_total,
            "candidate_name_mentions_detected": candidate_name_mentions_detected,
            "candidate_name_mention_coverage": (
                candidate_name_mentions_detected / candidate_name_mentions_total
                if candidate_name_mentions_total else 0.0
            ),
            "gold_candidate_mentions_detected": gold_candidate_mentions_detected,
            "gold_candidate_mentions_not_detected": gold_candidate_mentions_not_detected,
            "gold_candidate_mentions_detected_but_not_linked": (
                gold_candidate_mentions_detected_but_unlinked
            ),
            "gold_candidate_mention_coverage": (
                gold_candidate_mentions_detected / len(gold_pairs) if gold_pairs else 0.0
            ),
        },
        "gold_candidate_direction": {
            direction: {
                "gold_pairs": gold_pair_directions[direction],
                "covered_gold_pairs": gold_covered_by_direction[direction],
                "candidate_coverage": (
                    gold_covered_by_direction[direction] / gold_pair_directions[direction]
                    if gold_pair_directions[direction] else 0.0
                ),
            }
            for direction in ("prior", "future", "overlap")
        },
        "gold_candidate_rank_counts": dict(sorted(gold_pair_rank_counts.items())),
        "candidate_links_by_relation": dict(sorted(candidate_links_by_relation.items())),
        "coverage_and_abstention": {
            "sources_with_any_candidate": source_with_any_candidate,
            "sources_with_a_gold_candidate": source_with_gold_candidate,
            "sources_abstained": source_abstained,
            "sources_with_only_wrong_candidates": source_only_wrong,
            "pronoun_source_span_not_detected": source_span_missing,
            "source_candidate_coverage": (
                source_with_any_candidate / pronoun_source_count
                if pronoun_source_count else 0.0
            ),
            "gold_source_candidate_coverage": (
                source_with_gold_candidate / pronoun_source_count
                if pronoun_source_count else 0.0
            ),
        },
        "annotation_shape": {
            "examples_with_both_candidates_gold": both_true,
            "examples_with_neither_candidate_gold": neither_true,
        },
        "pronoun_form_breakdown": pronoun_breakdown,
        "policy": {
            "candidate_budget": 7,
            "automatic_antecedent_selections": 0,
            "abstention_preserved": True,
            "rank_scores_are_probabilities": False,
            "raw_text_exported": False,
            "source_ids_and_urls_exported": False,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gap-tsv", type=Path, required=True)
    parser.add_argument("--compact-model", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "development", "test"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidate-budget", type=int, default=7)
    parser.add_argument("--candidate-ranker", type=Path)
    args = parser.parse_args()

    if not 1 <= args.candidate_budget <= 512:
        parser.error("--candidate-budget must be between 1 and 512")
    records = read_gap_tsv(args.gap_tsv, args.split)
    payload = json.loads(args.compact_model.read_text(encoding="utf-8"))
    analyzer = EnglishLinguisticTransfer.from_compact_dict(payload)
    ranker = (
        json.loads(args.candidate_ranker.read_text(encoding="utf-8"))
        if args.candidate_ranker else False
    )
    report = evaluate(
        records,
        lambda text, identifier: _model_candidate_links(
            text, analyzer, identifier,
            candidate_budget=args.candidate_budget,
            candidate_ranker=ranker,
        ),
    )
    report["candidate_policy"] = {
        "candidate_budget": args.candidate_budget,
        "candidate_ranker": "compact_supervised_ranker" if isinstance(ranker, dict) else "baseline_heuristic",
        "ranker_training_examples": ranker.get("training_examples", 0) if ranker else 0,
    }
    report["dataset"] = {
        "name": "GAP Coreference Dataset",
        "source_repository": "google-research-datasets/gap-coreference",
        "source_revision": "83135f26025cdd705c04f77e940d0c9201116b80",
        "split": args.split,
        "training_overlap": False,
        "training_source": "UD English Web Treebank train partition only",
        "annotation": "human-labeled pronoun-to-two-name candidate pairs",
        "scope_limit": "targeted gendered-pronoun disambiguation, not full document coreference",
        "repository_license": "Apache-2.0",
        "underlying_text_source": "Wikipedia; source text retains its applicable CC BY-SA terms",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
