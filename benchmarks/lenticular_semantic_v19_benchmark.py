"""Document-separated participant-frame evaluation for WISE's Lenticular Engine.

SciER relation labels identify relation participants, not gold syntactic
attachment views. This benchmark therefore reports participant-pair grounding,
view multiplicity, and cross-document structural-signature recurrence. It does
not compute parse-view accuracy or promote rules from SciER.
"""
from __future__ import annotations

import argparse
import json
import resource
import time
from collections import defaultdict
from pathlib import Path

from wise_n.linguistic_analysis_v15 import read_conllu
from wise_n.linguistic_connection_v18 import (
    DocumentAwareEntityTypeLearner,
    MultiSourceMentionGrounder,
    load_scier_jsonl,
    prepare_records,
    split_document_summary,
)
from wise_n.linguistic_transfer_v17 import EnglishLinguisticTransfer
from wise_n.lenticular_semantic_v19 import build_lenticular_cases

SCIER_COMMIT = "db347813de379eb200e0813bbfee350d67e7c701"
EWT_COMMIT = "491be069d36e378f67c29f183699eea88308ea42"


def _build_split(records, analyzer, grounder, *, exclude_current_document):
    prepared = prepare_records(
        records,
        analyzer,
        grounder,
        exclude_current_document=exclude_current_document,
    )
    cases = []
    lookup = defaultdict(list)
    gold_pairs = []
    for sentence in prepared:
        sentence_cases = build_lenticular_cases((sentence,))
        for case in sentence_cases:
            left_key, right_key = case.participants[0].participant_id, case.participants[1].participant_id
            prefix = (sentence.record.document_id, sentence.record.sentence_id)
            lookup[prefix + (left_key, right_key)].append(case)
            cases.append(case)
        for left, relation, right, evidence_id in sentence.relation_indices:
            left_key = sentence.mentions[left].profile.concept_id
            right_key = sentence.mentions[right].profile.concept_id
            gold_pairs.append((
                sentence.record.document_id,
                sentence.record.sentence_id,
                left_key,
                right_key,
                relation.casefold().replace(" ", "-"),
                evidence_id,
                sentence,
            ))
    return {
        "prepared": prepared,
        "cases": tuple(cases),
        "lookup": {key: tuple(value) for key, value in lookup.items()},
        "gold_pairs": tuple(gold_pairs),
    }


def _split_metrics(split, learned_signatures, *, name):
    cases = split["cases"]
    pair_cases = tuple(split["lookup"].values())
    pair_view_counts = [
        sum(len(case.views) for case in cases_for_pair)
        for cases_for_pair in pair_cases
    ]
    pairs_with_views = sum(
        any(case.views for case in cases_for_pair)
        for cases_for_pair in pair_cases
    )
    # A pair is multi-view only when one predicate frame has alternatives;
    # separate predicates are potentially coexisting facts, not ambiguity.
    multi_view_pairs = sum(
        any(len(case.views) > 1 for case in cases_for_pair)
        for cases_for_pair in pair_cases
    )
    gold_with_view = 0
    gold_with_multiple_views = 0
    gold_with_supported_signature = 0
    per_relation = defaultdict(lambda: {
        "gold_relation_pairs": 0,
        "pairs_with_any_view": 0,
        "pairs_with_multiple_views": 0,
        "pairs_with_training_supported_signature": 0,
    })
    for document_id, sentence_id, left_id, right_id, relation, _evidence_id, _sentence in split["gold_pairs"]:
        pair_cases_for_gold = split["lookup"].get(
            (document_id, sentence_id, left_id, right_id), ()
        )
        if not pair_cases_for_gold:
            continue
        views = tuple(
            view for case in pair_cases_for_gold for view in case.views
        )
        per_relation[relation]["gold_relation_pairs"] += 1
        has_view = bool(views)
        has_multiple = any(len(case.views) > 1 for case in pair_cases_for_gold)
        supported = any(
            view.signature_key in learned_signatures.get(relation, set())
            for view in views
        )
        gold_with_view += int(has_view)
        gold_with_multiple_views += int(has_multiple)
        gold_with_supported_signature += int(supported)
        per_relation[relation]["pairs_with_any_view"] += int(has_view)
        per_relation[relation]["pairs_with_multiple_views"] += int(has_multiple)
        per_relation[relation]["pairs_with_training_supported_signature"] += int(supported)

    gold_count = len(split["gold_pairs"])
    for metrics in per_relation.values():
        total = metrics["gold_relation_pairs"]
        metrics["any_view_coverage"] = metrics["pairs_with_any_view"] / total if total else 0.0
        metrics["multiple_view_rate"] = metrics["pairs_with_multiple_views"] / total if total else 0.0
        metrics["training_supported_signature_coverage"] = (
            metrics["pairs_with_training_supported_signature"] / total if total else 0.0
        )
    return {
        "split": name,
        "directed_participant_pairs": len(pair_cases),
        "pairs_with_any_view": pairs_with_views,
        "pairs_with_any_view_coverage": pairs_with_views / len(pair_cases) if pair_cases else 0.0,
        "pairs_with_multiple_views": multi_view_pairs,
        "multiple_view_rate": multi_view_pairs / len(pair_cases) if pair_cases else 0.0,
        "total_candidate_views": sum(pair_view_counts),
        "maximum_views_for_one_predicate_frame": max(
            (len(case.views) for case in cases), default=0
        ),
        "gold_relation_pairs": gold_count,
        "gold_pairs_with_any_view": gold_with_view,
        "gold_pair_view_coverage": gold_with_view / gold_count if gold_count else 0.0,
        "gold_pairs_with_multiple_views": gold_with_multiple_views,
        "gold_pair_multiple_view_rate": (
            gold_with_multiple_views / gold_count if gold_count else 0.0
        ),
        "gold_pairs_with_training_supported_signature": gold_with_supported_signature,
        "gold_pair_training_signature_coverage": (
            gold_with_supported_signature / gold_count if gold_count else 0.0
        ),
        "per_relation": dict(sorted(per_relation.items())),
    }


def run(
    train_path: Path,
    validation_path: Path,
    test_path: Path,
    ood_path: Path,
    ud_train_path: Path,
    min_signature_support_documents: int = 2,
) -> dict:
    started = time.perf_counter()
    splits = {
        "train": load_scier_jsonl(train_path, split_name="train"),
        "validation": load_scier_jsonl(validation_path, split_name="validation"),
        "test": load_scier_jsonl(test_path, split_name="test"),
        "test_ood": load_scier_jsonl(ood_path, split_name="test_ood"),
    }
    document_summary = split_document_summary(splits)
    ud_train = read_conllu(ud_train_path)
    if not ud_train:
        raise ValueError("pinned UD EWT training split is empty")

    analyzer = EnglishLinguisticTransfer().fit(ud_train)
    entity_types = DocumentAwareEntityTypeLearner().fit(splits["train"])
    grounder = MultiSourceMentionGrounder(entity_types)
    prepared_splits = {
        "train": _build_split(
            splits["train"], analyzer, grounder, exclude_current_document=True
        ),
        "validation": _build_split(
            splits["validation"], analyzer, grounder, exclude_current_document=False
        ),
        "test": _build_split(
            splits["test"], analyzer, grounder, exclude_current_document=False
        ),
        "test_ood": _build_split(
            splits["test_ood"], analyzer, grounder, exclude_current_document=False
        ),
    }

    # A structural signature is attached to a relation label only when it occurs
    # on an annotated participant pair in training. Its support is counted by
    # distinct documents, never by repeated sentences within one paper.
    signature_documents = defaultdict(lambda: defaultdict(set))
    training_gold_pairs_with_views = 0
    for document_id, sentence_id, left_id, right_id, relation, _evidence_id, _sentence in prepared_splits["train"]["gold_pairs"]:
        pair_cases = prepared_splits["train"]["lookup"].get(
            (document_id, sentence_id, left_id, right_id), ()
        )
        views = tuple(
            view for case in pair_cases for view in case.views
        )
        if not views:
            continue
        training_gold_pairs_with_views += 1
        for view in views:
            signature_documents[relation][view.signature_key].add(document_id)

    learned_signatures = {
        relation: {
            signature
            for signature, documents in patterns.items()
            if len(documents) >= min_signature_support_documents
        }
        for relation, patterns in signature_documents.items()
    }
    all_labels = sorted({
        relation
        for split in prepared_splits.values()
        for *_prefix, relation, _evidence, _sentence in split["gold_pairs"]
    })
    signature_summary = {}
    for relation in all_labels:
        patterns = signature_documents.get(relation, {})
        learned = learned_signatures.get(relation, set())
        signature_summary[relation] = {
            "candidate_signatures": len(patterns),
            "signatures_meeting_document_support": len(learned),
            "max_document_support": max(
                (len(value) for value in patterns.values()), default=0
            ),
        }

    split_metrics = {
        name: _split_metrics(
            prepared_splits[name], learned_signatures, name=name
        )
        for name in ("validation", "test", "test_ood")
    }
    report = {
        "schema": "WISE.LenticularSemanticBenchmark.v1",
        "name": "WISE Lenticular Semantic Engine: participant-role view preservation",
        "source": {
            "dataset": "SciER",
            "pinned_commit": SCIER_COMMIT,
            "ud_ewt_pinned_commit": EWT_COMMIT,
            "document_splits": document_summary,
            "document_separation_verified": True,
            "sentences_and_annotations_committed": False,
        },
        "training_policy": {
            "entity_type_grounder_fit_on": "training split only",
            "training_entity_type_predictions": "leave-current-document-out",
            "view_generation": "dependency arguments and aligned mention spans only; no relation labels used to create views",
            "signature_learning": "annotated training participant pairs only; support counted by distinct source documents",
            "minimum_signature_support_documents": min_signature_support_documents,
            "validation_test_and_ood_labels_used_for_learning": False,
        },
        "training": {
            "participant_pairs": len(prepared_splits["train"]["lookup"]),
            "gold_relation_pairs": len(prepared_splits["train"]["gold_pairs"]),
            "gold_relation_pairs_with_at_least_one_view": training_gold_pairs_with_views,
            "relations": signature_summary,
        },
        "heldout": split_metrics,
        "promotion": {
            "promoted_rules": 0,
            "status": "not_evaluated",
            "reason": (
                "SciER relation labels identify entity participants but do not identify "
                "the gold syntactic attachment/view. This experiment measures candidate "
                "view coverage and cross-document signature recurrence, not view-selection "
                "precision or false acceptance."
            ),
            "unchanged_gates": {
                "minimum_precision": 0.90,
                "minimum_recall": 0.70,
                "minimum_prediction_coverage": 0.01,
                "maximum_false_acceptance_rate": 0.02,
                "training_false_positives_allowed": 0,
            },
        },
        "interpretation": {
            "view_selection_accuracy": None,
            "view_selection_accuracy_reason": (
                "No gold attachment annotation is present in the selected SciER format."
            ),
            "multiple_views_are_retained": True,
            "unannotated_pairs_are_not_treated_as_confirmed_false_relations": True,
        },
        "limitations": [
            "SciER is specialist scientific writing and does not represent general English.",
            "The OOD split tests new scientific documents and entities but retains the training relation-label inventory.",
            "Gold entity mentions isolate participant grounding from end-to-end entity recognition.",
            "A relation label does not identify which of multiple syntactic predicate attachments is correct.",
            "A repeated structural signature on new documents is transfer evidence for recurrence, not proof that the signature is semantically correct.",
            "Unlinked entity pairs are not automatically false examples.",
        ],
        "resources": {
            "ud_training_sentences": len(ud_train),
            "elapsed_seconds": time.perf_counter() - started,
            "peak_process_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            "environment": "GitHub-hosted Linux x86-64",
            "memory_caveat": "The workflow cap is process virtual memory, not whole-device physical RAM.",
        },
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--test-ood", type=Path, required=True)
    parser.add_argument("--ud-train", type=Path, required=True)
    parser.add_argument("--min-signature-support-documents", type=int, default=2)
    parser.add_argument(
        "--output", type=Path,
        default=Path("results/wise_v19_lenticular_scier_report.json"),
    )
    args = parser.parse_args()
    if args.min_signature_support_documents < 2:
        parser.error("--min-signature-support-documents must be at least 2")
    report = run(
        args.train, args.validation, args.test, args.test_ood, args.ud_train,
        args.min_signature_support_documents,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "schema": report["schema"],
        "document_separation_verified": report["source"]["document_separation_verified"],
        "training": report["training"],
        "heldout": report["heldout"],
        "promotion": report["promotion"],
        "output": str(args.output),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
