"""Document-separated evaluation for WISE's compositional morphology and LSE meaning layer.

The benchmark uses SemCor/OEWN for word-sense labels, UD English-EWT for
inflection/syntax inventories, and the v1.9 Lenticular engine for context-based
candidate selection. It uploads aggregate metrics only; sentence text is never
written to the report.
"""
from __future__ import annotations

import argparse
import gc
import json
import resource
import time
from dataclasses import replace
from pathlib import Path

from benchmarks.semcor_wsd_v16 import load_semcor
from wise_n.compositional_meaning_v19 import (
    DerivationalAffixLearner,
    evaluate_meaning_examples,
    fit_meaning_evidence_model,
)
from wise_n.linguistic_analysis_v15 import MorphemeRuleLearner, SyntacticConstructionMemory, read_conllu
from wise_n.word_sense_v16 import SparseSenseDisambiguator, candidate_synset_ids
from wise_n.wordnet_semantics_v15 import WORDNET_RELEASE, WordNetLexicalGraph


THRESHOLDS = (
    (0.55, 0.05),
    (0.55, 0.10),
    (0.65, 0.05),
    (0.65, 0.10),
    (0.75, 0.10),
    (0.75, 0.20),
    (0.85, 0.20),
    (0.90, 0.25),
)


def _unique_document_ids(rows):
    """Include SemCor genre in the ID because stems can recur across genres."""
    return [
        replace(item, document_id=f"{item.genre}/{item.document_id}")
        for item in rows
    ]


def _select_threshold(dev_report: dict) -> dict:
    candidates = [
        item for item in dev_report["threshold_sweep"]
        if item["selective_precision"] is not None
        and item["selective_precision"] >= 0.90
        and item["selected_coverage"] >= 0.50
        and item["selected_predictions"] > 0
    ]
    if candidates:
        best = max(
            candidates,
            key=lambda item: (
                item["selected_coverage"],
                item["selective_recall"],
                item["selective_precision"],
                -item["minimum_posterior"],
                -item["minimum_margin"],
            ),
        )
        return {
            "minimum_posterior": best["minimum_posterior"],
            "minimum_margin": best["minimum_margin"],
            "source": "document_disjoint_development",
            "development_precision_gate_met": True,
            "development_metrics": best,
        }
    return {
        "minimum_posterior": 0.75,
        "minimum_margin": 0.20,
        "source": "fixed_v19_default_fallback",
        "development_precision_gate_met": False,
        "development_metrics": None,
    }


def _baseline_metrics(examples, graph, train_examples) -> dict:
    model = SparseSenseDisambiguator()
    fit_stats = model.fit(train_examples, graph)
    counts = {
        name: {"eligible": 0, "predicted": 0, "correct": 0}
        for name in ("mfs", "contextual_log_odds")
    }
    for example in examples:
        candidates = candidate_synset_ids(graph, example.lemma, example.part_of_speech)
        if example.gold_synset_id not in candidates or len(candidates) < 2:
            continue
        for method in counts:
            counts[method]["eligible"] += 1
            prediction = model.predict(example, graph, method=method)
            if prediction.top_synset_id is None:
                continue
            counts[method]["predicted"] += 1
            counts[method]["correct"] += int(
                prediction.top_synset_id == example.gold_synset_id
            )
    report = {"training": fit_stats}
    for method, values in counts.items():
        eligible = values["eligible"]
        predicted = values["predicted"]
        report[method] = {
            "eligible_ambiguous_examples": eligible,
            "top1_predictions": predicted,
            "top1_accuracy_on_predictions": values["correct"] / predicted if predicted else None,
            "prediction_coverage": predicted / eligible if eligible else 0.0,
            "correct_coverage": values["correct"] / eligible if eligible else 0.0,
        }
    return report


def evaluate(semcor_root: Path, wordnet_path: Path, ud_train_path: Path) -> dict:
    started = time.perf_counter()
    graph = WordNetLexicalGraph.from_gwn_lmf(
        wordnet_path, expected_version=WORDNET_RELEASE
    )
    integrity = graph.integrity_report()
    if integrity["senses_missing_synset"] or not graph.synsets:
        raise ValueError("Open English WordNet graph failed integrity validation")

    splits, corpus_stats, split_summary, yaml_loader = load_semcor(semcor_root)
    splits = {name: _unique_document_ids(rows) for name, rows in splits.items()}
    train = splits["train"]
    dev = splits["dev"]
    test = splits["test"]
    forbidden = {item.document_id for item in (*dev, *test)}

    # Run the older v1.6 sparse baseline before allocating the v1.9 LSE model,
    # UD syntax inventory and expanded semantic-feature caches. The v1.6
    # feature counters are intentionally memory-heavy; keeping them out of the
    # LSE peak preserves the existing 2 GiB benchmark budget.
    phase_started = time.perf_counter()
    baseline = _baseline_metrics(test, graph, train)
    baseline_seconds = time.perf_counter() - phase_started
    gc.collect()

    # Learn inflectional and dependency-construction inventories from pinned UD EWT.
    print("[wise-v19] loading pinned UD EWT syntax/morphology inventory", flush=True)
    ud_sentences = read_conllu(ud_train_path)
    if not ud_sentences:
        raise ValueError("pinned UD EWT training split is empty")
    inflectional = MorphemeRuleLearner().fit_sentences(ud_sentences)
    syntax = SyntacticConstructionMemory().fit_sentences(ud_sentences)
    derivational = DerivationalAffixLearner(min_support=2).fit(graph)

    print("[wise-v19] fitting document-separated LSE meaning model", flush=True)
    phase_started = time.perf_counter()
    meaning_model, meaning_training = fit_meaning_evidence_model(
        train,
        graph,
        forbidden_document_ids=forbidden,
    )
    meaning_training_seconds = time.perf_counter() - phase_started
    training_lemma_pos = frozenset(item.lemma_key for item in train)

    print("[wise-v19] evaluating development split and selecting operating thresholds", flush=True)
    dev_report = evaluate_meaning_examples(
        dev,
        graph,
        meaning_model,
        threshold_grid=THRESHOLDS,
        training_lemma_pos=training_lemma_pos,
    )
    selected_threshold = _select_threshold(dev_report)
    print("[wise-v19] evaluating frozen test split", flush=True)
    test_report = evaluate_meaning_examples(
        test,
        graph,
        meaning_model,
        minimum_posterior=selected_threshold["minimum_posterior"],
        minimum_margin=selected_threshold["minimum_margin"],
        training_lemma_pos=training_lemma_pos,
        threshold_source=selected_threshold["source"],
    )

    train_documents = {item.document_id for item in train}
    dev_documents = {item.document_id for item in dev}
    test_documents = {item.document_id for item in test}
    if train_documents & dev_documents or train_documents & test_documents or dev_documents & test_documents:
        raise ValueError("SemCor source-document split leakage detected")
    if not set(meaning_model.training_documents).issubset(train_documents):
        raise ValueError("LSE model contains a document outside the SemCor train split")
    if set(meaning_model.training_documents) & (dev_documents | test_documents):
        raise ValueError("LSE model contains a validation or test document")

    phrase_entries = sum(
        "_" in entry.lemma or " " in entry.lemma
        for entry in graph.entries.values()
    )
    elapsed = time.perf_counter() - started
    return {
        "schema": "WISE.CompositionalMeaningReport.v1",
        "sources": {
            "semcor": {
                "name": "Global WordNet SemCor (reannotated)",
                "repository": "https://github.com/globalwordnet/semcor",
                "commit": "8512d600358e22e383a777d22872b42f4487bcaf",
                "license_note": "CC BY 4.0 for reannotation plus underlying Princeton WordNet terms; report stores aggregate metrics only",
                "document_separation": "stable SHA-256 split by genre/source document; document IDs are genre-qualified",
            },
            "wordnet": {
                "name": "Open English WordNet",
                "release": WORDNET_RELEASE,
                "inventory": {
                    "entries": integrity["entries"],
                    "senses": integrity["senses"],
                    "synsets": integrity["synsets"],
                    "multiword_entries": phrase_entries,
                },
            },
            "ud": {
                "name": "Universal Dependencies English-EWT",
                "commit": "491be069d36e378f67c29f183699eea88308ea42",
                "training_sentences": len(ud_sentences),
            },
        },
        "corpus": {
            "documents": corpus_stats["documents"],
            "sentences": corpus_stats["sentences"],
            "yaml_loader": yaml_loader,
            "sense_annotations": corpus_stats["annotations"],
            "usable_examples": sum(len(splits[name]) for name in ("train", "dev", "test")),
            "split": split_summary,
            "no_document_overlap": True,
            "raw_sentence_text_in_report": False,
        },
        "learned_linguistic_inventories": {
            "inflectional_morphology": inflectional.summary(),
            "dependency_constructions": {
                "distinct_patterns": syntax.construction_count,
                "observations": syntax.observation_count,
            },
            "derivational_morphosemantic_rules": derivational.summary(),
        },
        "training": {
            "lse_candidate_view_learning": meaning_training,
            "lse_training_documents": len(meaning_model.training_documents),
            "lse_feature_count": len(meaning_model._feature_log_likelihood),
            "no_validation_or_test_documents_in_fit": True,
            "baseline_sparse_wsd": baseline["training"],
        },
        "validation": {
            "metrics": dev_report,
            "threshold_selection": selected_threshold,
        },
        "test": {
            "compositional_lse": test_report,
            "existing_v16_baselines": {
                "mfs": baseline["mfs"],
                "contextual_log_odds": baseline["contextual_log_odds"],
            },
        },
        "timings_seconds": {
            "lse_training": round(meaning_training_seconds, 3),
            "baseline_test_scoring": round(baseline_seconds, 3),
            "total": round(elapsed, 3),
        },
        "peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 2),
        "interpretation": {
            "non_neural": True,
            "cross_lemma_transfer_features": True,
            "transferable_gloss_scores_are_probabilities": False,
            "transferable_context_scores_are_probabilities": False,
            "weighted_transferable_context_scores_are_probabilities": False,
            "transfer_rank_ties_and_no_evidence_abstain": True,
            "selection_thresholds_unchanged": True,
            "external_pretrained_models": False,
            "morphology_generates_candidates_not_truth": True,
            "wordnet_phrase_inventory_is_not_phrase_accuracy": True,
            "phrase_disambiguation_is_also_checked_by_controlled_unit_tests": True,
            "test_threshold_not_tuned_on_test": True,
        },
        "limitations": [
            "SemCor is a finite Brown Corpus sample and is not a representative sample of all English varieties or domains.",
            "Word-sense evaluation covers lexical targets with multiple OEWN candidates; it does not establish open-domain language understanding.",
            "The phrase inventory count is descriptive. SemCor's token-level annotations do not provide a reliable held-out multiword-expression sense benchmark.",
            "Phrase-sense functionality is therefore checked with controlled, explicit unit tests and remains unvalidated on a phrase-annotated external corpus.",
            "Static affix priors are candidate generators; irregular forms, lexicalized meanings and exceptions require direct lexical evidence or further observations.",
            "The current contextual feature representation includes local word order, POS and POS-derived relation hypotheses; it is not a full dependency parser or discourse model.",
            "LSE probe likelihoods are heuristic contrasts derived from candidate gloss terms, not empirically calibrated observation probabilities.",
            "The transferable context ranker expands only monosemous context anchors and uses shallow WordNet gloss/hypernym evidence; it does not resolve ambiguous context words or discourse.",
            "The weighted transferable context ranker discounts one-hop hypernym/hyponym evidence relative to direct candidate definitions, examples and synonyms; its relation weights are heuristic ranking weights, not probabilities.",
            "The benchmark does not modify TaskIR or authorize execution; meaning selection is a linguistic inference layer only.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--semcor-root", required=True, type=Path)
    parser.add_argument("--wordnet", required=True, type=Path)
    parser.add_argument("--ud-train", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = evaluate(args.semcor_root, args.wordnet, args.ud_train)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "schema": report["schema"],
        "semcor_documents": report["corpus"]["documents"],
        "lse_training": report["training"]["lse_candidate_view_learning"],
        "development_threshold": report["validation"]["threshold_selection"],
        "test": report["test"],
        "elapsed_seconds": report["timings_seconds"]["total"],
        "peak_rss_mib": report["peak_rss_mib"],
        "output": str(args.output),
    }, sort_keys=True))


if __name__ == "__main__":
    main()
