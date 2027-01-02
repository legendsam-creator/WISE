"""Train/evaluate the predicate-conditioned neural SRL span scorer.

Example:
python -m benchmarks.train_neural_semantic_role_span_v1 \
  --archive /kaggle/input/wise-masc/masc-conll.zip \
  --output /kaggle/working/wise-neural-srl.pt --epochs 4
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.evaluate_grammar_chart_parser_v1 import load_archive
from wise_n.checkpoint_selection_v1 import BestCheckpointTracker
from wise_n.neural_semantic_role_span_v1 import (
    NO_ROLE, PredicateConditionedSpanScorer, candidate_spans,
    make_role_vocabulary, sentence_training_examples, word_level_states,
)


def evaluate(model, tokenizer, rows, label_to_id, device, max_span_tokens, max_length):
    started = time.perf_counter()
    model.eval()
    predicted = set()
    gold = set()
    confusion = Counter()
    skipped_long_sentences = 0
    with torch.no_grad():
        for row in rows:
            tokens = row.tokens
            try:
                states, _ = word_level_states(tokenizer, model.encoder, tokens, device, max_length)
            except ValueError:
                skipped_long_sentences += 1
                continue
            for predicate in row.predicates:
                spans = list(candidate_spans(len(tokens), predicate.token_index, max_span_tokens))
                logits = model.score_spans(states, predicate.token_index, spans)
                probs = torch.softmax(logits, dim=-1)
                ids = probs.argmax(dim=-1).tolist()
                labels = predicate.arguments
                gold_by_span = {(a.start_token, a.end_token): a.role for a in labels}
                for span, role_id in zip(spans, ids):
                    role = model.role_labels[role_id]
                    target = gold_by_span.get(span, NO_ROLE)
                    confusion[(target, role)] += 1
                    if role != NO_ROLE:
                        predicted.add((row.document_id, predicate.token_index, role, *span))
                for argument in labels:
                    if argument.end_token - argument.start_token + 1 <= max_span_tokens:
                        gold.add((row.document_id, predicate.token_index, argument.role,
                                  argument.start_token, argument.end_token))
    correct = len(predicted & gold)
    precision = correct / len(predicted) if predicted else 0.0
    recall = correct / len(gold) if gold else 0.0
    per_role = {}
    roles = sorted({x[2] for x in gold} | {x[2] for x in predicted})
    for role in roles:
        p = {x for x in predicted if x[2] == role}
        g = {x for x in gold if x[2] == role}
        c = len(p & g)
        pr = c / len(p) if p else 0.0
        re = c / len(g) if g else 0.0
        per_role[role] = {"correct": c, "predicted": len(p), "gold": len(g),
                          "precision": pr, "recall": re,
                          "f1": 2 * pr * re / (pr + re) if pr + re else 0.0}
    return {
        "scope": "conditional_on_gold_predicate_anchors; input_generated_argument_spans",
        "exact_predicate_role_span": {
            "correct": correct, "predicted": len(predicted), "gold": len(gold),
            "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        },
        "per_role": per_role,
        "sentences_skipped_for_encoder_length": skipped_long_sentences,
        "evaluation_seconds": time.perf_counter() - started,
        "candidate_confusion": {f"{a}->{b}": n for (a, b), n in sorted(confusion.items())},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--report", default="neural-srl-validation.json")
    parser.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--max-span-tokens", type=int, default=5)
    parser.add_argument("--negative-ratio", type=int, default=5)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--seed", type=int, default=1729)
    args = parser.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows, parse_failures = load_archive(Path(args.archive))
    train = [r for r in rows if r.split == "train"]
    validation = [r for r in rows if r.split == "validation"]
    test = [r for r in rows if r.split == "test"]
    train_docs = {r.document_id for r in train}
    val_docs = {r.document_id for r in validation}
    if train_docs & val_docs:
        raise RuntimeError("document overlap between training and validation")
    if not train or not validation:
        raise RuntimeError("training and validation partitions are both required")

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if not tokenizer.is_fast:
        raise RuntimeError("a fast tokenizer with word_ids alignment is required")
    encoder = AutoModel.from_pretrained(args.model)
    hidden_size = int(encoder.config.hidden_size)
    role_labels = make_role_vocabulary(train, args.max_span_tokens)
    label_to_id = {label: i for i, label in enumerate(role_labels)}
    model = PredicateConditionedSpanScorer(encoder, hidden_size, role_labels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_tracker = BestCheckpointTracker("exact_predicate_role_span.f1")
    training_started = time.perf_counter()
    history = []
    training_length_skips = 0
    for epoch in range(args.epochs):
        model.train()
        losses = []
        order = list(train)
        random.Random(args.seed + epoch).shuffle(order)
        for row in order:
            examples = sentence_training_examples(
                row, args.max_span_tokens, args.negative_ratio, args.seed + epoch
            )
            if not examples:
                continue
            try:
                states, _ = word_level_states(tokenizer, model.encoder, row.tokens, device, args.max_length)
            except ValueError:
                training_length_skips += 1
                continue
            groups = {}
            for pred_index, span, label in examples:
                groups.setdefault(pred_index, []).append((span, label))
            optimizer.zero_grad(set_to_none=True)
            sentence_losses = []
            for pred_index, items in groups.items():
                spans = [item[0] for item in items]
                targets = torch.tensor([label_to_id[item[1]] for item in items], device=device)
                logits = model.score_spans(states, pred_index, spans)
                sentence_losses.append(F.cross_entropy(logits, targets))
            if sentence_losses:
                loss = torch.stack(sentence_losses).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                losses.append(float(loss.detach().cpu()))
        validation_metrics = evaluate(
            model, tokenizer, validation, label_to_id, device,
            args.max_span_tokens, args.max_length,
        )
        validation_f1 = float(validation_metrics["exact_predicate_role_span"]["f1"])
        history.append({"epoch": epoch + 1,
                        "mean_training_loss": sum(losses) / max(1, len(losses)),
                        "validation": validation_metrics["exact_predicate_role_span"]})
        if checkpoint_tracker.consider(epoch + 1, validation_f1):
            checkpoint_payload = {
                "schema": "WISE.PredicateConditionedSpanScorer.v1",
                "base_model": args.model, "max_span_tokens": args.max_span_tokens,
                "max_length": args.max_length, "role_labels": list(role_labels),
                "model_state": {
                    key: value.detach().cpu()
                    for key, value in model.state_dict().items()
                },
                "seed": args.seed,
                "best_epoch": checkpoint_tracker.best_epoch,
                "best_validation_f1": checkpoint_tracker.best_score,
                "selection_metric": checkpoint_tracker.metric_name,
            }
            temporary_output = output.with_name(output.name + ".tmp")
            torch.save(checkpoint_payload, temporary_output)
            temporary_output.replace(output)
        print(json.dumps(history[-1], sort_keys=True), flush=True)

    if checkpoint_tracker.best_epoch == 0 or not output.is_file():
        raise RuntimeError("training produced no valid best-validation checkpoint")
    best_checkpoint = torch.load(output, map_location=device, weights_only=True)
    model.load_state_dict(best_checkpoint["model_state"], strict=True)
    final_metrics = evaluate(
        model, tokenizer, validation, label_to_id, device,
        args.max_span_tokens, args.max_length,
    )
    training_seconds = time.perf_counter() - training_started
    report = {
        "schema": "WISE.NeuralSemanticRoleSpanEvaluation.v1",
        "device": str(device), "base_model": args.model,
        "training_sentences": len(train), "validation_sentences": len(validation),
        "reserved_test_sentences": len(test), "training_documents": len(train_docs),
        "validation_documents": len(val_docs), "document_overlap": 0,
        "test_used_for_training_or_selection": False, "source_parse_failures": parse_failures,
        "negative_sampling_ratio": args.negative_ratio,
        "training_seconds": training_seconds,
        "validation_inference_seconds": final_metrics["evaluation_seconds"],
        "peak_cuda_memory_bytes": (
            torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        ),
        "checkpoint_bytes": output.stat().st_size,
        "training_sentence_length_skips_total_across_epochs": training_length_skips,
        "epochs": history,
        "checkpoint_selection_metric": checkpoint_tracker.metric_name,
        "best_validation_epoch": checkpoint_tracker.best_epoch,
        "best_validation_f1": checkpoint_tracker.best_score,
        "validation": final_metrics, "predictions_auto_accepted": False,
        "calibrated": False, "raw_text_predicate_detection_measured": False,
    }
    Path(args.report).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
