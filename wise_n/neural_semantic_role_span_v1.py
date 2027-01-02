"""Predicate-conditioned neural semantic-role span scorer (research prototype).

This first neural gate isolates role/span selection conditional on annotated
predicate anchors. It does NOT measure predicate discovery or raw-text
end-to-end SRL. Predictions remain hypotheses; no acceptance threshold or
execution integration is provided.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

NO_ROLE = "__NO_ROLE__"


def candidate_spans(token_count: int, predicate_index: int, max_span_tokens: int = 5):
    if max_span_tokens < 1:
        raise ValueError("max_span_tokens must be positive")
    for start in range(token_count):
        for end in range(start, min(token_count, start + max_span_tokens)):
            if start <= predicate_index <= end:
                continue
            yield (start, end)


def labels_for_predicate(predicate, max_span_tokens: int):
    labels: dict[tuple[int, int], set[str]] = {}
    for argument in predicate.arguments:
        span = (int(argument.start_token), int(argument.end_token))
        if span[1] - span[0] + 1 > max_span_tokens:
            continue
        labels.setdefault(span, set()).add(str(argument.role))
    return labels


def word_level_states(tokenizer, encoder, tokens: Sequence[str], device, max_length: int = 128):
    """Encode pre-tokenized words and average their wordpiece states."""
    import torch

    encoded = tokenizer(
        list(tokens), is_split_into_words=True, return_tensors="pt",
        truncation=True, max_length=max_length, add_special_tokens=True,
    )
    word_ids = encoded.word_ids(batch_index=0)
    model_inputs = {key: value.to(device) for key, value in encoded.items()}
    hidden = encoder(**model_inputs).last_hidden_state[0]
    represented = {value for value in word_ids if value is not None}
    if len(represented) != len(tokens):
        raise ValueError(
            f"sentence truncated by max_length={max_length}; "
            "increase max_length or account for this row as skipped"
        )
    states = []
    for word_index in range(len(tokens)):
        positions = [i for i, value in enumerate(word_ids) if value == word_index]
        states.append(hidden[positions].mean(dim=0))
    return torch.stack(states), len(represented)


@dataclass(frozen=True)
class NeuralRoleHypothesis:
    predicate_index: int
    start_token: int
    end_token: int
    role: str
    score: float
    score_kind: str = "uncalibrated_softmax"


class PredicateConditionedSpanScorer:
    """Small span head over a configurable pretrained contextual encoder."""

    def __init__(self, encoder, hidden_size: int, role_labels: Sequence[str], width_dim: int = 16):
        import torch.nn as nn

        self.encoder = encoder
        self.role_labels = tuple(role_labels)
        self.width_embedding = nn.Embedding(6, width_dim)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 4 + width_dim, hidden_size),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size, len(self.role_labels)),
        )

    def parameters(self):
        return list(self.encoder.parameters()) + list(self.width_embedding.parameters()) + list(self.classifier.parameters())

    def to(self, device):
        self.encoder.to(device)
        self.width_embedding.to(device)
        self.classifier.to(device)
        return self

    def train(self):
        self.encoder.train()
        self.width_embedding.train()
        self.classifier.train()

    def eval(self):
        self.encoder.eval()
        self.width_embedding.eval()
        self.classifier.eval()

    def score_spans(self, word_states, predicate_index: int, spans):
        import torch

        if not spans:
            return word_states.new_empty((0, len(self.role_labels)))
        pred = word_states[predicate_index].expand(len(spans), -1)
        starts = torch.tensor([s for s, _ in spans], device=word_states.device)
        ends = torch.tensor([e for _, e in spans], device=word_states.device)
        start_states = word_states[starts]
        end_states = word_states[ends]
        # Prefix sums make every span mean O(1) after one O(n) pass.
        # Keep this operation in Torch so gradients still flow to word states.
        prefix = torch.cat((
            word_states.new_zeros((1, word_states.size(-1))),
            word_states.cumsum(dim=0),
        ), dim=0)
        starts = torch.tensor([s for s, _ in spans], device=word_states.device)
        ends = torch.tensor([e for _, e in spans], device=word_states.device)
        span_lengths = (ends - starts + 1).to(word_states.dtype).unsqueeze(1)
        pooled = (prefix[ends + 1] - prefix[starts]) / span_lengths
        widths = torch.tensor(
            [min(5, end - start + 1) for start, end in spans],
            device=word_states.device,
        )
        features = torch.cat(
            [pred, start_states, end_states, pooled, self.width_embedding(widths)],
            dim=-1,
        )
        return self.classifier(features)

    def state_dict(self):
        return {
            "encoder": self.encoder.state_dict(),
            "width_embedding": self.width_embedding.state_dict(),
            "classifier": self.classifier.state_dict(),
            "role_labels": list(self.role_labels),
        }

    def load_state_dict(self, state):
        if not isinstance(state, dict):
            raise TypeError("checkpoint must be a mapping")
        required = {"encoder", "width_embedding", "classifier", "role_labels"}
        missing = required.difference(state)
        if missing:
            raise ValueError(f"checkpoint missing required keys: {sorted(missing)}")
        checkpoint_labels = tuple(state["role_labels"])
        if checkpoint_labels != self.role_labels:
            raise ValueError(
                "checkpoint role-label ordering does not match this model: "
                f"checkpoint={checkpoint_labels!r}, model={self.role_labels!r}"
            )
        # Validate the checkpoint contract before mutating any model weights.
        self.encoder.load_state_dict(state["encoder"])
        self.width_embedding.load_state_dict(state["width_embedding"])
        self.classifier.load_state_dict(state["classifier"])


def make_role_vocabulary(training_rows, max_span_tokens: int = 5):
    roles = {NO_ROLE}
    for row in training_rows:
        for predicate in row.predicates:
            eligible = set(candidate_spans(
                len(row.tokens), predicate.token_index, max_span_tokens
            ))
            for argument in predicate.arguments:
                span = (int(argument.start_token), int(argument.end_token))
                if span in eligible:
                    roles.add(str(argument.role))
    return tuple(sorted(roles))


def sentence_training_examples(row, max_span_tokens: int = 5, negative_ratio: int = 5, seed: int = 0):
    """Return (predicate index, span, label) with deterministic negative sampling."""
    import random

    rng = random.Random(f"{seed}:{row.document_id}:{getattr(row, 'sentence_id', '')}:{' '.join(row.tokens)}")
    examples = []
    for predicate in row.predicates:
        labels = labels_for_predicate(predicate, max_span_tokens)
        candidates = tuple(candidate_spans(
            len(row.tokens), predicate.token_index, max_span_tokens
        ))
        candidate_set = set(candidates)
        unrepresentable = sorted(set(labels).difference(candidate_set))
        if unrepresentable:
            raise ValueError(
                "gold argument spans are not representable by the candidate "
                f"generator for predicate {predicate.token_index}: {unrepresentable}"
            )
        positive = []
        negative = []
        for span in candidates:
            assigned = labels.get(span, set())
            if len(assigned) > 1:
                continue
            label = next(iter(assigned)) if assigned else NO_ROLE
            item = (predicate.token_index, span, label)
            (positive if label != NO_ROLE else negative).append(item)
        keep = min(len(negative), max(16, len(positive) * negative_ratio))
        examples.extend(positive)
        examples.extend(rng.sample(negative, keep) if keep else [])
    return examples
