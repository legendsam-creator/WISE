"""Lenticular Semantic Engine (WISE research v1.9).

The engine preserves competing predicate/participant-role interpretations as
separate views over shared participant anchors. Evidence is provenance-carrying,
document-scoped, and scored without collapsing alternatives. A decision may be
selected, ambiguous, or abstained. Expected information gain ranks additional
observations that could distinguish the remaining views.

This module is a research prototype. It does not modify the v1.8 path or assert
that SciER relation labels provide gold syntactic-attachment annotations.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, Sequence

LENTICULAR_SCHEMA = "WISE.LenticularSemantic.v1"


def _clean(value: str, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return " ".join(value.strip().split())


def _normal(value: str) -> str:
    return " ".join(_clean(value, "value").casefold().split())


@dataclass(frozen=True)
class EvidenceAtom:
    kind: str
    value: str
    source: str
    confidence: float = 1.0
    document_id: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "kind", _normal(self.kind))
        object.__setattr__(self, "value", _normal(self.value))
        object.__setattr__(self, "source", _normal(self.source))
        if not 0.0 <= float(self.confidence) <= 1.0:
            raise ValueError("evidence confidence must be between 0 and 1")
        if self.document_id:
            object.__setattr__(self, "document_id", _clean(self.document_id, "document_id"))

    @property
    def feature(self) -> str:
        return f"{self.kind}={self.value}"


@dataclass(frozen=True)
class ParticipantAnchor:
    participant_id: str
    label: str
    categories: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "participant_id", _clean(self.participant_id, "participant_id"))
        object.__setattr__(self, "label", _clean(self.label, "label"))
        object.__setattr__(self, "categories", frozenset(_normal(v) for v in self.categories))


@dataclass(frozen=True)
class InterpretationView:
    """One coherent predicate frame for an ordered pair of participants."""

    view_id: str
    predicate_id: str
    predicate_lemma: str
    participant_ids: tuple[str, str]
    roles: tuple[str, str]
    evidence: tuple[EvidenceAtom, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "view_id", _clean(self.view_id, "view_id"))
        object.__setattr__(self, "predicate_id", _clean(self.predicate_id, "predicate_id"))
        object.__setattr__(self, "predicate_lemma", _normal(self.predicate_lemma))
        if len(self.participant_ids) != 2 or len(self.roles) != 2:
            raise ValueError("a view needs exactly two ordered participants and roles")
        object.__setattr__(self, "participant_ids", tuple(
            _clean(v, "participant_id") for v in self.participant_ids
        ))
        object.__setattr__(self, "roles", tuple(_normal(v) for v in self.roles))
        if self.participant_ids[0] == self.participant_ids[1]:
            raise ValueError("a view cannot use the same participant twice")
        if not all(self.roles):
            raise ValueError("both participant roles must be named")
        object.__setattr__(self, "evidence", tuple(self.evidence))

    @property
    def features(self) -> frozenset[str]:
        return frozenset(
            [atom.feature for atom in self.evidence]
            + [f"source={atom.source}" for atom in self.evidence]
        )

    @property
    def signature_key(self) -> str:
        """Document/entity-independent structural signature for transfer audits."""
        role_pair = f"{self.roles[0]}>{self.roles[1]}"
        markers = sorted(
            atom.value for atom in self.evidence if atom.kind == "marker_pair"
        )
        return "|".join((self.predicate_lemma, role_pair, ",".join(markers)))


@dataclass(frozen=True)
class LenticularCase:
    case_id: str
    document_id: str
    participants: tuple[ParticipantAnchor, ParticipantAnchor]
    views: tuple[InterpretationView, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "case_id", _clean(self.case_id, "case_id"))
        object.__setattr__(self, "document_id", _clean(self.document_id, "document_id"))
        if len(self.participants) != 2:
            raise ValueError("a case must have exactly two participant anchors")
        ids = tuple(item.participant_id for item in self.participants)
        if ids[0] == ids[1]:
            raise ValueError("case participants must be distinct")
        predicate_ids = {view.predicate_id for view in self.views}
        if len(predicate_ids) > 1:
            raise ValueError(
                "a case can contain competing views for only one predicate anchor"
            )
        seen: set[str] = set()
        for view in self.views:
            if view.view_id in seen:
                raise ValueError("duplicate view_id; alternatives must have stable distinct identities")
            seen.add(view.view_id)
            if view.participant_ids != ids:
                raise ValueError("view participant order must match its case")
            for atom in view.evidence:
                if atom.document_id and atom.document_id != self.document_id:
                    raise ValueError("view evidence cannot come from another document")
        # Distinct views of one predicate remain separate. Different predicate
        # anchors are separate cases because they may express coexisting facts.


@dataclass(frozen=True)
class ViewTrainingExample:
    document_id: str
    view: InterpretationView
    supported: bool

    def __post_init__(self) -> None:
        object.__setattr__(self, "document_id", _clean(self.document_id, "document_id"))
        if not isinstance(self.supported, bool):
            raise ValueError("supported must be boolean")
        if any(atom.document_id and atom.document_id != self.document_id for atom in self.view.evidence):
            raise ValueError("training evidence provenance must match its document")


@dataclass(frozen=True)
class RankedView:
    view_id: str
    support_probability: float
    posterior_probability: float
    signature_key: str


@dataclass(frozen=True)
class EvidenceProbe:
    """A possible observation with P(observed | each candidate view)."""

    probe_id: str
    present_likelihoods: tuple[tuple[str, float], ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "probe_id", _clean(self.probe_id, "probe_id"))
        seen: set[str] = set()
        normalized: list[tuple[str, float]] = []
        for view_id, probability in self.present_likelihoods:
            key = _clean(view_id, "view_id")
            if key in seen:
                raise ValueError("probe contains a duplicate view likelihood")
            if not 0.0 <= float(probability) <= 1.0:
                raise ValueError("probe likelihoods must be between 0 and 1")
            seen.add(key)
            normalized.append((key, float(probability)))
        object.__setattr__(self, "present_likelihoods", tuple(normalized))


@dataclass(frozen=True)
class ProbeValue:
    probe_id: str
    expected_information_gain_nats: float


@dataclass(frozen=True)
class LenticularDecision:
    case_id: str
    status: str
    selected_view_id: str | None
    ranked_views: tuple[RankedView, ...]
    next_probe: ProbeValue | None


class LenticularEvidenceModel:
    """Document-balanced Bernoulli evidence model for explicit view labels.

    The caller must provide supported/unsupported *view* labels. SciER's
    relation-participant annotations do not identify gold attachment views and
    must not be silently converted into view labels.
    """

    def __init__(self, *, alpha: float = 1.0, min_documents_per_class: int = 2) -> None:
        if alpha <= 0:
            raise ValueError("alpha must be positive")
        if min_documents_per_class < 1:
            raise ValueError("min_documents_per_class must be positive")
        self.alpha = float(alpha)
        self.min_documents_per_class = int(min_documents_per_class)
        self.training_documents: frozenset[str] = frozenset()
        self._log_prior = 0.0
        self._feature_log_likelihood: dict[str, float] = {}
        self._fitted = False

    def fit(
        self,
        examples: Iterable[ViewTrainingExample],
        *,
        forbidden_document_ids: Iterable[str] = (),
    ) -> "LenticularEvidenceModel":
        """Fit in one pass; accepts a generator to keep corpus training bounded."""
        forbidden = {str(item) for item in forbidden_document_ids}
        training_docs: set[str] = set()
        class_docs: dict[bool, set[str]] = {True: set(), False: set()}
        feature_docs: dict[bool, dict[str, set[str]]] = {
            True: defaultdict(set), False: defaultdict(set)
        }
        saw_example = False
        for item in examples:
            saw_example = True
            training_docs.add(item.document_id)
            class_docs[item.supported].add(item.document_id)
            for feature in item.view.features:
                feature_docs[item.supported][feature].add(item.document_id)
        if not saw_example:
            raise ValueError("training examples cannot be empty")
        overlap = training_docs & forbidden
        if overlap:
            raise ValueError(f"document leakage into held-out data: {sorted(overlap)[:5]}")
        for label in (True, False):
            if len(class_docs[label]) < self.min_documents_per_class:
                raise ValueError(
                    f"need at least {self.min_documents_per_class} documents "
                    f"for supported={label}"
                )

        positive_docs = len(class_docs[True])
        negative_docs = len(class_docs[False])
        self._log_prior = math.log(
            (positive_docs + self.alpha) / (negative_docs + self.alpha)
        )
        vocabulary = set(feature_docs[True]) | set(feature_docs[False])
        weights: dict[str, float] = {}
        for feature in vocabulary:
            p_pos = (
                len(feature_docs[True].get(feature, set())) + self.alpha
            ) / (positive_docs + 2.0 * self.alpha)
            p_neg = (
                len(feature_docs[False].get(feature, set())) + self.alpha
            ) / (negative_docs + 2.0 * self.alpha)
            weights[feature] = math.log(p_pos / p_neg)
        self.training_documents = frozenset(training_docs)
        self._feature_log_likelihood = weights
        self._fitted = True
        return self
    def log_odds(self, view: InterpretationView) -> float:
        if not self._fitted:
            raise RuntimeError("evidence model has not been fitted")
        weights = self._feature_log_likelihood
        score = self._log_prior
        for atom in view.evidence:
            score += atom.confidence * weights.get(atom.feature, 0.0)
            source_feature = f"source={atom.source}"
            score += atom.confidence * weights.get(source_feature, 0.0)
        return max(-30.0, min(30.0, score))

    def support_probability(self, view: InterpretationView) -> float:
        score = self.log_odds(view)
        if score >= 0:
            return 1.0 / (1.0 + math.exp(-score))
        exp_score = math.exp(score)
        return exp_score / (1.0 + exp_score)

    @property
    def fitted(self) -> bool:
        return self._fitted


def _entropy(probabilities: Sequence[float]) -> float:
    return -sum(p * math.log(p) for p in probabilities if p > 0.0)


def _softmax_with_abstain(scores: Sequence[float]) -> tuple[float, ...]:
    if not scores:
        return ()
    # The final zero-score alternative is an explicit "insufficient evidence" option.
    maximum = max(0.0, max(scores))
    weights = [math.exp(max(-60.0, value - maximum)) for value in scores]
    weights.append(math.exp(-maximum))
    total = sum(weights)
    return tuple(value / total for value in weights[:-1])


class LenticularSemanticEngine:
    """Select a view only when learned evidence separates it from alternatives."""

    def __init__(
        self,
        model: LenticularEvidenceModel | None = None,
        *,
        minimum_posterior: float = 0.75,
        minimum_margin: float = 0.20,
    ) -> None:
        if not 0.0 < minimum_posterior < 1.0:
            raise ValueError("minimum_posterior must be between 0 and 1")
        if not 0.0 <= minimum_margin < 1.0:
            raise ValueError("minimum_margin must be between 0 and 1")
        self.model = model
        self.minimum_posterior = minimum_posterior
        self.minimum_margin = minimum_margin

    @staticmethod
    def expected_information_gain(
        posterior: Sequence[float], probe: EvidenceProbe, view_ids: Sequence[str]
    ) -> float:
        if len(posterior) != len(view_ids) or not posterior:
            raise ValueError("posterior and view_ids must have the same non-zero length")
        total = sum(posterior)
        if total <= 0:
            raise ValueError("posterior must have positive mass")
        prior = [item / total for item in posterior]
        before = _entropy(prior)
        likelihoods = dict(probe.present_likelihoods)
        p_present_by_view = [likelihoods.get(view_id, 0.5) for view_id in view_ids]
        p_present = sum(p * likelihood for p, likelihood in zip(prior, p_present_by_view))
        p_absent = 1.0 - p_present

        after_present = [
            p * likelihood for p, likelihood in zip(prior, p_present_by_view)
        ]
        after_absent = [
            p * (1.0 - likelihood) for p, likelihood in zip(prior, p_present_by_view)
        ]
        present_total = sum(after_present)
        absent_total = sum(after_absent)
        h_present = _entropy([p / present_total for p in after_present]) if present_total else 0.0
        h_absent = _entropy([p / absent_total for p in after_absent]) if absent_total else 0.0
        return max(0.0, before - p_present * h_present - p_absent * h_absent)

    def evaluate(
        self, case: LenticularCase, *, probes: Sequence[EvidenceProbe] = ()
    ) -> LenticularDecision:
        if not case.views:
            return LenticularDecision(case.case_id, "abstained", None, (), None)

        if self.model is None or not self.model.fitted:
            scores = [0.0 for _ in case.views]
            support_probabilities = [0.5 for _ in case.views]
        else:
            scores = [self.model.log_odds(view) for view in case.views]
            support_probabilities = [
                self.model.support_probability(view) for view in case.views
            ]
        posterior = _softmax_with_abstain(scores)
        ranked_indices = sorted(
            range(len(case.views)),
            key=lambda index: (-posterior[index], case.views[index].view_id),
        )
        ranked = tuple(
            RankedView(
                case.views[index].view_id,
                support_probabilities[index],
                posterior[index],
                case.views[index].signature_key,
            )
            for index in ranked_indices
        )
        best = ranked[0]
        second_probability = ranked[1].posterior_probability if len(ranked) > 1 else 0.0
        margin = best.posterior_probability - second_probability

        if self.model is None or not self.model.fitted:
            status = "ambiguous" if len(ranked) > 1 else "unscored"
            selected = None
        elif best.support_probability < 0.5:
            status = "abstained"
            selected = None
        elif (
            best.posterior_probability >= self.minimum_posterior
            and margin >= self.minimum_margin
        ):
            status = "selected"
            selected = best.view_id
        else:
            status = "ambiguous"
            selected = None

        best_probe = None
        if probes and len(case.views) > 1:
            view_ids = [case.views[index].view_id for index in range(len(case.views))]
            raw_posterior = [posterior[index] for index in range(len(case.views))]
            probe_values = [
                ProbeValue(
                    probe.probe_id,
                    self.expected_information_gain(raw_posterior, probe, view_ids),
                )
                for probe in probes
            ]
            best_probe = min(
                probe_values,
                key=lambda item: (-item.expected_information_gain_nats, item.probe_id),
            )
        return LenticularDecision(case.case_id, status, selected, ranked, best_probe)


def build_lenticular_cases(prepared_sentences: Sequence[object]) -> tuple[LenticularCase, ...]:
    """Convert WISE v1.8 prepared sentences into separate predicate-frame views.

    The adapter reads aligned mention anchors and dependency arguments. It does
    not use relation labels to generate a view. Every ordered pair receives a
    case, and every shared-predicate role combination becomes its own view.
    """
    output: list[LenticularCase] = []
    for sentence in prepared_sentences:
        record = sentence.record
        analysis = sentence.analysis
        tokens = {item.index: item for item in analysis.tokens}
        mentions = sentence.mentions
        anchors: list[ParticipantAnchor] = []
        for item in mentions:
            categories = frozenset(
                value for value in item.profile.categories
                if value.startswith("entity_type:")
            )
            if not categories:
                categories = frozenset({"participant:untyped"})
            anchors.append(ParticipantAnchor(
                item.profile.concept_id,
                item.profile.label,
                categories,
            ))

        args_by_head: dict[int, dict[int, list[object]]] = defaultdict(lambda: defaultdict(list))
        for argument in analysis.arguments:
            if argument.confidence < 0.42:
                continue
            exact = [
                index for index, item in enumerate(mentions)
                if item.aligned.head_index == argument.child_index
            ]
            matches = exact or [
                index for index, item in enumerate(mentions)
                if argument.child_index in item.aligned.token_indices
            ]
            if not matches:
                continue
            selected = min(
                matches,
                key=lambda index: (len(mentions[index].aligned.token_indices), index),
            )
            args_by_head[argument.head_index][selected].append(argument)

        views_by_frame: dict[tuple[int, int, str], list[InterpretationView]] = defaultdict(list)
        for head_index, by_participant in args_by_head.items():
            head_token = tokens.get(head_index)
            if head_token is None:
                continue
            predicate_token = head_token
            complement = next((
                tokens[arg.child_index]
                for values in by_participant.values()
                for arg in values
                if arg.relation in {"attr", "acomp"} and arg.child_index in tokens
                and tokens[arg.child_index].upos in {"NOUN", "PROPN", "ADJ"}
            ), None)
            if head_token.upos == "AUX" and complement is not None:
                predicate_token = complement
            predicate_lemma = _normal(predicate_token.lemma or predicate_token.surface)
            if not predicate_lemma:
                continue
            predicate_id = (
                f"{record.document_id}:{record.sentence_id}:predicate:{head_index}"
            )

            participant_indices = sorted(by_participant)
            for left_index in participant_indices:
                for right_index in participant_indices:
                    if left_index == right_index:
                        continue
                    for left_arg in by_participant[left_index]:
                        for right_arg in by_participant[right_index]:
                            left_role = _normal(left_arg.relation)
                            right_role = _normal(right_arg.relation)
                            left_marker = _normal(left_arg.marker) if left_arg.marker else ""
                            right_marker = _normal(right_arg.marker) if right_arg.marker else ""
                            marker_pair = f"{left_marker or '-'}>{right_marker or '-'}"
                            confidence = min(
                                float(left_arg.confidence), float(right_arg.confidence)
                            )
                            evidence: list[EvidenceAtom] = [
                                EvidenceAtom(
                                    "predicate", predicate_lemma, "wise_ud_lemma",
                                    confidence, record.document_id,
                                ),
                                EvidenceAtom(
                                    "role_pair", f"{left_role}>{right_role}",
                                    "wise_dependency_edges", confidence, record.document_id,
                                ),
                                EvidenceAtom(
                                    "argument_source_pair",
                                    f"{_normal(left_arg.source)}>{_normal(right_arg.source)}",
                                    "wise_dependency_provenance", confidence, record.document_id,
                                ),
                                EvidenceAtom(
                                    "marker_pair", marker_pair,
                                    "wise_dependency_markers", confidence, record.document_id,
                                ),
                            ]
                            if left_marker:
                                evidence.append(EvidenceAtom(
                                    "left_marker", left_marker, "wise_dependency_marker",
                                    float(left_arg.confidence), record.document_id,
                                ))
                            if right_marker:
                                evidence.append(EvidenceAtom(
                                    "right_marker", right_marker, "wise_dependency_marker",
                                    float(right_arg.confidence), record.document_id,
                                ))

                            left_mention = mentions[left_index].aligned
                            right_mention = mentions[right_index].aligned
                            low = min(left_mention.char_end, right_mention.char_end)
                            high = max(left_mention.char_start, right_mention.char_start)
                            lexical_cues = []
                            for token in analysis.tokens:
                                if token.start < low or token.end > high:
                                    continue
                                if token.upos in {"VERB", "ADP", "ADJ", "ADV"}:
                                    lemma = _normal(token.lemma or token.surface)
                                    if lemma and lemma != predicate_lemma:
                                        lexical_cues.append(lemma)
                            for cue in dict.fromkeys(lexical_cues[:3]):
                                evidence.append(EvidenceAtom(
                                    "surface_cue", cue, "wise_surface_sequence",
                                    0.55, record.document_id,
                                ))

                            material = {
                                "document": record.document_id,
                                "sentence": record.sentence_id,
                                "left": anchors[left_index].participant_id,
                                "right": anchors[right_index].participant_id,
                                "predicate": head_index,
                                "roles": [left_role, right_role],
                                "markers": marker_pair,
                                "sources": [left_arg.source, right_arg.source],
                            }
                            view_id = hashlib.sha256(
                                json.dumps(material, sort_keys=True).encode("utf-8")
                            ).hexdigest()[:20]
                            views_by_frame[(left_index, right_index, predicate_id)].append(
                                InterpretationView(
                                    view_id=view_id,
                                    predicate_id=predicate_id,
                                    predicate_lemma=predicate_lemma,
                                    participant_ids=(
                                        anchors[left_index].participant_id,
                                        anchors[right_index].participant_id,
                                    ),
                                    roles=(left_role, right_role),
                                    evidence=tuple(evidence),
                                )
                            )

        for left_index, left in enumerate(anchors):
            for right_index, right in enumerate(anchors):
                if left_index == right_index:
                    continue
                frame_ids = sorted(
                    predicate_id
                    for source_index, target_index, predicate_id in views_by_frame
                    if source_index == left_index and target_index == right_index
                )
                if not frame_ids:
                    case_id = (
                        f"{record.document_id}:{record.sentence_id}:"
                        f"{left_index}>{right_index}:no-frame"
                    )
                    output.append(LenticularCase(
                        case_id, record.document_id, (left, right), ()
                    ))
                    continue
                for predicate_id in frame_ids:
                    views = tuple(
                        views_by_frame[(left_index, right_index, predicate_id)]
                    )
                    case_id = (
                        f"{record.document_id}:{record.sentence_id}:"
                        f"{left_index}>{right_index}:{predicate_id}"
                    )
                    output.append(LenticularCase(
                        case_id, record.document_id, (left, right), views
                    ))
    return tuple(output)
