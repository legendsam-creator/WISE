"""Shared training, validation and promotion contract for WISE learners."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Protocol

from .contextual_grounding_v10 import ContextualLexicon, LexicalEvidence
from .learning_memory_v1 import (
    LearningExperience, LearningStore, canonical_json, stable_digest,
)
from .linguistic_analysis_v15 import MorphemeRuleLearner
from .english_meaning_graph_v2 import PredicateRoleFrameLearner
from .corpus_learning_v1 import (
    SparseCategoricalCorpusAdapter,
    UDDependencyAttachmentAdapter, UDDependencyRelationAdapter,
    MASCDependencyAttachmentAdapter, MASCDependencyRelationAdapter,
    CoreferenceLinkAdapter, BridgingRelationAdapter, DiscourseRelationAdapter,
)


class LearningAdapter(Protocol):
    name: str
    objective: str

    def fit(self, examples: tuple[LearningExperience, ...]) -> Any: ...
    def predict(self, model: Any, inputs: Mapping[str, Any]) -> Any | None: ...
    def fingerprint(self, model: Any) -> Any: ...


@dataclass(frozen=True)
class LearningRun:
    run_id: str
    adapter_name: str
    objective: str
    training_experience_ids: tuple[str, ...]
    training_document_keys: tuple[str, ...]
    model_fingerprint: str
    model: Any = field(repr=False, compare=False)


@dataclass(frozen=True)
class ValidationPolicy:
    min_examples: int = 20
    min_documents: int = 5
    min_accuracy: float = 0.80
    min_coverage: float = 0.50
    min_selective_accuracy: float = 0.90

    def __post_init__(self) -> None:
        if self.min_examples < 1 or self.min_documents < 1:
            raise ValueError("validation minimum counts must be positive")
        for name in ("min_accuracy", "min_coverage", "min_selective_accuracy"):
            value = float(getattr(self, name))
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")


@dataclass(frozen=True)
class ValidationReceipt:
    run_id: str
    accepted: bool
    reason: str
    metrics: Mapping[str, Any]
    evaluation_ids: tuple[str, ...]
    evaluation_document_keys: tuple[str, ...]


@dataclass(frozen=True)
class PromotionReceipt:
    promotion_id: str
    run_id: str
    objective: str
    adapter_name: str
    version: int


def _target_value(target: Any, key: str) -> Any:
    if isinstance(target, Mapping):
        if key not in target:
            raise ValueError(f"training target is missing {key!r}")
        return target[key]
    return target


def _metrics(examples: tuple[LearningExperience, ...], predictions: list[Any | None]) -> dict:
    if len(examples) != len(predictions):
        raise ValueError("prediction count must match evaluation example count")
    answered = correct = 0
    for example, prediction in zip(examples, predictions):
        if prediction is None:
            continue
        answered += 1
        if canonical_json(prediction) == canonical_json(example.target):
            correct += 1
    incorrect = answered - correct
    total = len(examples)
    return {
        "examples": total,
        "answered": answered,
        "correct": correct,
        "incorrect": incorrect,
        "abstained": total - answered,
        "accuracy": correct / total if total else 0.0,
        "coverage": answered / total if total else 0.0,
        "selective_accuracy": correct / answered if answered else 0.0,
        "selective_error_rate": incorrect / answered if answered else 0.0,
    }


def _document_keys(examples: Iterable[LearningExperience]) -> tuple[str, ...]:
    return tuple(sorted({
        f"{item.source}\x1f{item.document_id}" for item in examples
    }))


class ContextualLexiconAdapter:
    """Adapter for WISE's incremental context-conditioned lexical learner."""

    name = "contextual-lexicon-v1"
    objective = "lexical_grounding"

    def __init__(
        self, *, min_support: int = 2, confidence_threshold: float = 0.60,
        margin_threshold: float = 0.12,
    ) -> None:
        self.min_support = min_support
        self.confidence_threshold = confidence_threshold
        self.margin_threshold = margin_threshold

    def fit(self, examples: tuple[LearningExperience, ...]) -> ContextualLexicon:
        observations = []
        for item in examples:
            observations.append(LexicalEvidence(
                surface=str(item.inputs["surface"]),
                label=str(_target_value(item.target, "label")),
                context=str(item.inputs.get("context", "")),
            ))
        return ContextualLexicon(
            observations, min_support=self.min_support,
            confidence_threshold=self.confidence_threshold,
            margin_threshold=self.margin_threshold,
        )

    @staticmethod
    def predict(model: ContextualLexicon, inputs: Mapping[str, Any]) -> dict | None:
        decision = model.resolve(
            str(inputs["surface"]), str(inputs.get("context", "")),
        )
        return None if decision.label is None else {"label": decision.label}

    @staticmethod
    def fingerprint(model: ContextualLexicon) -> dict:
        return model.to_dict()


class MorphologyLearningAdapter:
    """Adapter for the learned suffix-rewrite morphology component."""

    name = "morpheme-rules-v1"
    objective = "morphology"

    def __init__(
        self, *, min_support: int = 2, min_confidence: float = 0.72,
        min_margin: float = 0.18,
    ) -> None:
        self.min_support = min_support
        self.min_confidence = min_confidence
        self.min_margin = min_margin

    def fit(self, examples: tuple[LearningExperience, ...]) -> MorphemeRuleLearner:
        learner = MorphemeRuleLearner(
            min_support=self.min_support,
            min_confidence=self.min_confidence,
            min_margin=self.min_margin,
        )
        learner.fit(tuple(
            (
                str(item.inputs["form"]),
                str(_target_value(item.target, "lemma")),
                str(item.inputs.get("features", "")),
            )
            for item in examples
        ))
        return learner

    @staticmethod
    def predict(model: MorphemeRuleLearner, inputs: Mapping[str, Any]) -> dict | None:
        candidate = model.predict(str(inputs["form"]))
        return None if candidate is None else {"lemma": candidate.lemma}

    def fingerprint(self, model: MorphemeRuleLearner) -> dict:
        return {
            **model.summary(),
            "min_confidence": self.min_confidence,
            "min_margin": self.min_margin,
        }


class PredicateRoleLearningAdapter:
    """Adapter for predicate-specific PropBank/NomBank role candidate learning.

    Multiple surviving role candidates cause abstention. This adapter never
    turns grammatical subject/object labels into universal semantic roles.
    """

    name = "predicate-role-frames-v1"
    objective = "predicate_role"

    def __init__(
        self, *, min_support_documents: int = 2, max_candidates: int = 5,
    ) -> None:
        self.min_support_documents = min_support_documents
        self.max_candidates = max_candidates

    def fit(self, examples: tuple[LearningExperience, ...]) -> PredicateRoleFrameLearner:
        learner = PredicateRoleFrameLearner(
            min_support_documents=self.min_support_documents,
            max_candidates=self.max_candidates,
        )
        for item in examples:
            learner.observe(
                lemma=str(item.inputs["lemma"]),
                grammatical_relation=str(item.inputs["grammatical_relation"]),
                participant_upos=str(item.inputs.get("participant_upos", "X")),
                roleset=str(_target_value(item.target, "roleset")),
                role=str(_target_value(item.target, "role")),
                document_id=item.document_id,
            )
        return learner

    @staticmethod
    def predict(model: PredicateRoleFrameLearner, inputs: Mapping[str, Any]) -> dict | None:
        candidates = model.candidates(
            str(inputs["lemma"]),
            str(inputs["grammatical_relation"]),
            str(inputs.get("participant_upos", "X")),
        )
        if len(candidates) != 1:
            return None
        candidate = candidates[0]
        return {"roleset": candidate.roleset, "role": candidate.role}

    @staticmethod
    def fingerprint(model: PredicateRoleFrameLearner) -> dict:
        return model.to_compact_dict()


class MASCPropBankRoleLearningAdapter(PredicateRoleLearningAdapter):
    """Contextual MASC role classifier with legacy frame-ambiguity diagnostics.

    The frame learner is retained as an auditable support baseline. A separate
    categorical head can use predicate/argument context to distinguish rolesets
    instead of abstaining whenever more than one frame candidate survives.
    """

    name = "masc-propbank-role-frames-v1"
    objective = "masc_predicate_role"

    def __init__(
        self, *, min_support_documents: int = 2, max_candidates: int = 5,
        min_confidence: float = 0.55, min_margin: float = 0.08,
    ) -> None:
        super().__init__(
            min_support_documents=min_support_documents,
            max_candidates=max_candidates,
        )
        self.classifier = SparseCategoricalCorpusAdapter(
            name=self.name, objective=self.objective,
            min_support_documents=min_support_documents,
            min_confidence=min_confidence, min_margin=min_margin,
        )

    def fit(self, examples: tuple[LearningExperience, ...]) -> dict[str, Any]:
        frame_model = super().fit(examples)
        classifier_model = self.classifier.fit(examples)
        return {
            "frame_model": frame_model,
            "classifier_model": classifier_model,
            "training_examples": len(examples),
            "training_documents": len({item.document_id for item in examples}),
        }

    def predict(self, model: Mapping[str, Any], inputs: Mapping[str, Any]) -> dict | None:
        prediction = self.classifier.predict(model["classifier_model"], inputs)
        if not isinstance(prediction, Mapping):
            return None
        if not {"roleset", "role"}.issubset(prediction):
            return None
        return {"roleset": str(prediction["roleset"]), "role": str(prediction["role"])}

    def fingerprint(self, model: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "schema": "WISE.MASCContextualPropBankRoleModel.v1",
            "frame_support_model": model["frame_model"].to_compact_dict(),
            "contextual_classifier": self.classifier.fingerprint(
                model["classifier_model"]
            ),
            "training_examples": int(model["training_examples"]),
            "training_documents": int(model["training_documents"]),
        }

    def validation_diagnostics(
        self, model: Mapping[str, Any],
        examples: tuple[LearningExperience, ...],
    ) -> dict[str, Any]:
        legacy_counts = {"zero": 0, "one": 0, "multiple": 0}
        legacy_unique_answered = legacy_unique_correct = 0
        predictions = answered = correct = 0
        vocabulary = set(model["classifier_model"].get("vocabulary", ()))
        feature_occurrences = seen_feature_occurrences = 0
        for item in examples:
            candidates = model["frame_model"].candidates(
                str(item.inputs["lemma"]),
                str(item.inputs["grammatical_relation"]),
                str(item.inputs.get("participant_upos", "X")),
            )
            bucket = "zero" if not candidates else "one" if len(candidates) == 1 else "multiple"
            legacy_counts[bucket] += 1
            if len(candidates) == 1:
                legacy_unique_answered += 1
                legacy_unique_correct += (
                    candidates[0].roleset == item.target["roleset"]
                    and candidates[0].role == item.target["role"]
                )
            features = {str(value) for value in item.inputs.get("features", ())}
            feature_occurrences += len(features)
            seen_feature_occurrences += len(features.intersection(vocabulary))
            prediction = self.classifier.predict(model["classifier_model"], item.inputs)
            if prediction is not None:
                answered += 1
                predictions += 1
                if canonical_json(prediction) == canonical_json(item.target):
                    correct += 1
        total = len(examples)
        classifier_model = model["classifier_model"]
        label_counts = classifier_model.get("labels", {})
        label_documents = classifier_model.get("documents", {})
        support_histogram = {"one_document": 0, "two_to_four_documents": 0, "five_plus_documents": 0}
        training_rolesets: set[str] = set()
        training_roles: set[str] = set()
        for encoded_label in label_counts:
            label_value = json.loads(encoded_label)
            if isinstance(label_value, Mapping):
                if label_value.get("roleset"):
                    training_rolesets.add(str(label_value["roleset"]))
                if label_value.get("role"):
                    training_roles.add(str(label_value["role"]))
            support = int(label_documents.get(encoded_label, 0))
            bucket = "one_document" if support == 1 else "two_to_four_documents" if support < 5 else "five_plus_documents"
            support_histogram[bucket] += 1
        dev_support = {"unseen": 0, "below_minimum": 0, "meets_minimum": 0}
        for item in examples:
            encoded = canonical_json(item.target)
            support = int(label_documents.get(encoded, 0))
            if encoded not in label_counts:
                dev_support["unseen"] += 1
            elif support < self.classifier.min_support_documents:
                dev_support["below_minimum"] += 1
            else:
                dev_support["meets_minimum"] += 1
        return {
            "legacy_frame_candidate_counts": legacy_counts,
            "legacy_frame_unique_candidate_coverage": (
                legacy_unique_answered / total if total else 0.0
            ),
            "legacy_frame_unique_candidate_accuracy": (
                legacy_unique_correct / legacy_unique_answered
                if legacy_unique_answered else 0.0
            ),
            "contextual_classifier": {
                "min_support_documents": self.classifier.min_support_documents,
                "min_confidence": self.classifier.min_confidence,
                "min_margin": self.classifier.min_margin,
                "training_joint_roleset_role_classes": len(label_counts),
                "training_roleset_classes": len(training_rolesets),
                "training_role_classes": len(training_roles),
                "training_joint_class_support_documents": support_histogram,
                "development_examples_by_joint_class_support": dev_support,
                "examples": total, "answered": answered, "correct": correct,
                "accuracy": correct / total if total else 0.0,
                "coverage": answered / total if total else 0.0,
                "selective_accuracy": correct / answered if answered else 0.0,
                "training_label_classes": len(model["classifier_model"].get("labels", {})),
                "development_feature_occurrence_coverage": (
                    seen_feature_occurrences / feature_occurrences
                    if feature_occurrences else 0.0
                ),
            },
            "feature_values_exported": False,
            "source_text_exported": False,
        }


class SharedLearningCoordinator:
    """One auditable learning lifecycle shared by heterogeneous WISE learners.

    All adapters consume the same evidence-backed experience contract. Training
    sees train examples only; promotion requires a document-disjoint dev gate;
    test evaluation is frozen and can never update or promote a model.
    """

    def __init__(
        self, store: LearningStore, adapters: Iterable[LearningAdapter] | None = None,
    ) -> None:
        self.store = store
        self._adapters: dict[str, LearningAdapter] = {}
        defaults = (
            ContextualLexiconAdapter(),
            MorphologyLearningAdapter(),
            PredicateRoleLearningAdapter(),
            MASCPropBankRoleLearningAdapter(),
            UDDependencyAttachmentAdapter(),
            UDDependencyRelationAdapter(),
            MASCDependencyAttachmentAdapter(),
            MASCDependencyRelationAdapter(),
            CoreferenceLinkAdapter(),
            BridgingRelationAdapter(),
            DiscourseRelationAdapter(),
        )
        for adapter in (*defaults, *(tuple(adapters or ()))):
            self.register(adapter)

    def register(self, adapter: LearningAdapter) -> None:
        name = str(adapter.name).strip()
        objective = str(adapter.objective).strip()
        if not name or not objective:
            raise ValueError("learning adapters need a name and objective")
        if name in self._adapters:
            raise ValueError(f"learning adapter {name!r} is already registered")
        for method in ("fit", "predict", "fingerprint"):
            if not callable(getattr(adapter, method, None)):
                raise TypeError(f"learning adapter {name!r} is missing {method}()")
        self._adapters[name] = adapter

    def adapters(self) -> tuple[tuple[str, str], ...]:
        return tuple(sorted(
            (name, adapter.objective) for name, adapter in self._adapters.items()
        ))

    def _adapter(self, name: str, objective: str | None = None) -> LearningAdapter:
        try:
            adapter = self._adapters[name]
        except KeyError as exc:
            raise KeyError(f"unknown learning adapter: {name}") from exc
        if objective is not None and adapter.objective != objective:
            raise ValueError("adapter objective does not match requested objective")
        return adapter

    def fit(
        self, adapter_name: str, *, budget: int | None = None,
    ) -> LearningRun:
        adapter = self._adapter(adapter_name)
        available = self.store.experiences(adapter.objective, "train")
        if not available:
            raise ValueError("no training experiences are available for this objective")
        if budget is not None:
            if isinstance(budget, bool) or not isinstance(budget, int) or budget < 1:
                raise ValueError("budget must be a positive integer")
            available = available[:budget]
        training = tuple(available)
        model = adapter.fit(training)
        model_fingerprint = stable_digest(adapter.fingerprint(model))
        ids = tuple(item.example_id for item in training)
        docs = _document_keys(training)
        run_id = "learning-run-" + stable_digest({
            "adapter": adapter.name, "objective": adapter.objective,
            "training_ids": ids, "model_fingerprint": model_fingerprint,
        })[:24]
        stored = self.store.record_run(
            run_id=run_id, objective=adapter.objective, adapter_name=adapter.name,
            training_ids=ids, model_fingerprint=model_fingerprint,
        )
        return LearningRun(
            run_id=stored.run_id, adapter_name=stored.adapter_name,
            objective=stored.objective,
            training_experience_ids=stored.training_experience_ids,
            training_document_keys=stored.training_document_keys,
            model_fingerprint=stored.model_fingerprint, model=model,
        )

    def validate(
        self, run: LearningRun, *, policy: ValidationPolicy = ValidationPolicy(),
    ) -> ValidationReceipt:
        adapter = self._adapter(run.adapter_name, run.objective)
        stored = self.store.get_run(run.run_id)
        if stored.status != "fitted":
            raise ValueError("only a newly fitted run can be development-validated")
        examples = self.store.experiences(run.objective, "dev")
        if not examples:
            raise ValueError("no development experiences are available")
        docs = _document_keys(examples)
        overlap = set(run.training_document_keys).intersection(docs)
        if overlap:
            raise ValueError("training and development documents must be disjoint")
        predictions = [adapter.predict(run.model, item.inputs) for item in examples]
        metrics = _metrics(examples, predictions)
        enough_data = (
            metrics["examples"] >= policy.min_examples
            and len(docs) >= policy.min_documents
        )
        accepted = (
            enough_data
            and metrics["accuracy"] >= policy.min_accuracy
            and metrics["coverage"] >= policy.min_coverage
            and metrics["selective_accuracy"] >= policy.min_selective_accuracy
        )
        reason = (
            "accepted: development accuracy, coverage and selective accuracy "
            "meet the declared gates"
            if accepted else
            "rejected: development sample size or one or more declared quality "
            "gates were not met"
        )
        ids = tuple(item.example_id for item in examples)
        self.store.record_validation(
            run_id=run.run_id, accepted=accepted, metrics=metrics,
            evaluation_ids=ids, reason=reason,
        )
        return ValidationReceipt(
            run_id=run.run_id, accepted=accepted, reason=reason,
            metrics=metrics, evaluation_ids=ids, evaluation_document_keys=docs,
        )

    def promote(self, run: LearningRun, validation: ValidationReceipt) -> PromotionReceipt:
        if validation.run_id != run.run_id or not validation.accepted:
            raise ValueError("promotion requires this run's accepted validation receipt")
        stored = self.store.get_run(run.run_id)
        if stored.status != "validated":
            raise ValueError("run has not passed the persisted development gate")
        result = self.store.record_promotion(run.run_id)
        return PromotionReceipt(**result)

    def evaluate_test(
        self, run: LearningRun, promotion: PromotionReceipt,
    ) -> dict[str, Any]:
        if promotion.run_id != run.run_id or promotion.promotion_id == "":
            raise ValueError("promotion receipt does not match the learning run")
        adapter = self._adapter(run.adapter_name, run.objective)
        stored = self.store.get_run(run.run_id)
        if stored.status != "promoted":
            raise ValueError("test evaluation is available only after promotion")
        examples = self.store.experiences(run.objective, "test")
        if not examples:
            raise ValueError("no held-out test experiences are available")
        docs = _document_keys(examples)
        forbidden = set(run.training_document_keys)
        if stored.validation:
            forbidden.update(stored.validation["evaluation_documents"])
        if forbidden.intersection(docs):
            raise ValueError("training, validation and test documents must be disjoint")
        predictions = [adapter.predict(run.model, item.inputs) for item in examples]
        metrics = _metrics(examples, predictions)
        ids = tuple(item.example_id for item in examples)
        self.store.record_test_evaluation(
            promotion_id=promotion.promotion_id, metrics=metrics,
            evaluation_ids=ids,
        )
        return {
            "schema": "WISE.LearningEvaluation.v1", "split": "test",
            "promotion_id": promotion.promotion_id,
            "metrics": metrics, "evaluation_ids": ids,
            "document_count": len(docs), "frozen": True,
        }

    def load_promoted(self, adapter_name: str) -> LearningRun:
        """Rebuild the latest promoted model from its persisted train examples."""
        adapter = self._adapter(adapter_name)
        promotion = self.store.latest_promotion(adapter.objective, adapter.name)
        ids = tuple(__import__("json").loads(promotion["training_ids_json"]))
        examples = self.store.training_experiences_by_id(ids, adapter.objective)
        model = adapter.fit(examples)
        fingerprint = stable_digest(adapter.fingerprint(model))
        if fingerprint != promotion["model_fingerprint"]:
            raise RuntimeError("reconstructed model fingerprint differs from promoted model")
        return LearningRun(
            run_id=promotion["run_id"], adapter_name=adapter.name,
            objective=adapter.objective, training_experience_ids=ids,
            training_document_keys=tuple(
                __import__("json").loads(promotion["training_documents_json"])
            ),
            model_fingerprint=fingerprint, model=model,
        )
