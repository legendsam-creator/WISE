"""Evidence-backed semantic training and curriculum tools for WISE-N."""

from .curriculum import (
    CurriculumSampler,
    TrainingSignal,
    sense_model_signals,
)
from .objectives import (
    OBJECTIVE_KINDS,
    CuratedSemanticAnnotation,
    SemanticTrainingExample,
    build_curated_semantic_examples,
    build_ud_linguistic_examples,
    build_ud_morphology_examples,
    build_word_sense_training_examples,
    build_wordnet_lexical_examples,
    build_wordnet_relation_examples,
)
from .repeat_ablation import compare_repeat_allocation_on_semcor
from .trainer import (
    compare_adaptive_to_random_on_semcor,
    compare_semcor_sampling_ablations,
    compare_sample_efficiency,
    evaluate_word_sense_model,
    fit_linguistic_transfer,
    fit_morphology_learner,
    fit_word_sense_disambiguator,
    run_sample_efficiency_curve,
)

__all__ = [
    "OBJECTIVE_KINDS",
    "CuratedSemanticAnnotation",
    "SemanticTrainingExample",
    "CurriculumSampler",
    "TrainingSignal",
    "sense_model_signals",
    "build_curated_semantic_examples",
    "build_ud_linguistic_examples",
    "build_ud_morphology_examples",
    "build_word_sense_training_examples",
    "build_wordnet_lexical_examples",
    "build_wordnet_relation_examples",
    "fit_linguistic_transfer",
    "fit_morphology_learner",
    "fit_word_sense_disambiguator",
    "evaluate_word_sense_model",
    "run_sample_efficiency_curve",
    "compare_sample_efficiency",
    "compare_adaptive_to_random_on_semcor",
    "compare_semcor_sampling_ablations",
    "compare_repeat_allocation_on_semcor",
]
