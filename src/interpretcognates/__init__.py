"""InterpretCognates: model-agnostic probing of multilingual conceptual geometry."""

from .adapters import (
    ArchitectureKind,
    DEFAULT_CONTEXT_TEMPLATE,
    MODEL_REGISTRY,
    ModelAdapter,
    ModelMetadata,
    infer_model_metadata,
    load_model,
    model_slug,
)
from .corpora import (
    Corpus,
    EXCLUDED_LANGUAGES,
    HIGH_RESOURCE_LANGUAGES,
    LANGUAGE_FAMILY_MAP,
    SWADESH_CATEGORIES,
    SWADESH_CONCRETE_NOUNS,
    SWADESH_POS,
    load_color_terms,
    load_corpus_from_csv,
    load_non_swadesh_60,
    load_non_swadesh_controlled,
    load_swadesh_corpus,
)
from .geometry import (
    abtt_correct,
    compute_csm,
    compute_participation_ratio,
    compute_two_way_decomposition,
)
from .pipeline import build_models_manifest, run_model_suite

__version__ = "3.0.0"

__all__ = [
    "ArchitectureKind",
    "DEFAULT_CONTEXT_TEMPLATE",
    "MODEL_REGISTRY",
    "ModelAdapter",
    "ModelMetadata",
    "infer_model_metadata",
    "load_model",
    "model_slug",
    "Corpus",
    "EXCLUDED_LANGUAGES",
    "HIGH_RESOURCE_LANGUAGES",
    "LANGUAGE_FAMILY_MAP",
    "SWADESH_CATEGORIES",
    "SWADESH_CONCRETE_NOUNS",
    "SWADESH_POS",
    "load_color_terms",
    "load_corpus_from_csv",
    "load_non_swadesh_60",
    "load_non_swadesh_controlled",
    "load_swadesh_corpus",
    "abtt_correct",
    "compute_csm",
    "compute_participation_ratio",
    "compute_two_way_decomposition",
    "build_models_manifest",
    "run_model_suite",
]
