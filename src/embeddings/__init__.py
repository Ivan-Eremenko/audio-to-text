"""Local EntitySummary text embeddings. No LLM calls."""

from src.embeddings.cohort import (
    EMBEDDING_PIPELINE_VERSION,
    EMBEDDING_VECTOR_DIMENSIONS,
    EmbeddingCohort,
    load_embedding_cohort,
    load_production_embedding_cohort,
)
from src.embeddings.errors import (
    EmbeddingConfigError,
    EmbeddingDeviceError,
    EmbeddingValidationError,
)
from src.embeddings.input import PreparedEmbeddingInput, prepare_embedding_input
from src.embeddings.provider import EmbeddingProvider, validate_embedding_vector

__all__ = [
    "EMBEDDING_PIPELINE_VERSION",
    "EMBEDDING_VECTOR_DIMENSIONS",
    "EmbeddingCohort",
    "EmbeddingConfigError",
    "EmbeddingDeviceError",
    "EmbeddingProvider",
    "EmbeddingValidationError",
    "PreparedEmbeddingInput",
    "load_embedding_cohort",
    "load_production_embedding_cohort",
    "prepare_embedding_input",
    "validate_embedding_vector",
]
