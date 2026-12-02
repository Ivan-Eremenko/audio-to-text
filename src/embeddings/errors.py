"""Embedding configuration and validation errors."""


class EmbeddingConfigError(ValueError):
    """Invalid cohort, revision, prefix, or device policy."""


class EmbeddingValidationError(ValueError):
    """A vector failed dimension, finite, or norm checks."""


class EmbeddingDeviceError(EmbeddingConfigError):
    """Accelerator selected incorrectly or unavailable."""


class EmbeddingTransientError(RuntimeError):
    """Retryable runtime failure (OOM, backend crash)."""
