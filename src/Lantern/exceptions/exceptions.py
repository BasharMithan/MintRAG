

class LanternError(Exception):
    """Base class for errors raised by Lantern."""


class DocumentLoadError(LanternError, ValueError):
    """Raised when a source cannot be loaded as a document."""


class DocumentNotFoundError(FileNotFoundError, LanternError):
    """Raised when a document source does not exist."""


class UnsupportedDocumentTypeError(DocumentLoadError):
    """Raised when a document's file type is not supported."""


class EmptyDocumentError(LanternError, ValueError):
    """Raised when an operation requires chunks but none are available."""


class DocumentAlreadyIngestedError(LanternError):
    """Raised when a document has already been ingested."""


class EmbeddingError(LanternError):
    """Base class for embedding-related errors."""


class InvalidQueryError(EmbeddingError, ValueError):
    """Raised when a query cannot be embedded because it is blank."""


class RankingError(LanternError):
    """Raised when candidate chunks cannot be ranked."""


class VectorStoreError(LanternError):
    """Raised when the vector store cannot complete an operation."""


class GenerationError(LanternError):
    """Raised when answer generation fails."""


class ConfigurationError(LanternError):
    """Raised when required application configuration is unavailable."""


class NoRelevantDocumentsError(LanternError):
    """Raised when no indexed passages are available to answer a question."""
