"""Custom exceptions for BayyinahAI."""


class BayyinahError(Exception):
    """Base exception for all package-specific errors."""


class MetadataValidationError(BayyinahError):
    """Raised when source metadata is missing required fields."""


class CitationEnforcementError(BayyinahError):
    """Raised when generated output cannot be traced to retrieved evidence."""


class OutputSchemaValidationError(BayyinahError):
    """Raised when generated output violates the required structured schema."""
