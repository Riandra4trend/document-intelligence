"""Domain errors: the expected failures that callers report in one readable line.

Anything that is *not* a ``DocIntelError`` is a bug and should surface as one (a traceback in the CLI,
a logged 500 in the API), instead of being mistaken for bad input.
"""


class DocIntelError(Exception):
    """Base class for expected, user-facing failures."""


class ConfigurationError(DocIntelError):
    """A feature was used without the configuration it needs (no API key, no documents)."""


class DocumentNotFoundError(DocIntelError, LookupError):
    """No ingested document has the requested id."""


class InvalidRequestError(DocIntelError):
    """The request cannot be served as asked (for example a page number out of range)."""


class IngestionError(DocIntelError):
    """The PDF cannot be ingested (unreadable, encrypted, empty)."""


class LLMError(DocIntelError):
    """A model call failed after the SDK's own retries; the message is safe to show to an operator."""
