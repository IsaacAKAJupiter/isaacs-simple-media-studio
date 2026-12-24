class EngineError(RuntimeError):
    """A problem worth showing to the user as-is."""


class Cancelled(EngineError):
    """The caller asked for the running job to stop."""

    def __init__(self):
        super().__init__("Cancelled")
