"""Exceptions raised by the engine."""


class IvmError(Exception):
    """Base class for every error the engine raises on purpose."""


class Unsupported(IvmError):
    """The SQL is valid but uses a feature this engine does not implement."""


class BindError(IvmError):
    """A name or type in the SQL could not be resolved."""


class ConstraintError(IvmError):
    """A transaction would break a table constraint; nothing was applied."""


class IterationLimit(IvmError):
    """A recursive view did not reach a fixed point within the allowed rounds."""
