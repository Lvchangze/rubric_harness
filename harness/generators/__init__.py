"""Rubric generators. Importing this package registers every built-in source."""

from .base import GenerationResult, RubricGenerator, REGISTRY, build_generator, register
from . import shipped as _shipped  # noqa: F401 - import for registration side effect
from . import single_pass as _single_pass  # noqa: F401
from . import agentic as _agentic  # noqa: F401
from . import contrast4 as _contrast4  # noqa: F401
from . import contrast_guard as _contrast_guard  # noqa: F401
from . import contrast5 as _contrast5  # noqa: F401
from . import contrast6 as _contrast6  # noqa: F401
from . import contrast7 as _contrast7  # noqa: F401

__all__ = [
    "GenerationResult",
    "RubricGenerator",
    "REGISTRY",
    "build_generator",
    "register",
]
