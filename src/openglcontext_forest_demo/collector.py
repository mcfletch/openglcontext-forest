"""When Python's garbage collector runs, once the world is loaded.

``OpenGLContext.gcpacing.Pacing`` freezes what the program holds after a number
of frames and makes full collections rare, so that they stay out of frames.
With an engine that lacks it the collector keeps Python's own schedule.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable

#: Frames drawn before the world is taken to be loaded.
SETTLE_FRAMES = 120


def _unpaced() -> None:
    """Leave the collector alone."""


def frame_pacer(settle: int = SETTLE_FRAMES) -> Callable[[], object]:
    """What to call once after each frame is drawn."""
    try:
        module = importlib.import_module("OpenGLContext.gcpacing")
    except ImportError:
        return _unpaced
    pacing = getattr(module, "Pacing", None)
    if pacing is None:
        return _unpaced
    return pacing(settle=settle).frame
