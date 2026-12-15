"""The demo paces the garbage collector where the engine offers to."""

from __future__ import annotations

import sys
import types

import pytest

from openglcontext_forest_demo import collector

ENGINE_MODULE = "OpenGLContext.gcpacing"


def engine(monkeypatch: pytest.MonkeyPatch, module: types.ModuleType | None) -> None:
    """Stand ``module`` in for the engine's gcpacing; None for an engine without it."""
    monkeypatch.setitem(sys.modules, ENGINE_MODULE, module)


@pytest.mark.parametrize("module", [None, types.ModuleType(ENGINE_MODULE)],
                         ids=["no gcpacing", "no Pacing"])
def test_an_engine_without_pacing_draws_its_frames(monkeypatch, module) -> None:
    engine(monkeypatch, module)
    drawn = collector.frame_pacer()
    drawn()
    drawn()


def test_an_engine_with_pacing_is_told_of_each_frame(monkeypatch) -> None:
    told: list[int] = []

    class Pacing:
        def __init__(self, settle: int) -> None:
            self.settle = settle

        def frame(self) -> None:
            told.append(self.settle)

    module = types.ModuleType(ENGINE_MODULE)
    module.__dict__["Pacing"] = Pacing
    engine(monkeypatch, module)
    drawn = collector.frame_pacer(settle=3)
    drawn()
    drawn()
    assert told == [3, 3]
