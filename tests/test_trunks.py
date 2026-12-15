"""The physics world is made large enough for the forest's trunks."""

from __future__ import annotations

from OpenGLContext.physics.settings import PhysicsDefinition

from openglcontext_forest_demo import trunks


def test_a_forest_past_the_default_limit_is_given_room_for_every_trunk() -> None:
    sized = trunks.room_for(PhysicsDefinition(), 81538)
    assert sized.maxBodies >= 81538 + trunks.OTHER_BODIES


def test_the_other_settings_are_kept() -> None:
    sized = trunks.room_for(PhysicsDefinition(tickHz=30.0), 81538)
    assert sized.tickHz == 30.0


def test_a_world_with_room_already_is_left_as_it_is() -> None:
    settings = PhysicsDefinition(maxBodies=1 << 20)
    assert trunks.room_for(settings, 81538) is settings
