"""Room in the physics world for the forest's trunks.

The walker is stopped by a body per trunk. An engine may make them all at once,
and the number of bodies a world holds is fixed when the world is made, so the
settings are sized before anything asks for ``context.physics``.
"""

from __future__ import annotations

from OpenGLContext.physics.settings import PhysicsDefinition

#: Bodies besides the trunks: the walker, the ground and the rocks near it.
OTHER_BODIES = 8192


def room_for(settings: PhysicsDefinition, trunks: int) -> PhysicsDefinition:
    """``settings``, with ``maxBodies`` raised where ``trunks`` would not fit."""
    needed = trunks + OTHER_BODIES
    if settings.maxBodies >= needed:
        return settings
    return settings.replaced(maxBodies=needed)
