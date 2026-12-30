"""Drops near-duplicates: cars often take a photo every few feet."""

import math
from collections.abc import Iterable

from .mapillary import Photo


def thin(photos: Iterable[Photo], metres: float = 15, directions: int = 4) -> list[Photo]:
    """Keeps the newest photo for each small square of the map and each direction the camera faced."""
    newest: dict[tuple[int, int, int], Photo] = {}
    for photo in photos:
        metres_east = photo.lng * 111_320 * math.cos(math.radians(42.36))
        metres_north = photo.lat * 111_320
        # Half a step is added so that "north" covers both sides of 0 degrees.
        facing = int((photo.heading / 360) * directions + 0.5) % directions
        key = (math.floor(metres_east / metres), math.floor(metres_north / metres), facing)
        if key not in newest or photo.captured_at > newest[key].captured_at:
            newest[key] = photo
    return list(newest.values())
