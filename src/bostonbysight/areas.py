"""The parts of the city that can be searched, as (west, south, east, north) boxes."""

import math

Box = tuple[float, float, float, float]

AREAS: dict[str, Box] = {
    "back-bay": (-71.0890, 42.3465, -71.0705, 42.3560),
    "beacon-hill": (-71.0710, 42.3560, -71.0610, 42.3615),
    "downtown": (-71.0650, 42.3510, -71.0520, 42.3610),
    "north-end": (-71.0590, 42.3620, -71.0500, 42.3680),
    "south-end": (-71.0840, 42.3365, -71.0660, 42.3465),
    "seaport": (-71.0500, 42.3430, -71.0300, 42.3540),
    "fenway": (-71.1050, 42.3390, -71.0870, 42.3490),
    "charlestown": (-71.0700, 42.3700, -71.0540, 42.3800),
    "allston": (-71.1400, 42.3480, -71.1200, 42.3580),
    "jamaica-plain": (-71.1200, 42.3050, -71.1050, 42.3200),
    "harvard-square": (-71.1250, 42.3690, -71.1130, 42.3780),
    "central-square": (-71.1090, 42.3610, -71.0980, 42.3690),
    "kendall-square": (-71.0950, 42.3590, -71.0780, 42.3680),
    "davis-square": (-71.1290, 42.3920, -71.1160, 42.4000),
    "union-square": (-71.1010, 42.3770, -71.0890, 42.3840),
}


def title(area: str) -> str:
    """The name as people write it, like "Back Bay" for back-bay."""
    return area.replace("-", " ").title()


def quarters(box: Box) -> list[Box]:
    west, south, east, north = box
    x, y = (west + east) / 2, (south + north) / 2
    return [(west, south, x, y), (x, south, east, y), (west, y, x, north), (x, y, east, north)]


def pieces(box: Box, size: float) -> list[Box]:
    """Cuts a box into a grid of boxes no larger than size, in degrees."""
    west, south, east, north = box
    across, up = (max(1, math.ceil(length / size - 1e-9)) for length in (east - west, north - south))
    x, y = (east - west) / across, (north - south) / up
    return [
        (west + i * x, south + j * y, west + (i + 1) * x, south + (j + 1) * y) for j in range(up) for i in range(across)
    ]
