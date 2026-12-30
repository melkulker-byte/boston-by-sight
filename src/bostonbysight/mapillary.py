"""Reads street photos from Mapillary (https://www.mapillary.com/developer/api-documentation)."""

import time
from collections.abc import Iterator
from dataclasses import dataclass

import httpx

from .areas import Box, quarters

API = "https://graph.mapillary.com"
LIMIT = 2000  # the most photos Mapillary returns at once
FIELDS = "id,geometry,computed_geometry,captured_at,compass_angle,computed_compass_angle,is_pano,creator"


class MapillaryError(Exception):
    """A problem the person running this can fix, in words they can act on."""


@dataclass(frozen=True)
class Photo:
    id: str
    lng: float
    lat: float
    captured_at: int  # milliseconds since 1970
    heading: float  # the direction the camera faced, in degrees clockwise from north
    is_pano: bool
    creator: str
    thumb_url: str = ""  # expires after a while, so it is never saved


def parse(raw: dict, thumb: str) -> Photo | None:
    # The "computed" values are corrected by Mapillary, but not every photo has them.
    place = raw.get("computed_geometry") or raw.get("geometry")
    if not place:
        return None
    heading = raw.get("computed_compass_angle")
    if heading is None:
        heading = raw.get("compass_angle") or 0
    lng, lat = place["coordinates"][:2]
    return Photo(
        id=str(raw["id"]),
        lng=lng,
        lat=lat,
        captured_at=int(raw.get("captured_at") or 0),
        heading=float(heading) % 360,
        is_pano=bool(raw.get("is_pano")),
        creator=(raw.get("creator") or {}).get("username", ""),
        thumb_url=raw.get(thumb, ""),
    )


class Mapillary:
    def __init__(self, token: str, transport: httpx.BaseTransport | None = None, wait: float = 2.0):
        if not token:
            raise MapillaryError("No Mapillary token found. Copy .env.example to .env and paste your token into it.")
        self._wait = wait
        self._api = httpx.Client(
            base_url=API, headers={"Authorization": f"OAuth {token}"}, timeout=60, transport=transport
        )
        # Photos come from a different server, which must never see the token.
        self._files = httpx.Client(timeout=60, transport=transport, follow_redirects=True)

    def photos(self, box: Box, thumb: str = "thumb_256_url") -> Iterator[Photo]:
        """Every photo in the box. Where there are too many for one answer, it asks for smaller boxes."""
        yield from self._photos(box, thumb, set())

    def _photos(self, box: Box, thumb: str, seen: set[str]) -> Iterator[Photo]:
        params = {"bbox": ",".join(f"{v:.6f}" for v in box), "fields": f"{FIELDS},{thumb}", "limit": LIMIT}
        found = self._get(self._api, "/images", params).json().get("data", [])
        if len(found) >= LIMIT and box[2] - box[0] > 0.0002:
            for part in quarters(box):
                yield from self._photos(part, thumb, seen)
            return
        for raw in found:
            photo = parse(raw, thumb)
            if photo and photo.id not in seen:
                seen.add(photo.id)
                yield photo

    def thumb_url(self, photo_id: str, thumb: str = "thumb_1024_url") -> str:
        return self._get(self._api, f"/{photo_id}", {"fields": thumb}).json().get(thumb, "")

    def download(self, url: str) -> bytes:
        return self._get(self._files, url).content

    def _get(self, client: httpx.Client, url: str, params: dict | None = None) -> httpx.Response:
        problem = ""
        for attempt in range(4):
            if attempt:
                time.sleep(self._wait * 2**attempt)
            try:
                response = client.get(url, params=params)
            except httpx.TransportError as error:
                problem = type(error).__name__
                continue
            if response.status_code in (401, 403) and client is self._api:
                raise MapillaryError("Mapillary didn't accept the token. Check MAPILLARY_TOKEN in .env.")
            if response.status_code == 429 or response.status_code >= 500:
                problem = f"error {response.status_code}"
                continue
            response.raise_for_status()
            return response
        raise MapillaryError(f"Mapillary didn't answer after 4 tries ({problem}). Wait a few minutes and run it again.")
