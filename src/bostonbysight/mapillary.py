"""Reads street photos from Mapillary (https://www.mapillary.com/developer/api-documentation)."""

import time
from collections.abc import Callable, Iterator
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass

import httpx

from .areas import Box, pieces, quarters

API = "https://graph.mapillary.com"
LIMIT = 2000  # the most photos Mapillary returns at once
PIECE = 0.0025  # degrees, about 200 m. Mapillary gives up after 30 seconds, so big boxes in busy streets fail
SMALLEST = 0.0002
AT_ONCE = 8
GIVE_UP = 24  # failures in a row, with nothing working in between
FIELDS = "id,geometry,computed_geometry,captured_at,compass_angle,computed_compass_angle,is_pano,creator"


class MapillaryError(Exception):
    """A problem the person running this can fix, in words they can act on."""


class NoAnswer(MapillaryError):
    """Mapillary couldn't answer. For a box, that most likely means it holds too many photos."""


class Refused(MapillaryError):
    """Mapillary said no to this one request. For a single photo, that most likely means it was deleted."""


class BadToken(MapillaryError):
    """Nothing will work until the token is fixed, so there is no point in trying again."""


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
            base_url=API, headers={"Authorization": f"OAuth {token}"}, timeout=40, transport=transport
        )
        # Photos come from a different server, which must never see the token.
        self._files = httpx.Client(timeout=60, transport=transport, follow_redirects=True)

    def photos(
        self, box: Box, thumb: str = "thumb_256_url", progress: Callable[[int, int], None] = lambda done, total: None
    ) -> Iterator[Photo]:
        """Every photo in the box. It asks for many small boxes at once, and splits the ones that hold too much."""
        seen: set[str] = set()
        failures = 0
        pool = ThreadPoolExecutor(AT_ONCE)
        waiting = {pool.submit(self._ask, part, thumb): part for part in pieces(box, PIECE)}
        done, total = 0, len(waiting)
        try:
            progress(done, total)
            while waiting:
                # The short timeout lets Ctrl+C through on Windows.
                finished, _ = wait(waiting, timeout=1, return_when=FIRST_COMPLETED)
                for future in finished:
                    part = waiting.pop(future)
                    can_split = part[2] - part[0] > SMALLEST
                    try:
                        found = future.result()
                        failures = 0
                    except NoAnswer as error:
                        failures += 1
                        if failures >= GIVE_UP or not can_split:
                            raise MapillaryError(f"Mapillary isn't answering ({error}). Try again in a few minutes.") from None
                        found = None
                    done += 1
                    if can_split and (found is None or len(found) >= LIMIT):
                        waiting |= {pool.submit(self._ask, smaller, thumb): smaller for smaller in quarters(part)}
                        total += 4
                    else:
                        for raw in found or []:
                            photo = parse(raw, thumb)
                            if photo and photo.id not in seen:
                                seen.add(photo.id)
                                yield photo
                    progress(done, total)
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    def answers(self) -> bool:
        """Whether Mapillary answers at all, asked with one tiny question. A bad token is still an error."""
        try:
            self._get(self._api, "/images", {"bbox": "-71.0801,42.3500,-71.0800,42.3501", "fields": "id", "limit": 1}, tries=1)
        except Refused:
            return True
        except (NoAnswer, httpx.HTTPError):
            return False
        return True

    def _ask(self, box: Box, thumb: str) -> list[dict]:
        params = {"bbox": ",".join(f"{v:.6f}" for v in box), "fields": f"{FIELDS},{thumb}", "limit": LIMIT}
        return self._get(self._api, "/images", params, tries=2).json().get("data", [])

    def thumb_url(self, photo_id: str, thumb: str = "thumb_1024_url") -> str:
        return self._get(self._api, f"/{photo_id}", {"fields": thumb}).json().get(thumb, "")

    def download(self, url: str) -> bytes:
        return self._get(self._files, url).content

    def _get(self, client: httpx.Client, url: str, params: dict | None = None, tries: int = 4) -> httpx.Response:
        problem = ""
        for attempt in range(tries):
            if attempt:
                time.sleep(self._wait * 2**attempt)
            try:
                response = client.get(url, params=params)
            except httpx.TimeoutException:
                raise NoAnswer("it took too long") from None
            except httpx.TransportError as error:
                problem = type(error).__name__
                continue
            if client is self._api:
                error = _error(response)
                # Mapillary reports its own timeouts with different statuses, so the message matters more.
                if "timeout" in error.lower() or "reduce the amount" in error.lower():
                    raise NoAnswer("it took too long")
                # After too many requests, Mapillary sends its login page or a 403, which look like other problems.
                page = response.status_code < 500 and response.content.lstrip()[:1] == b"<"
                if page or "request limit" in error.lower():
                    raise NoAnswer("it wants fewer requests for a while")
                if response.status_code in (401, 403) or "access token" in error.lower():
                    raise BadToken("Mapillary didn't accept the token. Check MAPILLARY_TOKEN in .env.")
                if response.status_code == 400:
                    raise Refused(f"Mapillary refused the request: {error or 'it gave no reason'}")
            if response.status_code == 429 or response.status_code >= 500:
                problem = f"error {response.status_code}"
                continue
            response.raise_for_status()
            return response
        raise NoAnswer(f"{problem} after {tries} tries")


def _error(response: httpx.Response) -> str:
    if response.is_success:
        return ""
    try:
        return str(response.json()["error"]["message"])
    except (ValueError, KeyError, TypeError):
        return ""
