"""Adds every area in one go, a fair share of each first. Made to run overnight, with nobody there to fix things."""

import time
from collections import Counter
from collections.abc import Callable
from hashlib import sha256
from statistics import median

from .areas import AREAS, title
from .cli import Fetch, batches, show_progress
from .mapillary import BadToken, Mapillary, MapillaryError, NoAnswer, Photo
from .model import SECOND, Model
from .store import Store
from .thin import thin

SHARE = 500  # every area gets this many photos before any area gets more
FRESH = 30  # days. An older list is made again, because people keep adding photos to Mapillary
STRIKES = 3  # errors in a row in one area, before it is left for the next run
WAITS = [1, 2, 5, 10] + [15] * 20  # minutes between tries while Mapillary doesn't answer, about five hours in all


class Night:
    """One run. What is done and what is still to do is in the store, so the next run carries on from there."""

    def __init__(
        self, source: Mapillary, store: Store, model: Model, thumb: str,
        sleep: Callable[[float], None] = time.sleep, sight: str = "sight",
    ):
        self._source, self._store, self._model = source, store, model
        self._thumb, self._sleep, self._sight = thumb, sleep, sight
        self._added = 0
        self._failed: set[str] = set()  # photos that didn't work, which the next run tries again
        self._strikes: Counter[str] = Counter()
        self._problems: dict[str, str] = {}
        self._paces: list[float] = []  # seconds per photo, for each batch

    def has_work(self) -> bool:
        """Whether any area still needs photos, or a new list."""
        fresh = self._store.to_go(FRESH)
        return any(fresh.get(area, 1) for area in AREAS)

    def run(self) -> None:
        self._store.use_model(self._model.name)
        areas, goal = list(AREAS), 0
        try:
            while areas:
                goal += SHARE
                areas = [area for area in areas if self._bring_up_to(goal, area)]
        finally:
            print(self.summary(), flush=True)

    def _bring_up_to(self, goal: int, area: str) -> bool:
        """Adds photos until the area has that many. False means there is nothing more to do there in this run."""
        while True:
            try:
                more = self._add(goal, area)
            except BadToken:
                raise
            except Exception as error:  # whatever it is, the other areas shouldn't suffer
                self._problems[area] = str(error) if isinstance(error, MapillaryError) else f"{type(error).__name__}: {error}"
                _say(f"{title(area)}: {self._problems[area]}")
                if not self._source.answers():
                    self._wait_for_an_answer()
                    continue
                self._strikes[area] += 1
                if self._strikes[area] >= STRIKES:
                    _say(f"{title(area)}: leaving it for the next run")
                    return False
                self._sleep(60 * WAITS[self._strikes[area] - 1])
                return True
            self._problems.pop(area, None)
            self._strikes.pop(area, None)
            return more

    def _add(self, goal: int, area: str) -> bool:
        room = goal - self._store.counts().get(area, 0)
        if room <= 0:
            return True
        if area not in self._store.to_go(FRESH):
            self._list(area)
        todo = [photo for photo in self._store.waiting(area) if photo.id not in self._failed]
        now = todo[:room]
        if not now:
            return False

        fetch, progress = Fetch(self._source, self._thumb), show_progress(title(area), "added", "photos")
        done, started = 0, time.monotonic()
        failed: set[str] = set()
        for tried, photos, vectors in batches(now, lambda photo: fetch(photo.id), self._model):
            if photos:
                self._store.add(area, photos, vectors)
                self._added += len(photos)
                self._paces.append((time.monotonic() - started) / len(photos))
            started = time.monotonic()
            if fetch.silence():
                raise NoAnswer("Mapillary stopped answering")
            failed |= {photo.id for photo in tried} - {photo.id for photo in photos}
            done += len(photos)
            progress(done, len(now))
        self._failed |= failed
        _say(f"{title(area)}: {self._store.counts().get(area, 0):,} photos, {self._store.to_go()[area]:,} to go")
        return len(todo) > len(now)

    def _list(self, area: str) -> None:
        """Listing is slow, so the list is saved. Without the download addresses, because those expire."""
        found = self._source.photos(AREAS[area], self._thumb, show_progress(title(area)))
        wanted = [photo for photo in thin(p for p in found if not p.is_pano) if photo.thumb_url]
        # Mixed, so that the first few hundred come from the whole area and not from one corner.
        self._store.save_list(area, sorted(wanted, key=_mixed))

    def _wait_for_an_answer(self) -> None:
        for minutes in WAITS:
            _say(f"Mapillary isn't answering. Trying again in {_about(minutes)}")
            self._sleep(60 * minutes)
            if self._source.answers():
                return _say("Mapillary is answering again")
        raise MapillaryError("Mapillary hasn't answered for hours. Check your internet, then run the same command again to carry on.")

    def summary(self) -> str:
        photos, to_go = self._store.counts(), self._store.to_go()
        left = sum(to_go.values())
        lines = [f"\n{'Neighborhood':<16}{'Photos':>9}{'To go':>9}"]
        for area in AREAS:
            lines.append(f"{title(area):<16}{photos.get(area, 0):>9,}" + (f"{to_go[area]:>9,}" if area in to_go else f"{'?':>9}"))
        lines.append(f"{'Everywhere':<16}{sum(photos.values()):>9,}{left:>9,}" + ("" if len(to_go) >= len(AREAS) else " or more"))
        lines.append(f"\nAdded {self._added:,} photos in this run.")
        if not left and len(to_go) >= len(AREAS):
            lines.append("Every area is complete.")
        if left and self._paces:
            # The middle batch, so that a night with a long wait or a sleeping computer doesn't spoil the guess.
            lines.append(f"At this speed, the {left:,} photos to go would take about {_about(left * median(self._paces) / 60)}.")
        if self._failed:
            lines.append(f"{len(self._failed):,} photos couldn't be downloaded or read. The next run tries them again.")
        if self._problems:
            lines.append("Not finished because of an error. Run the same command again to carry on:")
            lines += [f"  {title(area)}: {problem}" for area, problem in self._problems.items()]
        if self._added:
            lines.append(f"To search the new photos, run: {self._sight} serve\nIf it is already open, stop it and start it again.")
            if self._store.other_ids(SECOND):
                lines.append(f"The blind test doesn't have the new photos yet. To add them, run: {self._sight} add-model")
        return "\n".join(lines)


def _mixed(photo: Photo) -> bytes:
    return sha256(photo.id.encode()).digest()


def _about(minutes: float) -> str:
    number, unit = (round(minutes / 60), "hour") if minutes >= 90 else (max(1, round(minutes)), "minute")
    return f"{number:,} {unit}" + ("" if number == 1 else "s")


def _say(text: str) -> None:
    """Starts with the time, so that the night can be read back in the morning."""
    print(f"\r{time.strftime('%H:%M')}  {text:<60}", flush=True)
