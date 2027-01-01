import argparse
import os
import sys
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np

from .areas import AREAS
from .mapillary import Mapillary, MapillaryError, NoAnswer, Photo, Refused
from .model import DEFAULT, SECOND, Clip, Model, Unreadable
from .store import Store
from .thin import thin

BATCH = 32
NO_PHOTOS = "There are no photos yet. Start with: sight build back-bay --limit 500"


def token() -> str:
    """From the environment, or else from the .env file."""
    if value := os.environ.get("MAPILLARY_TOKEN"):
        return value.strip()
    env = Path(".env")
    for line in env.read_text(encoding="utf-8-sig").splitlines() if env.exists() else []:
        key, _, value = line.partition("=")
        if key.strip() == "MAPILLARY_TOKEN":
            return value.strip().strip("\"'")
    return ""


def show_progress(area: str, verb: str = "checked", things: str = "pieces"):
    """Rewrites one line, so that a slow answer never looks like a stuck program."""

    def show(done: int, total: int) -> None:
        line = f"{area}: {verb} {done:,} of {total:,} {things}" if done < total else ""
        print(f"\r{line:<60}", end="" if line else "\r", file=sys.stderr, flush=True)

    return show


def coverage(source: Mapillary, areas: list[str]) -> None:
    print(f"{'Area':<16}{'Photos':>9}{'360 photos':>12}{'Worth keeping':>15}")
    for area in areas:
        photos = list(source.photos(AREAS[area], progress=show_progress(area)))
        flat = [p for p in photos if not p.is_pano]
        print(f"{area:<16}{len(photos):>9,}{len(photos) - len(flat):>12,}{len(thin(flat)):>15,}", flush=True)


def build(source: Mapillary, store: Store, model: Model, area: str, limit: int | None, thumb: str) -> int:
    """Adds an area's photos to the store. It can be stopped and started again: finished photos are skipped."""
    store.use_model(model.name)
    print(f"Looking for photos in {area}...", flush=True)
    # 360-degree photos are stretched flat, which the model hasn't learned to read. Skipped for now.
    wanted = thin(p for p in source.photos(AREAS[area], thumb, show_progress(area)) if not p.is_pano)
    have = store.ids()
    todo = [p for p in wanted if p.id not in have and p.thumb_url][:limit]
    print(f"{len(wanted):,} photos worth keeping, {len(todo):,} to do now", flush=True)

    done = 0
    for _, photos, vectors in batches(todo, lambda p: _download(source, p), model):
        if photos:
            store.add(area, photos, vectors)
            done += len(photos)
        print(f"\r{done:,} of {len(todo):,}", end="", flush=True)
    print(f"\nAdded {done:,} photos." + (f" {len(todo) - done:,} couldn't be downloaded or read." if done < len(todo) else ""))
    return done


def add_model(source: Mapillary, store: Store, model: Model, thumb: str) -> int:
    """Shows the photos already in the store to a second model. Like build, it can be stopped and started again."""
    if model.name == store.main_model():
        raise ValueError(f"These photos already use {model.name}, so there is nothing to compare it with.")
    have = store.other_ids(model.name)
    photos = store.ids()
    todo = sorted(photos - have)
    print(f"{len(photos):,} photos here, {len(todo):,} to do now", flush=True)

    fetch = Fetch(source, thumb)
    done = 0
    for _, ids, vectors in batches(todo, fetch, model):
        if ids:
            store.add_other(model.name, ids, vectors)
            done += len(ids)
        print(f"\r{done:,} of {len(todo):,}", end="", flush=True)
        if fetch.silence():
            raise MapillaryError("\nMapillary isn't answering. Check your internet, then run the same command again to carry on.")
    print(f"\nThe second model now has {len(have) + done:,} of {len(photos):,} photos.")
    if done < len(todo):
        print(f"{len(todo) - done:,} couldn't be downloaded or read. The blind test leaves them out for both models.")
    return done


class Fetch:
    """Downloads photos by their id, and notices when Mapillary stops answering."""

    def __init__(self, source: Mapillary, thumb: str):
        self._source, self._thumb = source, thumb
        self._unanswered: list[str] = []  # in a row, with nothing working in between

    def __call__(self, photo_id: str) -> bytes | None:
        try:
            url = self._source.thumb_url(photo_id, self._thumb)
            file = self._source.download(url) if url else None
        except NoAnswer:
            self._unanswered.append(photo_id)
            return None
        except (Refused, httpx.HTTPStatusError):
            file = None
        self._unanswered.clear()
        return file

    def silence(self) -> bool:
        return len(self._unanswered) >= BATCH


def batches(todo: list, fetch: Callable[..., bytes | None], model: Model) -> Iterator[tuple[list, list, np.ndarray]]:
    """Downloads a few at a time, and gives back what it tried, what worked, and the vectors of what worked."""
    with ThreadPoolExecutor(8) as pool:
        for start in range(0, len(todo), BATCH):
            batch = todo[start : start + BATCH]
            good = [(item, file) for item, file in zip(batch, pool.map(fetch, batch), strict=True) if file]
            yield batch, *_look(model, good)


def _look(model: Model, good: list[tuple[object, bytes]]) -> tuple[list, np.ndarray]:
    """One file that isn't a picture shouldn't cost the others in its batch."""
    if not good:
        return [], np.zeros((0, 0), np.float32)
    try:
        return [item for item, _ in good], model.photos([file for _, file in good])
    except Unreadable:
        if len(good) == 1:
            return [], np.zeros((0, 0), np.float32)
    worked = [found for one in good if (found := _look(model, [one]))[0]]
    return [items[0] for items, _ in worked], np.array([vectors[0] for _, vectors in worked])


def _download(source: Mapillary, photo: Photo) -> bytes | None:
    """One broken photo shouldn't stop the other thousands."""
    try:
        return source.download(photo.thumb_url)
    except (MapillaryError, httpx.HTTPStatusError):
        return None


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="sight", description="Search Boston's streets by what you want to see.")
    parser.add_argument("--data", default="data/photos.db", help="where the photo data is kept")
    parser.add_argument("--model", default=DEFAULT, help="an open_clip model, as name/weights")
    commands = parser.add_subparsers(dest="command", required=True)

    c = commands.add_parser("coverage", help="count the photos in each area")
    c.add_argument("areas", nargs="*", metavar="area", help=f"any of: {', '.join(AREAS)}. All of them if left out")
    b = commands.add_parser("build", help="download and process an area's photos")
    b.add_argument("area", choices=AREAS)
    b.add_argument("--limit", type=int, help="stop after this many photos")
    b.add_argument("--size", choices=["256", "1024"], default="256", help="photo width; 1024 is slower and sharper")
    e = commands.add_parser("build-all", help="add every area, a fair share of each first. Made to run overnight")
    e.add_argument("--size", choices=["256", "1024"], default="256", help="photo width; use the same as for build")
    a = commands.add_parser("add-model", help="show the same photos to a second model, for the blind test")
    a.add_argument("--size", choices=["256", "1024"], default="256", help="photo width; use the same as for build")
    f = commands.add_parser("find", help="search from the command line")
    f.add_argument("words", nargs="+")
    s = commands.add_parser("serve", help="open the search page")
    s.add_argument("--port", type=int, default=8000)
    commands.add_parser("score", help="show how often the top 10 are right")
    args = parser.parse_args(argv)

    try:
        if args.command == "coverage":
            if unknown := set(args.areas) - set(AREAS):
                parser.error(f"unknown area: {', '.join(sorted(unknown))}")
            coverage(Mapillary(token()), args.areas or list(AREAS))
        elif args.command == "build":
            build(Mapillary(token()), Store(args.data), Clip(args.model), args.area, args.limit, f"thumb_{args.size}_url")
        elif args.command == "build-all":
            from .city import Night

            source = Mapillary(token())
            source.answers()  # so that a bad token shows before the slow part
            Night(source, Store(args.data), Clip(args.model), f"thumb_{args.size}_url").run()
        elif args.command == "add-model":
            store = Store(args.data)
            if not store.ids():
                sys.exit(NO_PHOTOS)
            add_model(Mapillary(token()), store, Clip(SECOND), f"thumb_{args.size}_url")
            print("To compare the two models, run: sight serve, then open http://localhost:8000/compare")
        else:
            from .compare import Comparison
            from .search import Search

            store = Store(args.data)
            model = Clip(args.model)
            search = Search(store, model)
            if not search.photos:
                sys.exit(NO_PHOTOS)
            if args.command == "find":
                for photo in search.find(" ".join(args.words), 10):
                    print(f"{photo['score']:.3f}  https://www.mapillary.com/app/?pKey={photo['id']}")
                return
            # Two models are slow to load, so the second one waits until it's needed.
            comparison = Comparison(store, model, Clip(SECOND)) if store.other_ids(SECOND) else None
            if args.command == "score":
                from .score import report, report_both, score

                print(report(score(search, store.labels())))
                if comparison:
                    print("\n" + report_both(comparison, store.labels()))
            else:
                from .server import serve

                serve(search, store, Mapillary(token()), args.port, comparison)
    except (MapillaryError, ValueError) as error:
        sys.exit(str(error))
    except ImportError as error:
        sys.exit(f"{error}\nA package is missing. Run this first: pip install -e .[dev]")
    except KeyboardInterrupt:
        sys.exit("\nStopped. Run the same command again to carry on.")
