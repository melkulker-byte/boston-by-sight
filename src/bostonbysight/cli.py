import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .areas import AREAS
from .mapillary import Mapillary, MapillaryError, Photo
from .model import DEFAULT, Clip, Model
from .store import Store
from .thin import thin

BATCH = 32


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


def data_file(model: str) -> str:
    """Each model gets its own file, because vectors from different models can't be compared."""
    return f"data/{model.replace('/', '-')}.db"


def show_progress(area: str):
    """Rewrites one line, so that a slow answer never looks like a stuck program."""

    def show(done: int, total: int) -> None:
        line = f"{area}: checked {done} of {total} pieces" if done < total else ""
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
    with ThreadPoolExecutor(8) as pool:
        for start in range(0, len(todo), BATCH):
            batch = todo[start : start + BATCH]
            good = [(p, file) for p, file in zip(batch, pool.map(lambda p: _download(source, p), batch), strict=True) if file]
            if good:
                photos, files = zip(*good, strict=True)
                store.add(area, photos, model.photos(files))
                done += len(good)
            print(f"\r{done:,} of {len(todo):,}", end="", flush=True)
    print(f"\nAdded {done:,} photos." + (f" {len(todo) - done:,} couldn't be downloaded." if done < len(todo) else ""))
    return done


def _download(source: Mapillary, photo: Photo) -> bytes | None:
    """One broken photo shouldn't stop the other thousands."""
    import httpx

    try:
        return source.download(photo.thumb_url)
    except (MapillaryError, httpx.HTTPStatusError):
        return None


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="sight", description="Search Boston's streets by what you want to see.")
    parser.add_argument("--data", help="where the photo data is kept. Each model has its own file if left out")
    parser.add_argument("--model", default=DEFAULT, help="an open_clip model, as name/weights")
    commands = parser.add_subparsers(dest="command", required=True)

    c = commands.add_parser("coverage", help="count the photos in each area")
    c.add_argument("areas", nargs="*", metavar="area", help=f"any of: {', '.join(AREAS)}. All of them if left out")
    b = commands.add_parser("build", help="download and process an area's photos")
    b.add_argument("area", choices=AREAS)
    b.add_argument("--limit", type=int, help="stop after this many photos")
    b.add_argument("--size", choices=["256", "1024"], default="1024", help="photo width; 256 is faster, and enough for small models")
    f = commands.add_parser("find", help="search from the command line")
    f.add_argument("words", nargs="+")
    s = commands.add_parser("serve", help="open the search page")
    s.add_argument("--port", type=int, default=8000)
    commands.add_parser("score", help="show how often the top 10 are right")
    args = parser.parse_args(argv)
    args.data = args.data or data_file(args.model)

    try:
        if args.command == "coverage":
            if unknown := set(args.areas) - set(AREAS):
                parser.error(f"unknown area: {', '.join(sorted(unknown))}")
            coverage(Mapillary(token()), args.areas or list(AREAS))
        elif args.command == "build":
            build(Mapillary(token()), Store(args.data), Clip(args.model), args.area, args.limit, f"thumb_{args.size}_url")
        else:
            from .search import Search

            store = Store(args.data)
            search = Search(store, Clip(args.model))
            if not search.photos:
                sys.exit("There are no photos yet. Start with: sight build back-bay --limit 500")
            if args.command == "find":
                for photo in search.find(" ".join(args.words), 10):
                    print(f"{photo['score']:.3f}  https://www.mapillary.com/app/?pKey={photo['id']}")
            elif args.command == "score":
                from .score import report, score

                print(report(score(search, store.labels())))
            else:
                from .server import serve

                serve(search, store, Mapillary(token()), args.port)
    except (MapillaryError, ValueError) as error:
        sys.exit(str(error))
    except KeyboardInterrupt:
        sys.exit("\nStopped. Run the same command again to carry on.")
