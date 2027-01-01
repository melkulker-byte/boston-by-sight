"""The search page, for use on your own computer. Only this computer can reach it."""

import json
from functools import lru_cache
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from threading import Lock
from urllib.parse import parse_qs, urlsplit

import httpx

from .areas import title
from .compare import Comparison
from .mapillary import Mapillary, MapillaryError
from .search import Search
from .store import Store

MAX_QUERY = 200
NOT_HERE = "None of your photos are from the neighborhood in this address. Pick another one above."


def make_server(
    search: Search, store: Store, source: Mapillary, port: int, comparison: Comparison | None = None
) -> ThreadingHTTPServer:
    page = (files("bostonbysight") / "web" / "index.html").read_bytes()
    lock = Lock()  # the model and the database take one request at a time
    known = {photo["id"]: photo for photo in search.photos}

    @lru_cache(maxsize=2000)
    def photo_file(photo_id: str) -> bytes:
        return source.download(source.thumb_url(photo_id))

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            url = urlsplit(self.path)
            if url.path in ("/", "/compare"):
                self._send(page, "text/html; charset=utf-8")
            elif url.path == "/api/search":
                query, area = self._query(url.query), self._area(url.query)
                if area and area not in search.areas:
                    return self._json({"problem": NOT_HERE})
                with lock:
                    results = search.find(query, area=area) if query else []
                    marks = store.labels().get(query, {})
                self._json({"query": query, **self._where(area),
                            "results": [{**r, "correct": marks.get(r["id"])} for r in results]})
            elif url.path == "/api/like":
                area = self._area(url.query)
                if area and area not in search.areas:
                    return self._json({"problem": NOT_HERE})
                start = known.get(parse_qs(url.query).get("id", [""])[0])
                if not start:
                    return self._json({"problem": "The photo in this address isn't among your photos. Pick something to look for instead."})
                # No marks here: a mark says whether a photo shows some words, and this search has none.
                self._json({"start": start, **self._where(area), "results": search.like(start["id"], area=area)})
            elif url.path == "/api/areas":
                areas = [{"id": area, "name": title(area), "count": count} for area, count in search.areas.items()]
                self._json({"total": len(search.photos), "areas": areas})
            elif url.path == "/api/compare":
                query = self._query(url.query)
                if not comparison:
                    return self._json({"problem": "The second model isn't here yet. Stop the program, run: sight add-model, then start it again."})
                with lock:
                    answer = comparison.ask(query, store.labels().get(query, {})) if query else {"results": [], "scores": None}
                self._json({"query": query, "total": comparison.total, "left_out": comparison.left_out, **answer})
            elif url.path.startswith("/photo/") and (photo_id := url.path.removeprefix("/photo/")) in known:
                try:
                    self._send(photo_file(photo_id), "image/jpeg", cache=True)
                except (MapillaryError, httpx.HTTPError):
                    self.send_error(HTTPStatus.BAD_GATEWAY)
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            # Asking for JSON stops other websites from quietly sending labels here.
            if self.path != "/api/label" or self.headers.get_content_type() != "application/json":
                return self.send_error(HTTPStatus.NOT_FOUND)
            try:
                body = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length", 0)), 10_000)))
                query, photo_id, correct = body["query"], body["id"], body["correct"]
                if not (isinstance(query, str) and query and photo_id in known and correct in (True, False, None)):
                    raise ValueError
            except (ValueError, KeyError, TypeError):
                return self.send_error(HTTPStatus.BAD_REQUEST)
            with lock:
                store.label(query, photo_id, correct)
            self._json({"ok": True})

        def _query(self, text: str) -> str:
            return " ".join(parse_qs(text).get("q", [""])[0].split())[:MAX_QUERY].lower()

        def _area(self, text: str) -> str:
            return parse_qs(text).get("area", [""])[0]

        def _where(self, area: str) -> dict:
            """What was searched, in the words and numbers of the page's note."""
            return {"area": title(area), "total": search.areas[area] if area else len(search.photos)}

        def _json(self, value: object) -> None:
            self._send(json.dumps(value).encode(), "application/json")

        def _send(self, body: bytes, kind: str, cache: bool = False) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "max-age=86400" if cache else "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_: object) -> None:
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def serve(search: Search, store: Store, source: Mapillary, port: int, comparison: Comparison | None = None) -> None:
    server = make_server(search, store, source, port, comparison)
    print(f"{len(search.photos):,} photos ready. Open http://localhost:{port} (Ctrl+C to stop)", flush=True)
    if comparison:
        print(f"The blind test is at http://localhost:{port}/compare", flush=True)
    server.serve_forever()
