import json
import threading

import httpx
import numpy as np
import pytest

from bostonbysight import mapillary
from bostonbysight.areas import AREAS, pieces, quarters
from bostonbysight.cli import build, token
from bostonbysight.mapillary import Mapillary, MapillaryError, Photo
from bostonbysight.score import report, score
from bostonbysight.search import Search
from bostonbysight.server import make_server
from bostonbysight.store import Store
from bostonbysight.thin import thin

BOX = AREAS["back-bay"]
SMALL = (-71.0820, 42.3490, -71.0800, 42.3510)


def photo(id="1", lng=-71.08, lat=42.35, captured_at=1, heading=0.0, **more):
    return Photo(id, lng, lat, captured_at, heading, more.get("is_pano", False), "ana", more.get("thumb_url", f"https://files.test/{id}"))


def raw(id, lng=-71.08, lat=42.35, **more):
    return {"id": id, "geometry": {"coordinates": [lng, lat]}, "thumb_256_url": f"https://files.test/{id}", **more}


class FakeModel:
    """Knows two things: murals point one way, trees the other. A photo's file says what it shows."""

    name = "fake"
    vectors = {"mural": [1.0, 0.0], "tree": [0.0, 1.0], "both": [0.6, 0.8]}

    def photos(self, files):
        return np.array([self.vectors[file.decode()] for file in files], np.float32)

    def words(self, text):
        return np.array(self.vectors[text], np.float32)


def filled_store():
    store, model = Store(":memory:"), FakeModel()
    store.use_model(model.name)
    store.add("back-bay", [photo("m"), photo("t"), photo("b")], model.photos([b"mural", b"tree", b"both"]))
    return store, model


# Mapillary


def test_the_token_goes_to_the_api_and_never_to_the_photo_server():
    seen = {}

    def answer(request):
        seen[request.url.host] = request.headers.get("authorization")
        return httpx.Response(200, json={"data": []}, request=request)

    source = Mapillary("secret", httpx.MockTransport(answer))
    list(source.photos(BOX))
    source.download("https://files.test/1")
    assert seen == {"graph.mapillary.com": "OAuth secret", "files.test": None}


def test_a_full_answer_is_split_into_smaller_boxes_without_repeats(monkeypatch):
    monkeypatch.setattr(mapillary, "LIMIT", 2)
    places = {"a": (-71.0885, 42.3470), "b": (-71.0884, 42.3471), "c": (-71.0710, 42.3555)}

    def answer(request):
        w, s, e, n = map(float, request.url.params["bbox"].split(","))
        inside = [raw(i, x, y) for i, (x, y) in places.items() if w <= x <= e and s <= y <= n]
        return httpx.Response(200, json={"data": inside[:2]})

    found = [p.id for p in Mapillary("t", httpx.MockTransport(answer)).photos(BOX)]
    assert sorted(found) == ["a", "b", "c"]


def test_corrected_places_win_and_missing_details_are_fine():
    better = {"coordinates": [-71.0, 42.0]}
    p = mapillary.parse(raw("1", computed_geometry=better, computed_compass_angle=370), "thumb_256_url")
    assert (p.lng, p.lat, p.heading, p.creator) == (-71.0, 42.0, 10, "")
    assert mapillary.parse({"id": "2"}, "thumb_256_url") is None


def test_busy_answers_are_tried_again():
    answers = iter([httpx.Response(429), httpx.Response(200, json={"data": [raw("1")]})])
    source = Mapillary("t", httpx.MockTransport(lambda _: next(answers)), wait=0)
    assert [p.id for p in source.photos(SMALL)] == ["1"]


@pytest.mark.parametrize("too_long", ["error", "silence"])
def test_boxes_that_take_too_long_are_split(too_long):
    def answer(request):
        w, s, e, n = map(float, request.url.params["bbox"].split(","))
        if e - w > 0.0011:
            if too_long == "silence":
                raise httpx.ReadTimeout("slow")
            return httpx.Response(500, json={"error": {"message": "Please reduce the amount of data you're asking for"}})
        return httpx.Response(200, json={"data": [raw(f"{w},{s}")]})

    steps = []
    source = Mapillary("t", httpx.MockTransport(answer), wait=0)
    found = list(source.photos(SMALL, progress=lambda done, total: steps.append((done, total))))
    assert len(found) == 4
    assert steps[0] == (0, 1) and steps[-1] == (5, 5)


@pytest.mark.parametrize(
    ("status", "message", "words"),
    [
        (401, "", "didn't accept the token"),
        (400, "Invalid OAuth access token", "didn't accept the token"),
        (400, "Bad bbox", "Bad bbox"),
        (503, "", "isn't answering"),
        (500, "Timeout", "isn't answering"),
    ],
)
def test_problems_say_what_to_do(status, message, words):
    broken = httpx.MockTransport(lambda _: httpx.Response(status, json={"error": {"message": message}}))
    with pytest.raises(MapillaryError, match=words):
        list(Mapillary("t", broken, wait=0).photos(BOX))


def test_the_token_is_read_from_the_env_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("MAPILLARY_TOKEN", raising=False)
    assert token() == ""
    (tmp_path / ".env").write_text("# note\nMAPILLARY_TOKEN= 'abc|123=' \n", encoding="utf-8-sig")
    assert token() == "abc|123="


# Choosing photos


def test_every_area_is_a_small_enough_box_around_boston():
    for west, south, east, north in AREAS.values():
        assert -71.2 < west < east < -70.95 and 42.2 < south < north < 42.45
        assert (east - west) * (north - south) < 0.01  # Mapillary's limit
    assert len(quarters(BOX)) == 4


def test_a_grid_covers_the_whole_box():
    grid = pieces(BOX, 0.0025)
    assert len(grid) == 8 * 4
    assert (grid[0][:2], grid[-1][2:]) == (pytest.approx(BOX[:2]), pytest.approx(BOX[2:]))
    assert sum((e - w) * (n - s) for w, s, e, n in grid) == pytest.approx((BOX[2] - BOX[0]) * (BOX[3] - BOX[1]))


def test_thinning_keeps_the_newest_photo_of_each_view():
    old, new = photo("old", captured_at=1), photo("new", captured_at=2)
    other_way = photo("back", heading=180)
    far = photo("far", lat=42.351)
    assert {p.id for p in thin([old, new, other_way, far])} == {"new", "back", "far"}


def test_north_is_one_direction_on_both_sides_of_zero():
    assert len(thin([photo("a", heading=358), photo("b", heading=2)])) == 1


def test_building_skips_360_photos_broken_files_and_finished_work():
    found = [raw("good", compass_angle=0), raw("pano", compass_angle=90, is_pano=True), raw("broken", compass_angle=180)]
    downloads = []

    def answer(request):
        if request.url.host != "files.test":
            return httpx.Response(200, json={"data": found})
        downloads.append(request.url.path)
        return httpx.Response(404 if request.url.path == "/broken" else 200, content=b"mural", request=request)

    source, store = Mapillary("t", httpx.MockTransport(answer), wait=0), Store(":memory:")
    assert build(source, store, FakeModel(), "back-bay", None, "thumb_256_url") == 1
    assert store.ids() == {"good"}
    downloads.clear()
    assert build(source, store, FakeModel(), "back-bay", None, "thumb_256_url") == 0
    assert "/good" not in downloads


# Searching


def test_the_closest_photos_come_first():
    store, model = filled_store()
    results = Search(store, model).find("mural")
    assert [r["id"] for r in results] == ["m", "b", "t"]
    assert results[0]["score"] == 1 and results[0]["area"] == "back-bay"
    assert len(Search(store, model).find("tree", 1)) == 1


def test_an_empty_store_finds_nothing():
    assert Search(Store(":memory:"), FakeModel()).find("mural") == []


def test_two_models_never_share_a_store():
    store, model = filled_store()
    model.name = "other"
    with pytest.raises(ValueError, match="made with fake"):
        Search(store, model)


# Scoring


def test_only_fully_checked_searches_count():
    store, model = filled_store()
    search = Search(store, model)
    for id, right in {"m": True, "b": True, "t": False}.items():
        store.label("mural", id, right)
    store.label("tree", "t", True)
    text = report(score(search, store.labels()))
    assert "mural: 2 of 3 right" in text
    assert "tree: 2 of the top 3 still to check" in text
    assert "1 finished searches: 67%" in text


def test_a_mark_can_be_changed_and_removed():
    store, _ = filled_store()
    store.label("mural", "m", True)
    store.label("mural", "m", False)
    assert store.labels() == {"mural": {"m": False}}
    store.label("mural", "m", None)
    assert store.labels() == {}


# The page


@pytest.fixture
def site():
    store, model = filled_store()

    def answer(request):
        if request.url.host == "files.test":
            return httpx.Response(200, content=b"jpeg", request=request)
        return httpx.Response(200, json={"thumb_1024_url": "https://files.test/x"})

    server = make_server(Search(store, model), store, Mapillary("secret", httpx.MockTransport(answer)), 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    with httpx.Client(base_url=f"http://127.0.0.1:{server.server_port}", trust_env=False) as client:
        yield client
    server.shutdown()
    server.server_close()


def test_the_page_searches_and_remembers_marks(site):
    assert "What do you want to see in Boston?" in site.get("/").text
    data = site.get("/api/search", params={"q": "  MURAL "}).json()
    assert data["query"] == "mural" and data["total"] == 3
    assert data["results"][0]["id"] == "m" and data["results"][0]["correct"] is None
    assert site.post("/api/label", json={"query": "mural", "id": "m", "correct": True}).status_code == 200
    assert site.get("/api/search", params={"q": "mural"}).json()["results"][0]["correct"] is True


def test_the_page_never_shows_the_token(site):
    for path in ("/", "/api/search?q=mural", "/photo/m"):
        assert b"secret" not in site.get(path).content


def test_only_known_photos_and_proper_marks_are_accepted(site):
    assert site.get("/photo/m").content == b"jpeg"
    assert site.get("/photo/999").status_code == 404
    assert site.get("/.env").status_code == 404
    good = {"query": "mural", "id": "m", "correct": True}
    for bad in ({**good, "id": "999"}, {**good, "correct": "yes"}, {**good, "query": ""}, {}, []):
        assert site.post("/api/label", json=bad).status_code == 400
    assert site.post("/api/label", content=json.dumps(good), headers={"Content-Type": "text/plain"}).status_code == 404


def test_broken_vectors_are_refused():
    from bostonbysight.model import _unit

    with pytest.raises(ValueError, match="broken numbers"):
        _unit(np.array([[1.0, float("nan")]]))


def test_each_model_gets_its_own_file():
    from bostonbysight.cli import data_file

    assert data_file("A/b") == "data/A-b.db" != data_file("A/c")
