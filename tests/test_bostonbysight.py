import json
import sqlite3
import threading

import httpx
import numpy as np
import pytest

from bostonbysight import cli, mapillary
from bostonbysight.areas import AREAS, pieces, quarters
from bostonbysight.cli import add_model, build, token
from bostonbysight.compare import Comparison
from bostonbysight.mapillary import Mapillary, MapillaryError, Photo
from bostonbysight.score import report, report_both, score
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


class NewerModel(FakeModel):
    """Sees the same files, but with longer vectors, and takes trees for murals."""

    name = "newer"
    vectors = {"mural": [0.0, 1.0, 0.0], "tree": [1.0, 0.0, 0.0], "both": [0.6, 0.8, 0.0]}

    def words(self, text):
        return np.array({"mural": [1.0, 0.0, 0.0], "tree": [0.0, 1.0, 0.0]}[text], np.float32)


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


def test_more_like_this_skips_only_the_photo_it_started_from():
    store, model = filled_store()
    store.add("back-bay", [photo("m2")], model.photos([b"mural"]))
    search = Search(store, model)
    assert [r["id"] for r in search.like("m")] == ["m2", "b", "t"]
    assert [r["id"] for r in search.like("m2")] == ["m", "b", "t"]
    assert [r["id"] for r in search.like("m2", 1)] == ["m"]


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


# The blind test


def two_models(count=12, swapped=False):
    """Half murals, half trees, so that each model fills its top 10 in a different order."""
    store, first, second = Store(":memory:"), FakeModel(), NewerModel()
    if swapped:
        first, second = second, first
    files = [b"mural" if i < count // 2 else b"tree" for i in range(count)]
    photos = [photo(f"p{i}") for i in range(count)]
    store.use_model(first.name)
    store.add("back-bay", photos, first.photos(files))
    store.add_other(second.name, [p.id for p in photos], second.photos(files))
    return store, first, second


def test_both_top_10s_are_mixed_without_saying_which_model_found_what():
    answer = Comparison(*two_models()).ask("mural", {}, top=4)
    ids = [r["id"] for r in answer["results"]]
    assert set(ids) == {"p0", "p1", "p2", "p3", "p6", "p7", "p8", "p9"}
    assert answer["scores"] is None
    assert "score" not in answer["results"][0] and "fake" not in json.dumps(answer) and "newer" not in json.dumps(answer)
    # Swapping the models changes nothing, so the order can't give them away.
    assert Comparison(*two_models(swapped=True)).ask("mural", {}, top=4) == answer


def test_a_photo_both_models_found_is_asked_once_and_counts_for_both():
    store, first, second = two_models()
    comparison = Comparison(store, first, second)
    ids = [r["id"] for r in comparison.ask("mural", {})["results"]]
    assert sorted(ids) == sorted(f"p{i}" for i in range(12))
    marks = {id: int(id[1:]) < 6 for id in ids}
    last = marks.popitem()
    assert comparison.ask("mural", marks)["scores"] is None
    scores = comparison.ask("mural", marks | dict([last]))["scores"]
    assert scores == [{"model": "fake", "right": 6, "shown": 10}, {"model": "newer", "right": 4, "shown": 10}]


def test_photos_only_one_model_has_are_left_out():
    store, first, second = two_models()
    store.add("back-bay", [photo("new")], first.photos([b"mural"]))
    comparison = Comparison(store, first, second)
    assert (comparison.total, comparison.left_out) == (12, 1)
    assert "new" not in {r["id"] for r in comparison.ask("mural", {})["results"]}
    assert "1 photos are left out" in report_both(comparison, {})


def test_both_averages_cover_the_same_finished_searches():
    store, first, second = two_models()
    for i in range(12):
        store.label("mural", f"p{i}", i < 6)
    for i in range(6, 12):
        store.label("tree", f"p{i}", True)
    text = report_both(Comparison(store, first, second), store.labels())
    assert "over the same 1 finished searches" in text
    assert "60% right  fake" in text and "40% right  newer" in text
    assert "Not finished for both: tree" in text


def test_the_second_model_gets_the_same_photos_and_carries_on_where_it_stopped():
    store, _ = filled_store()
    asked = []

    def answer(request):
        id = request.url.path[1:]
        if request.url.host == "files.test":
            return httpx.Response(200, content=b"mural", request=request)
        asked.append(id)
        if id == "b":
            return httpx.Response(400, json={"error": {"message": "Object with ID 'b' does not exist"}})
        return httpx.Response(200, json={"thumb_256_url": f"https://files.test/{id}"})

    source, newer = Mapillary("t", httpx.MockTransport(answer), wait=0), NewerModel()
    store.add_other("newer", ["m"], newer.photos([b"mural"]))
    assert add_model(source, store, newer, "thumb_256_url") == 1
    assert sorted(asked) == ["b", "t"]
    assert store.other_ids("newer") == {"m", "t"} and store.ids() == {"m", "t", "b"}
    with pytest.raises(ValueError, match="nothing to compare"):
        add_model(source, store, FakeModel(), "thumb_256_url")


@pytest.mark.parametrize(("status", "words"), [(401, "didn't accept the token"), (503, "isn't answering")])
def test_adding_a_model_stops_when_nothing_works(status, words, monkeypatch):
    monkeypatch.setattr(cli, "BATCH", 2)
    store, _ = filled_store()
    source = Mapillary("t", httpx.MockTransport(lambda _: httpx.Response(status)), wait=0)
    with pytest.raises(MapillaryError, match=words):
        add_model(source, store, NewerModel(), "thumb_256_url")


def test_data_from_before_the_blind_test_still_works(tmp_path):
    path = tmp_path / "photos.db"
    old = sqlite3.connect(path)
    old.executescript("""
        create table photos (
          id text primary key, area text not null, lng real not null, lat real not null,
          captured_at integer not null, heading real not null, creator text not null, vector blob not null
        );
        create table about (key text primary key, value text not null);
        create table labels (
          query text not null, photo_id text not null, correct integer not null, primary key (query, photo_id)
        );
        insert into about values ('model', 'fake');
        insert into labels values ('mural', 'm', 1), ('mural', 't', 0);
    """)
    for id, vector in {"m": [1, 0], "t": [0, 1]}.items():
        row = (id, "back-bay", -71.08, 42.35, 1, 0.0, "ana", np.array(vector, np.float16).tobytes())
        old.execute("insert into photos values (?, ?, ?, ?, ?, ?, ?, ?)", row)
    old.commit()
    old.close()

    store, newer = Store(path), NewerModel()
    before = Search(store, FakeModel()).find("mural")
    assert [(r["id"], r["score"]) for r in before] == [("m", 1), ("t", 0)]
    store.add_other(newer.name, ["m", "t"], newer.photos([b"mural", b"tree"]))
    assert Search(store, FakeModel()).find("mural") == before
    scores = Comparison(store, FakeModel(), newer).ask("mural", store.labels()["mural"])["scores"]
    assert [s["right"] for s in scores] == [1, 1]


# The page


@pytest.fixture(params=["one model"])
def site(request):
    store, model = filled_store()
    comparison = None
    if request.param == "two models":
        newer = NewerModel()
        store.add_other(newer.name, ["m", "t", "b"], newer.photos([b"mural", b"tree", b"both"]))
        comparison = Comparison(store, model, newer)

    def answer(request):
        if request.url.host == "files.test":
            return httpx.Response(200, content=b"jpeg", request=request)
        return httpx.Response(200, json={"thumb_1024_url": "https://files.test/x"})

    server = make_server(Search(store, model), store, Mapillary("secret", httpx.MockTransport(answer)), 0, comparison)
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


def test_more_like_this_says_where_it_started_and_leaves_marks_alone(site):
    site.post("/api/label", json={"query": "mural", "id": "b", "correct": True})
    data = site.get("/api/like", params={"id": "t"}).json()
    assert (data["start"]["id"], data["start"]["creator"], data["total"]) == ("t", "ana", 3)
    assert [r["id"] for r in data["results"]] == ["b", "m"]
    assert "correct" not in data["results"][0]
    for path in ("/api/like?id=999", "/api/like"):
        assert "isn't among your photos" in site.get(path).json()["problem"]


def test_the_page_never_shows_the_token(site):
    for path in ("/", "/api/search?q=mural", "/api/like?id=m", "/photo/m"):
        assert b"secret" not in site.get(path).content


def test_only_known_photos_and_proper_marks_are_accepted(site):
    assert site.get("/photo/m").content == b"jpeg"
    assert site.get("/photo/999").status_code == 404
    assert site.get("/.env").status_code == 404
    good = {"query": "mural", "id": "m", "correct": True}
    for bad in ({**good, "id": "999"}, {**good, "correct": "yes"}, {**good, "query": ""}, {}, []):
        assert site.post("/api/label", json=bad).status_code == 400
    assert site.post("/api/label", content=json.dumps(good), headers={"Content-Type": "text/plain"}).status_code == 404


@pytest.mark.parametrize("site", ["two models"], indirect=True)
def test_the_blind_test_page_shows_two_scores_once_every_photo_is_marked(site):
    assert site.get("/compare").text == site.get("/").text
    # This mark comes from the normal page's search, and counts here too.
    site.post("/api/label", json={"query": "mural", "id": "m", "correct": True})
    data = site.get("/api/compare", params={"q": " Mural "}).json()
    assert (data["query"], data["total"], data["left_out"], data["scores"]) == ("mural", 3, 0, None)
    assert {r["id"]: r["correct"] for r in data["results"]} == {"m": True, "t": None, "b": None}
    for id in ("t", "b"):
        site.post("/api/label", json={"query": "mural", "id": id, "correct": False})
    done = site.get("/api/compare", params={"q": "mural"}).json()
    assert [r["id"] for r in done["results"]] == [r["id"] for r in data["results"]]
    assert [(s["model"], s["right"], s["shown"]) for s in done["scores"]] == [("fake", 1, 3), ("newer", 1, 3)]


def test_the_blind_test_says_what_to_do_without_a_second_model(site):
    assert "sight add-model" in site.get("/api/compare", params={"q": "mural"}).json()["problem"]
