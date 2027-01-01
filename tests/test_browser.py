"""Uses the page in a real browser, with stand-ins for the photos, the map and the model. Needs no internet."""

import threading

import httpx
import pytest

from bostonbysight.compare import Comparison
from bostonbysight.mapillary import Mapillary
from bostonbysight.search import Search
from bostonbysight.server import make_server
from bostonbysight.store import Store
from test_bostonbysight import FakeModel, NewerModel, photo

playwright = pytest.importorskip("playwright.sync_api", reason="The browser test needs Playwright: pip install -e .[dev]")

# A map that accepts everything and draws nothing.
MAP = "window.L = new Proxy(function () {}, { get: () => window.L, apply: () => window.L });"
KINDS = {"mural": b"\xff\x4b\x33", "both": b"\x8f\xd3\xff", "tree": b"\x22\x8b\x22"}


def picture(color):
    """The smallest image a browser will show: one dot, as a GIF."""
    return b"GIF89a\1\0\1\0\x80\0\0" + color + b"\0\0\0,\0\0\0\0\1\0\1\0\0\2\2D\1\0;"


@pytest.fixture(scope="module")
def browser():
    with playwright.sync_playwright() as p:
        try:
            browser = p.chromium.launch()
        except playwright.Error as error:
            if "Executable doesn't exist" not in str(error):
                raise
            pytest.skip("The browser test needs a browser: playwright install --only-shell chromium")
        yield browser
        browser.close()


@pytest.fixture
def page(browser):
    """A phone-sized page over 24 photos: mural-0 to mural-7, both-0 to both-7 and tree-0 to tree-7.

    The trees are in Jamaica Plain, and all the others in Back Bay.
    """
    store, model, newer = Store(":memory:"), FakeModel(), NewerModel()
    ids = [f"{kind}-{i}" for kind in KINDS for i in range(8)]
    files = [id.split("-")[0].encode() for id in ids]
    store.use_model(model.name)
    store.add("back-bay", [photo(id) for id in ids[:16]], model.photos(files[:16]))
    store.add("jamaica-plain", [photo(id) for id in ids[16:]], model.photos(files[16:]))
    store.add_other(newer.name, ids, newer.photos(files))

    def answer(request):
        id = request.url.path[1:]
        if request.url.host == "files.test":
            return httpx.Response(200, content=picture(KINDS[id.split("-")[0]]), request=request)
        return httpx.Response(200, json={"thumb_1024_url": f"https://files.test/{id}"})

    source = Mapillary("secret", httpx.MockTransport(answer))
    server = make_server(Search(store, model), store, source, 0, Comparison(store, model, newer))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    home = f"http://127.0.0.1:{server.server_port}"
    context = browser.new_context(base_url=home, viewport={"width": 390, "height": 844})
    context.add_init_script(MAP)
    context.route(lambda url: not url.startswith(home), lambda route: route.abort())
    page = context.new_page()
    page.set_default_timeout(10_000)
    problems = []
    page.on("pageerror", lambda error: problems.append(str(error)))
    yield page
    context.close()
    server.shutdown()
    server.server_close()
    assert problems == []


def more(page, number):
    return page.get_by_role("link", name=f"More like this, photo {number}", exact=True)


def shown(page):
    """The photos in the results, once they are there."""
    page.locator("#results li").first.wait_for()
    return [src.removeprefix("/photo/") for src in page.locator("#results img").evaluate_all("all => all.map((img) => img.getAttribute('src'))")]


def test_more_like_this_and_back_again(page):
    page.goto("/")
    page.get_by_role("textbox").fill("mural")
    page.get_by_role("button", name="Search").click()
    murals = shown(page)
    assert len(murals) == 24 and murals[19] == "tree-3"

    # Photo 20 is far down the page, and past the ones with a Yes and No.
    more(page, 20).scroll_into_view_if_needed()
    left_at = page.evaluate("scrollY")
    assert left_at > 1000
    more(page, 20).click()
    playwright.expect(page).to_have_url("/?like=tree-3")
    trees = shown(page)
    assert len(trees) == 23 and "tree-3" not in trees
    assert {id.split("-")[0] for id in trees[:7]} == {"tree"}
    playwright.expect(page.get_by_role("heading", name="More like this photo")).to_be_focused()
    start = page.locator("#start")
    playwright.expect(start.get_by_role("link", name="ana, ")).to_have_attribute("href", "https://www.mapillary.com/app/?pKey=tree-3")
    page.wait_for_function("document.querySelector('#start img').naturalWidth > 0")
    assert page.get_by_role("button", name="Yes").count() == 0

    # From there to another one, and all the way back.
    more(page, 1).click()
    playwright.expect(page).to_have_url(f"/?like={trees[0]}")
    assert trees[0] not in shown(page)
    page.go_back()
    playwright.expect(page).to_have_url("/?like=tree-3")
    playwright.expect(more(page, 1)).to_be_focused()
    assert shown(page) == trees
    page.go_back()
    playwright.expect(page).to_have_url("/?q=mural")
    playwright.expect(more(page, 20)).to_be_focused()
    assert shown(page) == murals
    assert page.evaluate("scrollY") == pytest.approx(left_at, abs=2)
    playwright.expect(page.get_by_role("textbox")).to_have_value("mural")
    page.go_forward()
    playwright.expect(page).to_have_url("/?like=tree-3")
    assert shown(page) == trees


def test_more_like_this_by_keyboard_after_a_reload_and_then_new_words(page):
    page.goto("/?q=mural")
    shown(page)
    more(page, 2).focus()
    page.keyboard.press("Enter")
    playwright.expect(page).to_have_url("/?like=mural-1")
    found = shown(page)
    page.reload()
    assert shown(page) == found
    # New words leave this page in the history, so Back comes here again.
    page.get_by_role("textbox").fill("tree")
    page.keyboard.press("Enter")
    playwright.expect(page).to_have_url("/?q=tree")
    assert shown(page)[0] == "tree-0"
    page.go_back()
    playwright.expect(page).to_have_url("/?like=mural-1")
    assert shown(page) == found


def test_a_neighborhood_stays_chosen_everywhere_you_go(page):
    page.goto("/?q=mural")
    shown(page)
    picker = page.get_by_role("combobox", name="Neighborhood")
    playwright.expect(picker.locator("option")).to_have_text(["Everywhere (24)", "Back Bay (16)", "Jamaica Plain (8)"])
    assert page.get_by_role("button", name="Yes").count() == 10

    # By keyboard, and the results change at once.
    picker.focus()
    page.keyboard.press("End")
    playwright.expect(page).to_have_url("/?q=mural&area=jamaica-plain")
    playwright.expect(page.get_by_text("8 photos in Jamaica Plain. To mark photos Yes or No, choose Everywhere.")).to_be_visible()
    playwright.expect(picker).to_be_focused()
    trees = [f"tree-{i}" for i in range(8)]
    assert shown(page) == trees
    assert page.get_by_role("button", name="Yes").count() == 0

    page.reload()
    assert shown(page) == trees
    playwright.expect(picker).to_have_value("jamaica-plain")

    # More like this keeps the neighborhood, and Back returns to it after another choice there.
    more(page, 3).click()
    playwright.expect(page).to_have_url("/?like=tree-2&area=jamaica-plain")
    playwright.expect(page.get_by_text("7 other photos in Jamaica Plain")).to_be_visible()
    assert shown(page) == [id for id in trees if id != "tree-2"]
    playwright.expect(picker).to_have_value("jamaica-plain")
    picker.select_option("back-bay")
    playwright.expect(page).to_have_url("/?like=tree-2&area=back-bay")
    playwright.expect(page.get_by_text("16 other photos in Back Bay")).to_be_visible()
    assert shown(page)[0] == "both-0" and len(shown(page)) == 16
    page.go_back()
    playwright.expect(page).to_have_url("/?q=mural&area=jamaica-plain")
    playwright.expect(more(page, 3)).to_be_focused()
    assert shown(page) == trees
    page.go_forward()
    playwright.expect(page).to_have_url("/?like=tree-2&area=back-bay")
    assert shown(page)[0] == "both-0"

    # New words stay in the neighborhood too, until Everywhere is chosen again.
    page.get_by_role("textbox").fill("tree")
    page.keyboard.press("Enter")
    playwright.expect(page).to_have_url("/?q=tree&area=back-bay")
    assert shown(page)[0] == "both-0"
    picker.select_option("")
    playwright.expect(page).to_have_url("/?q=tree")
    playwright.expect(page.get_by_role("button", name="Yes")).to_have_count(10)
    assert shown(page)[0] == "tree-0"


def test_a_neighborhood_can_be_chosen_before_any_words(page):
    page.goto("/")
    picker = page.get_by_role("combobox", name="Neighborhood")
    picker.select_option("back-bay")
    playwright.expect(page).to_have_url("/?area=back-bay")
    page.reload()
    playwright.expect(picker).to_have_value("back-bay")
    page.get_by_role("textbox").fill("tree")
    page.keyboard.press("Enter")
    playwright.expect(page).to_have_url("/?q=tree&area=back-bay")
    assert len(shown(page)) == 16


def test_an_unknown_neighborhood_gets_a_clear_message(page):
    page.goto("/?q=mural&area=atlantis")
    playwright.expect(page.get_by_text("None of your photos are from the neighborhood")).to_be_visible()
    picker = page.get_by_role("combobox", name="Neighborhood")
    playwright.expect(picker.locator("option:checked")).to_have_text("Unknown neighborhood (0)")
    picker.select_option("back-bay")
    assert len(shown(page)) == 16


def test_an_unknown_photo_gets_a_clear_message(page):
    page.goto("/?like=999")
    playwright.expect(page.get_by_text("isn't among your photos")).to_be_visible()
    assert page.locator("#results li").count() == 0


def test_the_blind_test_has_no_more_like_this_and_no_neighborhoods(page):
    page.goto("/compare?q=mural")
    assert len(shown(page)) > 10
    assert page.get_by_role("link", name="More like this").count() == 0
    assert page.get_by_role("combobox").count() == 0
