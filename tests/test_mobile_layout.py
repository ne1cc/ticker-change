"""Mobile layout ratchet: real browsers, phone viewports, seeded offline data.

Intent: every route must satisfy four rules (overflow, tap size, text size,
sticky header). tests/mobile_known.py lists tolerated violations; a NEW
violation fails, and so does a stale entry whose violation is gone, so the
list can only shrink.
Contract: skips (never fails) when Playwright, its browsers or the CDNs
(Tailwind/ECharts) are unavailable.
Limits: data is synthetic; real-data tables/charts are covered by the manual
check in the PR test plan, not here.
"""
import os
import tempfile
import unittest.mock as mock

import pytest

import db
import news
from tests.mobile_known import KNOWN
from tests.mobile_support import AUDIT_JS, cdn_reachable, seed_universe, serve

sync_api = pytest.importorskip("playwright.sync_api")

T1 = ["/", "/brief/AAA", "/stock?ticker=AAA", "/news?ticker=AAA", "/glossary"]
T2 = ["/analytics?ticker=AAA", "/positioning?ticker=AAA", "/heatmap", "/radar",
      "/strategies?ticker=AAA", "/ai-summary?ticker=AAA", "/methodology", "/settings"]
T3 = ["/options?ticker=AAA", "/live?ticker=AAA", "/signal-lab"]
ALL = T1 + T2 + T3
PHONES = {"android-360": {"width": 360, "height": 740},
          "iphone-390": {"width": 390, "height": 844}}
RULES = ("overflow", "tap", "font", "sticky")
# Excel is the default theme; light/dark are opted into via localStorage
# (same keys the base.html theme-init script reads).
THEME_JS = {"excel": "",
            "light": "localStorage.setItem('theme','light');"
                     "localStorage.setItem('theme_default_set_excel','true');",
            "dark": "localStorage.setItem('theme','dark');"
                    "localStorage.setItem('theme_default_set_excel','true');"}


_OBSERVED: set = set()  # (route, theme, rule) seen failing in any engine/viewport
_RAN: set = set()       # cases executed this session (for the stale-entry check)


def _news_feed():
    """Healthy offline feed so /news renders its article table (no API key needed)."""
    feed = news._result("AAA", "ok")
    feed.update(listing=dict(id="AAA|NYSE|us", symbol="AAA", exchange="NYSE",
                             country="us", name="AAA Corp"),
                articles=[dict(title="AAA reports a very long headline that must wrap on a phone "
                                     f"without pushing the page wider {i}",
                               source="publisher.example", url="https://publisher.example/s",
                               published_at="2026-10-12T11:00:00Z") for i in range(8)])
    return feed


def _cases():
    cases = []
    for route in ALL:
        cases += [("chromium", "android-360", "excel", route),
                  ("chromium", "iphone-390", "excel", route),
                  ("webkit", "iphone-390", "excel", route)]
    for route in T1:
        for theme in ("light", "dark"):
            cases += [("chromium", "iphone-390", theme, route),
                      ("webkit", "iphone-390", theme, route)]
    return cases


@pytest.fixture(scope="module")
def base_url():
    if not cdn_reachable():
        pytest.skip("Tailwind/ECharts CDNs unreachable; mobile layout suite needs them")
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    orig = db.DB_PATH
    db.DB_PATH = path
    db.init_db()
    prior_pw = os.environ.get("SETTINGS_PASSWORD")
    os.environ["SETTINGS_PASSWORD"] = "mobile-test"
    import app as app_module
    patches = [mock.patch.object(app_module, "_fetch_yfinance_with_retry", return_value=None),
               mock.patch.object(app_module, "_warm_brief_universe"),
               mock.patch("news.get_feed", return_value=_news_feed())]
    for p in patches:
        p.start()
    seed_universe(app_module)
    server, url = serve(app_module)
    yield url
    server.shutdown()
    for p in patches:
        p.stop()
    db.DB_PATH = orig
    os.remove(path)
    if prior_pw is None:
        os.environ.pop("SETTINGS_PASSWORD", None)
    else:
        os.environ["SETTINGS_PASSWORD"] = prior_pw


@pytest.fixture(scope="module")
def browsers():
    """One launched browser per engine for the whole module; skip if not installed."""
    launched = {}
    with sync_api.sync_playwright() as pw:
        def get(engine):
            if engine not in launched:
                try:
                    launched[engine] = getattr(pw, engine).launch()
                except Exception as exc:  # binary not installed
                    pytest.skip(f"{engine} not installed: {exc}")
            return launched[engine]
        yield get
        for b in launched.values():
            b.close()


def _phone_page(browser, vp, theme="excel"):
    ctx = browser.new_context(viewport=PHONES[vp], is_mobile=True, has_touch=True,
                              device_scale_factor=3,
                              http_credentials={"username": "admin", "password": "mobile-test"})
    ctx.add_init_script(THEME_JS[theme])
    return ctx, ctx.new_page()


@pytest.mark.parametrize("engine,vp,theme,route", _cases())
def test_route_meets_mobile_rules(browsers, base_url, engine, vp, theme, route):
    ctx, page = _phone_page(browsers(engine), vp, theme)
    try:
        resp = page.goto(base_url + route, wait_until="networkidle")
        assert resp.status == 200, f"{route} -> {resp.status}"
        page.wait_for_timeout(400)  # let theme transition + charts settle
        result = page.evaluate(AUDIT_JS)
    finally:
        ctx.close()

    failing = {r for r in RULES if result[r]}
    _OBSERVED.update((route, theme, r) for r in failing)
    _RAN.add((engine, vp, theme, route))
    new = {r for r in failing if (route, theme, r) not in KNOWN}
    detail = {r: (result[r][:8] if isinstance(result[r], list) else result[r]) for r in failing}
    assert not new, f"new violations on {route} [{engine}/{vp}/{theme}]: {detail}"


def test_known_has_no_stale_entries():
    """KNOWN may only list violations some phone case still shows. Runs last;
    skipped on partial runs (-k, single test) where absence proves nothing."""
    if _RAN != set(_cases()):
        pytest.skip("partial run; stale check needs every case")
    stale = sorted(set(KNOWN) - _OBSERVED)
    assert not stale, f"stale KNOWN entries (fixed! delete them): {stale}"


def test_body_is_not_a_scroll_container(browsers, base_url):
    """position:sticky inside <body> breaks if body is a scroll container."""
    ctx, page = _phone_page(browsers("chromium"), "iphone-390")
    try:
        page.goto(base_url + "/glossary", wait_until="domcontentloaded")
        overflow_x = page.evaluate("getComputedStyle(document.body).overflowX")
    finally:
        ctx.close()
    assert overflow_x == "clip", overflow_x


def test_desktop_banner_dismisses_and_stays_dismissed(browsers, base_url):
    ctx, page = _phone_page(browsers("chromium"), "iphone-390")
    try:
        page.goto(base_url + "/options?ticker=AAA", wait_until="load")
        assert page.locator("#desktop-banner").is_visible()
        page.locator("#desktop-banner [data-dismiss]").tap()
        assert page.locator("#desktop-banner").count() == 0
        for route in ("/live?ticker=AAA", "/signal-lab"):  # dismissal is global
            page.goto(base_url + route, wait_until="load")
            assert page.locator("#desktop-banner").count() == 0, route
    finally:
        ctx.close()


def test_desktop_banner_is_hidden_on_desktop(browsers, base_url):
    ctx = browsers("chromium").new_context(
        viewport={"width": 1280, "height": 800},
        http_credentials={"username": "admin", "password": "mobile-test"})
    try:
        page = ctx.new_page()
        page.goto(base_url + "/options?ticker=AAA", wait_until="load")
        assert not page.locator("#desktop-banner").is_visible()
    finally:
        ctx.close()


def test_excel_risk_stats_values_are_not_clipped(browsers, base_url):
    """The audit trusts overflow:hidden ancestors, so check the clipped-grid case directly."""
    ctx, page = _phone_page(browsers("chromium"), "android-360")
    try:
        page.goto(base_url + "/analytics?ticker=AAA", wait_until="load")
        page.wait_for_selector(".xl-grid .xl-val")
        vw, rights = page.evaluate(
            "[document.documentElement.clientWidth,"
            " [...document.querySelectorAll('.xl-grid .xl-val')].map(e => e.getBoundingClientRect().right)]")
    finally:
        ctx.close()
    assert rights and max(rights) <= vw, f"values reach {max(rights)} but viewport is {vw}"


def test_glossary_anchor_lands_below_sticky_header(browsers, base_url):
    """The (i) icons link to /glossary#key; the entry must not hide under the pinned nav."""
    ctx, page = _phone_page(browsers("chromium"), "iphone-390")
    try:
        page.goto(base_url + "/glossary", wait_until="load")
        key = page.evaluate("[...document.querySelectorAll('[data-term]')].at(-12).id")  # deep enough to need a scroll
        page.goto(base_url + "/glossary#" + key, wait_until="load")
        page.wait_for_timeout(300)
        top, nav_bottom = page.evaluate(
            "[document.getElementById(location.hash.slice(1)).getBoundingClientRect().top,"
            " document.querySelector('body > nav').getBoundingClientRect().bottom]")
    finally:
        ctx.close()
    assert top >= nav_bottom, f"entry top {top} is under the nav (bottom {nav_bottom})"


@pytest.mark.parametrize("width", [390, 1075])
def test_side_menu_is_one_column_on_the_right(browsers, base_url, width):
    """Every page in one column at the right edge; Escape and the backdrop both close it."""
    ctx = browsers("chromium").new_context(viewport={"width": width, "height": 844})
    try:
        page = ctx.new_page()
        page.goto(base_url + "/radar", wait_until="load")
        toggle, menu = page.locator("#mobile-nav-toggle"), page.locator("#mobile-nav-menu")
        toggle.click()
        page.wait_for_timeout(300)  # slide-in
        box = menu.bounding_box()
        assert abs(box["x"] + box["width"] - width) <= 1 and box["width"] <= 321, box
        lefts = page.evaluate("[...new Set([...document.querySelectorAll('.mobile-nav-link')]"
                              ".filter(e => e.offsetParent).map(e => Math.round(e.getBoundingClientRect().left)))]")
        assert len(lefts) == 1, f"links start at {lefts}: not a single column"
        assert page.locator(".mobile-nav-link[aria-current=page]").inner_text() == "Radar"
        page.keyboard.press("Escape")
        assert not menu.is_visible()
        assert toggle.get_attribute("aria-expanded") == "false"
        assert page.evaluate("document.activeElement.id") == "mobile-nav-toggle"
        toggle.click()
        page.mouse.click(10, 400)
        assert not menu.is_visible()
    finally:
        ctx.close()


@pytest.mark.parametrize("width", [1024, 1075, 1280])
def test_top_bar_shows_every_section_on_laptops(browsers, base_url, width):
    """The section links used to appear only from 1536px, leaving laptops the phone menu."""
    ctx = browsers("chromium").new_context(viewport={"width": width, "height": 800})
    try:
        page = ctx.new_page()
        page.goto(base_url + "/radar", wait_until="load")
        page.wait_for_function("getComputedStyle(document.querySelector('#nav-brief').parentElement).display === 'flex'")
        for key in ("brief", "heatmap", "radar", "signal-lab", "ticker"):
            assert page.locator(f"#nav-{key}").is_visible(), key
        tops = page.evaluate("[...document.querySelectorAll('body > nav a, body > nav button')]"
                             ".filter(e => e.offsetParent).map(e => e.getBoundingClientRect())"
                             ".map(r => [r.left, r.right, r.bottom])")
        assert max(r for _, r, _ in tops) <= width and max(b for *_, b in tops) <= 65, tops
        page.evaluate("window.scrollTo(0, 400)")
        assert abs(page.locator("body > nav").bounding_box()["y"]) <= 1  # stays pinned
    finally:
        ctx.close()


def test_ticker_tabs_stay_put_on_laptops(browsers, base_url):
    """Same tabs, same places, one line, on every ticker page."""
    ctx = browsers("chromium").new_context(viewport={"width": 1024, "height": 800})
    try:
        page = ctx.new_page()
        rows = []
        for route in ("/brief/AAA", "/stock?ticker=AAA", "/news?ticker=AAA"):
            page.goto(base_url + route, wait_until="load")
            page.wait_for_function("getComputedStyle(document.getElementById('sub-nav-links-container')).display === 'flex'")
            strip = page.locator("#sub-nav-links-container")
            assert strip.evaluate("e => e.scrollWidth <= e.clientWidth"), f"tabs cut off on {route}"
            rows.append(strip.evaluate("e => [...e.children].map(a => [a.innerText, Math.round(a.getBoundingClientRect().top)])"))
        tops = [top for _, top in rows[0]]
        assert len(tops) == 9 and max(tops) - min(tops) <= 3, rows[0]  # one line
        assert [n for n, _ in rows[0]] == [n for n, _ in rows[1]] == [n for n, _ in rows[2]]
    finally:
        ctx.close()


@pytest.mark.parametrize("route", ["/brief/AAA", "/analytics?ticker=AAA"])
def test_definition_tap_opens_popover_without_navigating(browsers, base_url, route):
    ctx, page = _phone_page(browsers("chromium"), "iphone-390")
    try:
        page.goto(base_url + route, wait_until="networkidle")
        toggle = page.locator("[data-tip-toggle]:visible").first
        assert toggle.count() == 1, f"no definition toggle on {route}"
        url = page.url
        toggle.scroll_into_view_if_needed()
        toggle.tap()
        pop = page.locator("[data-tip][data-open] > [role=tooltip]").first
        assert pop.is_visible()
        box = pop.bounding_box()
        assert box["x"] >= 0 and box["x"] + box["width"] <= PHONES["iphone-390"]["width"], box
        assert page.url == url  # did not navigate to /glossary
        page.mouse.click(5, 300)  # tap away (left gutter)
        assert page.locator("[data-tip][data-open]").count() == 0
    finally:
        ctx.close()


def test_sticky_first_column_stays_put_and_scroll_fade_appears(browsers, base_url):
    ctx, page = _phone_page(browsers("chromium"), "iphone-390")
    try:
        page.goto(base_url + "/glossary", wait_until="networkidle")
        page.evaluate("""() => {
          const w = document.createElement('div');
          w.className = 'overflow-x-auto sticky-first'; w.id = 'probe';
          w.innerHTML = '<table><tr><td>A</td>' + '<td>wide cell</td>'.repeat(40) + '</tr></table>';
          document.body.prepend(w);
        }""")
        page.wait_for_timeout(500)  # mobile.js rescans on DOM mutation after 200ms
        assert "has-more" in page.get_attribute("#probe", "class")
        page.evaluate("document.getElementById('probe').scrollLeft = 300")
        left = page.evaluate("document.querySelector('#probe td:first-child').getBoundingClientRect().left")
    finally:
        ctx.close()
    assert abs(left) < 2, left
