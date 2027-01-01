import os
import re
import tempfile
import unittest
from unittest import mock

import db
import app as app_module
from app import app


class TestNavigation(unittest.TestCase):
    def setUp(self):
        self.orig_db_path = db.DB_PATH
        self.temp_db = tempfile.NamedTemporaryFile(delete=False)
        db.DB_PATH = self.temp_db.name
        db.init_db()
        self.client = app.test_client()
        self.client.testing = True
        # The strategies ticker tab auto-downloads missing history; keep the
        # ?ticker= nav checks offline and deterministic.
        fetch_patcher = mock.patch.object(
            app_module, "_fetch_yfinance_with_retry", return_value=None
        )
        fetch_patcher.start()
        self.addCleanup(fetch_patcher.stop)
        # The dashboard route kicks the nightly brief warmer when cold; keep
        # the nav checks offline and thread-free.
        warm_patcher = mock.patch.object(app_module, "_warm_brief_universe")
        warm_patcher.start()
        self.addCleanup(warm_patcher.stop)

    def tearDown(self):
        db.DB_PATH = self.orig_db_path
        try:
            os.remove(self.temp_db.name)
        except OSError:
            pass

    def test_all_core_routes_return_ok(self):
        """Verify that all core application views return HTTP 200 or valid redirect."""
        routes = [
            "/",
            "/stock",
            "/news",
            "/options",
            "/analytics",
            "/positioning",
            "/live",
            "/heatmap",
            "/momentum",
            "/strategies",
            "/ai-summary",
            "/radar",
            "/glossary",
            "/api/docs",
        ]
        for route in routes:
            resp = self.client.get(route)
            self.assertIn(
                resp.status_code,
                [200, 302],
                f"Route {route} failed with status {resp.status_code}",
            )

        # /settings is gated by HTTP Basic Auth (returns 503 when unconfigured, 401 unauthorized, or 200)
        settings_resp = self.client.get("/settings")
        self.assertIn(
            settings_resp.status_code,
            [200, 401, 503],
            f"Route /settings returned unexpected status {settings_resp.status_code}",
        )

    def test_stock_without_ticker_defaults_to_spy(self):
        with mock.patch.object(
            app_module,
            "get_stock_data",
            return_value={"ticker": "SPY", "error": "Prices unavailable"},
        ) as get_stock_data:
            resp = self.client.get("/stock")

        self.assertEqual(resp.status_code, 200)
        get_stock_data.assert_called_once_with("SPY")
        self.assertIn('value="SPY"', resp.get_data(as_text=True))

    def test_strategies_handles_ticker_parameter(self):
        """Verify that /strategies and /momentum accept ?ticker=AAPL without error and retain query params."""
        for path in ["/momentum?ticker=AAPL", "/strategies?ticker=AAPL"]:
            resp = self.client.get(path)
            self.assertEqual(
                resp.status_code,
                200,
                f"Route {path} failed with status {resp.status_code}",
            )
            self.assertEqual(
                resp.request.args.get("ticker"),
                "AAPL",
                f"Query param ticker=AAPL not retained in {path}",
            )
            html = resp.get_data(as_text=True)
            self.assertIn(
                'id="sub-link-strategies"',
                html,
                f"Ticker tab sub-link-strategies not found in response for {path}",
            )

    def test_news_navigation_keeps_international_tickers(self):
        import json
        import subprocess
        from test_base_nav_script import DOM_STUB, NODE, nav_script
        if not NODE:
            self.skipTest("node is required for executable navigation checks")
        stub = (DOM_STUB.replace("PATHNAME", json.dumps("/news"))
                .replace("SEARCH", json.dumps("?ticker=VOD.L"))
                .replace("SEED", "{}"))
        script = stub + nav_script() + """
          const href = els['sub-link-news'].href;
          const mobileHref = els['mobile-nav-news'].href;
          executeTickerSearch('7203.T');
          console.log(JSON.stringify({href, mobileHref, target: window.location.href}));
        """
        result = subprocess.run([NODE, "-e", script], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        state = json.loads(result.stdout)
        self.assertEqual(state['href'], '/news?ticker=VOD.L')
        self.assertEqual(state['mobileHref'], '/news?ticker=VOD.L')
        self.assertEqual(state['target'], '/news?ticker=7203.T')

    def test_top_nav_search_bar_present_to_the_left_of_glossary(self):
        """Verify that a visible searchbar is present in top right navigation to the left of glossary."""
        resp = self.client.get("/glossary")
        self.assertEqual(resp.status_code, 200)
        html = resp.get_data(as_text=True)

        self.assertIn('id="top-nav-search-form"', html)
        self.assertIn('id="top-nav-search-input"', html)

        pos_search = html.find('id="top-nav-search-form"')
        pos_glossary = html.find('id="nav-glossary"')
        self.assertTrue(pos_search < pos_glossary, "Top nav searchbar should be to the left of glossary")

    def test_desktop_navigation_links_present(self):
        """Verify that desktop navigation contains the market-wide links, the ticker link, utilities, and theme toggle, with no legacy IDs."""
        resp = self.client.get("/glossary")
        self.assertEqual(resp.status_code, 200)
        html = resp.get_data(as_text=True)

        expected_ids = [
            'id="nav-heatmap"',
            'id="nav-radar"',
            'id="nav-signal-lab"',
            'id="nav-ticker"',
            'id="nav-glossary"',
            'id="nav-apidocs"',
            'id="nav-settings"',
            'id="theme-toggle"',
        ]
        for link_id in expected_ids:
            self.assertIn(
                link_id,
                html,
                f"Missing desktop navigation element: {link_id}",
            )

        deprecated_legacy_ids = [
            'id="nav-stock"',
            'id="nav-live"',
            'id="nav-momentum"',
        ]
        for legacy_id in deprecated_legacy_ids:
            self.assertNotIn(
                legacy_id,
                html,
                f"Deprecated legacy topbar navigation element still present: {legacy_id}",
            )

    def test_top_bar_lists_market_wide_pages_then_the_ticker_link(self):
        resp = self.client.get("/glossary")
        self.assertEqual(resp.status_code, 200)
        html = resp.get_data(as_text=True)

        order = [html.find(f'id="nav-{key}"') for key in
                 ("brief", "heatmap", "radar", "signal-lab", "ticker")]
        self.assertEqual(order, sorted(order))
        self.assertNotIn(-1, order)
        # Pages about one ticker belong to the tabs row only.
        for key in ("stock", "options", "analytics", "strategies"):
            self.assertNotIn(f'id="nav-{key}"', html)
        # The bar must be usable on laptops: it appears at lg (1024px), not 2xl.
        self.assertIn('class="hidden lg:flex', html)
        self.assertNotIn("2xl:", html)

    def test_mobile_nav_presents_brief_first(self):
        """The mobile drawer leads with the brief surface; all evidence
        groups follow it and every destination remains reachable."""
        resp = self.client.get("/glossary")
        self.assertEqual(resp.status_code, 200)
        html = resp.get_data(as_text=True)

        self.assertIn('id="mobile-nav-brief" href="/"', html)
        pos_brief = html.find('id="mobile-nav-brief"')
        for m_id in [
            "mobile-nav-stock", "mobile-nav-live", "mobile-nav-options",
            "mobile-nav-analytics", "mobile-nav-positioning",
            "mobile-nav-strategies", "mobile-nav-radar", "mobile-nav-signal-lab",
            "mobile-nav-ai-summary",
        ]:
            self.assertIn(f'id="{m_id}"', html)
            self.assertLess(pos_brief, html.find(f'id="{m_id}"'),
                            f"{m_id} must follow the brief surface in the drawer")

    def test_ticker_sub_navbar_links_present(self):
        """Verify that the ticker sub-navbar structure contains all child tool link anchors and the ticker badge, with the one search box in the top bar."""
        resp = self.client.get("/stock?ticker=AAPL")
        self.assertEqual(resp.status_code, 200)
        html = resp.get_data(as_text=True)

        expected_sub_ids = [
            'id="sub-nav-ticker"',
            'id="sub-link-stock"',
            'id="sub-link-live"',
            'id="sub-link-options"',
            'id="sub-link-analytics"',
            'id="sub-link-positioning"',
            'id="sub-link-strategies"',
            'id="sub-link-ai-summary"',
        ]
        for sub_id in expected_sub_ids:
            self.assertIn(
                sub_id,
                html,
                f"Missing ticker sub-navbar element: {sub_id}",
            )

        # The top bar already has a ticker search; the tabs row must not repeat it.
        self.assertNotIn('id="sub-nav-search-input"', html)

        self.assertNotIn('id="sub-link-chain"', html)
        # Market-wide pages are not about the ticker, so they are not in its row.
        for key in ("heatmap", "radar", "signal-lab"):
            self.assertNotIn(f'id="sub-link-{key}"', html)

    def test_mobile_navigation_links_present(self):
        """Verify that mobile navigation drawer contains all core view links organized by pillar."""
        resp = self.client.get("/glossary")
        self.assertEqual(resp.status_code, 200)
        html = resp.get_data(as_text=True)

        expected_mobile_ids = [
            'id="mobile-nav-stock"',
            'id="mobile-nav-live"',
            'id="mobile-nav-heatmap"',
            'id="mobile-nav-options"',
            'id="mobile-nav-analytics"',
            'id="mobile-nav-positioning"',
            'id="mobile-nav-strategies"',
            'id="mobile-nav-ai-summary"',
            'id="mobile-nav-glossary"',
            'id="mobile-nav-apidocs"',
            'id="mobile-nav-settings"',
        ]
        for m_id in expected_mobile_ids:
            self.assertIn(
                m_id,
                html,
                f"Missing mobile navigation element: {m_id}",
            )

        # "Options Chain" is no longer a distinct mobile nav destination --
        # it's tab 0 of the Options Terminal page, not a peer of it.
        self.assertNotIn('id="mobile-nav-chain"', html)

    def test_analytics_view_structure_and_ticker_preservation(self):
        """Verify that /analytics?ticker=AAPL renders proper structure, retains ticker, and includes nav elements."""
        resp = self.client.get("/analytics?ticker=AAPL")
        self.assertEqual(resp.status_code, 200)
        html = resp.get_data(as_text=True)

        self.assertIn('id="sub-link-analytics"', html, "Missing sub-link-analytics in /analytics response")
        self.assertIn('id="sub-link-positioning"', html, "Missing sub-link-positioning in /analytics response")
        self.assertIn('id="sub-nav-ticker"', html, "Missing sub-nav-ticker in /analytics response")
        self.assertIn("AAPL", html, "Ticker AAPL not preserved in /analytics response")

    def test_stock_view_renders_ticker_tabs(self):
        """Verify that visiting /stock?ticker=AAPL renders proper structure including sub-link-stock and sub-link-live."""
        resp = self.client.get("/stock?ticker=AAPL")
        self.assertEqual(resp.status_code, 200)
        html = resp.get_data(as_text=True)

        self.assertIn('id="sub-link-stock"', html, "Missing sub-link-stock in /stock response")
        self.assertIn('id="sub-link-live"', html, "Missing sub-link-live in /stock response")
        self.assertIn('id="sub-nav-ticker"', html, "Missing sub-nav-ticker in /stock response")
        self.assertIn("AAPL", html, "Ticker AAPL not rendered in /stock response")

    def test_heatmap_view_renders_top_bar_link(self):
        """Verify that /heatmap is reachable from the top bar and the side menu."""
        resp = self.client.get("/heatmap")
        self.assertEqual(resp.status_code, 200)
        html = resp.get_data(as_text=True)

        self.assertIn('id="nav-heatmap"', html, "Missing nav-heatmap in /heatmap response")
        self.assertIn('id="mobile-nav-heatmap"', html, "Missing mobile-nav-heatmap in /heatmap response")

    def test_excel_mode_stylesheet_rules(self):
        """Verify that excel-mode.css strictly hides .hidden elements in #ticker-sub-nav and styles nav links."""
        resp = self.client.get("/static/excel-mode.css")
        self.assertEqual(resp.status_code, 200)
        css = resp.get_data(as_text=True)

        self.assertIn(
            "html.excel #ticker-sub-nav .hidden",
            css,
            "Missing strict .hidden rule for #ticker-sub-nav in excel-mode.css",
        )
        self.assertIn(
            "display: none !important;",
            css,
            "Missing display: none !important for hidden elements in excel-mode.css",
        )
        self.assertIn(
            'html.excel nav a[id^="nav-"]',
            css,
            "Missing topbar nav styling in excel-mode.css",
        )
        self.assertIn(
            'html.excel nav a[id^="nav-"].border-amber-500',
            css,
            "Missing active topbar pillar styling in excel-mode.css",
        )

    def test_options_default_ticker_does_not_leak_database_symbols(self):
        """Verify that /options without ?ticker= defaults to SPY and does not leak tickers searched by other users."""
        with db.get_conn() as conn:
            conn.execute(
                "INSERT INTO daily_prices (symbol, date, open, high, low, close, volume) "
                "VALUES ('TSLA', '2026-09-01', 200.0, 210.0, 195.0, 205.0, 1000000)"
            )
        resp = self.client.get('/options')
        self.assertEqual(resp.status_code, 200)
        html = resp.get_data(as_text=True)
        self.assertNotIn("TSLA Options Terminal", html, "Leaked previously searched ticker TSLA on fresh /options load")
        self.assertIn("SPY", html)

    def test_brand_link_and_search_input_cleanliness(self):
        """Verify that brand-link points to / and search input has autocomplete=off."""
        resp = self.client.get('/')
        self.assertEqual(resp.status_code, 200)
        html = resp.get_data(as_text=True)
        self.assertIn('id="brand-link" href="/"', html)
        self.assertIn('autocomplete="off"', html)



