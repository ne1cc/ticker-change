"""Radar tunables: clamp, default, persistence, route auth posture."""
import os
import tempfile
import unittest
from unittest.mock import patch

import db

_fd, _DB_PATH = tempfile.mkstemp(suffix=".db")
os.close(_fd)
db.DB_PATH = _DB_PATH
db.init_db()

import radar  # noqa: E402
import app as app_module  # noqa: E402


class TestTunables(unittest.TestCase):
    def setUp(self):
        with db.get_conn() as conn:
            conn.execute("DELETE FROM app_settings WHERE key LIKE 'radar_%'")

    def test_defaults_when_unset(self):
        self.assertEqual(radar.get_tunable("radar_peer_cap"), 8)
        self.assertEqual(radar.get_tunable("radar_liquidity_floor_usd"), 5_000_000.0)

    def test_unparseable_falls_back(self):
        db.set_setting("radar_peer_cap", "banana")
        self.assertEqual(radar.get_tunable("radar_peer_cap"), 8)

    def test_clamped(self):
        radar.set_tunable("radar_peer_cap", 999)
        self.assertEqual(radar.get_tunable("radar_peer_cap"), 20)
        radar.set_tunable("radar_liquidity_floor_usd", 5)
        self.assertEqual(radar.get_tunable("radar_liquidity_floor_usd"), 100_000.0)

    def test_unknown_key_raises(self):
        with self.assertRaises(ValueError):
            radar.set_tunable("not_a_key", 1)


class TestSettingsRoute(unittest.TestCase):
    def test_multi_key_post_is_atomic(self):
        client = app_module.app.test_client()
        before = radar.get_tunable("radar_peer_cap")
        resp = client.post(
            "/api/radar/settings", json={"radar_peer_cap": 12, "nope": 1})
        self.assertEqual(resp.status_code, 400)
        self.assertEqual(radar.get_tunable("radar_peer_cap"), before)
        resp = client.post(
            "/api/radar/settings",
            json={"radar_peer_cap": 12, "zzz_unknown": 1})
        self.assertEqual(resp.status_code, 400)
        self.assertEqual(radar.get_tunable("radar_peer_cap"), before)

    def test_nan_rejected(self):
        client = app_module.app.test_client()
        before = radar.get_tunable("radar_liquidity_floor_usd")
        resp = client.post(
            "/api/radar/settings",
            json={"radar_liquidity_floor_usd": float("nan")})
        self.assertEqual(resp.status_code, 400)
        self.assertEqual(radar.get_tunable("radar_liquidity_floor_usd"), before)
        db.set_setting("radar_liquidity_floor_usd", "nan")
        self.assertEqual(
            radar.get_tunable("radar_liquidity_floor_usd"), 5_000_000.0)

    def test_infinity_rejected(self):
        client = app_module.app.test_client()
        before = radar.get_tunable("radar_peer_cap")
        resp = client.post(
            "/api/radar/settings", json={"radar_peer_cap": float("inf")})
        self.assertEqual(resp.status_code, 400)
        self.assertEqual(radar.get_tunable("radar_peer_cap"), before)

    def test_post_persists_and_echoes(self):
        client = app_module.app.test_client()
        resp = client.post("/api/radar/settings", json={"radar_peer_cap": 12})
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.get_json()["radar_peer_cap"], 12)
        self.assertEqual(radar.get_tunable("radar_peer_cap"), 12)

    def test_token_enforced_only_when_configured(self):
        client = app_module.app.test_client()
        with patch.dict(os.environ, {"WARM_CACHE_TOKEN": "secret"}):
            self.assertEqual(client.post(
                "/api/radar/settings", json={"radar_peer_cap": 5}).status_code, 401)
            self.assertEqual(client.post(
                "/api/radar/settings", json={"radar_peer_cap": 5},
                headers={"Authorization": "Bearer secret"}).status_code, 200)

    def test_settings_password_enforced_when_configured(self):
        client = app_module.app.test_client()
        url, body = "/api/radar/settings", {"radar_peer_cap": 5}
        with patch.dict(os.environ, {"SETTINGS_PASSWORD": "pw"}):
            denied = client.post(url, json=body)
            self.assertEqual(denied.status_code, 401)
            self.assertIn("Basic", denied.headers["WWW-Authenticate"])
            self.assertEqual(client.post(url, json=body, auth=("x", "bad")).status_code, 401)
            self.assertEqual(client.post(url, json=body, auth=("x", "pw")).status_code, 200)
            with patch.dict(os.environ, {"WARM_CACHE_TOKEN": "secret"}):
                self.assertEqual(client.post(
                    url, json=body,
                    headers={"Authorization": "Bearer secret"}).status_code, 200)

    def test_unknown_key_400(self):
        client = app_module.app.test_client()
        self.assertEqual(client.post(
            "/api/radar/settings", json={"nope": 1}).status_code, 400)

    def test_post_triggers_background_rescan(self):
        # Tunables are read at snapshot build time, so a save must republish
        # or the page keeps showing rows filtered by the old value.
        import threading
        with db.get_conn() as conn:
            conn.execute("DELETE FROM api_cache WHERE provider = 'internal' "
                         "AND key = 'radar_republish_lock'")
        client = app_module.app.test_client()
        with patch.object(radar, "load_context", return_value={}), \
             patch.object(radar, "publish_snapshot") as publish:
            resp = client.post("/api/radar/settings",
                               json={"radar_liquidity_floor_usd": 1_000_000})
            for t in threading.enumerate():
                if t.name == "radar-republish":
                    t.join(timeout=5)
        self.assertEqual(resp.status_code, 200)
        publish.assert_called_once()
