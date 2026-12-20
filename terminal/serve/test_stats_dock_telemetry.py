"""Unit tests for the bottom statistics drawer telemetry plumbing (ESTAT, /metrics experts, 300s history, UI markup)."""
from __future__ import annotations

import os
import sys
import threading
import unittest
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TERMINAL = os.path.join(ROOT, "terminal")
if TERMINAL not in sys.path:
    sys.path.insert(0, TERMINAL)

from serve import server, telemetry  # noqa: E402


class FakeEngine:
    def __init__(self):
        self.proc = object()
        self._info_lock = threading.Lock()
        self.info = {"expert_slots": 100, "experts": 200, "expert_cache_mib": 1024}
        self.expert_stats = {}
        self.gen = 1
        self.model = "test-model"
        self.prefill_tok_s_mean = 0.0

    _CACHE_STAT_KEYS = server.StrataEngine._CACHE_STAT_KEYS
    _cache_fields = staticmethod(server.StrataEngine._cache_fields)
    _update_cache_info = server.StrataEngine._update_cache_info
    _update_expert_stats = server.StrataEngine._update_expert_stats


class StatsDockTelemetryTest(unittest.TestCase):
    def test_telemetry_history_covers_300s_window(self):
        self.assertGreaterEqual(telemetry.HISTORY, 300)

    def test_estat_updates_expert_stats_without_disturbing_info(self):
        eng = FakeEngine()
        before_info = dict(eng.info)
        line = (
            "ESTAT expert_slots=120 experts=256 ram_experts_used=80 ram_experts_cap=100 "
            "ram_pool_mib=4096 ram_experts_mib=4096 outside_mib=6000 expert_cache_mib=6144 "
            "gpu_experts=500 cpu_experts=50 batch_cached=300 batch_staged=100 "
            "swapped_experts=12 htod_bytes=104857600 htod_count=4"
        )
        eng._update_expert_stats(eng.proc, eng._cache_fields(line))
        self.assertEqual(eng.info, before_info)
        self.assertEqual(eng.expert_stats["expert_slots"], 120)
        self.assertEqual(eng.expert_stats["ram_experts_used"], 80)
        self.assertEqual(eng.expert_stats["ram_experts_cap"], 100)
        self.assertEqual(eng.expert_stats["htod_bytes"], 104857600)
        self.assertEqual(eng.expert_stats["swapped_experts"], 12)
        # Stale proc is ignored
        eng._update_expert_stats(object(), {"expert_slots": 999})
        self.assertEqual(eng.expert_stats["expert_slots"], 120)

    def test_metrics_experts_and_fallback(self):
        svc = server.Service.__new__(server.Service)
        svc.status_lock = threading.Lock()
        svc.status = {"busy": False, "queued": 0}
        svc.live_reqs = {}
        svc.history = []
        svc.totals = {"requests": 0}
        svc.model = "test-model"
        svc.server_ip = None
        svc.vision = None
        svc.reported_ctx = lambda: 8192
        svc.has_vision = lambda: False
        svc._live_state = lambda s, now: {"state": "idle", "queued": 0}
        svc.conv_log = SimpleNamespace(poll=lambda *a, **k: {})
        svc.telemetry = SimpleNamespace(
            snapshot=lambda: {
                "now": {"htod_mb_s": 12.5, "swaps_s": 2.0},
                "history": {"tok_s": [10.0], "prefill_tok_s_mean": [50.0]},
                "static": {},
            }
        )

        # Fallback without ESTAT
        eng = FakeEngine()
        svc.engine = eng
        m = svc.metrics()
        self.assertEqual(m["experts"]["vram"], 100)
        self.assertEqual(m["experts"]["total"], 200)
        self.assertIsNone(m["experts"]["ram_used"])
        self.assertEqual(m["experts"]["disk"], 100)

        # With ESTAT populated
        eng.expert_stats = {
            "expert_slots": 120,
            "experts": 256,
            "ram_experts_used": 80,
            "ram_experts_cap": 100,
            "ram_pool_mib": 4096,
            "ram_experts_mib": 4096,
            "outside_mib": 6000,
            "expert_cache_mib": 6144,
            "gpu_experts": 500,
            "cpu_experts": 50,
            "batch_cached": 300,
            "batch_staged": 100,
            "swapped_experts": 12,
            "htod_bytes": 104857600,
            "htod_count": 4,
        }
        m2 = svc.metrics()
        ex = m2["experts"]
        self.assertEqual(ex["vram"], 120)
        self.assertEqual(ex["ram_used"], 80)
        self.assertEqual(ex["disk"], 56)
        self.assertEqual(ex["htod_mb_s"], 12.5)
        self.assertEqual(ex["swaps_s"], 2.0)
        self.assertEqual(ex["htod_bytes"], 104857600)

    def test_transfer_rates_delta_and_reset(self):
        svc = server.Service.__new__(server.Service)
        eng = FakeEngine()
        svc.engine = eng
        svc._estat_prev = None

        eng.expert_stats = {"htod_bytes": 0, "swapped_experts": 0}
        r0 = svc._expert_transfer_rates()
        self.assertEqual(r0, {"htod_mb_s": 0.0, "swaps_s": 0.0})

        # Simulate 2 seconds elapsed with 2 MiB transferred and 4 swaps
        pt, _, _ = svc._estat_prev
        svc._estat_prev = (pt - 2.0, 0, 0)
        eng.expert_stats = {"htod_bytes": 2 * 1048576, "swapped_experts": 4}
        r1 = svc._expert_transfer_rates()
        self.assertGreater(r1["htod_mb_s"], 0.9)
        self.assertLess(r1["htod_mb_s"], 1.1)
        self.assertGreater(r1["swaps_s"], 1.8)
        self.assertLess(r1["swaps_s"], 2.2)

        # Counter reset yields 0.0
        eng.expert_stats = {"htod_bytes": 0, "swapped_experts": 0}
        self.assertEqual(svc._expert_transfer_rates(), {"htod_mb_s": 0.0, "swaps_s": 0.0})

    def test_index_html_wires_stats_dock_without_dropped_paths(self):
        html_path = os.path.join(ROOT, "terminal", "serve", "web", "index.html")
        with open(html_path, encoding="utf-8") as f:
            html = f.read()
        for needle in (
            'id="stats-dock-btn"',
            'id="stats-splitter"',
            'id="stats-dock"',
            'id="sd-win-dec"',
            'id="sd-win-inc"',
            'id="sd-reset"',
            'src="web/stats-dock.js"',
        ):
            self.assertIn(needle, html)
        self.assertNotIn('id="view-chat"', html)


if __name__ == "__main__":
    unittest.main()
