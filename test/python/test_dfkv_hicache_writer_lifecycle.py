"""HiCache writer lifetime contracts with real registration and a fake C ABI."""

import gc
import os
import sys
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from unittest.mock import Mock, patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_dfkv_hicache_io_contract import (  # noqa: E402
    HiCacheStorageConfig, _HostPool, _OpenOnlyLib, dfkv_hicache as H,
)


class _PackedPool(_HostPool):
    page_size = 1
    layout = "page_first"
    dtype = "uint8"


class _Config(HiCacheStorageConfig):
    rank_replicated = False
    is_storage_writer = True


def _config(**extra):
    options = dict(members="n=127.0.0.1:1", interface_v1=1, model_revision="test",
                   page_size=1, client_stats_poll_s=0, peer_latency_poll_s=0)
    options.update(extra)
    return _Config(tp_rank=1, tp_size=2, is_mla_model=True, model_name="writer",
                   extra_config=options)


def _current_watcher():
    watcher = H._hot_config._watcher
    assert watcher is not None
    return watcher


class WriterLifetime(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.dict(
            os.environ, DFKV_CLIENT_NODE_DEDUP="0", DFKV_HOT_CONFIG="",
            DFKV_HOT_CONFIG_POLL_S="60", SGLANG_HICACHE_L2_BYPASS="0"))
        stack.enter_context(patch.object(H, "_configure_access_log"))
        stack.enter_context(patch.object(H, "_hot_config_users", 0))
        stack.enter_context(patch.object(H._hot_config, "_appliers", []))
        stack.enter_context(patch.object(H._hot_config, "_watcher", None))
        self.addCleanup(H._hot_config.stop)
        self.lib = Mock(wraps=_OpenOnlyLib())
        self.lib.dfkv_close = Mock()
        self.lib.dfkv_batch_exist = Mock(return_value=0)
        stack.enter_context(patch.object(H, "_load_lib", return_value=self.lib))

    def _open(self, watch=False):
        # The watcher can poll this path without creating a control file.
        cfg = _config(hot_config_path=os.path.join(os.devnull, "ctl") if watch else "")
        st = H.DfkvHiCache(cfg)
        self.addCleanup(st.close)
        st.register_mem_pool_host(_PackedPool())
        st.on_host_pools_registered()
        return st

    def test_disabled_then_enabled_and_shared_until_last_close(self):
        disabled = self._open()
        self.assertIsNone(H._hot_config._watcher)
        enabled = self._open(watch=True)
        watcher = _current_watcher()
        shared = self._open()
        enabled.close()
        self.assertIs(H._hot_config._watcher, watcher)
        self.assertTrue(watcher.is_alive())
        shared.close()
        watcher.join(2)
        self.assertFalse(watcher.is_alive())
        disabled.close()

    def test_failed_registration_releases_only_its_own_reference(self):
        first = self._open(watch=True)
        watcher = _current_watcher()
        second = self._open(watch=True)
        with self.assertRaises(ValueError):
            second.register_mem_host_pool_v2(_PackedPool(), "extra")
        self.lib.dfkv_close.assert_called_once()
        second.close()
        self.assertIs(H._hot_config._watcher, watcher)
        self.assertTrue(watcher.is_alive())
        self.assertEqual(first.batch_exists(["page"]), 0)
        first.close()
        watcher.join(2)
        self.assertFalse(watcher.is_alive())

    def test_failure_before_watcher_acquisition_does_not_stop_a_peer(self):
        st = self._open(watch=True)
        watcher = _current_watcher()
        cfg = _config(interface_v1=0)
        with self.assertRaises(ValueError):
            H.DfkvHiCache(cfg)
        gc.collect()
        self.assertIs(H._hot_config._watcher, watcher)
        self.assertTrue(watcher.is_alive())
        self.assertEqual(st.batch_exists(["page"]), 0)

    def test_failed_watcher_thread_start_can_retry(self):
        with patch.object(H._hot_config._Watcher, "start",
                          side_effect=RuntimeError("thread start failed")):
            with self.assertRaisesRegex(RuntimeError, "thread start failed"):
                self._open(watch=True)
        applied = threading.Event()
        H._hot_config.register("retry_probe", lambda overrides: applied.set())
        with patch.object(H._hot_config._Watcher, "_read", return_value={}):
            st = H.DfkvHiCache(_config(hot_config_path=os.devnull))
            self.addCleanup(st.close)
            watcher = _current_watcher()
            self.assertTrue(watcher.is_alive())
            self.assertTrue(applied.wait(2))
        st.close()
        watcher.join(2)
        self.assertFalse(watcher.is_alive())

    def test_constructor_rollback_does_not_wait_for_gc(self):
        for target, failure in ((H, "_Metrics"), (H, "_load_lib"),
                                (H._push_metrics, "configure"), (H._tracing, "configure"),
                                (self.lib, "dfkv_open_v2"), (None, "require_rdma"),
                                (H._ClientStatsPoller, "start")):
            with self.subTest(target=target, failure=failure):
                st = H.DfkvHiCache.__new__(H.DfkvHiCache)
                cfg = _config(hot_config_path=os.path.join(os.devnull, "ctl"),
                              require_rdma=failure == "require_rdma",
                              client_stats_poll_s=60 if failure == "start" else 0)
                with ExitStack() as stack:
                    if target is not None:
                        stack.enter_context(patch.object(
                            target, failure, side_effect=RuntimeError(failure)))
                    if failure == "configure":
                        # The fake acquisition must not release real users.
                        release = stack.enter_context(patch.object(target, "release"))
                    with self.assertRaises(RuntimeError):
                        st.__init__(cfg)
                    if failure == "configure":
                        release.assert_called_once()
                self.assertIsNone(H._hot_config._watcher)
                self.assertEqual(H._hot_config_users, 0)
                expected = int(failure in ("require_rdma", "start"))
                self.assertEqual(self.lib.dfkv_close.call_count, expected)
                del st
                gc.collect()
                self.assertEqual(self.lib.dfkv_close.call_count, expected)
                self.lib.dfkv_close.reset_mock()

    def test_cleanup_failure_does_not_hide_bad_registration(self):
        st = self._open()
        with self.assertLogs(H.__name__, level="ERROR"), patch.object(
                self.lib, "dfkv_close", side_effect=RuntimeError("close failed")) as close:
            with self.assertRaises(ValueError) as rejected:
                st.register_mem_host_pool_v2(_PackedPool(), "extra")
            close.assert_called_once()
        self.assertNotIn("close failed", str(rejected.exception))
        with self.assertRaises(type(rejected.exception)) as later:
            st.batch_exists(["page"])
        self.assertEqual(str(later.exception), str(rejected.exception))
        self.lib.dfkv_batch_exist.assert_not_called()

    def test_unconfirmed_worker_keeps_handle_but_releases_watcher(self):
        st = self._open(watch=True)
        watcher = _current_watcher()
        st._poller = Mock()
        st._poller.is_current_thread.return_value = False
        st._poller.stop.return_value = False
        with self.assertLogs(H.__name__, level="ERROR") as logs:
            with self.assertRaisesRegex(ValueError, "extra"):
                st.register_mem_host_pool_v2(_PackedPool(), "extra")
        self.assertIn("worker did not exit", str(logs.output))
        st.close()
        self.lib.dfkv_close.assert_not_called()
        self.assertIsNotNone(st._h)
        watcher.join(2)
        self.assertFalse(watcher.is_alive())
        self.assertEqual(H._hot_config_users, 0)

    def test_concurrent_registrations_cannot_replace_the_primary(self):
        st = H.DfkvHiCache(_config())
        self.addCleanup(st.close)
        first, other = _PackedPool(), _PackedPool()
        probing, started, release = threading.Event(), threading.Event(), threading.Event()
        probe = first.get_page_buffer_meta

        def slow_probe(indices):
            probing.set()
            self.assertTrue(release.wait(5))
            return probe(indices)

        def replace():
            started.set()
            st.register_mem_pool_host(other)

        first.get_page_buffer_meta = slow_probe
        with ThreadPoolExecutor(max_workers=2) as executor:
            initial = executor.submit(st.register_mem_pool_host, first)
            try:
                self.assertTrue(probing.wait(2))
                replacement = executor.submit(replace)
                self.assertTrue(started.wait(2))
            finally:
                release.set()
            initial.result(timeout=2)
            with self.assertRaises(ValueError):
                replacement.result(timeout=2)
        self.assertIs(st.mem_pool_host, first)
        with self.assertRaises(ValueError):
            st.on_host_pools_registered()
        self.lib.dfkv_close.assert_called_once()

    def test_failed_registration_and_close_drain_only_the_busy_instance(self):
        busy = self._open()
        other = self._open()
        entered, release = threading.Event(), threading.Event()

        def probe(*args):
            if not entered.is_set():
                entered.set()
                self.assertTrue(release.wait(10))
            return 0

        self.lib.dfkv_batch_exist.side_effect = probe
        poller = busy._poller = Mock()
        poller.is_current_thread.return_value = False
        order = []
        poller.stop.side_effect = lambda: order.append("stopped") or True
        self.lib.dfkv_close.side_effect = lambda _: order.append("closed")
        with ThreadPoolExecutor(max_workers=2) as executor:
            pending = executor.submit(busy.batch_exists, ["page"])
            try:
                self.assertTrue(entered.wait(3))
                query = executor.submit(other.batch_exists, ["page"])
                self.assertEqual(query.result(timeout=3), 0)
                rejected = executor.submit(
                    busy.register_mem_host_pool_v2, _PackedPool(), "extra")
                with self.assertRaises(ValueError):
                    rejected.result(timeout=3)
                executor.submit(busy.close).result(timeout=3)
                self.lib.dfkv_close.assert_not_called()
                with self.assertRaises(ValueError):
                    busy.batch_exists(["late"])
                self.assertEqual(self.lib.dfkv_batch_exist.call_count, 2)
            finally:
                release.set()
            self.assertEqual(pending.result(timeout=3), 0)
        poller.request_stop.assert_called_once()
        self.assertEqual(order, ["stopped", "closed"])
        busy.close()
        self.lib.dfkv_close.assert_called_once()
        self.assertEqual(other.batch_exists(["page"]), 0)

    def test_register_mem_pool_device_is_noop_for_sharded_mla(self):
        st = self._open()
        with patch.object(st, "_register_device_regions",
                          side_effect=RuntimeError("gpu mr failed")) as reg:
            st.register_mem_pool_device(object())
        reg.assert_not_called()
        self.assertIsNone(getattr(st, "mem_pool_device", None))
        self.assertEqual(st.batch_exists(["page"]), 0)

    def test_batch_set_drains_cleanly_on_concurrent_close(self):
        st = self._open()
        first_put, release = threading.Event(), threading.Event()
        calls = []

        def fake_put(*args):
            calls.append(args)
            if len(calls) == 1:
                first_put.set()
                self.assertTrue(release.wait(5))
            return 0

        self.lib.dfkv_put = Mock(side_effect=fake_put)
        with ThreadPoolExecutor(max_workers=2) as executor:
            fut = executor.submit(st.batch_set, ["k1", "k2"], [b"aaaa", b"bbbb"])
            try:
                self.assertTrue(first_put.wait(3))
                st.close()
                self.lib.dfkv_close.assert_not_called()
            finally:
                release.set()
            self.assertTrue(fut.result(timeout=3))
        self.assertEqual(len(calls), 2)
        self.lib.dfkv_close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
