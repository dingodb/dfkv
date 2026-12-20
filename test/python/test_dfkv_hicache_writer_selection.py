"""YFXM31-45421: writer selection, layout confirmation and TP shard identity."""
import ctypes
import os
import sys
import unittest
from contextlib import ExitStack, closing
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Optional
from unittest.mock import Mock, patch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "integration", "hicache"))

import dfkv_hicache as H  # noqa: E402
from test_dfkv_hicache_io_contract import _OpenOnlyLib  # noqa: E402
from sglang.srt.mem_cache.hicache_storage import HiCacheStorageConfig, PoolTransfer  # noqa: E402

KEYS = ["owned-page"]
INDICES = list(range(64))


@dataclass
class _Config(HiCacheStorageConfig):
    """Writer contract at SGLang 9dc135a2. Keep the legacy shim unchanged."""
    rank_replicated: Optional[bool] = None
    storage_writer_override: Optional[bool] = None
    kv_sharded_store: bool = False
    unified_suffixes: Optional[list] = None
    unified_chunk_spans: Optional[list] = None
    dcp_size: int = 1
    dcp_rank: int = 0

    @property
    def is_rank_replicated(self):
        return self.is_mla_model if self.rank_replicated is None else self.rank_replicated

    @property
    def is_storage_writer(self):
        if self.storage_writer_override is not None:
            return self.storage_writer_override
        if self.unified_suffixes is not None and self.attn_cp_rank:
            return False
        return not self.is_rank_replicated or self.tp_rank == self.dcp_rank


def _config(rank=1, *, mla=True, members="n=127.0.0.1:1", gate=0, extra=None, **flags):
    options = dict(interface_v1=1, members=members, page_size=64,
                   backup_exist_gate=gate, model_revision="writer-rev",
                   client_stats_poll_s=0, peer_latency_poll_s=0)
    options.update(extra or {})
    return _Config(tp_rank=rank, tp_size=2, is_mla_model=mla,
                   model_name="writer-selection", extra_config=options, **flags)


def _context(rank, available):
    parallel = SimpleNamespace(attn_tp_rank=rank, attn_cp_size=1, attn_cp_rank=0,
                               attn_dcp_size=1, attn_dcp_rank=0)
    return patch.object(H, "_probe_parallel_context",
                        return_value=(parallel if available else None, None))


class _Pool:
    page_size = 64
    dtype = "uint8"

    def __init__(self, layout: Optional[str] = "page_first", components=1):
        self.layout = layout
        self.buf = ctypes.create_string_buffer(4096)
        self.components = components

    def get_page_buffer_meta(self, indices):
        size = len(self.buf) // self.components
        return ([ctypes.addressof(self.buf) + i * size for i in range(self.components)],
                [size] * self.components)


class WriterContract(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.dict(os.environ, DFKV_CLIENT_NODE_DEDUP="0",
                                      SGLANG_HICACHE_L2_BYPASS="0"))
        self.lib = Mock(wraps=_OpenOnlyLib())
        self.lib.dfkv_batch_put = Mock(side_effect=self._put)
        self.load = stack.enter_context(patch.object(H, "_load_lib", return_value=self.lib))

    @staticmethod
    def _put(handle, keys, lengths, ptrs, sizes, n, out):
        for i in range(n):
            out[i] = 1
        return 0

    def _new(self, cfg=None):
        st = H.DfkvHiCache(cfg or _config(rank_replicated=False))
        self.addCleanup(st.close)
        return st

    def test_unsupported_configurations_fail_before_loading_library(self):
        flags: dict
        for rank in (0, 1):
            for available in (False, True):
                with _context(rank, available):
                    for flags in (
                        dict(kv_sharded_store=True, storage_writer_override=True),
                        dict(kv_sharded_store=True, storage_writer_override=False),
                        dict(kv_sharded_store=True),
                        dict(storage_writer_override=False),
                        dict(storage_writer_override=True),
                        dict(unified_suffixes=[]),
                        dict(unified_chunk_spans=[]),
                        dict(mla=False, rank_replicated=True),
                        dict(rank_replicated=False, pp_size=2),
                        dict(rank_replicated=False, should_split_heads=True),
                    ):
                        with self.subTest(rank=rank, context=available, flags=flags):
                            with self.assertRaises(ValueError):
                                self._new(_config(rank, **flags))
        self.load.assert_not_called()

    def test_unsupported_writer_and_partial_config(self):
        # A custom adapter can supply a final decision or just the raw override.
        for field in ("is_storage_writer", "storage_writer_override"):
            cfg = SimpleNamespace(**vars(_config(rank_replicated=False)))
            setattr(cfg, field, False)
            with self.subTest(field=field), self.assertRaises(ValueError):
                self._new(cfg)
        self.load.assert_not_called()

    def test_sharded_mla_rejects_unsupported_parallelism_or_device_bypass(self):
        with _context(0, False):
            for cfg in (_config(-1, rank_replicated=False),
                        _config(2, rank_replicated=False),
                        _config(0, dcp_size=2, rank_replicated=False)):
                with self.subTest(cfg=cfg), self.assertRaises(ValueError):
                    self._new(cfg)
            with patch.dict(os.environ, SGLANG_HICACHE_L2_BYPASS="1"):
                with self.assertRaises(ValueError):
                    self._new()
        self.load.assert_not_called()

    def test_single_tp_needs_no_hook_but_still_checks_writer_and_cp(self):
        cfg = _config(0, rank_replicated=False)
        cfg.tp_size = 1
        st = self._new(cfg)
        st.register_mem_pool_host(_Pool())
        self.assertEqual(st.batch_set_v1(KEYS, INDICES), [True])
        disabled = SimpleNamespace(**vars(cfg), is_storage_writer=False)
        with self.assertRaisesRegex(ValueError, "is_storage_writer=False"):
            self._new(disabled)
        cfg = _config(0, rank_replicated=False, attn_cp_size=2,
                      extra={"prefill_cp_storage_layout": "replicated"})
        cfg.tp_size = 1
        with self.assertRaisesRegex(ValueError, "Prefill-CP"):
            self._new(cfg)

    def test_upstream_skipping_a_required_dcp_writer_is_rejected(self):
        cfg = _config(4, dcp_size=2)
        cfg.tp_size = 8
        self.assertFalse(cfg.is_storage_writer)
        parallel = SimpleNamespace(attn_tp_rank=0, attn_cp_size=1, attn_cp_rank=0,
                                   attn_dcp_size=2, attn_dcp_rank=0)
        with patch.object(H, "_probe_parallel_context", return_value=(parallel, None)):
            with self.assertRaises(ValueError):
                self._new(cfg)
        self.load.assert_not_called()

    def test_replicated_prefill_cp_keeps_a_single_writer(self):
        keys = []
        for cp_rank in (0, 1):
            cfg = _config(0, attn_cp_size=2, attn_cp_rank=cp_rank,
                          extra={"prefill_cp_storage_layout": "replicated"})
            parallel = SimpleNamespace(attn_tp_rank=0, attn_cp_rank=cp_rank,
                                       attn_cp_size=2, enable_prefill_cp=True,
                                       enable_dsa_cache_layer_split=False)
            self.assertTrue(cfg.is_storage_writer)
            with patch.object(H, "_probe_parallel_context", return_value=(parallel, None)):
                st = self._new(cfg)
            st.register_mem_pool_host(_Pool())
            keys.append(st._keys(KEYS[0]))
            self.assertEqual(st.batch_set_v1(KEYS, INDICES), [True])
            self.assertEqual(self.lib.dfkv_batch_put.call_count, 1)
        self.assertEqual(keys[0], keys[1])

    def test_simple_shards_and_replica_controls(self):
        for available in (False, True):
            keys = {}
            for rank, mla, replicated, expected_puts in (
                    (0, True, False, 1), (1, True, False, 1),
                    (0, True, None, 1), (1, True, None, 0),
                    (1, True, True, 0), (1, False, None, 1), (1, False, False, 1)):
                cfg = _config(rank, mla=mla, rank_replicated=replicated)
                with self.subTest(cfg=cfg, context=available), _context(rank, available):
                    st = self._new(cfg)
                    st.register_mem_pool_host(_Pool(components=1 if mla else 2))
                    if mla and replicated is False:
                        st.on_host_pools_registered()
                    if mla:
                        keys[rank, replicated] = st._keys(KEYS[0])
                    self.lib.dfkv_batch_put.reset_mock()
                    self.assertEqual(st.batch_set_v1(KEYS, INDICES), [True])
                    self.assertEqual(self.lib.dfkv_batch_put.call_count, expected_puts)
                    self.assertEqual(len(st._keys(KEYS[0])), 1 if mla else 2)
                    self.assertEqual(st._retain_object_keys(KEYS),
                                     st._keys(KEYS[0]) if expected_puts else [])
            with self.subTest(context=available, identity="tp"):
                self.assertNotEqual(keys[0, False], keys[1, False])
                self.assertEqual(keys[0, None], keys[1, None])
                self.assertEqual(keys[0, None], keys[1, True])
                self.assertNotIn(keys[0, None], (keys[0, False], keys[1, False]))

    def _requests(self, st):
        return (
            (st.batch_set_v1, KEYS, INDICES), (st.batch_get_v1, KEYS, INDICES),
            (st.batch_exists, KEYS), (st.batch_exists_v2, KEYS),
            (st.batch_set_v2, []), (st.batch_get_v2, []),
            (st.retain_precheck, KEYS), (st.batch_touch, KEYS), (st.retain_owns_objects,),
            (st.exists, KEYS[0]), (st.set, KEYS[0]), (st.get, KEYS[0]),
            (st.batch_set, KEYS), (st.batch_get, KEYS),
            (st.batch_set_v1_device, KEYS, INDICES), (st.batch_get_v1_device, KEYS, INDICES),
            (st.batch_set_v2_device, KEYS, INDICES, []), (st.batch_get_v2_device, KEYS, INDICES, []),
            (st.batch_set_v1_device_draft, KEYS, INDICES),
            (st.batch_get_v1_device_draft, KEYS, INDICES),
            (st._draft_sidecar_device_set, KEYS, INDICES),
            (st._draft_sidecar_device_get, KEYS, INDICES),
        )

    def test_confirmation_required_and_premature_requests_recover(self):
        st = self._new()
        with self.assertRaises(RuntimeError):
            st.on_host_pools_registered()
        st.register_mem_pool_host(_Pool("page_first_direct"))
        for fn, *args in self._requests(st):
            with self.subTest(fn=fn.__name__), self.assertRaisesRegex(
                    RuntimeError, "on_host_pools_registered"):
                fn(*args)
        self.lib.dfkv_batch_put.assert_not_called()
        st.on_host_pools_registered()
        self.assertEqual(st.batch_set_v1(KEYS, INDICES), [True])
        self.lib.dfkv_batch_put.assert_called_once()

    def test_v2_requires_same_primary_object(self):
        for name in ("kv", "__default__"):
            with self.subTest(name=name):
                st, pool = self._new(), _Pool()
                st.register_mem_pool_host(pool)
                st.register_mem_host_pool_v2(pool, name)
                st.on_host_pools_registered()
                self.assertEqual(st._pool_keys(name, KEYS[0]), st._keys(KEYS[0]))
                self.assertFalse(st._pool_is_replicated(name))
                with self.assertRaises(ValueError):
                    st.register_mem_host_pool_v2(_Pool(), name)

    def test_ttl_uses_the_same_shard_as_the_host_write(self):
        st = self._new()
        st.register_mem_pool_host(_Pool())
        st.on_host_pools_registered()
        st._has_retain = True
        self.assertTrue(st.retain_owns_objects())
        expected = st._keys(KEYS[0])
        with patch.object(H.dfkv_cabi, "call_retain_limits", return_value=(1, 120)), \
             patch.object(H.dfkv_cabi, "call_retain_precheck", return_value=True) as precheck, \
             patch.object(st, "_retain_set", return_value=[H.dfkv_cabi.DFKV_RET_MISS]) as retain:
            self.assertEqual(st.retain_precheck(KEYS, {"retain_ttl_s": 90}), 90)
            precheck.assert_called_once_with(st._lib, st._h, expected)
            st.batch_touch(KEYS, {"retain_ttl_s": 90})
            retain.assert_called_once_with(expected, 90)

    def test_reject_nonpacked_or_interleaved_pool(self):
        class PlacedPool(_Pool):
            placement = object()
            shard_rank, shard_size = 1, 2
            owned_storage_pages = Mock()

        interleaved = PlacedPool()
        group = SimpleNamespace(anchor_entry=SimpleNamespace(host_pool=_Pool()),
                                entries=[_Pool(), _Pool()])
        for pool in (_Pool(None), _Pool("page_head"), _Pool("layer_first"),
                     _Pool("unknown"), _Pool(components=2), interleaved, group):
            with self.subTest(pool=pool), self.assertRaises(ValueError):
                self._new().register_mem_pool_host(pool)
        for meta in (None, (None, None), ([0], [4096]), ([4096], [0])):
            pool = _Pool()
            pool.get_page_buffer_meta = Mock(return_value=meta)
            with self.subTest(meta=meta), self.assertRaises(ValueError):
                self._new().register_mem_pool_host(pool)
        cfg = _config(rank_replicated=False, extra={"pp_share_boundaries": [0, 2, 4]})
        with self.assertRaises(ValueError):
            self._new(cfg)

    def test_device_direct_disabled_even_if_native_sg_is_available(self):
        st = self._new()
        pool = _Pool()
        st.register_mem_pool_host(pool)
        st.register_mem_host_pool_v2(pool, "kv")
        st.on_host_pools_registered()
        host_keys = st._keys(KEYS[0])
        with patch.object(st, "_register_device_regions", return_value=0):
            st.register_mem_pool_device(SimpleNamespace(kv_buffer=[]))
        self.assertFalse(st._device_direct_active())
        self.assertEqual(st._kv_probe_keys(KEYS), host_keys)
        st.transport_mode = "rdma"
        st.cfg["layer_num"] = 2
        self.lib.dfkv_batch_put_sg = self.lib.dfkv_batch_get_auto_sg = Mock()
        self.lib.dfkv_max_sg_segs = Mock(return_value=8)
        self.assertFalse(st.supports_device_transfer())
        self.lib.dfkv_max_sg_segs.assert_not_called()
        with self.assertRaises((RuntimeError, ValueError)):
            st.batch_set_v1_device(KEYS, INDICES)
        with self.assertRaisesRegex(RuntimeError, "host transfers"):
            st.batch_set_v2([PoolTransfer(name="kv", keys=KEYS, device_indices=INDICES)])
        self.lib.dfkv_batch_put_sg.assert_not_called()
        self.lib.dfkv_batch_put.assert_not_called()

    def test_runtime_v2_layout_loss_invalidates_reads_and_writes(self):
        for method in ("batch_set_v2", "batch_get_v2"):
            with self.subTest(method=method):
                st, pool = self._new(), _Pool()
                st.register_mem_pool_host(pool)
                st.register_mem_host_pool_v2(pool, "kv")
                st.on_host_pools_registered()
                pool.get_page_buffer_meta = Mock(return_value=(None, None))
                transfer = PoolTransfer(name="kv", keys=KEYS, host_indices=INDICES)
                with self.assertRaisesRegex(ValueError, "one valid buffer"):
                    getattr(st, method)([transfer])
                with self.assertRaisesRegex(ValueError, "one valid buffer"):
                    st.batch_exists_v2(KEYS)
        self.lib.dfkv_batch_put.assert_not_called()

    def test_runtime_layout_loss_never_writes_a_marker(self):
        st, pool = self._new(), _Pool()
        st.register_mem_pool_host(pool)
        st.on_host_pools_registered()
        pool.get_page_buffer_meta = Mock(return_value=None)
        self.lib.dfkv_close = Mock()
        with self.assertRaises(ValueError) as failure:
            st.batch_set_v1(KEYS, INDICES)
        self.lib.dfkv_batch_put.assert_not_called()
        with self.assertRaises(ValueError) as later:
            st.batch_exists(KEYS)
        self.assertEqual(str(later.exception), str(failure.exception))
        st.close()
        self.lib.dfkv_close.assert_called_once()

    def test_runtime_page_size_change_cannot_publish_a_partial_page(self):
        st, pool = self._new(), _Pool()
        st.register_mem_pool_host(pool)
        st.on_host_pools_registered()
        pool.get_page_buffer_meta = Mock(return_value=([ctypes.addressof(pool.buf)], [1]))
        with self.assertRaisesRegex(ValueError, "one valid buffer"):
            st.batch_set_v1(KEYS, INDICES)
        self.lib.dfkv_batch_put.assert_not_called()

    def test_failed_registration_invalidates_all_requests(self):
        for confirmed in (False, True):
            with self.subTest(confirmed=confirmed):
                st = self._new()
                st.register_mem_pool_host(_Pool())
                if confirmed:
                    st.on_host_pools_registered()
                with self.assertRaises(ValueError) as failure:
                    st.register_mem_host_pool_v2(_Pool(), "indexer")
                for fn, *args in (*self._requests(st), (st.on_host_pools_registered,),
                                  (st.register_mem_pool_host, _Pool())):
                    with self.subTest(fn=fn.__name__):
                        with self.assertRaises(ValueError) as later:
                            fn(*args)
                        self.assertIn(str(failure.exception), str(later.exception))
                st.close()
                st.close()
        self.lib.dfkv_batch_put.assert_not_called()


@unittest.skipUnless(os.path.isfile(os.path.join(
    os.environ.get("DFKV_BUILD", os.path.join(HERE, "..", "..", "build")),
    "dfkv_server")), "dfkv_server not built")
class WriterRoundTrip(unittest.TestCase):
    def setUp(self):
        import test_dfkv_hicache as base

        # Reuse the normal process/temporary-directory cleanup without inheriting
        # the entire integration suite.
        node = base.DingoFSHiCacheTest()
        node.setUpClass()
        self.addCleanup(node.tearDownClass)
        self.members, _, _ = node._node("writer", ["--store-engine", "log"])

    def test_override_rejection_and_replica_controls(self):
        for rank in (0, 1):
            cfg = _config(rank, members=self.members, kv_sharded_store=True,
                          storage_writer_override=bool(rank))
            with self.subTest(cfg=cfg), self.assertRaises(ValueError):
                with closing(H.DfkvHiCache(cfg)):
                    pass
        for label, rank, mla, written in (
                ("D", 0, True, True), ("E", 1, True, False), ("F", 1, False, True)):
            cfg = _config(rank, members=self.members, mla=mla,
                          extra={"model_revision": f"writer-{label}"})
            with self.subTest(label=label), closing(H.DfkvHiCache(cfg)) as st:
                pool = _Pool(components=1 if mla else 2)
                st.register_mem_pool_host(pool)
                self.assertEqual(st.batch_exists(KEYS), 0)
                pool.buf.raw = bytes([49]) * 4096
                with patch.object(st._lib, "dfkv_batch_put", wraps=st._lib.dfkv_batch_put) as put:
                    self.assertEqual(st.batch_set_v1(KEYS, INDICES), [True])
                    self.assertEqual(put.call_count, int(written))
                self.assertEqual(st.batch_exists(KEYS), int(written))
                pool.buf.raw = bytes([7]) * 4096
                self.assertEqual(st.batch_get_v1(KEYS, INDICES), [written])
                self.assertEqual(pool.buf.raw, bytes([49 if written else 7]) * 4096)

    def test_same_page_name_in_both_orders(self):
        for gate in (0, 1):
            for first in (0, 1):
                with self.subTest(gate=gate, first=first), ExitStack() as stack:
                    clients = {}
                    for rank in (first, 1 - first):
                        cfg = _config(rank, members=self.members, gate=gate, rank_replicated=False,
                                      extra={"model_revision": f"writer-{gate}-{first}"})
                        st = stack.enter_context(closing(H.DfkvHiCache(cfg)))
                        pool = _Pool()
                        st.register_mem_pool_host(pool)
                        with self.assertRaises(RuntimeError):
                            st.batch_exists(KEYS)
                        st.on_host_pools_registered()
                        self.assertEqual(st.batch_exists(KEYS), 0)
                        pool.buf.raw = bytes([35 if rank == 0 else 49]) * 4096
                        with patch.object(st._lib, "dfkv_batch_put", wraps=st._lib.dfkv_batch_put) as put:
                            self.assertEqual(st.batch_set_v1(KEYS, INDICES), [True])
                            put.assert_called_once()
                        clients[rank] = st, pool
                    self.assertNotEqual(clients[0][0]._keys(KEYS[0]), clients[1][0]._keys(KEYS[0]))
                    for rank, (st, pool) in clients.items():
                        pool.buf.raw = bytes([7]) * 4096
                        self.assertEqual(st.batch_exists(KEYS), 1)
                        self.assertEqual(st.batch_get_v1(KEYS, INDICES), [True])
                        self.assertEqual(pool.buf.raw, bytes([35 if rank == 0 else 49]) * 4096)

    def test_v2_ignores_a_legacy_shared_key_and_reads_the_new_shard(self):
        pool = _Pool()
        with closing(H.DfkvHiCache(_config(0, members=self.members))) as old:
            old.register_mem_pool_host(pool)
            pool.buf.raw = bytes([35]) * 4096
            self.assertEqual(old.batch_set_v1(KEYS, INDICES), [True])
        cfg = _config(1, members=self.members, gate=1, rank_replicated=False)
        with closing(H.DfkvHiCache(cfg)) as st:
            st.register_mem_pool_host(pool)
            st.register_mem_host_pool_v2(pool, "kv")
            st.on_host_pools_registered()
            transfer = PoolTransfer(name="kv", keys=KEYS, host_indices=INDICES)
            self.assertEqual(st.batch_exists_v2(KEYS).kv_hit_pages, 0)
            self.assertEqual(st.batch_get_v1(KEYS, INDICES), [False])
            pool.buf.raw = bytes([49]) * 4096
            self.assertEqual(st.batch_set_v2([transfer]), {"kv": [True]})
            self.assertEqual(st.batch_exists_v2(KEYS).kv_hit_pages, 1)
            pool.buf.raw = bytes([7]) * 4096
            self.assertEqual(st.batch_get_v2([transfer]), {"kv": [True]})
            self.assertEqual(pool.buf.raw, bytes([49]) * 4096)


if __name__ == "__main__":
    unittest.main()
