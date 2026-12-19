"""Unit tests for Kimi-K3.1 cross-pool pp_share_boundaries.

Covers:
1. Prefill-CP Mamba write gating on enable_cp_tp_group_sharing:
   - True (K3.1 TP==CP): asserts tp_size==pcp_size & tp_rank==pcp_rank; all CP ranks
     write disjoint head groups (0 overlap, full 4/4 coverage);
   - False (orthogonal TPxCP) or None (unknown): fail-closed RuntimeError.
2. Removed unverified Decode WB / Mamba TP override keys fail closed at config validation.
3. _MambaBouncePool bounded pre-allocation, RDMA registration fail-closed (slabs kept),
   Condition backpressure wait, bounded chunked waves for oversized batches, bit-exact
   PP4*TP4 <-> PP8*TP2 head-split round-trip, and close() ordering around dfkv_close.
4. _warn_rdma_min_block_bytes uses transport_mode safely (no _transport_mode AttributeError).
5. mamba_ssm_dtype enters _key_namespace ONLY for hybrid models (pure-KV models remain
   bit-identical to v2.52.3).
6. Explicit pp_share_mamba_hg required on hybrid pp_share (no implicit 24 default),
   slot_state_device_tensors rejected, get_page_buffer_meta invoked on head-split path,
   no dead dfkv_canonical_pool_class hook.
"""
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "integration", "common", "src"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "integration", "hicache"))

from sglang.srt.mem_cache.hicache_storage import (  # noqa: E402
    HiCacheStorageConfig,
    PoolTransfer,
)
import dfkv_hicache  # noqa: E402
from dfkv_common import (  # noqa: E402
    KEY_SCHEMA_V3,
    SGLANG_HICACHE_V3,
    canonical_namespace,
)

try:
    import torch  # noqa: E402
    HAS_TORCH = True
except Exception:
    torch = None
    HAS_TORCH = False


# Mini hybrid topology: 16 layers total, full-attn at [3, 7, 11, 15], KDA at the other 12.
MINI_EDGES = [0, 4, 8, 12, 16]
MINI_FULL_ATTN = [3, 7, 11, 15]
MINI_KDA = [l for l in range(16) if l not in MINI_FULL_ATTN]


def _make_stub_backend(
    *,
    tp_rank=0,
    tp_size=4,
    pp_rank=0,
    pp_size=4,
    pcp_rank=0,
    pcp_size=1,
    prefill_cp_storage_layout=None,
    cp_tp_group_sharing=None,
    edges=MINI_EDGES,
    full_attn=MINI_FULL_ATTN,
    mamba_hg=24,
    transport_mode="tcp",
    bind_runtime_layout=True,
    cfg_extra=None,
):
    st = dfkv_hicache.DfkvHiCache.__new__(dfkv_hicache.DfkvHiCache)
    st._renew_lock = threading.Lock()  # close() takes it; set in __init__
    st.tp_rank = tp_rank
    st.tp_size = tp_size
    st.pp_rank = pp_rank
    st.pp_size = pp_size
    st.enable_pp = pp_size > 1
    st.pcp_rank = pcp_rank
    st.pcp_size = pcp_size
    st.dcp_rank = 0
    st.dcp_size = 1
    st.is_mla = True
    st.prefill_cp_storage_layout = prefill_cp_storage_layout
    st._cp_tp_group_sharing = cp_tp_group_sharing
    st._mla_replica_writer = (tp_rank == 0 and pcp_rank == 0)
    st._bind_runtime_layout = bind_runtime_layout
    st.transport_mode = transport_mode
    st.cfg = dict(cfg_extra or {})
    st._pp_share = dfkv_hicache._pp_share_edges(edges)
    st._pp_share_hybrid = full_attn is not None
    st._pp_share_full_attn_ids = tuple(full_attn) if full_attn is not None else None
    if full_attn is not None and edges is not None:
        fset = set(full_attn)
        st._pp_share_kda_ids = tuple(l for l in range(edges[-1]) if l not in fset)
    else:
        st._pp_share_kda_ids = None
    st._pp_share_mamba_hg = mamba_hg
    st._pp_layers = dfkv_hicache._resolve_pp_stage_range(
        edges[-1], pp_rank, pp_size
    ) if edges is not None else None
    st._pp_share_units = {}
    st._pp_share_mamba_meta = {}
    st._mamba_bounce_pools = {}
    st._pool_component_names = {}
    st._pool_replicated = {}
    st._pool_logical = {}
    st.registered_pools = {}
    st._host_layout_facts = {}
    st._device_layout_facts = {}
    st._is_hybrid_model = bool(st._pp_share_hybrid)
    return st


class FakeTorchMambaPool:
    """Minimal torch-backed page_first_direct MambaPoolHost for head-split tests."""

    def __init__(
        self,
        *,
        num_slots=8,
        num_mamba_layers=6,
        local_heads=48,
        head_dim=8,
        conv_k=3,
        slot_state_device_tensors=None,
    ):
        self.layout = "page_first_direct"
        self.page_size = 1
        self.num_mamba_layers = num_mamba_layers
        self.temporal_state_shape = (local_heads, head_dim, head_dim)
        self.conv_state_shapes = ((conv_k, 3 * local_heads * head_dim),)
        self.temporal_dtype = torch.float32
        self.conv_dtype = torch.bfloat16
        self.conv_state_elem_sizes = [conv_k * 3 * local_heads * head_dim * 2]
        self.temporal_state_elem_size = local_heads * head_dim * head_dim * 4
        self.slot_state_device_tensors = slot_state_device_tensors
        self.temporal_buffer = torch.zeros(
            (num_slots, num_mamba_layers, 1, local_heads, head_dim, head_dim),
            dtype=torch.float32,
        )
        self.conv_buffer = [
            torch.zeros(
                (num_slots, num_mamba_layers, 1, conv_k, 3 * local_heads * head_dim),
                dtype=torch.bfloat16,
            )
        ]
        self.meta_calls = 0
        self.force_meta_return = None
        self.force_meta_raise = None

    def get_page_buffer_meta(self, host_indices):
        self.meta_calls += 1
        if self.force_meta_raise is not None:
            raise self.force_meta_raise
        if self.force_meta_return is not None:
            return self.force_meta_return
        if self.slot_state_device_tensors:
            raise RuntimeError("slot_state_device_tensors unsupported")
        idxs = host_indices.tolist() if hasattr(host_indices, "tolist") else list(host_indices)
        ptrs, sizes = [], []
        t_bytes = (
            self.num_mamba_layers
            * self.temporal_buffer[0, 0].numel()
            * self.temporal_buffer.element_size()
        )
        c_bytes = (
            self.num_mamba_layers
            * self.conv_buffer[0][0, 0].numel()
            * self.conv_buffer[0].element_size()
        )
        for s in idxs:
            ptrs.append(int(self.temporal_buffer[int(s)].data_ptr()))
            sizes.append(t_bytes)
            ptrs.append(int(self.conv_buffer[0][int(s)].data_ptr()))
            sizes.append(c_bytes)
        return ptrs, sizes


class FakeMetaOnlyMambaPool:
    """No-torch metadata-only Mamba pool for key / write-gate / validation tests."""

    def __init__(
        self,
        *,
        num_mamba_layers=6,
        local_heads=24,
        head_dim=8,
        conv_k=3,
        slot_state_device_tensors=None,
    ):
        self.layout = "page_first_direct"
        self.page_size = 1
        self.num_mamba_layers = num_mamba_layers
        self.temporal_state_shape = (local_heads, head_dim, head_dim)
        self.conv_state_shapes = ((conv_k, 3 * local_heads * head_dim),)
        self.temporal_dtype = SimpleNamespace(itemsize=4, __str__=lambda _: "float32")
        self.conv_dtype = SimpleNamespace(itemsize=2, __str__=lambda _: "bfloat16")
        self.conv_state_elem_sizes = [conv_k * 3 * local_heads * head_dim * 2]
        self.temporal_state_elem_size = local_heads * head_dim * head_dim * 4
        self.slot_state_device_tensors = slot_state_device_tensors


class ReviewFixesCoreTest(unittest.TestCase):
    """Pure-Python tests (run with or without torch)."""

    # --- Prefill-CP Mamba writes: CP-TP group sharing only, else fail closed ---

    def test_cp2_tp_shared_disjoint_head_groups_zero_overlap(self):
        """K3.1 P-Text CP2 (TP==CP): rank 0 writes hg=(0,1), rank 1 writes hg=(2,3)."""
        # PP2 (layers [0,8) -> 6 KDA layers), TP2 == CP2, total_heads = 96, H_g = 24.
        # Compare against PP4*TP4 (CP1) on stage 0 (layers [0,4) -> 3 KDA) + stage 1 ([4,8) -> 3 KDA).
        p0 = FakeMetaOnlyMambaPool(num_mamba_layers=6, local_heads=48)
        p1 = FakeMetaOnlyMambaPool(num_mamba_layers=6, local_heads=48)
        cp0 = _make_stub_backend(
            tp_rank=0, tp_size=2, pp_rank=0, pp_size=2,
            pcp_rank=0, pcp_size=2, prefill_cp_storage_layout="replicated",
            cp_tp_group_sharing=True, bind_runtime_layout=False,
        )
        cp1 = _make_stub_backend(
            tp_rank=1, tp_size=2, pp_rank=0, pp_size=2,
            pcp_rank=1, pcp_size=2, prefill_cp_storage_layout="replicated",
            cp_tp_group_sharing=True, bind_runtime_layout=False,
        )
        # Skip bounce-pool torch allocation in no-torch env by patching _MambaBouncePool
        with patch.object(dfkv_hicache, "_MambaBouncePool", return_value=SimpleNamespace(
            num_slabs=4, slot_bytes=4096, total_bytes=16384, active_mrs=0
        )):
            cp0._pool_component_names["mamba"] = ("temporal", "conv0")
            cp0._pool_replicated["mamba"] = False
            cp0._note_pp_share_mamba_pool("mamba", p0, ["temporal", "conv0"])
            cp1._pool_component_names["mamba"] = ("temporal", "conv0")
            cp1._pool_replicated["mamba"] = False
            cp1._note_pp_share_mamba_pool("mamba", p1, ["temporal", "conv0"])

        # BOTH CP ranks MUST write their disjoint head groups!
        self.assertTrue(cp0._rank_writes_pool("mamba"))
        self.assertTrue(cp1._rank_writes_pool("mamba"))

        k0 = set(cp0._pool_keys("mamba", "page-abc"))
        k1 = set(cp1._pool_keys("mamba", "page-abc"))
        # Zero overlap (0 duplicate PUTs)
        self.assertEqual(k0 & k1, set())
        self.assertEqual(len(k0), 2 * 2 * 2)  # 2 segments x 2 head-groups x 2 comps
        self.assertEqual(len(k1), 2 * 2 * 2)

        # Union MUST match CP1 PP4*TP4 (all 4 TP ranks across stages 0 and 1)!
        cp1_keys = set()
        for pp_r in (0, 1):
            for tp_r in range(4):
                st = _make_stub_backend(
                    tp_rank=tp_r, tp_size=4, pp_rank=pp_r, pp_size=4,
                    pcp_rank=0, pcp_size=1, bind_runtime_layout=False,
                )
                st._pool_component_names["mamba"] = ("temporal", "conv0")
                st._pool_replicated["mamba"] = False
                st._note_pp_share_mamba_pool(
                    "mamba",
                    FakeMetaOnlyMambaPool(num_mamba_layers=3, local_heads=24),
                    ["temporal", "conv0"],
                )
                cp1_keys.update(st._pool_keys("mamba", "page-abc"))
        self.assertEqual(k0 | k1, cp1_keys)

    def test_cp2_tp_shared_mismatched_coords_fails_closed(self):
        st = _make_stub_backend(
            tp_rank=0, tp_size=4, pp_rank=0, pp_size=4,
            pcp_rank=1, pcp_size=2, prefill_cp_storage_layout="replicated",
            cp_tp_group_sharing=True, bind_runtime_layout=False,
        )
        with self.assertRaisesRegex(RuntimeError, "tp_size==pcp_size"):
            st._note_pp_share_mamba_pool(
                "mamba", FakeMetaOnlyMambaPool(num_mamba_layers=3, local_heads=24),
                ["temporal", "conv0"],
            )

    def test_cp2_orthogonal_fails_closed(self):
        """Orthogonal TPxCP (enable_cp_tp_group_sharing=False) fails closed."""
        for pcp_r in (0, 1):
            st = _make_stub_backend(
                tp_rank=2, tp_size=4, pp_rank=0, pp_size=4,
                pcp_rank=pcp_r, pcp_size=2, prefill_cp_storage_layout="replicated",
                cp_tp_group_sharing=False, bind_runtime_layout=False,
            )
            with self.assertRaisesRegex(RuntimeError, "enable_cp_tp_group_sharing=True"):
                st._note_pp_share_mamba_pool(
                    "mamba", FakeMetaOnlyMambaPool(num_mamba_layers=3, local_heads=24),
                    ["temporal", "conv0"],
                )
            st._pp_share_mamba_meta["mamba"] = {}
            with self.assertRaisesRegex(RuntimeError, "requires cp_tp_group_sharing=True"):
                st._rank_writes_pool("mamba")

    def test_cp2_unknown_sharing_fails_closed(self):
        st = _make_stub_backend(
            tp_rank=0, tp_size=4, pp_rank=0, pp_size=4,
            pcp_rank=0, pcp_size=2, prefill_cp_storage_layout="replicated",
            cp_tp_group_sharing=None, bind_runtime_layout=False,
        )
        with self.assertRaisesRegex(RuntimeError, "enable_cp_tp_group_sharing=True"):
            st._note_pp_share_mamba_pool(
                "mamba", FakeMetaOnlyMambaPool(num_mamba_layers=3, local_heads=24),
                ["temporal", "conv0"],
            )
        # Also fail-closed in _rank_writes_pool if somehow queried directly
        st._pp_share_mamba_meta["mamba"] = {}
        with self.assertRaisesRegex(RuntimeError, "requires cp_tp_group_sharing=True"):
            st._rank_writes_pool("mamba")

    # --- Removed Decode write-back / Mamba TP override keys fail closed ---

    def test_cp_tp_group_sharing_follows_sglang_and_rejects_contradictions(self):
        resolve = dfkv_hicache._resolve_cp_tp_group_sharing
        sharing = SimpleNamespace(enable_cp_tp_group_sharing=True)
        orthogonal = SimpleNamespace(enable_cp_tp_group_sharing=False)
        old_build = SimpleNamespace()  # does not report the field
        self.assertIs(resolve(None, sharing), True)
        self.assertIs(resolve(None, orthogonal), False)
        self.assertIs(resolve(True, sharing), True)
        self.assertIs(resolve(None, old_build), None)
        self.assertIs(resolve(None, None), None)
        self.assertIs(resolve(True, old_build), True)
        self.assertIs(resolve("false", None), False)
        with self.assertRaisesRegex(RuntimeError, "contradicts"):
            resolve(True, orthogonal)
        with self.assertRaisesRegex(RuntimeError, "contradicts"):
            resolve(False, sharing)

    def test_removed_decode_wb_keys_rejected(self):
        for bad_key in (
            "pp_share_mamba_tp_size",
            "pp_share_mamba_tp_rank",
            "pp_share_write_only",
            "pp_share_mamba_write_skip",
        ):
            with self.assertRaisesRegex(ValueError, "unsupported and was removed"):
                dfkv_hicache._validate_extra_config({bad_key: 1})

    # --- Process-wide hot config follows live backend references ---

    def _reset_hot_config_users(self):
        dfkv_hicache._hot_config_users = 0
        self.addCleanup(setattr, dfkv_hicache, "_hot_config_users", 0)

    def test_hot_config_stops_only_after_last_close(self):
        self._reset_hot_config_users()
        with patch.object(dfkv_hicache._hot_config, "register") as register, \
             patch.object(dfkv_hicache._hot_config, "start") as start, \
             patch.object(dfkv_hicache._hot_config, "stop") as stop:
            first = _make_stub_backend()
            second = _make_stub_backend()
            for st in (first, second):
                dfkv_hicache._acquire_hot_config(st.cfg, st.tp_rank)
                st._hot_config_acquired = True
            self.assertEqual(dfkv_hicache._hot_config_users, 2)
            self.assertEqual(register.call_count, 1)
            self.assertEqual(start.call_count, 1)

            first.close()
            first.close()  # repeated close must not release another user
            self.assertEqual(dfkv_hicache._hot_config_users, 1)
            stop.assert_not_called()

            second.close()
            second.close()
            self.assertEqual(dfkv_hicache._hot_config_users, 0)
            self.assertEqual(stop.call_count, 1)

    def test_hot_config_released_when_later_initialization_fails(self):
        self._reset_hot_config_users()
        cfg = {
            "interface_v1": 1,
            "members": "127.0.0.1:9000",
            "model_revision": "rev",
        }
        sc = HiCacheStorageConfig(
            tp_rank=0, tp_size=1, is_mla_model=True,
            model_name="model", extra_config=cfg,
        )
        with patch.object(dfkv_hicache, "_probe_parallel_context", return_value=(None, None)), \
             patch.object(dfkv_hicache, "_configure_access_log"), \
             patch.object(dfkv_hicache._hot_config, "register"), \
             patch.object(dfkv_hicache._hot_config, "start") as start, \
             patch.object(dfkv_hicache._hot_config, "stop") as stop, \
             patch.object(dfkv_hicache, "_Metrics", side_effect=RuntimeError("init failed")):
            with self.assertRaisesRegex(RuntimeError, "init failed"):
                dfkv_hicache.DfkvHiCache(sc, cfg)
        self.assertEqual(start.call_count, 1)
        self.assertEqual(stop.call_count, 1)
        self.assertEqual(dfkv_hicache._hot_config_users, 0)

    def test_hot_config_start_failure_does_not_acquire_user(self):
        self._reset_hot_config_users()
        cfg = {
            "interface_v1": 1,
            "members": "127.0.0.1:9000",
            "model_revision": "rev",
        }
        sc = HiCacheStorageConfig(
            tp_rank=0, tp_size=1, is_mla_model=True,
            model_name="model", extra_config=cfg,
        )
        with patch.object(dfkv_hicache, "_probe_parallel_context", return_value=(None, None)), \
             patch.object(dfkv_hicache, "_configure_access_log"), \
             patch.object(dfkv_hicache._hot_config, "register"), \
             patch.object(dfkv_hicache._hot_config, "start", side_effect=RuntimeError("watch failed")), \
             patch.object(dfkv_hicache._hot_config, "stop") as stop:
            with self.assertRaisesRegex(RuntimeError, "watch failed"):
                dfkv_hicache.DfkvHiCache(sc, cfg)
        stop.assert_not_called()
        self.assertEqual(dfkv_hicache._hot_config_users, 0)

    # --- config.json layer numbering must be identified, not guessed ---

    def test_config_layer_lists_support_kimi_and_glm5next(self):
        cases = (
            ("kimi-1-based", [x + 1 for x in MINI_FULL_ATTN],
             [x + 1 for x in MINI_KDA]),
            ("glm5next-0-based", MINI_FULL_ATTN, MINI_KDA),
        )
        for name, full, kda in cases:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as td:
                with open(os.path.join(td, "config.json"), "w") as fh:
                    json.dump({"text_config": {
                        "num_hidden_layers": 16,
                        "linear_attn_config": {
                            "full_attn_layers": full,
                            "kda_layers": kda,
                        },
                    }}, fh)
                found = dfkv_hicache._discover_hybrid_full_attn_layers(
                    {"model_path": td}, 16)
                self.assertEqual(found, tuple(MINI_FULL_ATTN))

    def test_config_layer_lists_fail_closed_when_base_is_ambiguous(self):
        with tempfile.TemporaryDirectory() as td:
            with open(os.path.join(td, "config.json"), "w") as fh:
                json.dump({
                    "num_hidden_layers": 4,
                    "linear_attn_config": {
                        "full_attn_layers": [1, 3],
                        "kda_layers": [2],
                    },
                }, fh)
            with self.assertRaisesRegex(
                    RuntimeError, "pp_share_full_attn_layers explicitly"):
                dfkv_hicache._discover_hybrid_full_attn_layers(
                    {"model_path": td}, 4)

    # --- Explicit Mamba dtype is checked even without pp_share ---

    def test_mamba_dtype_validation_and_default_facts_without_pp_share(self):
        pool = FakeMetaOnlyMambaPool(num_mamba_layers=3, local_heads=24)
        pool.temporal_dtype = "float32"
        baseline = _make_stub_backend(edges=None, full_attn=None)
        baseline._note_pool_layout("mamba", pool)
        matching = _make_stub_backend(
            edges=None, full_attn=None, cfg_extra={"mamba_ssm_dtype": "fp32"})
        matching._note_pool_layout("mamba", pool)
        self.assertEqual(matching._host_layout_facts["mamba"],
                         baseline._host_layout_facts["mamba"])

        mismatch = _make_stub_backend(
            edges=None, full_attn=None, cfg_extra={"mamba_ssm_dtype": "bfloat16"})
        with self.assertRaisesRegex(RuntimeError, "mamba_ssm_dtype mismatch"):
            mismatch._note_pool_layout("mamba", pool)

    def test_bounce_pool_rejects_checkpoint_over_hard_cap(self):
        cap = dfkv_hicache._MambaBouncePool.DEFAULT_MAX_TOTAL_BYTES
        with self.assertRaisesRegex(ValueError, "hard cap"):
            dfkv_hicache._MambaBouncePool(cap + 1)
        with self.assertRaisesRegex(ValueError, "hard cap"):
            dfkv_hicache._MambaBouncePool(8192, max_total_bytes=4096)

    # --- RDMA small-object warnings cover indexer and use its real size ---

    def test_warn_rdma_min_block_bytes_uses_transport_mode(self):
        st = _make_stub_backend(transport_mode="rdma")
        with self.assertLogs(dfkv_hicache._log, level="WARNING") as cm:
            st._warn_rdma_min_block_bytes("kv", [65536])
            st._warn_rdma_min_block_bytes("indexer", [40000])
        self.assertTrue(any("DFKV_RDMA_CONNECTION_MIN_BLOCK_BYTES" in m for m in cm.output))
        self.assertTrue(any(
            "pool='indexer'" in m
            and "DFKV_RDMA_CONNECTION_MIN_BLOCK_BYTES=32768" in m
            for m in cm.output))

        # Non-RDMA or missing attribute must not warn or raise AttributeError
        st_tcp = _make_stub_backend(transport_mode="tcp")
        st_tcp._warn_rdma_min_block_bytes("kv", [65536])
        st_bare = dfkv_hicache.DfkvHiCache.__new__(dfkv_hicache.DfkvHiCache)
        st_bare._warn_rdma_min_block_bytes("kv", [65536])

    # --- mamba_ssm_dtype enters the namespace of hybrid models only ---

    def _compute_namespace(self, cfg_dict, storage_cfg):
        """Run DfkvHiCache.__init__ up to _key_namespace computation with native client mocked."""
        fake_lib = SimpleNamespace(
            dfkv_open_v2=lambda opts: 0x1234,
            dfkv_transport_mode=lambda h: b"tcp",
            dfkv_close=lambda h: 0,
            dfkv_max_sg_segs=lambda h: 29,
        )
        cfg_eff = dict(cfg_dict)
        cfg_eff.setdefault("client_stats_poll_s", 0)
        with patch.object(dfkv_hicache, "_load_lib", return_value=fake_lib), \
             patch.object(dfkv_hicache, "_probe_parallel_context", return_value=(None, None)), \
             patch.object(dfkv_hicache, "_configure_access_log"), \
             patch.object(dfkv_hicache._hot_config, "start"), \
             patch.object(dfkv_hicache._hot_config, "stop"), \
             patch.object(dfkv_hicache._push_metrics, "configure", return_value=False), \
             patch.object(dfkv_hicache._push_metrics, "is_enabled", return_value=False), \
             patch.object(dfkv_hicache._push_metrics, "start_peer_latency_poller", return_value=None), \
             patch.object(dfkv_hicache._tracing, "configure", return_value=False), \
             patch.object(dfkv_hicache, "_ClientStatsPoller", return_value=None):
            st = dfkv_hicache.DfkvHiCache(storage_cfg, cfg_eff)
            ns = st._key_namespace
            is_hyb = st._is_hybrid_model
            st.close()
            return ns, is_hyb

    def test_pure_kv_namespace_bit_identical_to_2523(self):
        cfg = {
            "interface_v1": 1,
            "members": "127.0.0.1:9000",
            "model_revision": "ds-v3-rev",
            "tenant_id": "t0",
            "page_size": 64,
            "kv_cache_dtype": "bfloat16",
        }
        sc = HiCacheStorageConfig(
            tp_rank=0, tp_size=8, is_mla_model=True, model_name="deepseek-v3",
            extra_config=cfg,
        )
        ns, is_hyb = self._compute_namespace(cfg, sc)
        self.assertFalse(is_hyb)
        expected_2523 = canonical_namespace(
            "deepseek-v3",
            SGLANG_HICACHE_V3,
            tenant_id="t0",
            model_revision="ds-v3-rev",
            dtype="bfloat16",
            block_tokens=64,
            layout_fields={
                "page_size": 64,
                "dtype": "bfloat16",
                "key_schema": KEY_SCHEMA_V3,
            },
        )
        self.assertEqual(ns, expected_2523)

        # Even if mamba_ssm_dtype is accidentally passed on a pure-KV model, namespace is untouched
        cfg_with_ssm = dict(cfg, mamba_ssm_dtype="float32")
        ns2, is_hyb2 = self._compute_namespace(cfg_with_ssm, sc)
        self.assertFalse(is_hyb2)
        self.assertEqual(ns2, expected_2523)

    def test_hybrid_model_namespace_includes_mamba_ssm_dtype(self):
        with tempfile.TemporaryDirectory() as td:
            with open(os.path.join(td, "config.json"), "w") as fh:
                json.dump({
                    "num_hidden_layers": 16,
                    "linear_attn_config": {
                        "full_attn_layers": [4, 8, 12, 16],
                        "kda_layers": [l + 1 for l in MINI_KDA],
                    },
                }, fh)
            base_cfg = {
                "interface_v1": 1,
                "members": "127.0.0.1:9000",
                "model_revision": "k31-rev",
                "model_path": td,
                "tenant_id": "t0",
                "page_size": 64,
                "kv_cache_dtype": "bfloat16",
                "pp_share_boundaries": MINI_EDGES,
                "pp_share_mamba_hg": 24,
            }
            sc = HiCacheStorageConfig(
                tp_rank=0, tp_size=4, pp_rank=0, pp_size=4,
                is_mla_model=True, model_name="kimi-k31", extra_config=base_cfg,
            )
            ns_fp32, is_hyb1 = self._compute_namespace(
                dict(base_cfg, mamba_ssm_dtype="float32"), sc
            )
            ns_bf16, is_hyb2 = self._compute_namespace(
                dict(base_cfg, mamba_ssm_dtype="bfloat16"), sc
            )
            self.assertTrue(is_hyb1 and is_hyb2)
            self.assertNotEqual(ns_fp32, ns_bf16)

    def test_hybrid_default_namespace_matches_2523(self):
        with tempfile.TemporaryDirectory() as td:
            with open(os.path.join(td, "config.json"), "w") as fh:
                json.dump({
                    "num_hidden_layers": 16,
                    "linear_attn_config": {
                        "full_attn_layers": [x + 1 for x in MINI_FULL_ATTN],
                        "kda_layers": [x + 1 for x in MINI_KDA],
                    },
                }, fh)
            cfg = {
                "interface_v1": 1,
                "members": "127.0.0.1:9000",
                "model_revision": "k31-rev",
                "model_path": td,
                "tenant_id": "t0",
                "page_size": 64,
                "kv_cache_dtype": "bfloat16",
            }
            sc = HiCacheStorageConfig(
                tp_rank=0, tp_size=4, pp_rank=0, pp_size=1,
                is_mla_model=True, model_name="kimi-k31", extra_config=cfg,
            )
            namespace, is_hybrid = self._compute_namespace(cfg, sc)
            self.assertTrue(is_hybrid)
            self.assertEqual(namespace, canonical_namespace(
                "kimi-k31",
                SGLANG_HICACHE_V3,
                tenant_id="t0",
                model_revision="k31-rev",
                dtype="bfloat16",
                block_tokens=64,
                layout_fields={
                    "page_size": 64,
                    "dtype": "bfloat16",
                    "key_schema": KEY_SCHEMA_V3,
                },
            ))

    # --- Explicit pp_share_mamba_hg, no slot_state_device_tensors, no dead hook ---

    def test_missing_pp_share_mamba_hg_raises_value_error(self):
        cfg = {
            "interface_v1": 1,
            "members": "127.0.0.1:9000",
            "model_revision": "k31-rev",
            "pp_share_boundaries": MINI_EDGES,
            "pp_share_full_attn_layers": MINI_FULL_ATTN,
        }
        sc = HiCacheStorageConfig(
            tp_rank=0, tp_size=4, pp_rank=0, pp_size=4,
            is_mla_model=True, model_name="kimi-k31", extra_config=cfg,
        )
        with self.assertRaisesRegex(ValueError, "requires explicit pp_share_mamba_hg"):
            self._compute_namespace(cfg, sc)

    def test_tp8_decode_12_heads_shares_canonical_keys_with_tp4_tp2(self):
        tenant_keys = []
        with patch.object(dfkv_hicache, "_MambaBouncePool", return_value=SimpleNamespace(
            num_slabs=4, slot_bytes=4096, total_bytes=16384, active_mrs=0
        )):
            for tp_size in (8, 4, 2):
                all_keys = set()
                all_groups = []
                for tp_rank in range(tp_size):
                    st = _make_stub_backend(
                        tp_rank=tp_rank, tp_size=tp_size,
                        pp_rank=0, pp_size=4, mamba_hg=12,
                        bind_runtime_layout=False,
                    )
                    st._pool_component_names["mamba"] = ("temporal", "conv0")
                    st._pool_replicated["mamba"] = False
                    pool = FakeMetaOnlyMambaPool(
                        num_mamba_layers=3, local_heads=96 // tp_size)
                    st._note_pp_share_mamba_pool(
                        "mamba", pool, ["temporal", "conv0"])
                    meta = st._pp_share_mamba_meta["mamba"]
                    self.assertEqual(meta["num_hg"], 8)
                    all_groups.extend(meta["hg_indices"])
                    all_keys.update(st._pool_keys("mamba", "page-decode"))
                self.assertEqual(sorted(all_groups), list(range(8)))
                self.assertEqual(len(all_keys), 8 * 2)  # 8 groups x temporal/conv0
                tenant_keys.append(all_keys)
        self.assertEqual(tenant_keys[0], tenant_keys[1])
        self.assertEqual(tenant_keys[0], tenant_keys[2])

        st = _make_stub_backend(
            tp_rank=0, tp_size=8, pp_rank=0, pp_size=4,
            mamba_hg=24, bind_runtime_layout=False,
        )
        with self.assertRaisesRegex(
                RuntimeError, "partial head-group objects spanning ranks"):
            st._note_pp_share_mamba_pool(
                "mamba", FakeMetaOnlyMambaPool(
                    num_mamba_layers=3, local_heads=12),
                ["temporal", "conv0"])

    def test_slot_state_device_tensors_rejected(self):
        st = _make_stub_backend(tp_rank=0, tp_size=4, pp_rank=0, pp_size=4)
        pool = FakeMetaOnlyMambaPool(
            num_mamba_layers=3, local_heads=24, slot_state_device_tensors=[object()]
        )
        with self.assertRaisesRegex(RuntimeError, "slot_state_device_tensors"):
            st._note_pp_share_mamba_pool("mamba", pool, ["temporal", "conv0"])

    def test_no_dead_canonical_pool_class_in_source(self):
        src_path = os.path.join(HERE, "..", "..", "integration", "hicache", "dfkv_hicache.py")
        with open(src_path, "r", encoding="utf-8") as fh:
            src = fh.read()
        self.assertNotIn("dfkv_canonical_pool_class", src)


@unittest.skipUnless(HAS_TORCH, "torch not installed")
class BouncePoolAndHeadSplitTorchTest(unittest.TestCase):
    """Torch-backed tests for _MambaBouncePool and the head-split I/O path."""

    def test_bounce_pool_bounded_cap_and_no_dynamic_growth(self):
        reg_log = []
        bp = dfkv_hicache._MambaBouncePool(
            per_ckpt_bytes=4096,
            slots=4,
            max_ckpts_per_slab=4,
            max_total_bytes=16384,  # 4 slabs x 4096 = 16384 B cap
            register_fn=lambda b, s: (reg_log.append((b, s)), True)[1],
        )
        self.assertEqual(bp.num_slabs, 4)
        self.assertEqual(bp.slot_bytes, 4096)
        self.assertEqual(bp.total_bytes, 16384)
        self.assertEqual(bp.active_mrs, 4)
        self.assertEqual(len(reg_log), 4)

        # Exceeding slab capacity raises ValueError instead of allocating
        with self.assertRaises(ValueError):
            with bp.lease(8192):
                pass
        self.assertEqual(bp.num_slabs, 4)
        self.assertEqual(len(reg_log), 4)

        # close() only stops leasing: registered slabs live until release
        bp.close()
        self.assertEqual(bp.num_slabs, 4)
        self.assertEqual(bp.active_mrs, 4)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            with bp.lease(4096):
                pass
        bp.release_buffers()
        self.assertEqual(bp.active_mrs, 0)
        self.assertEqual(bp.total_bytes, 0)
        self.assertEqual(bp.num_slabs, 0)

    def test_bounce_pool_rdma_register_failure_fails_closed_and_keeps_slabs(self):
        reg_calls = []

        def flaky_reg(base, size):
            reg_calls.append((base, size))
            return len(reg_calls) < 3  # 3rd slab fails

        kept = len(dfkv_hicache._ABANDONED_BOUNCE_SLABS)
        with self.assertRaisesRegex(RuntimeError, "RDMA memory registration failed"):
            dfkv_hicache._MambaBouncePool(
                per_ckpt_bytes=4096,
                slots=4,
                max_total_bytes=16384,
                register_fn=flaky_reg,
            )
        self.assertEqual(len(reg_calls), 3)
        # libdfkv cannot deregister: the two registered slabs stay alive.
        abandoned = dfkv_hicache._ABANDONED_BOUNCE_SLABS[kept:]
        self.assertEqual([int(b.data_ptr()) for b in abandoned],
                         [base for base, _ in reg_calls[:2]])
        del dfkv_hicache._ABANDONED_BOUNCE_SLABS[kept:]

    def test_bounce_pool_condition_backpressure_and_timeout(self):
        bp = dfkv_hicache._MambaBouncePool(
            per_ckpt_bytes=4096, slots=2, max_total_bytes=8192
        )
        entered = threading.Barrier(3)
        release_evt = threading.Event()
        holders_done = []

        def holder():
            with bp.lease(4096):
                entered.wait(timeout=5.0)
                release_evt.wait(timeout=5.0)
            holders_done.append(True)

        t1 = threading.Thread(target=holder)
        t2 = threading.Thread(target=holder)
        t1.start()
        t2.start()
        entered.wait(timeout=5.0)

        # With both slabs held, short timeout must raise TimeoutError
        with self.assertRaises(TimeoutError):
            with bp.lease(4096, timeout=0.05):
                pass

        # A waiter unblocks cleanly once holders release
        waiter_ok = []

        def waiter():
            with bp.lease(4096, timeout=5.0):
                waiter_ok.append(True)

        tw = threading.Thread(target=waiter)
        tw.start()
        time.sleep(0.05)
        release_evt.set()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)
        tw.join(timeout=5.0)

        self.assertEqual(len(holders_done), 2)
        self.assertEqual(waiter_ok, [True])
        st = bp.stats
        self.assertEqual(st["slots"], 2)
        self.assertEqual(st["peak_in_use"], 2)
        self.assertGreaterEqual(st["wait_count"], 2)
        bp.close()
        bp.release_buffers()

    def test_dfkv_close_orders_stop_dfkv_close_and_release(self):
        events = []
        st = _make_stub_backend(transport_mode="rdma")
        st._h = 0xCAFE
        st._lib = SimpleNamespace(
            dfkv_close=lambda h: (events.append(("dfkv_close", h)), 0)[1],
        )
        bp = dfkv_hicache._MambaBouncePool(
            per_ckpt_bytes=4096,
            slots=2,
            max_total_bytes=8192,
            register_fn=lambda b, s: True,
        )
        orig_close = bp.close

        def tracked_close(**kw):
            events.append(("stop", bp.num_slabs))
            orig_close(**kw)

        bp.close = tracked_close
        orig_release = bp.release_buffers

        def tracked_release():
            events.append(("release_buffers", bp.num_slabs))
            orig_release()

        bp.release_buffers = tracked_release
        st._mamba_bounce_pools["mamba"] = bp

        st.close()
        kinds = [e[0] for e in events]
        # Leasing stops BEFORE dfkv_close; slabs are freed STRICTLY AFTER it
        self.assertEqual(kinds, ["stop", "dfkv_close", "release_buffers"])
        self.assertEqual(bp.active_mrs, 0)
        self.assertEqual(bp.total_bytes, 0)
        self.assertEqual(st._mamba_bounce_pools, {})

    def test_head_split_v2_io_chunked_waves_and_bit_exact_cross_tp_roundtrip(self):
        """PP8*TP2 (48h -> 2 head groups) <-> PP4*TP4 (24h zero-copy) with chunked waves."""
        kv_store = {}

        def make_fake_io(backend):
            def fake_put_flat(sks, sp, ss, gated):
                import ctypes
                for k, p, s in zip(sks, sp, ss):
                    kv_store[k] = ctypes.string_at(int(p), int(s))
                return [True] * len(sks), 0

            def fake_get_flat(sks, sp, ss):
                import ctypes
                out = []
                for k, p, s in zip(sks, sp, ss):
                    val = kv_store.get(k)
                    if val is None or len(val) != int(s):
                        out.append(False)
                    else:
                        ctypes.memmove(int(p), val, int(s))
                        out.append(True)
                return out

            backend._put_flat = fake_put_flat
            backend._get_flat = fake_get_flat

        # Writer: PP4 stage 0 (layers [0,4) -> 3 KDA layers), TP2 (local_heads=48 -> 2 hg of 24)
        # Force tiny bounce pool (1 key per slab) so 5 keys trigger 5 bounded chunked waves!
        w_pool_0 = FakeTorchMambaPool(num_slots=6, num_mamba_layers=3, local_heads=48, head_dim=8)
        w_pool_1 = FakeTorchMambaPool(num_slots=6, num_mamba_layers=3, local_heads=48, head_dim=8)
        torch.manual_seed(42)
        w_pool_0.temporal_buffer.normal_()
        w_pool_0.conv_buffer[0].normal_()
        w_pool_1.temporal_buffer.normal_()
        w_pool_1.conv_buffer[0].normal_()

        writers = []
        for tp_r, pool in ((0, w_pool_0), (1, w_pool_1)):
            st = _make_stub_backend(
                tp_rank=tp_r, tp_size=2, pp_rank=0, pp_size=4,
                bind_runtime_layout=False,
            )
            st.registered_pools["mamba"] = pool
            st._pool_component_names["mamba"] = ("temporal", "conv0")
            st._pool_replicated["mamba"] = False
            st._note_pp_share_mamba_pool("mamba", pool, ["temporal", "conv0"])
            # Shrink pool to 1 key/slab, 2 slabs to exercise chunked waves on 5 keys
            per_ckpt = st._mamba_bounce_pools["mamba"]._per_ckpt_bytes
            st._mamba_bounce_pools["mamba"].close(wait_in_use=False)
            st._mamba_bounce_pools["mamba"].release_buffers()
            st._mamba_bounce_pools["mamba"] = dfkv_hicache._MambaBouncePool(
                per_ckpt, slots=2, max_ckpts_per_slab=1, max_total_bytes=per_ckpt * 2
            )
            make_fake_io(st)
            writers.append((st, pool))

        keys = [f"k{i}" for i in range(5)]
        indices = torch.tensor([0, 1, 2, 3, 4], dtype=torch.int64)
        tr = PoolTransfer(name="mamba", host_indices=indices, keys=keys)

        for st, pool in writers:
            res, io = st._v2_io([tr], putting=True)
            self.assertEqual(res["mamba"], [True] * 5)
            # The head-split path still calls get_page_buffer_meta (its guards).
            self.assertEqual(pool.meta_calls, 1)
            # Bounded slab count never grew during 5-key chunked waves
            self.assertEqual(st._mamba_bounce_pools["mamba"].num_slabs, 2)
            self.assertEqual(st._mamba_bounce_pools["mamba"].stats["lease_count"], 1)

        # Readers: PP4*TP4 (local_heads=24 -> ZERO-COPY path, no bounce pool instantiated!)
        for tp4_r in range(4):
            r_pool = FakeTorchMambaPool(num_slots=6, num_mamba_layers=3, local_heads=24, head_dim=8)
            rst = _make_stub_backend(
                tp_rank=tp4_r, tp_size=4, pp_rank=0, pp_size=4,
                bind_runtime_layout=False,
            )
            rst.registered_pools["mamba"] = r_pool
            rst._pool_component_names["mamba"] = ("temporal", "conv0")
            rst._pool_replicated["mamba"] = False
            rst._note_pp_share_mamba_pool("mamba", r_pool, ["temporal", "conv0"])
            self.assertNotIn("mamba", rst._mamba_bounce_pools)
            make_fake_io(rst)
            res, _ = rst._v2_io([tr], putting=False)
            self.assertEqual(res["mamba"], [True] * 5)

            # Bit-exact comparison against corresponding 24-head slice of TP2 writer!
            src_pool = w_pool_0 if tp4_r < 2 else w_pool_1
            local_g = tp4_r % 2
            h0, h1 = local_g * 24, (local_g + 1) * 24
            self.assertTrue(torch.equal(
                r_pool.temporal_buffer[:5],
                src_pool.temporal_buffer[:5, :, :, h0:h1, :, :],
            ))
            src_c = src_pool.conv_buffer[0][:5].view(5, 3, 1, 3, 3, 2, 24 * 8)[:, :, :, :, :, local_g, :]
            dst_c = r_pool.conv_buffer[0][:5].view(5, 3, 1, 3, 3, 24 * 8)
            self.assertTrue(torch.equal(dst_c, src_c))

        # Reverse direction: head-split GET (chunked waves) back into clean TP2 pool
        r2_pool = FakeTorchMambaPool(num_slots=6, num_mamba_layers=3, local_heads=48, head_dim=8)
        rst2, _ = writers[0]
        rst2.registered_pools["mamba"] = r2_pool
        res, _ = rst2._v2_io([tr], putting=False)
        self.assertEqual(res["mamba"], [True] * 5)
        self.assertEqual(r2_pool.meta_calls, 1)
        self.assertTrue(torch.equal(r2_pool.temporal_buffer[:5], w_pool_0.temporal_buffer[:5]))
        self.assertTrue(torch.equal(r2_pool.conv_buffer[0][:5], w_pool_0.conv_buffer[0][:5]))

        # No physical layout from get_page_buffer_meta: the head-split path fails closed
        r2_pool.force_meta_return = (None, None)
        with self.assertRaisesRegex(RuntimeError, "no physical layout"):
            rst2._v2_io([tr], putting=False)

        for st, _ in writers:
            st.close()

    def test_head_split_pages_fail_when_no_slab_frees_up(self):
        """A stuck slab holder fails this pool's pages instead of blocking."""
        pool = FakeTorchMambaPool(num_slots=8, num_mamba_layers=3, local_heads=48, head_dim=8)
        st = _make_stub_backend(tp_rank=0, tp_size=2, pp_rank=0, pp_size=4,
                                bind_runtime_layout=False)
        st.registered_pools["mamba"] = pool
        st._pool_component_names["mamba"] = ("temporal", "conv0")
        st._pool_replicated["mamba"] = False
        st._note_pp_share_mamba_pool("mamba", pool, ["temporal", "conv0"])
        st._put_flat = lambda *a: self.fail("no I/O without a slab")
        st._get_flat = lambda *a: self.fail("no I/O without a slab")
        bp = st._mamba_bounce_pools["mamba"]
        held = [bp.lease(1) for _ in range(bp.num_slabs)]
        for lease in held:
            lease.__enter__()
        try:
            chunked = [f"k{i}" for i in range(bp.max_keys_per_slab + 1)]
            self.assertLessEqual(len(chunked), 8)
            for keys in (["k0"], chunked):  # fast path, chunked waves
                indices = torch.arange(len(keys), dtype=torch.int64)
                tr = PoolTransfer(name="mamba", host_indices=indices, keys=keys)
                with patch.object(dfkv_hicache, "_MAMBA_BOUNCE_LEASE_TIMEOUT_S", 0.05):
                    for putting in (True, False):
                        res, _ = st._v2_io([tr], putting=putting)
                        self.assertEqual(res["mamba"], [False] * len(keys))
        finally:
            for lease in held:
                lease.__exit__(None, None, None)
        st.close()


if __name__ == "__main__":
    unittest.main()
