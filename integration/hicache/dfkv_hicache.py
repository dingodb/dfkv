"""DingoFS HiCache storage backend for SGLang (loaded via --hicache-storage-backend
dynamic). Zero-copy v1 path: hands raw host-buffer pointers from
mem_pool_host.get_page_buffer_meta() straight to the DingoFS KV client (C ABI).

Object keys use the shared binary, length-framed pool-key schema. MLA stores one
packed object per page, shared by default or TP-local for non-replicated KV.
The latter requires a confirmed single host pool. MHA stores
separate K/V components per TP rank. Pipeline-parallel rank is always an
explicit coordinate when enabled, so stages holding different layer slices do
not collide. No delimiter rendering participates in storage identity.

This file is the production plugin. On a GPU host it imports the real SGLang
HiCacheStorage; the test harness supplies a no-torch shim with the same surface.
"""
from __future__ import annotations

import collections
import contextlib
import ctypes
import functools
import hashlib
import inspect
import threading
import logging
import math
import os
import queue
import sys
import time
import weakref
from typing import List, Optional

from sglang.srt.mem_cache.hicache_storage import HiCacheStorage, HiCacheStorageConfig
from dfkv_common import (
    DfkvClientOptionsV2,
    KEY_SCHEMA_V3,
    SGLANG_HICACHE_V3,
    apply_rank_local_rail_affinity,
    canonical_namespace,
    reject_namespace_override,
    make_client_options_v2,
    make_key_array,
    make_key_buffer,
    pool_key_hash_field,
    sg_key,
    shard_key_affixes,
)
from dfkv_common import cabi as dfkv_cabi
from dfkv_common.background import SKIP_SNAPSHOT, ClientWorker
from dfkv_common.client_metrics import read_native_snapshot
from dfkv_common.block_size import get_max_block_bytes, validate_object_sizes
from dfkv_common.config_check import validate_extra_config
from dfkv_common.replay_trace import ReplayTraceWriter as _ReplayTraceWriter

from dfkv_access_log import (access_log, configure as _configure_access_log,
                            apply_hot as _access_log_apply_hot,
                            fmt_bytes as _fmt_bytes, fmt_pools as _fmt_pools,
                            fmt_pool_results as _fmt_pool_results)
import dfkv_hot_config as _hot_config
from dfkv_metrics import Metrics as _Metrics, ClientStatsPoller as _ClientStatsPoller
from dfkv_telemetry import metrics as _push_metrics, config as _tcfg
from dfkv_telemetry import tracing as _tracing


# The module carries no logger of its own historically (observability rides the
# access log / tracing spans). One is added here for the read-reject diagnostic,
# which must land in the ENGINE log next to SGLang's "0 pages verified across
# ranks" line to be readable as a pair.
_log = logging.getLogger(__name__)

_hot_config_lock = threading.Lock()
_hot_config_users = 0


def _acquire_hot_config(cfg: dict, rank: int) -> bool:
    """Count only backends that actually acquired a watcher."""
    global _hot_config_users
    with _hot_config_lock:
        if _hot_config_users == 0:
            _hot_config.register("access_log", _access_log_apply_hot)
            previous = _hot_config._watcher
            try:
                watcher = _hot_config.start(cfg, tp_rank=rank)
            except Exception:
                # start() publishes its singleton before Thread.start(). A
                # failed first launch must not poison the next acquisition.
                if previous is None and _hot_config._watcher is not None:
                    _hot_config.stop()
                raise
            if watcher is None:
                return False
        _hot_config_users += 1
        return True


def _release_hot_config() -> None:
    """Stop the watcher only after its last live backend has closed."""
    global _hot_config_users
    with _hot_config_lock:
        if _hot_config_users <= 0:
            raise RuntimeError("unbalanced HiCache hot-config release")
        _hot_config_users -= 1
        if _hot_config_users == 0:
            _hot_config.stop()


def _gpu_load_fence_enabled() -> bool:
    return os.environ.get("DFKV_GPU_LOAD_FENCE", "1") == "1"


def _gpu_load_fence(device=None) -> None:
    """Order GPUDirect RDMA writes before subsequent CUDA kernels.

    The GPUDirect RDMA design guide (Synchronization and Memory Ordering)
    requires that writes landing via the GPU BAR complete before the CPU
    thread returns to launch dependent kernels; a completion reaped from the
    CQ proves transmission, not arrival in device memory. Drivers reject
    CU_POINTER_ATTRIBUTE_SYNC_MEMOPS on VMM/cuMemMap pools (vLLM LBHNC), so
    the connector issues a device synchronization as the ordering fence
    after any hit scatter. ``device`` is the GPU the bytes landed on; None
    synchronizes the calling thread's current device. Disable with
    DFKV_GPU_LOAD_FENCE=0.
    """
    if not _gpu_load_fence_enabled():
        return
    import torch
    if torch.cuda.is_available():
        torch.cuda.synchronize(device)


def _cuda_device_of(pool) -> Optional[int]:
    """CUDA device index of a device pool's buffers, if they say."""
    for attr in ("kv_buffer", "k_buffer", "index_k_with_scale_buffer"):
        tensors = getattr(pool, attr, None)
        if tensors is None or len(tensors) == 0:
            continue
        device = getattr(tensors[0], "device", None)
        if getattr(device, "type", None) != "cuda":
            return None
        index = getattr(device, "index", None)
        if isinstance(index, int) and not isinstance(index, bool):
            return index
    return None


_FLAG_IS_MLA = 0x1

# Historical/default width: ConnectX-era max_sge=30 and SGE[0] carries the wire
# prefix, leaving 29 payload segments. The live width comes from
# dfkv_max_sg_segs and is encoded in the binary physical key. It is therefore a
# compatibility boundary, not just a local batching knob: clients with
# different HCA limits safely miss instead of interpreting a different layer
# grouping. Mirrors the vLLM connector's default and reasoning.
SG_DEFAULT_WIDTH = 29


def _truthy(v) -> bool:
    if isinstance(v, str):
        return v.strip().lower() not in ("", "0", "false", "no", "off")
    return bool(v)


def _pp_share_edges(value) -> Optional[tuple]:
    """``pp_share_boundaries``: the model's layer edges ``[0, ..., N]``.

    Every instance of one ``model_revision`` that shares pages across PP
    sizes stores each page as one object per segment between consecutive
    edges, keyed by the segment's absolute layer range, so a stage of any
    PP size whose layer range falls on edges reads and writes the same
    objects. Absent means off: objects follow the stage (stock keys).
    """
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) < 2:
        raise ValueError(
            f"pp_share_boundaries must be a list of layer edges [0, ..., N], "
            f"got {value!r}")
    edges = []
    for edge in value:
        if isinstance(edge, bool) or not isinstance(edge, int):
            raise ValueError(
                f"pp_share_boundaries holds integer layer numbers, got {value!r}")
        edges.append(edge)
    if edges[0] != 0 or any(b >= e for b, e in zip(edges, edges[1:])):
        raise ValueError(
            f"pp_share_boundaries must start at 0 and strictly increase, "
            f"got {value!r}")
    return tuple(edges)


# extra_config keys that select the stored bytes' identity. A misspelt one is
# not read, its default applies, and instances that should be told apart
# share keys; so a key that is not one of them but nearly is fails startup.
_IDENTITY_KEYS = ("model_revision", "tenant_id", "kv_cache_dtype",
                  "prefill_cp_storage_layout", "bind_runtime_layout",
                  "pp_share_boundaries", "pp_share_mamba_hg",
                  "pp_share_full_attn_layers", "mamba_ssm_dtype",
                  "cp_tp_group_sharing")
# extra_config keys read as integers.
_INTEGER_KEYS = ("page_size", "layer_num", "dtype_tag", "head_num", "head_dim",
                 "dp_size", "mds_poll_ms", "batch_concurrency", "rdma_depth",
                 "pp_share_mamba_hg")


def _pp_share_mamba_hg_value(value) -> Optional[int]:
    """Canonical KDA/Mamba head-group width (e.g. 24 or 12) for cross-TP share."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(
            f"pp_share_mamba_hg must be a positive integer, got {value!r}")
    return int(value)


def _pp_share_full_layers_value(value, total_layers: int) -> Optional[tuple]:
    """Optional explicit 0-indexed global full-attention layer ids."""
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError(
            f"pp_share_full_attn_layers must be a non-empty list of ints, got {value!r}")
    ids = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int):
            raise ValueError(
                f"pp_share_full_attn_layers holds integer layer ids, got {value!r}")
        if item < 0 or item >= total_layers:
            raise ValueError(
                f"pp_share_full_attn_layers entry {item} out of [0, {total_layers})")
        ids.append(item)
    if len(set(ids)) != len(ids):
        raise ValueError(
            f"pp_share_full_attn_layers must not contain duplicates: {value!r}")
    return tuple(sorted(ids))


def _resolve_pp_stage_range(num_hidden_layers: int, pp_rank: int, pp_size: int) -> tuple[int, int]:
    """Absolute [begin, end) layer range for this PP stage, consuming
    SGLANG_PP_LAYER_PARTITION identically to sglang.srt.distributed.utils.get_pp_indices."""
    if pp_size <= 1:
        return 0, int(num_hidden_layers)
    try:
        from sglang.srt.distributed.utils import get_pp_indices
        begin, end = get_pp_indices(int(num_hidden_layers), int(pp_rank), int(pp_size))
        return int(begin), int(end)
    except ImportError:
        pass
    part_str = os.getenv("SGLANG_PP_LAYER_PARTITION", None)
    if part_str is not None:
        parts = [int(x.strip()) for x in part_str.split(",")]
        if len(parts) != pp_size:
            raise ValueError(
                f"SGLANG_PP_LAYER_PARTITION has {len(parts)} entries != pp_size={pp_size}")
        if sum(parts) != num_hidden_layers:
            raise ValueError(
                f"SGLANG_PP_LAYER_PARTITION sums to {sum(parts)} != num_hidden_layers={num_hidden_layers}")
        begin = sum(parts[:pp_rank])
        return begin, begin + parts[pp_rank]
    base = num_hidden_layers // pp_size
    rem = num_hidden_layers % pp_size
    if pp_rank >= pp_size - rem:
        without = pp_size - rem
        begin = pp_rank * (base + 1) - without
        return begin, begin + base + 1
    begin = pp_rank * base
    return begin, begin + base


def _discover_hybrid_full_attn_layers(cfg: dict, num_hidden_layers: int) -> Optional[tuple]:
    """Discover 0-indexed global full-attention layer ids for hybrid linear-attention
    models (e.g. Kimi-K3.1) without requiring SGLang engine edits."""
    explicit = _pp_share_full_layers_value(
        cfg.get("pp_share_full_attn_layers"), num_hidden_layers)
    if explicit is not None:
        return explicit
    model_path = cfg.get("model_path")
    if not model_path:
        try:
            from sglang.srt.runtime_context import get_model
            model_path = getattr(get_model(), "model_path", None)
        except Exception:
            model_path = None
    if not model_path:
        return None
    config_path = os.path.join(str(model_path), "config.json")
    if not os.path.isfile(config_path):
        return None
    import json as _json
    with open(config_path, "r", encoding="utf-8") as fh:
        data = _json.load(fh)
    text_cfg = data.get("text_config", data) if isinstance(data, dict) else {}
    lin_cfg = text_cfg.get("linear_attn_config") if isinstance(text_cfg, dict) else None
    if not isinstance(lin_cfg, dict):
        return None
    raw_full = lin_cfg.get("full_attn_layers")
    if not raw_full:
        return None
    cfg_layers = text_cfg.get("num_hidden_layers")
    if cfg_layers is not None and int(cfg_layers) != int(num_hidden_layers):
        raise RuntimeError(
            f"pp_share_boundaries ends at {num_hidden_layers}, but "
            f"{config_path} states num_hidden_layers={cfg_layers}")
    raw_kda = lin_cfg.get("kda_layers")
    if (not isinstance(raw_full, (list, tuple))
            or not isinstance(raw_kda, (list, tuple)) or not raw_kda
            or any(isinstance(x, bool) or not isinstance(x, int)
                   for x in tuple(raw_full) + tuple(raw_kda))):
        raise RuntimeError(
            f"cannot infer the layer-number base in {config_path}: "
            "full_attn_layers and kda_layers must both be integer lists; "
            "pass pp_share_full_attn_layers explicitly")

    def partitions_layers(full_ids, kda_ids) -> bool:
        return (len(full_ids) + len(kda_ids) == num_hidden_layers
                and set(full_ids) | set(kda_ids) == set(range(num_hidden_layers)))

    # Kimi writes 1-based ids, GLM5Next writes 0-based ids. A complete,
    # disjoint partition identifies the convention without a model-name
    # special case. Missing, overlapping, duplicated or out-of-range lists
    # fit neither convention (and cannot fit both), so fail closed.
    zero_based = partitions_layers(raw_full, raw_kda)
    one_based = partitions_layers(
        tuple(x - 1 for x in raw_full), tuple(x - 1 for x in raw_kda))
    if zero_based == one_based:
        raise RuntimeError(
            f"cannot unambiguously infer full_attn_layers in {config_path}: "
            f"full_attn_layers/kda_layers must partition range({num_hidden_layers}) "
            "in exactly one of 0-based or 1-based numbering; pass "
            "pp_share_full_attn_layers explicitly (0-based)")
    full_ids = raw_full if zero_based else tuple(x - 1 for x in raw_full)
    return tuple(sorted(full_ids))


def _normalize_dtype_token(value) -> str:
    s = str(value or "").strip().lower()
    if s.startswith("torch."):
        s = s[6:]
    aliases = {"bf16": "bfloat16", "fp16": "float16", "fp32": "float32"}
    return aliases.get(s, s)


def _detect_hybrid_from_model_config(cfg: dict) -> bool:
    """Best-effort hybrid-SSM detection before _key_namespace is finalized."""
    if cfg.get("pp_share_full_attn_layers") is not None:
        return True
    model_path = cfg.get("model_path")
    if not model_path:
        try:
            from sglang.srt.runtime_context import get_model
            model_path = getattr(get_model(), "model_path", None)
        except Exception:
            model_path = None
    if not model_path:
        return False
    config_path = os.path.join(str(model_path), "config.json")
    if not os.path.isfile(config_path):
        return False
    try:
        import json as _json
        with open(config_path, "r", encoding="utf-8") as fh:
            data = _json.load(fh)
        text_cfg = data.get("text_config", data) if isinstance(data, dict) else {}
        if not isinstance(text_cfg, dict):
            return False
        lin_cfg = text_cfg.get("linear_attn_config")
        if isinstance(lin_cfg, dict) and bool(lin_cfg.get("full_attn_layers")):
            return True
        layer_types = text_cfg.get("layer_types")
        if isinstance(layer_types, (list, tuple)) and any(
            isinstance(t, str) and any(k in t.lower() for k in ("linear", "mamba", "kda"))
            for t in layer_types
        ):
            return True
        return bool(text_cfg.get("mamba_d_state") or text_cfg.get("linear_num_key_heads"))
    except Exception as exc:
        _log.warning("dfkv: cannot read %s to detect a hybrid model, "
                     "treating it as non-hybrid: %s", config_path, exc)
        return False


def _resolve_cp_tp_group_sharing(declared, parallel) -> Optional[bool]:
    """Whether Prefill-CP shares the TP group, or None when unknown.

    SGLang's resolved value is authoritative. extra_config may state it for
    a build that does not report it, and must agree when both do.
    """
    declared = None if declared is None else _truthy(declared)
    reported = (
        bool(parallel.enable_cp_tp_group_sharing)
        if parallel is not None and hasattr(parallel, "enable_cp_tp_group_sharing")
        else None
    )
    if declared is not None and reported is not None and declared != reported:
        raise RuntimeError(
            f"extra_config cp_tp_group_sharing={declared} contradicts "
            f"SGLang enable_cp_tp_group_sharing={reported}")
    return reported if reported is not None else declared


# Registered bounce slabs of pools given up before dfkv_close (see abandon()).
_ABANDONED_BOUNCE_SLABS: list = []

# Longest a head-split Mamba transfer waits for a free bounce slab. Holders
# release it after native I/O, which has its own 10 s timeouts per call.
_MAMBA_BOUNCE_LEASE_TIMEOUT_S = 30.0


class _MambaBouncePool:
    """Strictly bounded, pre-allocated (optionally pinned + RDMA-registered)
    CPU byte slab pool for head-split Mamba cross-TP transfers (e.g. PP8·TP2 -> H_g=24).

    Guarantees:
    - Fixed total memory ceiling (NEVER allocates new slabs on the I/O path,
      zero orphaned buffers).
    - Strict RDMA registration: failure raises RuntimeError at initialization
      (never silently swallowed).
    - Backpressure wait via threading.Condition when all slabs are in flight.
    - libdfkv cannot deregister memory: a registered slab must outlive the
      native handle. release_buffers() runs only after dfkv_close; a pool
      given up while the handle is open is abandon()ed, its slabs kept.
    - Never instantiated on zero-copy topologies where local_heads == H_g.
    """

    DEFAULT_MAX_TOTAL_BYTES = 128 * 1024 * 1024  # 128 MiB hard cap per rank

    def __init__(
        self,
        per_ckpt_bytes: int,
        *,
        slots: int = 4,
        max_ckpts_per_slab: int = 4,
        max_total_bytes: Optional[int] = None,
        register_fn=None,
    ):
        self._per_ckpt_bytes = max(64, (int(per_ckpt_bytes) + 63) & ~63)
        slots = max(1, int(slots))
        max_ckpts_per_slab = max(1, int(max_ckpts_per_slab))
        budget = int(
            max_total_bytes if max_total_bytes is not None
            else self.DEFAULT_MAX_TOTAL_BYTES)
        if self._per_ckpt_bytes > budget:
            raise ValueError(
                f"Mamba bounce per-checkpoint buffer {self._per_ckpt_bytes} B "
                f"exceeds the {budget} B hard cap; reduce the canonical layer/"
                "head-group object size instead of exceeding the bounce-pool limit")
        slots = max(1, min(slots, budget // self._per_ckpt_bytes))
        ckpts_per_slab = max(
            1, min(max_ckpts_per_slab, budget // (slots * self._per_ckpt_bytes))
        )
        self._max_keys_per_slab = ckpts_per_slab
        self._slot_bytes = ckpts_per_slab * self._per_ckpt_bytes
        self._slots = slots
        self._max_total_bytes = self._slot_bytes * slots
        self._register_fn = register_fn
        self._cond = threading.Condition(threading.Lock())
        self._free: collections.deque = collections.deque()
        self._all_slabs: list = []
        self._registered_regions: list[tuple[int, int]] = []
        self._in_use = 0
        self._peak_in_use = 0
        self._lease_count = 0
        self._wait_count = 0
        self._closed = False
        try:
            for _ in range(slots):
                self._free.append(self._alloc_slab(self._slot_bytes))
        except Exception:
            self.abandon()
            raise

    @property
    def slot_bytes(self) -> int:
        return self._slot_bytes

    @property
    def max_keys_per_slab(self) -> int:
        return self._max_keys_per_slab

    @property
    def total_bytes(self) -> int:
        return sum(int(buf.numel()) for buf in self._all_slabs)

    @property
    def num_slabs(self) -> int:
        return len(self._all_slabs)

    @property
    def active_mrs(self) -> int:
        return len(self._registered_regions)

    @property
    def stats(self) -> dict:
        with self._cond:
            return {
                "slots": self._slots,
                "slot_bytes": self._slot_bytes,
                "total_bytes": sum(int(buf.numel()) for buf in self._all_slabs),
                "max_total_bytes": self._max_total_bytes,
                "active_mrs": len(self._registered_regions),
                "in_use": self._in_use,
                "peak_in_use": self._peak_in_use,
                "lease_count": self._lease_count,
                "wait_count": self._wait_count,
                "closed": self._closed,
            }

    def _alloc_slab(self, nbytes: int):
        import torch
        pin = False
        try:
            pin = bool(torch.cuda.is_available())
        except Exception:
            pin = False
        buf = torch.empty((nbytes,), dtype=torch.uint8, pin_memory=pin)
        if self._register_fn is not None:
            base = int(buf.data_ptr())
            size = int(buf.numel())
            ok = self._register_fn(base, size)
            if not ok:
                raise RuntimeError(
                    f"RDMA memory registration failed for _MambaBouncePool "
                    f"slab base={base:#x} size={size}"
                )
            self._registered_regions.append((base, size))
        self._all_slabs.append(buf)
        return buf

    @contextlib.contextmanager
    def lease(self, need_bytes: int, timeout: Optional[float] = None):
        need = max(1, int(need_bytes))
        if need > self._slot_bytes:
            raise ValueError(
                f"_MambaBouncePool lease need_bytes={need} exceeds fixed "
                f"slab capacity {self._slot_bytes} (chunk caller batch first)"
            )
        deadline = (time.monotonic() + timeout) if timeout is not None else None
        with self._cond:
            waited = False
            while not self._free and not self._closed:
                if not waited:
                    self._wait_count += 1
                    waited = True
                if deadline is not None:
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        raise TimeoutError(
                            f"_MambaBouncePool exhausted ({self._slots} slabs busy) "
                            f"after {timeout}s"
                        )
                    self._cond.wait(timeout=rem)
                else:
                    self._cond.wait()
            if self._closed:
                raise RuntimeError("_MambaBouncePool is closed")
            buf = self._free.popleft()
            self._in_use += 1
            self._lease_count += 1
            if self._in_use > self._peak_in_use:
                self._peak_in_use = self._in_use
        try:
            yield buf
        finally:
            with self._cond:
                self._in_use -= 1
                if not self._closed:
                    self._free.append(buf)
                self._cond.notify_all()

    def close(self, *, wait_in_use: bool = True, timeout: float = 5.0) -> None:
        """Stop issuing new leases. The slabs stay alive (and registered)
        until release_buffers(), which runs after dfkv_close."""
        with self._cond:
            self._closed = True
            self._cond.notify_all()
            if wait_in_use and self._in_use > 0:
                deadline = time.monotonic() + max(0.0, float(timeout))
                while self._in_use > 0:
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        break
                    self._cond.wait(timeout=rem)

    def release_buffers(self) -> None:
        """Drop all backing slab references. Only after dfkv_close."""
        with self._cond:
            self._closed = True
            self._free.clear()
            self._all_slabs.clear()
            self._registered_regions.clear()
            self._cond.notify_all()

    def abandon(self) -> None:
        """Give up the pool while the native handle stays open. Registered
        slabs cannot be deregistered, and freeing one would leave libdfkv a
        memory region over memory that may be reused, so they are kept for
        the life of the process. Happens only when registration fails."""
        with self._cond:
            self._closed = True
            if self._registered_regions:
                _ABANDONED_BOUNCE_SLABS.extend(self._all_slabs)
            self._free.clear()
            self._all_slabs.clear()
            self._registered_regions.clear()
            self._cond.notify_all()


_REMOVED_PP_SHARE_KEYS = (
    "pp_share_mamba_tp_size",
    "pp_share_mamba_tp_rank",
    "pp_share_write_only",
    "pp_share_mamba_write_skip",
)


def _validate_extra_config(cfg: dict) -> None:
    """Refuse removed/unsupported keys, misspelt identity keys, and non-integer integer keys."""
    for removed in _REMOVED_PP_SHARE_KEYS:
        if removed in cfg:
            raise ValueError(
                f"extra_config key {removed!r} is unsupported and was removed "
                "(unverified Decode write-back / Mamba TP override)"
            )
    validate_extra_config(
        cfg, identity_keys=_IDENTITY_KEYS, integer_keys=_INTEGER_KEYS,
        hints={"dtype_tag": " (a dtype name goes in kv_cache_dtype)"})


def _physical_axis(cfg: dict, name: str) -> tuple[int, int]:
    """Parse one physical sharding axis without accepting lossy coercions."""
    size_key = f"{name}_size"
    rank_key = f"{name}_rank"

    def _integer(value, field):
        if isinstance(value, bool):
            raise ValueError(f"{field} must be an integer")
        if isinstance(value, int):
            return value
        if isinstance(value, str):
            text = value.strip()
            if text and text.isascii() and text.isdecimal():
                return int(text)
        raise ValueError(f"{field} must be an integer")

    size = _integer(cfg.get(size_key, 1), size_key)
    if size < 1 or size > 0xFFFFFFFF:
        raise ValueError(f"{size_key} must be in [1, 4294967295]")
    if rank_key not in cfg:
        if size > 1:
            raise ValueError(
                f"{rank_key} is required when {size_key} is greater than 1")
        return size, 0
    rank = _integer(cfg[rank_key], rank_key)
    if rank < 0 or rank >= size:
        raise ValueError(f"{rank_key} must be in [0, {size})")
    return size, rank


def _probe_parallel_context():
    """SGLang's parallel context, and why there is none.

    Returns ``(context, None)``, or ``(None, None)`` when this SGLang build
    has no parallel-context API at all, or ``(None, exc)`` when the API is
    there and did not deliver: the state is not initialized yet, or it has
    changed shape. The two failures are not alike. A build without the API
    describes its only CP axis in ``HiCacheStorageConfig``; a build with it
    may run decode CP, whose coordinates exist nowhere else.
    """
    try:
        try:
            from sglang.srt.runtime_context import get_parallel
        except ImportError:
            from sglang.srt.distributed import get_parallel
    except ImportError:
        return None, None
    try:
        return get_parallel(), None
    except (ImportError, AttributeError, AssertionError, RuntimeError) as exc:
        return None, exc


def _load_parallel_context():
    """Return SGLang's initialized parallel context when available."""
    return _probe_parallel_context()[0]


def _resolve_local_physical_rank(parallel=None) -> int:
    """Resolve the node-local process/device coordinate used for HCA affinity.

    This is deliberately independent of TP/DP/PCP/DCP semantics. SGLang's
    world-group local rank is the cross-platform device-assignment coordinate
    for CUDA/ROCm, NPU, XPU, and MUSA backends.
    """
    if parallel is None:
        parallel = _load_parallel_context()
    group = None
    if parallel is not None:
        try:
            group = parallel.world_group
        except (AttributeError, AssertionError, RuntimeError):
            pass
    if group is None:
        try:
            from sglang.srt.distributed.parallel_state import get_world_group
            group = get_world_group()
        except (ImportError, AttributeError, AssertionError, RuntimeError):
            pass
    rank = getattr(group, "local_rank", None) if group is not None else None
    if isinstance(rank, bool):
        raise ValueError("SGLang world-group local_rank must be an integer")
    try:
        rank = int(rank)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "rail_affinity requires SGLang world_group.local_rank; "
            "TP/DP/PCP/DCP ranks are not physical affinity coordinates"
        ) from exc
    if rank < 0:
        raise ValueError("SGLang world-group local_rank must be non-negative")
    return rank


def _runtime_flag(parallel, name: str):
    if parallel is None:
        return None
    try:
        value = getattr(parallel, name)
    except (AttributeError, AssertionError, RuntimeError):
        return None
    return bool(value)


def _resolve_prefill_cp_storage_layout(
    cfg: dict,
    *,
    is_mla: bool,
    pcp_size: int,
    dcp_size: int,
    parallel,
    attn_tp_rank: Optional[int] = None,
) -> Optional[str]:
    """Validate the explicit CP storage identity contract.

    SGLang's ``is_mla_model`` establishes TP replication, not a permanent
    promise that every future CP implementation stores replicated bytes. CP
    deployments therefore declare the storage layout explicitly; ambiguous or
    truly sharded layouts fail closed instead of aliasing distinct payloads.

    Two MLA+CP layouts are supported, distinguished by whether the CP ranks
    hold the same bytes:

    ``replicated``
        Every CP rank holds identical latent bytes. One rank is elected the
        writer and all ranks share its key, so L3 stores one copy.
    ``per_cp_rank``
        Each CP rank holds a *different* payload, so each rank persists under
        its own CP key coordinate and every elected replica writer writes.
        This is the layout required by ``enable_dsa_cache_layer_split``, where
        the DSA cache is split by layer across the CP ranks; it is rejected
        without that flag because duplicating replicated bytes ``pcp_size``
        times would waste L3 capacity rather than enable anything.
    """
    accepted = ("replicated", "sharded", "per_cp_rank")
    raw = cfg.get("prefill_cp_storage_layout")
    if raw is not None:
        if not isinstance(raw, str):
            raise ValueError(
                "prefill_cp_storage_layout must be one of " + ", ".join(accepted)
            )
        raw = raw.strip().lower()
        if raw not in accepted:
            raise ValueError(
                "prefill_cp_storage_layout must be one of " + ", ".join(accepted)
            )
    if pcp_size <= 1:
        return raw
    if not is_mla:
        if raw is not None:
            raise ValueError(
                "prefill_cp_storage_layout is supported only for rank-replicated MLA"
            )
        return None
    layer_split = _runtime_flag(parallel, "enable_dsa_cache_layer_split")
    if raw is None:
        raise ValueError(
            "MLA with attention CP requires an explicit "
            "prefill_cp_storage_layout: 'per_cp_rank' when "
            "enable_dsa_cache_layer_split splits the DSA cache across CP "
            "ranks, otherwise 'replicated'; sharded CP is unsupported"
        )
    if raw == "sharded":
        raise ValueError(
            "prefill_cp_storage_layout='sharded' is unsupported: SGLang elects "
            "one MLA storage writer, so dfkv cannot persist every CP shard. "
            "Use 'per_cp_rank' when every CP rank runs its own backend"
        )
    if dcp_size > 1:
        # Physical object keys carry only the PCP coordinate, so a second CP
        # axis would alias distinct DCP shards onto one key.
        raise ValueError(
            f"{raw} Prefill-CP storage is incompatible with DCP; "
            "keep distinct DCP storage coordinates"
        )
    prefill_enabled = _runtime_flag(parallel, "enable_prefill_cp")
    if prefill_enabled is False:
        raise ValueError(
            f"prefill_cp_storage_layout='{raw}' requires enable_prefill_cp"
        )
    if raw == "replicated":
        if layer_split:
            raise ValueError(
                "replicated Prefill-CP storage is incompatible with "
                "enable_dsa_cache_layer_split: the CP ranks hold different "
                "layers, so use prefill_cp_storage_layout='per_cp_rank'"
            )
        return raw
    if not layer_split:
        raise ValueError(
            "prefill_cp_storage_layout='per_cp_rank' requires "
            "enable_dsa_cache_layer_split; replicated CP ranks hold identical "
            "bytes and must share one key"
        )
    if attn_tp_rank is None:
        # Writer election compares the attention-TP rank, because the latent is
        # replicated across attn-TP but not across CP. Without that coordinate
        # the election degrades to the global tp_rank, electing a single writer
        # for the whole world and silently dropping pcp_size-1 of the shards.
        raise ValueError(
            "prefill_cp_storage_layout='per_cp_rank' requires SGLang's "
            "attn_tp_rank so one writer is elected per CP rank"
        )
    return raw

def _resolve_parallel_coordinates(
    cfg: dict,
    parallel=None,
    *,
    probe=None,
    storage_config=None,
    sources: Optional[dict] = None,
) -> tuple[tuple[int, int], tuple[int, int], Optional[int]]:
    """Resolve SGLang's physical CP coordinates, with explicit overrides.

    Recent SGLang releases do not copy attention-CP/DCP coordinates into the
    dynamic HiCache backend's ``extra_config``. Discover them from the initialized
    parallel state so sharded ranks cannot alias the default ``0/1`` keys.

    Without the parallel state an axis that ``extra_config`` does not give is
    never assumed to be unsharded just because nothing said otherwise: a rank
    of a sharded deployment that stores under ``0/1`` reads another rank's
    bytes as its own, with matching sizes. An axis is then taken from
    ``storage_config`` where it carries both its size and its rank: PCP from
    ``attn_cp_size``/``attn_cp_rank`` (which SGLang always passes), DCP from
    ``dcp_size``/``dcp_rank`` (which builds with decode CP pass). Otherwise
    DCP is ``0/1`` only on a build that has no parallel-context API and so no
    decode CP; when the API is there but failed, the coordinate is unknown
    and resolution raises. A context whose fields raise when read counts as
    a failed API.

    ``probe`` is the result of _probe_parallel_context() if the caller has
    already probed; otherwise it probes when ``parallel`` is not given.
    ``sources``, if given, receives where each axis came from, and under
    ``"context"`` whether the parallel context was ``available``,
    ``missing`` (no API) or ``failed``.
    """
    failure = None
    if parallel is None:
        parallel, failure = probe if probe is not None else _probe_parallel_context()

    def note(name, source):
        if sources is not None:
            sources[name] = source

    def read(attr):
        """A context field; a raising field fails the context as a whole."""
        nonlocal parallel, failure
        if parallel is None:
            return None
        try:
            return getattr(parallel, attr, None)
        except (AssertionError, RuntimeError) as exc:
            parallel, failure = None, exc
            return None

    runtime_fields = {
        "pcp": ("attn_cp_size", "attn_cp_rank"),
        "dcp": ("attn_dcp_size", "attn_dcp_rank"),
    }
    storage_fields = {
        "pcp": ("attn_cp_size", "attn_cp_rank"),
        "dcp": ("dcp_size", "dcp_rank"),
    }
    runtime_values = {}
    for name, (size_attr, rank_attr) in runtime_fields.items():
        runtime_values[name] = (read(size_attr), read(rank_attr))
    attn_tp_rank = read("attn_tp_rank")
    if parallel is None:
        attn_tp_rank = None   # a later field failed the whole context

    resolved = {}
    for name in runtime_fields:
        size_attr, rank_attr = storage_fields[name]
        if f"{name}_size" in cfg or f"{name}_rank" in cfg:
            resolved[name] = _physical_axis(cfg, name)
            note(name, "extra_config")
        elif parallel is not None:
            note(name, "parallel_context")
            size_value, rank_value = runtime_values[name]
            if name == "dcp" and size_value is None and rank_value is None:
                # Legacy SGLang exposes only attn_cp_*: that single axis is
                # already represented by PCP above. It has no independent DCP
                # shard, so duplicating attn_cp_* here would corrupt keys and
                # replica-writer election.
                resolved[name] = (1, 0)
            else:
                resolved[name] = _physical_axis(
                    {
                        f"{name}_size": size_value,
                        f"{name}_rank": rank_value,
                    },
                    name,
                )
        elif (storage_config is not None
              and hasattr(storage_config, size_attr)
              and hasattr(storage_config, rank_attr)):
            resolved[name] = _physical_axis(
                {
                    f"{name}_size": getattr(storage_config, size_attr),
                    f"{name}_rank": getattr(storage_config, rank_attr),
                },
                name,
            )
            note(name, "storage_config")
        elif failure is not None:
            raise RuntimeError(
                f"SGLang's parallel context could not be read "
                f"({type(failure).__name__}: {failure}), so the {name} "
                f"coordinate of this rank is unknown. Storing under "
                f"{name}=0/1 could serve another rank's KV as this rank's. "
                f"Pass {name}_size and {name}_rank in the HiCache "
                f"extra_config, or create the storage backend after SGLang "
                f"has initialized its parallel state"
            ) from failure
        else:
            resolved[name] = (1, 0)
            note(name, "default")

    note("context", "available" if parallel is not None
         else "failed" if failure is not None else "missing")
    return (resolved["pcp"], resolved["dcp"],
            int(attn_tp_rank) if attn_tp_rank is not None else None)


def _is_mla_replica_writer(
    is_mla: bool,
    tp_rank: int,
    attn_tp_rank: Optional[int],
    dcp_size: int,
    dcp_rank: int,
) -> bool:
    """Elect one writer for each physical PCP/DCP shard.

    Under DCP the writer of shard ``d`` is the attention-TP rank ``d``. That
    gives every shard exactly one writer only if the DCP rank is the
    attention-TP rank modulo the DCP width, as SGLang builds it (DCP groups
    are contiguous slices of the TP group, attention-TP ranks change
    fastest). Under another mapping some shards would have no writer and
    never hit, with backup reported done, so a rank whose coordinates do not
    follow it is refused.
    """
    if not is_mla:
        return True
    rank = attn_tp_rank if attn_tp_rank is not None else tp_rank
    if dcp_size > 1 and dcp_rank != rank % dcp_size:
        raise RuntimeError(
            f"MLA writer election under DCP needs dcp_rank == attention-TP "
            f"rank % dcp_size; this rank has dcp_rank={dcp_rank}, rank={rank}, "
            f"dcp_size={dcp_size}. Another rank layout would leave DCP shards "
            f"without a writer; check dcp_size/dcp_rank in the HiCache "
            f"extra_config")
    return rank == (dcp_rank if dcp_size > 1 else 0)



def _is_hicache_storage_writer(
    *,
    is_mla: bool,
    tp_rank: int,
    attn_tp_rank: Optional[int],
    pcp_rank: int,
    dcp_size: int,
    dcp_rank: int,
    prefill_cp_storage_layout: Optional[str],
) -> bool:
    writer = _is_mla_replica_writer(
        is_mla, tp_rank, attn_tp_rank, dcp_size, dcp_rank
    )
    if (
        writer
        and is_mla
        and prefill_cp_storage_layout == "replicated"
        and pcp_rank != 0
    ):
        return False
    return writer

def resolve_node_dedup(cfg_value, env_value, is_mla: bool, tp_size: int):
    """Decide DFKV_CLIENT_NODE_DEDUP: (value_to_set | None, auto_enabled).

    Precedence: explicit extra-config beats the env, the env beats the
    default. The default is OFF (R2 A/B verdict, 2026-07-17): on the full
    GLM-5.2 100k-token workload the shm rendezvous inverted the L3 value —
    dedup-on hot rounds ran +19-36% TTFT WORSE than cold with 22s p99 batch
    tails, while dedup-off hot rounds beat cold by 43% TTFT / +50-71%
    throughput. The 8x direct-read amplification is cheaper than the
    rendezvous coordination (publish copies through the 512MiB arena +
    wait-timeout fallbacks) at inference batch shapes; the v1.26.0
    conditional auto-on was validated only on microbenchmarks. Rendezvous
    stays available explicitly (node_dedup=1 / DFKV_CLIENT_NODE_DEDUP=1)
    for fabric-constrained multi-node rings until the publish path is
    redesigned (zero-copy publish, per-key streaming). Pure function so the
    policy is unit-testable.
    """
    if cfg_value is not None:
        return ("1" if _truthy(cfg_value) else "0"), False
    if env_value is not None:
        return None, False  # operator's env stands as-is
    return None, False


def _load_lib(path: Optional[str] = None) -> ctypes.CDLL:
    build = os.environ.get("DFKV_BUILD")
    lib_path = (
        path
        or os.environ.get("DFKV_LIB")
        or (os.path.join(build, "libdfkv.so") if build else "libdfkv.so")
    )
    lib = ctypes.CDLL(lib_path)
    lib.dfkv_open_v2.restype = ctypes.c_void_p
    lib.dfkv_open_v2.argtypes = [ctypes.POINTER(DfkvClientOptionsV2)]
    lib.dfkv_put.restype = ctypes.c_int
    lib.dfkv_put.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64,
        ctypes.c_void_p, ctypes.c_uint64]
    lib.dfkv_get.restype = ctypes.c_int
    lib.dfkv_get.argtypes = lib.dfkv_put.argtypes
    lib.dfkv_exist.restype = ctypes.c_int
    lib.dfkv_exist.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]
    lib.dfkv_register_memory.restype = ctypes.c_int
    lib.dfkv_register_memory.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]
    lib.dfkv_batch_put.restype = ctypes.c_int
    lib.dfkv_batch_put.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_uint64), ctypes.c_int,
        ctypes.POINTER(ctypes.c_int)]
    lib.dfkv_batch_get.restype = ctypes.c_int
    lib.dfkv_batch_get.argtypes = lib.dfkv_batch_put.argtypes
    lib.dfkv_batch_exist.restype = ctypes.c_int
    lib.dfkv_batch_exist.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_uint64), ctypes.c_int,
        ctypes.POINTER(ctypes.c_int)]
    # Scatter-gather put + live SG width, for the HiCache L2-bypass (device-direct
    # write) path. Each key gathers num_bufs[i] non-contiguous source buffers
    # (a page's per-layer GPU segments) into one stored blob. Guarded like the
    # vLLM connector: older libdfkv.so lacks the symbols and callers fall back.
    if hasattr(lib, "dfkv_batch_put_sg"):
        lib.dfkv_batch_put_sg.restype = ctypes.c_int
        lib.dfkv_batch_put_sg.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)),
            ctypes.POINTER(ctypes.POINTER(ctypes.c_uint64)),
            ctypes.POINTER(ctypes.c_int), ctypes.c_int,
            ctypes.POINTER(ctypes.c_int)]
    # Scatter-gather GET, the read-side mirror of dfkv_batch_put_sg for the
    # HiCache L2-bypass (device-direct read) path. Key i's stored blob is
    # scattered in order across num_dsts[i] destination buffers (a page's
    # per-layer GPU segments); out_hit[i]==1 on hit, out_len[i]=total stored
    # bytes. Same symbol the vLLM connector's load path uses (see
    # integration/vllm/src/dfkv_vllm/_cabi.py). Guarded: older libdfkv.so lacks
    # it and supports_device_transfer() declines the bypass path.
    if hasattr(lib, "dfkv_batch_get_auto_sg"):
        lib.dfkv_batch_get_auto_sg.restype = ctypes.c_int
        lib.dfkv_batch_get_auto_sg.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)),
            ctypes.POINTER(ctypes.POINTER(ctypes.c_uint64)),
            ctypes.POINTER(ctypes.c_int), ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_uint64)]
    # Per-key outcomes (a stored value of another length is told apart from a
    # miss) and REMOVE, for healing such keys; older libs lack them.
    if hasattr(lib, "dfkv_batch_get_st"):
        lib.dfkv_batch_get_st.restype = ctypes.c_int
        lib.dfkv_batch_get_st.argtypes = lib.dfkv_batch_get.argtypes + [
            ctypes.POINTER(ctypes.c_uint8)]
    if hasattr(lib, "dfkv_batch_get_auto_sg_st"):
        lib.dfkv_batch_get_auto_sg_st.restype = ctypes.c_int
        lib.dfkv_batch_get_auto_sg_st.argtypes = (
            lib.dfkv_batch_get_auto_sg.argtypes
            + [ctypes.POINTER(ctypes.c_uint8)])
    if hasattr(lib, "dfkv_batch_remove"):
        lib.dfkv_batch_remove.restype = ctypes.c_int
        lib.dfkv_batch_remove.argtypes = lib.dfkv_batch_exist.argtypes
    if hasattr(lib, "dfkv_max_sg_segs"):
        lib.dfkv_max_sg_segs.restype = ctypes.c_uint32
        lib.dfkv_max_sg_segs.argtypes = [ctypes.c_void_p]
    lib.dfkv_transport_mode.restype = ctypes.c_char_p
    lib.dfkv_transport_mode.argtypes = [ctypes.c_void_p]
    lib.dfkv_stats_snapshot.restype = ctypes.c_uint64
    lib.dfkv_stats_snapshot.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint64]
    lib.dfkv_version.restype = ctypes.c_char_p
    lib.dfkv_version.argtypes = []
    lib.dfkv_close.restype = None
    lib.dfkv_close.argtypes = [ctypes.c_void_p]
    return lib


# DFKV_ST_* code of a read that found the key stored with another length
# (shorter than an exact read asks, or larger than the destination). Only
# this code is evidence of a stored length: INVALID is also this process's
# block bound, a bad buffer or a node's refusal.
_ST_LENGTH_MISMATCH = 8


class _LengthHeal:
    """Keys a read found stored with another length than this process's.

    The existence gate of a backup would report such a key stored forever,
    and the node keeps the first value written under a key (a PUT of a
    present key is a no-op), so the page is recomputed on every read. A key
    is therefore rewritten (REMOVE, then PUT) once: `pending` holds keys to
    rewrite on their next backup, `healed` those already rewritten, whose
    later mismatches are only counted. Two deployments sharing a namespace
    with different layouts would otherwise overwrite each other's object on
    every backup round. Both sets are bounded (oldest dropped first).
    """

    CAP = 1 << 16

    def __init__(self):
        self.lock = threading.Lock()
        self.pending = collections.OrderedDict()
        self.healed = collections.OrderedDict()
        self.warned = False

    @staticmethod
    def _add(d, key, cap):
        d[key] = None
        d.move_to_end(key)
        while len(d) > cap:
            d.popitem(last=False)

    def note(self, keys):
        """Record mismatched keys; True for the first call of this backend."""
        with self.lock:
            for key in keys:
                if key not in self.healed:
                    self._add(self.pending, key, self.CAP)
            first, self.warned = not self.warned, True
        return first

    def take(self, keys):
        """Indexes of keys to rewrite now; each key is handed out once."""
        if not self.pending:  # unlocked fast path; a racing note() waits a round
            return []
        out = []
        with self.lock:
            for i, key in enumerate(keys):
                if key in self.pending:
                    del self.pending[key]
                    self._add(self.healed, key, self.CAP)
                    out.append(i)
        return out


_LENGTH_HEAL_INIT = threading.Lock()


def _native_version(lib) -> str:
    """libdfkv.so version via the C dfkv_version(); "" if the symbol is missing
    (older lib) or the call fails. Never raises."""
    try:
        v = lib.dfkv_version()
        return v.decode("utf-8", "replace") if v else ""
    except Exception:
        return ""


def _read_snapshot(lib, h) -> str:
    """Read one complete native client metrics snapshot."""
    return read_native_snapshot(lib, h)


# One-byte marker for the logical-anchor "kv" pool of V4/DSA models. Native
# dfkv rejects zero-length PUTs because they allocate objects without consuming
# byte quota; charging one byte preserves the existence-marker semantics.
_LAYOUT_FIELDS = ("layout", "dtype")


def _runtime_layout_facts(pool, fields=_LAYOUT_FIELDS) -> tuple:
    """What one registered pool states about the byte format of its objects.

    Same-size objects can hold different bytes: an MHA host pool in
    ``page_first`` (token-major) and one in ``page_first_direct`` or
    ``page_head`` give pages of the same size in different orders, two
    element types of one width (bf16 and fp16) differ only in value, and
    two pool classes can pack the same layout and dtype differently (an
    MXFP8 MHA pool, a DSA pool). The exact-size read check cannot tell them
    apart; these facts can: the pool's class, ``layout`` and ``dtype``.
    A field the pool does not have is recorded as absent. Device pools have
    no layout choice and are described by class and ``dtype`` only.
    """
    return (("class", type(pool).__name__),) + tuple(
        (field, str(getattr(pool, field, ""))) for field in fields)


def _layout_tag(facts, objects: int) -> str:
    """Key tag of one pool format: its facts and its objects per page."""
    return hashlib.sha256(repr((facts, int(objects))).encode()).hexdigest()[:16]


# One-byte markers per call that a client's registered scratch buffer holds
# (64 KiB); a larger call uses a buffer of its own.
_MARKER_SCRATCH_BYTES = 1 << 16
_MARKER_SCRATCH_LOCK = threading.Lock()


# What one transfer did: bytes moved, seconds in native I/O, the names of the
# pools that did I/O (a skipped replicated pool is not among them), and the
# objects whose put failed once and succeeded on the retry.
_V2Io = collections.namedtuple(
    "_V2Io", ("nbytes", "seconds", "pools", "recovered"))


def _pool_transfer_result(cls, final, hit, restorable):
    """A PoolTransferResult, with the restorable prefix lengths if the
    SGLang build has that field: with a trailing pool they are not every
    length up to ``final``, and the controller intersects them across
    ranks instead of taking each rank's longest."""
    if "restorable_prefix_pages" in getattr(cls, "__dataclass_fields__", {}):
        return cls(final, hit, restorable)
    return cls(final, hit)


@functools.lru_cache(maxsize=4096)
def _key_frames(pool, components, shard):
    """The v3 key affixes of each component: all of an object key but the
    page hash field, validated and packed once per distinct shard instead of
    once per key."""
    return tuple(
        shard_key_affixes(pool=pool, shard=shard, component=component)
        for component in components)


def _keys_from_frames(frames, page_hash) -> List[bytes]:
    hash_field = pool_key_hash_field(page_hash)
    return [prefix + hash_field + suffix for prefix, suffix in frames]


def _meta_has_no_layout(meta) -> bool:
    """True when get_page_buffer_meta() explicitly declares "no physical layout".

    Two wire forms exist for the logical-anchor pool of V4/DSA models:
    - None                       (LogicalHostPool, SGLang <= v0.5.13)
    - a 2-tuple containing None  (DeepSeekV4PagedHostPool, SGLang v0.5.17+)
    Both mean "this pool holds no host buffer"; the real KV rides side pools.
    Malformed shapes (wrong arity, empty/mismatched components) are NOT
    treated as logical — they stay hard errors in the callers.
    """
    if meta is None:
        return True
    return (isinstance(meta, (tuple, list)) and len(meta) == 2
            and (meta[0] is None or meta[1] is None))


def _is_device_transfer(tr) -> bool:
    """A sidecar PoolTransfer is DEVICE-direct (task 4) when it carries device slot
    indices and NO host indices — the indexer RDMAs from/into its GPU buffer. A host
    transfer (host_indices set) keeps the stock host v2 path."""
    return (getattr(tr, "host_indices", None) is None
            and getattr(tr, "device_indices", None) is not None)


def _l3_page_span(host_pool) -> int:
    """Host slots one L3 key covers: the pool's page, widened by its DCP size.

    Under DCP SGLang addresses a host pool by logical pages of
    ``page_size * dcp_size`` slots (one physical page per DCP rank) and
    ``get_page_buffer_meta`` asserts whole logical pages. Pools without DCP
    (and KDA state pools, page 1) keep their page size. Computed here instead
    of importing SGLang's ``l3_page_span`` so builds without it still load.
    """
    page_size = int(getattr(host_pool, "page_size", 1) or 1)
    return page_size * int(getattr(host_pool, "dcp_size", 1) or 1)


def _arrays(subkeys, ptrs, sizes):
    """Build aligned key/length/payload arrays for one batch call."""
    n = len(subkeys)
    karr, klens, key_owners = make_key_array(subkeys)
    parr = (ctypes.c_void_p * n)(*[ctypes.c_void_p(int(p)) for p in ptrs])
    sarr = (ctypes.c_uint64 * n)(*[int(s) for s in sizes])
    out = (ctypes.c_int * n)()
    return karr, klens, parr, sarr, out, key_owners


def _key_label(key: bytes) -> str:
    return f"len={len(key)} sha256={hashlib.sha256(key).hexdigest()[:16]}"


def _with_retain_scope(method):
    """Bind the call's extra_info TTL for the nested write helpers."""
    signature = inspect.signature(method)

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        bound = signature.bind_partial(self, *args, **kwargs)
        with self._retain_scope(bound.arguments.get("extra_info")):
            return method(self, *args, **kwargs)
    return wrapper


_IO_GUARD_LOCAL = threading.local()


def _storage_io(method, *, setup=False, device=False):
    """Keep the client alive for the whole call, including post-write TTL."""
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        active = getattr(_IO_GUARD_LOCAL, "active", None)
        if active is None:
            active = {}
            _IO_GUARD_LOCAL.active = active
        key = id(self)
        nested = active.get(key, 0) > 0
        lock = None
        if not nested:
            lock = self._operation_lock()
            with lock:
                self._check_open()
                if self._tp_sharded_mla and not setup:
                    if not self._layout_confirmed:
                        raise RuntimeError(
                            "layout not confirmed: waiting for on_host_pools_registered()")
                    if device:
                        raise RuntimeError("non-replicated MLA requires host transfers")
                self._inflight_io += 1
        elif self._tp_sharded_mla and not setup:
            if not self._layout_confirmed:
                raise RuntimeError(
                    "layout not confirmed: waiting for on_host_pools_registered()")
            if device:
                raise RuntimeError("non-replicated MLA requires host transfers")
        active[key] = active.get(key, 0) + 1
        failed = False
        try:
            return method(self, *args, **kwargs)
        except Exception:
            failed = True
            raise
        finally:
            remaining = active.get(key, 1) - 1
            if remaining <= 0:
                active.pop(key, None)
            else:
                active[key] = remaining
            if not nested:
                with lock:
                    self._inflight_io -= 1
                    drain = self._close_requested and self._inflight_io == 0
                if drain:
                    try:
                        self.close()
                    except Exception:
                        if not (failed or self._invalid_reason):
                            raise
                        _log.exception("dfkv: cleanup failed after HiCache rejection")
    return wrapper


def _device_io(method):
    return _storage_io(method, device=True)


def _storage_setup(method):
    return _storage_io(method, setup=True)


def _pool_registration(method):
    """Serialize primary-pool identity checks, probing and publication."""
    @_storage_setup
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        if not self._tp_sharded_mla:
            return method(self, *args, **kwargs)
        # A probe may block. Keep unrelated I/O and close() independent,
        # and recheck after waiting for a previous registration.
        with self._registration_lock:
            with self._operation_lock():
                self._check_open()
            try:
                return method(self, *args, **kwargs)
            except Exception as exc:
                self._reject_layout(str(exc))
    return wrapper


class DfkvHiCache(HiCacheStorage):
    # Defaults for instances built without __init__ (tests, subclasses).
    _has_retain = False
    _replay_trace = None  # tests constructed without __init__ also stay disabled
    _retain_tls = threading.local()
    _pending_retain = None
    _closed = False
    _close_requested = False
    _inflight_io = 0
    _invalid_reason = None
    _io_lock = None
    _tp_sharded_mla = False
    _layout_confirmed = False
    _hot_config_acquired = False
    _renew_thread = None

    # DCP L3 admission. SGLang builds that gate HiCache L3 under DCP accept a
    # 'dynamic' backend only when its class declares this (read before any
    # instance exists); other SGLang builds ignore it. Keys already carry the
    # DCP coordinate, the MLA writer is elected per DCP shard, and pool
    # registration probes a whole logical page (_l3_page_span), so a
    # DCP-widened page maps to this rank's physical rows.
    supports_dcp_storage = True

    def __init__(self, storage_config: HiCacheStorageConfig, kwargs: Optional[dict] = None):
        self._io_lock = threading.Lock()
        self._renew_lock = threading.Lock()
        self._closed = False
        self._hot_config_acquired = False
        try:
            self._initialize(storage_config, kwargs)
        except Exception:
            # A failed constructor must not retain a watcher user or any
            # native/telemetry resource acquired before the failure.
            try:
                self.close()
            except Exception:
                _log.exception("dfkv: failed to clean up partial HiCache initialization")
            raise

    def _validate_writer_config(self, config, attn_tp_rank):
        """Check the controller's routing before starting any native resources."""
        replicated = getattr(config, "rank_replicated", None)
        writer = getattr(config, "is_storage_writer", None)
        override = getattr(config, "storage_writer_override", None)

        def reject(reason):
            raise ValueError(
                f"dfkv unsupported HiCache writer configuration: {reason} "
                f"(tp_rank={self.tp_rank}, tp_size={self.tp_size}, "
                f"pcp={self.pcp_rank}/{self.pcp_size}, dcp={self.dcp_rank}/{self.dcp_size}, "
                f"pp={self.pp_rank}/{self.pp_size}, is_mla_model={self.is_mla}, "
                f"attn_tp_rank={attn_tp_rank}, rank_replicated={replicated!r}, "
                f"is_storage_writer={writer!r}, storage_writer_override={override!r})")

        if not 0 <= self.tp_rank < self.tp_size:
            reject("invalid TP coordinates")
        if replicated is not None and not isinstance(replicated, bool):
            reject("rank_replicated must be a boolean or None")
        if getattr(config, "kv_sharded_store", False):
            reject("kv_sharded_store=True requires page placement support")
        if override is not None:
            reject("explicit storage_writer_override requires writer routing support")
        for field in ("unified_suffixes", "unified_chunk_spans"):
            if getattr(config, field, None) is not None:
                reject(f"{field} requires unified chunk keys")
        if replicated is True and not self.is_mla and self.tp_size > 1:
            reject("replicated non-MLA pages have no verified shared layout")
        if replicated is False and writer is False:
            reject("a non-replicated shard requires its local writer")
        if replicated is False and self.is_mla:
            if self.pcp_size > 1:
                reject("non-replicated MLA with Prefill-CP")
            if self.tp_size > 1:
                if (self.pp_size != 1 or self.pp_rank != 0 or self.dcp_size != 1
                        or getattr(config, "dcp_size", 1) != 1
                        or getattr(config, "attn_cp_size", 1) != 1
                        or attn_tp_rank not in (None, self.tp_rank)
                        or self._pp_share or self._device_direct_requested
                        or getattr(config, "should_split_heads", False)):
                    reject("non-replicated MLA requires TP-only packed host KV "
                           "without pp_share_boundaries, bypass or should_split_heads")
                self._tp_sharded_mla = True
                self._registration_lock = threading.Lock()
                self._mla_replica_writer = True
        # SGLang can call every replicated Prefill-CP copy. Only CP rank 0
        # persists the shared primary page. Auxiliary shards elect separately.
        cp_duplicate = (self.is_mla and self.pcp_size > 1 and self.pcp_rank != 0
                        and self.prefill_cp_storage_layout == "replicated"
                        and self.tp_rank == 0 and attn_tp_rank in (None, 0)
                        and writer is True and not self._mla_replica_writer)
        if writer is not None and writer != self._mla_replica_writer and not cp_duplicate:
            reject(f"controller disagrees with local writer={self._mla_replica_writer}")

    def _initialize(self, storage_config: HiCacheStorageConfig,
                    kwargs: Optional[dict] = None) -> None:
        cfg = (kwargs or {}) or (getattr(storage_config, "extra_config", None) or {})
        self.cfg = cfg
        # Enforce the zero-copy deploy contract. SGLang's cache_controller only
        # selects the zero-copy v1 path (batch_set_v1/batch_get_v1) for a
        # 'dynamic' backend when extra_config.interface_v1 is truthy; otherwise it
        # uses the generic set/get copy path. The generic path is implemented and
        # correct, but slower (extra host copies) and for MLA every TP rank writes
        # the page redundantly. Fail fast so a launch-config omission can't quietly
        # degrade to the copy path.
        _validate_extra_config(cfg)
        if not cfg.get("interface_v1"):
            raise ValueError(
                "dfkv requires extra_config interface_v1=1 to select the zero-copy "
                "v1 RDMA path. Omitting it falls back to the generic copy path "
                "(slower; MLA writes redundant per-rank copies)."
            )
        self.model_identity = storage_config.model_name or ""
        self.model = self.model_identity.replace("/", "-")
        self.tp_rank = int(storage_config.tp_rank)
        self.tp_size = int(storage_config.tp_size)
        self.is_mla = bool(storage_config.is_mla_model)
        probe = _probe_parallel_context()
        # Runtime PCP/DCP coordinates describe SGLang's compute topology. The
        # storage identity may intentionally collapse replicated Prefill-CP
        # ranks onto the elected writer's key; keep the two concepts separate.
        self._coordinate_sources = {}
        (
            (self.pcp_size, self.pcp_rank),
            (self.dcp_size, self.dcp_rank),
            attn_tp_rank,
        ) = _resolve_parallel_coordinates(
            cfg, probe=probe, storage_config=storage_config,
            sources=self._coordinate_sources)
        context = self._coordinate_sources["context"]
        # The context as resolution used it: None if a field failed it.
        parallel = probe[0] if context == "available" else None
        self._parallel_context_missing = parallel is None
        if parallel is None:
            # Once per storage backend. The coordinates decide which rank
            # writes and which bytes a rank reads, so say where they came from.
            _log.warning(
                "dfkv: SGLang's parallel context is %s; storage "
                "coordinates pcp=%d/%d (from %s) dcp=%d/%d (from %s); the "
                "fallback TP coordinate is tp_rank=%d because attn_tp_rank "
                "is unknown", context,
                self.pcp_rank, self.pcp_size,
                self._coordinate_sources.get("pcp"),
                self.dcp_rank, self.dcp_size,
                self._coordinate_sources.get("dcp"), self.tp_rank)
        self.prefill_cp_storage_layout = _resolve_prefill_cp_storage_layout(
            cfg,
            is_mla=self.is_mla,
            pcp_size=self.pcp_size,
            dcp_size=self.dcp_size,
            parallel=parallel,
            attn_tp_rank=attn_tp_rank,
        )
        self._storage_pcp_rank = (
            0
            if self.prefill_cp_storage_layout == "replicated"
            else self.pcp_rank
        )
        # Rail affinity is a node-local physical property. Resolve it only when
        # enabled so storage-only/legacy SGLang deployments remain unaffected.
        self.physical_rank = (
            _resolve_local_physical_rank(parallel)
            if _truthy(cfg.get("rail_affinity"))
            else None
        )
        self._pp_share_mamba_hg = _pp_share_mamba_hg_value(
            cfg.get("pp_share_mamba_hg"))
        # Determine whether Prefill-CP shares the TP group (Kimi-K3.1 CP2:
        # enable_cp_tp_group_sharing=True -> tp_size == pcp_size and
        # tp_rank == pcp_rank, so each CP rank owns disjoint KDA/Mamba head
        # groups and writes its own heads with 0 overlap; False/None fail
        # closed under replicated Prefill-CP hybrid pp_share).
        self._cp_tp_group_sharing = _resolve_cp_tp_group_sharing(
            cfg.get("cp_tp_group_sharing"), parallel)
        # The connector enforces one physical writer for replicated Prefill-CP
        # even when an SGLang build invokes every CP rank's backend. This keeps
        # shared-key identity from turning into eight duplicate PUT streams.
        self._mla_replica_writer = _is_hicache_storage_writer(
            is_mla=self.is_mla,
            tp_rank=self.tp_rank,
            attn_tp_rank=attn_tp_rank,
            pcp_rank=self.pcp_rank,
            dcp_size=self.dcp_size,
            dcp_rank=self.dcp_rank,
            prefill_cp_storage_layout=self.prefill_cp_storage_layout,
        )
        self._device_direct_requested = _truthy(
            os.environ.get("SGLANG_HICACHE_L2_BYPASS"))
        self._device_registration_failed = False
        # Set by the first primary-KV device transfer; see
        # _device_direct_active().
        self._device_direct_used = False
        # Pipeline-parallel rank/size. PP splits the model across stages by
        # layer, so each pp_rank holds a *different* slice of KV (unlike TP,
        # where MLA latent is replicated). Storage keys MUST therefore carry
        # pp_rank when pp_size > 1, or PP stages overwrite each other's pages.
        # Mirrors SGLang's reference HiCacheFile suffix (hicache_storage.py:
        # `if enable_pp: config_suffix += f"_{pp_size}_{pp_rank}"`, applied
        # unconditionally — including MLA models).
        self.pp_rank = int(getattr(storage_config, "pp_rank", 0))
        self.pp_size = int(getattr(storage_config, "pp_size", 1))
        self.enable_pp = self.pp_size > 1
        self._pp_share = _pp_share_edges(cfg.get("pp_share_boundaries"))
        self._validate_writer_config(storage_config, attn_tp_rank)
        self._pp_share_hybrid = False
        self._pp_share_full_attn_ids = None
        self._pp_share_kda_ids = None
        self._pp_share_mamba_meta = {}
        self._mamba_bounce_pools = {}
        if self._pp_share and self._device_direct_requested:
            raise RuntimeError(
                "pp_share_boundaries splits host pages by layer; the "
                "device-direct path (SGLANG_HICACHE_L2_BYPASS) is not "
                "supported with it")
        if self._pp_share:
            _full_ids = _discover_hybrid_full_attn_layers(cfg, self._pp_share[-1])
            if _full_ids is not None:
                self._pp_share_hybrid = True
                self._pp_share_full_attn_ids = _full_ids
                _full_set = set(_full_ids)
                self._pp_share_kda_ids = tuple(
                    l for l in range(self._pp_share[-1]) if l not in _full_set)
                if self._pp_share_mamba_hg is None:
                    raise ValueError(
                        "pp_share_boundaries on a hybrid linear-attention model "
                        "requires explicit pp_share_mamba_hg (e.g. 24 for Kimi-K3.1)"
                    )
                stage_begin, stage_end = _resolve_pp_stage_range(
                    self._pp_share[-1], self.pp_rank, self.pp_size)
                if stage_begin not in self._pp_share or stage_end not in self._pp_share:
                    raise RuntimeError(
                        f"pp_share_boundaries {list(self._pp_share)}: hybrid PP stage "
                        f"{self.pp_rank}/{self.pp_size} holds layers "
                        f"[{stage_begin}, {stage_end}), whose ends are not both edges")
                self._pp_layers = (stage_begin, stage_end)
            elif self._pp_share_mamba_hg is not None:
                raise RuntimeError(
                    "pp_share_mamba_hg was set, but hybrid full_attn_layers could not "
                    "be discovered; pass pp_share_full_attn_layers or model_path")
        self._is_hybrid_model = (
            self._pp_share_hybrid
            or bool(getattr(storage_config, "is_hybrid_ssm", False))
            or _detect_hybrid_from_model_config(cfg)
        )
        if self._tp_sharded_mla and self._is_hybrid_model:
            raise ValueError("rank_replicated=False requires a single packed MLA pool, "
                             "hybrid models are unsupported")
        # One-shot guard for the logical-anchor notice (V4/DSA models whose
        # primary "kv" pool holds no host buffer — see _note_logical_anchor_once).
        self._anchor_notice_printed = False
        # Access log: idempotent per process (first instance wins). Configured
        # here so tp_rank/model are available for the {rank} path placeholder.
        _configure_access_log(cfg, tp_rank=self.tp_rank, model=self.model)
        # Hot-reload: a background watcher lets ops flip access_log (and future
        # observability knobs) live via a control file — no SGLang restart. Only
        # zero-correctness-impact knobs are hot; structural/native knobs are not.
        self._hot_config_acquired = _acquire_hot_config(cfg, self.tp_rank)
        self._alog_tag = (
            f"r{self.tp_rank}-p{self.physical_rank}"
            if self.physical_rank is not None
            else f"r{self.tp_rank}"
        )
        # Client-side read/write counters (Prometheus when available). Lets ops
        # confirm SGLang->dfkv volume from /metrics instead of parsing access logs.
        self._metrics = _Metrics(self.tp_rank)
        if self._parallel_context_missing:
            self._metrics.on_parallel_context_fallback()
        # Load the native lib up front so its version can ride on the fleet-metrics
        # resource (dfkv_native_version). The actual client (dfkv_open) is created
        # later, inside the access-log "init" block. The plugin ships with the dfkv
        # repo, so its package version == the native lib version.
        self._lib = _load_lib(cfg.get("lib_path"))
        # Retention (kRetain): optional on older libdfkv builds.
        self._has_retain = dfkv_cabi.bind_retain(self._lib)
        self._retain_tls = threading.local()
        # SGLang touches a request's prefix right after insert; pages still
        # in the backup queue answer MISS and are protected after their write.
        # key -> monotonic deadline: a parked TTL lapses when the protection
        # it asked for would have ended.
        self._pending_retain: "collections.OrderedDict[bytes, float]" = (
            collections.OrderedDict())
        self._pending_lock = threading.Lock()
        native_ver = _native_version(self._lib)
        # Unified fleet metrics pushed over OTLP to the central Collector (off by
        # default; zero cost when DFKV_METRICS_ENABLED is unset). Powers the
        # cross-connector global dashboard (per connector_id / type).
        metrics_acquired = tracing_acquired = False
        try:
            # configure() acquires before validating identity, so mark each
            # acquisition first and roll it back even when configuration raises.
            metrics_acquired = True
            _push_metrics.configure(
                cfg, connector_type=_tcfg.TYPE_HICACHE,
                tp_rank=self.tp_rank, model=self.model,
                version=native_ver, native_version=native_ver)
            tracing_acquired = True
            _tracing.configure(
                cfg, connector_type=_tcfg.TYPE_HICACHE,
                tp_rank=self.tp_rank, model=self.model,
                version=native_ver, native_version=native_ver)
        except Exception:
            if tracing_acquired:
                _tracing.release()
            if metrics_acquired:
                _push_metrics.release()
            raise
        self._telemetry_acquired = True
        # When metrics are on, enable the C client's active per-peer latency probe
        # (read at dfkv_open below) so every cache node shows avg/max latency even
        # when idle. extra_config 'probe_interval_ms' overrides; 0 disables.
        if _push_metrics.is_enabled():
            probe_ms = int(float(_tcfg.resolve(
                cfg, "probe_interval_ms", _tcfg.ENV_PROBE_INTERVAL_MS, 5000)))
            os.environ["DFKV_PROBE_INTERVAL_MS"] = str(probe_ms)
        # Log the open/discovery setup (the access log is live from here on; the
        # earlier interface_v1 check raises before config is resolved).
        with access_log("init", lambda: (
                f"{self._alog_tag} {self.model} "
                f"tp={self.tp_rank}/{self.tp_size} "
                f"pcp={self.pcp_rank}/{self.pcp_size} "
                f"storage_pcp={self._storage_pcp_rank}/{self.pcp_size} "
                f"dcp={self.dcp_rank}/{self.dcp_size} "
                f"pp={self.pp_rank}/{self.pp_size} "
                f"physical_rank={self.physical_rank if self.physical_rank is not None else '-'} "
                f"mla={int(self.is_mla)}")) as r:
            mds = cfg.get("mds_endpoints", "")
            members = cfg.get("members", "")
            _tcfg.require_ring_endpoint(members, mds)
            # Multi-SGE device writes use a dedicated connection lane in the
            # native transport, so each QP still has one in-flight CUDA range.
            # Depth fans a batch across independent QPs and is required to keep
            # the SSD/RDMA pipeline full.
            requested_depth = int(
                cfg.get("rdma_depth", os.environ.get("DFKV_RDMA_DEPTH", "1")))
            os.environ["DFKV_RDMA_DEPTH"] = str(max(1, requested_depth))
            if _truthy(cfg.get("require_rdma")):
                if not _truthy(os.environ.get("DFKV_RDMA")):
                    os.environ["DFKV_RDMA"] = "1"
            # Resolve rank-local affinity before dfkv_open_v2 so each process
            # registers pools only on its node-local primary and bounded
            # fallbacks. Never substitute TP/DP/PCP/DCP for physical rank.
            affinity_rank = (
                self.physical_rank
                if self.physical_rank is not None
                else self.tp_rank
            )
            self._rail_affinity = apply_rank_local_rail_affinity(
                cfg, affinity_rank, os.environ)
            self._metrics.set_identity(
                physical_rank=self.physical_rank,
                pcp_rank=self.pcp_rank,
                dcp_rank=self.dcp_rank,
                storage_pcp_rank=self._storage_pcp_rank,
                primary_dev=self._rail_affinity.primary,
            )
            if not self._rail_affinity.enabled and _truthy(cfg.get("rdma_numa")):
                os.environ.setdefault("DFKV_RDMA_NUMA", "1")
            # Same-host GET rendezvous (phase 5): dedups TP-replicated L3 loads
            # across the rank processes of one node (HiCache destinations are
            # HOST memory — the host flavor applies). Default OFF since the R2
            # A/B (2026-07-17): at inference batch shapes the rendezvous
            # inverted the L3 benefit (see resolve_node_dedup docstring for
            # the measured numbers); direct 8x reads are cheaper until the
            # publish path is redesigned. Explicit settings always win:
            # extra-config `node_dedup` beats the env; "1" opts back in.
            _dedup, _auto = resolve_node_dedup(
                cfg.get("node_dedup"), os.environ.get("DFKV_CLIENT_NODE_DEDUP"),
                self.is_mla, self.tp_size)
            if _dedup is not None:
                os.environ["DFKV_CLIENT_NODE_DEDUP"] = _dedup
            if _auto:
                print(f"[dfkv] node-dedup auto-enabled (mla, tp={self.tp_size}): "
                      "same-host rendezvous collapses replicated L3 loads; "
                      "set node_dedup=0 or DFKV_CLIENT_NODE_DEDUP=0 to disable.",
                      file=sys.stderr, flush=True)
            # Phase 9: exist gate on the backup path. Recomputed pages whose
            # KV is ALREADY in L3 were re-backed wholesale (measured 485 GB
            # per hot round on the canary — write pressure that starved the
            # very reads the cache exists for). One batch_exist (collapsed by
            # the rendezvous) filters them out. backup_exist_gate=0 disables.
            # Key schema v3 always binds the byte format of each pool into its
            # object keys (_pool_id): same-size objects in another host layout
            # or element type miss instead of loading as this pool's bytes.
            if not _truthy(cfg.get("bind_runtime_layout", True)):
                raise ValueError(
                    "bind_runtime_layout can no longer be disabled: key schema "
                    "v3 always keys objects by their pool's byte format")
            self._bind_runtime_layout = True
            self._backup_exist_gate = _truthy(
                cfg.get("backup_exist_gate",
                        os.environ.get("DFKV_BACKUP_EXIST_GATE", "1")))
            # self._lib was loaded above (before configure) so the native version
            # could be reported; dfkv_open uses that same handle here.
            # Namespace aliases are not configurable: this binary identity is
            # the payload type boundary and must follow the connector schema.
            reject_namespace_override(cfg)
            _tcfg.require_isolation_name(
                self.model_identity, field="model_name")
            _page_size = int(cfg.get("page_size", 64))
            _dtype = str(cfg.get(
                "kv_cache_dtype", cfg.get("dtype_tag", "unknown")))
            _revision = str(cfg.get("model_revision", "")).strip()
            if not _revision:
                raise ValueError(
                    "extra_config.model_revision is required: with no model "
                    "geometry in the namespace it is what tells two weights of "
                    "one served name apart (e.g. <model>-<quant>-<version>)")
            # Key schema v3: the namespace names the model, weights and KV
            # format only. Compute topology (TP/DP/PP/CP sizes) is not in it;
            # an object key carries the share of a page it holds (_shard).
            # Model geometry (layers, heads) follows from the revision and is
            # checked against the registered pools instead of keyed.
            _ns_layout_fields = {
                "page_size": _page_size,
                "dtype": _dtype,
                "key_schema": KEY_SCHEMA_V3,
            }
            # Include mamba_ssm_dtype ONLY for hybrid models (with Mamba/KDA
            # layers) so pure-KV / non-hybrid models upgrade 2.52.3 -> 2.53.0
            # with zero L3 cold-cache impact.
            if self._is_hybrid_model and cfg.get("mamba_ssm_dtype") is not None:
                _ns_layout_fields["mamba_ssm_dtype"] = _normalize_dtype_token(
                    cfg["mamba_ssm_dtype"])
            elif cfg.get("mamba_ssm_dtype") is not None:
                # Pools that disagree on this would not share any key.
                _log.warning(
                    "dfkv: mamba_ssm_dtype=%r is ignored: the model was not "
                    "detected as hybrid (set model_path or "
                    "pp_share_full_attn_layers)", cfg["mamba_ssm_dtype"])
            _log.info("dfkv: key namespace hybrid=%s mamba_ssm_dtype=%s",
                      self._is_hybrid_model,
                      _ns_layout_fields.get("mamba_ssm_dtype"))
            self._key_namespace = canonical_namespace(
                self.model_identity,
                SGLANG_HICACHE_V3,
                tenant_id=str(cfg.get("tenant_id", "default")),
                model_revision=_revision,
                dtype=_dtype,
                block_tokens=max(1, _page_size),
                layout_fields=_ns_layout_fields,
            )
            group = cfg.get("mds_group", "default")
            poll_ms = int(cfg.get("mds_poll_ms", 3000))
            register_client = bool(
                mds and _truthy(
                    cfg.get(
                        "client_register",
                        os.environ.get("DFKV_CLIENT_REGISTER", "1"),
                    )
                )
            )
            client_id = (
                _tcfg.resolve_connector_id(cfg, tp_rank=self.tp_rank)
                if register_client
                else ""
            )
            client_info = (
                f"type={_tcfg.TYPE_HICACHE},model={self.model},"
                f"tp_size={self.tp_size},tp_rank={self.tp_rank},"
                f"pcp_size={self.pcp_size},pcp_rank={self.pcp_rank},"
                f"dcp_size={self.dcp_size},dcp_rank={self.dcp_rank},"
                f"ver={native_ver}"
                if register_client
                else ""
            )
            options = make_client_options_v2(
                self._key_namespace,
                members=members,
                batch_concurrency=int(cfg.get("batch_concurrency", 0)),
                mds_endpoints=mds,
                mds_group=group,
                mds_poll_ms=poll_ms,
                register_client=register_client,
                client_id=client_id,
                client_info=client_info,
                client_heartbeat_ms=10000,
            )
            self._h = self._lib.dfkv_open_v2(ctypes.byref(options))
            if not self._h:
                raise RuntimeError("dfkv_open_v2 failed")
            # (base, size) of host regions already handed to dfkv_register_memory,
            # so a buffer shared across multiple hybrid pools (DSA registers the
            # KV anchor plus several sidecar pools) is registered exactly once.
            self._registered_regions = set()
            mode_b = self._lib.dfkv_transport_mode(self._h)
            self.transport_mode = (
                mode_b.decode("utf-8", errors="replace") if mode_b else "unknown"
            )
            if _truthy(cfg.get("require_rdma")):
                if self.transport_mode != "rdma":
                    self._lib.dfkv_close(self._h)
                    self._h = None
                    raise RuntimeError(
                        "dfkv requires RDMA zero-copy transport, "
                        f"got {self.transport_mode}"
                    )
            if (self._device_direct_requested
                    and not self.supports_device_transfer()):
                self._lib.dfkv_close(self._h)
                self._h = None
                raise RuntimeError(
                    "SGLANG_HICACHE_L2_BYPASS=1 requires RDMA, device SG "
                    "put/get support, a positive layer_num, and a valid SG width")
            self.mem_pool_host = None
            mode = f" transport={self.transport_mode}"
            r.result = ("ok mds-discovery" if mds else "ok static") + mode

        # Background mirror of the C client's metrics snapshot onto Prometheus
        # (sleeping daemon thread; off the request path). client_stats_poll_s<=0
        # disables it. extra_config wins, then env, then 10s default.
        self._poller = None
        try:
            poll_s = cfg.get("client_stats_poll_s")
            if poll_s is None:
                poll_s = os.environ.get("DFKV_CLIENT_STATS_POLL_S", 10)
            poll_s = float(poll_s)
        except (TypeError, ValueError):
            poll_s = 10.0
        # A sleeping poller (including the process-global peer poller) must
        # not keep its connector alive. Pin it only for the native read.
        owner = weakref.ref(self)

        def snapshot():
            client = owner()
            if client is None or client._closed:
                return SKIP_SNAPSHOT
            return _read_snapshot(client._lib, client._h)

        if poll_s > 0:
            self._poller = _ClientStatsPoller(snapshot, self.tp_rank, poll_s)
            self._poller.start()
        # Per-cache-node latency: parse the same snapshot and push avg/max per peer
        # over OTLP (no-op unless metrics enabled). Off the request path.
        peer_poll_s = float(_tcfg.resolve(
            cfg, "peer_latency_poll_s", _tcfg.ENV_PEER_POLL_S,
            poll_s if poll_s > 0 else 10.0))
        self._peer_lat_poller = _push_metrics.start_peer_latency_poller(
            snapshot, peer_poll_s)
        # Optional prefix evidence is configured once, after all real physical
        # coordinates and the binary namespace are known. No request reads env.
        self._replay_trace = _ReplayTraceWriter.from_env(
            role="connector-prefix", key_namespace=self._key_namespace,
            coordinates={
                "dp_size": max(1, int(cfg.get("dp_size", 1))),
                "dp_rank": getattr(storage_config, "dp_rank", None),
                "tp_size": self.tp_size, "tp_rank": self.tp_rank,
                "pcp_size": self.pcp_size, "pcp_rank": self.pcp_rank,
                "storage_pcp_rank": self._storage_pcp_rank,
                "dcp_size": self.dcp_size, "dcp_rank": self.dcp_rank,
                "pp_size": self.pp_size, "pp_rank": self.pp_rank,
                "physical_rank": self.physical_rank,
            })

    def _operation_lock(self):
        if self._io_lock is None:  # instances created via __new__
            return vars(self).setdefault("_io_lock", threading.Lock())
        return self._io_lock

    def _check_open(self):
        """Called with the operation lock held. Preserve the first error."""
        if self._invalid_reason:
            raise ValueError(self._invalid_reason)
        if self._close_requested or self._closed:
            raise RuntimeError("HiCache storage is closing or closed")

    def _reject_layout(self, reason):
        with self._operation_lock():
            if not self._invalid_reason:
                self._invalid_reason = reason or "invalid non-replicated MLA layout"
            self._close_requested = True
        raise ValueError(self._invalid_reason)

    def close(self) -> None:
        """After foreground I/O drains, the first caller owns shutdown.
        Repeated calls return immediately, including calls from a worker.
        """
        # A daemon suspended during interpreter teardown may still be in C.
        if sys.is_finalizing():
            return
        with self._operation_lock():
            if self._closed:
                return
            self._close_requested = True
            if self._inflight_io:
                return
            self._closed = True
        with self._renew_lock:
            q, self._renew_q = self._renew_q, None
        # The watcher never touches the handle. Release our reference even
        # if a worker cannot confirm exit and we must retain native memory.
        if self._hot_config_acquired:
            self._hot_config_acquired = False
            with contextlib.suppress(Exception):
                _release_hot_config()

        # Never join under the submission lock. Ask both pollers to stop
        # before waiting for any background user of the native client.
        pollers = [p for p in (getattr(self, "_poller", None),
                               getattr(self, "_peer_lat_poller", None)) if p is not None]
        for poller in pollers:
            poller.request_stop()
        self._stop_renewals(q)
        current = threading.current_thread()
        defer = current is self._renew_thread
        for poller in pollers:
            if poller.is_current_thread():
                defer = True
            elif not poller.stop():
                # Two seconds is a warning threshold. A slow native read
                # must finish before dfkv_close, however long it takes.
                if not poller.stop(timeout=None):
                    raise RuntimeError("HiCache snapshot worker did not exit")
        if defer:
            # Dropping the last reference can run __del__ inside the callback.
            current.on_exit = self._finish_close
        else:
            self._finish_close()

    def _finish_close(self) -> None:
        self._poller = self._peer_lat_poller = None
        with contextlib.suppress(Exception):
            if self._replay_trace:
                self._replay_trace.close()
                self._replay_trace = None
        # Bounce slabs are RDMA-registered and libdfkv cannot deregister
        # them: stop leasing before dfkv_close and free them only after it,
        # so no memory region outlives its host memory.
        bounce_pools = list(getattr(self, "_mamba_bounce_pools", {}).items())
        for _name, bp in bounce_pools:
            with contextlib.suppress(Exception):
                bp.close(wait_in_use=True)
        try:
            handle, self._h = getattr(self, "_h", None), None
            if handle:
                self._lib.dfkv_close(handle)
        finally:
            for name, bp in bounce_pools:
                with contextlib.suppress(Exception):
                    st = bp.stats
                    bp.release_buffers()
                    _log.info(
                        "dfkv: _MambaBouncePool closed pool=%s leases=%d "
                        "waits=%d peak_in_use=%d/%d total_bytes=%d",
                        name, st["lease_count"], st["wait_count"],
                        st["peak_in_use"], st["slots"], st["total_bytes"])
            getattr(self, "_mamba_bounce_pools", {}).clear()
            with contextlib.suppress(Exception):
                if getattr(self, "_telemetry_acquired", False):
                    self._telemetry_acquired = False
                    _push_metrics.release()
                    _tracing.release()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def _marker_buffer(self, n: int, put: bool = False):
        """Memory for ``n`` one-byte markers: ``(owner, base address)``.

        Native I/O on memory not registered for RDMA registers a one-shot
        memory region for the operation (``ibv_reg_mr``), so every marker
        batch paid one. Markers use a scratch buffer registered once per
        client instead. Byte 0 is the source of every marker PUT (``put``);
        GETs land in the bytes after it, distinct within a call. Concurrent
        calls on one client share the buffer without a lock: a PUT only
        reads byte 0, a GET only writes the bytes after it, and what a GET
        writes is never read (its result is the hit flag), so overlapping
        GETs of two threads cannot change any result. A call with more
        markers than the scratch holds gets a buffer of its own, as before.
        """
        if not put and n > _MARKER_SCRATCH_BYTES - 1:
            owner = (ctypes.c_ubyte * n)()
            return owner, ctypes.addressof(owner)
        scratch = getattr(self, "_marker_scratch", None)
        if scratch is None:
            # Created once: two threads creating it at once would both
            # register a buffer, and the one dropped would leave a memory
            # region registered over memory Python reuses.
            with _MARKER_SCRATCH_LOCK:
                scratch = getattr(self, "_marker_scratch", None)
                if scratch is None:
                    scratch = (ctypes.c_ubyte * _MARKER_SCRATCH_BYTES)()
                    if getattr(self, "transport_mode", None) == "rdma":
                        self.register_memory(ctypes.addressof(scratch),
                                             _MARKER_SCRATCH_BYTES)
                    self._marker_scratch = scratch
        return scratch, ctypes.addressof(scratch) + (0 if put else 1)

    @_storage_setup
    def register_memory(self, base: int, size: int) -> bool:
        """Register one host/device MR, returning False on native rejection."""
        if not base or not size:
            return False
        rc = self._lib.dfkv_register_memory(
            self._h, ctypes.c_void_p(int(base)), ctypes.c_uint64(int(size)))
        if rc != 0:
            _log.warning(
                "dfkv_register_memory rejected base=%#x size=%d rc=%d",
                int(base), int(size), rc)
            return False
        return True

    def _pool_backing_tensors(self, pool):
        """Yield a host pool's backing tensor(s) for RDMA registration.

        Preference order mirrors SGLang's own Mooncake backend
        (_iter_host_pool_buffers): a hybrid/DSA pool self-reports its physical
        tensors via get_hybrid_pool_buffer(), because they do NOT all live under
        the same attribute name -- DeepSeekV4PagedHostPool/DeepSeekV4StateHostPool
        expose a list under `kv_buffer`, but DSAIndexerPoolHost keeps its buffer in
        `index_k_with_scale_buffer`, and MambaPoolHost in yet others. Probing a
        fixed attribute list (the old behaviour) missed those and logged
        "no backing buffer found". Simple KV pools with no accessor fall back to
        the classic attribute probe."""
        get_buffers = getattr(pool, "get_hybrid_pool_buffer", None)
        if callable(get_buffers):
            for buf in get_buffers() or ():
                if buf is not None:
                    yield buf
            return
        for attr in ("kv_buffer", "host_kv_buffer", "data_buffer", "buffer", "data"):
            buf = getattr(pool, attr, None)
            if buf is None:
                continue
            for t in (buf if isinstance(buf, (list, tuple)) else [buf]):
                if t is not None:
                    yield t
            return  # first attribute that yielded buffers wins

    def _register_pool_buffers(self, pool) -> int:
        """Best-effort: register a host pool's backing buffer(s) so its pages
        transfer zero-copy without per-op MR registration. Registers EVERY tensor
        the pool exposes (a DSA multi-pool model has several), deduping regions
        already registered. Failure is non-fatal (pages just fall back to ad-hoc
        per-buffer registration). Returns #regions newly registered."""
        if not hasattr(self, "_registered_regions"):
            self._registered_regions = set()
        done = 0
        for t in self._pool_backing_tensors(pool):
            if not (hasattr(t, "data_ptr") and hasattr(t, "numel")
                    and hasattr(t, "element_size")):
                continue
            try:
                base = int(t.data_ptr())
                size = int(t.numel()) * int(t.element_size())
                region = (base, size)
                if not base or not size or region in self._registered_regions:
                    continue
                if self.register_memory(base, size):
                    self._registered_regions.add(region)
                    done += 1
            except Exception:
                pass
        return done

    def _validate_pool_object_sizes(self, sizes, *, context):
        if self.transport_mode == "rdma":
            validate_object_sizes(
                get_max_block_bytes(self._lib, self._h), sizes, context=context)

    def _check_pool_dcp(self, pool, label: str) -> None:
        """Refuse a pool whose DCP width contradicts this rank's coordinates.

        Under decode CP SGLang sizes a host pool's logical page by its
        ``dcp_size``. A pool that says DCP while this backend resolved another
        width means the coordinates are wrong (not discovered, or misstated in
        extra_config), and every key of this rank would carry them.
        """
        resolved = getattr(self, "dcp_size", None)
        if resolved is None:
            return
        try:
            pool_dcp = int(getattr(pool, "dcp_size", 1) or 1)
        except (TypeError, ValueError):
            return
        if pool_dcp > 1 and pool_dcp != resolved:
            raise RuntimeError(
                f"{label} is laid out for dcp_size={pool_dcp}, but this "
                f"backend resolved dcp={getattr(self, 'dcp_rank', 0)}/"
                f"{resolved} (from "
                f"{getattr(self, '_coordinate_sources', {}).get('dcp', '?')}"
                f"). Storing with the wrong DCP coordinate would mix the KV "
                f"of different ranks; pass dcp_size and dcp_rank in the "
                f"HiCache extra_config")

    def _note_pool_layout(self, name: str, pool, *, device=False,
                          extra=()) -> None:
        """Record a pool's format facts for its keys (bind_runtime_layout).

        Which pool tags which key form: host-form keys (bare object keys)
        take the host pool's facts (class, layout, dtype); device-form keys
        (the scatter-gather objects of L2-bypass, laid out by the device
        pool) take the device pool's (class, dtype, and for the primary KV
        the per-token strides and layer count of a page). So instances that
        differ only in host layout share device-form objects, and a device
        pool class that packs rows differently does not. This holds for the
        primary KV and for side pools. A pool that has only one of the two
        (a device-only sidecar, the draft, a host-only side pool) is tagged
        by that one in both forms.
        """
        self._validate_mamba_ssm_dtype(name, pool)
        if not getattr(self, "_bind_runtime_layout", False):
            return
        attr = "_device_layout_facts" if device else "_host_layout_facts"
        if not hasattr(self, attr):
            setattr(self, attr, {})
        fields = ("dtype",) if device else _LAYOUT_FIELDS
        facts = _runtime_layout_facts(pool, fields) + tuple(extra)
        known = getattr(self, attr).setdefault(name, facts)
        if known != facts and getattr(self, "_pool_logical", {}).get(name):
            # A marker-only (logical anchor) registration holds no payload
            # bytes; a later registration of the name with a layout replaces
            # it (register_mem_host_pool_v2 drops the logical state).
            getattr(self, attr)[name] = known = facts
        if known != facts:
            raise RuntimeError(
                f"pool {name!r} registered again with another layout, dtype "
                f"or class ({known} -> {facts}); its object keys would change")
        if known is facts:
            for field in fields:
                if not hasattr(pool, field):
                    _log.warning(
                        "dfkv: bind_runtime_layout: %s pool %r has no %r; its "
                        "keys do not tell that field apart",
                        "device" if device else "host", name, field)

    def _pool_id(self, name, objects: int, device: bool = False):
        """The pool field of an object key.

        With ``bind_runtime_layout`` the format tag of the pool that lays out
        the key's objects is part of it (see _note_pool_layout for which pool
        that is), so a reader whose pool stores another byte format (same
        object size, different bytes) misses instead of loading the bytes as
        its own. Keys are only built for registered pools; one that is not
        yet registered has no known format and is an error, not an untagged
        key.
        """
        if not getattr(self, "_bind_runtime_layout", False):
            return name
        if isinstance(name, bytes):
            name = name.decode()
        host = getattr(self, "_host_layout_facts", {}).get(name)
        dev = getattr(self, "_device_layout_facts", {}).get(name)
        facts = (dev or host) if device else (host or dev)
        if facts is None:
            raise RuntimeError(
                f"bind_runtime_layout: object keys of pool {name!r} asked for "
                f"before the pool was registered")
        return f"{name}@{_layout_tag(facts, objects)}"

    def _check_pool_page_size(self, pool) -> None:
        """Refuse a primary pool whose page size contradicts extra_config's.

        ``page_size`` in extra_config goes into the namespace; a pool paging
        differently means the declared identity is not the one stored. The
        host pool's ``page_size`` is SGLang's ``--page-size`` (under decode
        CP the pool divides its widened page by ``dcp_size`` back to it);
        its logical page is ``page_size × dcp_size``. Either is accepted.
        Checked only when extra_config gives it.
        """
        cfg = getattr(self, "cfg", None) or {}
        if "page_size" not in cfg or getattr(pool, "page_size", None) is None:
            return
        declared = int(cfg["page_size"])
        physical = int(pool.page_size)
        logical = _l3_page_span(pool)
        if declared not in (physical, logical):
            raise RuntimeError(
                f"HiCache primary host pool pages {physical} tokens "
                f"(logical page {logical} under decode CP), extra_config "
                f"page_size is {declared}; set it to the SGLang --page-size")

    def _validate_mamba_ssm_dtype(self, name: str, pool) -> None:
        """Check an explicit SSM dtype against every registered Mamba pool."""
        declared = (getattr(self, "cfg", None) or {}).get("mamba_ssm_dtype")
        if declared is None or not hasattr(pool, "conv_state_elem_sizes"):
            return
        actual_raw = getattr(pool, "temporal_dtype", None)
        actual = _normalize_dtype_token(actual_raw)
        if not actual:
            raise RuntimeError(
                f"mamba_ssm_dtype is configured, but Mamba pool {name!r} "
                "does not expose temporal_dtype")
        if _normalize_dtype_token(declared) != actual:
            raise RuntimeError(
                f"mamba_ssm_dtype mismatch: extra_config declares {declared!r}, "
                f"but pool {name!r} has temporal_dtype={actual_raw!r}")

    def _pp_share_layout_extra(self, name: str, pool) -> tuple:
        """Extra layout-fingerprint facts under hybrid pp_share_boundaries so
        kv_cache_dtype, mamba_ssm_dtype, head-group width, and page_size can
        never silently collide across heterogeneous pools."""
        if not getattr(self, "_pp_share_hybrid", False):
            return ()
        cfg = getattr(self, "cfg", None) or {}
        page_size = str(int(cfg.get("page_size", getattr(pool, "page_size", 64))))
        if hasattr(pool, "conv_state_elem_sizes"):
            t_dtype = _normalize_dtype_token(getattr(pool, "temporal_dtype", ""))
            c_dtype = _normalize_dtype_token(getattr(pool, "conv_dtype", ""))
            return (
                ("temporal_dtype", t_dtype),
                ("conv_dtype", c_dtype),
                ("mamba_hg", str(int(self._pp_share_mamba_hg))),
                ("page_size", page_size),
            )
        kv_dtype = _normalize_dtype_token(
            cfg.get("kv_cache_dtype", cfg.get("dtype_tag", getattr(pool, "dtype", ""))))
        return (
            ("kv_cache_dtype", kv_dtype),
            ("page_size", page_size),
        )

    def _pp_share_post_split_sizes(self, name: str, raw_sizes) -> list[int]:
        """Compute per-object byte sizes AFTER pp_share segmentation (and
        optional Mamba head-group split) for RDMA MAX_BLOCK_BYTES validation."""
        units = getattr(self, "_pp_share_units", {}).get(name)
        if units is None:
            return [int(s) for s in raw_sizes]
        layers, slices = units
        mamba_meta = getattr(self, "_pp_share_mamba_meta", {}).get(name)
        hg_div = int(mamba_meta["groups_per_rank"]) if mamba_meta else 1
        out = []
        for s in raw_sizes:
            size = int(s)
            if layers > 0 and size % layers == 0:
                stride = size // layers
                for _, count in slices:
                    seg_size = count * stride
                    if hg_div > 1 and seg_size % hg_div == 0:
                        seg_size //= hg_div
                    out.append(seg_size)
            else:
                out.append(size)
        return out

    def _warn_rdma_min_block_bytes(self, name: str, seg_sizes: list[int]) -> None:
        if not getattr(self, "_pp_share", None):
            return
        if getattr(self, "transport_mode", None) != "rdma" or not seg_sizes:
            return
        if name not in ("kv", "__default__", "mamba", "indexer"):
            return
        try:
            min_block = int(os.environ.get("DFKV_RDMA_CONNECTION_MIN_BLOCK_BYTES", "262144"))
        except ValueError:
            return
        smallest = min(seg_sizes)
        if 0 < smallest < min_block:
            # Native ConnectionBound rounds max(actual object bytes, this
            # floor) up to a power of two. The floor power of two no greater
            # than the object therefore avoids an oversized connection class.
            recommended = 1 << (smallest.bit_length() - 1)
            _log.warning(
                "dfkv: pp_share_boundaries pool=%r segmented object size %d B < "
                "DFKV_RDMA_CONNECTION_MIN_BLOCK_BYTES=%d B; set "
                "DFKV_RDMA_CONNECTION_MIN_BLOCK_BYTES=%d for this object size "
                "to avoid an oversized RDMA connection class",
                name, smallest, min_block, recommended)

    def _check_sharded_pool(self, pool, name="kv"):
        # Check the outer pool before unwrapping its anchor. Interleaved
        # wrappers can forward the entire layout of an ordinary MLA pool.
        if name not in ("kv", "__default__") or (
                self.mem_pool_host is not None and pool is not self.mem_pool_host):
            raise ValueError(f"non-replicated MLA requires one primary host pool, got {name!r}")
        if (getattr(pool, "layout", None) not in ("page_first", "page_first_direct")
                or int(getattr(pool, "page_size", 0)) <= 0
                or any("interleave" in cls.__name__.lower() for cls in type(pool).__mro__)
                or any(hasattr(pool, attr) for attr in (
                    "anchor_entry", "entries", "host_pool", "owned_storage_pages",
                    "placement", "shard_rank", "shard_size", "v_buffer",
                    "conv_state_elem_sizes", "index_k_with_scale_buffer"))):
            raise ValueError(f"non-replicated MLA requires a packed page-first host pool, "
                             f"got {type(pool).__name__} layout={getattr(pool, 'layout', None)!r}")

    def _host_page_meta(self, pool, indices, pages):
        meta = pool.get_page_buffer_meta(indices)
        if self._tp_sharded_mla:
            # Logical anchors use one-byte markers. A TP-local page must
            # always have physical KV, including after initial registration.
            try:
                ptrs, sizes = meta
                page_bytes = getattr(self, "_shard_page_bytes", None)
                valid = (len(ptrs) == len(sizes) == pages
                         and all(int(p) > 0 for p in ptrs)
                         and all(int(n) > 0 if page_bytes is None else int(n) == page_bytes
                                 for n in sizes))
            except (TypeError, ValueError, OverflowError):
                valid = False
            if not valid:
                self._reject_layout("non-replicated MLA requires one valid buffer per page")
        return meta

    def _probe_host_page(self, pool):
        if int(getattr(pool, "page_size", 1)) <= 0:
            raise RuntimeError("pool page_size must be positive")
        span = _l3_page_span(pool)
        if span <= 0:
            raise RuntimeError("pool logical page span must be positive")
        try:
            import torch
            indices = torch.arange(span, dtype=torch.int64)
        except (ImportError, AttributeError):
            indices = list(range(span))
        meta = self._host_page_meta(pool, indices, 1)
        if self._tp_sharded_mla:
            self._shard_page_bytes = int(meta[1][0])
        return meta

    @_pool_registration
    def register_mem_pool_host(self, mem_pool_host):
        if self._tp_sharded_mla:
            self._check_sharded_pool(mem_pool_host)
        # SGLang registers the hybrid stack's anchor pool here
        # (storage_host_pool = mem_pool_host.anchor_entry.host_pool) and then
        # every entry, the anchor included, through register_mem_host_pool_v2.
        # Older SGLang branches (the Kunlunxin P800 0517 line) pass the
        # HostPoolGroup itself. Its class would become pool "kv"'s layout facts
        # and contradict the v2 registration of the real anchor pool. Register
        # the anchor pool, as SGLang does.
        anchor = getattr(getattr(mem_pool_host, "anchor_entry", None),
                         "host_pool", None)
        if anchor is not None:
            _log.info("dfkv: primary host pool is a %s; registering its "
                      "anchor pool %s", type(mem_pool_host).__name__,
                      type(anchor).__name__)
            mem_pool_host = anchor
        self._check_pool_dcp(mem_pool_host, "HiCache primary host pool")
        self._check_pool_page_size(mem_pool_host)
        self._note_stage_layers(mem_pool_host)
        self._note_pool_layout(
            "kv", mem_pool_host, extra=self._pp_share_layout_extra("kv", mem_pool_host))
        if getattr(self, "_pp_share", None):
            if not self.is_mla:
                raise RuntimeError(
                    "pp_share_boundaries needs a one-object MLA primary pool")
            self._note_pp_share_pool("kv", mem_pool_host)
        if self._tp_sharded_mla or self.transport_mode == "rdma":
            meta = self._probe_host_page(mem_pool_host)
            if not _meta_has_no_layout(meta):
                check_sizes = self._pp_share_post_split_sizes("kv", meta[1])
                self._validate_pool_object_sizes(
                    check_sizes, context="HiCache primary host pool")
                self._warn_rdma_min_block_bytes("kv", check_sizes)
        self.mem_pool_host = mem_pool_host
        with access_log("register_mem_pool_host",
                        lambda: f"{self._alog_tag}") as r:
            n = 0
            try:
                n = self._register_pool_buffers(mem_pool_host)
            except Exception as e:  # never fail HiCache setup over an optimization
                r.result = f"skip ({type(e).__name__})"
                return
            r.result = f"registered {n} region(s)" if n else "no backing buffer found"

    def _is_layer_first_kv_pool(self, host_pool, count: int, sizes) -> bool:
        """Recognize the per-layer component layout of a layer-split MLA pool.

        Only reachable under ``prefill_cp_storage_layout='per_cp_rank'``, which
        this connector accepts solely for ``enable_dsa_cache_layer_split``. No
        previously startable configuration can take this branch, so existing
        key schemas stay byte-identical. ``page_first``/``page_first_direct``
        pools pack every layer into one object and keep the single-component
        schema; only ``layer_first`` exposes the layers separately.
        """
        if getattr(self, "prefill_cp_storage_layout", None) != "per_cp_rank":
            return False
        if not hasattr(host_pool, "kv_buffer"):
            return False
        if getattr(host_pool, "layout", None) != "layer_first":
            return False
        if count <= 1 or int(getattr(host_pool, "layer_num", 0) or 0) != count:
            return False
        # layer_first emits one constant element size per layer; anything else
        # is a layout this mapping does not describe.
        return len({int(size) for size in sizes}) == 1

    @_pool_registration
    def register_mem_host_pool_v2(self, host_pool, host_pool_name):
        name = str(host_pool_name)
        if self._tp_sharded_mla:
            if self.mem_pool_host is None:
                raise ValueError("register the primary MLA host pool before v2 pools")
            self._check_sharded_pool(host_pool, name)
        if not hasattr(self, "registered_pools"):
            self.registered_pools = {}
        self._check_pool_dcp(host_pool, f"HiCache host pool {name!r}")
        if name in ("kv", "__default__") and getattr(
                self, "_pp_layers", None) is None:
            self._note_stage_layers(host_pool)
        canonical_name = "kv" if name in ("kv", "__default__") else name
        self._note_pool_layout(
            canonical_name, host_pool,
            extra=self._pp_share_layout_extra(canonical_name, host_pool))
        # Per-page component count for this pool. Multi-pool layouts are never
        # guessed: a bad probe would otherwise collapse independent components
        # into one replicated "all" object and serve corrupt/incomplete state.
        if not hasattr(self, "_pool_component_names"):
            self._pool_component_names = {}
        if not hasattr(self, "_pool_replicated"):
            self._pool_replicated = {}
        stage_local = False
        try:
            meta = self._probe_host_page(host_pool)
            if _meta_has_no_layout(meta):
                if getattr(self, "_pp_share", None):
                    raise RuntimeError(
                        "pp_share_boundaries needs pools that hold a host "
                        "layout; a logical anchor pool has none")
                # The DSV4/DSA hybrid stack (SGLang v0.5.17+) registers the
                # *logical anchor* "kv" pool through this v2 entry too. It holds
                # no host buffer, so there is no layout to discover and nothing
                # to physically register — but raising here crashes HiCache
                # setup for the whole scheduler. Record it marker-only: v2
                # writes and reads use one-byte markers; real KV data lives in
                # the side pools. Malformed layouts (wrong
                # arity, empty/mismatched components) still fail below.
                if not hasattr(self, "_pool_logical"):
                    self._pool_logical = {}
                self._pool_logical[name] = True
                self._pool_component_names[name] = ("all",)
                self._pool_replicated[name] = True
                self.registered_pools[name] = host_pool
                self._note_logical_anchor_once()
                with access_log("pool_components",
                                lambda: f"{self._alog_tag} {name}") as result:
                    result.result = "logical anchor (no host layout); marker-only"
                return
            if not isinstance(meta, (tuple, list)) or len(meta) != 2:
                raise RuntimeError("pool component probe returned no layout")
            ptrs, sizes = meta
            count = len(ptrs)
            if count == 0 or len(sizes) != count:
                raise RuntimeError("pool component probe returned empty/mismatched layout")
            is_hybrid_mamba = False
            if hasattr(host_pool, "conv_state_elem_sizes"):
                # A KDA/Mamba state pool: the model is hybrid linear-attention.
                # Under pp_share_boundaries with discovered global KDA/MLA
                # topology (_pp_share_hybrid), split into canonical (layer_seg,
                # head_group) coordinates so PP4/PP8/Decode share exact keys;
                # otherwise fall back to stage-local PP keys or fail closed.
                if getattr(self, "_pp_share", None):
                    if not getattr(self, "_pp_share_hybrid", False):
                        raise RuntimeError(
                            "pp_share_boundaries needs absolute layer numbers; "
                            "the pools of a hybrid linear-attention model have "
                            "none")
                    stage_local = False
                    is_hybrid_mamba = True
                else:
                    stage_local = True
                names = [f"conv{i}" for i in range(
                    len(getattr(host_pool, "conv_state_elem_sizes") or []))]
                if int(getattr(host_pool, "temporal_state_elem_size", 0)) > 0:
                    names.insert(0, "temporal")
                replicated = False
            elif self._is_layer_first_kv_pool(host_pool, count, sizes):
                # layer-split DSA: a "layer_first" MLA host pool emits one
                # pointer per *owned* layer per page (page-major, layer-minor),
                # which is exactly the order _flatten expects. The layers a CP
                # rank owns are a shard of the model, so the components are
                # distinct payloads under this rank's CP key coordinate.
                names = [f"l{i:03d}" for i in range(count)]
                replicated = False
                if name in ("kv", "__default__"):
                    self._kv_layer_components = tuple(names)
            elif hasattr(host_pool, "v_buffer"):
                if count != 2:
                    raise RuntimeError(
                        f"K/V pool must expose exactly 2 components, got {count}")
                names = ["k", "v"]
                replicated = False
            elif count == 1:
                # A packed object may still contain this rank's shard.
                names = ["all"]
                replicated = self.is_mla and not self._tp_sharded_mla
            else:
                raise RuntimeError(
                    f"ambiguous {count}-component pool without layout metadata")
            if len(names) != count:
                raise RuntimeError(
                    f"pool component metadata mismatch: {len(names)} != {count}")
            if getattr(self, "_pp_share", None):
                if is_hybrid_mamba:
                    self._note_pp_share_mamba_pool(canonical_name, host_pool, names)
                else:
                    if names != ["all"]:
                        raise RuntimeError(
                            f"pp_share_boundaries needs one-object pools; pool "
                            f"{name!r} has components {names}")
                    self._note_pp_share_pool(canonical_name, host_pool)
        except Exception as exc:
            self.registered_pools.pop(name, None)
            self._pool_component_names.pop(name, None)
            self._pool_replicated.pop(name, None)
            getattr(self, "_pool_logical", {}).pop(name, None)
            getattr(self, "_pp_share_units", {}).pop(canonical_name, None)
            getattr(self, "_pp_share_mamba_meta", {}).pop(canonical_name, None)
            _bp = getattr(self, "_mamba_bounce_pools", {}).pop(canonical_name, None)
            if _bp is not None:
                _bp.abandon()
            raise RuntimeError(
                f"cannot discover physical layout for pool {name!r}") from exc

        check_sizes = self._pp_share_post_split_sizes(canonical_name, sizes)
        try:
            self._validate_pool_object_sizes(
                check_sizes, context=f"HiCache host pool {name!r} components={tuple(names)}")
        except Exception:
            getattr(self, "_pp_share_units", {}).pop(canonical_name, None)
            getattr(self, "_pp_share_mamba_meta", {}).pop(canonical_name, None)
            _bp = getattr(self, "_mamba_bounce_pools", {}).pop(canonical_name, None)
            if _bp is not None:
                _bp.abandon()
            raise
        self._warn_rdma_min_block_bytes(canonical_name, check_sizes)

        self._pool_component_names[name] = tuple(names)
        self._pool_replicated[name] = replicated
        self.registered_pools[name] = host_pool
        if stage_local:
            self._stage_local_layers = True
        getattr(self, "_pool_logical", {}).pop(name, None)
        with access_log("pool_components",
                        lambda: f"{self._alog_tag} {name}") as result:
            result.result = (
                f"components={self._pool_component_names[name]} "
                f"replicated={self._pool_replicated[name]} (ok)")
        with access_log("register_mem_host_pool_v2",
                        lambda: f"{self._alog_tag} {name}") as result:
            try:
                registered = self._register_pool_buffers(host_pool)
            except Exception as exc:
                result.result = f"skip ({type(exc).__name__})"
                return
            result.result = (
                f"registered {registered} region(s)"
                if registered else "no backing buffer found")

    # --- L2-bypass (device-direct write) -------------------------------------
    @_storage_setup
    def supports_device_transfer(self) -> bool:
        """Return whether required device-direct transfer remains safe to use."""
        if self._tp_sharded_mla:
            return False
        if getattr(self, "_device_registration_failed", False):
            return False
        if getattr(self, "_pp_share", None):
            return False
        if self.transport_mode != "rdma":
            return False
        if not (hasattr(self._lib, "dfkv_batch_put_sg")
                and hasattr(self._lib, "dfkv_batch_get_auto_sg")
                and hasattr(self._lib, "dfkv_max_sg_segs")):
            return False
        try:
            layer_num = int(self.cfg.get("layer_num", 0))
            max_segs = int(self._lib.dfkv_max_sg_segs(self._h))
        except (TypeError, ValueError, OverflowError):
            return False
        except Exception:
            return False
        if layer_num <= 0:
            return False
        if max_segs < 1:
            return False
        if max_segs < layer_num:
            # A page is split into ceil(layer_num/max_segs) physical scatter
            # groups by _flatten_device. This is the same grouping used by the
            # vLLM connector, so a narrower HCA costs extra keys and operations
            # per page without disabling device-direct transfer.
            print(f"[dfkv] L2-bypass: max_sg_segs={max_segs} < layer_num="
                  f"{layer_num}; chunking each page into "
                  f"{(layer_num + max_segs - 1) // max_segs} scatter groups.",
                  file=sys.stderr, flush=True)
        return True

    def _note_load_device(self, pool) -> None:
        """Remember the GPU device-direct reads land on.

        CUDA's current device is per thread, and SGLang's storage threads
        do not set it: a thread that never did is on device 0. The ordering
        fence after a device-direct read, and the native GPU dedup's fence
        before it publishes, synchronize the current device; on a rank whose
        GPU is not 0 they would order the wrong GPU. The device is taken
        from the pool's buffers, else from the registering thread (SGLang
        registers from the rank's own thread, which has set its device).
        """
        if getattr(self, "_load_device", None) is not None:
            return
        index = _cuda_device_of(pool)
        if index is None:
            try:
                import torch
            except ImportError:
                return
            if torch.cuda.is_available():
                index = int(torch.cuda.current_device())
        self._load_device = index

    def _register_device_regions(self, regions, label: str) -> int:
        """Register GPU regions, failing closed when bypass was requested."""
        required = getattr(self, "_device_direct_requested", False)
        try:
            discovered = list(regions())
            if required and not discovered:
                raise RuntimeError("no device regions discovered")
            registered = 0
            for base, size in discovered:
                region = (int(base), int(size))
                if not region[0] or not region[1]:
                    if required:
                        raise RuntimeError(f"invalid device region {region!r}")
                    continue
                if region in self._registered_regions:
                    continue
                if not self.register_memory(*region):
                    if required:
                        raise RuntimeError(
                            f"native MR registration rejected {region!r}")
                    continue
                self._registered_regions.add(region)
                registered += 1
            return registered
        except Exception as exc:
            if required:
                self._device_registration_failed = True
                raise RuntimeError(
                    f"required {label} GPU MR registration failed") from exc
            _log.warning(
                "optional %s GPU MR registration skipped: %s",
                label, exc)
            return 0

    def _device_direct_active(self) -> bool:
        """Whether this process stores primary KV in the device-direct form.

        Device-direct objects are scatter-gather groups under their own keys;
        host objects are bare keys. Probes, retention and the host read must
        address the form that is actually written. A registered device pool
        does not say which: SGLang may register it without using the bypass,
        and the host path then writes bare keys. The form is device-direct
        when the bypass was requested and its registration held, or once this
        process has done a primary-KV device transfer.
        """
        if getattr(self, "mem_pool_device", None) is None:
            return False
        if getattr(self, "_device_registration_failed", False):
            return False
        return bool(getattr(self, "_device_direct_requested", False)
                    or getattr(self, "_device_direct_used", False))

    @_pool_registration
    def register_mem_pool_device(self, mem_pool_device):
        """Register the primary GPU KV pool; bypass makes every MR required."""
        if self._tp_sharded_mla:
            # Non-replicated MLA is host-only (supports_device_transfer() is
            # always False). Skip GPU MR registration so a device-side failure
            # cannot poison an otherwise valid host backend.
            return
        from sglang.srt.mem_cache.device_page_meta import device_pool_regions

        with access_log("register_mem_pool_device",
                        lambda: f"{self._alog_tag}") as result:
            try:
                registered = self._register_device_regions(
                    lambda: device_pool_regions(mem_pool_device), "primary")
            except Exception as exc:
                result.result = f"failed ({type(exc).__name__})"
                raise
            self.mem_pool_device = mem_pool_device
            self._note_load_device(mem_pool_device)
            self._note_pool_layout(
                "kv", mem_pool_device, device=True,
                extra=self._device_segment_facts(mem_pool_device))
            result.result = (
                f"registered {registered} device region(s)"
                if registered else "no device buffer registered")
            if getattr(self, "_device_direct_requested", False):
                self._record_kv_sg_groups(mem_pool_device)

    def _device_segment_facts(self, mem_pool_device) -> tuple:
        """Per-token strides and layer count of a primary-KV device page.

        Device-form objects concatenate one segment per layer, each
        ``page_size * stride`` bytes, so these say how a page is packed.
        Taken from the metadata function the transfers use, with the token
        slots of page 0 (no I/O); () when that call is not possible with
        this SGLang build.
        """
        if not getattr(self, "_bind_runtime_layout", False):
            return ()
        from sglang.srt.mem_cache.device_page_meta import (
            get_device_page_buffer_meta,
        )
        try:
            page_size = int(mem_pool_device.page_size)
            _ptrs, sizes = get_device_page_buffer_meta(
                mem_pool_device, list(range(page_size)))
            strides = tuple(int(seg[0]) // page_size for seg in sizes)
            return (("strides", strides), ("layers", len(sizes[0])))
        except Exception as exc:
            _log.warning(
                "dfkv: bind_runtime_layout: page geometry of the device pool "
                "unknown (%s: %s); its keys are tagged without it",
                type(exc).__name__, exc)
            return ()

    def _record_kv_sg_groups(self, mem_pool_device) -> None:
        """Record how many SG groups a primary-KV page is stored in.

        Device transfers record it (_flatten_device), but a process probes,
        reads the presence anchor and retains pages before its first one,
        e.g. pages other instances wrote. The count is that of one page's
        per-layer segments, from the same metadata function the transfers
        use, called with the token slots of page 0 (pointer arithmetic, no
        I/O). If that call is not possible with this SGLang build the count
        stays unknown and group 0 alone is addressed until the first
        transfer, as before.
        """
        from sglang.srt.mem_cache.device_page_meta import (
            get_device_page_buffer_meta,
        )
        try:
            page = list(range(int(mem_pool_device.page_size)))
            seg_ptrs, _sizes = get_device_page_buffer_meta(mem_pool_device, page)
            segments = len(seg_ptrs[0])
        except Exception as exc:
            _log.warning(
                "dfkv: SG group count of the device pool unknown until the "
                "first device transfer (%s: %s); until then only group 0 "
                "of a page is probed and retained", type(exc).__name__, exc)
            return
        w = self._sg_width()
        if not hasattr(self, "_sg_chunks"):
            self._sg_chunks = {}
        self._sg_chunks["kv"] = max(1, (segments + w - 1) // w)

    def _record_sidecar_sg_groups(self, key: str, device_pool) -> None:
        """Record how many SG groups a device-direct sidecar page occupies."""
        from sglang.srt.mem_cache.device_page_meta import (
            get_device_sidecar_page_buffer_meta,
        )
        try:
            page_size = int(getattr(device_pool, "page_size", 0) or
                            getattr(getattr(self, "mem_pool_device", None), "page_size", 0) or
                            self.cfg.get("page_size", 1))
            page = list(range(max(1, page_size)))
            seg_ptrs, _sizes = get_device_sidecar_page_buffer_meta(device_pool, page)
            segments = len(seg_ptrs[0])
        except Exception as exc:
            _log.warning(
                "dfkv: SG group count of device sidecar %r unknown until its "
                "first device transfer (%s: %s); until then only group 0 "
                "of a page is probed and retained", key, type(exc).__name__, exc)
            return
        w = self._sg_width()
        if not hasattr(self, "_sg_chunks"):
            self._sg_chunks = {}
        self._sg_chunks[key] = max(1, (segments + w - 1) // w)

    def _set_sidecar_components(self, key: str) -> None:
        """Components of a device sidecar: one object per page.

        A host pool registered under the same name has already discovered
        its layout; the device registration must agree with it rather than
        overwrite it.
        """
        if not hasattr(self, "_pool_component_names"):
            self._pool_component_names = {}
        if not hasattr(self, "_pool_replicated"):
            self._pool_replicated = {}
        layout = (("all",), bool(self.is_mla))
        if key in self._pool_component_names:
            host = (tuple(self._pool_component_names[key]),
                    bool(self._pool_replicated.get(key)))
            if host != layout:
                raise RuntimeError(
                    f"device sidecar {key!r} has one replicated={layout[1]} "
                    f"object per page, but its host pool registered "
                    f"components={host[0]} replicated={host[1]}")
            return
        self._pool_component_names[key] = layout[0]
        self._pool_replicated[key] = layout[1]

    @_pool_registration
    def register_mem_pool_device_sidecar(self, name, device_pool):
        """Register a DSA sidecar GPU pool, strictly in requested bypass mode."""
        if self._tp_sharded_mla:
            raise ValueError("non-replicated MLA does not support draft or sidecar pools")
        from sglang.srt.mem_cache.device_page_meta import sidecar_device_pool_regions

        key = str(name)
        with access_log("register_mem_pool_device_sidecar",
                        lambda: f"{self._alog_tag} {key}") as result:
            try:
                registered = self._register_device_regions(
                    lambda: sidecar_device_pool_regions(device_pool), f"sidecar {key}")
            except Exception as exc:
                result.result = f"failed ({type(exc).__name__})"
                raise
            if not hasattr(self, "_sidecar_device_pools"):
                self._sidecar_device_pools = {}
            self._sidecar_device_pools[key] = device_pool
            self._note_load_device(device_pool)
            self._note_pool_layout(key, device_pool, device=True)
            # The sidecar metadata API returns one logical object per page; its
            # layers are SG segments, not independent pool components. Like a
            # one-object host pool it is the same on every TP rank only for an
            # MLA model.
            self._set_sidecar_components(key)
            if getattr(self, "_device_direct_requested", False):
                self._record_sidecar_sg_groups(key, device_pool)
            result.result = (
                f"registered {registered} sidecar device region(s)"
                if registered else "no sidecar device buffer registered")

    @_pool_registration
    def register_mem_pool_device_draft(self, mem_pool_device_draft):
        """Register the draft GPU KV pool, strictly in requested bypass mode."""
        if self._tp_sharded_mla:
            raise ValueError("non-replicated MLA does not support draft or sidecar pools")
        from sglang.srt.mem_cache.device_page_meta import device_pool_regions

        with access_log("register_mem_pool_device_draft",
                        lambda: f"{self._alog_tag}") as result:
            try:
                registered = self._register_device_regions(
                    lambda: device_pool_regions(mem_pool_device_draft), "draft")
            except Exception as exc:
                result.result = f"failed ({type(exc).__name__})"
                raise
            self.mem_pool_device_draft = mem_pool_device_draft
            self._note_load_device(mem_pool_device_draft)
            # The draft's own shape tags its keys: instances whose drafts
            # differ (class, layer count) miss on the draft only and still
            # share the target KV and indexer.
            self._note_pool_layout(
                "draft", mem_pool_device_draft, device=True,
                extra=(("class", type(mem_pool_device_draft).__name__),
                       ("layer_num",
                        getattr(mem_pool_device_draft, "layer_num", None))))
            result.result = (
                f"registered {registered} draft device region(s)"
                if registered else "no draft device buffer registered")

    @_pool_registration
    def register_mem_pool_device_draft_sidecar(self, mem_pool_device_draft):
        """Register the draft DSA indexer GPU pool in device-direct mode."""
        if self._tp_sharded_mla:
            raise ValueError("non-replicated MLA does not support draft or sidecar pools")
        from sglang.srt.mem_cache.device_page_meta import sidecar_device_pool_regions

        name = "draft_indexer"
        with access_log("register_mem_pool_device_draft_sidecar",
                        lambda: f"{self._alog_tag}") as result:
            try:
                registered = self._register_device_regions(
                    lambda: sidecar_device_pool_regions(mem_pool_device_draft),
                    "draft indexer")
            except Exception as exc:
                result.result = f"failed ({type(exc).__name__})"
                raise
            if not hasattr(self, "_sidecar_device_pools"):
                self._sidecar_device_pools = {}
            self._draft_sidecar_name = name
            self._sidecar_device_pools[name] = mem_pool_device_draft
            self._note_pool_layout(name, mem_pool_device_draft, device=True)
            # Same API-proven one-object layout as the target indexer sidecar.
            self._set_sidecar_components(name)
            if getattr(self, "_device_direct_requested", False):
                self._record_sidecar_sg_groups(name, mem_pool_device_draft)
            result.result = (
                f"registered {registered} draft indexer region(s)"
                if registered else "no draft indexer buffer registered")

    def _draft_sidecar_device_set_impl(self, keys, device_indices):
        name = getattr(self, "_draft_sidecar_name", None)
        if not name:
            return None
        try:
            res, _io = self._sidecar_device_set(name, keys, device_indices)
            return res
        except Exception:
            return [False] * len(keys)

    @_device_io
    def _draft_sidecar_device_set(self, keys, device_indices):
        """Best-effort device-direct SG put of the DSA draft's indexer sidecar (the
        `draft_indexer` namespace), or None when no draft sidecar is registered (a
        dense/non-DSA draft). Failure returns [False]*n so the caller marks those
        draft pages unstored — the read gates coherence, so a page never serves a
        latent without its matching indexer."""
        return self._draft_sidecar_device_set_impl(keys, device_indices)

    def _draft_sidecar_device_get_impl(self, keys, device_indices):
        name = getattr(self, "_draft_sidecar_name", None)
        if not name:
            return None
        try:
            res, _io = self._sidecar_device_get(name, keys, device_indices)
            return res
        except Exception:
            return [False] * len(keys)

    @_device_io
    def _draft_sidecar_device_get(self, keys, device_indices):
        """Read twin of _draft_sidecar_device_set: RDMA the DSA draft indexer straight
        into its GPU buffer, or None when no draft sidecar is registered."""
        return self._draft_sidecar_device_get_impl(keys, device_indices)


    # --- canonical pool-key schema -----------------------------------------
    def _kv_components(self) -> tuple[str, ...]:
        """Components of one physical "kv" page object.

        A layer-split MLA pool stores its owned layers as separate objects (see
        _is_layer_first_kv_pool); every other pool keeps the legacy packed
        schema, so their keys are unchanged.
        """
        layers = getattr(self, "_kv_layer_components", None)
        if layers:
            return layers
        return ("all",) if self.is_mla else ("k", "v")

    def _require_single_object_page(self, api: str) -> None:
        """Fail closed where a one-object-per-page API cannot carry a page.

        The v1 set/get entries take a single value and target per key, so they
        can only address one component. A layer-split page is many components;
        addressing just the first would store or serve one layer of ten and
        report success. The zero-copy v2 path carries every component.
        """
        if getattr(self, "_pp_share", None):
            raise RuntimeError(
                f"{api} cannot address a page stored as pp_share_boundaries "
                "segments; this layout requires the zero-copy v2 path")
        if getattr(self, "_kv_layer_components", None):
            raise RuntimeError(
                f"{api} cannot address a layer-split page "
                f"({len(self._kv_components())} per-layer objects); "
                "this layout requires the zero-copy v2 path"
            )

    def _keys(self, page_hash: str | bytes, device: bool = False) -> List[bytes]:
        components = self._kv_components()
        frames = self._key_frames(
            self._pool_id("kv", len(components), device),
            tuple(components), self.is_mla and not self._tp_sharded_mla)
        return _keys_from_frames(frames, page_hash)

    def _shard(self, replicated: bool, layers=None, tp_override=None) -> tuple:
        """Which share of a page this rank's objects of one pool hold.

        Empty for a full replica (every rank of every shape holds the same
        bytes), so instances that differ only in compute topology address the
        same object. Otherwise each axis that splits the page names this
        rank's share, with the split size: a head split by TP, a CP split that
        is not replicated (layer-split DSA), a DCP token split, and the
        absolute layer range of a PP stage -- or, for a hybrid linear-attention
        model, the PP stage itself: its pools number layers from 0 on every
        stage (see register_mem_host_pool_v2), so a range would name the same
        layers on all stages.
        """
        shard = []
        if tp_override is not None:
            tp_s, tp_r = tp_override
            if not replicated and tp_s > 1:
                shard.append(("tp", int(tp_s), int(tp_r)))
        elif not replicated and self.tp_size > 1:
            shard.append(("tp", self.tp_size, self.tp_rank))
        if self.pcp_size > 1 and not (
                (replicated or tp_override is not None)
                and self.prefill_cp_storage_layout == "replicated"):
            shard.append(("pcp", self.pcp_size, self.pcp_rank))
        if self.dcp_size > 1:
            shard.append(("dcp", self.dcp_size, self.dcp_rank))
        if layers is not None:
            shard.append(("layers",) + tuple(layers))
        elif self.enable_pp:
            shard.append(self._stage_key())
        return tuple(shard)

    def _stage_key(self) -> tuple:
        """The shard coordinate naming this PP stage, logged the first time.

        A stage whose pools number layers within it is named by PP (hybrid
        linear-attention model) or refused (see _stage_layers)."""
        if getattr(self, "_stage_local_layers", False):
            key = ("pp", self.pp_size, self.pp_rank)
        else:
            key = ("layers",) + self._stage_layers()
        if not getattr(self, "_stage_key_logged", False):
            self._stage_key_logged = True
            _log.info("dfkv: PP stage key %s SGLANG_PP_LAYER_PARTITION=%s",
                      key, os.environ.get("SGLANG_PP_LAYER_PARTITION"))
        return key

    def _stage_layers(self) -> tuple[int, int]:
        """Absolute [begin, end) layer range of this PP stage's pools."""
        layers = getattr(self, "_pp_layers", None)
        if layers is None:
            raise RuntimeError(
                "pipeline parallelism needs the stage's layer range "
                "(start_layer/end_layer of the primary host pool) before "
                "object keys can be built")
        if self.pp_rank > 0 and layers[0] == 0:
            # Only stage 0 starts at layer 0: the pool numbers its layers
            # within the stage (a hybrid model's child pool), and every stage
            # would build the same keys.
            raise RuntimeError(
                f"PP stage {self.pp_rank}/{self.pp_size}: the primary host "
                f"pool states start_layer=0, not the stage's absolute first "
                f"layer; refusing to build keys that collide across stages")
        return layers

    @_storage_setup
    def on_host_pools_registered(self) -> None:
        """SGLang's initial pool registration is over (a hook of newer SGLang
        builds): settle how a PP stage is named now, failing at startup
        rather than at the first key."""
        if self._tp_sharded_mla:
            with self._registration_lock, self._operation_lock():
                self._check_open()
                if self.mem_pool_host is None:
                    raise RuntimeError("on_host_pools_registered requires a primary host pool")
                self._layout_confirmed = True
        if self.enable_pp:
            self._stage_key()

    def _note_stage_layers(self, host_pool) -> None:
        """Record the PP stage's absolute layer range from its primary pool:
        ``start_layer`` and the count of target layers (``target_layer_num``
        when an MTP draft is fused into the pool, else ``layer_num``). The
        pool's ``end_layer`` is not used: SGLang pools disagree on whether it
        is inclusive."""
        if getattr(self, "_pp_share_hybrid", False) and getattr(
                self, "_pp_layers", None) is not None:
            return
        if not getattr(self, "enable_pp", False):
            return
        begin = getattr(host_pool, "start_layer", None)
        count = getattr(host_pool, "target_layer_num", None)
        if count is None:
            count = getattr(host_pool, "layer_num", None)
        if begin is None or not count or int(count) <= 0:
            raise RuntimeError(
                "pipeline parallelism: the primary host pool states no layer "
                f"range (start_layer={begin!r}, layer count={count!r}); "
                "object keys name a stage's share by its absolute layers")
        self._pp_layers = (int(begin), int(begin) + int(count))

    def _key_frames(self, pool, components, replicated: bool):
        """v3 key affixes of one pool's components (validated once).

        With pp_share_boundaries a page is one object per segment this
        process holds, in segment order."""
        segments = self._pp_share_segments()
        if segments is None:
            return _key_frames(pool, components, self._shard(replicated))
        return tuple(
            frame for layers in segments
            for frame in _key_frames(pool, components,
                                     self._shard(replicated, layers)))

    def _pp_share_segments(self):
        """The layer ranges of this process's objects under
        pp_share_boundaries, or None when it is off.

        The process holds layers [begin, end): its PP stage, or the whole
        model without PP. Both ends must be edges. A segment that is the
        whole model names no layers, so it is the stock PP1 key."""
        edges = getattr(self, "_pp_share", None)
        if not edges:
            return None
        # Built for every key: cached per layer range, which is fixed once
        # the primary pool has registered.
        held = self._pp_share_range()
        cached = getattr(self, "_pp_share_cache", None)
        if cached is None or cached[0] != held:
            cached = (held, tuple(
                None if (b, e) == (0, edges[-1]) else (b, e)
                for b, e in self._pp_share_layer_segments()))
            self._pp_share_cache = cached
        return cached[1]

    def _pp_share_layer_segments(self) -> list:
        """The segments between consecutive edges that fall in this
        process's layers [begin, end): its PP stage, or the whole model
        without PP. Both ends must be edges."""
        edges = self._pp_share
        begin, end = self._pp_share_range()
        if begin not in edges or end not in edges:
            raise RuntimeError(
                f"pp_share_boundaries {list(edges)}: this process holds "
                f"layers [{begin}, {end}), whose ends are not both edges")
        own = [e for e in edges if begin <= e <= end]
        return list(zip(own, own[1:]))

    def _note_pp_share_pool(self, name: str, pool) -> None:
        """Map each segment of a page of ``pool`` to its layers in the page.

        Kept as (first, count) in layer units of the page, ``units`` layers
        a page; the byte stride is the page size over ``units``, checked on
        every transfer. Only ``page_first_direct`` keeps a page's layers
        contiguous: ``page_first`` interleaves them by token, and a cut
        there would store bytes that a stock stage of the same layers reads
        as its own. A pool with an MTP draft fused in holds the draft
        after the target layers; it belongs to the model's last segment.
        A sparse pool (the DSA indexer holds only the full-attention layers)
        maps its stage-local device layers to compact host layers."""
        if getattr(pool, "layout", None) != "page_first_direct":
            raise RuntimeError(
                f"pp_share_boundaries needs --hicache-mem-layout "
                f"page_first_direct; pool {name!r} is "
                f"{getattr(pool, 'layout', None)!r}")
        edges = self._pp_share
        segments = self._pp_share_layer_segments()
        begin, end = self._pp_share_range()
        last = end == edges[-1]
        units = int(getattr(pool, "layer_num", 0) or 0)
        if units <= 0:
            raise RuntimeError(
                f"pp_share_boundaries: pool {name!r} states no layer_num")
        mapping = getattr(pool, "_device_to_host_layer", None)
        live = getattr(pool, "_live_target_layers", None)
        if getattr(self, "_pp_share_hybrid", False):
            stage_full = [
                l for l in self._pp_share_full_attn_ids if begin <= l < end]
            if units != len(stage_full):
                raise RuntimeError(
                    f"pp_share_boundaries: hybrid pool {name!r} has layer_num="
                    f"{units}, expected {len(stage_full)} full-attention layers "
                    f"in [{begin}, {end})")
            target = int(getattr(pool, "target_layer_num", None) or units)
            if target != units:
                raise RuntimeError(
                    f"pp_share_boundaries: hybrid pool {name!r} has "
                    f"target_layer_num={target} != layer_num={units} "
                    "(fused draft layers are unsupported in hybrid pp_share)")
            if mapping is not None and live is not None:
                expected_local = list(range(units))
                if sorted(live) != expected_local or [
                        mapping[l] for l in expected_local] != expected_local:
                    raise RuntimeError(
                        f"pp_share_boundaries: hybrid pool {name!r} has non-identity "
                        f"device_to_host_layer mapping ({mapping!r})")
            slices = []
            for b, e in segments:
                idxs = [i for i, gid in enumerate(stage_full) if b <= gid < e]
                if not idxs or idxs != list(range(idxs[0], idxs[0] + len(idxs))):
                    raise RuntimeError(
                        f"pp_share_boundaries: hybrid pool {name!r} segment "
                        f"[{b}, {e}) maps to non-contiguous local layers {idxs}")
                slices.append((idxs[0], len(idxs)))
        elif mapping is not None and live is not None:
            drafts = list(getattr(pool, "_draft_device_layer_ids", []) or [])
            if drafts and not last:
                raise RuntimeError(
                    f"pp_share_boundaries: pool {name!r} holds draft layers "
                    f"but layers [{begin}, {end}) are not the model's last")
            slices = []
            for index, (b, e) in enumerate(segments):
                hosts = sorted(
                    [mapping[l] for l in live if b <= begin + l < e]
                    + ([mapping[l] for l in drafts]
                       if index == len(segments) - 1 else []))
                if not hosts or hosts != list(
                        range(hosts[0], hosts[0] + len(hosts))):
                    raise RuntimeError(
                        f"pp_share_boundaries: pool {name!r} segment "
                        f"[{b}, {e}) holds host layers {hosts}; a segment "
                        "needs one or more contiguous layers")
                slices.append((hosts[0], len(hosts)))
        else:
            target = int(getattr(pool, "target_layer_num", None) or units)
            if target != end - begin:
                raise RuntimeError(
                    f"pp_share_boundaries: pool {name!r} holds {target} "
                    f"target layers, this process layers [{begin}, {end})")
            drafts = units - target
            if drafts < 0 or (drafts and not last):
                raise RuntimeError(
                    f"pp_share_boundaries: pool {name!r} holds {drafts} draft "
                    f"layers in layers [{begin}, {end}) of {edges[-1]}")
            slices = [
                (b - begin,
                 e - b + (drafts if index == len(segments) - 1 else 0))
                for index, (b, e) in enumerate(segments)]
        ends = [0] + [first + count for first, count in slices]
        if [first for first, _ in slices] != ends[:-1] or ends[-1] != units:
            raise RuntimeError(
                f"pp_share_boundaries: pool {name!r} segments {slices} do "
                f"not tile its {units} layers")
        if not hasattr(self, "_pp_share_units"):
            self._pp_share_units = {}
        self._pp_share_units[name] = (units, tuple(slices))
        _log.info("dfkv: pp_share_boundaries pool=%s layers=[%d,%d) "
                  "segments=%s layer_slices=%s of %d", name, begin, end,
                  segments, slices, units)

    def _note_pp_share_mamba_pool(self, name: str, pool, components) -> None:
        """Register canonical (layer_segment, head_group) mapping for a hybrid
        KDA/Mamba state pool under pp_share_boundaries.

        When local_heads == H_g (e.g. P_PP4 TP4 with H_g=24, or Decode D_C3
        paired to 24 heads), transfers stay 100% zero-copy pointer offsets with
        zero bounce buffer. When local_heads > H_g (e.g. P_PP8 TP2 with 48 heads
        and H_g=24), a thread-safe pinned bounce pool handles the 2-line slice/
        scatter per canonical head group."""
        if getattr(pool, "layout", None) != "page_first_direct":
            raise RuntimeError(
                f"pp_share_boundaries needs --hicache-mem-layout "
                f"page_first_direct; mamba pool {name!r} is "
                f"{getattr(pool, 'layout', None)!r}")
        if int(getattr(pool, "page_size", 0) or 0) != 1:
            raise RuntimeError(
                f"pp_share_boundaries: mamba pool {name!r} must have page_size=1, "
                f"got {getattr(pool, 'page_size', None)!r}")
        if list(components) != ["temporal", "conv0"]:
            raise RuntimeError(
                f"pp_share_boundaries: mamba pool {name!r} expects components "
                f"['temporal', 'conv0'], got {list(components)!r}")
        segments = self._pp_share_layer_segments()
        begin, end = self._pp_share_range()
        stage_kda = [l for l in self._pp_share_kda_ids if begin <= l < end]
        units = int(getattr(pool, "num_mamba_layers", 0) or 0)
        if units <= 0 or units != len(stage_kda):
            raise RuntimeError(
                f"pp_share_boundaries: mamba pool {name!r} has num_mamba_layers="
                f"{units}, expected {len(stage_kda)} KDA layers in [{begin}, {end})")
        t_shape = tuple(int(x) for x in getattr(pool, "temporal_state_shape", ()))
        c_shapes = [
            tuple(int(x) for x in s)
            for s in (getattr(pool, "conv_state_shapes", None) or ())
        ]
        if len(t_shape) != 3 or t_shape[1] != t_shape[2] or t_shape[0] <= 0 or t_shape[1] <= 0:
            raise RuntimeError(
                f"pp_share_boundaries: mamba pool {name!r} unexpected "
                f"temporal_state_shape={t_shape!r}")
        local_heads, head_dim = t_shape[0], t_shape[1]
        if len(c_shapes) != 1 or len(c_shapes[0]) != 2 or c_shapes[0][0] != 3:
            raise RuntimeError(
                f"pp_share_boundaries: mamba pool {name!r} unexpected "
                f"conv_state_shapes={c_shapes!r} (expected single (3, 3*H*D) conv)")
        if c_shapes[0][1] != 3 * local_heads * head_dim:
            raise RuntimeError(
                f"pp_share_boundaries: mamba pool {name!r} conv channels "
                f"{c_shapes[0][1]} != 3 * local_heads({local_heads}) * head_dim({head_dim})")
        if getattr(pool, "slot_state_device_tensors", None):
            raise RuntimeError(
                f"pp_share_boundaries: mamba pool {name!r} carries "
                "slot_state_device_tensors, which is unsupported on zero-copy / "
                "head-group split paths"
            )
        if self.pcp_size > 1 and self.prefill_cp_storage_layout == "replicated":
            cp_tp_shared = getattr(self, "_cp_tp_group_sharing", None)
            if cp_tp_shared is not True:
                raise RuntimeError(
                    f"pp_share_boundaries: mamba pool {name!r} with replicated "
                    f"pcp_size={self.pcp_size} requires enable_cp_tp_group_sharing=True "
                    f"(got {cp_tp_shared!r}); orthogonal TPxCP and unknown CP/TP "
                    "sharing are unsupported and fail closed"
                )
            if self.tp_size != self.pcp_size or self.tp_rank != self.pcp_rank:
                raise RuntimeError(
                    f"pp_share_boundaries: cp_tp_group_sharing=True requires "
                    f"tp_size==pcp_size and tp_rank==pcp_rank, got "
                    f"tp={self.tp_rank}/{self.tp_size} pcp={self.pcp_rank}/{self.pcp_size}"
                )
        hg = int(self._pp_share_mamba_hg)
        eff_tp_size = self.tp_size
        eff_tp_rank = self.tp_rank
        if eff_tp_size <= 0 or not (0 <= eff_tp_rank < eff_tp_size):
            raise RuntimeError(
                f"pp_share_boundaries: invalid mamba TP coordinate "
                f"{eff_tp_rank}/{eff_tp_size}")
        total_heads = local_heads * eff_tp_size
        if local_heads % hg != 0:
            raise RuntimeError(
                f"pp_share_boundaries: mamba pool {name!r} local_heads={local_heads} "
                f"is not a multiple of pp_share_mamba_hg={hg}; partial head-group "
                "objects spanning ranks are unsupported. Choose one hg that divides "
                "every rank's local head count (for 96 heads at TP8/TP4/TP2, use 12)")
        if total_heads % hg != 0:
            raise RuntimeError(
                f"pp_share_boundaries: mamba pool {name!r} total_heads={total_heads} "
                f"is not a multiple of pp_share_mamba_hg={hg}")
        num_hg = total_heads // hg
        groups_per_rank = local_heads // hg
        hg_indices = tuple(
            eff_tp_rank * groups_per_rank + g for g in range(groups_per_rank))
        slices = []
        for b, e in segments:
            idxs = [i for i, gid in enumerate(stage_kda) if b <= gid < e]
            if not idxs or idxs != list(range(idxs[0], idxs[0] + len(idxs))):
                raise RuntimeError(
                    f"pp_share_boundaries: mamba pool {name!r} segment [{b}, {e}) "
                    f"maps to non-contiguous KDA layers {idxs}")
            slices.append((idxs[0], len(idxs)))
        ends = [0] + [first + count for first, count in slices]
        if [first for first, _ in slices] != ends[:-1] or ends[-1] != units:
            raise RuntimeError(
                f"pp_share_boundaries: mamba pool {name!r} segments {slices} do "
                f"not tile its {units} KDA layers")
        if not hasattr(self, "_pp_share_units"):
            self._pp_share_units = {}
        if not hasattr(self, "_pp_share_mamba_meta"):
            self._pp_share_mamba_meta = {}
        if not hasattr(self, "_mamba_bounce_pools"):
            self._mamba_bounce_pools = {}
        self._pp_share_units[name] = (units, tuple(slices))
        self._pp_share_mamba_meta[name] = {
            "units": units,
            "slices": tuple(slices),
            "hg": hg,
            "num_hg": num_hg,
            "local_heads": local_heads,
            "head_dim": head_dim,
            "conv_k": c_shapes[0][0],
            "groups_per_rank": groups_per_rank,
            "hg_indices": hg_indices,
            "components": tuple(components),
        }
        if groups_per_rank > 1:
            t_item = int(getattr(pool, "temporal_dtype").itemsize)
            c_item = int(getattr(pool, "conv_dtype").itemsize)
            per_ckpt = 0
            for _first, count in slices:
                t_sz = count * hg * head_dim * head_dim * t_item
                c_sz = count * c_shapes[0][0] * 3 * hg * head_dim * c_item
                per_ckpt += (
                    ((t_sz + 63) & ~63) + ((c_sz + 63) & ~63)
                ) * groups_per_rank
            is_rdma = getattr(self, "transport_mode", None) == "rdma"
            bp = _MambaBouncePool(
                max(per_ckpt, 4096),
                slots=4,
                register_fn=self.register_memory if is_rdma else None,
            )
            self._mamba_bounce_pools[name] = bp
            _log.info(
                "dfkv: _MambaBouncePool pool=%s slots=%d slot_bytes=%d "
                "total_bytes=%d active_mrs=%d",
                name, bp.num_slabs, bp.slot_bytes, bp.total_bytes, bp.active_mrs)
        _log.info("dfkv: pp_share_boundaries mamba pool=%s layers=[%d,%d) "
                  "segments=%s kda_slices=%s hg=%d num_hg=%d hg_indices=%s "
                  "zero_copy=%s", name, begin, end, segments, slices, hg,
                  num_hg, hg_indices, groups_per_rank == 1)

    def _pp_share_range(self) -> tuple[int, int]:
        if self.enable_pp:
            return self._stage_layers()
        return 0, self._pp_share[-1]

    def _sub(self) -> int:
        segments = self._pp_share_segments()
        return len(self._kv_components()) * (len(segments) if segments else 1)

    def _page_objects(self, pool, keys, ptrs, sizes, keys_fn, sub):
        """Flat (keys, ptrs, sizes) of these pages' objects: one buffer per
        object, or with pp_share_boundaries one page buffer cut into its
        segments' layer ranges."""
        sks, sp, ss = [], [], []
        units = getattr(self, "_pp_share_units", {}).get(pool)
        if getattr(self, "_pp_share", None) and units is None:
            raise RuntimeError(
                f"pp_share_boundaries: pool {pool!r} has no segment layout")
        if units is None:
            assert len(ptrs) == len(keys) * sub, (len(ptrs), len(keys), sub)
            for i, k in enumerate(keys):
                for j, sk in enumerate(keys_fn(k)):
                    sks.append(sk); sp.append(int(ptrs[i * sub + j])); ss.append(int(sizes[i * sub + j]))
            return sks, sp, ss
        layers, slices = units
        mamba_meta = getattr(self, "_pp_share_mamba_meta", {}).get(pool)
        if mamba_meta is not None:
            # Zero-copy multi-component (temporal, conv0) path when local_heads == H_g.
            ncomp = len(mamba_meta["components"])
            if len(ptrs) != len(keys) * ncomp:
                raise RuntimeError(
                    f"pp_share_boundaries: mamba pool {pool!r} gave {len(ptrs)} "
                    f"buffers for {len(keys)} pages x {ncomp} components")
            for i, k in enumerate(keys):
                comp_bases = []
                for c in range(ncomp):
                    size = int(sizes[i * ncomp + c])
                    if size % layers:
                        raise RuntimeError(
                            f"pp_share_boundaries: mamba pool {pool!r} comp {c} "
                            f"of {size} bytes is not {layers} equal layers")
                    comp_bases.append((int(ptrs[i * ncomp + c]), size // layers))
                page_keys = keys_fn(k)
                expected = len(slices) * ncomp
                if len(page_keys) != expected:
                    raise RuntimeError(
                        f"pp_share_boundaries: mamba pool {pool!r} key count "
                        f"{len(page_keys)} != {expected}")
                ki = 0
                for first, count in slices:
                    for base_ptr, stride in comp_bases:
                        sks.append(page_keys[ki])
                        sp.append(base_ptr + first * stride)
                        ss.append(count * stride)
                        ki += 1
            return sks, sp, ss
        if len(ptrs) != len(keys):
            raise RuntimeError(
                f"pp_share_boundaries: pool {pool!r} gave {len(ptrs)} buffers "
                f"for {len(keys)} pages")
        for i, k in enumerate(keys):
            size = int(sizes[i])
            if size % layers:
                raise RuntimeError(
                    f"pp_share_boundaries: pool {pool!r} page of {size} bytes "
                    f"is not {layers} equal layers")
            stride = size // layers
            for sk, (first, count) in zip(keys_fn(k), slices):
                sks.append(sk); sp.append(int(ptrs[i]) + first * stride); ss.append(count * stride)
        return sks, sp, ss

    def _flatten(self, keys, ptrs, sizes):
        """Expand per-page keys into per-object (sub) flat arrays."""
        sub = self._sub()
        sks, sp, ss = self._page_objects("kv", keys, ptrs, sizes, self._keys, sub)
        return sub, sks, sp, ss

    def _fold(self, flat_results, npages, sub):
        """A page succeeds iff all its sub-objects succeeded."""
        return [all(flat_results[i * sub + j] for j in range(sub)) for i in range(npages)]

    # ---- retention ----
    @staticmethod
    def _retain_ttl_of(extra_info) -> int:
        """Per-request TTL carried in HiCacheStorageExtraInfo.extra_info."""
        if extra_info is None:
            return 0
        info = extra_info if isinstance(extra_info, dict) else getattr(
            extra_info, "extra_info", None)
        if not isinstance(info, dict):
            return 0
        value = info.get("retain_ttl_s", 0)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            return 0
        return min(value, 0xFFFFFFFF)

    @contextlib.contextmanager
    def _retain_scope(self, extra_info):
        prev = getattr(self._retain_tls, "ttl", 0)
        self._retain_tls.ttl = self._retain_ttl_of(extra_info)
        try:
            yield
        finally:
            self._retain_tls.ttl = prev

    _PENDING_RETAIN_MAX = 1 << 20

    def _retain_set(self, keys, ttl) -> list:
        try:
            codes = dfkv_cabi.call_batch_retain(
                self._lib, self._h, keys, ttl, dfkv_cabi.DFKV_RETAIN_SET)
        except Exception as e:  # retention never fails a backup or touch
            self._warn_retain("retain SET", e)
            codes = [dfkv_cabi.DFKV_RET_ERROR] * len(keys)
            self._metrics.on_retain(codes)
            return codes
        counts = self._metrics.on_retain(codes) or {}
        # A key not stored yet ("miss") is parked for its write; "unprotected"
        # is an answer within the server's policy. A denial, an error or a
        # node without retention means the requested lifetime is not had.
        failed = {r: counts[r] for r in ("denied", "unsupported", "error")
                  if counts.get(r)}
        if failed:
            self._warn_retain(
                "retain SET", f"{sum(failed.values())}/{len(codes)} keys not "
                f"protected for {ttl}s ({failed})")
        return codes

    def _park_retain(self, keys, ttl) -> None:
        """Park a TTL for keys not stored yet. Their write protects them for
        what is left of it, and not at all once it has run out. Before, a
        parked TTL never lapsed: a page written long after the touch (or a
        key whose write never came, until 2^20 newer keys pushed it out) was
        protected for a full TTL the request no longer needed."""
        now = time.monotonic()
        with self._pending_lock:
            pending = self._pending_retain
            for sk in keys:
                pending[sk] = max(now + ttl, pending.get(sk, now))
                pending.move_to_end(sk)
            while pending and (len(pending) > self._PENDING_RETAIN_MAX
                               or next(iter(pending.values())) <= now):
                pending.popitem(last=False)

    def _retain_after_write(self, sks, stored) -> None:
        """SET every stored sub-object of this write that carries a TTL:
        from the write's extra_info, or parked by an earlier batch_touch."""
        if not self._has_retain:
            return
        ctx_ttl = getattr(self._retain_tls, "ttl", 0)
        pending = getattr(self, "_pending_retain", None)
        by_ttl: dict = {}
        if pending:
            now = time.monotonic()
            with self._pending_lock:
                for sk, ok in zip(sks, stored):
                    if not ok:
                        continue
                    # What is left of the parked protection, not a new TTL.
                    deadline = pending.pop(sk, now)
                    left = math.ceil(deadline - now) if deadline > now else 0
                    ttl = max(ctx_ttl, left)
                    if ttl > 0:
                        by_ttl.setdefault(ttl, []).append(sk)
        elif ctx_ttl > 0:
            by_ttl[ctx_ttl] = [sk for sk, ok in zip(sks, stored) if ok]
        for ttl, keys in by_ttl.items():
            if keys:
                self._retain_set(keys, ttl)

    _RETAIN_WARN_INTERVAL_S = 60.0

    def _warn_retain(self, what: str, exc: Exception) -> None:
        """Rate-limited warning for retention calls on the request path."""
        now = time.monotonic()
        if now - getattr(self, "_retain_warn_at", float("-inf")) < self._RETAIN_WARN_INTERVAL_S:
            self._retain_warn_suppressed = getattr(self, "_retain_warn_suppressed", 0) + 1
            return
        suppressed = getattr(self, "_retain_warn_suppressed", 0)
        self._retain_warn_at = now
        self._retain_warn_suppressed = 0
        _log.warning("dfkv %s failed: %s (%d similar suppressed)", what, exc, suppressed)

    # --- retention ownership: exactly the objects this rank writes ---------
    def _rank_writes_kv(self) -> bool:
        """Whether this rank writes main-KV objects.

        Replicated MLA latent has one elected writer per physical CP/DCP
        coordinate; every other layout writes on every rank.
        """
        return not self.is_mla or self._mla_replica_writer

    def _rank_writes_pool(self, name: str) -> bool:
        """Write gate of one v2 pool: followers still write rank-sharded state.

        Under hybrid pp_share_boundaries with replicated Prefill-CP (pcp_size > 1),
        SGLang runs the KDA recurrence over the whole sequence on every CP rank
        (kimi_k3.py forward_pre_o_proj gathers it with
        cp_interleave_to_sequence_order). Only SGLang's CP-TP group sharing is
        supported (cp_tp_group_sharing_hook.py: the CP group is the TP group and
        linear attention keeps its TP head partition): each CP rank owns disjoint
        KDA/Mamba head groups (tp_rank == pcp_rank), so every rank writes its own
        groups, with no key overlap. Anything else (False or None) fails closed.
        """
        if (
            name in getattr(self, "_pp_share_mamba_meta", {})
            and self.pcp_size > 1
            and self.prefill_cp_storage_layout == "replicated"
        ):
            cp_tp_shared = getattr(self, "_cp_tp_group_sharing", None)
            if cp_tp_shared is not True:
                raise RuntimeError(
                    f"pp_share_boundaries: mamba pool {name!r} with replicated "
                    f"pcp_size={self.pcp_size} requires cp_tp_group_sharing=True, "
                    f"got {cp_tp_shared!r}"
                )
            if self.tp_size != self.pcp_size or self.tp_rank != self.pcp_rank:
                raise RuntimeError(
                    f"pp_share_boundaries: cp_tp_group_sharing=True requires "
                    f"tp_size==pcp_size and tp_rank==pcp_rank, got "
                    f"tp={self.tp_rank}/{self.tp_size} pcp={self.pcp_rank}/{self.pcp_size}"
                )
            return True
        return self._rank_writes_kv() or not self._pool_is_replicated(name)

    def _retain_side_pools(self):
        draft_sidecar = getattr(self, "_draft_sidecar_name", None)
        for name in getattr(self, "_pool_component_names", ()):
            if (name not in ("kv", "__default__")
                    and name != draft_sidecar
                    and self._rank_writes_pool(name)):
                yield name

    def _stored_keys(self, pool: str, page_hash) -> List[bytes]:
        """Physical keys one page occupies in ``pool``, in the form written.

        Device-direct (L2-bypass) writes store SG-chunked keys, so retention on
        the bare key would miss them. The chunk count is recorded by
        _flatten_device, and for primary KV also when the device pool is
        registered with the bypass requested (_record_kv_sg_groups). Where
        neither has happened only chunk 0 is known.
        """
        if pool in ("kv", "__default__"):
            device = self._device_direct_active()
            base = self._keys(page_hash, device)
            pool = "kv"
        else:
            device = pool in getattr(self, "_sidecar_device_pools", {})
            base = self._pool_keys(pool, page_hash, device)
        if not device:
            return base
        chunks = getattr(self, "_sg_chunks", {}).get(pool, 1)
        return [self._sg_group_key(sk, ci) for sk in base for ci in range(chunks)]

    def _retain_object_keys(self, keys) -> List[bytes]:
        """Every object of these pages that this rank writes, and nothing else."""
        sks = ([sk for k in keys for sk in self._stored_keys("kv", k)]
               if self._rank_writes_kv() else [])
        for pool in self._retain_side_pools():
            for k in keys:
                sks.extend(self._stored_keys(pool, k))
        sks.extend(self._retain_draft_keys(keys))
        return sks

    def _retain_draft_keys(self, keys) -> List[bytes]:
        """The EAGLE draft KV (and optional draft indexer sidecar) objects of
        these pages that this rank writes.

        A draft write applies its TTL like every write; without these keys a
        touch renewed the target's KV and never the draft's, so the draft
        expired first and loaded pages ran without it. Its layout (objects
        and SG groups per page) is known once this process has moved a
        draft page; before that the draft is not renewed.
        """
        out: List[bytes] = []
        if self._rank_writes_draft():
            sub, chunks = self._draft_layout
            out.extend(self._sg_group_key(sk, ci) for k in keys
                       for sk in self._draft_keys(k, sub) for ci in range(chunks))
        draft_sidecar = getattr(self, "_draft_sidecar_name", None)
        if draft_sidecar and self._rank_writes_pool(draft_sidecar):
            for k in keys:
                out.extend(self._stored_keys(draft_sidecar, k))
        return out

    def _retain_draft_count(self, npages: int) -> int:
        """How many of _retain_object_keys' keys (the last ones) are draft."""
        count = 0
        if self._rank_writes_draft():
            sub, chunks = self._draft_layout
            count += npages * sub * chunks
        draft_sidecar = getattr(self, "_draft_sidecar_name", None)
        if draft_sidecar and self._rank_writes_pool(draft_sidecar):
            chunks = getattr(self, "_sg_chunks", {}).get(draft_sidecar, 1)
            count += npages * self._pool_sub(draft_sidecar) * chunks
        return count

    def _rank_writes_draft(self) -> bool:
        """Whether this rank writes draft KV objects (layout known)."""
        layout = getattr(self, "_draft_layout", None)
        if layout is None or getattr(self, "mem_pool_device_draft", None) is None:
            return False
        # A replicated (one-object) draft is written by the replica writer.
        return layout[0] != 1 or self._rank_writes_kv()

    @_storage_io
    def retain_owns_objects(self) -> bool:
        """Whether this rank writes any object and so must vote on a TTL.

        A follower may skip replicated MLA KV yet own rank-sharded side-pool
        state (e.g. KDA). Ownership depends on the registered pools, so asking
        before any pool is registered is a caller ordering bug, not a no.
        """
        if (getattr(self, "mem_pool_host", None) is None
                and getattr(self, "mem_pool_device", None) is None
                and not getattr(self, "_pool_component_names", None)):
            raise RuntimeError(
                "retain_owns_objects() called before any HiCache pool was registered")
        return (self._rank_writes_kv()
                or next(self._retain_side_pools(), None) is not None
                or self._rank_writes_draft())

    # Prefixes batch_touch protected recently: identity -> (ttl, monotonic s).
    _TOUCH_DEBOUNCE_MAX = 4096
    _touch_seen = None
    _touch_lock = threading.Lock()

    def _touch_is_fresh(self, prefix, ttl: int) -> bool:
        with self._touch_lock:
            seen = self._touch_seen
            entry = seen.get(prefix) if seen else None
        if entry is None:
            return False
        seen_ttl, at = entry
        return seen_ttl >= ttl and time.monotonic() - at < ttl / 10.0

    def _touch_note(self, prefix, ttl: int) -> None:
        with self._touch_lock:
            if self._touch_seen is None:
                self._touch_seen = collections.OrderedDict()
            seen = self._touch_seen
            seen[prefix] = (ttl, time.monotonic())
            seen.move_to_end(prefix)
            while len(seen) > self._TOUCH_DEBOUNCE_MAX:
                seen.popitem(last=False)

    def _prefix_identity(self, keys):
        """Exact identity of a prefix without building its object keys, and
        of the key form those keys take: a prefix judged while its pages were
        bare keys, or while only SG group 0 was known, was not judged in the
        form written later."""
        return (len(keys), keys[0], keys[-1], hash(tuple(keys)),
                self._device_direct_active(),
                tuple(sorted(getattr(self, "_sg_chunks", {}).items())),
                getattr(self, "_draft_layout", None))

    # Prefixes retain_precheck admitted recently: identity -> (ttl, s).
    _precheck_seen = None
    # Longest reuse of an admission: the node's headroom can change sooner
    # than a tenth of a long TTL.
    _PRECHECK_REUSE_MAX_S = 30.0

    @_storage_io
    def retain_precheck(self, keys, extra_info=None) -> int:
        """TTL this rank admits for the whole prefix ``keys``, without a write.

        Returns min(requested, ring cap) when the ring supports retention and
        every owner of this rank's objects reported enough headroom; otherwise
        0 (do not promise or bill a TTL). Advisory: capacity can change before
        the asynchronous SET, and the caller combines all owning ranks' votes.

        SGLang asks this for every request that carries a TTL, and each call
        built the object keys of the whole prefix and made two round trips.
        An admission is therefore reused for a tenth of its TTL (the renewal
        interval of batch_touch), at most 30 s; a refusal is always asked
        again.
        """
        ttl = self._retain_ttl_of(extra_info)
        if not ttl or not keys or not self._has_retain:
            return 0
        prefix = self._prefix_identity(keys)
        now = time.monotonic()
        with self._touch_lock:
            entry = self._precheck_seen.get(prefix) if self._precheck_seen else None
        window = min(ttl / 10.0, self._PRECHECK_REUSE_MAX_S)
        if entry is not None and entry[0] == ttl and now - entry[2] < window:
            return entry[1]
        try:
            supported, cap = dfkv_cabi.call_retain_limits(self._lib, self._h)
            if supported != 1 or cap <= 0:
                return 0
            sks = self._retain_object_keys(keys)
            if sks and dfkv_cabi.call_retain_precheck(self._lib, self._h, sks):
                admitted = min(ttl, cap)
                with self._touch_lock:
                    if self._precheck_seen is None:
                        self._precheck_seen = collections.OrderedDict()
                    seen = self._precheck_seen
                    seen[prefix] = (ttl, admitted, now)
                    seen.move_to_end(prefix)
                    while len(seen) > self._TOUCH_DEBOUNCE_MAX:
                        seen.popitem(last=False)
                return admitted
        except Exception as e:
            self._warn_retain("retention precheck", e)
        return 0

    @_storage_io
    def batch_touch(self, keys, extra_info=None) -> None:
        """Renew retention of pages served from device/host memory.

        Called by SGLang for prefix hits that never reach storage. Refreshes
        the objects of those pages that this rank writes (main KV and side
        pools).

        With a ``retain_ttl_s`` in ``extra_info`` the prefix is protected
        with a SET, which the native client never debounces, and every call
        rebuilt the keys of the whole prefix for it: on a hot prefix that is
        thousands of keys and two round trips per request. A prefix that this
        process protected for at least that TTL within the last tenth of it
        is therefore skipped before any key is built -- the same renewal
        interval the native client applies to a REFRESH with a TTL hint.
        """
        if not keys or not self._has_retain:
            return
        ttl = self._retain_ttl_of(extra_info)
        prefix = None
        if ttl > 0:
            prefix = self._prefix_identity(keys)
            if self._touch_is_fresh(prefix, ttl):
                return
        sks = self._retain_object_keys(keys)
        if not sks:
            return
        try:
            # Decision 9: protect the whole prefix or none of it.
            if ttl > 0 and dfkv_cabi.call_retain_precheck(
                    self._lib, self._h, sks):
                codes = self._retain_set(sks, ttl)
                # Skip the next touches only if this one left nothing undone:
                # every object protected, or parked below to be protected by
                # its write.
                if all(c in dfkv_cabi.RETAIN_PROTECTED_CODES
                       or c == dfkv_cabi.DFKV_RET_MISS for c in codes):
                    self._touch_note(prefix, ttl)
                # Draft objects (last in sks) are not parked: a draft page is
                # written best-effort, so a missing one may never be, and
                # parking it on every touch would fill the table.
                parkable = len(sks) - self._retain_draft_count(len(keys))
                missing = [sk for sk, c in zip(sks[:parkable], codes)
                           if c == dfkv_cabi.DFKV_RET_MISS]
                if missing:
                    self._park_retain(missing, ttl)
            else:
                dfkv_cabi.call_batch_retain(
                    self._lib, self._h, sks, ttl,
                    dfkv_cabi.DFKV_RETAIN_REFRESH)
        except Exception as e:
            self._warn_retain("batch_touch", e)

    def _batch_exist_flat(self, subkeys, renew: bool = True) -> List[bool]:
        """Which of ``subkeys`` exist. With ``renew`` (and a ring that has
        retention) the probe is a REFRESH that also renews each hit."""
        if not subkeys:
            return []
        if self._has_retain and renew:
            # Every existence probe is a REFRESH: a hit renews whatever
            # retention the object carries, at no extra round trip.
            try:
                codes = dfkv_cabi.call_batch_retain(
                    self._lib, self._h, subkeys, 0,
                    dfkv_cabi.DFKV_RETAIN_REFRESH)
            except RuntimeError:
                return [False] * len(subkeys)
            return [c in dfkv_cabi.RETAIN_HIT_CODES for c in codes]
        karr, klens, key_owners = make_key_array(subkeys)
        out = (ctypes.c_int * len(subkeys))()
        rc = self._lib.dfkv_batch_exist(
            self._h, karr, klens, len(subkeys), out)
        if rc != 0:
            return [False] * len(subkeys)
        del key_owners
        return [out[i] == 1 for i in range(len(subkeys))]

    # batch_exists_v2's renewal runs off the lookup path: one worker per
    # instance, started on first use (class-level defaults until then).
    _RENEW_QUEUE_MAX = 8
    _renew_q: "Optional[queue.Queue]" = None

    def _renew_async(self, keys) -> None:
        """REFRESH ``keys`` on a background thread: the caller (SGLang's
        prefetch decision) does not wait a round trip for a renewal. Best
        effort: count rejected keys once, including submissions after close."""
        with self._renew_lock:
            if not self._closed:
                if self._renew_q is None:
                    q = queue.Queue(maxsize=self._RENEW_QUEUE_MAX)
                    worker = ClientWorker(
                        target=self._renew_loop,
                        args=(weakref.ref(self), q, self._metrics),
                        name="dfkv-renew", daemon=True)
                    worker.start()
                    self._renew_q, self._renew_thread = q, worker
                try:
                    # Shutdown must not detach the queue between lookup and put.
                    self._renew_q.put_nowait(keys)
                    return
                except queue.Full:
                    pass
        self._metrics.on_renew_dropped(len(keys))

    @staticmethod
    def _renew_loop(owner, q, metrics) -> None:
        while True:
            keys = q.get()
            if keys is None:  # _stop_renewals: the handle is about to close
                q.task_done()
                return
            client = owner()
            try:
                if client is None or client._closed:
                    metrics.on_renew_dropped(len(keys))
                    continue
                client._batch_exist_flat(keys)
            except Exception as e:  # a renewal never stops the next ones
                if client is not None:
                    client._warn_retain("async renewal", e)
            finally:
                del client  # never keep the connector alive across q.get()
                q.task_done()

    def _stop_renewals(self, q) -> None:
        """Discard queued work and wait for the renewal using the handle."""
        if q is None:
            return
        dropped = 0
        while True:
            try:
                keys = q.get_nowait()
            except queue.Empty:
                break
            q.task_done()
            dropped += len(keys)
        q.put(None)
        if dropped:
            try:
                self._metrics.on_renew_dropped(dropped)
            except Exception:
                _log.exception("dfkv: failed to report dropped renewals")
        worker = self._renew_thread
        if worker is threading.current_thread():
            return
        if worker is None or not worker.wait_for_exit():
            raise RuntimeError("HiCache renewal worker did not exit")

    def _note_device_host_read_once(self):
        """One-time warning: a host read of device-direct KV loads nothing."""
        if getattr(self, "_device_host_read_noted", False):
            return
        self._device_host_read_noted = True
        _log.warning(
            "dfkv: batch_get_v1 called while primary KV is stored "
            "device-direct; the host read cannot load those objects and "
            "reports every page missing (the device entries load them)")

    def _note_host_write_while_device_direct(self, pages: int) -> None:
        """A host-form write while primary KV is stored device-direct.

        It happens when the controller falls back to the host path after the
        device pool was registered (e.g. a hybrid sidecar's registration
        failed). The pages are stored under bare keys, while discovery
        (batch_exists) probes the SG-group keys of the device form: they will
        not be found. The write is done as before; it is counted, and the
        first one logged.
        """
        self._metrics.on_host_write_while_device_direct(pages)
        if getattr(self, "_host_write_device_noted", False):
            return
        self._host_write_device_noted = True
        _log.warning(
            "dfkv: host-form batch_set_v1 while primary KV is stored "
            "device-direct (the controller fell back to the host path after "
            "the device pool was registered); these pages are stored under "
            "bare keys that the device-form existence probes do not look "
            "up, so they will not be found. Counted in "
            "dfkv_hicache_host_writes_while_device_direct_pages_total")

    def _note_logical_anchor_once(self):
        """One-time notice that the primary KV pool is a logical anchor.

        SGLang builds a *logical anchor* (LogicalHostPool) as the primary "kv"
        pool for V4/DSA multi-pool models such as GLM-5.2 — it carries no KV
        tensor, so get_page_buffer_meta() returns None. The real KV rides the v2
        side-pool path (batch_set_v2/batch_get_v2); the v1 anchor writes a
        one-byte "kv" marker so the v2 existence check can anchor the hit prefix.
        This mirrors the reference backend's logical marker semantics.
        Informational, not an error — the path works, but it is newly enabled,
        confirm the hit rate via metrics."""
        if self._anchor_notice_printed:
            return
        self._anchor_notice_printed = True
        import sys as _sys
        print("[dfkv] NOTE: primary KV pool is a logical anchor "
              "(get_page_buffer_meta -> None) — a V4/DSA multi-pool model "
              f"(model={self.model!r}, e.g. GLM-5.2). The v1 anchor writes a "
              "one-byte 'kv' marker; real KV rides the v2 side-pool path. Verify L3 "
              "hit rate via metrics; if low, the LMCache MP connector "
              "(docs/CONNECTORS.md #4.5) is the alternative path for GLM-5.x DSA.",
              file=_sys.stderr, flush=True)

    def _write_anchor_markers(self, keys) -> List[bool]:
        pages = self._write_anchor_markers_impl(keys)
        # Like every other write: retain with this write's TTL, or with the
        # one a batch_touch parked for these markers before they existed.
        # Only the first was done; a parked TTL was never applied, and an
        # evicted marker zeroes the hit prefix of side pools it protects.
        if (getattr(self._retain_tls, "ttl", 0) > 0
                or getattr(self, "_pending_retain", None)):
            sub = self._sub()
            self._retain_after_write(
                [sk for k in keys for sk in self._keys(k)],
                [ok for ok in pages for _ in range(sub)])
        return pages

    def _write_anchor_markers_impl(self, keys) -> List[bool]:
        """Write a one-byte marker object per "kv" sub-key so a later
        batch_exists / batch_exists_v2 can find the primary-pool prefix.

        Used only for the logical-anchor case (V4/DSA, e.g. GLM-5.2): the anchor
        pool holds no KV buffer, so there is nothing to zero-copy. The marker is
        non-empty so native dfkv charges tenant byte quota for every allocated
        object while preserving SGLang's logical-anchor existence semantics.
        Namespace and object-key identity isolate incompatible writers; the
        matching read loads that byte to refresh actual consumption recency.
        A page succeeds iff all its sub-object markers were written."""
        sub = self._sub()
        sks = [sk for k in keys for sk in self._keys(k)]
        if not sks:
            return []
        owner, source = self._marker_buffer(1, put=True)
        karr, klens, parr, sarr, out, key_owners = _arrays(
            sks, [source] * len(sks), [1] * len(sks))
        self._lib.dfkv_batch_put(
            self._h, karr, klens, parr, sarr, len(sks), out)
        del key_owners
        return self._fold(
            [out[i] == 1 for i in range(len(sks))], len(keys), sub)

    # --- zero-copy v1 batch path (the one the controller calls) ---
    @_storage_io
    @_with_retain_scope
    def batch_set_v1(self, keys, host_indices, extra_info=None) -> List[bool]:
        n = len(keys)
        with _tracing.span("batch_set_v1", n) as _sp, \
                access_log("batch_set_v1", lambda: f"{self._alog_tag} {n} keys") as r:
            # MLA latent is replicated only within one attention-TP subgroup.
            # PCP/DCP shards elect an independent writer per physical coordinate.
            if not self._rank_writes_kv():
                r.result = "backup_skip"
                if _sp:
                    _sp.attrs = {"dfkv.backup_skip": True}
                return [True] * n
            meta = self._host_page_meta(self.mem_pool_host, host_indices, n)
            if _meta_has_no_layout(meta):
                # Primary "kv" pool is a *logical anchor* holding no KV buffer
                # (V4/DSA-compressed models, e.g. GLM-5.2: SGLang registers a
                # LogicalHostPool whose get_page_buffer_meta() returns None). The
                # real KV lives in compressed side-pools written via batch_set_v2;
                # there is nothing to zero-copy on the anchor, but we still write
                # a one-byte "kv" marker per page so the v2 existence check can
                # anchor the hit prefix. Single-pool models (MLA/MHA) never
                # return None, so this branch is inert for them.
                self._note_logical_anchor_once()
                res = self._write_anchor_markers(keys)
                r.result = f"anchor_marker {sum(res)}/{n}"
                if _sp:
                    _sp.hits = sum(res)
                    _sp.attrs = {"dfkv.anchor_marker": True}
                return res
            if self._device_direct_active():
                self._note_host_write_while_device_direct(n)
            ptrs, sizes = meta
            sub, sks, sp, ss = self._flatten(keys, ptrs, sizes)
            t0 = time.perf_counter()
            flat, recovered = self._put_flat(sks, sp, ss)
            dur = time.perf_counter() - t0
            res = self._fold(flat, n, sub)
            r.result = f"ok {sum(res)}/{n}"
            if recovered:
                r.result += f" retry_ok={recovered}"
            if _sp:
                _sp.hits = sum(res); _sp.bytes = sum(ss)
            self._metrics.on_set(pages=n, ok_pages=sum(res), nbytes=sum(ss), seconds=dur)
            # Fleet op metrics (put/get/exist/...) are accumulated in the C++
            # KVClient (the chokepoint all connectors share) and forwarded over
            # OTLP by the snapshot poller — see dfkv_telemetry.parse_client_ops.
            return res

    def _sg_width(self) -> int:
        """Negotiated SG segments per key (HCA max_sge budget), cached."""
        w = getattr(self, "_sg_width_cache", 0)
        if not w:
            try:
                w = int(self._lib.dfkv_max_sg_segs(self._h))
            except Exception:
                w = 0
            w = w or 29  # ConnectX-era fallback: max_sge=30, one SGE reserved
            self._sg_width_cache = w
        return w

    def _sg_group_key(self, sk: bytes, ci: int) -> bytes:
        return sg_key(sk, self._sg_width(), ci)

    def _flatten_device(self, keys, seg_ptrs, seg_sizes, keys_fn=None, sub=None,
                        pool="kv"):
        """Expand per-page keys into per-sub-object (k[/v]) sub-keys, pairing each
        with its per-layer device segment list. Parallel to _flatten, but every
        entry is a segment LIST (one per layer), not a single (ptr, size).

        A page's layer_num segments can exceed the HCA's per-key SG budget
        (max_sge-1, e.g. 29 on ConnectX < 36/61 layers), so each sub-object is
        chunked into binary SG-coordinate keys of at most _sg_width()
        consecutive layers. Write and read derive the identical deterministic
        split from (layer count, width), so layer-major bytes reassemble exactly.
        Chunk count is uniform across pages, so _fold()'s per-page stride is
        sub * nchunks. Width is always part of key identity, so clients that
        negotiate different widths miss (cold) instead of reading mis-split
        bytes.

        keys_fn/sub default to the main-KV key scheme (self._keys / self._sub);
        DSA indexer and EAGLE draft sidecars pass their own key builder and
        object count while reusing the same SG chunking. ``pool`` names the
        retained pool whose chunk count is recorded for _stored_keys (None for
        the draft, which retention does not cover).
        """
        keys_fn = keys_fn or (lambda h: self._keys(h, device=True))
        if getattr(self, "_pp_share", None):
            raise RuntimeError(
                "pp_share_boundaries does not support device-direct transfer")
        sub = self._sub() if sub is None else sub
        assert len(seg_ptrs) == len(keys) * sub, (len(seg_ptrs), len(keys), sub)
        w = self._sg_width()
        sks, sp, ss = [], [], []
        nchunks = 1
        for i, k in enumerate(keys):
            for j, sk in enumerate(keys_fn(k)):
                p = [int(x) for x in seg_ptrs[i * sub + j]]
                s = [int(x) for x in seg_sizes[i * sub + j]]
                nchunks = max(1, (len(p) + w - 1) // w)
                for ci in range(nchunks):
                    sks.append(self._sg_group_key(sk, ci))
                    sp.append(p[ci * w:(ci + 1) * w])
                    ss.append(s[ci * w:(ci + 1) * w])
        if pool is not None and keys:
            if not hasattr(self, "_sg_chunks"):
                self._sg_chunks = {}
            self._sg_chunks[pool] = nchunks
        return sub * nchunks, sks, sp, ss

    def _batch_put_sg(self, sks, seg_ptrs, seg_sizes) -> List[bool]:
        """Scatter-gather batch put: sub-key sks[i] stores the in-order
        concatenation of its per-layer segments seg_ptrs[i][..]/seg_sizes[i][..] as
        one dfkv key (one RDMA multi-SGE op). Returns per-key success bools."""
        n = len(sks)
        if n == 0:
            return []
        karr, klens, key_owners = make_key_array(sks)
        # Keep the per-key inner arrays alive for the whole call (mirrors the vLLM
        # connector's batch_put_sg): the outer arrays hold casts of these.
        inner_p = [(ctypes.c_void_p * len(p))(*[ctypes.c_void_p(int(x)) for x in p])
                   for p in seg_ptrs]
        inner_s = [(ctypes.c_uint64 * len(s))(*[int(x) for x in s])
                   for s in seg_sizes]
        parr = (ctypes.POINTER(ctypes.c_void_p) * n)(
            *[ctypes.cast(a, ctypes.POINTER(ctypes.c_void_p)) for a in inner_p])
        sarr = (ctypes.POINTER(ctypes.c_uint64) * n)(
            *[ctypes.cast(a, ctypes.POINTER(ctypes.c_uint64)) for a in inner_s])
        narr = (ctypes.c_int * n)(*[len(p) for p in seg_ptrs])
        out = (ctypes.c_int * n)()
        rc = self._lib.dfkv_batch_put_sg(
            self._h, karr, klens, parr, sarr, narr, n, out)
        if rc != 0:
            return [False] * n
        del key_owners
        return [out[i] == 1 for i in range(n)]

    def _length_heal(self) -> _LengthHeal:
        heal = self.__dict__.get("_length_heal_state")
        if heal is None:
            with _LENGTH_HEAL_INIT:
                heal = self.__dict__.setdefault(
                    "_length_heal_state", _LengthHeal())
        return heal

    def _note_length_mismatch(self, keys):
        """Keys a read found stored with another length (see _LengthHeal)."""
        if not keys:
            return
        self._metrics.on_length_mismatch(len(keys))
        if self._length_heal().note(keys):
            _log.warning(
                "dfkv-hicache: %d key(s) are stored with another length than "
                "this process reads (%s); each is rewritten once. If this "
                "persists (dfkv_hicache_length_mismatch_keys_total keeps "
                "rising), two deployments with different layouts share a "
                "namespace: give them distinct model_revision values or set "
                "bind_runtime_layout", len(keys), self._alog_tag)

    _HEAL_REREAD_BYTES = 64 << 20

    def _take_length_heal(self, sks, sizes):
        """Indexes of sks to rewrite: removed from the store here, so the
        caller's PUT stores this process's value (the node keeps an existing
        key's value on PUT). A noted key is read again first, at the size
        this write stores: one that now reads correctly, is absent, or
        cannot be read is not removed."""
        heal = self._length_heal().take(sks)
        if not heal:
            return []
        lib = self._lib
        if not (hasattr(lib, "dfkv_batch_remove")
                and hasattr(lib, "dfkv_batch_get_st")):
            return []
        # Re-read in chunks through one scratch buffer: after a layout change
        # every key of a batch is pending, and their sum can reach GBs.
        cap = max(self._HEAL_REREAD_BYTES, max(sizes[i] for i in heal))
        scratch = (ctypes.c_ubyte * min(cap, sum(sizes[i] for i in heal)))()
        stale = []
        start = 0
        while start < len(heal):
            chunk, ptrs, at = [], [], 0
            for i in heal[start:]:
                if chunk and at + sizes[i] > len(scratch):
                    break
                chunk.append(i)
                ptrs.append(ctypes.addressof(scratch) + at)
                at += sizes[i]
            start += len(chunk)
            n = len(chunk)
            karr, klens, parr, sarr, out, key_owners = _arrays(
                [sks[i] for i in chunk], ptrs, [sizes[i] for i in chunk])
            status = (ctypes.c_uint8 * n)()
            lib.dfkv_batch_get_st(
                self._h, karr, klens, parr, sarr, n, out, status)
            del key_owners
            stale += [i for m, i in enumerate(chunk)
                      if status[m] == _ST_LENGTH_MISMATCH]
        if stale:
            karr, klens, key_owners = make_key_array([sks[i] for i in stale])
            out = (ctypes.c_int * len(stale))()
            lib.dfkv_batch_remove(self._h, karr, klens, len(stale), out)
            del key_owners
        return stale

    def _get_flat(self, sks, sp, ss):
        """Exact-size batch GET: hit per sub-key. A key stored with another
        length is noted for one rewrite."""
        n = len(sks)
        karr, klens, parr, sarr, out, key_owners = _arrays(sks, sp, ss)
        if hasattr(self._lib, "dfkv_batch_get_st"):
            status = (ctypes.c_uint8 * n)()
            self._lib.dfkv_batch_get_st(
                self._h, karr, klens, parr, sarr, n, out, status)
            self._note_length_mismatch(
                [sks[i] for i in range(n) if status[i] == _ST_LENGTH_MISMATCH])
        else:
            self._lib.dfkv_batch_get(self._h, karr, klens, parr, sarr, n, out)
        del key_owners
        return [out[i] == 1 for i in range(n)]

    def _put_sg_flat(self, sks, seg_ptrs, seg_sizes):
        """(stored per sub-key, retry recoveries); see _put_flat."""
        stored, recovered = self._put_sg_flat_impl(sks, seg_ptrs, seg_sizes)
        self._retain_after_write(sks, stored)
        return stored, recovered

    def _put_sg_flat_impl(self, sks, seg_ptrs, seg_sizes):
        """SG put with the same phase-9 exist gate + single transient retry as
        _put_flat (the contiguous host put), so the L2-bypass path inherits the
        identical backup-dedup and burst-failure recovery semantics."""
        recovered = 0
        if not sks:
            return [], 0
        heal = self._take_length_heal(
            sks, [sum(sizes) for sizes in seg_sizes])
        if self._backup_exist_gate:
            present = list(self._batch_exist_flat(sks))
            for i in heal:
                present[i] = False
            todo = [i for i, p in enumerate(present) if not p]
            if not todo:
                return [True] * len(sks), 0
        else:
            present = [False] * len(sks)
            todo = list(range(len(sks)))
        for attempt in (0, 1):
            if not todo:
                break
            if attempt:
                time.sleep(0.01)  # let the write burst drain first
            out = self._batch_put_sg(
                [sks[i] for i in todo], [seg_ptrs[i] for i in todo],
                [seg_sizes[i] for i in todo])
            failed = []
            for m, i in enumerate(todo):
                present[i] = out[m]
                if not present[i]:
                    failed.append(i)
                elif attempt:
                    recovered += 1
            todo = failed
        return present, recovered

    @_device_io
    @_with_retain_scope
    def batch_set_v1_device(self, keys, device_indices, extra_info=None) -> List[bool]:
        """L2-bypass write-through: RDMA a page straight from its GPU KV slots to L3
        (no D2H staging). Mirrors batch_set_v1 but the page payload is gathered from
        the layer-first device pool as per-layer scatter-gather segments.

        NOTE (ordering): the device segments concatenate LAYER-major, whereas the
        stock host read (batch_get_v1) reconstructs a page-first (TOKEN-major)
        buffer. The two are transposes; a page written here is byte-coherent only
        with a matching device-direct (layer-major) reader — increment 2 — not with
        the unchanged host read path. See the SGLang-side device_page_meta.py."""
        n = len(keys)
        with _tracing.span("batch_set_v1_device", n) as _sp, \
                access_log("batch_set_v1_device",
                           lambda: f"{self._alog_tag} {n} keys") as r:
            # MLA latent is replicated only within one attention-TP subgroup.
            # PCP/DCP shards elect an independent writer per physical coordinate.
            if not self._rank_writes_kv():
                r.result = "backup_skip"
                if _sp:
                    _sp.attrs = {"dfkv.backup_skip": True}
                return [True] * n
            from sglang.srt.mem_cache.device_page_meta import (
                get_device_page_buffer_meta,
            )
            seg_ptrs, seg_sizes = get_device_page_buffer_meta(
                self.mem_pool_device, device_indices)
            sub, sks, sp, ss = self._flatten_device(keys, seg_ptrs, seg_sizes)
            # After _flatten_device: it records the group count probes use.
            self._device_direct_used = True
            nbytes = sum(sum(s) for s in ss)
            t0 = time.perf_counter()
            flat, recovered = self._put_sg_flat(sks, sp, ss)
            dur = time.perf_counter() - t0
            res = self._fold(flat, n, sub)
            r.result = f"ok {sum(res)}/{n} (device-direct)"
            if recovered:
                r.result += f" retry_ok={recovered}"
            if _sp:
                _sp.hits = sum(res); _sp.bytes = nbytes
            self._metrics.on_set(pages=n, ok_pages=sum(res), nbytes=nbytes,
                                 seconds=dur)
            return res

    def _batch_get_sg(self, sks, seg_ptrs, seg_caps):
        """Scatter-gather batch get: sub-key sks[i]'s stored blob is scattered in
        order across the destination buffers seg_ptrs[i][..] of capacity
        seg_caps[i][..] (one RDMA multi-SGE op). Returns (hits, lens): hits[i]==1
        on hit, lens[i]=total stored bytes. Mirrors the vLLM connector's
        batch_get_auto_sg (dfkv_client.py) and is the read twin of _batch_put_sg."""
        n = len(sks)
        if n == 0:
            return [], []
        karr, klens, key_owners = make_key_array(sks)
        # Keep the per-key inner arrays alive for the whole call (the outer arrays
        # hold casts of these) — same lifetime discipline as _batch_put_sg.
        inner_p = [(ctypes.c_void_p * len(p))(*[ctypes.c_void_p(int(x)) for x in p])
                   for p in seg_ptrs]
        inner_c = [(ctypes.c_uint64 * len(c))(*[int(x) for x in c])
                   for c in seg_caps]
        parr = (ctypes.POINTER(ctypes.c_void_p) * n)(
            *[ctypes.cast(a, ctypes.POINTER(ctypes.c_void_p)) for a in inner_p])
        carr = (ctypes.POINTER(ctypes.c_uint64) * n)(
            *[ctypes.cast(a, ctypes.POINTER(ctypes.c_uint64)) for a in inner_c])
        narr = (ctypes.c_int * n)(*[len(p) for p in seg_ptrs])
        out_hit = (ctypes.c_int * n)()
        out_len = (ctypes.c_uint64 * n)()
        device = getattr(self, "_load_device", None)
        scope = contextlib.nullcontext()
        if device is not None:
            # The read and both fences (the native GPU dedup's before it
            # publishes, ours after) act on the current device: make it the
            # destination's for the call, whatever this thread was on.
            import torch
            if torch.cuda.is_available():
                scope = torch.cuda.device(device)
        status = None
        with scope:
            if hasattr(self._lib, "dfkv_batch_get_auto_sg_st"):
                status = (ctypes.c_uint8 * n)()
                rc = self._lib.dfkv_batch_get_auto_sg_st(
                    self._h, karr, klens, parr, carr, narr, n, out_hit,
                    out_len, status)
            else:
                rc = self._lib.dfkv_batch_get_auto_sg(
                    self._h, karr, klens, parr, carr, narr, n, out_hit,
                    out_len)
            if rc != 0:
                return [0] * n, [0] * n
            del inner_p; del inner_c; del parr; del carr; del narr
            if any(h == 1 for h in out_hit):
                _gpu_load_fence(device)
        # Shorter than the destinations: a hit with its stored length, which
        # the callers reject; larger: LENGTH_MISMATCH (the native client
        # reports it only for a stored length it knows to be larger).
        self._note_length_mismatch([
            sks[i] for i in range(n)
            if (out_hit[i] == 1 and out_len[i] < sum(seg_caps[i]))
            or (status is not None and status[i] == _ST_LENGTH_MISMATCH)])
        return [out_hit[i] for i in range(n)], [int(out_len[i]) for i in range(n)]

    @_device_io
    def batch_get_v1_device(self, keys, device_indices, extra_info=None) -> List[bool]:
        """L2-bypass on-demand read: RDMA a page's stored blob straight INTO its
        GPU KV slots (no host staging). The read twin of batch_set_v1_device.

        The device pool is layer-first, so a page's KV scatters across layer_num
        non-contiguous per-layer buffers; get_device_page_buffer_meta yields the
        same per-layer (ptr, size) segment lists the write used, here as the SG GET
        DESTINATIONS (ptr) and capacities (size). Because the stored blob was
        written LAYER-major (batch_set_v1_device), scattering it back across the
        per-layer destination segments reassembles it layer-major into the device
        slots — byte-consistent with the writer. A page succeeds iff every one of
        its sub-objects (k[/v]) hit AND returned its full capacity (a short read is
        a corrupt page -> failure, so the caller recomputes rather than serving it).

        MLA note: the latent is replicated across TP, and only tp_rank 0 wrote it
        (backup_skip). But EVERY rank must READ its own copy into its own device
        slots, so there is NO read-side rank skip (unlike the write)."""
        n = len(keys)
        with _tracing.span("batch_get_v1_device", n) as _sp, \
                access_log("batch_get_v1_device",
                           lambda: f"{self._alog_tag} {n} keys") as r:
            from sglang.srt.mem_cache.device_page_meta import (
                get_device_page_buffer_meta,
            )
            seg_ptrs, seg_caps = get_device_page_buffer_meta(
                self.mem_pool_device, device_indices)
            sub, sks, sp, sc = self._flatten_device(keys, seg_ptrs, seg_caps)
            # After _flatten_device: it records the group count probes use.
            self._device_direct_used = True
            # Per sub-key expected byte length = sum of its per-layer segment caps.
            want = [sum(c) for c in sc]
            t0 = time.perf_counter()
            hits, lens = self._batch_get_sg(sks, sp, sc)
            dur = time.perf_counter() - t0
            # A sub-object is good only on a full-length hit; fold to per-page.
            flat_ok = [hits[i] == 1 and lens[i] >= want[i] for i in range(len(sks))]
            res = self._fold(flat_ok, n, sub)
            nbytes = sum(lens)
            r.result = f"hits={sum(res)}/{n} (device-direct)"
            short = sum(1 for i in range(len(sks))
                        if hits[i] == 1 and lens[i] < want[i])
            if short:
                r.result += f" short_read={short}"
            if _sp:
                _sp.hits = sum(res); _sp.bytes = nbytes
            self._metrics.on_get(pages=n, hit_pages=sum(res), nbytes=nbytes,
                                 seconds=dur)
            return res

    @_storage_io
    def batch_get_v1(self, keys, host_indices, extra_info=None) -> List[bool]:
        n = len(keys)
        with _tracing.span("batch_get_v1", n) as _sp, \
                access_log("batch_get_v1", lambda: f"{self._alog_tag} {n} keys") as r:
            meta = self._host_page_meta(self.mem_pool_host, host_indices, n)
            if _meta_has_no_layout(meta):
                # Load the one-byte anchors only on this actual read path.
                # EXISTS remains non-promoting. Each native GET destination is
                # distinct because batch workers may scatter concurrently.
                self._note_logical_anchor_once()
                sub = self._sub()
                sks = [sk for key in keys for sk in self._keys(key)]
                if not sks:
                    return []
                markers, base = self._marker_buffer(len(sks))
                t0 = time.perf_counter()
                flat = self._get_flat(
                    sks, range(base, base + len(sks)), [1] * len(sks))
                dur = time.perf_counter() - t0
                res = self._fold(flat, n, sub)
                r.result = f"anchor_marker hits={sum(res)}/{n}"
                if _sp:
                    _sp.hits = sum(res); _sp.bytes = len(sks)
                    _sp.attrs = {"dfkv.anchor_marker": True}
                self._metrics.on_get(
                    pages=n, hit_pages=sum(res), nbytes=len(sks), seconds=dur)
                return res
            # Device-direct objects are layer-major SG groups under their own
            # keys; they cannot be read into this host buffer, so nothing is
            # loaded and every page is a miss. Answering "present" without the
            # bytes would make a caller that reads the host buffer next use
            # whatever it held as KV. The bypass SGLang builds never call this
            # for device-direct KV (they discover with batch_exists and load
            # through the device entries), so the miss costs them nothing.
            if self._device_direct_active():
                self._note_device_host_read_once()
                r.result = f"device_direct miss {n}/{n} (host read loads nothing)"
                if _sp:
                    _sp.attrs = {"dfkv.device_direct_host_read": True}
                return [False] * n
            ptrs, sizes = meta
            sub, sks, sp, ss = self._flatten(keys, ptrs, sizes)
            t0 = time.perf_counter()
            res = self._fold(self._get_flat(sks, sp, ss), n, sub)
            dur = time.perf_counter() - t0
            r.result = f"hits={sum(res)}/{n}"
            if _sp:
                _sp.hits = sum(res); _sp.bytes = sum(ss)
            self._metrics.on_get(pages=n, hit_pages=sum(res), nbytes=sum(ss), seconds=dur)
            # Fleet op metrics now come from the C++ KVClient snapshot (above).
            return res

    def _trace_native_pages(self, keys, sks, per_page, components, chunks,
                            device):
        """Tag the exact native list just probed; never rebuild its identity."""
        pages = []
        at = 0
        width = self._sg_width() if device else None
        for _key in keys:
            descriptors = []
            for local, sk in enumerate(sks[at:at + per_page]):
                component_index = (local // chunks) % len(components)
                descriptors.append({
                    "key": sk,
                    "storage_kind": "sg_group" if device else "pool",
                    "component": components[component_index],
                    "component_index": component_index,
                    "sg_group": local % chunks if device else None,
                    "sg_width": width,
                })
            pages.append(descriptors)
            at += per_page
        if at != len(sks):
            raise ValueError("prefix trace has unaligned native keys")
        return pages

    def _record_prefix_trace(self, trace, mark, operation, keys, native_pages,
                             flat_results, probe_operation, refresh=None,
                             result=None):
        if trace is None:
            return
        native_results = []
        at = 0
        for descriptors in native_pages:
            end = at + len(descriptors)
            native_results.append(list(flat_results[at:end]))
            at = end
        if at != len(flat_results):
            trace.observation_failed()
            return
        trace.record_prefix(
            mark, operation=operation, probe_operation=probe_operation,
            pages={"logical_keys": list(keys), "native_pages": native_pages,
                   "native_results": native_results},
            refresh=refresh, result=result)

    @_storage_io
    def batch_exists(self, keys, extra_info=None) -> int:
        return self._kv_prefix(keys)

    def _kv_probe_keys(self, keys) -> List[bytes]:
        # Device-direct writes use explicit binary SG coordinates: every
        # known SG group of a page is probed, the same keys as the presence
        # anchor in batch_get_v1 and retention. The bare object key cannot
        # match a chunked store; a different negotiated width is a cold miss
        # rather than a corrupt read.
        return [sk for k in keys for sk in self._stored_keys("kv", k)]

    def _kv_prefix(self, keys, probed=None, t0=None, trace_mark=None) -> int:
        """The longest contiguous prefix of pages whose every sub-object
        exists. Probed here with a REFRESH (one round trip that also renews
        every hit), unless ``probed`` = (keys, results) of a probe the caller
        made: batch_exists_v2's, which does not renew; it renews afterwards."""
        total = len(keys)
        trace = self._replay_trace
        if trace is not None and trace_mark is None:
            trace_mark = trace.mark()
        if t0 is None:
            t0 = time.perf_counter()
        with _tracing.span("batch_exists", total) as _sp, \
                access_log("batch_exists", lambda: f"{self._alog_tag} {total} keys") as r:
            trace_device = self._device_direct_active() if trace is not None else False
            if probed is None:
                sks = self._kv_probe_keys(keys)
                flat_found = self._batch_exist_flat(sks)
            else:
                sks, flat_found = probed
            renewed = probed is None and self._has_retain
            per_page = len(sks) // total if total else 0
            page_ok = self._fold(flat_found, total, per_page)
            n = 0
            for ok in page_ok:
                if not ok:
                    break
                n += 1
            self._metrics.on_exists(
                probe_pages=total,
                present_pages=sum(page_ok),
                contiguous_pages=n,
                seconds=time.perf_counter() - t0,
            )
            r.result = f"prefix={n}/{total}"
            self._log_exist_probe(sks, n, total)
            if trace is not None:
                try:
                    components = self._kv_components()
                    chunks = per_page // len(components) if total else 1
                    native_pages = self._trace_native_pages(
                        keys, sks, per_page, components, chunks, trace_device)
                    self._record_prefix_trace(
                        trace, trace_mark, "batch_exists", keys, native_pages,
                        flat_found,
                        "retain_refresh" if renewed else "exist",
                        refresh={"mode": "refresh", "ttl_s": 0,
                                 # batch_exists_v2 renews the keys it found.
                                 "attempted": bool(sks) if probed is None
                                 else any(flat_found),
                                 "native_item_results":
                                     "not_available_at_connector_boundary"}
                        if self._has_retain else None,
                        result={"contiguous_prefix": n, "page_results": page_ok})
                except Exception:
                    trace.observation_failed()
            if _sp:
                _sp.hits = n
            return n

    # --- v2 pool-aware interface (multi-pool models: Mamba/SWA/DeepSeek-V4) ---
    def _pool_components(self, pool_name: str) -> tuple[str, ...]:
        """Return a registered, positively discovered physical pool layout."""
        layouts = getattr(self, "_pool_component_names", {})
        if pool_name not in layouts:
            raise RuntimeError(f"pool {pool_name!r} has no discovered layout")
        return tuple(layouts[pool_name])

    def _pool_is_replicated(self, pool_name: str) -> bool:
        layouts = getattr(self, "_pool_replicated", {})
        if pool_name not in layouts:
            raise RuntimeError(f"pool {pool_name!r} has no discovered layout")
        return bool(layouts[pool_name])

    def _pool_keys(
        self, pool_name: str | bytes, page_hash: str | bytes,
        device: bool = False,
    ) -> List[bytes]:
        if pool_name in ("kv", "__default__"):
            return self._keys(page_hash, device)
        components = self._pool_components(pool_name)
        mamba_meta = getattr(self, "_pp_share_mamba_meta", {}).get(pool_name)
        if mamba_meta is not None:
            segments = self._pp_share_segments()
            pool_id = self._pool_id(pool_name, len(components), device)
            num_hg = mamba_meta["num_hg"]
            hg_indices = mamba_meta["hg_indices"]
            frames = tuple(
                frame
                for layers in segments
                for hg in hg_indices
                for frame in _key_frames(
                    pool_id, tuple(components),
                    self._shard(False, layers, tp_override=(num_hg, hg)))
            )
            return _keys_from_frames(frames, page_hash)
        frames = self._key_frames(
            self._pool_id(pool_name, len(components), device),
            tuple(components), self._pool_is_replicated(pool_name))
        return _keys_from_frames(frames, page_hash)

    def _pool_sub(self, pool_name: str) -> int:
        if pool_name in ("kv", "__default__"):
            return self._sub()
        mamba_meta = getattr(self, "_pp_share_mamba_meta", {}).get(pool_name)
        if mamba_meta is not None:
            segments = self._pp_share_segments()
            return (
                len(self._pool_components(pool_name))
                * len(mamba_meta["hg_indices"])
                * (len(segments) if segments else 1)
            )
        segments = self._pp_share_segments()
        return len(self._pool_components(pool_name)) * (
            len(segments) if segments else 1)

    def _put_flat(self, sks, sp, ss, gated=None):
        """(stored per sub-key, objects recovered by the retry).

        The recovery count is returned with the result, not left on the
        instance, where a concurrent put would overwrite it.
        """
        stored, recovered = self._put_flat_impl(sks, sp, ss, gated)
        self._retain_after_write(sks, stored)
        return stored, recovered

    def _put_flat_impl(self, sks, sp, ss, gated=None):
        """batch_put with the phase-9 exist gate (sub-objects already in L3
        are reported stored without rewriting) and a single retry of failed
        keys. Under a cold-round write burst ~0.1% of puts fail transiently,
        and SGLang's backup bookkeeping does not consume per-page failures —
        an unretried miss becomes a phantom "backed" page that the hot round
        then fails to retrieve (R1 finding, 2026-07-17). The burst is
        momentary, so one delayed retry recovers almost all of them; keys
        still failing stay False (honest result, as before).

        ``gated`` (per sub-key) limits the gate to those sub-keys; the others
        are written without a probe. The node keeps the first copy of a key,
        so writing one already there only costs its transfer."""
        recovered = 0
        if not sks:
            return [], 0
        heal = self._take_length_heal(sks, ss)
        if self._backup_exist_gate:
            probe = [i for i in range(len(sks)) if gated is None or gated[i]]
            present = [False] * len(sks)
            for i, p in zip(probe, self._batch_exist_flat([sks[i] for i in probe])):
                present[i] = p
            for i in heal:
                present[i] = False
            todo = [i for i, p in enumerate(present) if not p]
            if not todo:
                return [True] * len(sks), 0
        else:
            present = [False] * len(sks)
            todo = list(range(len(sks)))
        for attempt in (0, 1):
            if not todo:
                break
            if attempt:
                time.sleep(0.01)  # let the write burst drain first
            karr, klens, parr, sarr, out, key_owners = _arrays(
                [sks[i] for i in todo], [sp[i] for i in todo],
                [ss[i] for i in todo])
            self._lib.dfkv_batch_put(
                self._h, karr, klens, parr, sarr, len(todo), out)
            del key_owners
            failed = []
            for m, i in enumerate(todo):
                present[i] = out[m] == 1
                if not present[i]:
                    failed.append(i)
                elif attempt:
                    recovered += 1
            todo = failed
        return present, recovered

    def _v2_io(self, transfers, putting):
        """One host-buffer v2 transfer: (per-pool page results, _V2Io).

        The I/O volume is returned, never left on the instance: SGLang runs
        backup (set) and prefetch (get) on different threads, and a set that
        read the instance after a concurrent get had finished took the get's
        bytes, seconds and pool names for its own.
        """
        results = {}
        segments = []
        sks, sp, ss = [], [], []
        marker_buffers = []  # keep per-pool GET destinations alive through native I/O
        mamba_scatters = []  # (page_start, page_end, [(dst_view, bounce_view), ...])
        chunked_mamba_io_nbytes = 0
        chunked_mamba_io_seconds = 0.0
        chunked_mamba_recovered = 0
        chunked_mamba_pools = []
        with contextlib.ExitStack() as bounce_stack:
            for tr in transfers:
                name = str(tr.name)
                keys = tr.keys or []
                if self._tp_sharded_mla and _is_device_transfer(tr):
                    raise RuntimeError("non-replicated MLA requires host transfers")
                # Only rank 0 writes physically replicated pools. A follower must
                # still write rank-sharded state: MHA K/V shards and recurrent
                # temporal/conv components hold different bytes on every rank.
                # Skipping those writes loses 15/16 of a TP16 Kimi-K3 recurrent
                # state and can silently change generated output after an L3 hit.
                # Replication is inferred from the registered host layout, not a
                # model-name allowlist, and _pool_keys carries the matching
                # component/rank coordinates. Thus the write gate and collision
                if putting and not self._rank_writes_pool(name):
                    results[name] = [True] * len(keys)
                    continue
                pool = self.registered_pools[name]
                logical = getattr(self, "_pool_logical", {}).get(name, False)
                mamba_meta = getattr(self, "_pp_share_mamba_meta", {}).get(name)
                if mamba_meta is not None and mamba_meta["groups_per_rank"] > 1:
                    # Head-split Mamba path (e.g. PP8·TP2 48h -> canonical H_g=24).
                    # Invoke SGLang's get_page_buffer_meta first so all native
                    # safety guards (slot_state_device_tensors, layout, page_size,
                    # bounds) remain enforced identically to the zero-copy path.
                    meta = pool.get_page_buffer_meta(tr.host_indices)
                    if _meta_has_no_layout(meta):
                        raise RuntimeError(
                            f"pp_share_boundaries: head-split mamba pool {name!r} "
                            "returned no physical layout"
                        )
                    sub = self._pool_sub(name)
                    slices = mamba_meta["slices"]
                    hg = mamba_meta["hg"]
                    groups_per_rank = mamba_meta["groups_per_rank"]
                    head_dim = mamba_meta["head_dim"]
                    conv_k = mamba_meta["conv_k"]
                    t_buf = pool.temporal_buffer
                    c_buf = pool.conv_buffer[0]
                    t_item = int(t_buf.element_size())
                    c_item = int(c_buf.element_size())
                    slots = (
                        tr.host_indices.tolist()
                        if hasattr(tr.host_indices, "tolist")
                        else list(tr.host_indices)
                    )
                    if len(slots) != len(keys):
                        raise RuntimeError(
                            f"pp_share_boundaries: mamba pool {name!r} slot count "
                            f"{len(slots)} != key count {len(keys)}")
                    if not keys:
                        results[name] = []
                        continue
                    per_key_bytes = 0
                    for _first, count in slices:
                        t_sz = count * hg * head_dim * head_dim * t_item
                        c_sz = count * conv_k * 3 * hg * head_dim * c_item
                        per_key_bytes += (
                            ((t_sz + 63) & ~63) + ((c_sz + 63) & ~63)
                        ) * groups_per_rank
                    bounce_pool = self._mamba_bounce_pools[name]
                    max_chunk = max(1, bounce_pool.slot_bytes // max(1, per_key_bytes))

                    def _pack_mamba_chunk(chunk_keys, chunk_slots, slab):
                        c_sks, c_sp, c_ss, c_scatters = [], [], [], []
                        slab_base = int(slab.data_ptr())
                        off = 0
                        for ci, k in enumerate(chunk_keys):
                            slot = int(chunk_slots[ci])
                            page_keys = self._pool_keys(name, k)
                            page_start = len(c_sks)
                            page_copies = []
                            ki = 0
                            for first, count in slices:
                                t_seg = t_buf[slot, first:first + count]
                                c_seg = c_buf[slot, first:first + count].view(
                                    count, 1, conv_k, 3, groups_per_rank, hg * head_dim)
                                t_sz = count * hg * head_dim * head_dim * t_item
                                c_sz = count * conv_k * 3 * hg * head_dim * c_item
                                for g in range(groups_per_rank):
                                    t_src = t_seg[:, :, g * hg:(g + 1) * hg, :, :]
                                    t_dst = slab[off:off + t_sz].view(t_buf.dtype).reshape(t_src.shape)
                                    if putting:
                                        t_dst.copy_(t_src)
                                    else:
                                        page_copies.append((t_src, t_dst))
                                    c_sks.append(page_keys[ki])
                                    c_sp.append(slab_base + off)
                                    c_ss.append(t_sz)
                                    off = (off + t_sz + 63) & ~63
                                    ki += 1

                                    c_src = c_seg[:, :, :, :, g, :]
                                    c_dst = slab[off:off + c_sz].view(c_buf.dtype).reshape(c_src.shape)
                                    if putting:
                                        c_dst.copy_(c_src)
                                    else:
                                        page_copies.append((c_src, c_dst))
                                    c_sks.append(page_keys[ki])
                                    c_sp.append(slab_base + off)
                                    c_ss.append(c_sz)
                                    off = (off + c_sz + 63) & ~63
                                    ki += 1
                            if not putting:
                                c_scatters.append((page_start, len(c_sks), page_copies))
                        return c_sks, c_sp, c_ss, c_scatters

                    def _lease_slab(stack):
                        """A slab, or None: this pool's pages then fail
                        instead of blocking the I/O thread behind a stuck
                        holder."""
                        try:
                            return stack.enter_context(bounce_pool.lease(
                                min(len(keys), max_chunk) * per_key_bytes,
                                timeout=_MAMBA_BOUNCE_LEASE_TIMEOUT_S))
                        except TimeoutError:
                            _log.warning(
                                "dfkv: no Mamba bounce slab for pool %r within "
                                "%.0fs; %d page(s) fail this %s", name,
                                _MAMBA_BOUNCE_LEASE_TIMEOUT_S, len(keys),
                                "PUT" if putting else "GET")
                            results[name] = [False] * len(keys)
                            return None

                    if len(keys) <= max_chunk:
                        # Fast path: fits in 1 fixed slab alongside KV & Indexer.
                        slab = _lease_slab(bounce_stack)
                        if slab is None:
                            continue
                        start = len(sks)
                        c_sks, c_sp, c_ss, c_scatters = _pack_mamba_chunk(keys, slots, slab)
                        sks.extend(c_sks); sp.extend(c_sp); ss.extend(c_ss)
                        for p_start, p_end, p_copies in c_scatters:
                            mamba_scatters.append((start + p_start, start + p_end, p_copies))
                        segments.append((name, len(keys), sub, start, len(sks)))
                    else:
                        # Bounded chunked waves: reuse a single fixed slab across
                        # sub-batches so pinned memory NEVER grows past the cap.
                        pool_res = []
                        with contextlib.ExitStack() as chunk_stack:
                            slab = _lease_slab(chunk_stack)
                            if slab is None:
                                continue
                            for idx0 in range(0, len(keys), max_chunk):
                                ck = keys[idx0:idx0 + max_chunk]
                                cs = slots[idx0:idx0 + max_chunk]
                                c_sks, c_sp, c_ss, c_scatters = _pack_mamba_chunk(ck, cs, slab)
                                ct0 = time.perf_counter()
                                if putting:
                                    c_flat, c_rec = self._put_flat(
                                        c_sks, c_sp, c_ss, [False] * len(c_sks))
                                    chunked_mamba_recovered += c_rec
                                else:
                                    c_flat = self._get_flat(c_sks, c_sp, c_ss)
                                    for p_start, p_end, p_copies in c_scatters:
                                        if all(c_flat[p_start:p_end]):
                                            for dst_view, bounce_view in p_copies:
                                                dst_view.copy_(bounce_view)
                                chunked_mamba_io_seconds += time.perf_counter() - ct0
                                chunked_mamba_io_nbytes += sum(c_ss)
                                pool_res.extend(self._fold(c_flat, len(ck), sub))
                        results[name] = pool_res
                        chunked_mamba_pools.append(name)
                    continue
                if not logical:
                    meta = self._host_page_meta(pool, tr.host_indices, len(keys))
                    if _meta_has_no_layout(meta):
                        # Late no-layout declaration: the pool registered with a
                        # physical-looking probe but now reports "no host buffer".
                        # Same contract as registration time — flip to marker-only.
                        if not hasattr(self, "_pool_logical"):
                            self._pool_logical = {}
                        self._pool_logical[name] = logical = True
                        self._note_logical_anchor_once()
                if logical:
                    sub = self._pool_sub(name)
                    start = len(sks)
                    # GET destinations are indexed by the position in this call
                    # (distinct across all its marker pools).
                    markers, marker_ptr = self._marker_buffer(
                        1 if putting else start + len(keys) * sub, put=putting)
                    marker_buffers.append(markers)
                    for k in keys:
                        for sk in self._pool_keys(name, k):
                            sp.append(marker_ptr if putting else marker_ptr + len(sks))
                            sks.append(sk); ss.append(1)
                    segments.append((name, len(keys), sub, start, len(sks)))
                    continue
                ptrs, sizes = meta
                sub = self._pool_sub(name)
                start = len(sks)
                page_keys, page_ptrs, page_sizes = self._page_objects(
                    "kv" if name in ("kv", "__default__") else name, keys, ptrs,
                    sizes, lambda k, name=name: self._pool_keys(name, k), sub)
                sks.extend(page_keys); sp.extend(page_ptrs); ss.extend(page_sizes)
                segments.append((name, len(keys), sub, start, len(sks)))
            t0 = time.perf_counter()
            recovered = 0
            if sks and putting:
                # Only the KV goes through the existence gate: a side pool's
                # objects (Mamba state, DSA indexer) are a fraction of a page's
                # bytes, and their probe is a round trip -- and a retention
                # renewal journaled by every node -- ahead of every backup.
                gated = [False] * len(sks)
                for name, _nkeys, _sub, start, end in segments:
                    if name in ("kv", "__default__"):
                        gated[start:end] = [True] * (end - start)
                flat, recovered = self._put_flat(sks, sp, ss, gated)
            elif sks:
                flat = self._get_flat(sks, sp, ss)
                for page_start, page_end, page_copies in mamba_scatters:
                    if all(flat[page_start:page_end]):
                        for dst_view, bounce_view in page_copies:
                            dst_view.copy_(bounce_view)
            else:
                flat = []
            # The actual I/O cost/volume for the v2 metrics. ss covers only pools
            # that did I/O (MLA backup_skip pools were `continue`d before
            # appending), so bytes are 0 on a pure skip.
            io = _V2Io(
                nbytes=sum(ss) + chunked_mamba_io_nbytes,
                seconds=(time.perf_counter() - t0) + chunked_mamba_io_seconds,
                pools=tuple(seg[0] for seg in segments) + tuple(chunked_mamba_pools),
                recovered=recovered + chunked_mamba_recovered,
            )
            for name, nkeys, sub, start, end in segments:
                results[name] = self._fold(flat[start:end], nkeys, sub)
            return results, io

    @_storage_io
    @_with_retain_scope
    def batch_set_v2(self, transfers, extra_info=None) -> dict:
        nkeys = sum(len(tr.keys or []) for tr in (transfers or []))
        with _tracing.span("batch_set_v2", nkeys) as _sp, \
                access_log("batch_set_v2",
                           lambda: f"{self._alog_tag} {_fmt_pools(transfers)}") as r:
            res, io = self._v2_io(transfers, putting=True)
            r.result = _fmt_pool_results(res)
            if io.recovered:
                r.result += f" retry_ok={io.recovered}"
            if _sp:
                _sp.hits = sum(sum(rs) for rs in res.values())
            # Pool-granular metrics: report exactly the pools that performed I/O
            # (io.pools). The MLA rank!=0 replicated latent stays a no-op skip
            # ([True] markers, excluded), but rank-sharded sidecars such as
            # Kimi-K3's mamba/KDA state do real writes on follower ranks — a
            # whole-call tp_rank gate here would hide that write bandwidth
            # entirely from the v2 set metrics.
            io_pages = sum(len(res[name]) for name in io.pools)
            if io_pages:
                self._metrics.on_set_v2(
                    pages=io_pages,
                    ok_pages=sum(sum(res[name]) for name in io.pools),
                    nbytes=io.nbytes, seconds=io.seconds)
            return res

    @_storage_io
    def batch_get_v2(self, transfers, extra_info=None) -> dict:
        nkeys = sum(len(tr.keys or []) for tr in (transfers or []))
        with _tracing.span("batch_get_v2", nkeys) as _sp, \
                access_log("batch_get_v2",
                           lambda: f"{self._alog_tag} {_fmt_pools(transfers)}") as r:
            res, io = self._v2_io(transfers, putting=False)
            r.result = _fmt_pool_results(res)
            if _sp:
                _sp.hits = sum(sum(rs) for rs in res.values())
            if nkeys:
                self._metrics.on_get_v2(
                    pages=sum(len(rs) for rs in res.values()),
                    hit_pages=sum(sum(rs) for rs in res.values()),
                    nbytes=io.nbytes, seconds=io.seconds)
            return res

    # --- DSA L2-bypass: main KV device-direct + sidecar host, one logical op ----
    def _kv_device_set(self, keys, device_indices):
        """Core of batch_set_v1_device (device-direct SG put) without the tracing /
        access-log wrapper, so batch_set_v2_device can reuse it for the anchor KV.
        Returns (per_page_bools, _V2Io). MLA backup_skip on non-zero TP
        rank (replicated latent) short-circuits to all-True, no I/O."""
        n = len(keys)
        if not self._rank_writes_kv():
            return [True] * n, _V2Io(0, 0.0, (), 0)
        from sglang.srt.mem_cache.device_page_meta import (
            get_device_page_buffer_meta,
        )
        seg_ptrs, seg_sizes = get_device_page_buffer_meta(
            self.mem_pool_device, device_indices)
        sub, sks, sp, ss = self._flatten_device(keys, seg_ptrs, seg_sizes)
        # After _flatten_device: it records the group count probes use.
        self._device_direct_used = True
        nbytes = sum(sum(s) for s in ss)
        t0 = time.perf_counter()
        flat, recovered = self._put_sg_flat(sks, sp, ss)
        dur = time.perf_counter() - t0
        self._log_write_keys(sks, flat, len(sks))
        return self._fold(flat, n, sub), _V2Io(nbytes, dur, ("kv",), recovered)

    def _log_write_keys(self, sks, flat, nmain):
        """Log deterministic digests for the first and last written keys."""
        if not sks:
            return
        now = time.monotonic()
        if now - getattr(self, "_write_keys_logged", 0.0) < 30.0:
            return
        self._write_keys_logged = now
        ok = sum(1 for i in range(nmain) if flat[i])
        _log.warning(
            "dfkv write keys: ok=%d/%d first_key=%s last_key=%s",
            ok, nmain, _key_label(sks[0]), _key_label(sks[nmain - 1]))

    def _kv_device_get(self, keys, device_indices):
        """Core of batch_get_v1_device (device-direct SG get) without the tracing /
        access-log wrapper, so batch_get_v2_device can reuse it for the anchor KV.
        Returns (per_page_bools, _V2Io), like the write twin. A page is a hit
        only on a full-length read of every sub-object (a short read is a
        corrupt page)."""
        n = len(keys)
        from sglang.srt.mem_cache.device_page_meta import (
            get_device_page_buffer_meta,
        )
        seg_ptrs, seg_caps = get_device_page_buffer_meta(
            self.mem_pool_device, device_indices)
        sub, sks, sp, sc = self._flatten_device(keys, seg_ptrs, seg_caps)
        # After _flatten_device: it records the group count probes use.
        self._device_direct_used = True
        want = [sum(c) for c in sc]
        t0 = time.perf_counter()
        hits, lens = self._batch_get_sg(sks, sp, sc)
        dur = time.perf_counter() - t0
        flat_ok = [hits[i] == 1 and lens[i] >= want[i] for i in range(len(sks))]
        if not all(flat_ok):
            self._log_read_reject(sks, hits, lens, want, flat_ok, len(sks))
        return self._fold(flat_ok, n, sub), _V2Io(sum(lens), dur, ("kv",), 0)

    def _log_exist_probe(self, sks, n, total):
        """Log deterministic digests for the first and last existence probes."""
        if not sks:
            return
        now = time.monotonic()
        if now - getattr(self, "_exist_probe_logged", 0.0) < 30.0:
            return
        self._exist_probe_logged = now
        _log.warning(
            "dfkv exist probe: prefix=%d/%d first_key=%s last_key=%s",
            n, total, _key_label(sks[0]), _key_label(sks[-1]))

    def _log_read_reject(self, sks, hits, lens, want, flat_ok, nmain):
        """Log why a device read rejected sub-objects, at most once per 30s."""
        now = time.monotonic()
        if now - getattr(self, "_read_reject_logged", 0.0) < 30.0:
            return
        self._read_reject_logged = now
        # On an all-page miss, capture the native client snapshot immediately.
        # Server cache counters cannot distinguish "objects absent" from
        # "requests never reached the server"; served-op, I/O-error and peer
        # health evidence exists only in this per-client snapshot and is not
        # recoverable from the server's Prometheus metrics after the fact.
        if all(h != 1 for h in hits[:nmain]):
            try:
                snap = _read_snapshot(self._lib, self._h)
                keep = [
                    line for line in snap.splitlines()
                    if not line.startswith("#")
                    and any(
                        token in line
                        for token in (
                            "ops_served", "io_error", "unhealthy", "peer_",
                            "ring_", "mds_", "busy_suppressed",
                        )
                    )
                ]
                _log.warning(
                    "dfkv client snapshot @full-miss:\n%s",
                    "\n".join(keep[:12]) or "(empty)",
                )
            except Exception as exc:
                _log.warning(
                    "dfkv client snapshot @full-miss failed: %r", exc)
        miss = sum(1 for i in range(nmain) if hits[i] != 1)
        short = sum(
            1 for i in range(nmain)
            if hits[i] == 1 and lens[i] < want[i]
        )
        first = next(i for i in range(nmain) if not flat_ok[i])
        _log.warning(
            "dfkv device read rejected %d/%d sub-objects "
            "(%d MISS, %d SHORT); first offender: "
            "key=%s hit=%s got=%d want=%d",
            nmain - sum(flat_ok), nmain, miss, short,
            _key_label(sks[first]), hits[first], lens[first], want[first],
        )

    # --- task 4: DSA indexer sidecar device-direct (no host staging) -----------
    def _sidecar_device_set(self, name, keys, device_indices):
        """Device-direct SG put of the DSA indexer sidecar ``name`` using its
        own binary pool/SG identity. The
        indexer is layer-first & PAGE-indexed; get_device_sidecar_page_buffer_meta
        yields its per-layer page-row segments from the registered sidecar device
        pool. Returns (per_page_bools, _V2Io); no I/O on a replica follower."""
        n = len(keys)
        if not self._rank_writes_kv():
            return [True] * n, _V2Io(0, 0.0, (), 0)
        from sglang.srt.mem_cache.device_page_meta import (
            get_device_sidecar_page_buffer_meta,
        )
        pool = self._sidecar_device_pools[str(name)]
        seg_ptrs, seg_sizes = get_device_sidecar_page_buffer_meta(pool, device_indices)
        stride, sks, sp, ss = self._flatten_device(
            keys, seg_ptrs, seg_sizes,
            keys_fn=lambda h: self._pool_keys(name, h, True), sub=self._pool_sub(name),
            pool=str(name))
        nbytes = sum(sum(s) for s in ss)
        t0 = time.perf_counter()
        flat, recovered = self._put_sg_flat(sks, sp, ss)
        dur = time.perf_counter() - t0
        return self._fold(flat, n, stride), _V2Io(
            nbytes, dur, (str(name),), recovered)

    def _sidecar_device_get(self, name, keys, device_indices):
        """Device-direct SG get of the DSA indexer sidecar `name`: RDMA its stored
        blob straight INTO its GPU index buffer (no host staging, no H2D). Read twin
        of _sidecar_device_set. A page is a hit only on a full-length read of every
        sub-key. Returns (per_page_bools, _V2Io), like the write twin."""
        n = len(keys)
        from sglang.srt.mem_cache.device_page_meta import (
            get_device_sidecar_page_buffer_meta,
        )
        pool = self._sidecar_device_pools[str(name)]
        seg_ptrs, seg_caps = get_device_sidecar_page_buffer_meta(pool, device_indices)
        stride, sks, sp, sc = self._flatten_device(
            keys, seg_ptrs, seg_caps,
            keys_fn=lambda h: self._pool_keys(name, h, True), sub=self._pool_sub(name),
            pool=str(name))
        want = [sum(c) for c in sc]
        t0 = time.perf_counter()
        hits, lens = self._batch_get_sg(sks, sp, sc)
        dur = time.perf_counter() - t0
        flat_ok = [hits[i] == 1 and lens[i] >= want[i] for i in range(len(sks))]
        return self._fold(flat_ok, n, stride), _V2Io(
            sum(lens), dur, (str(name),), 0)

    # --- task 6: EAGLE draft KV device-direct (best-effort L3) ------------------
    def _draft_keys(
        self, page_hash: str | bytes, sub: int,
    ) -> List[bytes]:
        replicated = sub == 1
        components = ("all",) if replicated else ("k", "v")
        frames = self._key_frames(
            self._pool_id("draft", len(components), True),
            components, replicated)
        return _keys_from_frames(frames, page_hash)

    @_device_io
    @_with_retain_scope
    def batch_set_v1_device_draft(self, keys, device_indices, extra_info=None) -> List[bool]:
        """Best-effort device-direct SG put of the EAGLE draft KV pages (task 6):
        RDMA straight from the draft GPU pool's slots (the same slots the target
        rode) to L3 under the `.draft` namespace. sub (1 for MLA / 2 for MHA) is
        derived from the draft pool meta, independent of the target model. An MLA
        draft's latent is TP-replicated, so only tp_rank 0 writes (backup_skip),
        exactly like the target MLA path."""
        n = len(keys)
        with access_log("batch_set_v1_device_draft",
                        lambda: f"{self._alog_tag} {n} keys") as r:
            from sglang.srt.mem_cache.device_page_meta import (
                get_device_page_buffer_meta,
            )
            seg_ptrs, seg_sizes = get_device_page_buffer_meta(
                self.mem_pool_device_draft, device_indices)
            sub = len(seg_ptrs) // n if n else 1
            if sub == 1 and not self._mla_replica_writer:
                r.result = "backup_skip"
                return [True] * n
            stride, sks, sp, ss = self._flatten_device(
                keys, seg_ptrs, seg_sizes,
                keys_fn=lambda h: self._draft_keys(h, sub), sub=sub, pool=None)
            self._draft_layout = (sub, stride // sub)
            flat, recovered = self._put_sg_flat(sks, sp, ss)
            res = self._fold(flat, n, stride)
            r.result = f"ok {sum(res)}/{n} (draft device-direct)"
            if recovered:
                r.result += f" retry_ok={recovered}"
            # DSA-draft: also store the draft indexer sidecar device-direct so the
            # loaded draft page is coherent (latent + indexer). None => dense draft.
            side = self._draft_sidecar_device_set_impl(keys, device_indices)
            if side is not None:
                res = [res[i] and side[i] for i in range(n)]
                r.result += f" +indexer {sum(side)}/{n}"
            return res

    @_device_io
    def batch_get_v1_device_draft(self, keys, device_indices, extra_info=None) -> List[bool]:
        """Best-effort device-direct SG get of the EAGLE draft KV pages (task 6):
        RDMA straight INTO the draft GPU pool's slots. Read twin of
        batch_set_v1_device_draft. Every rank reads its own copy (no rank skip on
        read), even for a TP-replicated MLA draft."""
        n = len(keys)
        with access_log("batch_get_v1_device_draft",
                        lambda: f"{self._alog_tag} {n} keys") as r:
            from sglang.srt.mem_cache.device_page_meta import (
                get_device_page_buffer_meta,
            )
            seg_ptrs, seg_caps = get_device_page_buffer_meta(
                self.mem_pool_device_draft, device_indices)
            sub = len(seg_ptrs) // n if n else 1
            stride, sks, sp, sc = self._flatten_device(
                keys, seg_ptrs, seg_caps,
                keys_fn=lambda h: self._draft_keys(h, sub), sub=sub, pool=None)
            self._draft_layout = (sub, stride // sub)
            want = [sum(c) for c in sc]
            hits, lens = self._batch_get_sg(sks, sp, sc)
            flat_ok = [hits[i] == 1 and lens[i] >= want[i] for i in range(len(sks))]
            res = self._fold(flat_ok, n, stride)
            r.result = f"hits={sum(res)}/{n} (draft device-direct)"
            # DSA-draft: a page is a coherent draft hit only if its indexer sidecar
            # also read back in full. None => dense draft (no sidecar).
            side = self._draft_sidecar_device_get_impl(keys, device_indices)
            if side is not None:
                res = [res[i] and side[i] for i in range(n)]
                r.result += f" +indexer {sum(side)}/{n}"
            return res

    @_device_io
    @_with_retain_scope
    def batch_set_v2_device(
        self, kv_keys, kv_device_indices, sidecar_transfers, extra_info=None
    ) -> dict:
        """DSA L2-bypass backup (GLM-5.2): the anchor "kv" pool (the big MLA latent)
        RDMAs straight from its GPU slots to L3 via the device-direct SG put. Task 4:
        a DEVICE sidecar transfer (device_indices set, host_indices None) RDMAs the
        DSA indexer straight from its GPU index buffer too (no host staging); a host
        sidecar transfer still rides the stock host v2 path. One logical op so the
        split value is written atomically-per-page.

        VALUE LAYOUT: the main KV uses the canonical ``pool=kv`` object keys
        shared by batch_set_v1_device and batch_exists_v2. The indexer uses
        ``pool=indexer`` keys. Each physical component has its own coordinate,
        and every key is scoped by the binary model namespace passed at open.

        METRICS: the anchor device SG put reports on_set (a v1-device physical
        transfer, identical attribution to stock DSA whose anchor rides batch_set_v1),
        and the sidecar reports on_set_v2 — preserving the stock DSA metric split."""
        n = len(kv_keys)
        sidecar_transfers = sidecar_transfers or []
        with _tracing.span("batch_set_v2_device", n) as _sp, \
                access_log("batch_set_v2_device",
                           lambda: f"{self._alog_tag} kv={n} "
                                   f"{_fmt_pools(sidecar_transfers)}") as r:
            kv_res, kv_io = self._kv_device_set(kv_keys, kv_device_indices)
            results = {"kv": kv_res}
            recovered = kv_io.recovered
            # Main-KV device write reports on_set (v1-device), matching stock DSA's
            # anchor attribution; no metric when it did no I/O (replica follower).
            if n and kv_io.pools:
                self._metrics.on_set(pages=n, ok_pages=sum(kv_res),
                                     nbytes=kv_io.nbytes, seconds=kv_io.seconds)
            # Sidecar. Task 4: a DEVICE sidecar transfer (device_indices set,
            # host_indices None) RDMAs straight from its GPU index buffer; a host
            # sidecar transfer keeps the stock host v2 path. In bypass every sidecar
            # is device now, but keep the host branch for generality/safety.
            dev_side = [tr for tr in sidecar_transfers if _is_device_transfer(tr)]
            host_side = [tr for tr in sidecar_transfers if not _is_device_transfer(tr)]
            side_pages = side_ok = side_bytes = 0
            side_secs = 0.0
            # Sidecar metrics count exactly the pools that did I/O: a
            # replicated sidecar is skipped on a follower, but a rank-sharded
            # host sidecar is written by every rank and must be counted there.
            side_ios = []
            for tr in dev_side:
                name = str(tr.name)
                res, io = self._sidecar_device_set(name, tr.keys, tr.device_indices)
                results[name] = res
                side_ios.append(({name: res}, io))
            if host_side:
                side, io = self._v2_io(host_side, putting=True)
                results.update(side)
                side_ios.append((side, io))
            for side, io in side_ios:
                side_pages += sum(len(side[name]) for name in io.pools)
                side_ok += sum(sum(side[name]) for name in io.pools)
                side_bytes += io.nbytes; side_secs += io.seconds
                recovered += io.recovered
            if side_pages:
                self._metrics.on_set_v2(
                    pages=side_pages, ok_pages=side_ok,
                    nbytes=side_bytes, seconds=side_secs)
            r.result = f"kv {sum(kv_res)}/{n} (device-direct); " + _fmt_pool_results(
                {k: v for k, v in results.items() if k != "kv"})
            if recovered:
                r.result += f" retry_ok={recovered}"
            if _sp:
                _sp.hits = sum(sum(rs) for rs in results.values())
                _sp.bytes = kv_io.nbytes + side_bytes
            return results

    @_device_io
    def batch_get_v2_device(
        self, kv_keys, kv_device_indices, sidecar_transfers, extra_info=None
    ) -> dict:
        """DSA L2-bypass on-demand read (GLM-5.2): the read twin of
        batch_set_v2_device. The anchor "kv" pool RDMAs straight INTO its GPU slots
        via the device-direct SG get; a DEVICE sidecar transfer (task 4) RDMAs the
        indexer straight INTO its GPU index buffer too (no host staging / H2D),
        while a host sidecar transfer keeps the stock host v2 path.

        The kv keys/indices and sidecar keys mirror batch_set_v2_device exactly, so a
        page written there reads back byte-identical for BOTH components. Anchor read
        reports on_get (v1-device), sidecar on_get_v2 — the stock DSA read split."""
        n = len(kv_keys)
        sidecar_transfers = sidecar_transfers or []
        with _tracing.span("batch_get_v2_device", n) as _sp, \
                access_log("batch_get_v2_device",
                           lambda: f"{self._alog_tag} kv={n} "
                                   f"{_fmt_pools(sidecar_transfers)}") as r:
            kv_res, kv_io = self._kv_device_get(kv_keys, kv_device_indices)
            results = {"kv": kv_res}
            if n:
                self._metrics.on_get(pages=n, hit_pages=sum(kv_res),
                                     nbytes=kv_io.nbytes, seconds=kv_io.seconds)
            dev_side = [tr for tr in sidecar_transfers if _is_device_transfer(tr)]
            host_side = [tr for tr in sidecar_transfers if not _is_device_transfer(tr)]
            side_pages = side_hit = side_bytes = 0
            side_secs = 0.0
            for tr in dev_side:
                name = str(tr.name)
                res, io = self._sidecar_device_get(name, tr.keys, tr.device_indices)
                results[name] = res
                side_pages += len(res); side_hit += sum(res)
                side_bytes += io.nbytes; side_secs += io.seconds
            if host_side:
                side, io = self._v2_io(host_side, putting=False)
                results.update(side)
                side_pages += sum(len(rs) for rs in side.values())
                side_hit += sum(sum(rs) for rs in side.values())
                side_bytes += io.nbytes; side_secs += io.seconds
            if side_pages:
                self._metrics.on_get_v2(
                    pages=side_pages, hit_pages=side_hit,
                    nbytes=side_bytes, seconds=side_secs)
            r.result = f"kv {sum(kv_res)}/{n} (device-direct); " + _fmt_pool_results(
                {k: v for k, v in results.items() if k != "kv"})
            if _sp:
                _sp.hits = sum(sum(rs) for rs in results.values())
                _sp.bytes = kv_io.nbytes + side_bytes
            return results

    @_storage_io
    def batch_exists_v2(self, keys, pool_transfers=None, extra_info=None):
        total = len(keys)
        trace = self._replay_trace
        trace_mark = trace.mark() if trace is not None else None
        with access_log("batch_exists_v2",
                        lambda: f"{self._alog_tag} {total} keys, "
                                f"{_fmt_pools(pool_transfers)}") as r:
            from sglang.srt.mem_cache.hicache_storage import PoolTransferResult, PoolHitPolicy
            # One probe for the KV keys and every side pool's keys of every
            # queried page: one round trip per node, lookups only (a batched
            # kExistBatch per node; key by key on a node older than 2.46).
            # The side pools are asked about every page, since the KV prefix
            # that bounds them is not known yet; only the pages within it are
            # used.
            t0 = time.perf_counter()
            kv_sks = self._kv_probe_keys(keys)
            sks = list(kv_sks)
            probes = []
            for tr in pool_transfers or []:
                name = str(tr.name)
                sub = self._pool_sub(name)
                # Device-direct sidecars store explicit scatter-group keys; probe
                # and renew every SG group the sidecar occupies, matching
                # _kv_probe_keys for primary KV. A host sidecar stores bare keys.
                dev_side = name in getattr(self, "_sidecar_device_pools", {})
                chunks = (getattr(self, "_sg_chunks", {}).get(name, 1)
                          if dev_side else 1)
                per_page = sub * chunks
                start = len(sks)
                if dev_side:
                    for k in keys:
                        sks.extend(self._stored_keys(name, k))
                else:
                    sks.extend(sk for k in keys
                               for sk in self._pool_keys(name, k, False))
                probes.append((tr, name, sub, chunks, per_page, dev_side, start))
            found = self._batch_exist_flat(sks, renew=False) if sks else []
            kv_pages = self._kv_prefix(
                keys, (kv_sks, found[:len(kv_sks)]), t0, trace_mark)
            hit = {"kv": kv_pages} if kv_pages else {}
            # Prefix lengths every pool can serve. An ALL_PAGES pool serves a
            # prefix when all its pages are present; a TRAILING_PAGES pool
            # (SWA window, Mamba state) when the window ending at the prefix
            # is. Each pool's own boundary taken separately and their minimum
            # is not enough: the minimum can be a length at which a trailing
            # window is incomplete, so the load of that length would miss.
            restorable = set(range(1, kv_pages + 1))
            judged = []
            trace_boundaries = {} if trace is not None else None
            for tr, name, sub, _chunks, per_page, _dev_side, start in probes:
                # Pools after the one that leaves no usable prefix get no
                # verdict, as in SGLang's reference.
                if not restorable:
                    break
                end = start + kv_pages * per_page
                judged.append((start, end))
                present = self._fold(found[start:end], kv_pages, per_page)
                if tr.hit_policy == PoolHitPolicy.TRAILING_PAGES:
                    # Only the *last* `trailing` pages of a candidate prefix need
                    # this pool, as in SGLang's reference batch_exists_v2.
                    trailing = max(1, len(tr.keys) if tr.keys else 1)
                    serves = {
                        prefix_len for prefix_len in range(1, kv_pages + 1)
                        if all(present[i] for i in
                               range(max(0, prefix_len - trailing), prefix_len))
                    }
                    boundary = max(serves, default=0)
                else:  # ALL_PAGES
                    boundary = 0
                    for ok in present:
                        if not ok:
                            break
                        boundary += 1
                    serves = set(range(1, boundary + 1))
                if boundary:
                    hit[name] = boundary
                if trace is not None:
                    trace_boundaries[start] = boundary
                restorable &= serves
            # Renew what the answer rests on, in one batched REFRESH: the KV
            # of every queried page, as batch_exists does, and each judged
            # pool over the KV prefix; not the pools without a verdict. Only
            # the keys found: a REFRESH of an absent one does nothing.
            if self._has_retain:
                spans = [(0, len(kv_sks))] + judged
                renew = [sks[i] for start, end in spans
                         for i in range(start, end) if found[i]]
                if renew:
                    self._renew_async(renew)
            final = max(restorable, default=0)
            result = _pool_transfer_result(
                PoolTransferResult, final, hit, sorted(restorable))
            r.result = (f"kv={result.kv_hit_pages}/{total} "
                        + ",".join(f"{k}={v}" for k, v in hit.items()
                                   if k != "kv")).strip()
            # The usable hit prefix (kv_hit_pages) over the probed candidate
            # prefix (total keys) is the L3 hit-rate signal for V4/DSA models,
            # where the *_v1 get counters only see empty anchor markers.
            if total:
                self._metrics.on_exists_v2(probe_pages=total,
                                           hit_pages=result.kv_hit_pages)
            if trace is not None:
                try:
                    judged_starts = {start for start, _end in judged}
                    for tr, name, sub, chunks, per_page, dev_side, start in (
                            probes if kv_pages else ()):
                        end = start + kv_pages * per_page
                        renewed = self._has_retain and start in judged_starts
                        native_pages = self._trace_native_pages(
                            keys[:kv_pages], sks[start:end], sub,
                            self._pool_components(name), chunks, dev_side)
                        self._record_prefix_trace(
                            trace, trace_mark, "batch_exists_v2_pool",
                            keys[:kv_pages], native_pages, found[start:end],
                            "exist",
                            refresh={"mode": "refresh", "ttl_s": 0,
                                     "attempted": renewed and any(
                                         found[start:end]),
                                     "native_item_results":
                                         "not_available_at_connector_boundary"}
                            if self._has_retain else None,
                            result={
                                "pool": name,
                                "hit_policy": getattr(tr.hit_policy, "name",
                                                      str(tr.hit_policy)),
                                "judged": start in judged_starts,
                                "pool_prefix_boundary": trace_boundaries.get(
                                    start),
                                "final_usable_prefix": final,
                            })
                except Exception:
                    trace.observation_failed()
            return result

    # --- required abstract methods (non zero-copy / introspection) ---
    @_storage_io
    def exists(self, key) -> bool:
        subkeys = self._keys(key)
        with access_log(
            "exists",
            lambda: f"{self._alog_tag} {_key_label(subkeys[0])}",
        ) as r:
            found = True
            for subkey in subkeys:
                key_ptr, key_owner = make_key_buffer(subkey)
                found = self._lib.dfkv_exist(
                    self._h, key_ptr,
                    ctypes.c_uint64(len(subkey))) == 1
                del key_owner
                if not found:
                    break
            r.result = "found" if found else "not_found"
            return found

    def _set_one(self, key, value=None) -> bool:
        nbytes = 0
        self._require_single_object_page("set")
        sk = self._keys(key)[0]
        with access_log(
            "set",
            lambda: (
                f"{self._alog_tag} {_key_label(sk)}, {_fmt_bytes(nbytes)}"),
        ) as r:
            if value is None:
                r.result = "fail none"
                return False
            key_ptr, key_owner = make_key_buffer(sk)
            if hasattr(value, "data_ptr"):
                tensor = value.detach().cpu().contiguous()
                nbytes = tensor.numel() * tensor.element_size()
                ok = self._lib.dfkv_put(
                    self._h, key_ptr, ctypes.c_uint64(len(sk)),
                    ctypes.c_void_p(tensor.data_ptr()),
                    ctypes.c_uint64(nbytes)) == 0
            else:
                view = memoryview(value).cast("B")
                nbytes = len(view)
                buf = (ctypes.c_char * nbytes).from_buffer_copy(view)
                ok = self._lib.dfkv_put(
                    self._h, key_ptr, ctypes.c_uint64(len(sk)),
                    ctypes.cast(buf, ctypes.c_void_p),
                    ctypes.c_uint64(nbytes)) == 0
            del key_owner
            r.result = "ok" if ok else "fail"
            return ok

    @_storage_io
    def set(self, key, value=None, target_location=None, target_sizes=None) -> bool:
        return self._set_one(key, value)

    def _get_one(self, key, target_location=None):
        """Read a generic host page using the exact binary object key."""
        nbytes = 0
        self._require_single_object_page("get")
        sk = self._keys(key)[0]
        with access_log(
            "get",
            lambda: (
                f"{self._alog_tag} {_key_label(sk)}, {_fmt_bytes(nbytes)}"),
        ) as r:
            if target_location is None:
                r.result = "miss no_target"
                return None
            nbytes = target_location.numel() * target_location.element_size()
            key_ptr, key_owner = make_key_buffer(sk)
            rc = self._lib.dfkv_get(
                self._h, key_ptr, ctypes.c_uint64(len(sk)),
                ctypes.c_void_p(target_location.data_ptr()),
                ctypes.c_uint64(nbytes))
            del key_owner
            r.result = "hit" if rc == 1 else "miss"
            return target_location if rc == 1 else None

    @_storage_io
    def get(self, key, target_location=None, target_sizes=None):
        """Read a generic host page using the exact binary object key."""
        return self._get_one(key, target_location)

    @_storage_io
    def batch_set(self, keys, values=None, target_locations=None, target_sizes=None) -> bool:
        n = len(keys)
        with access_log("batch_set", lambda: f"{self._alog_tag} {n} keys") as r:
            if values is None:
                r.result = "fail none"
                return False
            # list (not short-circuiting all()) so every key is attempted and the
            # logged count is accurate; controller treats the bool as all-or-nothing.
            oks = [self._set_one(k, v) for k, v in zip(keys, values)]
            r.result = f"ok {sum(oks)}/{n}"
            return all(oks)

    @_storage_io
    def batch_get(self, keys, target_locations=None, target_sizes=None):
        n = len(keys)
        with access_log("batch_get", lambda: f"{self._alog_tag} {n} keys") as r:
            if target_locations is None:
                r.result = "miss no_targets"
                return [None] * n
            res = [self._get_one(k, t) for k, t in zip(keys, target_locations)]
            r.result = f"hits={sum(1 for x in res if x is not None)}/{n}"
            return res
