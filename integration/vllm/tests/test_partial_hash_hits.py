"""Partial hash hits: DCP + hybrid prefixes hit at the hash block.

Geometry of Kimi-Linear-48B-A3B at TP8 DCP8: three KDA state groups with
256-token blocks and one MLA group whose 256-token block covers 2048 tokens
under DCP8 (the scheduler block, LCM). vLLM hands off the recurrent state
only at the prompt checkpoint ``floor((P - 1) / 256) * 256``, e.g. 39936
for P = 40000, which lies inside attention block 19 = [38912, 40960).
"""
import ctypes
import hashlib
import threading
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from vllm.v1.core.kv_cache_utils import BlockHash
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from _cache_api import (
    cache_group,
    full_attention_spec,
    mamba_spec,
    mla_attention_spec,
)

from dfkv_vllm import scheduler as scheduler_module
from dfkv_vllm.cache_api import group_block_size, manager_api
from dfkv_vllm.coordinator import (
    DfkvStoreCoordinator,
    ExternalCachedBlockPool,
    partial_hash_hits_enabled,
)
from dfkv_vllm.data import (
    ChunkedTokenDatabase,
    DfkvStoreConnectorMetadata,
    KeyMetadata,
    LoadSpec,
    PoolKey,
    ReqMeta,
    RequestTracker,
)
from dfkv_vllm.scheduler import DfkvStoreScheduler
from dfkv_vllm.worker import (
    DfkvStoreWorker,
    KVCacheStoreRecvingThread,
    KVCacheStoreSendingThread,
)

HASH = 256
LCM = 2048
TP = DCP = 8
PROMPT = 40000
B = 39936                     # prompt checkpoint, inside attention block 19
STATE_GROUPS = (0, 1, 2)
ATTN = 3
NUM_BLOCKS = 24
BYTES = 8                     # bytes per block in every test pool

needs_fine_grained = pytest.mark.skipif(
    not getattr(FullAttentionManager, "supports_fine_grained_hash_lookup", False),
    reason="engine core without hash-block (partial) prefix hits",
)


def _hashes(tokens=PROMPT):
    return [
        BlockHash(hashlib.sha256(str(i).encode()).digest())
        for i in range(tokens // HASH)
    ]


def _groups():
    state = mamba_spec(
        block_size=HASH, shapes=((16,),), dtypes=(torch.uint8,),
        mamba_cache_mode="align",
    )
    mla = mla_attention_spec(
        block_size=LCM, num_kv_heads=1, head_size=1, dtype=torch.uint8,
    )
    return [cache_group([f"kda{g}"], state) for g in STATE_GROUPS] + [
        cache_group(["mla"], mla)
    ]


def _coord(partial=True):
    return DfkvStoreCoordinator(
        _groups(), LCM, HASH, enable_partial_hash_hits=partial
    )


def _metadata(group, rank=0):
    """The key coordinate rank ``rank`` writes for ``group`` (worker rules)."""
    state = group in STATE_GROUPS
    return KeyMetadata(
        model_name="kimi-linear", dp_size=1, dp_rank=-1, tp_size=TP,
        tp_rank=rank if state else 0, pcp_size=1, pcp_rank=0,
        dcp_size=DCP, dcp_rank=rank, pp_size=1, pp_rank=0,
        group_id=group, pool_name="mamba" if state else "kv",
    )


def _key(group, rank, h):
    return PoolKey(_metadata(group, rank), h.hex()).to_bytes()


class _Store:
    """In-memory dfkv substitute that gathers/scatters real CPU buffers."""

    def __init__(self):
        self.objects: dict[bytes, bytes] = {}
        self.puts: list[bytes] = []
        self.gets: list[tuple[bytes, int]] = []
        self.probes: list[list[bytes]] = []

    def batch_exist(self, keys):
        return [int(key in self.objects) for key in keys]

    def batch_retain(self, keys, ttl_s=0, mode=1, **kw):
        self.probes.append(list(keys))
        return self.batch_exist(keys)

    def batch_put_sg(self, keys, pointers, sizes):
        for key, ptrs, lens in zip(keys, pointers, sizes, strict=True):
            self.objects[key] = b"".join(
                ctypes.string_at(p, n) for p, n in zip(ptrs, lens, strict=True)
            )
            self.puts.append(key)
        return [0] * len(keys)

    def batch_get_auto_sg(self, keys, pointers, capacities):
        hits, lengths = [], []
        for key, ptrs, caps in zip(keys, pointers, capacities, strict=True):
            self.gets.append((key, sum(caps)))
            value = self.objects.get(key)
            hits.append(value is not None)
            lengths.append(len(value) if value is not None else 0)
            offset = 0
            for ptr, cap in zip(ptrs, caps, strict=True):
                if value is not None:
                    ctypes.memmove(ptr, value[offset:offset + cap], cap)
                offset += cap
        return hits, lengths


def _databases(rank, fill):
    """Real per-group databases over CPU pools; block i holds fill(g, i)."""
    pools, dbs = [], []
    for g, group in enumerate(_groups()):
        pool = ctypes.create_string_buffer(NUM_BLOCKS * BYTES)
        for block in range(NUM_BLOCKS):
            ctypes.memset(ctypes.addressof(pool) + block * BYTES, fill(g, block), BYTES)
        db = ChunkedTokenDatabase(
            _metadata(g, rank), group_block_size(group), hash_block_size=HASH,
        )
        db.set_seg_layout([(ctypes.addressof(pool), BYTES, BYTES)])
        pools.append(pool)
        dbs.append(db)
    return dbs, pools


def _sender(store, rank, dbs):
    return KVCacheStoreSendingThread(
        store, _coord(), dbs, LCM, rank, 0, 1, "kv_producer", threading.Event(),
        tp_sharded_groups=frozenset(STATE_GROUPS),
    )


def _save(store, rank, **meta):
    dbs, pools = _databases(rank, lambda g, block: 10 * g + block + rank)
    sender = _sender(store, rank, dbs)
    fields = dict(
        req_id=f"save-{rank}", token_len_chunk=0,
        block_ids=([9], [9], [9], list(range(1, 21))),
        block_hashes=_hashes(), can_save=True,
    )
    job = ReqMeta(**{**fields, **meta})
    sender.add_stored_request(job)
    sender._handle_request(job)
    return pools


def _lookup(store, token_len=B, partial=True, hashes=None):
    groups = _groups()
    worker = SimpleNamespace(
        coord=_coord(partial),
        token_dbs=[
            SimpleNamespace(metadata=_metadata(g), block_size=group_block_size(group))
            for g, group in enumerate(groups)
        ],
        client=store, tp_size=TP, num_kv_head=1, _kv_cache_groups=groups,
        _record_kv_connector_operation=lambda *a, **k: None,
    )
    return DfkvStoreWorker.lookup(worker, token_len, hashes or _hashes())[0]


def _stored_checkpoint(boundary=B, *, states_at=(), skip=()):
    """Every object a hit at ``boundary`` needs, on every rank, minus skip."""
    hashes = _hashes()
    store = _Store()
    view = _coord().block_hashes_for_group(hashes, _groups()[ATTN])
    objects = [(ATTN, r, view[i]) for r in range(DCP) for i in range(boundary // LCM)]
    objects += [(ATTN, r, hashes[boundary // HASH - 1]) for r in range(DCP)]
    for c in (boundary, *states_at):
        objects += [(g, r, hashes[c // HASH - 1]) for g in STATE_GROUPS for r in range(TP)]
    for group, rank, h in objects:
        if (group, rank, h) not in skip:
            store.objects[_key(group, rank, h)] = b"x"
    return store, hashes


# -- feature detection and coordinator ----------------------------------------


def test_feature_detection_follows_the_exported_hit_alignment():
    assert not partial_hash_hits_enabled(SimpleNamespace(), LCM)
    assert not partial_hash_hits_enabled(
        SimpleNamespace(cache_hit_alignment_tokens=None), LCM)
    assert not partial_hash_hits_enabled(
        SimpleNamespace(cache_hit_alignment_tokens=LCM), LCM)
    assert partial_hash_hits_enabled(
        SimpleNamespace(cache_hit_alignment_tokens=HASH), LCM)


def test_prompt_checkpoint_matches_the_engine_hand_off():
    coord = _coord()
    assert coord.partial_tail_boundary(PROMPT) == B
    assert coord.partial_tail_boundary(19 * LCM + 1) is None   # on the grid
    assert coord.partial_tail_boundary(200) is None             # no full hash block
    assert coord.partial_tail_boundary(1000) == 768
    assert _coord(partial=False).partial_tail_boundary(PROMPT) is None


@needs_fine_grained
def test_load_mask_lands_on_the_hash_block():
    masks = _coord().load_mask(_hashes(), B)
    for g in STATE_GROUPS:
        assert masks[g] == [False] * (B // HASH - 1) + [True]
    assert masks[ATTN] == [True] * 20            # cdiv keeps the partial block


@needs_fine_grained
def test_store_mask_and_disabled_masks_are_unchanged():
    enabled, disabled = _coord(), _coord(partial=False)
    assert enabled.store_mask(19 * LCM) == disabled.store_mask(19 * LCM)
    assert disabled.load_mask(_hashes(), B) == disabled.load_mask(_hashes(), 19 * LCM)


@needs_fine_grained
def test_coordinator_converges_on_the_checkpoint():
    coord, hashes = _coord(), _hashes()
    view = coord.block_hashes_for_group(hashes, _groups()[ATTN])
    exists = {(ATTN, bytes(view[i])) for i in range(19)}
    exists.add((ATTN, bytes(hashes[B // HASH - 1])))
    states = {(g, bytes(hashes[B // HASH - 1])) for g in STATE_GROUPS}
    pool = ExternalCachedBlockPool(HASH, exists | states)
    assert coord.find_longest_cache_hit(hashes, B, pool) == B
    # One state group short: no other checkpoint, no hit.
    pool = ExternalCachedBlockPool(HASH, exists | set(list(states)[:2]))
    assert coord.find_longest_cache_hit(hashes, B, pool) == 0


# -- lookup ---------------------------------------------------------------------


@needs_fine_grained
def test_lookup_hits_the_checkpoint_inside_the_attention_block():
    store, _ = _stored_checkpoint()
    assert _lookup(store) == B
    # One probe: 19 whole + 4 interior attention objects, and each state group
    # at the 19 grid boundaries + those 4 interior ones, under every namespace.
    (keys,) = store.probes
    assert len(keys) == (19 + 4) * DCP + 3 * (19 + 4) * TP


@needs_fine_grained
@pytest.mark.parametrize("missing,fallback", [
    ((1, 5, "state"), 19 * LCM),        # one state shard at the checkpoint
    ((ATTN, 0, "tail"), 19 * LCM),      # the attention tail
    ((ATTN, DCP - 1, "tail"), 19 * LCM),  # one DCP namespace of the tail
])
def test_lookup_falls_back_to_the_grid_checkpoint(missing, fallback):
    hashes = _hashes()
    group, rank, _ = missing
    skip = {(group, rank, hashes[B // HASH - 1])}
    store, _ = _stored_checkpoint(states_at=(19 * LCM,), skip=skip)
    assert _lookup(store) == fallback
    # Without a grid checkpoint there is no shorter hit.
    store, _ = _stored_checkpoint(skip=skip)
    assert _lookup(store) == 0


@needs_fine_grained
def test_lookup_requires_every_dcp_namespace_of_a_whole_block():
    hashes = _hashes()
    view = _coord().block_hashes_for_group(hashes, _groups()[ATTN])
    store, _ = _stored_checkpoint(skip={(ATTN, 3, view[7])})
    assert _lookup(store) == 0
    # Second probe covers only the first block not stored whole (block 7).
    # Third probe falls back over full blocks 0..6: block 6 with states plus
    # attention-only index keys for blocks 0..5.
    assert len(store.probes) == 3
    assert len(store.probes[1]) == 7 * DCP + 3 * 7 * TP
    assert len(store.probes[2]) == (7 * DCP + 3 * 7 * TP) + 6 * 7 * DCP


@needs_fine_grained
def test_lookup_finds_earlier_interior_checkpoint_across_multiple_full_blocks():
    """Full attention blocks stored by a longer continuation must not hide an
    earlier turn's interior checkpoint, even several full blocks back or above
    an older on-grid state checkpoint."""
    hashes = _hashes()
    view = _coord().block_hashes_for_group(hashes, _groups()[ATTN])
    b1 = 15 * LCM + 4 * HASH  # interior of full block 15

    def _build_store(*, grid_state_at=()):
        store = _Store()
        # Turn 2 persisted full attention blocks 0..18 and only its own tail at B.
        for r in range(DCP):
            for i in range(19):
                store.objects[_key(ATTN, r, view[i])] = b"x"
            store.objects[_key(ATTN, r, hashes[b1 // HASH - 1])] = b"x"
            store.objects[_key(ATTN, r, hashes[B // HASH - 1])] = b"x"
        for c in (b1, B, *grid_state_at):
            for g in STATE_GROUPS:
                for r in range(TP):
                    store.objects[_key(g, r, hashes[c // HASH - 1])] = b"x"
        return store

    # No grid checkpoint: fallback Stage A probes block 18 (attn+state) +
    # blocks 0..17 (attn-only index), then Stage B verifies only B1's states.
    store = _build_store()
    assert _lookup(store, token_len=19 * LCM, hashes=hashes) == b1
    assert len(store.probes) == 3
    assert len(store.probes[1]) == (7 * DCP + 3 * 7 * TP) + 18 * 7 * DCP
    assert len(store.probes[2]) == 3 * TP

    # Older on-grid checkpoint at 5*LCM must not shadow the longer interior B1.
    store = _build_store(grid_state_at=(5 * LCM,))
    assert _lookup(store, token_len=19 * LCM, hashes=hashes) == b1
    assert len(store.probes) == 3
    # Only blocks 5..18 lie above the 5*LCM on-grid hit (block 18 + 13 indexed).
    assert len(store.probes[1]) == (7 * DCP + 3 * 7 * TP) + 13 * 7 * DCP
    assert len(store.probes[2]) == 3 * TP


@needs_fine_grained
def test_lookup_fallback_bounds_state_probes_without_partial_attention_index():
    """When every attention group has block_size == hash_block_size (no cheap
    partial-attention index for earlier full blocks), fallback must probe only
    the immediately preceding LCM block rather than fanning out state keys
    across every interior boundary of all earlier full blocks."""
    hbs, lcm, tp = 64, 640, 2
    mla = mla_attention_spec(
        block_size=hbs, num_kv_heads=1, head_size=1, dtype=torch.uint8,
    )
    state = mamba_spec(
        block_size=lcm, shapes=((16,),), dtypes=(torch.uint8,),
        mamba_cache_mode="align",
    )
    groups = [cache_group(["mla"], mla), cache_group(["mamba"], state)]
    coord = DfkvStoreCoordinator(
        groups, lcm, hbs, enable_partial_hash_hits=True,
    )
    num_lcm = 10
    hashes = [
        BlockHash(hashlib.sha256(f"small-attn-{i}".encode()).digest())
        for i in range(num_lcm * (lcm // hbs))
    ]
    meta = [
        KeyMetadata(
            model_name="small-attn-hybrid", dp_size=1, dp_rank=-1, tp_size=tp,
            tp_rank=-1 if g == 0 else 0, pcp_size=1, pcp_rank=0,
            dcp_size=1, dcp_rank=0, pp_size=1, pp_rank=0,
            group_id=g, pool_name="kv" if g == 0 else "mamba",
        )
        for g in range(2)
    ]
    store = _Store()
    # All 100 full attention blocks exist (whole = 6400), plus one state
    # checkpoint in the immediately preceding LCM block (block 9: 6336).
    for h in hashes:
        store.objects[PoolKey(meta[0], h.hex()).to_bytes()] = b"x"
    target = num_lcm * lcm - hbs
    for r in range(tp):
        state_meta = replace(meta[1], tp_rank=r)
        store.objects[
            PoolKey(state_meta, hashes[target // hbs - 1].hex()).to_bytes()
        ] = b"x"

    worker = SimpleNamespace(
        coord=coord,
        token_dbs=[
            SimpleNamespace(metadata=meta[g], block_size=group_block_size(groups[g]))
            for g in range(2)
        ],
        client=store, tp_size=tp, num_kv_head=1, _kv_cache_groups=groups,
        _record_kv_connector_operation=lambda *a, **k: None,
    )
    assert DfkvStoreWorker.lookup(worker, num_lcm * lcm, hashes)[0] == target
    # Probe 1: 100 full attn blocks + 10 on-grid state boundaries.
    # Probe 2 (fallback): only the 9 interior boundaries of block 9 (not 90).
    assert len(store.probes) == 2
    assert len(store.probes[1]) == (lcm // hbs - 1) * tp


@needs_fine_grained
def test_lookup_rejects_a_state_paired_with_another_boundarys_tail():
    """Core may pair the state at 39680 with the tail at 39936; LOAD would
    read the tail under H(39680), so the hit must not end there."""
    hashes = _hashes()
    skip = {(g, r, hashes[B // HASH - 1]) for g in STATE_GROUPS for r in range(TP)}
    store, _ = _stored_checkpoint(states_at=(B - HASH,), skip=skip)
    assert _lookup(store) == 0


def test_disabled_lookup_stays_on_the_grid():
    store, _ = _stored_checkpoint(states_at=(19 * LCM,))
    assert _lookup(store, token_len=19 * LCM, partial=False) == 19 * LCM


# -- save -----------------------------------------------------------------------


@needs_fine_grained
def test_save_publishes_one_attention_tail_per_rank_plus_states():
    store = _Store()
    hashes = _hashes()
    state_blocks = {g: {B: 5 + g} for g in STATE_GROUPS}
    for rank in range(DCP):
        _save(store, rank, token_len_chunk=19 * LCM, num_prompt_tokens=PROMPT,
              step_end=PROMPT, state_blocks=state_blocks)
    tail = hashes[B // HASH - 1]
    for rank in range(DCP):
        assert store.puts.count(_key(ATTN, rank, tail)) == 1
        for g in STATE_GROUPS:
            assert store.puts.count(_key(g, rank, tail)) == 1
        # The tail is the whole attention block 19 (table entry 20).
        assert store.objects[_key(ATTN, rank, tail)] == bytes([30 + 20 + rank]) * BYTES
        assert store.objects[_key(1, rank, tail)] == bytes([10 + 6 + rank]) * BYTES
    assert len(store.puts) == DCP * (19 + 1 + 3)
    assert _lookup(store) == B


@needs_fine_grained
def test_offload_only_save_stores_just_the_handed_off_states():
    store = _Store()
    for rank in range(TP):
        _save(store, rank, state_blocks={g: {B: 5 + g} for g in STATE_GROUPS})
    tail = _hashes()[B // HASH - 1]
    assert sorted(store.puts) == sorted(
        _key(g, rank, tail) for g in STATE_GROUPS for rank in range(TP)
    )


@needs_fine_grained
def test_short_prompt_publishes_its_tail_without_a_whole_block():
    store = _Store()
    _save(store, 0, num_prompt_tokens=1000, block_ids=([9], [9], [9], [4]))
    assert store.puts == [_key(ATTN, 0, _hashes()[768 // HASH - 1])]
    assert store.objects[store.puts[0]] == bytes([30 + 4]) * BYTES


# -- load -----------------------------------------------------------------------


@needs_fine_grained
def test_load_reads_the_tail_into_a_whole_block(monkeypatch):
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    store = _Store()
    state_blocks = {g: {B: 5 + g} for g in STATE_GROUPS}
    sources = _save(store, 0, token_len_chunk=19 * LCM, num_prompt_tokens=PROMPT,
                    step_end=PROMPT, state_blocks=state_blocks)
    dbs, pools = _databases(0, lambda g, block: 0)
    receiver = KVCacheStoreRecvingThread(
        store, _coord(), dbs, LCM, tp_rank=0, ready_event=threading.Event(),
    )
    destination = list(range(2, 22))
    receiver.load_request_sync(ReqMeta(
        req_id="load", token_len_chunk=B,
        block_ids=([1], [1], [1], destination), block_hashes=_hashes(),
        load_spec=LoadSpec(0, B, True, token_len=B),
    ))
    assert receiver.get_and_clear_block_ids_with_load_errors() == set()
    tail = _key(ATTN, 0, _hashes()[B // HASH - 1])
    assert (tail, BYTES) in store.gets                  # one whole-block object
    assert len(store.gets) == 20 + 3

    def block(pool, block_id):
        return ctypes.string_at(ctypes.addressof(pool) + block_id * BYTES, BYTES)

    for i, block_id in enumerate(destination):
        assert block(pools[ATTN], block_id) == block(sources[ATTN], i + 1)
    for g in STATE_GROUPS:
        assert block(pools[g], 1) == block(sources[g], 5 + g)


# -- scheduler ------------------------------------------------------------------


def _scheduler(partial=True, **fields):
    scheduler = object.__new__(DfkvStoreScheduler)
    scheduler._kv_events = False  # as __init__ without KV events
    for name, value in dict(
        kv_role="kv_producer", _block_size=LCM, _hash_block_size=HASH,
        _partial_hash_hits=partial, client=MagicMock(), load_specs={},
        _failed_load_req_ids=set(), _preempted_req_ids=set(), _retention={},
        _request_trackers={},
        _unfinished_requests={}, lookup_async=False, load_async=True,
        request_level_loads=True,
    ).items():
        setattr(scheduler, name, value)
    for name, value in fields.items():
        setattr(scheduler, name, value)
    return scheduler


def _request(num_tokens=PROMPT):
    return SimpleNamespace(
        request_id="r", num_tokens=num_tokens, num_prompt_tokens=num_tokens,
        block_hashes=[], kv_transfer_params=None,
    )


def test_lookup_length_is_hash_aligned():
    scheduler = _scheduler()
    scheduler.client.lookup.return_value = (B, 0)
    assert scheduler.get_num_new_matched_tokens(_request(), LCM) == (B - LCM, True)
    assert scheduler.client.lookup.call_args.args[1] == B


def test_disabled_lookup_length_is_unchanged():
    scheduler = _scheduler(partial=False)
    scheduler.client.lookup.return_value = (19 * LCM, 0)
    assert scheduler.get_num_new_matched_tokens(_request(), 0) == (19 * LCM, True)
    assert scheduler.client.lookup.call_args.args[1] == 19 * LCM


def test_external_hit_is_declined_over_a_local_partial_block():
    """Core copies a locally hit partial block on write; a load must not race."""
    scheduler = _scheduler()
    assert scheduler.get_num_new_matched_tokens(_request(), LCM + HASH) == (0, False)
    scheduler.client.lookup.assert_not_called()


def test_first_save_covering_the_prompt_publishes_the_tail_once():
    tracker = RequestTracker("r", 1000, ([1],))
    job = ReqMeta.from_request_tracker(tracker, LCM, num_prompt_tokens=1000)
    assert (job.can_save, job.token_len_chunk, job.num_prompt_tokens) == (True, 0, 1000)
    assert ReqMeta.from_request_tracker(tracker, LCM, num_prompt_tokens=1000) is None
    # Before the prompt is covered nothing is published.
    early = RequestTracker("r", 999, ([1],))
    assert ReqMeta.from_request_tracker(early, LCM, num_prompt_tokens=1000) is None


def test_short_prompt_tail_delays_block_free():
    tracker = RequestTracker("r", 1000, ([1],))
    scheduler = _scheduler(_request_trackers={"r": tracker})
    assert scheduler.request_finished(_request(1000), ([1],))[0] is False
    ReqMeta.from_request_tracker(tracker, LCM, num_prompt_tokens=1000)
    assert tracker.num_saved_tokens == 0
    assert scheduler.request_finished(_request(1000), ([1],))[0] is True


def _offloads(offloads):
    return SimpleNamespace(
        kv_connector_block_state=SimpleNamespace(boundary_state_offloads=offloads))


def test_hand_off_without_a_save_gets_an_offload_only_meta():
    tracker = RequestTracker("r", PROMPT, ([9], [9], [9], [1]))
    request = SimpleNamespace(block_hashes=_hashes())
    scheduler = _scheduler(
        _request_trackers={"r": tracker}, _unfinished_requests={"r": (request, ())},
    )
    meta = DfkvStoreConnectorMetadata(set())
    scheduler._attach_state_blocks(
        meta, _offloads({"r": [(g, 5 + g, B) for g in STATE_GROUPS]}))
    (job,) = meta.requests
    assert (job.req_id, job.token_len_chunk, job.can_save) == ("r", 0, True)
    assert job.state_blocks == {g: {B: 5 + g} for g in STATE_GROUPS}
    assert tracker.has_pending_offload
    assert scheduler.request_finished(_request(), ([1],))[0] is True
    tracker.reset()
    assert not tracker.has_pending_offload


def test_consumer_and_grid_hand_offs_get_no_offload_only_meta():
    tracker = RequestTracker("r", PROMPT, ([9], [9], [9], [1]))
    unfinished = {"r": (SimpleNamespace(block_hashes=[]), ())}
    for scheduler, offload in (
        (_scheduler(kv_role="kv_consumer"), B),
        (_scheduler(), 19 * LCM),
        (_scheduler(partial=False), B),
    ):
        scheduler._request_trackers = {"r": tracker}
        scheduler._unfinished_requests = unfinished
        meta = DfkvStoreConnectorMetadata(set())
        scheduler._attach_state_blocks(meta, _offloads({"r": [(0, 5, offload)]}))
        assert meta.requests == []


def test_misaligned_warning_is_silent_with_partial_hash_hits(monkeypatch):
    logger = MagicMock()
    monkeypatch.setattr(scheduler_module, "logger", logger)
    meta = DfkvStoreConnectorMetadata(set())
    meta.add_request(ReqMeta("r", LCM, ([9], [9], [9], [1]), [], can_save=True))
    _scheduler()._attach_state_blocks(meta, _offloads({"r": [(0, 5, B)]}))
    assert meta.requests[0].state_blocks == {0: {B: 5}}
    logger.warning.assert_not_called()
    _scheduler(partial=False)._attach_state_blocks(meta, _offloads({"r": [(0, 5, B)]}))
    logger.warning.assert_called_once()


# -- hybrid partial hash hits with EAGLE / MTP block drop ----------------------


def _eagle_hybrid_groups(lcm=640, hbs=64):
    """GLM-5.3-Flash-style geometry: MLA(640) + 3x Mamba(640), hash unit 64."""
    mla = mla_attention_spec(
        block_size=lcm, num_kv_heads=1, head_size=1, dtype=torch.uint8,
    )
    state = mamba_spec(
        block_size=lcm, shapes=((16,),), dtypes=(torch.uint8,),
        mamba_cache_mode="align",
    )
    return [cache_group(["mla"], mla)] + [
        cache_group([f"mamba{g}"], state) for g in range(1, 4)
    ]


@needs_fine_grained
@pytest.mark.parametrize("prompt_tokens,expected_blocks", [
    (4 * 640 + 192 + 52, 4),   # boundary=2688 (inside block 4, % 640 != 0)
    (4 * 640 + 65, 4),         # boundary=2560 (on block 4 grid, % 640 == 0)
])
def test_eagle_partial_store_mask_retains_final_full_attention_block(
    prompt_tokens, expected_blocks
):
    from dfkv_vllm.cache_api import manager_api

    lcm, hbs = 640, 64
    groups = _eagle_hybrid_groups(lcm=lcm, hbs=hbs)
    coord = DfkvStoreCoordinator(
        groups, lcm, hbs,
        use_eagle=True,
        enable_partial_hash_hits=True,
        num_hash_lookahead_tokens=hbs if manager_api() else 0,
    )
    aligned = expected_blocks * lcm
    masks = coord.store_mask(aligned, num_prompt_tokens=prompt_tokens)
    # MLA[N-1] must be preserved so lookup_partial does not hit a hole at N-1.
    assert masks[0] == [True] * expected_blocks
    if not manager_api():
        # Without partial hash hits, legacy EAGLE still drops one full LCM block.
        disabled = DfkvStoreCoordinator(
            groups, lcm, hbs, use_eagle=True, enable_partial_hash_hits=False,
        )
        assert disabled.store_mask(aligned) == (
            [True] * (expected_blocks - 1),
            *([False] * (expected_blocks - 1) + [True] for _ in range(3)),
        )


@needs_fine_grained
@pytest.mark.parametrize("prompt_tokens,expected_boundary", [
    (4 * 640 + 192 + 52, 2688),  # boundary % 640 != 0: partial MLA + Mamba in block 4
    (4 * 640 + 65, 2560),        # boundary % 640 == 0: full MLA[0..3] + Mamba at 2560
])
def test_eagle_partial_save_and_cross_pod_lookup_roundtrip(
    prompt_tokens, expected_boundary
):
    from dfkv_vllm.cache_api import manager_api

    lcm, hbs = 640, 64
    groups = _eagle_hybrid_groups(lcm=lcm, hbs=hbs)
    state_groups = frozenset((1, 2, 3))
    coord = DfkvStoreCoordinator(
        groups, lcm, hbs,
        use_eagle=True,
        enable_partial_hash_hits=True,
        num_hash_lookahead_tokens=hbs if manager_api() else 0,
    )
    hashes = [
        BlockHash(hashlib.sha256(f"glm53-{i}".encode()).digest())
        for i in range(prompt_tokens // hbs)
    ]

    def _meta(g):
        state = g in state_groups
        return KeyMetadata(
            model_name="glm53-flash", dp_size=1, dp_rank=-1, tp_size=1,
            tp_rank=0 if state else -1, pcp_size=1, pcp_rank=0,
            dcp_size=1, dcp_rank=0, pp_size=1, pp_rank=0,
            group_id=g, pool_name="mamba" if state else "kv",
        )

    store = _Store()
    pools, dbs = [], []
    for g, group in enumerate(groups):
        pool = ctypes.create_string_buffer(8 * BYTES)
        for block in range(8):
            ctypes.memset(ctypes.addressof(pool) + block * BYTES, g + block + 1, BYTES)
        db = ChunkedTokenDatabase(
            _meta(g), group_block_size(group), hash_block_size=hbs,
        )
        db.set_seg_layout([(ctypes.addressof(pool), BYTES, BYTES)])
        pools.append(pool)
        dbs.append(db)

    sender = KVCacheStoreSendingThread(
        store, coord, dbs, lcm, 0, 0, 1, "kv_producer", threading.Event(),
        tp_sharded_groups=state_groups,
    )
    aligned = prompt_tokens // lcm * lcm
    job = ReqMeta(
        req_id="glm53-save",
        token_len_chunk=aligned,
        block_ids=(list(range(1, 6)), [1, 2, 3, 4, 5], [1, 2, 3, 4, 5], [1, 2, 3, 4, 5]),
        block_hashes=hashes,
        can_save=True,
        num_prompt_tokens=prompt_tokens,
        prefill_end_tokens=prompt_tokens,
        state_blocks={g: {expected_boundary: 5} for g in state_groups},
    )
    sender.add_stored_request(job)
    sender._handle_request(job)

    worker = SimpleNamespace(
        coord=coord,
        token_dbs=[
            SimpleNamespace(metadata=_meta(g), block_size=group_block_size(group))
            for g, group in enumerate(groups)
        ],
        client=store, tp_size=1, num_kv_head=1, _kv_cache_groups=groups,
        _record_kv_connector_operation=lambda *a, **k: None,
    )
    lookup_len = (
        expected_boundary
        if manager_api()
        else (prompt_tokens - 1) // hbs * hbs
    )
    hit, _ = DfkvStoreWorker.lookup(worker, lookup_len, hashes)
    assert hit == expected_boundary


# -- eagle / MTP partial hash hits (legacy drop-on-save contract) ---------------

EAGLE_HASH = 64
EAGLE_LCM = 640
EAGLE_TP = 2
EAGLE_ATTN = 0
EAGLE_STATE = 1


def _eagle_groups():
    mla = mla_attention_spec(
        block_size=EAGLE_LCM, num_kv_heads=1, head_size=1, dtype=torch.uint8,
    )
    state = mamba_spec(
        block_size=EAGLE_LCM, shapes=((16,),), dtypes=(torch.uint8,),
        mamba_cache_mode="align",
    )
    return [
        cache_group(["mla"], mla, is_eagle_group=True),
        cache_group(["kda"], state),
    ]


def _eagle_coord(*, partial=True, use_eagle=True):
    return DfkvStoreCoordinator(
        _eagle_groups(),
        EAGLE_LCM,
        EAGLE_HASH,
        use_eagle=use_eagle,
        enable_partial_hash_hits=partial,
    )


def _eagle_hashes(num_tokens):
    return [
        BlockHash(hashlib.sha256(f"eagle-{i}".encode()).digest())
        for i in range(num_tokens // EAGLE_HASH)
    ]


def _eagle_metadata(group, rank=0):
    state = group == EAGLE_STATE
    return KeyMetadata(
        model_name="glm53-flash", dp_size=1, dp_rank=-1, tp_size=EAGLE_TP,
        tp_rank=rank if state else -1, pcp_size=1, pcp_rank=0,
        dcp_size=1, dcp_rank=0, pp_size=1, pp_rank=0,
        group_id=group, pool_name="mamba" if state else "kv",
    )


def _eagle_databases(rank, fill):
    pools, dbs = [], []
    for g, group in enumerate(_eagle_groups()):
        pool = ctypes.create_string_buffer(NUM_BLOCKS * BYTES)
        for block in range(NUM_BLOCKS):
            ctypes.memset(
                ctypes.addressof(pool) + block * BYTES, fill(g, block), BYTES
            )
        db = ChunkedTokenDatabase(
            _eagle_metadata(g, rank), group_block_size(group),
            hash_block_size=EAGLE_HASH,
        )
        db.set_seg_layout([(ctypes.addressof(pool), BYTES, BYTES)])
        pools.append(pool)
        dbs.append(db)
    return dbs, pools


def _eagle_lookup(store, num_tokens, hashes):
    groups = _eagle_groups()
    worker = SimpleNamespace(
        coord=_eagle_coord(partial=True, use_eagle=True),
        token_dbs=[
            SimpleNamespace(
                metadata=_eagle_metadata(g), block_size=group_block_size(group)
            )
            for g, group in enumerate(groups)
        ],
        client=store, tp_size=EAGLE_TP, num_kv_head=1, _kv_cache_groups=groups,
        _record_kv_connector_operation=lambda *a, **k: None,
    )
    lookup_len = (num_tokens - 1) // EAGLE_HASH * EAGLE_HASH
    return DfkvStoreWorker.lookup(worker, lookup_len, hashes)[0]


@needs_fine_grained
@pytest.mark.skipif(manager_api(), reason="legacy EAGLE drop-on-save contract")
def test_eagle_partial_store_mask_uses_hash_block_drop():
    coord = _eagle_coord(partial=True, use_eagle=True)
    aligned = 45 * EAGLE_LCM  # 28800

    # Without a step/prompt horizon, conservatively keep the legacy block drop.
    assert coord.store_mask(aligned)[EAGLE_ATTN] == [True] * 44

    # Regime 1 (P % 640 < 64): stable boundary 28736 < 28800 -> drop block 44;
    # _partial_tail_chunks persists block 44 under H(28736) instead.
    assert coord.store_mask(aligned, step_end=aligned)[EAGLE_ATTN] == [True] * 44
    assert coord.store_mask(aligned, step_end=aligned + 30)[EAGLE_ATTN] == [True] * 44

    # Regime 2 (64 <= P % 640 < 128): stable boundary == 28800 -> keep block 44.
    assert coord.store_mask(aligned, step_end=aligned + 64)[EAGLE_ATTN] == [True] * 45
    assert coord.store_mask(aligned, step_end=aligned + 65)[EAGLE_ATTN] == [True] * 45
    assert (
        coord.store_mask(aligned, num_prompt_tokens=aligned + 65)[EAGLE_ATTN]
        == [True] * 45
    )

    # Regime 3 (P % 640 >= 128): stable boundary > 28800 -> keep block 44.
    assert coord.store_mask(aligned, step_end=aligned + 244)[EAGLE_ATTN] == [True] * 45

    # Intermediate chunked-prefill step: step_end overrides num_prompt_tokens so
    # an unfinalized chunk-end block stays held back until a later step.
    chunk = 6 * EAGLE_LCM  # 3840
    assert (
        coord.store_mask(
            chunk, num_prompt_tokens=aligned + 65, step_end=chunk
        )[EAGLE_ATTN]
        == [True] * 5
    )

    # Non-partial mode still drops the trailing LCM block.
    disabled = _eagle_coord(partial=False, use_eagle=True)
    assert disabled.store_mask(aligned, step_end=aligned + 65)[EAGLE_ATTN] == [True] * 44


@needs_fine_grained
@pytest.mark.skipif(manager_api(), reason="legacy EAGLE drop-on-save contract")
@pytest.mark.parametrize(
    ("prompt_tokens", "expected_hit", "expected_probes"),
    [
        (3 * EAGLE_LCM, 3 * EAGLE_LCM - EAGLE_HASH, 1),          # Regime 1a: 1920 -> 1856
        (3 * EAGLE_LCM + 30, 3 * EAGLE_LCM - EAGLE_HASH, 2),     # Regime 1b: 1950 -> 1856
        (3 * EAGLE_LCM + 65, 3 * EAGLE_LCM, 1),                  # Regime 2:  1985 -> 1920
        (3 * EAGLE_LCM + 244, 3 * EAGLE_LCM + 128, 1),           # Regime 3:  2164 -> 2048
    ],
)
def test_eagle_partial_save_lookup_load_round_trip(
    monkeypatch, prompt_tokens, expected_hit, expected_probes
):
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    store = _Store()
    hashes = _eagle_hashes(prompt_tokens)
    aligned = prompt_tokens // EAGLE_LCM * EAGLE_LCM
    state_blocks = {EAGLE_STATE: {expected_hit: 7}}
    sources = []
    for rank in range(EAGLE_TP):
        # MLA is replicated across TP (same bytes on every rank); Mamba state
        # is TP-sharded (distinct per rank).
        dbs, pools = _eagle_databases(
            rank, lambda g, blk, r=rank: (20 + blk) if g == EAGLE_ATTN else (80 + blk + r * 10)
        )
        sources.append(pools)
        sender = KVCacheStoreSendingThread(
            store, _eagle_coord(), dbs, EAGLE_LCM, rank, rank, EAGLE_TP,
            "kv_producer", threading.Event(),
            tp_sharded_groups=frozenset({EAGLE_STATE}),
        )
        job = ReqMeta(
            req_id=f"eagle-{prompt_tokens}-{rank}",
            token_len_chunk=aligned,
            block_ids=(list(range(1, 6)), [0, 0, 0, 7]),
            block_hashes=hashes,
            can_save=True,
            step_end=prompt_tokens,
            num_prompt_tokens=prompt_tokens,
            prefill_end_tokens=prompt_tokens,
            state_blocks=state_blocks,
        )
        sender.add_stored_request(job)
        sender._handle_request(job)

    assert _eagle_lookup(store, prompt_tokens, hashes) == expected_hit
    assert len(store.probes) == expected_probes
    # Multi-turn continuation past the saved prompt must still land on expected_hit.
    extended_tokens = prompt_tokens + 500
    assert _eagle_lookup(store, extended_tokens, _eagle_hashes(extended_tokens)) == expected_hit

    num_attn_blocks = (expected_hit + EAGLE_LCM - 1) // EAGLE_LCM
    for rank in range(EAGLE_TP):
        dbs, pools = _eagle_databases(rank, lambda g, blk: 0)
        receiver = KVCacheStoreRecvingThread(
            store, _eagle_coord(), dbs, EAGLE_LCM, tp_rank=rank,
            ready_event=threading.Event(),
        )
        dest_attn = list(range(10, 10 + num_attn_blocks))
        receiver.load_request_sync(ReqMeta(
            req_id=f"load-{prompt_tokens}-{rank}",
            token_len_chunk=expected_hit,
            block_ids=(dest_attn, [9]),
            block_hashes=hashes,
            load_spec=LoadSpec(0, expected_hit, True, token_len=expected_hit),
        ))
        assert receiver.get_and_clear_block_ids_with_load_errors() == set()

        def block(pool, block_id):
            return ctypes.string_at(ctypes.addressof(pool) + block_id * BYTES, BYTES)

        for i, block_id in enumerate(dest_attn):
            assert block(pools[EAGLE_ATTN], block_id) == block(
                sources[0][EAGLE_ATTN], i + 1
            )
        assert block(pools[EAGLE_STATE], 9) == block(sources[rank][EAGLE_STATE], 7)


@needs_fine_grained
@pytest.mark.skipif(manager_api(), reason="legacy EAGLE drop-on-save contract")
@pytest.mark.parametrize(
    ("prompt_tokens", "expected_hit"),
    [
        # Step 2 lands on 4*640=2560 and holds back block 3; step 3 adds 70
        # tokens without crossing another LCM boundary and must flush block 3.
        (4 * EAGLE_LCM + 70, 4 * EAGLE_LCM),
        # Regime 3: step 3 flushes held-back block 3 plus partial block 4.
        (4 * EAGLE_LCM + 244, 4 * EAGLE_LCM + 128),
    ],
)
def test_eagle_partial_chunked_prefill_flushes_held_back_block(
    prompt_tokens, expected_hit
):
    store = _Store()
    hashes = _eagle_hashes(prompt_tokens)
    senders = []
    for rank in range(EAGLE_TP):
        dbs, _ = _eagle_databases(
            rank, lambda g, blk, r=rank: (30 + blk) if g == EAGLE_ATTN else (90 + blk + r * 10)
        )
        senders.append(KVCacheStoreSendingThread(
            store, _eagle_coord(), dbs, EAGLE_LCM, rank, rank, EAGLE_TP,
            "kv_producer", threading.Event(),
            tp_sharded_groups=frozenset({EAGLE_STATE}),
        ))

    tracker = RequestTracker(
        req_id=f"chunked-{prompt_tokens}",
        token_len=0,
        allocated_block_ids=(list(range(1, 7)), [0, 0, 0, 0, 8]),
        prefill_end_tokens=prompt_tokens,
    )
    steps = [
        (2 * EAGLE_LCM, {EAGLE_STATE: {2 * EAGLE_LCM: 6}}),
        (4 * EAGLE_LCM, {EAGLE_STATE: {4 * EAGLE_LCM: 7}}),
        (prompt_tokens, {EAGLE_STATE: {expected_hit: 8}}),
    ]
    for step_idx, (step_end, state_blocks) in enumerate(steps):
        tracker.token_len = step_end
        job = ReqMeta.from_request_tracker(
            tracker,
            EAGLE_LCM,
            block_hashes=hashes,
            num_prompt_tokens=prompt_tokens,
            with_token_ids=False,
        )
        assert job is not None
        job.state_blocks = state_blocks
        for sender in senders:
            rank_job = replace(job)
            sender.add_stored_request(rank_job)
            sender._handle_request(rank_job)
        if step_idx == 0:
            # Chunk 1 ends at 1280: block 1 [640, 1280) must stay held back.
            block1_key = PoolKey(
                _eagle_metadata(EAGLE_ATTN), hashes[2 * EAGLE_LCM // EAGLE_HASH - 1].hex()
            ).to_bytes()
            assert block1_key not in store.objects
        elif step_idx == 1:
            # Chunk 2 advances past 1280: block 1 is now persisted, block 3 held back.
            block1_key = PoolKey(
                _eagle_metadata(EAGLE_ATTN), hashes[2 * EAGLE_LCM // EAGLE_HASH - 1].hex()
            ).to_bytes()
            block3_key = PoolKey(
                _eagle_metadata(EAGLE_ATTN), hashes[4 * EAGLE_LCM // EAGLE_HASH - 1].hex()
            ).to_bytes()
            assert block1_key in store.objects
            assert block3_key not in store.objects

    assert _eagle_lookup(store, prompt_tokens, hashes) == expected_hit
    assert len(store.probes) == 1


@needs_fine_grained
@pytest.mark.skipif(manager_api(), reason="legacy EAGLE drop-on-save contract")
@pytest.mark.parametrize("mod_offset", [18, 53, 54])
def test_eagle_partial_turn2_full_block_does_not_mask_turn1_replay(
    monkeypatch, mod_offset
):
    """Reproduces multi-turn S2.3b: Turn 1 (P1 % 640 < 64) saves its partial
    tail + Mamba checkpoint at N*640 - 64 inside block N-1; Turn 2 extends past
    N*640 and persists full attention block N-1 without a Mamba checkpoint at
    N*640. Replaying or branching from Turn 1 must still hit N*640 - 64."""
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    n_blocks = 3
    p1 = n_blocks * EAGLE_LCM + mod_offset
    b1 = n_blocks * EAGLE_LCM - EAGLE_HASH  # inside block n_blocks - 1
    p2 = p1 + 500
    b2 = p2 // EAGLE_HASH * EAGLE_HASH - EAGLE_HASH  # inside block n_blocks

    hashes_p2 = _eagle_hashes(p2)
    hashes_p1 = hashes_p2[: p1 // EAGLE_HASH]
    store = _Store()

    turn1_sources = []
    for rank in range(EAGLE_TP):
        dbs1, pools1 = _eagle_databases(
            rank,
            lambda g, blk, r=rank: (
                (20 + blk) if g == EAGLE_ATTN else (80 + blk + r * 10)
            ),
        )
        turn1_sources.append(pools1)
        sender1 = KVCacheStoreSendingThread(
            store, _eagle_coord(), dbs1, EAGLE_LCM, rank, rank, EAGLE_TP,
            "kv_producer", threading.Event(),
            tp_sharded_groups=frozenset({EAGLE_STATE}),
        )
        job1 = ReqMeta(
            req_id=f"turn1-{mod_offset}-{rank}",
            token_len_chunk=n_blocks * EAGLE_LCM,
            block_ids=(list(range(1, n_blocks + 2)), [0, 0, 7]),
            block_hashes=hashes_p1,
            can_save=True,
            step_end=p1,
            num_prompt_tokens=p1,
            prefill_end_tokens=p1,
            state_blocks={EAGLE_STATE: {b1: 7}},
        )
        sender1.add_stored_request(job1)
        sender1._handle_request(job1)

    # Turn 2 continues Turn 1 past n_blocks * EAGLE_LCM, persisting full
    # attention block n_blocks - 1 and placing its own Mamba checkpoint at b2.
    for rank in range(EAGLE_TP):
        dbs2, _ = _eagle_databases(
            rank,
            lambda g, blk, r=rank: (
                (20 + blk) if g == EAGLE_ATTN else (90 + blk + r * 10)
            ),
        )
        sender2 = KVCacheStoreSendingThread(
            store, _eagle_coord(), dbs2, EAGLE_LCM, rank, rank, EAGLE_TP,
            "kv_producer", threading.Event(),
            tp_sharded_groups=frozenset({EAGLE_STATE}),
        )
        job2 = ReqMeta(
            req_id=f"turn2-{mod_offset}-{rank}",
            token_len_chunk=n_blocks * EAGLE_LCM,
            block_ids=(list(range(1, n_blocks + 3)), [0, 0, 0, 8]),
            block_hashes=hashes_p2,
            can_save=True,
            step_end=p2,
            num_prompt_tokens=p2,
            prefill_end_tokens=p2,
            state_blocks={EAGLE_STATE: {b2: 8}},
        )
        sender2.add_stored_request(job2)
        sender2._handle_request(job2)

    # Sanity check: full attention block n_blocks - 1 now exists, while no
    # Mamba state exists at n_blocks * EAGLE_LCM.
    full_last_hash = hashes_p1[n_blocks * EAGLE_LCM // EAGLE_HASH - 1]
    assert PoolKey(
        _eagle_metadata(EAGLE_ATTN), full_last_hash.hex()
    ).to_bytes() in store.objects
    for rank in range(EAGLE_TP):
        assert PoolKey(
            _eagle_metadata(EAGLE_STATE, rank), full_last_hash.hex()
        ).to_bytes() not in store.objects

    # Turn 3a: exact replay of Turn 1 (leading == assumed == n_blocks).
    store.probes.clear()
    assert _eagle_lookup(store, p1, hashes_p1) == b1
    assert len(store.probes) == 2

    # Turn 3b: short branch diverging after p1 (leading == assumed == n_blocks,
    # lookup_len % EAGLE_LCM != 0).
    p3_short = n_blocks * EAGLE_LCM + 200
    hashes_short = list(hashes_p1) + [
        BlockHash(hashlib.sha256(f"branch-short-{i}".encode()).digest())
        for i in range(p3_short // EAGLE_HASH - len(hashes_p1))
    ]
    store.probes.clear()
    assert _eagle_lookup(store, p3_short, hashes_short) == b1
    assert len(store.probes) == 2

    # Turn 3c: long branch diverging after p1 (leading == n_blocks < assumed).
    p3_long = (n_blocks + 1) * EAGLE_LCM + 200
    hashes_long = list(hashes_p1) + [
        BlockHash(hashlib.sha256(f"branch-long-{i}".encode()).digest())
        for i in range(p3_long // EAGLE_HASH - len(hashes_p1))
    ]
    store.probes.clear()
    assert _eagle_lookup(store, p3_long, hashes_long) == b1
    assert len(store.probes) == 3

    # Verify LOAD of b1 restores exact attention blocks 0..n_blocks-1 and Mamba.
    for rank in range(EAGLE_TP):
        dbs, pools = _eagle_databases(rank, lambda g, blk: 0)
        receiver = KVCacheStoreRecvingThread(
            store, _eagle_coord(), dbs, EAGLE_LCM, tp_rank=rank,
            ready_event=threading.Event(),
        )
        dest_attn = list(range(10, 10 + n_blocks))
        receiver.load_request_sync(ReqMeta(
            req_id=f"load-turn1-{mod_offset}-{rank}",
            token_len_chunk=b1,
            block_ids=(dest_attn, [9]),
            block_hashes=hashes_p1,
            load_spec=LoadSpec(0, b1, True, token_len=b1),
        ))
        assert receiver.get_and_clear_block_ids_with_load_errors() == set()

        def block(pool, block_id):
            return ctypes.string_at(
                ctypes.addressof(pool) + block_id * BYTES, BYTES
            )

        for i, block_id in enumerate(dest_attn):
            assert block(pools[EAGLE_ATTN], block_id) == block(
                turn1_sources[0][EAGLE_ATTN], i + 1
            )
        assert block(pools[EAGLE_STATE], 9) == block(
            turn1_sources[rank][EAGLE_STATE], 7
        )


def _save_eagle_turn(store, prompt_tokens, hashes, state_block_id, fill_offset):
    """Persist one legacy EAGLE turn across all TP ranks."""
    boundary = prompt_tokens // EAGLE_HASH * EAGLE_HASH - EAGLE_HASH
    aligned = prompt_tokens // EAGLE_LCM * EAGLE_LCM
    n_attn_blocks = (prompt_tokens + EAGLE_LCM - 1) // EAGLE_LCM
    sources = []
    for rank in range(EAGLE_TP):
        dbs, pools = _eagle_databases(
            rank,
            lambda g, blk, r=rank: (
                (fill_offset + blk) % 250 + 1
                if g == EAGLE_ATTN
                else (80 + fill_offset + blk + r * 10) % 250 + 1
            ),
        )
        sources.append(pools)
        sender = KVCacheStoreSendingThread(
            store, _eagle_coord(), dbs, EAGLE_LCM, rank, rank, EAGLE_TP,
            "kv_producer", threading.Event(),
            tp_sharded_groups=frozenset({EAGLE_STATE}),
        )
        job = ReqMeta(
            req_id=f"turn-{prompt_tokens}-{fill_offset}-{rank}",
            token_len_chunk=aligned,
            block_ids=(
                list(range(1, n_attn_blocks + 1)),
                [0] * n_attn_blocks + [state_block_id],
            ),
            block_hashes=hashes,
            can_save=True,
            step_end=prompt_tokens,
            num_prompt_tokens=prompt_tokens,
            prefill_end_tokens=prompt_tokens,
            state_blocks={EAGLE_STATE: {boundary: state_block_id}},
        )
        sender.add_stored_request(job)
        sender._handle_request(job)
    return boundary, sources


@needs_fine_grained
@pytest.mark.skipif(manager_api(), reason="legacy EAGLE drop-on-save contract")
def test_legacy_eagle_scheduler_caps_lookup_by_drop_unit(monkeypatch):
    """Legacy EAGLE engines drop the trailing unit on SAVE rather than inside
    coordinator.find_longest_cache_hit, so scheduler lookups must cap at the
    same EAGLE drop boundary to prevent a shorter prompt from reusing a longer
    prompt's block within one drop unit of the prompt end."""
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    client = MagicMock()
    monkeypatch.setattr(scheduler_module, "LookupKeyClient", lambda *_: client)
    monkeypatch.setattr(
        scheduler_module, "ensure_deterministic_block_hashing", lambda *_: None
    )

    def _build_scheduler(*, partial: bool, drop: bool, lookahead: int = 0):
        groups = _eagle_groups()
        kv_cfg = SimpleNamespace(
            kv_cache_groups=groups,
            transfer_groups=groups,
            cache_hit_alignment_tokens=EAGLE_HASH if partial else EAGLE_LCM,
        )
        vllm_cfg = SimpleNamespace(
            cache_config=SimpleNamespace(block_size=EAGLE_LCM),
            parallel_config=SimpleNamespace(decode_context_parallel_size=1),
            kv_transfer_config=SimpleNamespace(
                kv_role="kv_both", kv_connector_extra_config={"load_async": True}
            ),
            speculative_config=SimpleNamespace(use_eagle_block_drop=lambda: drop),
            num_hash_lookahead_tokens=lookahead,
        )
        monkeypatch.setattr(
            scheduler_module,
            "resolve_kv_cache_block_sizes",
            lambda *_: (EAGLE_LCM, EAGLE_HASH),
        )
        return DfkvStoreScheduler(vllm_cfg, kv_cfg)

    # Partial legacy EAGLE (align=64, drop_unit=64): matches core's
    # floor(num_tokens / 64) * 64 - 64 cap across all regimes.
    sched = _build_scheduler(partial=True, drop=True)
    client.lookup.return_value = (0, 0)
    for num_tokens, expected_lookup in [
        (128, 64),
        (1950, 1856),   # B2a: replay lands inside block 2 (no extra fallback RTT)
        (6404, 6336),   # Shorter than 6400 + 64 must not probe 6400
        (6463, 6336),
        (6464, 6400),
        (6474, 6400),
    ]:
        client.lookup.reset_mock()
        sched.get_num_new_matched_tokens(_request(num_tokens), 0)
        assert client.lookup.call_args.args[1] == expected_lookup

    # Prompts below 2 * drop_unit cannot have a safe hit: skip lookup RPC.
    for short_tokens in (63, 64, 65, 127):
        client.lookup.reset_mock()
        assert sched.get_num_new_matched_tokens(_request(short_tokens), 0) == (0, False)
        client.lookup.assert_not_called()

    # Non-partial legacy EAGLE (align=640, drop_unit=640).
    sched_coarse = _build_scheduler(partial=False, drop=True)
    for num_tokens, expected_lookup in [
        (1281, 640),    # Must not admit 1280 with only 1 token left
        (1919, 640),
        (1920, 1280),
    ]:
        client.lookup.reset_mock()
        sched_coarse.get_num_new_matched_tokens(_request(num_tokens), 0)
        assert client.lookup.call_args.args[1] == expected_lookup
    client.lookup.reset_mock()
    assert sched_coarse.get_num_new_matched_tokens(_request(641), 0) == (0, False)
    client.lookup.assert_not_called()

    # Disabled EAGLE drop or lookahead hashes keep the standard (N - 1) bound.
    for kwargs in (
        dict(partial=True, drop=False),
        dict(partial=True, drop=True, lookahead=1),
    ):
        sched_off = _build_scheduler(**kwargs)
        client.lookup.reset_mock()
        sched_off.get_num_new_matched_tokens(_request(6404), 0)
        assert client.lookup.call_args.args[1] == 6400

    # End-to-end: T1(6474) persists 6400; shorter T3(6404/6463) must not hit
    # 6400 via scheduler lookup, while T3(6474) hits 6400.
    store = _Store()
    hashes = _eagle_hashes(6474)
    boundary, _ = _save_eagle_turn(
        store, 6474, hashes, state_block_id=12, fill_offset=10
    )
    assert boundary == 6400

    groups = _eagle_groups()
    worker = SimpleNamespace(
        coord=_eagle_coord(partial=True, use_eagle=True),
        token_dbs=[
            SimpleNamespace(
                metadata=_eagle_metadata(g), block_size=group_block_size(group)
            )
            for g, group in enumerate(groups)
        ],
        client=store, tp_size=EAGLE_TP, num_kv_head=1, _kv_cache_groups=groups,
        _record_kv_connector_operation=lambda *a, **k: None,
    )
    client.lookup.side_effect = (
        lambda _rid, tlen, bh, **_: DfkvStoreWorker.lookup(worker, tlen, bh)
    )
    assert sched.get_num_new_matched_tokens(
        SimpleNamespace(
            request_id="short-6404", num_tokens=6404, num_prompt_tokens=6404,
            block_hashes=hashes[: 6404 // EAGLE_HASH], kv_transfer_params=None,
        ),
        0,
    ) == (0, False)
    assert sched.get_num_new_matched_tokens(
        SimpleNamespace(
            request_id="short-6463", num_tokens=6463, num_prompt_tokens=6463,
            block_hashes=hashes[: 6463 // EAGLE_HASH], kv_transfer_params=None,
        ),
        0,
    ) == (0, False)
    assert sched.get_num_new_matched_tokens(
        SimpleNamespace(
            request_id="replay-6474", num_tokens=6474, num_prompt_tokens=6474,
            block_hashes=hashes, kv_transfer_params=None,
        ),
        0,
    ) == (6400, True)


@needs_fine_grained
@pytest.mark.skipif(manager_api(), reason="legacy EAGLE drop-on-save contract")
def test_eagle_partial_multiturn_branch_and_partial_eviction_fallback(monkeypatch):
    """Covers live-audited multi-turn partial lookup cases:
    - B2b: ordinary non-[1..63] Turn 1 (3500, b1=3392) overwritten by Turn 2
      (4100, b2=4032), then branched at lookup_len=3840 (leading == assumed == 6).
    - Case C: 3-turn T1(3500)->T2(4100)->T3(5000) branched at 4500 with a
      10,000-token request (leading=7 < assumed=15), hitting T2's 4032.
    - Partial eviction: evicting T2's Mamba state while leaving its MLA tail
      falls back via Stage B to T1's earlier interior checkpoint 3392.
    - Short <640 prompt (320, b1=256) overwritten by Turn 2 (1000) still hits
      256 when queried across block 0 (whole=640, prev_block_start=0)."""
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    store = _Store()
    hashes_5000 = _eagle_hashes(5000)
    b1, _ = _save_eagle_turn(store, 3500, hashes_5000[: 3500 // EAGLE_HASH], 7, 10)
    b2, _ = _save_eagle_turn(store, 4100, hashes_5000[: 4100 // EAGLE_HASH], 8, 20)
    b3, _ = _save_eagle_turn(store, 5000, hashes_5000, 9, 30)
    assert (b1, b2, b3) == (3392, 4032, 4928)

    # B2b: lookup_len=3840 (exact multiple of 640, leading == assumed == 6).
    store.probes.clear()
    assert _eagle_lookup(store, 3904, hashes_5000[: 3904 // EAGLE_HASH]) == b1
    assert len(store.probes) == 2

    # Case C: 10,000-token request diverging at 4500 (leading=7 < assumed=15).
    shared_4500 = hashes_5000[: 4500 // EAGLE_HASH]
    hashes_branch = list(shared_4500) + [
        BlockHash(hashlib.sha256(f"case-c-branch-{i}".encode()).digest())
        for i in range(10000 // EAGLE_HASH - len(shared_4500))
    ]
    store.probes.clear()
    assert _eagle_lookup(store, 10000, hashes_branch) == b2
    assert len(store.probes) == 3

    # Evict T2's Mamba state (keep its MLA partial tail): Stage B must still
    # find T1's earlier interior checkpoint b1=3392.
    b2_hash = hashes_5000[b2 // EAGLE_HASH - 1]
    for rank in range(EAGLE_TP):
        store.objects.pop(
            PoolKey(_eagle_metadata(EAGLE_STATE, rank), b2_hash.hex()).to_bytes()
        )
    store.probes.clear()
    assert _eagle_lookup(store, 10000, hashes_branch) == b1
    assert len(store.probes) == 4

    # Short prompt < 640 (T1=320, b1=256) overwritten by T2=1000 (full block 0).
    short_store = _Store()
    hashes_1000 = _eagle_hashes(1000)
    short_b1, _ = _save_eagle_turn(
        short_store, 320, hashes_1000[: 320 // EAGLE_HASH], 4, 40
    )
    short_b2, _ = _save_eagle_turn(short_store, 1000, hashes_1000, 5, 50)
    assert (short_b1, short_b2) == (256, 896)
    hashes_short_branch = list(hashes_1000[: 640 // EAGLE_HASH]) + [
        BlockHash(hashlib.sha256(f"short-br-{i}".encode()).digest())
        for i in range(4)
    ]
    short_store.probes.clear()
    assert _eagle_lookup(short_store, 720, hashes_short_branch) == 256
    assert len(short_store.probes) == 2


@needs_fine_grained
def test_lookup_probes_shorter_attention_group_tail_inside_its_full_block():
    """With multiple attention groups of different block sizes (e.g. 640 and
    128), an interior boundary of the coarser group can lie strictly inside a
    full block of the finer group; lookup_partial must probe that finer group's
    partial object so resolve_hit and LOAD both succeed."""
    hbs, fine_bs, coarse_bs, lcm = 64, 128, 640, 640
    coarse_spec = mla_attention_spec(
        block_size=coarse_bs, num_kv_heads=1, head_size=1, dtype=torch.uint8,
    )
    fine_spec = full_attention_spec(
        block_size=fine_bs, num_kv_heads=1, head_size=1, dtype=torch.uint8,
    )
    state_spec = mamba_spec(
        block_size=lcm, shapes=((16,),), dtypes=(torch.uint8,),
        mamba_cache_mode="align",
    )
    groups = [
        cache_group(["coarse"], coarse_spec),
        cache_group(["fine"], fine_spec),
        cache_group(["mamba"], state_spec),
    ]
    coord = DfkvStoreCoordinator(groups, lcm, hbs, enable_partial_hash_hits=True)
    hashes = [
        BlockHash(hashlib.sha256(f"hetero-{i}".encode()).digest())
        for i in range(4000 // hbs)
    ]
    coarse_view = coord.block_hashes_for_group(hashes, groups[0])
    fine_view = coord.block_hashes_for_group(hashes, groups[1])

    def _meta(g):
        return KeyMetadata(
            model_name="hetero", dp_size=1, dp_rank=-1, tp_size=1,
            tp_rank=0 if g == 2 else -1, pcp_size=1, pcp_rank=0,
            dcp_size=1, dcp_rank=0, pp_size=1, pp_rank=0,
            group_id=g, pool_name="mamba" if g == 2 else "kv",
        )

    store = _Store()
    boundary = 3264  # inside coarse block 5 [3200, 3840) and fine block 25 [3200, 3328)
    for i in range(5):
        store.objects[PoolKey(_meta(0), coarse_view[i].hex()).to_bytes()] = b"x"
    for i in range(26):  # fine full blocks reach 3328 > 3264
        store.objects[PoolKey(_meta(1), fine_view[i].hex()).to_bytes()] = b"x"
    bh = hashes[boundary // hbs - 1].hex()
    for g in (0, 1, 2):
        store.objects[PoolKey(_meta(g), bh).to_bytes()] = b"x"

    worker = SimpleNamespace(
        coord=coord,
        token_dbs=[
            SimpleNamespace(metadata=_meta(g), block_size=group_block_size(grp))
            for g, grp in enumerate(groups)
        ],
        client=store, tp_size=1, num_kv_head=1, _kv_cache_groups=groups,
        _record_kv_connector_operation=lambda *a, **k: None,
    )
    # Probe 1 (leading == assumed: coarse=5, fine=26).
    assert DfkvStoreWorker.lookup(worker, 3328, hashes)[0] == boundary
    assert len(store.probes) == 1
    # Probe 2 (leading < assumed: coarse=5 < 6, fine=26 < 31).
    store.probes.clear()
    assert DfkvStoreWorker.lookup(worker, 3968, hashes)[0] == boundary
    assert len(store.probes) == 2

    # Reverse direction: coarse full blocks (0..4 -> 3200) exceed fine full
    # blocks (0..23 -> 3072), with checkpoint at 3136 inside coarse block 4.
    rev_store = _Store()
    rev_boundary = 3136
    for i in range(5):
        rev_store.objects[PoolKey(_meta(0), coarse_view[i].hex()).to_bytes()] = b"x"
    for i in range(24):
        rev_store.objects[PoolKey(_meta(1), fine_view[i].hex()).to_bytes()] = b"x"
    rev_bh = hashes[rev_boundary // hbs - 1].hex()
    for g in (0, 1, 2):
        rev_store.objects[PoolKey(_meta(g), rev_bh).to_bytes()] = b"x"
    worker.client = rev_store
    assert DfkvStoreWorker.lookup(worker, 3968, hashes)[0] == rev_boundary
    assert len(rev_store.probes) == 2
