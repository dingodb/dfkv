# SPDX-License-Identifier: Apache-2.0
"""Regression tests for vLLM worker sync CUDA fence, preemption resume, and
scheduler prefix clamping."""

from __future__ import annotations

import os
import queue
import sys
import threading
import types
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(
    0, os.path.join(os.path.dirname(__file__), "..", "..", "common", "src")
)


def _ensure_stubs() -> None:
    if "zmq" not in sys.modules:
        zmq = types.ModuleType("zmq")
        zmq.Context = object
        zmq.Socket = object
        zmq.Poller = object
        zmq.POLLIN = 1
        zmq.REQ = 3
        zmq.REP = 4
        zmq.ROUTER = 6
        zmq.DEALER = 5
        zmq.LINGER = 17
        zmq.RCVTIMEO = 27
        zmq.SNDTIMEO = 28
        zmq.Again = TimeoutError
        zmq.ZMQError = RuntimeError
        sys.modules["zmq"] = zmq
    if "msgspec" not in sys.modules:
        msgspec = types.ModuleType("msgspec")
        msgspec.Struct = object
        msgspec.msgpack = types.SimpleNamespace(
            Encoder=object, Decoder=object, encode=lambda x: b"", decode=lambda x: None
        )
        sys.modules["msgspec"] = msgspec
    if "torch" not in sys.modules:
        torch = types.ModuleType("torch")
        torch.cuda = types.SimpleNamespace(
            is_available=lambda: False,
            synchronize=lambda device=None: None,
            current_device=lambda: 0,
            Event=object,
        )
        torch.Tensor = object
        torch.dtype = object
        torch.device = object
        torch.uint8 = "uint8"
        torch.bfloat16 = "bfloat16"
        torch.float16 = "float16"
        torch.float32 = "float32"
        sys.modules["torch"] = torch
    if "vllm" not in sys.modules:
        for mod_name in (
            "vllm",
            "vllm.config",
            "vllm.envs",
            "vllm.distributed",
            "vllm.distributed.kv_events",
            "vllm.distributed.parallel_state",
            "vllm.distributed.kv_transfer",
            "vllm.distributed.kv_transfer.kv_connector",
            "vllm.distributed.kv_transfer.kv_connector.v1",
            "vllm.distributed.kv_transfer.kv_connector.v1.base",
            "vllm.distributed.kv_transfer.kv_connector.v1.metrics",
            "vllm.logger",
            "vllm.utils",
            "vllm.utils.math_utils",
            "vllm.utils.network_utils",
            "vllm.v1",
            "vllm.v1.core",
            "vllm.v1.core.block_pool",
            "vllm.v1.core.kv_cache_manager",
            "vllm.v1.core.kv_cache_utils",
            "vllm.v1.core.sched",
            "vllm.v1.core.sched.output",
            "vllm.v1.outputs",
            "vllm.v1.request",
            "vllm.v1.kv_cache_interface",
        ):
            if mod_name not in sys.modules:
                m = types.ModuleType(mod_name)
                m.__path__ = []
                m.__getattr__ = lambda name, _m=mod_name: type(name, (), {})
                sys.modules[mod_name] = m
                if "." in mod_name:
                    parent, attr = mod_name.rsplit(".", 1)
                    if parent in sys.modules:
                        setattr(sys.modules[parent], attr, m)
        import dataclasses
        import logging

        @dataclasses.dataclass
        class _KVConnectorOutput:
            finished_sending: object = None
            finished_recving: object = None
            failed_recving: object = None

        sys.modules["vllm.v1.outputs"].KVConnectorOutput = _KVConnectorOutput
        sys.modules["vllm.logger"].init_logger = lambda name: logging.getLogger(name)
        sys.modules["vllm.config"].VllmConfig = object
        sys.modules["vllm.v1.request"].Request = object
        sys.modules["vllm.v1.core.block_pool"].BlockPool = object
        sys.modules["vllm.v1.core.kv_cache_utils"].KVCacheBlocks = object
        sys.modules["vllm.v1.core.kv_cache_utils"].BlockHash = bytes
        sys.modules["vllm.v1.core.kv_cache_utils"].maybe_convert_block_hash = lambda x: x
        sys.modules["vllm.v1.core.kv_cache_utils"].resolve_kv_cache_block_sizes = lambda *a, **k: []
        sys.modules["vllm.v1.kv_cache_interface"].KVCacheConfig = object
        sys.modules["vllm.v1.kv_cache_interface"].AttentionSpec = type("AttentionSpec", (), {})
        sys.modules["vllm.v1.kv_cache_interface"].MLAAttentionSpec = type("MLAAttentionSpec", (), {})
        sys.modules["vllm.v1.kv_cache_interface"].KVCacheSpec = type("KVCacheSpec", (), {})
        sys.modules["vllm.v1.kv_cache_interface"].MambaSpec = type("MambaSpec", (), {})
        sys.modules["vllm.v1.kv_cache_interface"].FullAttentionSpec = type("FullAttentionSpec", (), {})
        sys.modules["vllm.v1.kv_cache_interface"].SlidingWindowSpec = type("SlidingWindowSpec", (), {})
        sys.modules["vllm.utils.math_utils"].cdiv = lambda a, b: (a + b - 1) // b
        sys.modules["vllm.utils.network_utils"].make_zmq_path = lambda *a, **k: ""
        sys.modules["vllm.utils.network_utils"].make_zmq_socket = lambda *a, **k: None
        sys.modules["vllm.distributed.parallel_state"].get_tp_group = lambda: None
        sys.modules["vllm.distributed.parallel_state"].get_world_group = lambda: None
        sys.modules["vllm.distributed.parallel_state"].get_tensor_model_parallel_rank = lambda: 0
        sys.modules["vllm.distributed.parallel_state"].get_tensor_model_parallel_world_size = lambda: 1
        sys.modules["vllm.distributed.parallel_state"].get_pp_group = lambda: None
        sys.modules["vllm.distributed.parallel_state"].get_pcp_group = lambda: None
        sys.modules["vllm.distributed.parallel_state"].get_dcp_group = lambda: None
        for fn_name in (
            "get_dcp_group",
            "get_pcp_group",
            "get_pp_group",
            "get_tp_group",
            "get_world_group",
            "get_tensor_model_parallel_rank",
            "get_tensor_model_parallel_world_size",
        ):
            setattr(
                sys.modules["vllm.distributed"],
                fn_name,
                getattr(sys.modules["vllm.distributed.parallel_state"], fn_name),
            )
        sys.modules["vllm.distributed.kv_events"].BlockStored = object
        sys.modules["vllm.distributed.kv_events"].KVCacheEvent = object
        sys.modules["vllm.distributed"].ensure_kv_transfer_initialized = lambda *a, **k: None
        sys.modules[
            "vllm.distributed.kv_transfer.kv_connector.v1.base"
        ].KVConnectorMetadata = object
        sys.modules[
            "vllm.distributed.kv_transfer.kv_connector.v1.base"
        ].KVConnectorBase_V1 = type(
            "KVConnectorBase_V1", (), {"get_transfer_results": lambda self, finished_req_ids: None}
        )
        sys.modules[
            "vllm.distributed.kv_transfer.kv_connector.v1.base"
        ].KVConnectorTransferResults = _KVConnectorOutput
        sys.modules[
            "vllm.distributed.kv_transfer.kv_connector.v1.base"
        ].KVConnectorWorkerMetadata = type(
            "KVConnectorWorkerMetadata", (), {"aggregate": lambda self, other: None}
        )


_ensure_stubs()

import torch  # noqa: E402
from dfkv_vllm.worker import (  # noqa: E402
    KVCacheStoreRecvingThread,
    _ReceiveRequestState,
)
from dfkv_vllm.scheduler import DfkvStoreScheduler  # noqa: E402


def _make_recv_thread(*, request_level_loads: bool = False):
    t = KVCacheStoreRecvingThread.__new__(KVCacheStoreRecvingThread)
    threading.Thread.__init__(t, name="test-recv")
    t.request_level_loads = request_level_loads
    t._stop_lock = threading.Lock()
    t._accepting = True
    t._request_states_lock = threading.Lock()
    t._request_states = {}
    t.done_task_lock = threading.Lock()
    t.finished_requests = set()
    t._failed_requests = set()
    t._invalid_block_ids_lock = threading.Lock()
    t._failed_load_requests = []
    t.request_queue = queue.Queue(maxsize=16)
    t._record_pool_sample = lambda *a, **k: None
    t._cuda_device = "cuda:0"
    return t


class WorkerSyncAndPreemptionTest(unittest.TestCase):
    def test_load_request_sync_synchronizes_cuda_without_request_level_loads(self):
        t = _make_recv_thread(request_level_loads=False)
        events = []
        orig_sync = torch.cuda.synchronize
        torch.cuda.synchronize = lambda dev=None: events.append(("sync", dev))
        t._handle_request = lambda req: events.append(("handle", req.req_id))
        try:
            t.load_request_sync(types.SimpleNamespace(req_id="r1"))
        finally:
            torch.cuda.synchronize = orig_sync
        self.assertEqual(events, [("sync", "cuda:0"), ("handle", "r1")])

    def test_resumed_load_not_shadowed_by_preempted_terminal_state_async(self):
        t = _make_recv_thread(request_level_loads=True)
        req1 = types.SimpleNamespace(req_id="r1")
        self.assertTrue(t.add_request(req1))
        # Preemption cancels the queued request -> terminal + finished_requests.
        t.cancel_requests({"r1"}, wait=True, fail_closed=False)
        self.assertIn("r1", t.finished_requests)
        # Same-step discard + resumed add_request must enqueue and NOT report
        # the stale cancelled load as complete.
        t.discard_terminal_requests({"r1"})
        req2 = types.SimpleNamespace(req_id="r1")
        self.assertTrue(t.add_request(req2))
        finished, failed = t.get_and_clear_receive_results()
        self.assertEqual(finished, set())
        self.assertEqual(failed, set())
        self.assertEqual(t._request_states["r1"].phase, "queued")

    def test_add_request_replaces_stale_terminal_state_even_without_discard(self):
        t = _make_recv_thread(request_level_loads=True)
        req1 = types.SimpleNamespace(req_id="r2")
        state = _ReceiveRequestState(request=req1)
        t._request_states["r2"] = state
        with t._request_states_lock:
            t._terminalize_locked(state, failed=False)
        self.assertIn("r2", t.finished_requests)
        # A new load for the same req_id arriving before get_and_clear must
        # replace the terminal state and clear the stale finished entry.
        req2 = types.SimpleNamespace(req_id="r2")
        self.assertTrue(t.add_request(req2))
        finished, failed = t.get_and_clear_receive_results()
        self.assertEqual(finished, set())
        self.assertEqual(failed, set())
        self.assertEqual(t._request_states["r2"].phase, "queued")

    def test_load_request_sync_replaces_stale_terminal_state(self):
        t = _make_recv_thread(request_level_loads=True)
        req1 = types.SimpleNamespace(req_id="r3")
        state = _ReceiveRequestState(request=req1)
        t._request_states["r3"] = state
        with t._request_states_lock:
            t._terminalize_locked(state, failed=False)
        handled = []
        orig_sync = torch.cuda.synchronize
        torch.cuda.synchronize = lambda dev=None: None
        t._handle_request = lambda req: handled.append(req.req_id)
        try:
            t.load_request_sync(types.SimpleNamespace(req_id="r3"))
        finally:
            torch.cuda.synchronize = orig_sync
        self.assertEqual(handled, ["r3"])

    def test_scheduler_clamps_token_len_using_hash_block_size(self):
        sched = DfkvStoreScheduler.__new__(DfkvStoreScheduler)
        sched._partial_hash_hits = False
        sched._hash_block_size = 16
        sched._block_size = 64
        sched._manager_groups = True
        sched._num_hash_lookahead_tokens = 0
        sched._retention = {}
        sched._failed_load_req_ids = set()
        sched.load_specs = {}
        sched.load_async = False
        sched.lookup_async = False
        sched.kv_role = "kv_both"
        seen_token_lens = []

        def fake_lookup(req, token_len, *args, **kw):
            seen_token_lens.append(token_len)
            return (0, 0)

        sched.client = types.SimpleNamespace(
            discard=lambda _rid: None,
            lookup=fake_lookup,
        )
        # 5 hash blocks * 16 = 80 hashed tokens -> aligned to 64 = 64 tokens
        # (old buggy formula used 5 * 64 = 320, failing to clamp 256 to 64).
        req = types.SimpleNamespace(
            request_id="req-clamp",
            num_tokens=260,
            block_hashes=[b"h"] * 5,
            skip_reading_external_kv=False,
        )
        sched.get_num_new_matched_tokens(req, num_computed_tokens=0)
        self.assertEqual(seen_token_lens, [64])


if __name__ == "__main__":
    unittest.main()
