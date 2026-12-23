"""Regression tests for non-cacheable KV groups across multi-step SAVEs."""

import logging
import threading
import types
import unittest

try:
    from dfkv_vllm.data import ChunkedTokenDatabase, KeyMetadata, ReqMeta
    from dfkv_vllm.worker import KVCacheStoreSendingThread, KVTransferThread
    from vllm.v1.core.kv_cache_utils import BlockHash

    HAVE_VLLM = True
except ImportError:  # pragma: no cover - vllm not installed
    HAVE_VLLM = False
    KVTransferThread = object  # type: ignore[assignment,misc]


class _FakeClient:
    def __init__(self) -> None:
        self.exist_calls: list[list[bytes]] = []
        self.put_calls: list[list[bytes]] = []

    def batch_exist(self, keys, **_kwargs):
        self.exist_calls.append(list(keys))
        return [0] * len(keys)

    def batch_put_sg(self, keys, _ptrs, _sizes, **_kwargs):
        self.put_calls.append(list(keys))
        return [0] * len(keys)


def _metadata(group_id: int) -> KeyMetadata:
    return KeyMetadata(
        model_name="deepseek-v4.1-flash",
        dp_size=1,
        dp_rank=0,
        tp_size=8,
        tp_rank=-1,
        pcp_size=1,
        pcp_rank=0,
        dcp_size=1,
        dcp_rank=0,
        pp_size=1,
        pp_rank=0,
        group_id=group_id,
    )


@unittest.skipUnless(HAVE_VLLM, "requires vllm (dfkv_vllm.worker imports it)")
class NonCacheableGroupSaveTest(unittest.TestCase):
    def test_multistep_save_skips_noncacheable_small_block_group(self):
        """A non-cacheable group with block_size < hash_block_size (such as
        DeepSeek-V4.1's CircularBufferSpec with block_size=8 while cacheable
        groups have hash_block_size=32) must never advance _saved_upto or
        call db.chunk_hash() on subsequent chunked-prefill steps.
        """
        cacheable_db = ChunkedTokenDatabase(
            _metadata(group_id=0),
            block_size=64,
            hash_block_size=32,
            cacheable=True,
        )
        cacheable_db.set_seg_layout([(0x10000, 4096, 4096)])

        circular_db = ChunkedTokenDatabase(
            _metadata(group_id=1),
            block_size=8,
            hash_block_size=32,
            cacheable=False,
        )

        coord = types.SimpleNamespace(
            lcm_block_size=64,
            enable_partial_hash_hits=False,
            store_mask=lambda token_len, **_kw: ([True] * (token_len // 64), []),
        )
        client = _FakeClient()
        sender = KVCacheStoreSendingThread(
            client=client,
            coord=coord,
            token_databases=[cacheable_db, circular_db],
            block_size=64,
            tp_rank=0,
            stripe_idx=0,
            stripe_step=1,
            kv_role="kv_both",
            ready_event=threading.Event(),
        )

        hashes = [BlockHash(bytes([i + 1]) * 32) for i in range(4)]

        step1 = ReqMeta(
            req_id="req-1",
            token_len_chunk=64,
            block_ids=([1, 2], [1]),
            block_hashes=hashes[:2],
            can_save=True,
        )
        sender.add_stored_request(step1)
        sender._handle_request(step1)

        self.assertEqual(len(client.put_calls), 1)
        self.assertEqual(len(client.put_calls[0]), 1)
        self.assertEqual(sender._saved_marks(step1), {0: 64})

        # Second chunked-prefill step: saved_marks[0]=64 skips chunk 0 of
        # group 0, while group 1 (cacheable=False, block_size=8 < 32) must
        # not enter the skip/chunk_hash path.
        step2 = ReqMeta(
            req_id="req-1",
            token_len_chunk=128,
            block_ids=([1, 2], [1]),
            block_hashes=hashes,
            can_save=True,
        )
        sender.add_stored_request(step2)
        sender._handle_request(step2)

        self.assertEqual(len(client.put_calls), 2)
        self.assertEqual(len(client.put_calls[1]), 1)
        self.assertNotEqual(client.put_calls[0][0], client.put_calls[1][0])
        self.assertEqual(sender._saved_marks(step2), {0: 128})

    def test_serve_logs_exception_type_and_traceback_for_empty_assertion(self):
        class _FailingThread(KVTransferThread):
            def _handle_request(self, req_meta):
                assert False  # empty AssertionError message

        transfer = _FailingThread(
            client=None,
            token_databases=[],
            block_size=16,
            tp_rank=0,
            ready_event=threading.Event(),
            name="FailingTransferThread",
        )
        with self.assertLogs("dfkv_vllm.worker", level=logging.ERROR) as cm:
            transfer.start()
            transfer.add_request(types.SimpleNamespace(req_id="boom"))
            transfer.stop(cancel_pending=False)

        joined = "\n".join(cm.output)
        self.assertIn("AssertionError", joined)
        self.assertIn("Traceback (most recent call last):", joined)


if __name__ == "__main__":
    unittest.main()
