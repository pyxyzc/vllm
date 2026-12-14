# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections import Counter
from concurrent.futures import Future
from contextlib import nullcontext, suppress
from functools import partial
from itertools import count
from math import ceil
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.fixture
def od_worker_module():
    pytest.importorskip("acl")
    pytest.importorskip("torch_npu")
    from vllm.distributed.kv_transfer.kv_connector.v1.od_kv_storage import worker

    return worker


def _mock_worker(module, monkeypatch, group_size, layer_count):
    monkeypatch.setattr(module, "G_PREFIX_LOAD_LAYER_GROUP_SIZE", group_size)
    monkeypatch.setattr(
        module, "get_module", lambda: SimpleNamespace(stream=lambda _: nullcontext())
    )
    worker = module.OdKvStorageConnectorWorker.__new__(
        module.OdKvStorageConnectorWorker
    )
    worker._kv_role = "kv_both"
    worker._device_type = "npu"
    worker._use_mla = False
    worker._tp_rank = 1
    worker._start_layer = 5
    worker._end_layer = worker._start_layer + layer_count
    worker._kv_cache_layer_num = layer_count
    worker._physical_key_block_size = module.G_STORAGE_ACCEPTABLE_LENGTH + 17
    worker._physical_val_block_size = 37
    worker._block_one_layer_len = (
        worker._physical_key_block_size + worker._physical_val_block_size
    )
    worker._storage_block_one_layer_len = 2 * worker._block_one_layer_len
    worker._prefix_io_stream = object()
    worker._prefix_io_stream_id = 13
    worker._load_wait_stream_id = 14
    worker._io_seq = 0
    worker._load_failure_block_ids = set()
    io_ids = count()
    storage = worker._storage_interface = Mock()
    storage._str_to_int_id.side_effect = lambda _: next(io_ids)
    storage.batch_get_block_key.side_effect = lambda hashes: [
        f"key:{block_hash}" for block_hash in hashes
    ]
    worker._init_xds_layout()
    return worker


@pytest.mark.parametrize(
    ("group_size", "block_count", "fail_second_submission"),
    [
        pytest.param(3, 1, False, id="merged"),
        pytest.param(5, 342, False, id="split"),
        pytest.param(5, 342, True, id="partial-submit-failure"),
    ],
)
def test_grouped_prefix_gets_wait_before_submitting_next_group(
    od_worker_module, monkeypatch, group_size, block_count, fail_second_submission
):
    from vllm.distributed.kv_transfer.kv_connector.v1.od_kv_storage.common import (
        OdKvStorageConnectorMetadata,
        PrefixMeta,
    )

    module = od_worker_module
    worker = _mock_worker(module, monkeypatch, group_size, group_size + 2)
    storage = worker._storage_interface

    class SubmitError(RuntimeError):
        pass

    def enqueue(func, *args):
        # Run inline while preserving TaskQueue's exception boundary.
        with suppress(SubmitError):
            func(*args)

    worker._async_layer_load_task_queue = SimpleNamespace(enqueue=enqueue)

    events = []
    transfers = Counter()
    pending = {}

    def descriptors(get_field):
        fields = (
            "mr_id_list",
            "block_hash_list",
            "hbm_addr_list",
            "storage_offset_list",
            "length_list",
            "block_key_list",
        )
        return list(zip(*(get_field(field) for field in fields), strict=True))

    def submit(**kwargs):
        if fail_second_submission and events == ["get"]:
            raise SubmitError("second GET submission failed")
        req_id = kwargs["req_id"]
        submitted = descriptors(kwargs.__getitem__)
        assert 0 < len(submitted) <= module.G_BATCH_IO_ACCEPTABLE_LENGTH
        assert req_id not in pending
        events.append("get")
        pending[req_id] = len(submitted)
        transfers.update(submitted)
        return 0

    def wait(req_id, output_len, *_args, **_kwargs):
        assert pending.pop(req_id) == output_len
        events.append("wait")
        return 0, [0] * output_len

    storage.xds_get.side_effect = submit
    storage.xds_wait.side_effect = wait

    first_layer = worker._start_layer
    next_group = first_layer + group_size
    layer_end = first_layer + worker._kv_cache_layer_num
    hashes = list(range(1000, 1000 + block_count))
    block_ids = list(range(1, 1 + block_count))
    blocks = (hashes, block_ids)
    metadata = OdKvStorageConnectorMetadata(
        request_meta={"r": PrefixMeta(blocks, ([], []), blocks, is_last_chunk=False)}
    )

    slices = worker.prepare_xds_input(hashes, block_ids)

    def expected_descriptors(layers):
        return Counter(
            descriptor
            for layer_idx in layers
            for transfer in worker._xds_input(slices, layer_idx, "test", 0, 0)
            for descriptor in descriptors(partial(getattr, transfer))
        )

    def wait_for_layer(layer_idx):
        worker.wait_for_layer_load(f"model.layers.{layer_idx}.self_attn")

    worker.start_load_kv(None, metadata)
    if fail_second_submission:
        assert events == ["get"]
        with pytest.raises(SubmitError, match="second GET submission failed"):
            wait_for_layer(first_layer)
        assert events == ["get", "wait"]
        assert not pending
        return

    first_group_calls = len(pending)
    first_group = expected_descriptors(range(first_layer, next_group))
    assert first_group_calls == ceil(
        first_group.total() / module.G_BATCH_IO_ACCEPTABLE_LENGTH
    )
    assert events == ["get"] * first_group_calls
    assert transfers == first_group

    wait_for_layer(first_layer)
    tail_group_calls = len(pending)
    assert tail_group_calls > 0
    assert events == (
        ["get"] * first_group_calls
        + ["wait"] * first_group_calls
        + ["get"] * tail_group_calls
    )
    assert transfers == expected_descriptors(range(first_layer, layer_end))

    wait_for_layer(first_layer)
    for layer_idx in range(first_layer + 1, next_group):
        wait_for_layer(layer_idx)
    assert len(events) == 2 * first_group_calls + tail_group_calls

    wait_for_layer(next_group)
    assert events[-tail_group_calls:] == ["wait"] * tail_group_calls
    assert not pending
    wait_for_layer(next_group + 1)
    assert len(events) == 2 * (first_group_calls + tail_group_calls)


@pytest.mark.parametrize(
    ("block_count", "mooncake", "failed_put"),
    [
        pytest.param(1, False, False, id="read"),
        pytest.param(100, False, False, id="split"),
        pytest.param(0, False, False, id="already-local"),
        pytest.param(1, True, False, id="mooncake"),
        pytest.param(1, True, True, id="mooncake-failed-put"),
    ],
)
def test_grouped_pd_gets_follow_producer_readiness(
    od_worker_module, monkeypatch, block_count, mooncake, failed_put
):
    from vllm.distributed.kv_transfer.kv_connector.v1.od_kv_storage.common import (
        PdDisaggReqMeta,
        PdDisaggRequest,
        PdDisaggResponse,
    )

    module = od_worker_module
    worker = _mock_worker(module, monkeypatch, group_size=3, layer_count=6)
    worker._kv_role = "kv_consumer"
    worker._enable_failure_escape = mooncake
    worker._req_send_finish_set = set()
    worker._pd_async_load_stream = [object()]
    worker._pd_async_load_stream_id = [17]
    resources = {}
    worker._recv_pd_resource_tracker = SimpleNamespace(request_resources=resources)
    meta = PdDisaggReqMeta(
        local_block_ids=list(range(4, 4 + block_count)),
        remote_block_hashes=list(range(123, 123 + block_count)),
        remote_engine_id=12,
        remote_host="localhost",
        remote_port=1234,
        remote_complete_layer_num=11,
        transfer_id="p-req",
        remote_bootstrap_addr="",
    )
    events = []
    requests = []
    pending = {}
    wait_counts = {}
    ready_layer = worker._start_layer

    def send(payload):
        request = PdDisaggRequest.from_bytes(payload)
        assert not pending
        assert not wait_counts
        if request.req_id:
            assert request.req_id == ["d-req"]
            assert request.transfer_id == ["p-req"]
            (cursor,) = request.layer_id
            requests.append(cursor)
            events.append(("query", cursor))
        else:
            assert request.req_id == request.transfer_id == request.layer_id == []
            assert resources["d-req"].local_complete_layer_num == worker._end_layer
            events.append(("query", None))

    def recv():
        nonlocal ready_layer
        if events[-1] == ("query", None):
            return PdDisaggResponse([], [], [], []).to_bytes()
        cursor = requests[-1]
        ready_layer = {5: 7, 7: 11}[cursor]
        failures = [
            [-1] if failed_put and layer == 5 else []
            for layer in range(cursor, ready_layer)
        ]
        return PdDisaggResponse(
            ["d-req"],
            ["p-req"],
            [ready_layer],
            [failures],
        ).to_bytes()

    def open_socket(socket_type, path):
        assert socket_type == module.zmq.REQ
        assert path == "tcp://localhost:1234"
        return nullcontext(SimpleNamespace(send=send, recv=recv))

    zmq_context = Mock(side_effect=open_socket)
    monkeypatch.setattr(module, "zmq_ctx", zmq_context)

    def submit(**kwargs):
        layers = tuple(
            worker._start_layer + mr_id // 2 for mr_id in kwargs["mr_id_list"]
        )
        assert all(layer < ready_layer for layer in layers)
        assert len(layers) == len(kwargs["block_hash_list"])
        assert 0 < len(layers) <= module.G_BATCH_IO_ACCEPTABLE_LENGTH
        assert set(kwargs["block_hash_list"]).issubset(meta.remote_block_hashes)
        events.append(("get", tuple(dict.fromkeys(layers))))
        pending[kwargs["req_id"]] = len(layers)
        return 0

    def finish_wait(item):
        io_list, future = item
        count = 0
        for io in io_list:
            assert pending.pop(io.io_id) == io.io_num
            count += io.io_num
        wait_counts[future] = count
        future.set_result(set())

    def start_fallback(pulls):
        pull = pulls[meta.remote_engine_id]["d-req"]
        assert pull.local_block_ids == [[4]]
        events.append(("mooncake", tuple(pull.layer_idxs)))

    class ObservedFuture(Future):
        def result(self, timeout=None):
            events.append(("wait", wait_counts.pop(self)))
            return super().result(timeout)

    monkeypatch.setattr(module, "Future", ObservedFuture)
    worker._storage_interface.xds_get.side_effect = submit
    worker._mooncake_plugin = SimpleNamespace(start_load_kv=start_fallback)
    wait_queue = SimpleNamespace(put=finish_wait)
    worker._read_blocks("tcp://localhost:1234", [("d-req", meta)], 0, wait_queue, 42)

    assert zmq_context.call_count == 3
    assert requests == [5, 7]
    assert not pending
    assert not wait_counts
    assert resources["d-req"].local_complete_layer_num == worker._end_layer
    if mooncake:
        assert events == [
            ("query", 5),
            ("get", (6,) if failed_put else (5, 6)),
            ("mooncake", (5, 6)),
            ("wait", 3 if failed_put else 6),
            ("query", 7),
            ("get", (7, 8, 9, 10)),
            ("mooncake", (7, 8, 9, 10)),
            ("wait", 12),
            ("query", None),
        ]
    elif block_count == 1:
        assert events == [
            ("query", 5),
            ("get", (5, 6)),
            ("wait", 6),
            ("query", 7),
            ("get", (7, 8, 9, 10)),
            ("wait", 12),
            ("query", None),
        ]
    elif block_count:
        # Four ready layers with three fragments per block split 1200
        # descriptors across two GETs in the same round.
        assert events == [
            ("query", 5),
            ("get", (5, 6)),
            ("wait", 600),
            ("query", 7),
            ("get", (7, 8, 9, 10)),
            ("get", (10,)),
            ("wait", 1024),
            ("wait", 176),
            ("query", None),
        ]
    else:
        assert events == [("query", 5), ("query", 7), ("query", None)]

    assert worker.get_finished(set()) == (set(), {"d-req"})
    assert worker.get_finished(set()) == (set(), set())
    assert not worker.get_block_ids_with_load_errors()
