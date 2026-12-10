# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections import defaultdict
from contextlib import nullcontext
from itertools import count
from threading import Lock
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.fixture
def od_modules():
    pytest.importorskip("acl")
    pytest.importorskip("torch_npu")
    from vllm.distributed.kv_transfer.kv_connector.v1.od_kv_storage import (
        common,
        scheduler,
        worker,
    )

    return common, scheduler, worker


def test_pd_early_response_releases_only_after_final_ack(od_modules, monkeypatch):
    common, _, module = od_modules
    worker = module.OdKvStorageConnectorWorker.__new__(
        module.OdKvStorageConnectorWorker
    )
    worker._kv_role = "kv_producer"
    worker._start_layer = 3
    worker._end_layer = worker._total_num_hidden_layers = 10
    worker._shared_memory = [0]
    worker._tp_rank = 0
    worker._dp_rank = 0
    worker._scheduler_host = "localhost"
    worker._scheduler_port = 64127
    worker._pd_progress_lock = Lock()
    worker._pd_ready_layer_end = {}
    worker._pd_completed_layers = {}
    worker._pd_finished_req_ids = set()
    worker._req_send_finish_set = set()
    worker._store_failure_block_ids = {"req": {4: [-1]}}
    worker._recv_pd_resource_tracker = SimpleNamespace(request_resources={})
    worker._enable_failure_escape = True
    worker._mooncake_plugin = Mock()
    socket = Mock()
    monkeypatch.setattr(module, "zmq_ctx", lambda *_args: nullcontext(socket))
    metadata = common.OdKvStorageConnectorMetadata(
        request_meta={"req": SimpleNamespace(is_last_chunk=True)}
    )

    def query(cursor):
        return worker._pd_layer_progress(
            common.PdDisaggRequest(["decode"], ["req"], [cursor])
        )

    assert query(3).layer_id == [3]
    worker._send_save_complete_layer_to_scheduler(["req"], 4, metadata)
    assert query(3).layer_id == [3]
    worker._send_save_complete_layer_to_scheduler(["req"], 3, metadata)
    assert query(3).layer_id == [5]
    worker._send_save_complete_layer_to_scheduler(["req"], 8, metadata)
    socket.send_multipart.assert_not_called()
    worker._send_save_complete_layer_to_scheduler(["req"], 5, metadata, layer_count=3)
    worker._send_save_complete_layer_to_scheduler(["req"], 8, metadata)
    socket.send_multipart.assert_called_once_with([b"", b"done"])
    response = query(3)
    assert response.layer_id == [9]
    assert response.store_failed_block_idxs == [[[], [-1], [], [], [], []]]

    worker._send_save_complete_layer_to_scheduler(["req"], 9, metadata)
    assert query(9).layer_id == [10]
    assert worker._store_failure_block_ids["req"][4] == [-1]
    assert worker.get_finished(set())[0] == set()

    response = query(10)
    assert response.layer_id == [10]
    assert response.store_failed_block_idxs == [[]]
    worker._mooncake_plugin.finish_sending.assert_called_once_with("req")
    assert worker.get_finished(set())[0] == set()
    assert worker.get_finished({"req"})[0] == {"req"}
    assert worker.get_finished(set())[0] == set()


def test_pd_full_local_hit_still_registers_terminal_ack(od_modules):
    common, module, _ = od_modules
    scheduler = module.OdKvStorageConnectorScheduler.__new__(
        module.OdKvStorageConnectorScheduler
    )
    scheduler._pd_resource_tracker = common.PdDisaggSchedulerResourceTracker()
    request = SimpleNamespace(
        request_id="decode",
        kv_transfer_params={
            "do_remote_prefill": True,
            "remote_block_hashes": [10, 11],
            "remote_host": "localhost",
            "remote_port": 42343,
            "remote_complete_layer_num": 8,
            "transfer_id": "prefill",
        },
    )
    blocks = Mock()

    scheduler.update_state_after_alloc(request, blocks, num_external_tokens=0)

    blocks.get_unhashed_block_ids.assert_not_called()
    resource = scheduler._pd_resource_tracker.recv_request_resources["decode"]
    assert resource.block_ids == resource.block_hashes == []
    assert resource.transfer_id == "prefill"


def _make_store_worker(module, start_layer, layer_count):
    worker = module.OdKvStorageConnectorWorker.__new__(
        module.OdKvStorageConnectorWorker
    )
    worker._start_layer = start_layer
    worker._end_layer = start_layer + layer_count
    worker._kv_cache_layer_num = layer_count
    worker._device_type = "npu"
    worker._use_mla = False
    worker._tp_rank = 0
    worker._physical_key_block_size = 32
    worker._physical_val_block_size = 16
    worker._block_one_layer_len = worker._storage_block_one_layer_len = 48
    worker._prefix_io_stream = SimpleNamespace(npu_stream=13)
    worker._prefix_io_stream_id = 13
    worker._load_batch = None
    worker._storage_interface = Mock()
    ids = count()
    worker._storage_interface._str_to_int_id.side_effect = lambda _: next(ids)
    worker._storage_interface.batch_get_block_key.side_effect = list
    worker._init_xds_layout()
    return worker


@pytest.mark.parametrize("submit_put", [False, True], ids=["unsubmitted", "one-layer"])
def test_pd_failed_put_waits_for_mooncake_source(od_modules, monkeypatch, submit_put):
    _, _, module = od_modules
    worker = _make_store_worker(module, start_layer=3, layer_count=2)
    worker._kv_role = "kv_producer"
    worker._enable_failure_escape = True
    worker._pd_progress_lock = Lock()
    worker._store_failure_block_ids = defaultdict(lambda: defaultdict(list))
    sequence = []
    worker._mooncake_plugin = SimpleNamespace(
        update_need_send=lambda *args: sequence.append(("fallback", args))
    )
    worker._send_save_complete_layer_to_scheduler = Mock(
        side_effect=lambda *_args, **_kwargs: sequence.append(("publish", None))
    )

    def synchronize_event(event):
        sequence.append(("wait", event))
        return 0

    monkeypatch.setattr(module.acl.rt, "synchronize_event", synchronize_event)
    blocks = ([5, 6], [41, 42])
    metadata = SimpleNamespace(
        request_meta={
            "req": SimpleNamespace(persistent_block_ids=blocks, full_block_ids=blocks)
        }
    )
    batch = module._PrefixSaveBatch(0, 0, ["req"], metadata, *blocks)
    slices = worker.prepare_xds_input(*blocks, layer_count=2)
    submitted = (
        list(worker._xds_input(slices, 3, "put-test", 0, 0)) if submit_put else []
    )
    if submitted:
        assert len(submitted) == 1
        io = submitted[0]
        results = [0] * io.io_num
        # MR 3 is V on the second local layer. Only this layer should
        # publish a failure for block 42.
        index = list(zip(io.mr_id_list, io.block_id_list, strict=True)).index((3, 42))
        results[index] = 1
        worker._storage_interface.xds_wait.return_value = (1, results)

    worker._wait_for_store_group(batch, 3, 5, slices, submitted, [17, 18])

    assert sequence[:2] == [("wait", 17), ("wait", 18)]
    assert sequence[-1] == ("publish", None)
    worker._send_save_complete_layer_to_scheduler.assert_called_once_with(
        ["req"], 3, metadata, layer_count=2
    )
    fallback_layers = {
        args[2]: args[3] for step, args in sequence if step == "fallback"
    }
    expected = {3: [], 4: [-1]} if submit_put else {3: [-2, -1], 4: [-2, -1]}
    assert fallback_layers == worker._store_failure_block_ids["req"] == expected


def _mock_put_worker(module, monkeypatch, start_layer, layer_count, block_count=1):
    worker = _make_store_worker(module, start_layer, layer_count)
    worker._kv_role = "kv_both"
    worker._enable_failure_escape = False
    metadata = SimpleNamespace()
    worker._save_batch = module._PrefixSaveBatch(
        0,
        0,
        ["req"],
        metadata,
        list(range(5, 5 + block_count)),
        list(range(42, 42 + block_count)),
    )
    worker._send_save_complete_layer_to_scheduler = Mock()
    worker._save_queue = Mock()
    worker._save_queue.enqueue.side_effect = lambda fn, *args: fn(*args)

    monkeypatch.setattr(module, "G_PREFIX_SAVE_LAYER_GROUP_SIZE", 3)
    source_stream = SimpleNamespace(npu_stream=23)
    device = SimpleNamespace(
        current_stream=lambda: source_stream, stream=lambda _: nullcontext()
    )
    monkeypatch.setattr(module, "get_module", lambda: device)
    event_ids = count(17)
    runtime = Mock()
    runtime.create_event.side_effect = lambda: (next(event_ids), 0)
    for name in ("record_event", "stream_wait_event", "destroy_event"):
        getattr(runtime, name).return_value = 0
    monkeypatch.setattr(module, "acl", SimpleNamespace(rt=runtime))

    storage = worker._storage_interface
    storage.xds_put.return_value = 0
    storage.xds_wait.side_effect = lambda _req_id, n, _stream_id: (0, [0] * n)
    return worker, source_stream, runtime, metadata


@pytest.mark.parametrize(("start_layer", "layer_count"), [(0, 6), (5, 5)])
def test_prefix_puts_enqueue_only_when_each_local_group_completes(
    od_modules, monkeypatch, start_layer, layer_count
):
    _, _, module = od_modules
    worker, source_stream, runtime, metadata = _mock_put_worker(
        module, monkeypatch, start_layer, layer_count
    )
    storage = worker._storage_interface
    group_starts = range(start_layer, worker._end_layer, 3)
    group_ends = [min(i + 3, worker._end_layer) for i in group_starts]
    for layer_idx in range(start_layer, worker._end_layer):
        # Each full group has two distinct producer streams, despite 3 layers.
        source_stream.npu_stream = (23, 24, 23)[(layer_idx - start_layer) % 3]
        worker.save_kv_layer(
            f"model.layers.{layer_idx}.self_attn", None, None, metadata
        )
        completed = sum(group_end <= layer_idx + 1 for group_end in group_ends)
        assert worker._save_queue.enqueue.call_count == completed
        assert storage.xds_put.call_count == completed
        assert runtime.record_event.call_count == 2 * completed

    expected = [
        tuple(range(i, end)) for i, end in zip(group_starts, group_ends, strict=True)
    ]
    written = [
        tuple(dict.fromkeys(start_layer + mr // 2 for mr in call.kwargs["mr_id_list"]))
        for call in storage.xds_put.call_args_list
    ]
    assert written == expected
    assert storage.xds_wait.call_count == 2
    recorded_streams = [call.args[1] for call in runtime.record_event.call_args_list]
    assert recorded_streams == [23, 24, 23, 24]
    assert runtime.stream_wait_event.call_count == runtime.destroy_event.call_count == 4
    worker.wait_for_save()
    assert worker._save_queue.enqueue.call_count == 2
    worker._save_queue.join.assert_called_once()


def test_prefix_puts_flush_observed_layers_when_middle_layer_is_missing(
    od_modules, monkeypatch
):
    _, _, module = od_modules
    worker, _, _, metadata = _mock_put_worker(
        module, monkeypatch, start_layer=5, layer_count=3
    )
    storage = worker._storage_interface

    for layer_idx in (5, 7):
        worker.save_kv_layer(
            f"model.layers.{layer_idx}.self_attn", None, None, metadata
        )
    worker._save_queue.enqueue.assert_not_called()
    storage.xds_put.assert_not_called()

    worker.wait_for_save()

    written_mrs = [call.kwargs["mr_id_list"] for call in storage.xds_put.call_args_list]
    assert written_mrs == [[0, 1], [4, 5]]
    published = worker._send_save_complete_layer_to_scheduler.call_args_list
    assert [(call.args[1], call.kwargs["layer_count"]) for call in published] == [
        (5, 1),
        (7, 1),
    ]
    worker._save_queue.join.assert_called_once()


def test_prefix_puts_wait_all_sdk_slices_before_publishing_group(
    od_modules, monkeypatch
):
    _, _, module = od_modules
    # Three layers x two fragments x 171 blocks exceeds the 1024 SDK limit.
    worker, _, _, metadata = _mock_put_worker(
        module, monkeypatch, start_layer=0, layer_count=3, block_count=171
    )
    storage = worker._storage_interface
    steps = []

    def submit(**kwargs):
        steps.append(("put", kwargs["req_id"], len(kwargs["mr_id_list"])))
        return 0

    def wait(req_id, descriptor_count, _stream_id):
        steps.append(("wait", req_id, descriptor_count))
        return 0, [0] * descriptor_count

    storage.xds_put.side_effect = submit
    storage.xds_wait.side_effect = wait
    worker._send_save_complete_layer_to_scheduler.side_effect = (
        lambda *_args, **_kwargs: steps.append(("publish",))
    )

    for layer_idx in range(3):
        worker.save_kv_layer(
            f"model.layers.{layer_idx}.self_attn", None, None, metadata
        )

    assert [step[0] for step in steps] == ["put", "put", "wait", "wait", "publish"]
    assert [step[2] for step in steps[:2]] == [1024, 2]
    assert [step[1:] for step in steps[:2]] == [step[1:] for step in steps[2:4]]
    worker._send_save_complete_layer_to_scheduler.assert_called_once_with(
        ["req"], 0, metadata, layer_count=3
    )
