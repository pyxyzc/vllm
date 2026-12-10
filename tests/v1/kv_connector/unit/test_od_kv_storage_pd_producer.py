# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections import defaultdict
from contextlib import nullcontext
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
    for layer in range(5, 8):
        worker._send_save_complete_layer_to_scheduler(["req"], layer, metadata)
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


def test_pd_failed_put_waits_for_mooncake_source(od_modules, monkeypatch):
    _, _, module = od_modules
    worker = module.OdKvStorageConnectorWorker.__new__(
        module.OdKvStorageConnectorWorker
    )
    worker._kv_role = "kv_producer"
    worker._enable_failure_escape = True
    worker._pd_progress_lock = Lock()
    worker._store_failure_block_ids = defaultdict(lambda: defaultdict(list))
    sequence = []
    worker._mooncake_plugin = SimpleNamespace(
        update_need_send=lambda *args: sequence.append(("fallback", args))
    )
    worker._send_save_complete_layer_to_scheduler = lambda *args: sequence.append(
        ("publish", args)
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
    batch = SimpleNamespace(
        slices=[SimpleNamespace(block_ids=[42])],
        connector_metadata=metadata,
        req_ids=["req"],
    )

    worker._wait_for_store_layer(batch, 3, [], end_event=17)

    assert [step for step, _ in sequence] == ["wait", "fallback", "publish"]
    assert worker._store_failure_block_ids["req"][3] == [-1]
