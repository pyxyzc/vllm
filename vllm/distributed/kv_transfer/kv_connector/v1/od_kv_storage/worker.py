import asyncio
import collections
import os
import queue
import threading
from collections.abc import Sequence
from concurrent.futures import Future
from dataclasses import dataclass, field
from itertools import groupby
from multiprocessing.shared_memory import SharedMemory
from typing import TYPE_CHECKING, Optional

import acl
import torch
import zmq

from vllm.config.vllm import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.od_kv_storage.common import (
    G_BATCH_IO_ACCEPTABLE_LENGTH,
    G_BEST_LAYER_RATE,
    G_STORAGE_ACCEPTABLE_LENGTH,
    PIPE_PATH,
    SHM_NAME,
    OdKvStorageConnectorMetadata,
    PdDisaggReqMeta,
    PdDisaggRequest,
    PdDisaggResponse,
    PdDisaggWorkerReqResource,
    PdDisaggWorkerResourceTracker,
    WorkerBatchIoMetadata,
    extract_layer_index,
    get_event_pipe,
    get_module,
    get_shared_mem_resources,
    get_stream_id,
    zmq_ctx,
)
from vllm.distributed.kv_transfer.kv_connector.v1.od_kv_storage.mooncake_plugin import (
    MooncakeConnectorWorkerPlugin,
    PullReqMeta,
)
from vllm.distributed.kv_transfer.kv_connector.v1.od_kv_storage.task_queue import (
    TaskQueue,
)
from vllm.distributed.kv_transfer.kv_connector.v1.od_kv_storage.xpu_interface import (
    XPUStorageInterface,
)
from vllm.distributed.parallel_state import (
    get_pp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    get_world_group,
)
from vllm.distributed.utils import get_pp_indices
from vllm.logger import init_logger
from vllm.utils.network_utils import make_zmq_path

if TYPE_CHECKING:
    from rdma import BlockKey

    from vllm.forward_context import ForwardContext
    from vllm.v1.attention.backend import AttentionMetadata


logger = init_logger(__name__)


class _XdsDescriptorBudget:
    """Share the worker's XDS descriptor budget across submitters."""

    def __init__(self, limit: int) -> None:
        self._available = limit
        self._condition = threading.Condition()

    def reserve(self, count: int, *, exact: bool = False) -> int:
        with self._condition:
            needed = count if exact else 1
            self._condition.wait_for(lambda: self._available >= needed)
            reserved = min(count, self._available)
            self._available -= reserved
            return reserved

    def release(self, count: int) -> None:
        with self._condition:
            self._available += count
            self._condition.notify_all()


@dataclass(slots=True)
class _XdsBlocks:
    block_hashes: list[int]
    block_ids: list[int]
    base_hbm_offsets: list[list[int]]
    block_keys: list["BlockKey"] | None


@dataclass(slots=True)
class _XdsReadRange:
    start_layer: int
    blocks: _XdsBlocks
    descriptor_count: int
    offset: int = 0


@dataclass(slots=True)
class _XdsSlice:
    """Descriptors shared by all layers that transfer the same blocks."""

    block_hashes: list[int] = field(default_factory=list)
    block_ids: list[int] = field(default_factory=list)
    hbm_offsets: list[int] = field(default_factory=list)
    lengths: list[int] = field(default_factory=list)
    # Each run contains (relative layer, fragment index, descriptor count).
    runs: list[tuple[int, int, int]] = field(default_factory=list)
    block_keys: list["BlockKey"] | None = None


_PrefixLoadSubmission = tuple[WorkerBatchIoMetadata, "torch.cuda.Event | None"]


@dataclass(slots=True)
class _PrefixLoadBatch:
    batch_id: int
    io_seq: int
    block_hashes: list[str]
    block_ids: list[int]
    reads: collections.deque[_XdsReadRange] | None = None
    completed_descriptors: int = 0
    submission: Future[_PrefixLoadSubmission] | None = None
    wait_lock: threading.Lock = field(default_factory=threading.Lock)
    error: Exception | None = None


@dataclass(slots=True)
class _PrefixSaveBatch:
    batch_id: int
    io_seq: int
    req_ids: list[str]
    connector_metadata: OdKvStorageConnectorMetadata
    block_hashes: list[str]
    block_ids: list[int]
    slices: list[_XdsSlice] | None = None


class OdKvStorageConnectorWorker:
    def __init__(self, vllm_config: VllmConfig, engine_id: str):
        self._vllm_config: VllmConfig = vllm_config
        self._engine_id: str = engine_id

        self._kv_role: str = vllm_config.kv_transfer_config.kv_role

        self._local_rank: int = get_world_group().local_rank
        self._tp_rank: int = get_tensor_model_parallel_rank()
        self._pp_rank: int = get_pp_group().rank_in_group
        self._tp_size: int = self._vllm_config.parallel_config.tensor_parallel_size
        self._pp_size: int = self._vllm_config.parallel_config.pipeline_parallel_size
        self._dp_rank: int = self._vllm_config.parallel_config.data_parallel_rank

        # pp related
        hf_text_config = self._vllm_config.model_config.hf_text_config
        self._total_num_hidden_layers: int = getattr(
            hf_text_config, "num_nextn_predict_layers", 0
        )
        if self._total_num_hidden_layers == 0:
            self._total_num_hidden_layers = getattr(
                hf_text_config, "num_hidden_layers", 0
            )
        self._start_layer, self._end_layer = get_pp_indices(
            self._total_num_hidden_layers, self._pp_rank, self._pp_size
        )

        # jyf add
        self._kv_cache: dict[str, torch.Tensor] = {}
        self._kv_cache_list: list[torch.Tensor] = []
        self._kv_cache_layer_num: int = 0

        self._load_batch: _PrefixLoadBatch | None = None
        self._save_batch: _PrefixSaveBatch | None = None
        self._xds_budget = _XdsDescriptorBudget(G_BATCH_IO_ACCEPTABLE_LENGTH)

        self._device_type: str = ""
        if torch.cuda.is_available():
            self._device_type = "cuda"
        elif torch.npu.is_available():
            self._device_type = "npu"
        else:
            self._device_type = "cpu"

        self._use_mla: bool = self._vllm_config.model_config.use_mla

        # task queue to wait layer save
        self._save_queue: TaskQueue = TaskQueue()
        self._save_queue.start_worker()

        # pd related
        self._recv_pd_resource_tracker: PdDisaggWorkerResourceTracker = (
            PdDisaggWorkerResourceTracker(self._device_type)
        )

        self._prefix_io_stream = get_module().Stream()
        self._prefix_io_stream_id = get_stream_id(self._prefix_io_stream)
        self._load_wait_stream = get_module().Stream()
        self._load_wait_stream_id = get_stream_id(self._load_wait_stream)
        self._pd_async_load_stream = [get_module().Stream() for _ in range(0, 16)]
        self._pd_async_load_stream_id = [
            get_stream_id(pd_async_load_stream)
            for pd_async_load_stream in self._pd_async_load_stream
        ]
        self._pd_async_load_stream_prev: int = 0

        self._io_seq: int = 0

        # storage interface to IO with storage
        self._storage_interface: XPUStorageInterface = XPUStorageInterface(
            self._device_type, self._vllm_config
        )
        # a block's size for IO
        self._physical_key_block_size: int = 0
        self._physical_val_block_size: int = 0
        self._block_one_layer_len: int = 0
        self._storage_block_one_layer_len: int = 0
        self._xds_fragments: tuple[tuple[int, int], ...] = ()
        self._len_cache: tuple[int, ...] = ()
        self._off_cache: dict[int, tuple[int, ...]] = {}

        # communicate with scheduler
        self._raw_shm: SharedMemory
        self._shared_memory: memoryview
        self._raw_shm, self._shared_memory = get_shared_mem_resources(
            SHM_NAME,
            self._vllm_config.parallel_config.tensor_parallel_size * 8,
            self._vllm_config.kv_transfer_config.engine_id,
        )  # 8 is for int64

        self._scheduler_host: str = (
            vllm_config.kv_transfer_config.get_from_extra_config(
                "scheduler_host", "localhost"
            )
        )
        self._scheduler_port: int = (
            vllm_config.kv_transfer_config.get_from_extra_config(
                "scheduler_port", 64127
            )
        )
        get_event_pipe(PIPE_PATH + self._vllm_config.kv_transfer_config.engine_id)
        self._early_reqponse_write_event_fd: int = os.open(
            PIPE_PATH + self._vllm_config.kv_transfer_config.engine_id,
            os.O_RDWR | os.O_NONBLOCK,
        )

        # listen same rank layer request
        self._pd_listen_host: str = (
            self._vllm_config.kv_transfer_config.get_from_extra_config(
                "pd_listen_host", "localhost"
            )
        )
        self._pd_listen_port: int = (
            self._vllm_config.kv_transfer_config.get_from_extra_config(
                "pd_listen_port", 42343
            )
        )
        self._pd_progress_lock = threading.Lock()
        self._pd_ready_layer_end: dict[str, int] = {}
        self._pd_completed_layers: dict[str, set[int]] = {}
        self._pd_finished_req_ids: set[str] = set()
        self._req_send_finish_set: set[str] = set()

        # for async layer load
        self._async_layer_load_task_queue: TaskQueue = TaskQueue()
        self._async_layer_load_task_queue.start_worker()

        # device_id for A3
        self._device_id = get_module().current_device() % 2

        # load failure tracker
        self._load_failure_block_ids: set[int] = set()
        self._store_failure_block_ids: dict[str, dict[int, list[int]]] = (
            collections.defaultdict(lambda: collections.defaultdict(list))
        )

        # mooncake escape
        self._enable_failure_escape: bool = (
            self._vllm_config.kv_transfer_config.get_from_extra_config(
                "enable_failure_escape", True
            )
        )
        if self._enable_failure_escape:
            self._mooncake_plugin: MooncakeConnectorWorkerPlugin = (
                MooncakeConnectorWorkerPlugin(self._vllm_config, self._engine_id)
            )

        ready_event = threading.Event()
        self._decode_layer_request_listener_t = threading.Thread(
            target=self._decode_layer_request_listener,
            args=(ready_event,),
            daemon=True,
            name="decode_layer_request_listener",
        )
        self._decode_layer_request_listener_t.start()
        ready_event.wait()

    def _pd_layer_progress(self, request: PdDisaggRequest) -> PdDisaggResponse:
        ready_layers = []
        failed_blocks = []
        with self._pd_progress_lock:
            for transfer_id, cursor in zip(
                request.transfer_id, request.layer_id, strict=True
            ):
                ready_end = self._pd_ready_layer_end.get(transfer_id, self._start_layer)
                ready_layers.append(ready_end)
                failures = self._store_failure_block_ids.get(transfer_id, {})
                failed_blocks.append(
                    [
                        list(failures.get(layer_idx, ()))
                        for layer_idx in range(cursor, ready_end)
                    ]
                )
                if cursor == ready_end == self._end_layer:
                    # D acknowledges completion only after filling the final group.
                    if self._enable_failure_escape:
                        self._mooncake_plugin.finish_sending(transfer_id)
                    self._store_failure_block_ids.pop(transfer_id, None)
                    self._pd_ready_layer_end.pop(transfer_id, None)
                    self._pd_completed_layers.pop(transfer_id, None)
                    self._req_send_finish_set.add(transfer_id)

        return PdDisaggResponse(
            request.req_id,
            request.transfer_id,
            layer_id=ready_layers,
            store_failed_block_idxs=failed_blocks,
        )

    def _decode_layer_request_listener(self, ready_event: threading.Event):
        """Publish the available PD layers and handle D's terminal acknowledgment."""

        host: str = self._pd_listen_host
        port: int = (
            self._pd_listen_port
            + self._dp_rank * self._pp_size * self._tp_size
            + self._pp_rank * self._tp_size
            + self._tp_rank
        )

        # Listen for new requests decode for layer update.
        path = make_zmq_path("tcp", host, port)
        logger.info(
            f"{self._tp_rank=}, {self._pp_rank=}, {self._dp_rank=}, decode request starting listening on path: {path}"
        )

        with zmq_ctx(zmq.ROUTER, path) as sock:
            ready_event.set()
            while True:
                identity, _, metadata_bytes = sock.recv_multipart()
                packet = PdDisaggRequest.from_bytes(metadata_bytes)

                response = self._pd_layer_progress(packet)
                sock.send_multipart((identity, b"", response.to_bytes()))

                logger.info(
                    "rank %s req %s send back layer num %s",
                    self._tp_rank,
                    packet.req_id,
                    response.layer_id,
                )

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]):
        """
        Initialize with the KV caches. Useful for pre-registering the
        KV Caches in the KVConnector (e.g. for NIXL).

        Args: kv_caches:
            dictionary of layer names, kv cache
        """
        for layer_name, layer_cache in kv_caches.items():
            # throw glm indexer
            if "indexer.k_cache" in layer_name:
                continue
            self._kv_cache[layer_name] = layer_cache
            self._kv_cache_list.append(layer_cache)
        self._kv_cache_layer_num = len(self._kv_cache_list)

        # kv storage
        # call kvcache ops
        logger.warning("start init kv cache")

        kv_cache_addrs: list[int] = []
        kv_cache_lens: list[int] = []
        for i in range(0, self._kv_cache_layer_num):
            if self._use_mla and self._device_type == "cuda":
                # gpu mla has no value
                kv_cache_addrs.append(self._kv_cache_list[i].data_ptr())
                kv_cache_lens.append(
                    self._kv_cache_list[i].element_size()
                    * self._kv_cache_list[i].nelement()
                )
            else:
                # key
                kv_cache_addrs.append(self._kv_cache_list[i][0].data_ptr())
                kv_cache_lens.append(
                    self._kv_cache_list[i][0].element_size()
                    * self._kv_cache_list[i][0].nelement()
                )
                # value
                kv_cache_addrs.append(self._kv_cache_list[i][1].data_ptr())
                kv_cache_lens.append(
                    self._kv_cache_list[i][1].element_size()
                    * self._kv_cache_list[i][1].nelement()
                )

        self._storage_interface.xds_init(kv_cache_addrs, kv_cache_lens)
        if self._use_mla and self._device_type == "cuda":
            self._physical_key_block_size = (
                self._kv_cache_list[0][0].element_size()
                * self._kv_cache_list[0][0].nelement()
            )
            self._physical_val_block_size = 0
            self._block_one_layer_len = self._physical_key_block_size
            self._storage_block_one_layer_len = self._block_one_layer_len
        elif self._use_mla and self._device_type == "npu":
            self._physical_key_block_size = (
                self._kv_cache_list[0][0][0].element_size()
                * self._kv_cache_list[0][0][0].nelement()
            )
            self._physical_val_block_size = (
                self._kv_cache_list[0][1][0].element_size()
                * self._kv_cache_list[0][1][0].nelement()
            )
            self._block_one_layer_len = (
                self._physical_key_block_size + self._physical_val_block_size
            )
            self._storage_block_one_layer_len = self._block_one_layer_len
        else:
            self._physical_key_block_size = (
                self._kv_cache_list[0][0][0].element_size()
                * self._kv_cache_list[0][0][0].nelement()
            )
            self._physical_val_block_size = (
                self._kv_cache_list[0][1][0].element_size()
                * self._kv_cache_list[0][1][0].nelement()
            )
            self._block_one_layer_len = (
                self._physical_key_block_size + self._physical_val_block_size
            )
            self._storage_block_one_layer_len = (
                self._block_one_layer_len * get_tensor_model_parallel_world_size()
            )
        self._init_xds_layout()

        if self._enable_failure_escape:
            copnverted_kv_caches = dict()
            for layer_name, layer_cache in kv_caches.items():
                if type(layer_cache) == tuple:
                    copnverted_kv_caches[layer_name] = [layer_cache[0], layer_cache[1]]
                else:
                    copnverted_kv_caches[layer_name] = layer_cache
            self._mooncake_plugin.register_kv_caches(copnverted_kv_caches)

        logger.warning(
            f"{self._physical_key_block_size=} {self._physical_val_block_size=}, {self._block_one_layer_len=}"
        )
        logger.warning("end init kv cache")

        return

    @staticmethod
    def _failed_io_blocks(
        io: WorkerBatchIoMetadata, results: list[int] | None
    ) -> set[int]:
        if results is not None and len(results) == io.io_num:
            failed = {
                block_id
                for block_id, result in zip(io.block_id_list, results, strict=True)
                if result > 0
            }
            if failed:
                return failed
        return set(io.block_id_list)

    def _read_blocks_wait_task(
        self, io_metadata_list: list[WorkerBatchIoMetadata], stream_idx: int
    ) -> set[int]:
        failed_blocks: set[int] = set()
        for io in io_metadata_list:
            ret, results = self._wait_xds(io, self._pd_async_load_stream_id[stream_idx])
            if ret != 0:
                logger.error(
                    "PD GET failed: io=%s, results=%s", io.batch_io_name, results
                )
                failed_blocks.update(self._failed_io_blocks(io, results))
        return failed_blocks

    def _pd_group_xds_input(
        self,
        resource: PdDisaggWorkerReqResource,
        group_end: int,
    ) -> tuple[collections.deque[_XdsReadRange], list[int], set[int]]:
        reads: collections.deque[_XdsReadRange] = collections.deque()
        fallback_layers: list[int] = []
        fallback_blocks: set[int] = set()
        block_count = len(resource.block_ids)
        if not block_count:
            return reads, fallback_layers, fallback_blocks

        def failed_indices(layer_idx: int) -> tuple[int, ...]:
            # The producer reports failures relative to the end of its block
            # list. The consumer only owns the suffix that missed its cache.
            return tuple(
                idx + block_count
                for idx in resource.layer_failed_block_idx[
                    layer_idx - self._start_layer
                ]
                if -block_count <= idx < 0
            )

        layers = range(resource.local_complete_layer_num, group_end)
        for indices, matching_layers in groupby(layers, key=failed_indices):
            layer_group = list(matching_layers)
            failed = set(indices)
            if failed:
                fallback_layers.extend(layer_group)
                fallback_blocks.update(resource.block_ids[idx] for idx in failed)
                hashes = [
                    block_hash
                    for idx, block_hash in enumerate(resource.block_hashes)
                    if idx not in failed
                ]
                block_ids = [
                    block_id
                    for idx, block_id in enumerate(resource.block_ids)
                    if idx not in failed
                ]
            else:
                hashes, block_ids = resource.block_hashes, resource.block_ids
            io_num = len(block_ids) * len(self._xds_fragments) * len(layer_group)
            if io_num:
                blocks = self._prepare_xds_blocks(hashes, block_ids)
                reads.append(_XdsReadRange(layer_group[0], blocks, io_num))
        return reads, fallback_layers, fallback_blocks

    def _read_blocks(
        self,
        path: str,
        metas: list[tuple[str, PdDisaggReqMeta]],
        stream_idx: int,
        wait_queue: queue.Queue,
        io_seq: int,
    ) -> None:
        resources: dict[str, PdDisaggWorkerReqResource] = {}
        req_metas = dict(metas)
        req_batch_ids = {
            request_id: self._storage_interface._str_to_int_id(request_id)
            for request_id in req_metas
        }
        for request_id, meta in metas:
            resource = PdDisaggWorkerReqResource(
                block_ids=meta.local_block_ids,
                block_hashes=meta.remote_block_hashes,
                local_complete_layer_num=self._start_layer,
                remote_complete_layer_num=self._start_layer,
                layer_failed_block_idx=[],
                reported=False,
                transfer_id=meta.transfer_id,
                remote_bootstrap_addr=meta.remote_bootstrap_addr,
            )
            resources[request_id] = resource
            self._recv_pd_resource_tracker.request_resources[request_id] = resource

        stream = self._pd_async_load_stream[stream_idx]
        stream_id = self._pd_async_load_stream_id[stream_idx]
        # The early response starts polling. Only the producer worker's
        # frontier and failure map authorize reading from this PP shard.
        with get_module().stream(stream), zmq_ctx(zmq.REQ, path) as sock:
            while resources:
                pending = []
                group_ends: dict[str, int] = {}
                fallback_requests: dict[str, dict[str, PullReqMeta]] = (
                    collections.defaultdict(dict)
                )
                fallback_blocks: dict[str, set[int]] = {}

                for request_id, resource in resources.items():
                    group_end = resource.remote_complete_layer_num
                    if resource.local_complete_layer_num == group_end:
                        continue
                    group_ends[request_id] = group_end
                    try:
                        reads, fallback_layers, failed_blocks = (
                            self._pd_group_xds_input(resource, group_end)
                        )
                        packet_index = 0
                        while reads:
                            io = self._submit_read_packet(
                                reads,
                                resource.local_complete_layer_num,
                                "async_load",
                                req_batch_ids[request_id],
                                io_seq,
                                packet_index,
                                stream_id,
                            )
                            future: Future[set[int]] = Future()
                            # The waiter returns slots while this thread
                            # submits the rest of the round.
                            wait_queue.put(([io], future))
                            pending.append((resource, io, future))
                            packet_index += 1
                    except Exception:
                        logger.exception("PD GET submission failed for %s", request_id)
                        resource.failed_block_ids.update(resource.block_ids)
                        continue

                    if fallback_layers:
                        if self._enable_failure_escape:
                            engine_id = req_metas[request_id].remote_engine_id
                            fallback_blocks[request_id] = failed_blocks
                            fallback_requests[engine_id][request_id] = PullReqMeta(
                                d_req_id=request_id,
                                transfer_id=resource.transfer_id,
                                local_block_ids=[resource.block_ids],
                                remote_engine_id=engine_id,
                                remote_bootstrap_addr=resource.remote_bootstrap_addr,
                                layer_idxs=fallback_layers,
                            )
                        else:
                            resource.failed_block_ids.update(failed_blocks)

                fallback_future = None
                fallback_failed = set(fallback_blocks)
                if fallback_requests:
                    try:
                        fallback_future = self._mooncake_plugin.start_load_kv(
                            fallback_requests
                        )
                    except Exception:
                        logger.exception("PD Mooncake fallback could not start")

                # Reap every accepted GET before advancing the cursor, even if
                # another slice or the fallback failed.
                for resource, io, future in pending:
                    try:
                        resource.failed_block_ids.update(future.result())
                    except Exception:
                        logger.exception("PD GET wait failed: io=%s", io.batch_io_name)
                        resource.failed_block_ids.update(io.block_id_list)
                if fallback_future is not None:
                    try:
                        fallback_failed = fallback_future.result()
                    except Exception:
                        logger.exception("PD Mooncake fallback failed")
                for request_id in fallback_failed:
                    resources[request_id].failed_block_ids.update(
                        fallback_blocks[request_id]
                    )

                for request_id, group_end in group_ends.items():
                    resources[request_id].local_complete_layer_num = group_end

                queries = {
                    request_id: resource
                    for request_id, resource in resources.items()
                    if resource.local_complete_layer_num
                    == resource.remote_complete_layer_num
                }
                if not queries:
                    continue

                request = PdDisaggRequest(
                    req_id=list(queries),
                    transfer_id=[res.transfer_id for res in queries.values()],
                    layer_id=[res.local_complete_layer_num for res in queries.values()],
                )
                sock.send(request.to_bytes())
                response = PdDisaggResponse.from_bytes(sock.recv())
                if (
                    response.req_id != request.req_id
                    or response.transfer_id != request.transfer_id
                ):
                    raise RuntimeError("PD layer response does not match the request")
                for request_id, frontier, failures in zip(
                    response.req_id,
                    response.layer_id,
                    response.store_failed_block_idxs,
                    strict=True,
                ):
                    resource = queries[request_id]
                    cursor = resource.local_complete_layer_num
                    if (
                        not cursor <= frontier <= self._end_layer
                        or len(failures) != frontier - cursor
                    ):
                        raise RuntimeError("Invalid PD layer frontier or failure rows")
                    resource.remote_complete_layer_num = frontier
                    resource.layer_failed_block_idx.extend(failures)
                    if cursor == self._end_layer:
                        resource.acknowledged = True
                        resources.pop(request_id)

    def group_kv_pull(self, metadata: OdKvStorageConnectorMetadata):
        kv_pulls = collections.defaultdict(list)
        tp_rank = self._tp_rank
        for req_id, meta in metadata.pd_disagg_request_meta.items():
            # logger.debug(
            # "start_load_kv for request %s from remote engine. "
            # "Num local_block_ids: %s.", req_id, len(meta.local_block_ids))
            path = make_zmq_path(
                "tcp",
                meta.remote_host,
                meta.remote_port
                + self._dp_rank * self._pp_size * self._tp_size
                + self._pp_rank * self._tp_size
                + self._tp_rank,
            )
            kv_pulls[path].append((req_id, meta))

        return kv_pulls

    def start_pd_pull_layer(
        self,
        forward_context: "ForwardContext",
        connector_metadata: OdKvStorageConnectorMetadata,
    ) -> None:
        grouped_req = self.group_kv_pull(connector_metadata)
        if not grouped_req:
            return

        context, ret = acl.rt.get_context()
        if ret != 0:
            raise RuntimeError(f"get ACL context failed: ret={ret}")

        def wait_task(wait_queue, stream_idx, ready):
            try:
                ret = acl.rt.set_context(context)
                if ret != 0:
                    raise RuntimeError(f"set wait thread ACL context failed: ret={ret}")
            except Exception as exc:
                ready.set_exception(exc)
                return
            ready.set_result(None)

            while True:
                task = wait_queue.get()
                try:
                    if task is None:
                        return

                    io_metadata_list, future = task
                    try:
                        failed_blocks = self._read_blocks_wait_task(
                            io_metadata_list, stream_idx
                        )
                    except Exception as exc:
                        future.set_exception(exc)
                    else:
                        future.set_result(failed_blocks)
                finally:
                    wait_queue.task_done()

        def send_task(path, metas, stream_idx, wait_queue, io_seq, wait_ready):
            try:
                # A GET can occupy the full window. Start submitting only
                # after its waiter has a valid device context.
                wait_ready.result()
                ret = acl.rt.set_context(context)
                if ret != 0:
                    raise RuntimeError(f"set send thread ACL context failed: ret={ret}")

                self._read_blocks(path, metas, stream_idx, wait_queue, io_seq)
            finally:
                wait_queue.put(None)

        for path, metas in grouped_req.items():
            stream_idx = self._pd_async_load_stream_prev
            io_seq = self._io_seq
            self._io_seq += 1
            wait_queue = queue.Queue(maxsize=16)
            wait_ready: Future[None] = Future()

            wait_thread = threading.Thread(
                target=wait_task,
                args=(wait_queue, stream_idx, wait_ready),
                name="wait_thread",
            )
            send_thread = threading.Thread(
                target=send_task,
                args=(path, metas, stream_idx, wait_queue, io_seq, wait_ready),
                name="send_thread",
            )

            wait_thread.start()
            try:
                send_thread.start()
            except Exception:
                wait_queue.put(None)
                raise
            self._pd_async_load_stream_prev = (stream_idx + 1) % len(
                self._pd_async_load_stream
            )

    def _init_xds_layout(self) -> None:
        """Cache fragment sizes and storage offsets after KV registration."""
        fragments = []
        lengths = []
        offsets = []
        key_size = self._physical_key_block_size
        regions = ((key_size, 0), (self._physical_val_block_size, key_size))
        for region, (block_size, region_offset) in enumerate(regions):
            for offset in range(0, block_size, G_STORAGE_ACCEPTABLE_LENGTH):
                fragments.append((region, offset))
                lengths.append(min(block_size - offset, G_STORAGE_ACCEPTABLE_LENGTH))
                offsets.append(region_offset + offset)

        tp_offset = 0
        if not (self._use_mla and self._device_type in ("cuda", "npu")):
            tp_offset = self._tp_rank * self._block_one_layer_len

        self._xds_fragments = tuple(fragments)
        self._len_cache = tuple(lengths)
        self._off_cache = {}
        layer_end = self._start_layer + self._kv_cache_layer_num
        for layer_idx in range(self._start_layer, layer_end):
            layer_offset = layer_idx * self._storage_block_one_layer_len + tp_offset
            self._off_cache[layer_idx] = tuple(layer_offset + off for off in offsets)

    def _prepare_xds_blocks(
        self,
        block_hashes: Sequence[int | str],
        block_ids: list[int],
    ) -> _XdsBlocks:
        """Prepare the descriptor fields reused by successive layers."""
        hashes = [int(block_hash) for block_hash in block_hashes]
        if len(hashes) != len(block_ids):
            raise ValueError("XDS block hashes and block IDs must have the same length")

        base_hbm_offsets = [
            [block_id * size for block_id in block_ids] if size else []
            for size in (self._physical_key_block_size, self._physical_val_block_size)
        ]
        block_keys = (
            self._storage_interface.batch_get_block_key(hashes)
            if hashes and self._device_type == "npu"
            else None
        )
        return _XdsBlocks(hashes, block_ids, base_hbm_offsets, block_keys)

    def _append_xds_descriptors(
        self,
        io_slice: _XdsSlice,
        blocks: _XdsBlocks,
        offset: int,
        count: int,
        layer_offset: int = 0,
    ) -> None:
        block_count = len(blocks.block_ids)
        fragment_count = len(self._xds_fragments)
        while count:
            layer_fragment, start = divmod(offset, block_count)
            relative_layer, fragment = divmod(layer_fragment, fragment_count)
            run_count = min(count, block_count - start)
            end = start + run_count
            region, hbm_offset = self._xds_fragments[fragment]

            io_slice.block_hashes.extend(blocks.block_hashes[start:end])
            io_slice.block_ids.extend(blocks.block_ids[start:end])
            if io_slice.block_keys is not None:
                assert blocks.block_keys is not None
                io_slice.block_keys.extend(blocks.block_keys[start:end])
            hbm_offsets = blocks.base_hbm_offsets[region][start:end]
            if hbm_offset:
                hbm_offsets = [addr + hbm_offset for addr in hbm_offsets]
            io_slice.hbm_offsets.extend(hbm_offsets)
            io_slice.lengths.extend([self._len_cache[fragment]] * run_count)
            io_slice.runs.append((layer_offset + relative_layer, fragment, run_count))
            offset += run_count
            count -= run_count

    def prepare_xds_input(
        self, block_hashes: Sequence[int | str], block_ids: list[int]
    ) -> list[_XdsSlice]:
        """Prepare reusable PUT slices for one layer."""
        blocks = self._prepare_xds_blocks(block_hashes, block_ids)
        io_num = len(block_ids) * len(self._xds_fragments)
        slices = []
        for offset in range(0, io_num, G_BATCH_IO_ACCEPTABLE_LENGTH):
            io_slice = _XdsSlice(
                block_keys=[] if blocks.block_keys is not None else None
            )
            count = min(G_BATCH_IO_ACCEPTABLE_LENGTH, io_num - offset)
            self._append_xds_descriptors(io_slice, blocks, offset, count)
            slices.append(io_slice)
        return slices

    def _xds_io(
        self,
        io_slice: _XdsSlice,
        layer_idx: int,
        operation: str,
        batch_id: int,
        io_seq: int,
        index: int,
    ) -> WorkerBatchIoMetadata:
        region_count = 1 if self._use_mla and self._device_type == "cuda" else 2
        mr_ids: list[int] = []
        storage_offsets: list[int] = []
        for relative_layer, fragment, count in io_slice.runs:
            actual_layer = layer_idx + relative_layer
            mr_base = (actual_layer - self._start_layer) * region_count
            region, _ = self._xds_fragments[fragment]
            mr_ids.extend([mr_base + region] * count)
            storage_offsets.extend([self._off_cache[actual_layer][fragment]] * count)

        name = f"{batch_id}_{io_seq}_{layer_idx}_{operation}_{index}"
        return WorkerBatchIoMetadata(
            batch_io_name=name,
            io_num=len(io_slice.block_ids),
            layer_idx=layer_idx,
            mr_id_list=mr_ids,
            block_hash_list=io_slice.block_hashes,
            hbm_addr_list=io_slice.hbm_offsets,
            storage_offset_list=storage_offsets,
            length_list=io_slice.lengths,
            block_id_list=io_slice.block_ids,
            io_id=self._storage_interface._str_to_int_id(name),
            block_key_list=io_slice.block_keys,
        )

    def _submit_xds(
        self, io: WorkerBatchIoMetadata, stream_id: int, *, write: bool = False
    ) -> None:
        submit = (
            self._storage_interface.xds_put
            if write
            else self._storage_interface.xds_get
        )
        ret = submit(
            req_id=io.io_id,
            mr_id_list=io.mr_id_list,
            block_hash_list=io.block_hash_list,
            hbm_addr_list=io.hbm_addr_list,
            storage_offset_list=io.storage_offset_list,
            length_list=io.length_list,
            stream_id=stream_id,
            block_key_list=io.block_key_list,
        )
        if ret != 0:
            operation = "xds_put" if write else "xds_get"
            raise RuntimeError(f"{operation} failed: io={io.batch_io_name}, ret={ret}")

    def _wait_xds(
        self,
        io: WorkerBatchIoMetadata,
        stream_id: int,
        *,
        record_event: "torch.cuda.Event | None" = None,
    ) -> tuple[int, list[int]]:
        try:
            if record_event is None:
                return self._storage_interface.xds_wait(io.io_id, io.io_num, stream_id)
            return self._storage_interface.xds_wait(
                io.io_id, io.io_num, stream_id, record_event=record_event
            )
        finally:
            # The blocking wait returns the local flow-control slots, including
            # on a failed transfer. Block failures are handled by each caller.
            self._xds_budget.release(io.io_num)

    def _submit_read_packet(
        self,
        reads: collections.deque[_XdsReadRange],
        layer_idx: int,
        operation: str,
        batch_id: int,
        io_seq: int,
        index: int,
        stream_id: int,
    ) -> WorkerBatchIoMetadata:
        remaining = sum(read.descriptor_count - read.offset for read in reads)
        reserved = self._xds_budget.reserve(remaining)
        try:
            io_slice = _XdsSlice(block_keys=[] if self._device_type == "npu" else None)
            to_pack = reserved
            while to_pack:
                read = reads[0]
                count = min(to_pack, read.descriptor_count - read.offset)
                self._append_xds_descriptors(
                    io_slice,
                    read.blocks,
                    read.offset,
                    count,
                    layer_offset=read.start_layer - layer_idx,
                )
                to_pack -= count
                read.offset += count
                if read.offset == read.descriptor_count:
                    reads.popleft()

            io = self._xds_io(io_slice, layer_idx, operation, batch_id, io_seq, index)
            self._submit_xds(io, stream_id)
        except Exception:
            self._xds_budget.release(reserved)
            raise
        return io

    def _enqueue_prefix_load(self, batch: _PrefixLoadBatch) -> None:
        if batch.reads is not None and not batch.reads:
            return
        submission: Future[_PrefixLoadSubmission] = Future()
        self._async_layer_load_task_queue.enqueue(
            self._async_submit_load_task, batch, submission
        )
        batch.submission = submission

    def _async_submit_load_task(
        self, batch: _PrefixLoadBatch, submission: Future[_PrefixLoadSubmission]
    ) -> None:
        try:
            if batch.reads is None:
                blocks = self._prepare_xds_blocks(batch.block_hashes, batch.block_ids)
                io_num = (
                    len(blocks.block_ids)
                    * len(self._xds_fragments)
                    * self._kv_cache_layer_num
                )
                batch.reads = collections.deque(
                    [_XdsReadRange(self._start_layer, blocks, io_num)]
                )

            with get_module().stream(self._prefix_io_stream):
                event = get_module().Event() if self._device_type == "cuda" else None
                io = self._submit_read_packet(
                    batch.reads,
                    self._start_layer,
                    "prefix_load",
                    batch.batch_id,
                    batch.io_seq,
                    batch.completed_descriptors,
                    self._prefix_io_stream_id,
                )
                if event is not None:
                    try:
                        event.record(self._prefix_io_stream)
                    except Exception:
                        try:
                            self._prefix_io_stream.synchronize()
                        finally:
                            self._xds_budget.release(io.io_num)
                        raise
        except Exception as exc:
            submission.set_exception(exc)
        else:
            submission.set_result((io, event))

    def start_load_kv(
        self,
        forward_context: "ForwardContext",
        connector_metadata: OdKvStorageConnectorMetadata,
    ) -> None:
        """Start prefetching local KV and retain the blocks to save."""
        if self._load_batch is not None:
            self._drain_prefetched_loads(self._load_batch)
        self._load_batch = None
        self._save_batch = None
        if self._kv_role == "kv_consumer":
            if self._tp_rank == 0:
                for req_id in connector_metadata.pd_disagg_request_meta:
                    logger.error(
                        "[OD] batch_id: %s, req_id: %s",
                        self._storage_interface._str_to_int_id(req_id),
                        req_id,
                    )
            self.start_pd_pull_layer(forward_context, connector_metadata)
            return

        req_ids = list(connector_metadata.request_meta)
        if not req_ids:
            return

        batch_id = self._storage_interface._str_to_int_id(req_ids[0])
        io_seq = self._io_seq
        self._io_seq += 1

        hit_hashes: list[str] = []
        hit_block_ids: list[int] = []
        for req_meta in connector_metadata.request_meta.values():
            hashes, block_ids = req_meta.storage_hit_block_ids
            hit_hashes.extend(hashes)
            hit_block_ids.extend(block_ids)
        if hit_hashes and self._kv_cache_layer_num and self._xds_fragments:
            load_batch = self._load_batch = _PrefixLoadBatch(
                batch_id, io_seq, hit_hashes, hit_block_ids
            )
            self._enqueue_prefix_load(load_batch)

        store_hashes: list[str] = []
        store_block_ids: list[int] = []
        for req_meta in connector_metadata.request_meta.values():
            hashes, block_ids = req_meta.persistent_block_ids
            store_hashes.extend(hashes)
            store_block_ids.extend(block_ids)
        self._save_batch = _PrefixSaveBatch(
            batch_id, io_seq, req_ids, connector_metadata, store_hashes, store_block_ids
        )

    def wait_for_layer_load(self, layer_name: str) -> None:
        """Reap enough packets to make this layer's KV usable."""
        batch = self._load_batch
        if batch is None:
            return

        layer_idx = extract_layer_index(layer_name)
        layer_end = self._start_layer + self._kv_cache_layer_num
        if not self._start_layer <= layer_idx < layer_end:
            return

        required = (layer_idx - self._start_layer + 1) * (
            len(batch.block_ids) * len(self._xds_fragments)
        )
        if batch.completed_descriptors >= required and batch.error is None:
            return

        # A packet can end midway through a layer. Keep waiting until every
        # descriptor for this layer has been reaped.
        with batch.wait_lock:
            if batch.error is not None:
                raise batch.error
            try:
                while batch.submission is not None and (
                    batch.completed_descriptors < required
                ):
                    self._wait_for_prefix_packet(batch)
                    self._enqueue_prefix_load(batch)
            except Exception as exc:
                batch.error = exc
                raise

    def _wait_for_prefix_packet(self, batch: _PrefixLoadBatch) -> None:
        submission = batch.submission
        assert submission is not None
        batch.submission = None
        io, event = submission.result()
        try:
            ret, result_list = self._wait_xds(
                io, self._load_wait_stream_id, record_event=event
            )
        except Exception:
            self._load_failure_block_ids.update(io.block_id_list)
            raise
        if ret != 0:
            logger.error(
                "GET failed: io=%s, result_list=%s", io.batch_io_name, result_list
            )
            self._load_failure_block_ids.update(self._failed_io_blocks(io, result_list))
        batch.completed_descriptors += io.io_num

    def _drain_prefetched_loads(self, batch: _PrefixLoadBatch) -> None:
        with batch.wait_lock:
            if batch.submission is None:
                return
            try:
                self._wait_for_prefix_packet(batch)
            except Exception:
                logger.exception("Failed to finish prefetched prefix load")

    def _send_save_complete_layer_to_scheduler(
        self,
        req_ids: list[str],
        layer_idx: int,
        connector_metadata: OdKvStorageConnectorMetadata,
        *,
        layer_count: int = 1,
    ):
        layer_end = layer_idx + layer_count
        self._shared_memory[self._tp_rank] = layer_end - 1
        if self._kv_role != "kv_producer" or not (
            self._start_layer <= layer_idx < self._end_layer
        ):
            return

        layer_end = min(layer_end, self._end_layer)
        early_layer = int(self._total_num_hidden_layers * G_BEST_LAYER_RATE)
        send_early_response = False
        with self._pd_progress_lock:
            for req_id in req_ids:
                if not connector_metadata.request_meta[req_id].is_last_chunk:
                    continue
                ready_end = self._pd_ready_layer_end.get(req_id, self._start_layer)
                if layer_end <= ready_end:
                    continue
                if layer_idx > ready_end:
                    self._pd_completed_layers.setdefault(req_id, set()).update(
                        range(layer_idx, layer_end)
                    )
                    continue
                new_end = layer_end
                completed = self._pd_completed_layers.get(req_id)
                if completed is not None:
                    completed.difference_update(range(layer_idx, layer_end))
                    while new_end in completed:
                        completed.remove(new_end)
                        new_end += 1
                    if not completed:
                        self._pd_completed_layers.pop(req_id)
                self._pd_ready_layer_end[req_id] = new_end
                send_early_response |= ready_end <= early_layer < new_end

        if send_early_response:
            path = make_zmq_path(
                "tcp", self._scheduler_host, self._scheduler_port + self._dp_rank
            )
            logger.warning(
                "Early response ready for requests %s after layer %s, sending to %s",
                req_ids,
                layer_end - 1,
                path,
            )
            with zmq_ctx(zmq.DEALER, path) as sock:
                sock.send_multipart([b"", b"done"])

    def _handle_store_failure(
        self,
        layer_idx: int,
        failed_block_ids: list[int],
        connector_metadata: OdKvStorageConnectorMetadata,
    ) -> None:
        if self._kv_role != "kv_producer":
            return

        # only producer needs to handle store failure
        failed_block_id_set = set(failed_block_ids)
        req_metas = connector_metadata.request_meta

        for req_id, req_meta in req_metas.items():
            if len(req_meta.persistent_block_ids[0]) == 0:
                continue
            block_id_len = len(req_meta.full_block_ids[0])
            with self._pd_progress_lock:
                layer_failures = self._store_failure_block_ids[req_id][layer_idx]
                layer_failures.extend(
                    idx - block_id_len
                    for idx, block_id in enumerate(req_meta.full_block_ids[1])
                    if block_id in failed_block_id_set
                )
            if self._enable_failure_escape:
                self._mooncake_plugin.update_need_send(
                    req_id,
                    req_meta.full_block_ids[1],
                    layer_idx,
                    layer_failures,
                )

    @staticmethod
    def _destroy_save_event(event: int) -> None:
        ret = acl.rt.destroy_event(event)
        if ret != 0:
            logger.error("acl.rt.destroy_event failed: event=%s, ret=%s", event, ret)

    def _sync_and_submit_save_layer(
        self, event: int, layer_idx: int, batch: _PrefixSaveBatch
    ) -> None:
        failed_blocks: set[int] = set()
        submitted = 0
        try:
            if batch.slices is None:
                batch.slices = self.prepare_xds_input(
                    batch.block_hashes, batch.block_ids
                )

            with get_module().stream(self._prefix_io_stream):
                ret = acl.rt.stream_wait_event(self._prefix_io_stream.npu_stream, event)
                if ret != 0:
                    raise RuntimeError(f"acl.rt.stream_wait_event failed: {ret}")

                for idx, io_slice in enumerate(batch.slices):
                    io = self._xds_io(
                        io_slice,
                        layer_idx,
                        "prefix_save",
                        batch.batch_id,
                        batch.io_seq,
                        idx,
                    )
                    self._xds_budget.reserve(io.io_num, exact=True)
                    try:
                        self._submit_xds(io, self._prefix_io_stream_id, write=True)
                    except Exception:
                        self._xds_budget.release(io.io_num)
                        raise
                    submitted += 1

                    # A full-size slice can use every slot. Reap it before
                    # reserving slots for the next slice of this layer.
                    try:
                        ret, results = self._wait_xds(io, self._prefix_io_stream_id)
                    except Exception:
                        logger.exception("PUT wait failed: io=%s", io.batch_io_name)
                        failed_blocks.update(io.block_id_list)
                        continue
                    if ret != 0:
                        logger.error(
                            "PUT failed: io=%s, results=%s", io.batch_io_name, results
                        )
                        failed_blocks.update(self._failed_io_blocks(io, results))
        finally:
            try:
                if batch.slices is None:
                    failed_blocks.update(batch.block_ids)
                else:
                    for io_slice in batch.slices[submitted:]:
                        failed_blocks.update(io_slice.block_ids)
                if self._kv_role == "kv_producer":
                    if failed_blocks and self._enable_failure_escape:
                        ret = acl.rt.synchronize_event(event)
                        if ret != 0:
                            raise RuntimeError(
                                f"acl.rt.synchronize_event failed: {ret}"
                            )
                    self._handle_store_failure(
                        layer_idx, sorted(failed_blocks), batch.connector_metadata
                    )
                self._send_save_complete_layer_to_scheduler(
                    batch.req_ids, layer_idx, batch.connector_metadata
                )
            finally:
                self._destroy_save_event(event)

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: "AttentionMetadata",
        connector_metadata: OdKvStorageConnectorMetadata,
        **kwargs,
    ) -> None:
        """Queue the layer's PUT after its KV writes."""
        batch = self._save_batch
        if batch is None or self._kv_role == "kv_consumer":
            return

        layer_idx = extract_layer_index(layer_name)
        layer_end = self._start_layer + self._kv_cache_layer_num
        if not self._start_layer <= layer_idx < layer_end:
            return

        if not batch.block_hashes:
            self._send_save_complete_layer_to_scheduler(
                batch.req_ids, layer_idx, connector_metadata
            )
            return

        stream = get_module().current_stream()
        event, ret = acl.rt.create_event()
        if ret != 0:
            raise RuntimeError(f"acl.rt.create_event failed: {ret}")
        try:
            ret = acl.rt.record_event(event, stream.npu_stream)
            if ret != 0:
                raise RuntimeError(f"acl.rt.record_event failed: {ret}")
            self._save_queue.enqueue(
                self._sync_and_submit_save_layer, event, layer_idx, batch
            )
        except Exception:
            self._destroy_save_event(event)
            raise

    def wait_for_save(self):
        """Finish writes before the forward releases the paged KV buffers."""
        if self._load_batch is not None:
            self._drain_prefetched_loads(self._load_batch)

        self._save_queue.join()
        self._save_batch = None
        self._load_batch = None

    def get_finished(
        self, finished_req_ids: set[str]
    ) -> tuple[Optional[set[str]], Optional[set[str]]]:
        """
        Notifies worker-side connector ids of requests that have
        finished generating tokens.

        Returns:
            ids of requests that have finished asynchronous transfer
            (requests that previously returned True from request_finished()),
            tuple of (sending/saving ids, recving/loading ids).
            The finished saves/sends req ids must belong to a set provided in a
            call to this method (this call or a prior one).
        """

        # in OdKvStorageConnector we only process done recv, as data is in storage
        done_recving = set()
        recv_to_del = []
        # logger.error(f"rank {self._tp_rank} {self._recv_pd_resource_tracker.request_resources}")
        for req_id, req_resource in list(
            self._recv_pd_resource_tracker.request_resources.items()
        ):
            if req_resource.acknowledged and not req_resource.reported:
                done_recving.add(req_id)
                self._load_failure_block_ids.update(req_resource.failed_block_ids)
                req_resource.reported = True
                recv_to_del.append(req_id)

        done_sending = set()
        if self._kv_role == "kv_producer":
            with self._pd_progress_lock:
                # D can acknowledge before P finishes its request.
                self._pd_finished_req_ids.update(
                    req_id
                    for req_id in finished_req_ids
                    if req_id in self._pd_ready_layer_end
                    or req_id in self._req_send_finish_set
                )
                done_sending = self._req_send_finish_set & self._pd_finished_req_ids
                self._req_send_finish_set.difference_update(done_sending)
                self._pd_finished_req_ids.difference_update(done_sending)

        # pop resources for all completed task
        for req_id in recv_to_del:
            self._recv_pd_resource_tracker.request_resources.pop(req_id)

        return done_sending, done_recving

    def get_block_ids_with_load_errors(self) -> set[int]:
        """
        Get the set of block IDs that failed to load.

        Returns:
            Set of block IDs that encountered load errors.
            Empty set if no load errors occurred.

        Notes:
            - Applies to both sync- and async-loading requests.
            - Async loading: failed blocks may be reported in any forward pass
              up to and including the pass where the request ID is returned by
              `get_finished()`. Even if failures occur, the request must still
              be reported via `get_finished()`, and the failed block IDs must
              appear here no later than that same pass.
            - Sync loading: failed blocks should be reported in the forward
              pass in which they are detected.
        """
        load_fail_block_ids = self._load_failure_block_ids.copy()

        # logger.warning(f"{load_fail_block_ids=}")

        for block_id in load_fail_block_ids:
            self._load_failure_block_ids.remove(block_id)
        return load_fail_block_ids
