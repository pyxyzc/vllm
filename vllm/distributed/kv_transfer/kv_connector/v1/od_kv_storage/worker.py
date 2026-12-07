import asyncio
import collections
import math
from multiprocessing.shared_memory import SharedMemory
import os
import queue
import threading
import time
from typing import TYPE_CHECKING, Optional
from vllm.config.vllm import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.od_kv_storage.common import G_BATCH_IO_ACCEPTABLE_LENGTH, G_BEST_LAYER_RATE, G_STORAGE_ACCEPTABLE_LENGTH, PIPE_PATH, SHM_NAME, PdDisaggReqMeta, PdDisaggRequest, PdDisaggResponse, PdDisaggWorkerReqResource, PdDisaggWorkerResourceTracker, OdKvStorageConnectorMetadata, WorkerBatchIoMetadata, extract_layer_index, get_event_pipe, get_module, get_shared_mem_resources, get_stream_id, zmq_ctx
from vllm.distributed.kv_transfer.kv_connector.v1.od_kv_storage.mooncake_plugin import MooncakeConnectorWorkerPlugin, PullReqMeta
from vllm.distributed.kv_transfer.kv_connector.v1.od_kv_storage.task_queue import TaskQueue
from vllm.distributed.kv_transfer.kv_connector.v1.od_kv_storage.time_counter import timeit
from vllm.distributed.kv_transfer.kv_connector.v1.od_kv_storage.xpu_interface import XPUStorageInterface
from vllm.distributed.parallel_state import get_pp_group, get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size, get_world_group
from vllm.distributed.utils import get_pp_indices
from vllm.logger import init_logger
from vllm.utils.network_utils import make_zmq_path

from concurrent.futures import Future

import torch
import zmq
import acl

import string
import secrets

if TYPE_CHECKING:
    from vllm.v1.attention.backend import AttentionMetadata
    from vllm.forward_context import ForwardContext


logger = init_logger(__name__)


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
        self._total_num_hidden_layers: int = getattr(hf_text_config, "num_nextn_predict_layers", 0)
        if self._total_num_hidden_layers == 0:
            self._total_num_hidden_layers = getattr(hf_text_config, "num_hidden_layers", 0)
        self._start_layer, self._end_layer = get_pp_indices(self._total_num_hidden_layers, self._pp_rank, self._pp_size)
        

        # jyf add
        self._kv_cache: dict[str, torch.Tensor] = {}
        self._kv_cache_list: list[torch.Tensor] = []
        self._kv_cache_layer_num: int = 0

        self._load_input: list[list[WorkerBatchIoMetadata]] = []
        self._store_input: list[list[WorkerBatchIoMetadata]] = []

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
        self._recv_pd_resource_tracker: PdDisaggWorkerResourceTracker = PdDisaggWorkerResourceTracker(self._device_type)

        self._load_stream = get_module().Stream()
        self._load_stream_id = get_stream_id(self._load_stream)
        self._load_wait_stream = get_module().Stream()
        self._load_wait_stream_id = get_stream_id(self._load_wait_stream)
        self._store_stream = get_module().Stream()
        self._store_stream_id = get_stream_id(self._store_stream)
        self._pd_async_load_stream = [get_module().Stream() for _ in range(0, 16)]
        self._pd_async_load_stream_id = [get_stream_id(pd_async_load_stream) \
            for pd_async_load_stream in self._pd_async_load_stream]
        self._pd_async_load_stream_prev: int = 0

        self._batch_to_req: dict[int, list[str]] = dict()
        self._batch_id: int = None
        self._io_seq: int = 0

        # storage interface to IO with storage
        self._storage_interface: XPUStorageInterface = XPUStorageInterface(self._device_type, self._vllm_config)
        # a block's size for IO
        self._physical_key_block_size: int = 0
        self._physical_val_block_size: int = 0
        self._block_one_layer_len: int = 0
        self._storage_block_one_layer_len: int = 0

        # communicate with scheduler
        self._raw_shm: SharedMemory
        self._shared_memory: memoryview
        self._raw_shm, self._shared_memory = get_shared_mem_resources(
            SHM_NAME, self._vllm_config.parallel_config.tensor_parallel_size * 8, self._vllm_config.kv_transfer_config.engine_id) # 8 is for int64

        self._scheduler_host: str = vllm_config.kv_transfer_config.get_from_extra_config("scheduler_host", "localhost")
        self._scheduler_port: int = vllm_config.kv_transfer_config.get_from_extra_config("scheduler_port", 64127)
        get_event_pipe(PIPE_PATH + self._vllm_config.kv_transfer_config.engine_id)
        self._early_reqponse_write_event_fd: int = os.open(PIPE_PATH + self._vllm_config.kv_transfer_config.engine_id, os.O_RDWR | os.O_NONBLOCK)
        
        # listen same rank layer request
        self._pd_listen_host: str = self._vllm_config.kv_transfer_config.get_from_extra_config("pd_listen_host", "localhost")
        self._pd_listen_port: int = self._vllm_config.kv_transfer_config.get_from_extra_config("pd_listen_port", 42343)
        ready_event: threading.Event = threading.Event()
        self._decode_layer_request_listener_t: threading.Thread = threading.Thread(
            target=self._decode_layer_request_listener,
            args=(ready_event,),
            daemon=True,
            name="decode_layer_request_listener")
        self._decode_layer_request_listener_t.start()
        ready_event.wait()  # Wait for listener ZMQ socket to be ready.

        self._req_complete_layer_num: dict[str, int] = collections.defaultdict(int) # str, int
        self._req_send_finish_set: set[str] = set()

        # for async layer load
        self._async_layer_load_task_queue: TaskQueue = TaskQueue()
        self._async_layer_load_task_queue.start_worker()
        self._done_record_event_queue: queue.Queue = queue.Queue()

        # device_id for A3
        self._device_id = get_module().current_device() % 2

        # load failure tracker
        self._load_failure_block_ids: set[int] = set()
        self._store_failure_block_ids: dict[str, dict[int, list[int]]] = collections.defaultdict(lambda: collections.defaultdict(list))

        # mooncake escape
        self._enable_failure_escape: bool = self._vllm_config.kv_transfer_config.get_from_extra_config("enable_failure_escape", True)
        if self._enable_failure_escape:
            self._mooncake_plugin: MooncakeConnectorWorkerPlugin = MooncakeConnectorWorkerPlugin(self._vllm_config, self._engine_id)


    def _decode_layer_request_listener(self, ready_event: threading.Event):
        """Background thread for getting new Mooncake handshakes."""

        host: str = self._pd_listen_host
        port: int = self._pd_listen_port + self._dp_rank * self._pp_size * self._tp_size + self._pp_rank * self._tp_size + self._tp_rank

        # Listen for new requests decode for layer update.
        path = make_zmq_path("tcp", host, port)
        logger.info(
            f"{self._tp_rank=}, {self._pp_rank=}, {self._dp_rank=}, decode request starting listening on path: {path}")

        with zmq_ctx(zmq.ROUTER, path) as sock:
            ready_event.set()
            while True:
                identity, _, metadata_bytes = sock.recv_multipart()
                packet = PdDisaggRequest.from_bytes(metadata_bytes)

                new_layers = []
                failed_block_ids = []
                for transfer_id, complete_layer_num in zip(packet.transfer_id, packet.layer_id):
                    full_layer_num = self._end_layer
                    new_layer_num = self._req_complete_layer_num.get(transfer_id, full_layer_num - 1) + 1
                    # if new_layer_num == self._kv_cache_layer_num:
                    #     self._req_complete_layer_num.pop(req_id, None)
                    new_layers.append(new_layer_num)
                    layer_failed_block_idxs = [self._store_failure_block_ids[transfer_id][layer_idx] 
                        for layer_idx in range(complete_layer_num, new_layer_num)]
                    failed_block_ids.append(layer_failed_block_idxs)
                    
                    # del
                    if new_layer_num == self._end_layer:
                        self._store_failure_block_ids.pop(transfer_id, None)
                        self._req_send_finish_set.add(transfer_id)

                reponse_packet = PdDisaggResponse(packet.req_id, packet.transfer_id, layer_id=new_layers, store_failed_block_idxs=failed_block_ids)
                sock.send_multipart((identity, b"", reponse_packet.to_bytes()))

                # del send finish
                logger.info(f"rank {self._tp_rank} req {packet.req_id} send back layer num {new_layers}")

    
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
                kv_cache_lens.append(self._kv_cache_list[i].element_size() * self._kv_cache_list[i].nelement())
            else:
                # key
                kv_cache_addrs.append(self._kv_cache_list[i][0].data_ptr())
                kv_cache_lens.append(self._kv_cache_list[i][0].element_size() * self._kv_cache_list[i][0].nelement())
                # value
                kv_cache_addrs.append(self._kv_cache_list[i][1].data_ptr())
                kv_cache_lens.append(self._kv_cache_list[i][1].element_size() * self._kv_cache_list[i][1].nelement())

        self._storage_interface.xds_init(kv_cache_addrs, kv_cache_lens)
        if self._use_mla and self._device_type == "cuda":
            self._physical_key_block_size = self._kv_cache_list[0][0].element_size() * self._kv_cache_list[0][0].nelement()
            self._physical_val_block_size = 0
            self._block_one_layer_len = self._physical_key_block_size
            self._storage_block_one_layer_len = self._block_one_layer_len
        elif self._use_mla and self._device_type == "npu":
            self._physical_key_block_size = self._kv_cache_list[0][0][0].element_size() * self._kv_cache_list[0][0][0].nelement()
            self._physical_val_block_size = self._kv_cache_list[0][1][0].element_size() * self._kv_cache_list[0][1][0].nelement()
            self._block_one_layer_len = self._physical_key_block_size + self._physical_val_block_size
            self._storage_block_one_layer_len = self._block_one_layer_len
        else:
            self._physical_key_block_size = self._kv_cache_list[0][0][0].element_size() * self._kv_cache_list[0][0][0].nelement()
            self._physical_val_block_size = self._kv_cache_list[0][1][0].element_size() * self._kv_cache_list[0][1][0].nelement()
            self._block_one_layer_len = self._physical_key_block_size + self._physical_val_block_size
            self._storage_block_one_layer_len = self._block_one_layer_len * get_tensor_model_parallel_world_size()
        self._key_len_divide_ratio = int(math.ceil(self._physical_key_block_size / G_STORAGE_ACCEPTABLE_LENGTH))
        self._val_len_divide_ratio = int(math.ceil(self._physical_val_block_size / G_STORAGE_ACCEPTABLE_LENGTH))

        if self._enable_failure_escape:
            copnverted_kv_caches = dict()
            for layer_name, layer_cache in kv_caches.items():
                if type(layer_cache) == tuple:
                    copnverted_kv_caches[layer_name] = [layer_cache[0], layer_cache[1]]
                else:
                    copnverted_kv_caches[layer_name] = layer_cache
            self._mooncake_plugin.register_kv_caches(copnverted_kv_caches)

        logger.warning(f"{self._physical_key_block_size=} {self._physical_val_block_size=}, {self._block_one_layer_len=}")
        logger.warning("end init kv cache")

        return

    def _read_blocks_wait_task(
        self,
        io_metadata_list: list[WorkerBatchIoMetadata],
        stream_idx: int
    ) -> None:
        for io_metadata in io_metadata_list:
            ret, result_list = self._storage_interface.xds_wait(io_metadata.batch_io_name,
                io_metadata.io_num, self._pd_async_load_stream_id[stream_idx])
            if ret != 0:
                logger.error(f"async read failed! io: {io_metadata.batch_io_name}, result_list: {result_list}")
                fail_idx = [index for index, val in enumerate(result_list) if val > 0]
                failed_block_ids = [io_metadata.block_id_list[i] for i in fail_idx]
                self._load_failure_block_ids.update(failed_block_ids)


    def _read_blocks(
        self,
        path: str,
        metas: list[tuple[str, PdDisaggReqMeta]],
        stream_idx: int,
        wait_queue: queue.Queue,
        io_seq: int,
    ) -> None:
        # logger.info(f"start to async load request: {metas}")
        request_num = len(metas)
        req_id_set = set()
        req_batch_ids: dict[str, int] = {}

        for request_id, meta in metas:
            req_batch_ids[request_id] = self._storage_interface._str_to_int_id(request_id)
            if request_id not in self._recv_pd_resource_tracker.request_resources.keys():
                self._recv_pd_resource_tracker.request_resources[request_id] = PdDisaggWorkerReqResource(
                    block_ids=meta.local_block_ids,
                    block_hashes=meta.remote_block_hashes,
                    local_complete_layer_num=self._start_layer,
                    #remote_complete_layer_num=meta.remote_complete_layer_num,
                    remote_complete_layer_num=self._start_layer, # we make this to let worker get newest prefill result
                    layer_failed_block_idx=[],
                    reported=False,
                    transfer_id=meta.transfer_id,
                    remote_bootstrap_addr=meta.remote_bootstrap_addr
                )
            req_id_set.add(request_id)

        if self._tp_rank == 0:
            for request_id in req_id_set:
                logger.info(
                    "[OD] pull start io_seq=%s path=%s req_id=%s batch_id=%s",
                    io_seq, path, request_id, req_batch_ids[request_id])

        # TODO: retry
        # single_retry_deley_time = 0.001
        # retry_stat = collections.defaultdict(lambda: (0, 0, 0)) # retry_times, last_retried, previopus_layer
        
        with get_module().stream(self._pd_async_load_stream[stream_idx]):
            while req_id_set:
                requests_read_new_layer = []
                input_param_arr = []
                requests_transfer_layer = dict()

                for request_id in req_id_set:
                    req_resource = self._recv_pd_resource_tracker.request_resources.get(request_id, None)
                    if req_resource is None:
                        # double check for abnormal
                        # in past versions the cycle begins with "for request_id, meta in metas:"
                        # when request in metas are in different states, req_resource can be removed and visited again.
                        continue
                    if req_resource.local_complete_layer_num != req_resource.remote_complete_layer_num:
                        requests_read_new_layer.append(request_id)
                        requests_transfer_layer[request_id] = list(range(req_resource.local_complete_layer_num, req_resource.remote_complete_layer_num))
                    for idx in range(req_resource.local_complete_layer_num, req_resource.remote_complete_layer_num):
                        # mr_id_list
                        # block_hash_list
                        # hbm_addr_list
                        # storage_offset_list
                        # length_list
                        length = len(req_resource.block_hashes)
                        failed_idxs = req_resource.layer_failed_block_idx[idx]
                        filtered_block_hashes = [req_resource.block_hashes[i] for i in range(0, length) if i - length not in failed_idxs]
                        filtered_block_ids = [req_resource.block_ids[i] for i in range(0, length) if i - length not in failed_idxs]
                        self.prepare_xds_input(
                            input_param_arr, idx, filtered_block_hashes, filtered_block_ids,
                            "async_load", req_batch_ids[request_id], io_seq)

                # flat to 1D
                input_param_arr_flatten: list[WorkerBatchIoMetadata] =  [item for sublist in input_param_arr for item in sublist]
                wait_futures = []
                submit_error = None

                try:
                    for io_metadata in input_param_arr_flatten:
                        
                        # logger.info(
                            # "[AIV_GET] [READ] pid=%d rank=%s request=%s lens=%d",
                            # os.getpid(),
                            # self._tp_rank,
                            # io_metadata.batch_io_name,
                            # len(io_metadata.length_list),
                        # )
                        self._storage_interface.xds_get(
                            req_id=io_metadata.batch_io_name,
                            mr_id_list=io_metadata.mr_id_list,
                            block_hash_list=io_metadata.block_hash_list,
                            hbm_addr_list=io_metadata.hbm_addr_list,
                            storage_offset_list=io_metadata.storage_offset_list,
                            length_list=io_metadata.length_list,
                            stream_id=self._pd_async_load_stream_id[stream_idx],
                        )

                        future = Future()
                        wait_queue.put(([io_metadata], future))
                        wait_futures.append(future)
                    
                    # here we plugin mooncake transfer
                    if self._enable_failure_escape:
                        engine_id = metas[0][1].remote_engine_id
                        pull_req_meta_dict = dict()
                        for request_id in req_id_set:
                            if request_id not in requests_transfer_layer.keys():
                                continue
                            req_resource = self._recv_pd_resource_tracker.request_resources.get(request_id, None)
                            pull_req_meta_dict[request_id] = PullReqMeta(
                                d_req_id=request_id,
                                transfer_id=req_resource.transfer_id,
                                local_block_ids=[req_resource.block_ids],
                                remote_engine_id=engine_id,
                                remote_bootstrap_addr=req_resource.remote_bootstrap_addr,
                                layer_idxs=requests_transfer_layer[request_id]
                            )
                        if len(pull_req_meta_dict) > 0:
                            self._mooncake_plugin.start_load_kv({engine_id: pull_req_meta_dict})
                except Exception as exc:
                    submit_error = exc
                
                # submit wait task 
                
                # logger.info(f"rank {self._tp_rank} start wait read")
                # self._read_blocks_wait_task(input_param_arr_flatten, stream_idx)
                # logger.info(f"rank {self._tp_rank} end wait read")
                
                # OD_DEBUG
                # 提交阶段结束后，才等待本轮全部结果。
                # 某个 Future 抛异常时，也继续收集其他已入队 batch 的结果。
                wait_errors = []
                for future in wait_futures:
                    try:
                        future.result()
                    except Exception as exc:
                        wait_errors.append(exc)

                for exc in wait_errors:
                    logger.error("XDS wait failed: %r", exc)

                if submit_error is not None:
                    raise submit_error
                if wait_errors:
                    raise wait_errors[0]
                
                for request_id in requests_read_new_layer:
                    self._recv_pd_resource_tracker.request_resources[request_id].local_complete_layer_num = \
                        self._recv_pd_resource_tracker.request_resources[request_id].remote_complete_layer_num
                    if self._recv_pd_resource_tracker.request_resources[request_id].local_complete_layer_num == self._end_layer:
                        req_id_set.remove(request_id)

                # send request to prefill
                query_req_ids = []
                query_transfer_ids = []
                query_layer_nums = []
                for request_id in req_id_set:
                    # TODO: retry
                    # if self._recv_pd_resource_tracker.request_resources[request_id].local_complete_layer_num == retry_stat[request_id][2]:
                    #     # case: last == this, retry involved 
                    #     if time.perf_counter() - retry_stat[request_id][1] <= single_retry_deley_time * retry_stat[request_id][0]:
                    #         # not ready for query
                    #         continue
                    req_resource = self._recv_pd_resource_tracker.request_resources.get(request_id, None)
                    query_req_ids.append(request_id)
                    query_transfer_ids.append(req_resource.transfer_id)
                    query_layer_nums.append(self._recv_pd_resource_tracker.request_resources[request_id].local_complete_layer_num)

                with zmq_ctx(zmq.REQ, path) as sock:
                    request = PdDisaggRequest(req_id=query_req_ids, transfer_id=query_transfer_ids, layer_id=query_layer_nums)
                    pay_load = request.to_bytes()
                    sock.send(pay_load)
                    if self._tp_rank == 0:
                        logger.info(f"[OD] rank {self._tp_rank} reqs {query_req_ids} send query")
                    resp_data = sock.recv()
                    response = PdDisaggResponse.from_bytes(resp_data)
                    if self._tp_rank == 0:
                        logger.info(f"[OD] rank {self._tp_rank} reqs {query_req_ids} get result {response.layer_id}")

                    for idx in range(0, len(response.req_id)):
                        self._recv_pd_resource_tracker.request_resources[response.req_id[idx]].remote_complete_layer_num = response.layer_id[idx]
                        self._recv_pd_resource_tracker.request_resources[response.req_id[idx]].layer_failed_block_idx.extend(response.store_failed_block_idxs[idx])
                        
                        # TODO: retry
                        # # update retry
                        # if retry_stat[idx][2] == response.layer_id[idx]:
                        #     # plus retry
                        #     retry_stat[idx][0] += 1
                        #     retry_stat[idx][1] = time.perf_counter()
                        # else:
                        #     # clear retry
                        #     retry_stat[idx][0] = 0
                        #     retry_stat[idx][2] = response.layer_id[idx]
            if self._tp_rank == 0:
                logger.info(f"[OD] {path} finish recving")

    
    def group_kv_pull(self, metadata: OdKvStorageConnectorMetadata):
        kv_pulls = collections.defaultdict(list)
        tp_rank = self._tp_rank
        for req_id, meta in metadata.pd_disagg_request_meta.items():
            # logger.debug(
                # "start_load_kv for request %s from remote engine. "
                # "Num local_block_ids: %s.", req_id, len(meta.local_block_ids))
            path = make_zmq_path("tcp", meta.remote_host,
                meta.remote_port + self._dp_rank * self._pp_size * self._tp_size + self._pp_rank * self._tp_size + self._tp_rank)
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

        def wait_task(wait_queue, stream_idx, context):
            while True:
                task = wait_queue.get()
                try:
                    if task is None:
                        return

                    io_metadata_list, future = task
                    try:
                        ret = acl.rt.set_context(context)
                        if ret != 0:
                            raise RuntimeError(
                                f"set wait thread ACL context failed: ret={ret}"
                            )

                        self._read_blocks_wait_task(io_metadata_list, stream_idx)
                    except Exception as exc:
                        future.set_exception(exc)
                    else:
                        future.set_result(None)
                finally:
                    wait_queue.task_done()

        def send_task(path, metas, stream_idx, context, wait_queue, io_seq):
            try:
                ret = acl.rt.set_context(context)
                if ret != 0:
                    raise RuntimeError(
                        f"set send thread ACL context failed: ret={ret}"
                    )

                self._read_blocks(path, metas, stream_idx, wait_queue, io_seq)
            finally:
                wait_queue.put(None)

        for path, metas in grouped_req.items():
            stream_idx = self._pd_async_load_stream_prev
            io_seq = self._io_seq
            self._io_seq += 1
            wait_queue = queue.Queue(maxsize=16)

            wait_thread = threading.Thread(
                target=wait_task,
                args=(wait_queue, stream_idx, context),
                name="wait_thread",
            )
            send_thread = threading.Thread(
                target=send_task,
                args=(path, metas, stream_idx, context, wait_queue, io_seq),
                name="send_thread",
            )

            wait_thread.start()
            try:
                send_thread.start()
            except Exception:
                wait_queue.put(None)
                raise
            self._pd_async_load_stream_prev = (
                stream_idx + 1
            ) % len(self._pd_async_load_stream)

    def prepare_xds_input(self,
        input_arr: list[list[WorkerBatchIoMetadata]],
        layer_idx: int,
        block_hashes: list[int],
        block_ids: list[int],
        appending: str,
        batch_id: int,
        io_seq: int
    ):
        block_num = len(block_hashes)
        # device_id
        # req_id
        mr_id_list = []
        block_hash_list = []
        hbm_addr_list = []
        storage_offset_list = []
        length_list = []
        block_id_list = []
        if self._use_mla and self._device_type == "cuda":
            # req_id
            # input_arr.append(self._batch_id)

            # mr_id_list
            mr_id_list.extend([layer_idx - self._start_layer] * block_num * self._key_len_divide_ratio)
            # block_hash_list
            block_hash_list.extend(block_hashes * self._key_len_divide_ratio)
            # hbm_addr_list
            # input_arr.extend([block_id * self._physical_key_block_size for block_id in block_ids])
            hbm_addr_list.extend([block_id * self._physical_key_block_size + ratio_idx * G_STORAGE_ACCEPTABLE_LENGTH for ratio_idx in range(0, self._key_len_divide_ratio) for block_id in block_ids])
            # storage_offset_list
            storage_offset_list.extend([layer_idx * self._storage_block_one_layer_len + ratio_idx * G_STORAGE_ACCEPTABLE_LENGTH for ratio_idx in range(0, self._key_len_divide_ratio) for block_id in block_ids])
            # length_list
            length_list.extend([min(self._physical_key_block_size - ratio_idx * G_STORAGE_ACCEPTABLE_LENGTH, G_STORAGE_ACCEPTABLE_LENGTH) for ratio_idx in range(0, self._key_len_divide_ratio) for block_id in block_ids])
            # block_id_list
            block_id_list.extend(block_ids * self._key_len_divide_ratio)
        elif self._use_mla and self._device_type == "npu":
            # req_id
            # input_arr.append(self._batch_id)
            # mr_id_list
            mr_id_list.extend([(layer_idx - self._start_layer) * 2] * block_num * self._key_len_divide_ratio + [(layer_idx - self._start_layer) * 2 + 1] * block_num * self._val_len_divide_ratio)
            # block_hash_list
            block_hash_list.extend(block_hashes * self._key_len_divide_ratio + block_hashes * self._val_len_divide_ratio)
            # hbm_addr_list
            # [j for i in range(1, 10, 3) for j in range(i, i + 3)]
            hbm_addr_list.extend([block_id * self._physical_key_block_size + ratio_idx * G_STORAGE_ACCEPTABLE_LENGTH for ratio_idx in range(0, self._key_len_divide_ratio) for block_id in block_ids])
            hbm_addr_list.extend([block_id * self._physical_val_block_size + ratio_idx * G_STORAGE_ACCEPTABLE_LENGTH for ratio_idx in range(0, self._val_len_divide_ratio) for block_id in block_ids])
            # storage_offset_list
            storage_offset_list.extend([layer_idx * self._storage_block_one_layer_len + ratio_idx * G_STORAGE_ACCEPTABLE_LENGTH for ratio_idx in range(0, self._key_len_divide_ratio) for block_id in block_ids])
            storage_offset_list.extend([layer_idx * self._storage_block_one_layer_len + self._physical_key_block_size + ratio_idx * G_STORAGE_ACCEPTABLE_LENGTH for ratio_idx in range(0, self._val_len_divide_ratio) for block_id in block_ids])
            # length_list
            length_list.extend([min(self._physical_key_block_size - ratio_idx * G_STORAGE_ACCEPTABLE_LENGTH, G_STORAGE_ACCEPTABLE_LENGTH) for ratio_idx in range(0, self._key_len_divide_ratio) for block_id in block_ids])
            length_list.extend([min(self._physical_val_block_size - ratio_idx * G_STORAGE_ACCEPTABLE_LENGTH, G_STORAGE_ACCEPTABLE_LENGTH) for ratio_idx in range(0, self._val_len_divide_ratio) for block_id in block_ids])
            # block_id_list
            block_id_list.extend(block_ids * self._key_len_divide_ratio)
            block_id_list.extend(block_ids * self._val_len_divide_ratio)
        else:
            # req_id
            # input_arr.append(self._batch_id)
            # mr_id_list
            mr_id_list.extend([(layer_idx - self._start_layer) * 2] * block_num * self._key_len_divide_ratio + [(layer_idx - self._start_layer) * 2 + 1] * block_num * self._val_len_divide_ratio)
            # block_hash_list
            block_hash_list.extend(block_hashes * self._key_len_divide_ratio + block_hashes * self._val_len_divide_ratio)
            # hbm_addr_list
            # [j for i in range(1, 10, 3) for j in range(i, i + 3)]
            hbm_addr_list.extend([block_id * self._physical_key_block_size + ratio_idx * G_STORAGE_ACCEPTABLE_LENGTH for ratio_idx in range(0, self._key_len_divide_ratio) for block_id in block_ids])
            hbm_addr_list.extend([block_id * self._physical_val_block_size + ratio_idx * G_STORAGE_ACCEPTABLE_LENGTH for ratio_idx in range(0, self._val_len_divide_ratio) for block_id in block_ids])
            # storage_offset_list
            storage_offset_list.extend([layer_idx * self._storage_block_one_layer_len + self._tp_rank * self._block_one_layer_len + ratio_idx * G_STORAGE_ACCEPTABLE_LENGTH for ratio_idx in range(0, self._key_len_divide_ratio) for block_id in block_ids])
            storage_offset_list.extend([layer_idx * self._storage_block_one_layer_len + self._tp_rank * self._block_one_layer_len + self._physical_key_block_size + ratio_idx * G_STORAGE_ACCEPTABLE_LENGTH for ratio_idx in range(0, self._val_len_divide_ratio) for block_id in block_ids])
            # length_list
            length_list.extend([min(self._physical_key_block_size - ratio_idx * G_STORAGE_ACCEPTABLE_LENGTH, G_STORAGE_ACCEPTABLE_LENGTH) for ratio_idx in range(0, self._key_len_divide_ratio) for block_id in block_ids])
            length_list.extend([min(self._physical_val_block_size - ratio_idx * G_STORAGE_ACCEPTABLE_LENGTH, G_STORAGE_ACCEPTABLE_LENGTH) for ratio_idx in range(0, self._val_len_divide_ratio) for block_id in block_ids])
            # block_id_list
            block_id_list.extend(block_ids * self._key_len_divide_ratio)
            block_id_list.extend(block_ids * self._val_len_divide_ratio)

        slice_count = int(math.ceil(len(block_id_list) / G_BATCH_IO_ACCEPTABLE_LENGTH))
        sub_arr = []
        for idx in range(0, slice_count):
            start = idx * G_BATCH_IO_ACCEPTABLE_LENGTH
            end = (idx + 1) * G_BATCH_IO_ACCEPTABLE_LENGTH

            sub_arr.append(
                WorkerBatchIoMetadata.from_params(
                    batch_io_name= f"{batch_id}_{io_seq}_{layer_idx}_{appending}_{idx}",
                    layer_idx=layer_idx,
                    mr_id_list=mr_id_list[start:end],
                    block_hash_list=block_hash_list[start:end],
                    hbm_addr_list=hbm_addr_list[start:end],
                    storage_offset_list=storage_offset_list[start:end],
                    length_list=length_list[start:end],
                    block_id_list=block_id_list[start:end]
                )
            )
        input_arr.append(sub_arr)


    def _async_submit_load_task(self):
        with get_module().stream(self._load_stream):
            for i in range(self._start_layer, self._end_layer):
                layer_input = self._load_input[i]
                if layer_input:
                    layer_input[0].load_started_at = time.perf_counter()
                for io_metadata in layer_input:
                    # logger.info(
                        # "[AIV_GET] [LOAD] pid=%d rank=%s request=%s lens=%d",
                        # os.getpid(),
                        # self._tp_rank,
                        # io_metadata.batch_io_name,
                        # len(io_metadata.length_list),
                    # )
                    self._storage_interface.xds_get(
                        req_id=io_metadata.batch_io_name,
                        mr_id_list=io_metadata.mr_id_list,
                        block_hash_list=io_metadata.block_hash_list,
                        hbm_addr_list=io_metadata.hbm_addr_list,
                        storage_offset_list=io_metadata.storage_offset_list,
                        length_list=io_metadata.length_list,
                        stream_id=self._load_stream_id
                    )

                    if self._device_type == "cuda":
                        self._done_record_event_queue.put(1)


    @timeit
    def start_load_kv(self, forward_context: "ForwardContext",
                      connector_metadata: OdKvStorageConnectorMetadata) -> None:
        """Start loading the KV cache from the connector buffer to vLLM's 
        paged KV buffer.

        Args:
            forward_context (ForwardContext): the forward context.
            **kwargs: additional arguments for the load operation

        Note:
            The number of elements in kv_caches and layer_names should be 
            the same.
        """
        tp_rank = self._tp_rank


        # OD_DEBUG
        if self._kv_role == "kv_consumer":
            self._load_input = []
            self._store_input = []
            req_ids = list(connector_metadata.pd_disagg_request_meta.keys())
            if req_ids:
                self._batch_id = self._storage_interface._str_to_int_id(req_ids[0])
                if self._tp_rank == 0:
                    for req_id in req_ids:
                        logger.error(
                            "[OD] batch_id: %s, req_id: %s",
                            self._storage_interface._str_to_int_id(req_id), req_id)

            self.start_pd_pull_layer(
                forward_context,
                connector_metadata,
            )
            return
        # prefill prefix cache
        
        # call load
        req_ids = list(connector_metadata.request_meta.keys())

        if not req_ids:
            self._load_input = []
            self._store_input = []
            return

        self._batch_id = self._storage_interface._str_to_int_id(req_ids[0])
        self._batch_to_req[self._batch_id] = req_ids
        io_seq = self._io_seq
        self._io_seq += 1

        hit_hashes = []
        hit_block_ids = []
        store_hashes = []
        store_block_ids = []
        for _, req_meta in connector_metadata.request_meta.items():
            hit_hashes.extend([int(x) for x in req_meta.storage_hit_block_ids[0]])
            hit_block_ids.extend(req_meta.storage_hit_block_ids[1])
            store_hashes.extend([int(x) for x in req_meta.persistent_block_ids[0]])
            store_block_ids.extend(req_meta.persistent_block_ids[1])

        hit_block_num = len(hit_hashes)
        store_block_num = len(store_hashes)

        self._load_input = []
        self._store_input = []

        # make load input
        if len(hit_hashes) > 0:
            for i in range(self._kv_cache_layer_num):
                # req_id
                # mr_id_list
                # block_hash_list
                # hbm_addr_list
                # storage_offset_list
                # length_list
                self.prepare_xds_input(self._load_input, i, hit_hashes, hit_block_ids, "prefix_load", self._batch_id, io_seq)
        if store_hashes:
            block_keys_by_slice = None
            for i in range(self._kv_cache_layer_num):
                self.prepare_xds_input(
                    self._store_input, i, store_hashes, store_block_ids,
                    "prefix_save", self._batch_id, io_seq,
                )
                layer_input = self._store_input[-1]
                # Each layer uses the same K/V hash order and slice boundaries.
                if self._device_type == "npu" and block_keys_by_slice is None:
                    block_keys_by_slice = [
                        self._storage_interface.batch_get_block_key(io.block_hash_list)
                        for io in layer_input
                    ]
                for slice_idx, io in enumerate(layer_input):
                    io.io_id = self._storage_interface._str_to_int_id(io.batch_io_name)
                    if block_keys_by_slice is not None:
                        io.block_key_list = block_keys_by_slice[slice_idx]
        if len(hit_hashes) > 0:
            #logger.warning(f"the input paras for a read: {self._load_input[0]}")
            self._async_layer_load_task_queue.enqueue(self._async_submit_load_task)
        return

    
    @timeit
    def wait_for_layer_load(self, layer_name: str) -> None:
        """Blocking until the KV for a specific layer is loaded into vLLM's
        paged buffer. 
        
        This interface will be useful for layer-by-layer pipelining.

        Args:
            layer_name: the name of that layer
        """
        # no load
        if len(self._load_input) == 0:
            #logger.error(f"wait_for_layer_load return immediately")
            return

        layer_idx = extract_layer_index(layer_name)

        layer_input = self._load_input[layer_idx]
        io_count = len(layer_input)
        if not io_count:
            return

        wait_started_at = time.perf_counter()
        for io_index, io_metadata in enumerate(layer_input, 1):
            ret, result_list = self._storage_interface.xds_wait(
                io_metadata.batch_io_name,
                io_metadata.io_num,
                stream_id=self._load_wait_stream_id
            )

            if self._device_type == "cuda":
                # wait for load finish
                g = self._done_record_event_queue.get()

            if io_index == io_count:
                wait_finished_at = time.perf_counter()
                load_started_at = layer_input[0].load_started_at
                submit_ms = (
                    f"{(wait_finished_at - load_started_at) * 1000:.3f}"
                    if load_started_at is not None and load_started_at <= wait_finished_at
                    else "n/a"
                )
                wait_ms = (wait_finished_at - wait_started_at) * 1000
                print(
                    f"xds_get batch={self._batch_id} layer={layer_idx} io_count={io_count} "
                    f"wait_ms={wait_ms:.3f} submit_to_wait_done_ms={submit_ms}"
                )

            # TODO: add failure management
            if ret != 0:
                logger.error(f"get failed! io: {io_metadata.batch_io_name}, result_list: {result_list}")
                fail_idx = [index for index, val in enumerate(result_list) if val > 0]
                failed_block_ids = [io_metadata.block_id_list[i] for i in fail_idx]
                self._load_failure_block_ids.update(failed_block_ids)

        # print("[Decde] wait_for_layer_load")
        return


    def _send_save_complete_layer_to_scheduler(self, req_ids: list[str], layer_idx: int,
        connector_metadata: OdKvStorageConnectorMetadata):

        # logger.warning(f"income layer completion: req_id {req_ids}, layer_num {layer_idx}")

        self._shared_memory[self._tp_rank] = layer_idx

        # fist check if req is last prefill chunk
        need_send = False
        for req_id in req_ids:
            if connector_metadata.request_meta[req_id].is_last_chunk:
                need_send = True
                break
        
        if not need_send:
            return

        if self._kv_role == "kv_producer":
            for req_id in req_ids:
                self._req_complete_layer_num[req_id] = layer_idx

        if self._kv_role == "kv_producer" and layer_idx == int(self._total_num_hidden_layers * G_BEST_LAYER_RATE):
            # to adjust pp, pipe is not a proper choice
            # os.write(self._early_reqponse_write_event_fd, b'\x01')
            path = make_zmq_path("tcp", self._scheduler_host, self._scheduler_port + self._dp_rank)
            logger.warning(
                f"income early response layer completion: req_id {req_ids}, layer_idx {layer_idx}, "
                f"send to {path}"
            )
            with zmq_ctx(zmq.DEALER, path) as sock:
                # here we just make it simple
                pay_load = b"done"
                sock.send_multipart([b"", pay_load])

    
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
            for idx, block_id in enumerate(req_meta.full_block_ids[1]):
                if block_id in failed_block_id_set:
                    self._store_failure_block_ids[req_id][layer_idx].append(idx - block_id_len)
            if self._enable_failure_escape:
                self._mooncake_plugin.update_need_send(req_id,
                    req_meta.full_block_ids[1], layer_idx, self._store_failure_block_ids[req_id][layer_idx])


    def _save_layer_wait_task(
        self,
        layer_idx: int,
        connector_metadata: OdKvStorageConnectorMetadata,
        put_start_times: dict[str, float],
    ) -> None:
        if layer_idx != len(self._store_input) - 1:
            return

        for idx, layer_batches in enumerate(self._store_input):
            failed_block_ids = []
            for io_metadata in layer_batches:
                assert io_metadata.io_id is not None
                ret, result_list = self._storage_interface.xds_wait(
                    io_metadata.io_id,
                    io_metadata.io_num,
                    self._store_stream_id,
                )
                if ret != 0:
                    logger.error(
                        "put failed! io: %s, result list: %s",
                        io_metadata.batch_io_name,
                        result_list,
                    )
                    failed_block_ids.extend(
                        io_metadata.block_id_list[i]
                        for i, result in enumerate(result_list)
                        if result > 0
                    )
            self._handle_store_failure(idx, failed_block_ids, connector_metadata)
            req_ids = self._batch_to_req[self._batch_id]
            self._send_save_complete_layer_to_scheduler(req_ids, idx, connector_metadata)


    def _sync_and_submit_save(
        self,
        end_event,
        layer_idx: int,
        connector_metadata: OdKvStorageConnectorMetadata,
    ):
        try:
            with get_module().stream(self._store_stream):
                target_npu_stream = self._store_stream.npu_stream

                # 等模型 stream 完成本层 KV 写入
                ret = acl.rt.stream_wait_event(target_npu_stream, end_event)
                if ret != 0:
                    raise RuntimeError(
                        f"acl.rt.stream_wait_event failed: {ret}"
                    )

                put_start_times: dict[str, float] = {}
                for io_metadata in self._store_input[layer_idx]:
                    put_start_times[io_metadata.batch_io_name] = time.perf_counter()
                    assert io_metadata.io_id is not None
                    ret = self._storage_interface.xds_put(
                        req_id=io_metadata.io_id,
                        mr_id_list=io_metadata.mr_id_list,
                        block_hash_list=io_metadata.block_hash_list,
                        hbm_addr_list=io_metadata.hbm_addr_list,
                        storage_offset_list=io_metadata.storage_offset_list,
                        length_list=io_metadata.length_list,
                        stream_id=self._store_stream_id,
                        block_key_list=io_metadata.block_key_list,
                    )
                    if ret != 0:
                        raise RuntimeError(
                            f"xds_put failed: "
                            f"io={io_metadata.batch_io_name}, ret={ret}"
                        )

                self._save_layer_wait_task(layer_idx, connector_metadata, put_start_times)

        finally:
            destroy_ret = acl.rt.destroy_event(end_event)
            if destroy_ret != 0:
                logger.error(
                    "acl.rt.destroy_event failed: event=%s, ret=%s",
                    end_event, destroy_ret
                )


    @timeit
    def save_kv_layer(self, layer_name: str, kv_layer: torch.Tensor,
                      attn_metadata: "AttentionMetadata", connector_metadata: OdKvStorageConnectorMetadata, **kwargs) -> None:
        """Start saving the KV cache of the layer from vLLM's paged buffer 
        to the connector.

        Args:
            layer_name (str): the name of the layer.
            kv_layer (torch.Tensor): the paged KV buffer of the current 
                layer in vLLM.
            attn_metadata (AttentionMetadata): the attention metadata.
            **kwargs: additional arguments for the save operation.
        """
        layer_idx = extract_layer_index(layer_name)

        # no store
        if len(self._store_input) == 0:
            req_ids = self._batch_to_req[self._batch_id]
            self._send_save_complete_layer_to_scheduler(req_ids, layer_idx, connector_metadata)
            return

        # print("[Prefill] save_kv_layer")
        # sync hbm (reshape_and_cache is async fun)
        # end_event = getattr(attn_metadata, "end_event", None)
        # if not end_event:
        #     end_event = get_module().Event()
        #     end_event.record()
 
        end_event, ret = acl.rt.create_event()
        if ret != 0:
            raise RuntimeError(f"acl.rt.create_event failed: {ret}")
        # acl.rt.record_event needs the raw ACL stream handle, not a torch.npu.Stream object
        current_stream = get_module().current_stream()
        ret = acl.rt.record_event(end_event, current_stream.npu_stream)
        if ret != 0:
            acl.rt.destroy_event(end_event)
            raise RuntimeError(f"acl.rt.record_event failed: {ret}")

        self._save_queue.enqueue(self._sync_and_submit_save, end_event, layer_idx, connector_metadata)
        return


    @timeit
    def wait_for_save(self):
        """
        Block until all the save operations is done. This is called
        as the forward context exits to ensure that the async saving
        from save_kv_layer is complete before finishing the forward.

        This prevents overwrites of paged KV buffer before saving done.
        """
        # block
        # logger.info(f"save queue length {self._save_queue._queue.qsize()}")
        self._save_queue.join()

        self._batch_to_req.pop(self._batch_id, None)
        return


    @timeit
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
        #logger.error(f"rank {self._tp_rank} {self._recv_pd_resource_tracker.request_resources}")
        for req_id, req_resource in self._recv_pd_resource_tracker.request_resources.items():
            if req_resource.local_complete_layer_num == self._end_layer and req_resource.reported == False:
                done_recving.add(req_id)
                req_resource.reported = True
                if req_resource.remote_complete_layer_num == self._end_layer:
                    recv_to_del.append(req_id)
        
        done_sending = set()
        send_to_del = []
        for req_id in self._req_send_finish_set:
            done_sending.add(req_id)
            send_to_del.append(req_id)

        # pop resources for all completed task
        for req_id in recv_to_del:
            self._recv_pd_resource_tracker.request_resources.pop(req_id)

        for req_id in send_to_del:
            self._req_send_finish_set.remove(req_id)
        
        return done_sending, done_recving


    @timeit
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
