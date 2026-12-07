# SPDX-License-Identifier: Apache-2.0
"""A store that outlives the L1 read lock TTL must not release that lock.

``TTLLock`` restarts its count for the first reader after it lapses, so a
store finishing (or being cleaned up on stop) after its own lock lapsed
would otherwise release a later reader's lock, and L1 could then delete or
evict an object that reader is still using.

Runs on a CPU-only host: the L1 manager uses no pinned memory here.
"""

# Standard
from collections.abc import Callable, Iterator
import asyncio
import threading
import time

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey
from lmcache.v1.distributed.config import L1ManagerConfig, L1MemoryManagerConfig
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.l1_manager import DramL1Manager
from lmcache.v1.distributed.l2_adapters.mock_l2_adapter import (
    MockL2Adapter,
    MockL2AdapterConfig,
)
from lmcache.v1.distributed.storage_controllers.store_controller import (
    StoreController,
)
from lmcache.v1.distributed.storage_controllers.store_policy import (
    DefaultStorePolicy,
)
from lmcache.v1.distributed.storage_controllers.utils import L2AdapterDescriptor
from tests.v1.distributed.utils import should_use_lazy_alloc

_READ_TTL_SECONDS = 1


class _GatedStoreMockL2Adapter(MockL2Adapter):
    """A mock adapter whose stores complete only once ``release`` is set."""

    def __init__(self) -> None:
        super().__init__(_adapter_config())
        self.release = threading.Event()

    async def _execute_store_in_the_loop(self, keys, objects, task_id) -> None:
        while not self.release.is_set():
            await asyncio.sleep(0.01)
        await super()._execute_store_in_the_loop(keys, objects, task_id)


def _adapter_config() -> MockL2AdapterConfig:
    return MockL2AdapterConfig(max_size_gb=0.01, mock_bandwidth_gb=10.0)


def _wait_for(predicate: Callable[[], bool], timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


@pytest.fixture
def l1() -> Iterator[DramL1Manager]:
    """An L1 whose read locks lapse after one second."""
    mgr = DramL1Manager(
        L1ManagerConfig(
            memory_config=L1MemoryManagerConfig(
                size_in_bytes=64 * 1024 * 1024,
                use_lazy=should_use_lazy_alloc(),
                init_size_in_bytes=32 * 1024 * 1024,
                align_bytes=0x1000,
            ),
            write_ttl_seconds=600,
            read_ttl_seconds=_READ_TTL_SECONDS,
        )
    )
    yield mgr
    mgr.close()


@pytest.fixture
def adapter() -> Iterator[_GatedStoreMockL2Adapter]:
    adp = _GatedStoreMockL2Adapter()
    yield adp
    adp.release.set()
    adp.close()


def _start_controller(
    l1: DramL1Manager, adapter: MockL2Adapter
) -> tuple[StoreController, ObjectKey]:
    """Start a controller and write one key, which it begins storing."""
    ctrl = StoreController(
        l1_manager=l1,
        l2_adapters=[adapter],
        adapter_descriptors=[L2AdapterDescriptor(index=0, config=_adapter_config())],
        policy=DefaultStorePolicy([l1]),
    )
    ctrl.start()
    key = ObjectKey(
        chunk_hash=ObjectKey.IntHash2Bytes(1), model_name="test_model", kv_rank=0
    )
    layout = MemoryLayoutDesc(shapes=[torch.Size([16, 2, 64])], dtypes=[torch.bfloat16])
    results = l1.reserve_write(keys=[key], is_temporary=[False], layout_desc=layout)
    assert results[key][0] == L1Error.SUCCESS
    l1.finish_write([key])
    return ctrl, key


def _lock_after_store_lock_lapsed(
    l1: DramL1Manager, adapter: _GatedStoreMockL2Adapter
) -> tuple[StoreController, ObjectKey]:
    """Let the in-flight store's read lock lapse, then take it as a reader."""
    ctrl, key = _start_controller(l1, adapter)
    assert _wait_for(lambda: ctrl.report_status()["in_flight_task_count"] == 1)
    time.sleep(_READ_TTL_SECONDS + 0.2)
    err, obj = l1.reserve_read([key])[key]
    assert err == L1Error.SUCCESS and obj is not None
    return ctrl, key


def test_completing_store_keeps_a_later_readers_lock(
    l1: DramL1Manager, adapter: _GatedStoreMockL2Adapter
) -> None:
    ctrl, key = _lock_after_store_lock_lapsed(l1, adapter)
    try:
        adapter.release.set()
        assert _wait_for(lambda: ctrl.report_status()["in_flight_task_count"] == 0)
        assert adapter.debug_has_key(key)
        # The reader locked a fraction of a TTL ago, so its lock must hold.
        assert l1.delete([key])[key] == L1Error.KEY_IS_LOCKED

        l1.finish_read([key])
        assert l1.delete([key])[key] == L1Error.SUCCESS
    finally:
        ctrl.stop()


def test_stop_keeps_a_later_readers_lock(
    l1: DramL1Manager, adapter: _GatedStoreMockL2Adapter
) -> None:
    ctrl, key = _lock_after_store_lock_lapsed(l1, adapter)
    # The store is still in flight, so stop() cleans it up.
    ctrl.stop()
    assert l1.delete([key])[key] == L1Error.KEY_IS_LOCKED

    l1.finish_read([key])
    assert l1.delete([key])[key] == L1Error.SUCCESS


def test_store_within_ttl_releases_its_lock(
    l1: DramL1Manager, adapter: _GatedStoreMockL2Adapter
) -> None:
    adapter.release.set()
    ctrl, key = _start_controller(l1, adapter)
    try:
        assert _wait_for(lambda: adapter.debug_has_key(key))
        assert _wait_for(lambda: ctrl.report_status()["in_flight_task_count"] == 0)
        assert l1.delete([key])[key] == L1Error.SUCCESS
    finally:
        ctrl.stop()
