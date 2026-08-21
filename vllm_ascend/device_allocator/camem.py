#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# CANN-mem-based pytorch pluggable allocator to implement sleep mode.
#
import dataclasses
import gc
import os
from collections import defaultdict
from collections.abc import Callable
from contextlib import contextmanager
from typing import Any

import torch
from acl.rt import memcpy  # type: ignore # noqa: F401
from vllm.logger import logger


def find_loaded_library(lib_name) -> str | None:
    """
    According to according to https://man7.org/linux/man-pages/man5/proc_pid_maps.5.html,
    the file `/proc/self/maps` contains the memory maps of the process, which includes the
    shared libraries loaded by the process. We can use this file to find the path of the
    a loaded library.
    """  # noqa
    found_line = None
    with open("/proc/self/maps") as f:
        for line in f:
            if lib_name in line:
                found_line = line
                break
    if found_line is None:
        # the library is not loaded in the current process
        return None
    # if lib_name is libcudart, we need to match a line with:
    # address /path/to/libcudart-hash.so.11.0
    start = found_line.index("/")
    path = found_line[start:].strip()
    filename = path.split("/")[-1]
    assert filename.rpartition(".so")[0].startswith(lib_name), f"Unexpected filename: {filename} for library {lib_name}"
    return path


camem_available = False
try:
    from vllm_ascend.vllm_ascend_C import (  # type: ignore # noqa: F401
        init_module,
        python_create_and_map,
        python_unmap_and_release,
    )

    lib_name = find_loaded_library("vllm_ascend_C")
    camem_available = True
except ImportError as e:
    logger.warning("Failed to import vllm_ascend_C:%s. Sleep mode will be disabled. ", e)
    init_module = None
    python_create_and_map = None
    python_unmap_and_release = None
    lib_name = None
    libcudart = None

# py_device, py_alignedSize, py_d_mem, py_p_memHandle
HandleType = tuple[int, int, int, int]


@dataclasses.dataclass
class AllocationData:
    handle: HandleType
    tag: str
    cpu_backup_tensor: torch.Tensor | None = None


def create_and_map(allocation_handle: HandleType) -> None:
    python_create_and_map(*allocation_handle)


def unmap_and_release(allocation_handle: HandleType) -> None:
    python_unmap_and_release(*allocation_handle)


def get_pluggable_allocator(
    python_malloc_fn: Callable[[tuple[int, int, int, int]], None],
    python_free_func: Callable[[int], tuple[int, int, int, int]],
) -> torch.npu.memory.NPUPluggableAllocator:
    init_module(python_malloc_fn, python_free_func)
    new_alloc = torch.npu.memory.NPUPluggableAllocator(lib_name, "my_malloc", "my_free")
    return new_alloc


@contextmanager
def use_memory_pool_with_allocator(
    python_malloc_fn: Callable[[tuple[int, int, int, int]], None],
    python_free_func: Callable[[int], tuple[int, int, int, int]],
):
    new_alloc = get_pluggable_allocator(python_malloc_fn, python_free_func)
    mem_pool = torch.npu.memory.MemPool(new_alloc._allocator)
    with torch.npu.memory.use_mem_pool(mem_pool):
        yield mem_pool, new_alloc


class CaMemAllocator:
    """
    A singleton class that manages a memory pool for CANN tensors.
    The memory in this pool can be offloaded or discarded when the
    allocator sleeps.
    Inside the `use_memory_pool(tag)` context, all tensors created will
    be allocated in the memory pool, and has the same tag as the
    tag passed to the context.
    When we call `sleep`, all tensors with the specified tag will be
    offloaded to CPU memory, and the rest of the tensors will be discarded.
    When we call `wake_up`, all tensors that are previously offloaded
    will be loaded back to GPU memory, and the rest of the tensors will
    have empty memory.
    Why it needs to be a singleton?
    When allocated tensors are garbage collected, PyTorch will call
    the free callback, which will call the `python_free_callback` method.
    The C-extension uses a global variable to store the function of an
    instance of this class. If we create multiple instances of this class,
    the global variable will be overwritten and the free callback will
    not work as expected.
    """

    instance = None
    default_tag: str = "default"
    # Allocations with this tag stay mapped across sleep/wake cycles.
    sleep_persistent_tag: str = "sleep_persistent"

    @staticmethod
    def get_instance() -> "CaMemAllocator":
        """
        CaMemAllocator is a singleton class.
        We cannot call the constructor directly.
        Call this method to get the instance.
        """
        if CaMemAllocator.instance is None:
            CaMemAllocator.instance = CaMemAllocator()
        return CaMemAllocator.instance

    def __init__(self):
        conf = os.environ.get("PYTORCH_NPU_ALLOC_CONF", "")
        assert "expandable_segments:True" not in conf, (
            "Expandable segments are not compatible with memory pool. "
            "Please track https://github.com/pytorch/pytorch/issues/147851 "
            "for the latest updates."
        )

        self.pointer_to_data: dict[int, AllocationData] = {}
        self.current_tag: str = CaMemAllocator.default_tag
        self.allocator_and_pools: dict[str, Any] = {}

    def python_malloc_callback(self, allocation_handle: HandleType) -> None:
        """
        Internal method to store the allocation data
        when memory is allocated in the memory pool."""
        py_d_mem = allocation_handle[2]
        self.pointer_to_data[py_d_mem] = AllocationData(allocation_handle, self.current_tag)
        return

    def python_free_callback(self, ptr: int) -> HandleType:
        """
        Internal method to look up the allocation data
        when memory is freed in the memory pool."""
        data = self.pointer_to_data.pop(ptr)
        if data.cpu_backup_tensor is not None:
            data.cpu_backup_tensor = None
        return data.handle

    @staticmethod
    def _format_gib(size_in_bytes: int) -> str:
        return f"{size_in_bytes / (1 << 30):.3f}"

    @staticmethod
    def _npu_memory_snapshot() -> tuple[int, int, int, int] | None:
        """Return allocator and device-wide memory counters for diagnostics."""
        try:
            free_bytes, total_bytes = torch.npu.mem_get_info()
            allocated_bytes = torch.npu.memory_allocated()
            reserved_bytes = torch.npu.memory_reserved()
        except Exception as exc:  # noqa: BLE001
            logger.warning("[camem-diagnostics] failed to query NPU memory: %s", exc)
            return None
        return int(free_bytes), int(total_bytes), int(allocated_bytes), int(reserved_bytes)

    def _allocation_summary(self) -> str:
        """Summarize all CaMem handles by allocation tag."""
        summaries: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
        for data in self.pointer_to_data.values():
            size_in_bytes = int(data.handle[1])
            summary = summaries[data.tag]
            summary[0] += 1
            summary[1] += size_in_bytes
            summary[2] = max(summary[2], size_in_bytes)
        if not summaries:
            return "none"
        return "; ".join(
            f"tag={tag} count={count} total_gib={self._format_gib(total)} max_gib={self._format_gib(maximum)}"
            for tag, (count, total, maximum) in sorted(summaries.items())
        )

    def _log_memory_snapshot(self, phase: str) -> None:
        snapshot = self._npu_memory_snapshot()
        if snapshot is None:
            return
        free_bytes, total_bytes, allocated_bytes, reserved_bytes = snapshot
        logger.warning(
            "[camem-diagnostics] %s pid=%s local_rank=%s free_gib=%s used_gib=%s total_gib=%s "
            "torch_allocated_gib=%s torch_reserved_gib=%s allocations={%s}",
            phase,
            os.getpid(),
            os.environ.get("LOCAL_RANK", "unknown"),
            self._format_gib(free_bytes),
            self._format_gib(total_bytes - free_bytes),
            self._format_gib(total_bytes),
            self._format_gib(allocated_bytes),
            self._format_gib(reserved_bytes),
            self._allocation_summary(),
        )

    def sleep(self, offload_tags: tuple[str, ...] | str | None = None) -> None:
        """
        Put the allocator in sleep mode.
        All data in the memory allocation with the specified tag will be
        offloaded to CPU memory, and others will be discarded.
        :param offload_tags: The tags of the memory allocation that will be
            offloaded. The rest of the memory allocation will be discarded.
        """
        if offload_tags is None:
            # by default, allocated tensors are offloaded
            # when the allocator sleeps
            offload_tags = (CaMemAllocator.default_tag,)
        elif isinstance(offload_tags, str):
            offload_tags = (offload_tags,)

        assert isinstance(offload_tags, tuple)

        self._log_memory_snapshot(f"sleep begin offload_tags={offload_tags}")

        offload_count = sum(1 for data in self.pointer_to_data.values() if data.tag in offload_tags)
        logger.info(
            "CaMem sleep: offloading %s/%s allocations (tags=%s)",
            offload_count,
            len(self.pointer_to_data),
            offload_tags,
        )
        for ptr, data in self.pointer_to_data.items():
            if data.tag == CaMemAllocator.sleep_persistent_tag:
                # This memory is not offloaded or released during sleep.
                continue
            handle = data.handle
            if data.tag in offload_tags:
                size_in_bytes = handle[1]
                cpu_backup_tensor = torch.empty(size_in_bytes, dtype=torch.uint8, device="cpu", pin_memory=True)
                cpu_ptr = cpu_backup_tensor.data_ptr()
                ACL_MEMCPY_DEVICE_TO_HOST = 2
                dest_max = cpu_ptr + size_in_bytes * 2
                memcpy(cpu_ptr, dest_max, ptr, size_in_bytes, ACL_MEMCPY_DEVICE_TO_HOST)
                data.cpu_backup_tensor = cpu_backup_tensor
            unmap_and_release(handle)

        gc.collect()
        torch.npu.empty_cache()
        self._log_memory_snapshot(f"sleep complete offload_tags={offload_tags}")

    def wake_up(self, tags: list[str] | None = None) -> None:
        """
        Wake up the allocator from sleep mode.
        All data that is previously offloaded will be loaded back to GPU
        memory, and the rest of the data will have empty memory."""
        restore_items = [
            (ptr, data)
            for ptr, data in self.pointer_to_data.items()
            if data.tag != CaMemAllocator.sleep_persistent_tag and (tags is None or data.tag in tags)
        ]
        restore_bytes = sum(int(data.handle[1]) for _, data in restore_items)
        max_restore_bytes = max((int(data.handle[1]) for _, data in restore_items), default=0)
        logger.warning(
            "[camem-diagnostics] wake_up plan pid=%s local_rank=%s restoring=%s/%s tags=%s "
            "restore_total_gib=%s restore_max_gib=%s allocations={%s}",
            os.getpid(),
            os.environ.get("LOCAL_RANK", "unknown"),
            len(restore_items),
            len(self.pointer_to_data),
            tags or "all",
            self._format_gib(restore_bytes),
            self._format_gib(max_restore_bytes),
            self._allocation_summary(),
        )
        self._log_memory_snapshot(f"wake_up begin tags={tags or 'all'}")
        for index, (ptr, data) in enumerate(restore_items, start=1):
            handle = data.handle
            size_in_bytes = int(handle[1])
            snapshot = self._npu_memory_snapshot()
            free_before = snapshot[0] if snapshot is not None else -1
            logger.warning(
                "[camem-diagnostics] map begin pid=%s local_rank=%s device=%s index=%s/%s "
                "tag=%s size_bytes=%s "
                "size_gib=%s free_before_gib=%s ptr=0x%x",
                os.getpid(),
                os.environ.get("LOCAL_RANK", "unknown"),
                handle[0],
                index,
                len(restore_items),
                data.tag,
                size_in_bytes,
                self._format_gib(size_in_bytes),
                self._format_gib(free_before) if free_before >= 0 else "unknown",
                ptr,
            )
            create_and_map(handle)
            snapshot = self._npu_memory_snapshot()
            free_after = snapshot[0] if snapshot is not None else -1
            logger.warning(
                "[camem-diagnostics] map complete pid=%s local_rank=%s device=%s index=%s/%s "
                "tag=%s size_gib=%s "
                "free_after_gib=%s ptr=0x%x",
                os.getpid(),
                os.environ.get("LOCAL_RANK", "unknown"),
                handle[0],
                index,
                len(restore_items),
                data.tag,
                self._format_gib(size_in_bytes),
                self._format_gib(free_after) if free_after >= 0 else "unknown",
                ptr,
            )
            if data.cpu_backup_tensor is not None:
                cpu_backup_tensor = data.cpu_backup_tensor
                if cpu_backup_tensor is not None:
                    size_in_bytes = cpu_backup_tensor.numel() * cpu_backup_tensor.element_size()
                    cpu_ptr = cpu_backup_tensor.data_ptr()
                    ACL_MEMCPY_HOST_TO_DEVICE = 1
                    dest_max = ptr + size_in_bytes * 2
                    memcpy(ptr, dest_max, cpu_ptr, size_in_bytes, ACL_MEMCPY_HOST_TO_DEVICE)
                    data.cpu_backup_tensor = None
        self._log_memory_snapshot(f"wake_up complete tags={tags or 'all'}")

    @contextmanager
    def use_allocation_tag(self, tag: str):
        """Temporarily override the tag assigned to new allocations."""
        old_tag = self.current_tag
        self.current_tag = tag
        try:
            yield
        finally:
            self.current_tag = old_tag

    @contextmanager
    def use_memory_pool(self, tag: str | None = None):
        """
        A context manager to use the memory pool.
        All memory allocation created inside the context will be allocated
        in the memory pool, and has the specified tag.
        :param tag: The tag of the memory allocation. If None, the default tag
            will be used.
        """
        if tag is None:
            tag = CaMemAllocator.default_tag

        assert isinstance(tag, str)

        old_tag = self.current_tag
        self.current_tag = tag
        with use_memory_pool_with_allocator(self.python_malloc_callback, self.python_free_callback) as data:
            # start to hit another PyTorch bug in PyTorch 2.6,
            # possibly because of gc-related issue w.r.t. the allocator and
            # the memory pool.
            # to avoid the issue, we keep a reference of the data.
            # see https://github.com/pytorch/pytorch/issues/146431 .
            self.allocator_and_pools[tag] = data
            yield
            # PyTorch's bug, calling torch.cuda.empty_cache() will error
            # when using pluggable allocator, see
            # https://github.com/pytorch/pytorch/issues/145168 .
            # if we have some memory allocated and then freed,
            # the memory will not be released.
            # right now it is fine, because we only use this allocator
            # during weight loading and kv cache creation, where we only
            # allocate memory.
            # TODO: we need to find a way to release the memory,
            # i.e. calling torch.cuda.empty_cache()
            self.current_tag = old_tag

    def get_current_usage(self) -> int:
        """
        Get the total number of bytes allocated in the memory pool.
        """
        sum_bytes: int = 0
        for ptr, data in self.pointer_to_data.items():
            handle = data.handle
            sum_bytes += handle[1]
        return sum_bytes
