"""GPU names, UUIDs and NUMA nodes from NVML, keyed by PCI address. Optional: returns nothing if NVML is unavailable.

Inside a container or a GPU-constrained job, NVML lists only the GPUs this process was given, unlike sysfs. In a
sandbox that hides the PCI tree (gVisor), it is the only place the GPUs show up at all.
"""

from __future__ import annotations

from typing import NamedTuple

from railmap.topology.sysfs import normalize_bdf


class NvmlGpu(NamedTuple):
    name: str
    uuid: str
    numa: int = -1


def _str(value: str | bytes) -> str:
    return value.decode() if isinstance(value, bytes) else value


def _numa(pynvml, handle) -> int:
    try:
        mask = pynvml.nvmlDeviceGetMemoryAffinity(handle, 1, pynvml.NVML_AFFINITY_SCOPE_NODE)[0]
    except (pynvml.NVMLError, AttributeError):
        return -1
    return mask.bit_length() - 1 if mask and mask & (mask - 1) == 0 else -1


def gpu_info() -> dict[str, NvmlGpu]:
    try:
        import pynvml
    except ImportError:
        return {}
    try:
        pynvml.nvmlInit()
    except pynvml.NVMLError:
        return {}
    out: dict[str, NvmlGpu] = {}
    try:
        for i in range(pynvml.nvmlDeviceGetCount()):
            try:
                h = pynvml.nvmlDeviceGetHandleByIndex(i)
                bus_id = pynvml.nvmlDeviceGetPciInfo(h).busId
                name = pynvml.nvmlDeviceGetName(h)
                uuid = pynvml.nvmlDeviceGetUUID(h)
            except pynvml.NVMLError:
                continue
            out[normalize_bdf(_str(bus_id))] = NvmlGpu(_str(name), _str(uuid), _numa(pynvml, h))
    except pynvml.NVMLError:
        return out
    finally:
        pynvml.nvmlShutdown()
    return out
