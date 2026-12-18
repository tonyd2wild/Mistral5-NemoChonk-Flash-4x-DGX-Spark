"""Make vLLM believe it runs on one GB10 (sm_121, 48 SMs, ~119.7 GiB) with NO GPU and NO driver.
Import this BEFORE anything from vllm. CPU-only checks; nothing touches a real GPU."""
import os, torch
GB10_TOTAL = int(os.environ.get("FAKE_TOTAL_BYTES", str(128_526_278_656)))  # what a GB10 reports (~119.7 GiB)
class _Props:
    name = "NVIDIA GB10"; major = 12; minor = 1; multi_processor_count = 48
    total_memory = GB10_TOTAL; L2_cache_size = 24 * 2**20; is_integrated = 1
    warp_size = 32; max_threads_per_multi_processor = 1536; regs_per_multiprocessor = 65536
    shared_memory_per_block_optin = 101376; uuid = "GPU-fake-gb10"; pci_bus_id = 1
torch.cuda.get_device_capability = lambda *a, **k: (12, 1)
torch.cuda.get_device_name = lambda *a, **k: "NVIDIA GB10"
torch.cuda.get_device_properties = lambda *a, **k: _Props()
torch.cuda.device_count = lambda: 1
torch.cuda.current_device = lambda: 0
torch.accelerator.current_device_index = lambda: 0
class _DummyStream:
    def __init__(self, *a, **k): pass
    def __getattr__(self, name): return lambda *a, **k: None
torch.cuda.Stream = _DummyStream
torch.cuda.Event = _DummyStream
import vllm.platforms as VP
VP.builtin_platform_plugins.clear()
VP.builtin_platform_plugins["cuda"] = lambda: "vllm.platforms.cuda.CudaPlatform"
from vllm.platforms import current_platform
assert current_platform.is_cuda(), current_platform
assert current_platform.is_device_capability_family(120), current_platform.get_device_capability()
print("FAKE PLATFORM", type(current_platform).__name__, current_platform.get_device_capability(), flush=True)
