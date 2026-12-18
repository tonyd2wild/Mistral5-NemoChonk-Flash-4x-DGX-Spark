"""Custom 1-shot 4-node RoCE RDMA All-Reduce for BF16 payloads <= 512 KiB on GB10 (TP4)."""

from __future__ import annotations

import atexit
import ctypes
import ctypes.util
import os
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

MAX_BYTES = 524288
SLOTS = 8
WORLD = 4

_KERNEL_SRC = r"""
#define MAX_BYTES 524288ULL

__device__ __forceinline__ float bf16_lo_to_f32(unsigned int v) {
    return __uint_as_float((v & 0xFFFFu) << 16);
}
__device__ __forceinline__ float bf16_hi_to_f32(unsigned int v) {
    return __uint_as_float(v & 0xFFFF0000u);
}
__device__ __forceinline__ unsigned int f32pair_to_bf16_u32(float a, float b) {
    unsigned int ua = __float_as_uint(a);
    unsigned int ub = __float_as_uint(b);
    // RNE when not NaN; NaN exponent check simplifies cleanly via quiet-NaN clamp
    if ((ua & 0x7FFFFFFFu) <= 0x7F800000u) {
        ua = ua + 0x7FFFu + ((ua >> 16) & 1u);
    } else {
        ua = 0x7FC00000u;
    }
    if ((ub & 0x7FFFFFFFu) <= 0x7F800000u) {
        ub = ub + 0x7FFFu + ((ub >> 16) & 1u);
    } else {
        ub = 0x7FC00000u;
    }
    return ((ub >> 16) << 16) | (ua >> 16);
}

extern "C" __global__ void roce_1shot_ar_bf16(
    const unsigned long long d_gpu_go_seq,
    const unsigned long long d_cpu_ready_seq,
    const unsigned long long d_slot_nbytes_base,
    const unsigned long long d_send_base,
    const unsigned long long d_recv_base,
    unsigned long long* __restrict__ dev_seq_ptr,
    const void* __restrict__ inp,
    void* __restrict__ out,
    const int n_vec16,
    const int peer0,
    const int peer1,
    const int peer2
) {
    const int tid = threadIdx.x;
    __shared__ unsigned long long s_seq;
    if (tid == 0) {
        unsigned long long seq = (*dev_seq_ptr) + 1ULL;
        *dev_seq_ptr = seq;
        s_seq = seq;
    }
    __syncthreads();

    const unsigned long long seq = s_seq;
    const int slot = (int)(seq & 7ULL);

    // 1. Copy input to RDMA send_buf[slot] using write-through stores
    uint4* sbuf = (uint4*)(d_send_base + (unsigned long long)slot * MAX_BYTES);
    const uint4* x4 = (const uint4*)inp;
    for (int i = tid; i < n_vec16; i += 512) {
        uint4 v = x4[i];
        asm volatile("st.global.wt.v4.u32 [%0], {%1, %2, %3, %4};"
                     :: "l"(sbuf + i), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
    }
    __syncthreads();

    // 2. Publish gpu_go_seq (system release) & poll cpu_ready_seq (system acquire)
    if (tid == 0) {
        volatile unsigned int* nb_ptr = (volatile unsigned int*)(d_slot_nbytes_base + (unsigned long long)slot * 4ULL);
        *nb_ptr = (unsigned int)(n_vec16 * 16);
        __threadfence_system();
        asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(d_gpu_go_seq), "l"(seq) : "memory");
        unsigned long long rseq = 0;
        do {
            asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(rseq) : "l"(d_cpu_ready_seq) : "memory");
            if (rseq >= seq) break;
            asm volatile("nanosleep.u32 64;");
        } while (true);
    }
    __syncthreads();

    // 3. Cache-volatile loads of all 3 peers + local input -> FP32 sum -> BF16 store
    const uint4* r0 = (const uint4*)(d_recv_base + ((unsigned long long)slot * 4ULL + (unsigned long long)peer0) * MAX_BYTES);
    const uint4* r1 = (const uint4*)(d_recv_base + ((unsigned long long)slot * 4ULL + (unsigned long long)peer1) * MAX_BYTES);
    const uint4* r2 = (const uint4*)(d_recv_base + ((unsigned long long)slot * 4ULL + (unsigned long long)peer2) * MAX_BYTES);
    uint4* o4 = (uint4*)out;

    for (int i = tid; i < n_vec16; i += 512) {
        uint4 v_self = x4[i];
        uint4 v0, v1, v2;
        asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(v0.x), "=r"(v0.y), "=r"(v0.z), "=r"(v0.w) : "l"(r0 + i) : "memory");
        asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(v1.x), "=r"(v1.y), "=r"(v1.z), "=r"(v1.w) : "l"(r1 + i) : "memory");
        asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(v2.x), "=r"(v2.y), "=r"(v2.z), "=r"(v2.w) : "l"(r2 + i) : "memory");

        uint4 vo;
        vo.x = f32pair_to_bf16_u32(
            bf16_lo_to_f32(v_self.x) + bf16_lo_to_f32(v0.x) + bf16_lo_to_f32(v1.x) + bf16_lo_to_f32(v2.x),
            bf16_hi_to_f32(v_self.x) + bf16_hi_to_f32(v0.x) + bf16_hi_to_f32(v1.x) + bf16_hi_to_f32(v2.x));
        vo.y = f32pair_to_bf16_u32(
            bf16_lo_to_f32(v_self.y) + bf16_lo_to_f32(v0.y) + bf16_lo_to_f32(v1.y) + bf16_lo_to_f32(v2.y),
            bf16_hi_to_f32(v_self.y) + bf16_hi_to_f32(v0.y) + bf16_hi_to_f32(v1.y) + bf16_hi_to_f32(v2.y));
        vo.z = f32pair_to_bf16_u32(
            bf16_lo_to_f32(v_self.z) + bf16_lo_to_f32(v0.z) + bf16_lo_to_f32(v1.z) + bf16_lo_to_f32(v2.z),
            bf16_hi_to_f32(v_self.z) + bf16_hi_to_f32(v0.z) + bf16_hi_to_f32(v1.z) + bf16_hi_to_f32(v2.z));
        vo.w = f32pair_to_bf16_u32(
            bf16_lo_to_f32(v_self.w) + bf16_lo_to_f32(v0.w) + bf16_lo_to_f32(v1.w) + bf16_lo_to_f32(v2.w),
            bf16_hi_to_f32(v_self.w) + bf16_hi_to_f32(v0.w) + bf16_hi_to_f32(v1.w) + bf16_hi_to_f32(v2.w));
        o4[i] = vo;
    }
}
"""


def _load_shared(names: list[str]) -> ctypes.CDLL:
    for candidate in names:
        if os.path.sep in candidate and not os.path.exists(candidate):
            continue
        try:
            return ctypes.CDLL(candidate)
        except OSError:
            pass
    raise RuntimeError(f"Could not load any shared library from {names}")


def compile_roce_1shot_ptx(arch: str = "sm_120") -> bytes:
    """Compile the RoCE 1-shot all-reduce CUDA kernel to PTX via libnvrtc (works on CPU too)."""
    for builtins in (
        "/usr/local/cuda-13.0/lib64/libnvrtc-builtins.so.13.0",
        "/usr/local/cuda/lib64/libnvrtc-builtins.so.13.0",
        "libnvrtc-builtins.so.13.0",
    ):
        if os.path.sep in builtins and not os.path.exists(builtins):
            continue
        try:
            ctypes.CDLL(builtins, mode=ctypes.RTLD_GLOBAL)
            break
        except OSError:
            pass
    nvrtc = _load_shared([
        "/usr/local/cuda-13.0/lib64/libnvrtc.so.13",
        "/usr/local/cuda/lib64/libnvrtc.so.13",
        "libnvrtc.so.13",
        "libnvrtc.so",
    ])
    prog = ctypes.c_void_p()
    src_b = _KERNEL_SRC.encode("utf-8")
    rc = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src_b, b"roce_1shot.cu", 0, None, None)
    if rc != 0:
        raise RuntimeError(f"nvrtcCreateProgram failed: {rc}")
    opts = (ctypes.c_char_p * 1)(f"--gpu-architecture={arch}".encode("utf-8"))
    rc = nvrtc.nvrtcCompileProgram(prog, 1, opts)
    log_sz = ctypes.c_size_t()
    nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
    log_buf = ctypes.create_string_buffer(max(1, log_sz.value))
    nvrtc.nvrtcGetProgramLog(prog, log_buf)
    if rc != 0:
        nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
        raise RuntimeError(f"nvrtcCompileProgram({arch}) failed rc={rc}:\n{log_buf.value.decode()}")
    ptx_sz = ctypes.c_size_t()
    nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_sz))
    ptx_buf = ctypes.create_string_buffer(ptx_sz.value)
    nvrtc.nvrtcGetPTX(prog, ptx_buf)
    nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
    return ptx_buf.raw


class Roce1ShotAllReduce:
    """Zero-copy 1-shot 4-node RoCE RDMA AllReduce for BF16 tensors <= 512 KiB."""

    def __init__(
        self,
        group: dist.ProcessGroup,
        device: torch.device | str | int,
        dev_name: str | None = None,
        gid_index: int | None = None,
    ) -> None:
        self.disabled = True
        if dist.get_world_size(group) != WORLD:
            return
        self.group = group
        self.my_rank = dist.get_rank(group)
        self.device = torch.device(device) if not isinstance(device, torch.device) else device
        self.peers = [p for p in range(WORLD) if p != self.my_rank]
        dev_name = dev_name or os.environ.get("VLLM_ROCE_1SHOT_DEV", "rocep1s0f0")
        gid_index = gid_index if gid_index is not None else int(os.environ.get("NCCL_IB_GID_INDEX", "3"))

        # Ensure CUDA primary context exists on target device
        _ = torch.empty(1, device=self.device)
        torch.cuda.synchronize(self.device)

        # VLLM_ROCE_1SHOT_LIB (optional) > /opt/flash-syslib (the recipe's mount) > next to this file
        self.lib = _load_shared([
            p
            for p in (
                os.environ.get("VLLM_ROCE_1SHOT_LIB", ""),
                "/opt/flash-syslib/libroce_1shot_verbs.so",
                str(Path(__file__).resolve().parent / "libroce_1shot_verbs.so"),
            )
            if p
        ])
        self._bind_verbs_abi()

        self.handle = self.lib.roce_ar_create(self.my_rank, dev_name.encode("utf-8"), gid_index)
        if not self.handle:
            raise RuntimeError(f"roce_ar_create failed for rank={self.my_rank}, dev={dev_name}, gid={gid_index}")

        base_addr = ctypes.c_uint64()
        rkey = ctypes.c_uint32()
        qpns = (ctypes.c_uint32 * WORLD)()
        gid = (ctypes.c_uint8 * 16)()
        self.lib.roce_ar_get_local_info(self.handle, ctypes.byref(base_addr), ctypes.byref(rkey), qpns, gid)

        local_info = {
            "addr": int(base_addr.value),
            "rkey": int(rkey.value),
            "qpns": [int(qpns[p]) for p in range(WORLD)],
            "gid": bytes(gid),
        }
        all_infos: list[dict[str, Any]] = [None] * WORLD  # type: ignore[list-item]
        dist.all_gather_object(all_infos, local_info, group=group)

        rem_addrs = (ctypes.c_uint64 * WORLD)()
        rem_rkeys = (ctypes.c_uint32 * WORLD)()
        rem_qpns = (ctypes.c_uint32 * WORLD)()
        rem_gids = ((ctypes.c_uint8 * 16) * WORLD)()
        for p in range(WORLD):
            rem_addrs[p] = all_infos[p]["addr"]
            rem_rkeys[p] = all_infos[p]["rkey"]
            # peer p's QP intended to talk to self.my_rank:
            rem_qpns[p] = all_infos[p]["qpns"][self.my_rank]
            ctypes.memmove(rem_gids[p], all_infos[p]["gid"], 16)

        rc = self.lib.roce_ar_connect_and_start(self.handle, rem_addrs, rem_rkeys, rem_qpns, rem_gids)
        if rc != 0:
            self.lib.roce_ar_destroy(self.handle)
            self.handle = None
            raise RuntimeError(f"roce_ar_connect_and_start failed: rc={rc}")
        dist.barrier(group=group)

        # Register unified/pinned ShmRegion with CUDA for zero-copy mapped GPU access
        host_ptr = ctypes.c_void_p()
        total_bytes = ctypes.c_size_t()
        off_go = ctypes.c_size_t()
        off_ready = ctypes.c_size_t()
        off_nbytes = ctypes.c_size_t()
        off_send = ctypes.c_size_t()
        off_recv = ctypes.c_size_t()
        self.lib.roce_ar_get_region_ptrs(
            self.handle,
            ctypes.byref(host_ptr),
            ctypes.byref(total_bytes),
            ctypes.byref(off_go),
            ctypes.byref(off_ready),
            ctypes.byref(off_nbytes),
            ctypes.byref(off_send),
            ctypes.byref(off_recv),
        )

        self.cudart = _load_shared([
            "/usr/local/cuda-13.0/lib64/libcudart.so.13",
            "libcudart.so.13",
            "libcudart.so",
        ])
        self.cuda_drv = _load_shared(["libcuda.so.1", "libcuda.so"])

        self.cudart.cudaHostRegister.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
        self.cudart.cudaHostRegister.restype = ctypes.c_int
        self.cudart.cudaHostGetDevicePointer.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint]
        self.cudart.cudaHostGetDevicePointer.restype = ctypes.c_int
        self.cudart.cudaHostUnregister.argtypes = [ctypes.c_void_p]
        self.cudart.cudaHostUnregister.restype = ctypes.c_int

        self.cuda_drv.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        self.cuda_drv.cuModuleLoadData.restype = ctypes.c_int
        self.cuda_drv.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
        self.cuda_drv.cuModuleGetFunction.restype = ctypes.c_int
        self.cuda_drv.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self.cuda_drv.cuLaunchKernel.restype = ctypes.c_int

        self._host_ptr = host_ptr
        self._registered = False
        err = self.cudart.cudaHostRegister(host_ptr, total_bytes, ctypes.c_uint(3))
        if err != 0:
            raise RuntimeError(f"cudaHostRegister failed with error {err}")
        self._registered = True

        dev_base = ctypes.c_void_p()
        err = self.cudart.cudaHostGetDevicePointer(ctypes.byref(dev_base), host_ptr, ctypes.c_uint(0))
        if err != 0:
            raise RuntimeError(f"cudaHostGetDevicePointer failed with error {err}")

        base_u64 = int(dev_base.value)
        self.d_gpu_go_seq = base_u64 + int(off_go.value)
        self.d_cpu_ready_seq = base_u64 + int(off_ready.value)
        self.d_slot_nbytes_base = base_u64 + int(off_nbytes.value)
        self.d_send_base = base_u64 + int(off_send.value)
        self.d_recv_base = base_u64 + int(off_recv.value)

        # Compile PTX and assemble native sm_121 SASS cubin via ptxas (avoids PTX-vs-driver JIT issues)
        ptx = None
        last_exc: Exception | None = None
        for arch in ("compute_121", "compute_120", "sm_120", "sm_90"):
            try:
                ptx = compile_roce_1shot_ptx(arch)
                break
            except Exception as exc:
                last_exc = exc
        if ptx is None:
            raise RuntimeError(f"Failed NVRTC compile: {last_exc}")

        image = ptx
        ptxas = "/usr/local/cuda-13.0/bin/ptxas"
        if os.path.exists(ptxas):
            import subprocess
            import tempfile
            major, minor = torch.cuda.get_device_capability(self.device)
            with tempfile.NamedTemporaryFile(suffix=".ptx", delete=True) as f_ptx, tempfile.NamedTemporaryFile(suffix=".cubin", delete=True) as f_cub:
                f_ptx.write(ptx.rstrip(b"\x00"))
                f_ptx.flush()
                res = subprocess.run(
                    [ptxas, f"--gpu-name=sm_{major}{minor}", f_ptx.name, "-o", f_cub.name],
                    capture_output=True,
                )
                if res.returncode == 0:
                    image = Path(f_cub.name).read_bytes()

        self.cu_mod = ctypes.c_void_p()
        self.cu_fn = ctypes.c_void_p()
        err = self.cuda_drv.cuModuleLoadData(ctypes.byref(self.cu_mod), image)
        if err != 0:
            raise RuntimeError(f"cuModuleLoadData failed with CUDA error {err}")
        err = self.cuda_drv.cuModuleGetFunction(
            ctypes.byref(self.cu_fn), self.cu_mod, b"roce_1shot_ar_bf16"
        )
        if err != 0:
            raise RuntimeError(f"cuModuleGetFunction failed with CUDA error {err}")

        self.dev_seq = torch.zeros(1, dtype=torch.int64, device=self.device)
        self.disabled = False
        atexit.register(self.close)

    def _bind_verbs_abi(self) -> None:
        self.lib.roce_ar_create.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
        self.lib.roce_ar_create.restype = ctypes.c_void_p
        self.lib.roce_ar_get_local_info.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint8),
        ]
        self.lib.roce_ar_get_region_ptrs.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_size_t),
        ]
        self.lib.roce_ar_connect_and_start.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_void_p,
        ]
        self.lib.roce_ar_connect_and_start.restype = ctypes.c_int
        self.lib.roce_ar_destroy.argtypes = [ctypes.c_void_p]

    def should_use(self, inp: torch.Tensor) -> bool:
        return (
            not self.disabled
            and inp.is_cuda
            and inp.dtype == torch.bfloat16
            and inp.is_contiguous()
            and inp.numel() > 0
            and (inp.numel() & 7) == 0
            and (inp.numel() * 2) <= MAX_BYTES
        )

    def all_reduce(self, inp: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(inp)
        n_vec16 = inp.numel() // 8
        stream_ptr = torch.cuda.current_stream(self.device).cuda_stream

        a0 = ctypes.c_uint64(self.d_gpu_go_seq)
        a1 = ctypes.c_uint64(self.d_cpu_ready_seq)
        a2 = ctypes.c_uint64(self.d_slot_nbytes_base)
        a3 = ctypes.c_uint64(self.d_send_base)
        a4 = ctypes.c_uint64(self.d_recv_base)
        a5 = ctypes.c_uint64(self.dev_seq.data_ptr())
        a6 = ctypes.c_uint64(inp.data_ptr())
        a7 = ctypes.c_uint64(out.data_ptr())
        a8 = ctypes.c_int32(n_vec16)
        a9 = ctypes.c_int32(self.peers[0])
        a10 = ctypes.c_int32(self.peers[1])
        a11 = ctypes.c_int32(self.peers[2])

        params = (ctypes.c_void_p * 12)(
            ctypes.addressof(a0),
            ctypes.addressof(a1),
            ctypes.addressof(a2),
            ctypes.addressof(a3),
            ctypes.addressof(a4),
            ctypes.addressof(a5),
            ctypes.addressof(a6),
            ctypes.addressof(a7),
            ctypes.addressof(a8),
            ctypes.addressof(a9),
            ctypes.addressof(a10),
            ctypes.addressof(a11),
        )
        err = self.cuda_drv.cuLaunchKernel(
            self.cu_fn,
            1, 1, 1,
            512, 1, 1,
            0,
            ctypes.c_void_p(stream_ptr),
            params,
            None,
        )
        if err != 0:
            raise RuntimeError(f"cuLaunchKernel(roce_1shot_ar_bf16) failed: CUDA error {err}")
        return out

    def close(self) -> None:
        self.disabled = True
        if getattr(self, "_registered", False) and getattr(self, "_host_ptr", None):
            try:
                self.cudart.cudaHostUnregister(self._host_ptr)
            except Exception:
                pass
            self._registered = False
        if getattr(self, "handle", None):
            try:
                self.lib.roce_ar_destroy(self.handle)
            except Exception:
                pass
            self.handle = None
