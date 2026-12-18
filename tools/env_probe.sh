#!/bin/bash
# env_probe.sh: inside the capped CPU-check container. Which shared libs can't resolve, and do the key modules import?
cd /tmp
echo "python: $(which python) $(python -V 2>&1)"; head -1 /work/venv/bin/vllm
miss=0
for d in /work/src/vllm /usr/local/lib/python3.12/dist-packages/{torch/lib,flashinfer,humming,triton/_C,tilelang,cutlass,nvidia_cutlass_dsl,deep_gemm,xgrammar,flashinfer_jit_cache,vllm_flash_attn,cuda} /opt/vllm-omni-cudnn; do
  [ -e "$d" ] || continue
  find "$d" -name "*.so*" -type f 2>/dev/null | head -400 | while read -r f; do
    nf=$(ldd "$f" 2>/dev/null | grep "not found" | grep -vE "libcuda\.so|libnvidia-ml|libnvcuvid|libnvidia-" | awk '{print $1}' | tr '\n' ' ')
    [ -n "$nf" ] && echo "MISSING in $f: $nf"
  done
done | sort | uniq | head -60
echo "== imports"
python - <<'PY'
import importlib, time
for m in ["torch", "triton", "flashinfer", "humming", "vllm", "vllm._C_stable_libtorch", "vllm._moe_C_stable_libtorch", "vllm.cumem_allocator",
          "mistral_common", "xgrammar", "tilelang", "cutlass", "transformers", "cuda.bindings.driver", "vllm.models.mistral.mistral_large5.nvidia.model"]:
    t = time.time()
    try:
        mod = importlib.import_module(m); print(f"OK   {m:55s} {getattr(mod, '__version__', '')} ({time.time()-t:.1f}s) {getattr(mod, '__file__', '')}")
    except Exception as e:
        print(f"FAIL {m:55s} {type(e).__name__}: {str(e)[:220]}")
import torch; print("torch cuda build", torch.version.cuda, "arch list", torch.cuda.get_arch_list() if hasattr(torch.cuda, "get_arch_list") else "?")
PY
