#!/bin/bash
# run_cpucheck.sh <what> : CPU-only check in a capped, GPU-less, network-less container (2 GiB RAM, 2 CPUs) on any node
# that sees $RT_DIR and $MODEL_DIR. Safe next to a running GPU job.
# what = probe (tools/env_probe.sh: unresolved shared libs + key imports) | check (tools/flash_cpu_check.py)
# Extra env passed through: STEPS KV_GIB MTP DTYPE FAKE_TP MAXLEN SEQS ONLINE_MXFP8 MXFP8_LM_HEAD VLLM_DISABLED_KERNELS
set -u
# shellcheck source=../scripts/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/common.sh"
WHAT=${1:-probe}
RT=$RT_DIR; OMNI=$RT/omni-rootfs; MODEL=$MODEL_DIR
OUT=$NODE_DIR/cpucheck; mkdir -p "$OUT/cache" "$OUT/home"
avail=$(( $(awk '/^MemAvailable:/{print $2}' /proc/meminfo) / 1048576 ))
[ "$avail" -ge 5 ] || { echo "REFUSED: MemAvailable $avail GiB < 5"; exit 1; }
CMD="bash /recipe/tools/env_probe.sh"
STUB='mkdir -p /tmp/stub && ln -sf "$(find /usr/local/cuda-13.0/ -path "*stubs*" -name libcuda.so | head -1)" /tmp/stub/libcuda.so.1 && export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/tmp/stub && '
[ "$WHAT" = check ] && CMD="$STUB cd /recipe/tools && nice -n 19 /work/venv/bin/python -X faulthandler flash_cpu_check.py"
docker rm -f flash-cpucheck >/dev/null 2>&1
exec docker run --rm --name flash-cpucheck --memory 2g --memory-swap 2g --cpus 2 --cpu-shares 32 --pids-limit 1024 \
  --network none --oom-score-adj 1000 \
  -v "$OMNI/usr/local/lib/python3.12/dist-packages:/usr/local/lib/python3.12/dist-packages:ro" \
  -v "$OMNI/usr/local/cuda-13.0:/usr/local/cuda-13.0:ro" -v "$OMNI/opt/vllm-omni-cudnn:/opt/vllm-omni-cudnn:ro" \
  -v "$RT/work:/work:ro" -v "$RECIPE_DIR:/recipe:ro" -v "$MODEL:/model:ro" -v "$OUT:/node" \
  "$IMAGE" env -i \
  PATH=/work/venv/bin:/usr/local/cuda-13.0/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
  LD_LIBRARY_PATH=/opt/vllm-omni-cudnn/nvidia/cudnn/lib:/usr/local/cuda-13.0/lib64 \
  CUDA_HOME=/usr/local/cuda-13.0 HOME=/node/home LANG=C.UTF-8 PYTHONPATH=/work/src PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
  VLLM_PLUGINS= HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 CUDA_VISIBLE_DEVICES= \
  TRITON_CACHE_DIR=/node/cache/triton VLLM_CACHE_ROOT=/node/cache/vllm TORCHINDUCTOR_CACHE_DIR=/node/cache/inductor \
  VLLM_MISTRAL_FUSED_AR_WIDE_RESIDUAL=${FUSED_AR:-0} VLLM_ALLREDUCE_USE_SYMM_MEM=0 \
  VLLM_ML5_ONLINE_MXFP8=${ONLINE_MXFP8:-0} VLLM_ML5_MXFP8_LM_HEAD=${MXFP8_LM_HEAD:-0} \
  VLLM_DISABLED_KERNELS=${VLLM_DISABLED_KERNELS:-} \
  STEPS=${STEPS:-config,model,kv,load} KV_GIB=${KV_GIB:-16,20,24,28,30,32,34} MTP=${MTP:-1} DTYPE=${DTYPE:-bfloat16} \
  FAKE_TP=${FAKE_TP:-4} MAXLEN=${MAXLEN:-1048576} SEQS=${SEQS:-16} RANK=${RANK:-0} \
  bash -c "$CMD"
