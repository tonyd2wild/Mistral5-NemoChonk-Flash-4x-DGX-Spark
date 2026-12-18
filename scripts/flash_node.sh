#!/bin/bash
# flash_node.sh start|stop|status|print|log <rank>: runs ON one node. start_flash.sh / stop_flash.sh call it on
# every node (rank 0 locally, the workers over ssh).
# Container $CONTAINER = $IMAGE (NGC PyTorch 26.07, already pulled on every node) + read-only bind mounts:
#   $RT_DIR/omni-rootfs: python packages, CUDA 13.0 and cuDNN of the vllm-omni nightly image (rootfs extracted once)
#   $RT_DIR/work: Mistral's fork with patches/flash_00_all_combined.diff + its venv (/work)
#   $RT_DIR/syslib: shared libs NGC lacks + libroce_1shot_verbs.so (/opt/flash-syslib)
#   $MODEL_DIR (/model), this repo (/recipe), and $NODE_DIR on local disk (/node: caches, logs; writable).
# Settings: scripts/common.sh. Knobs (env, same on all 4): PORT 8000, GMU 0.79, MAXLEN 1048576, MAXSEQS 32,
#   MAXBATCHED 8192, MTP 1, MTP_TOKENS 3, EAGER 0, CG_SIZES (list; 0 = vLLM default), ONLINE_MXFP8 1, MXFP8_LM_HEAD 1,
#   SKIP_PLAIN_CHAT_GRAMMAR 0 (1 = skip redundant plain-chat Lark grammar), ROCE_1SHOT 1, SERVED_NAMES "nemochonk-flash", VLLM_EXTRA "", NCCL_EXTRA "" (extra K=V env pairs),
#   RAILS 1 (2 = also NCCL over $HCA2), FLUSH 1, CUDA_COMPAT 0 (1 = NGC forward-compat libcuda),
#   FLASH_ENV_EXTRA "" (more K=V, e.g. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True), MIN_AVAIL 100 (GiB).
# Per node: NODE_IP (this node's fabric IP) and MASTER_ADDR (rank 0's); both default to the node list.
set -u
# shellcheck source=common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
CMD=${1:?usage: flash_node.sh start|stop|status|print|log <rank>}; R=${2:-}
NAME=$CONTAINER
LOCAL=$NODE_DIR
RT=$RT_DIR; MODEL=$MODEL_DIR
OMNI=$RT/omni-rootfs

case "$CMD" in
stop)
  docker rm -f "$NAME" >/dev/null 2>&1 && echo "$(hostname): $NAME removed" || echo "$(hostname): $NAME not running"
  pkill -f "[f]lash_cache_flusher" 2>/dev/null; true
  exit 0 ;;
status)
  docker ps -a --filter "name=^/$NAME$" --format "$(hostname): {{.Names}} {{.Status}}" | grep . || echo "$(hostname): $NAME absent"
  echo "$(hostname): avail $(free -g | awk '/^Mem:/{print $7}') GiB, MemFree $(awk '/^MemFree:/{print int($2/1048576)}' /proc/meminfo) GiB"
  exit 0 ;;
log)
  tail -40 "$LOCAL/logs/flash-r$R-latest.log"
  exit 0 ;;
start|print) ;;
*) echo "unknown command $CMD" >&2; exit 2 ;;
esac

case "$R" in
  0|1|2|3) ;;
  *) echo "rank must be 0..3" >&2; exit 2 ;;
esac
if [ -z "${NODE_IP:-}" ] || [ -z "${MASTER_ADDR:-}" ]; then load_nodes || exit 2; fi
IP=${NODE_IP:-${NODE_IPS[$R]}}
MASTER=${MASTER_ADDR:-${NODE_IPS[0]}}

# ---- preflight (refuses rather than fights another GPU job) ----
fail() { echo "$(hostname) rank $R REFUSED: $*" >&2; exit 1; }
for p in "$MODEL/params.json" "$RT/syslib/libxcb.so.1" "$RT/work/venv/bin/vllm" "$RT/work/src/vllm/__init__.py" "$RECIPE_DIR/scripts/serve_flash.sh" \
         "$OMNI/usr/local/lib/python3.12/dist-packages/torch/__init__.py" "$OMNI/usr/local/cuda-13.0" "$OMNI/opt/vllm-omni-cudnn"; do
  [ -e "$p" ] || fail "missing $p (is the shared directory mounted on this node? see RT_DIR / MODEL_DIR / WORKER_* in scripts/common.sh)"
done
docker image inspect "$IMAGE" >/dev/null 2>&1 || fail "image $IMAGE not present"
if [ "$CMD" = start ]; then
  docker ps --format '{{.Names}}' | grep -qE "^(${NAME}${BUSY_CONTAINERS:+|$BUSY_CONTAINERS})$" && fail "a GPU job is running: $(docker ps --format '{{.Names}}' | tr '\n' ' ')"
  ip -4 addr show "$NIC" | grep -q "$IP/" || fail "fabric IP $IP not on $NIC"
  [ "$(awk '{print $2}' "/sys/class/infiniband/$HCA/ports/1/state" 2>/dev/null)" = ACTIVE ] || fail "$HCA not ACTIVE"
  sync; echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null
  AVAIL=$(( $(awk '/^MemAvailable:/{print $2}' /proc/meminfo) / 1048576 ))
  [ "$AVAIL" -ge "${MIN_AVAIL:-100}" ] || fail "MemAvailable $AVAIL GiB < ${MIN_AVAIL:-100} (another GPU job still up?)"
fi
mkdir -p "$LOCAL/cache" "$LOCAL/logs" "$LOCAL/home"

HCAS=$HCA; RANGE=(); [ -n "$ADDR_RANGE" ] && RANGE=(NCCL_IB_ADDR_RANGE=$ADDR_RANGE)
[ "${RAILS:-1}" = "2" ] && { HCAS=$HCA,$HCA2; RANGE=(); }   # rail 2 = the second port, on its own subnet (set it up first)
# CUDA_COMPAT=0 (default): the driver's own libcuda (580.x). 1: NGC's CUDA 13.3 forward-compat libcuda (lib.real).
LDP=/opt/vllm-omni-cudnn/nvidia/cudnn/lib:/usr/local/nvidia/lib64:/usr/local/cuda-13.0/lib64:/usr/local/nvidia/lib:/opt/flash-syslib
# /opt/flash-syslib = X11/GL libs copied from the omni rootfs that NGC lacks (opencv-python needs libxcb/libGL for mistral_common image prep)
[ "${CUDA_COMPAT:-0}" = "1" ] && LDP=/usr/local/cuda/compat/lib.real:$LDP
ENVS=(
  PATH=/work/venv/bin:/usr/local/cuda-13.0/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
  LD_LIBRARY_PATH=$LDP
  LD_PRELOAD=/opt/vllm-omni-cudnn/nvidia/cudnn/lib/libcudnn.so.9
  CUDA_HOME=/usr/local/cuda-13.0 CUDA_VERSION=13.0.2 NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility
  "TORCH_CUDA_ARCH_LIST=8.0 8.7 8.9 9.0 10.0 11.0 12.0" VLLM_ENABLE_CUDA_COMPATIBILITY=0
  HOME=/node/home LANG=C.UTF-8 PYTHONPATH=/work/src PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 VLLM_PLUGINS=
  "GIT_CONFIG_COUNT=1" "GIT_CONFIG_KEY_0=safe.directory" "GIT_CONFIG_VALUE_0=*"
  HF_HOME=/node/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
  TRITON_CACHE_DIR=/node/cache/triton VLLM_CACHE_ROOT=/node/cache/vllm FLASHINFER_WORKSPACE_BASE=/node/cache/flashinfer
  TORCHINDUCTOR_CACHE_DIR=/node/cache/inductor CUDA_CACHE_PATH=/node/cache/nv HUMMING_CACHE_DIR=/node/cache/humming
  TILELANG_CACHE_DIR=/node/cache/tilelang
  FLASH_RANK=$R VLLM_HOST_IP=$IP VLLM_ENGINE_READY_TIMEOUT_S=3600
  # multi-node: no NVLink/multicast across Sparks -> keep every fused/IPC all-reduce path off
  VLLM_MISTRAL_FUSED_AR_WIDE_RESIDUAL=0 VLLM_ALLREDUCE_USE_SYMM_MEM=0
  # fabric: the NCCL settings that worked for vLLM TP4 across four Sparks on one RoCE rail
  NCCL_NET=IB NCCL_IB_DISABLE=0 NCCL_IB_HCA=$HCAS NCCL_IB_GID_INDEX=$GID NCCL_IB_ROCE_VERSION_NUM=2 NCCL_IB_ADDR_FAMILY=AF_INET
  ${RANGE[@]+"${RANGE[@]}"} NCCL_SOCKET_IFNAME=$NIC GLOO_SOCKET_IFNAME=$NIC TP_SOCKET_IFNAME=$NIC MN_IF_NAME=$NIC
  NCCL_NVLS_ENABLE=0 NCCL_CROSS_NIC=0 NCCL_IB_MERGE_NICS=0 NCCL_CUMEM_ENABLE=0 NCCL_IGNORE_CPU_AFFINITY=1
  NCCL_DEBUG=${NCCL_DEBUG:-WARN} TORCH_NCCL_ASYNC_ERROR_HANDLING=1
  VLLM_ROCE_1SHOT_DEV=$HCA
  PORT=$PORT GMU=${GMU:-0.79} MAXLEN=${MAXLEN:-1048576} MAXSEQS=${MAXSEQS:-32} MAXBATCHED=${MAXBATCHED:-8192}
  MTP=${MTP:-1} MTP_TOKENS=${MTP_TOKENS:-3} EAGER=${EAGER:-0} "SERVED_NAMES=${SERVED_NAMES:-nemochonk-flash}"
  "VLLM_EXTRA=${VLLM_EXTRA:-}" "CG_SIZES=${CG_SIZES:-1,2,3,4,5,6,8,10,12,15,16,20,24,25,30,32,40,48,64,80,96,128}" MASTER_ADDR=$MASTER MASTER_PORT=$MASTER_PORT
)
if [ "${ONLINE_MXFP8:-1}" = "1" ]; then ENVS+=(VLLM_ML5_ONLINE_MXFP8=1); fi
if [ "${MXFP8_LM_HEAD:-1}" = "1" ]; then ENVS+=(VLLM_ML5_MXFP8_LM_HEAD=1); fi
if [ "${SKIP_PLAIN_CHAT_GRAMMAR:-0}" = "1" ]; then ENVS+=(VLLM_ML5_SKIP_PLAIN_CHAT_GRAMMAR=1); fi
if [ "${ROCE_1SHOT:-1}" = "1" ]; then ENVS+=(VLLM_ROCE_1SHOT_ALLREDUCE=1); fi
if [ "${ONLINE_MXFP8:-1}" = "1" ] || [ "${MXFP8_LM_HEAD:-1}" = "1" ]; then
  ENVS+=(VLLM_DISABLED_KERNELS=${VLLM_DISABLED_KERNELS:-FlashInferCutedslMxfp8LinearKernel,FlashInferCutlassMxfp8LinearKernel,MarlinMxfp8LinearKernel})
fi
# shellcheck disable=SC2206
[ -n "${NCCL_EXTRA:-}" ] && ENVS+=(${NCCL_EXTRA})
# shellcheck disable=SC2206
[ -n "${FLASH_ENV_EXTRA:-}" ] && ENVS+=(${FLASH_ENV_EXTRA})
LOG=$LOCAL/logs/flash-r$R-$(date -u +%Y%m%d-%H%M%S).log
RUN=(docker run -d --name "$NAME" --restart no --gpus all --network host --ipc host --shm-size 32g
  --memory 112g --memory-swap 112g --oom-score-adj 500
  --ulimit memlock=-1:-1 --ulimit stack=67108864 --cap-add IPC_LOCK --device /dev/infiniband:/dev/infiniband
  -v "$OMNI/usr/local/lib/python3.12/dist-packages:/usr/local/lib/python3.12/dist-packages:ro"
  -v "$OMNI/usr/local/cuda-13.0:/usr/local/cuda-13.0:ro"
  -v "$OMNI/opt/vllm-omni-cudnn:/opt/vllm-omni-cudnn:ro"
  -v "$RT/syslib:/opt/flash-syslib:ro"
  -v "$RT/work:/work:ro" -v "$RECIPE_DIR:/recipe:ro" -v "$MODEL:/model:ro" -v "$LOCAL:/node"
  "$IMAGE" env -i "${ENVS[@]}" bash -c "bash /recipe/scripts/serve_flash.sh 2>&1 | tee /node/logs/$(basename "$LOG")")
if [ "$CMD" = print ]; then printf '%q ' "${RUN[@]}"; echo; exit 0; fi
"${RUN[@]}" >/dev/null || fail "docker run failed"
ln -sfn "$(basename "$LOG")" "$LOCAL/logs/flash-r$R-latest.log"
# GB10: keep the page cache (NFS weight reads) from starving the KV slab during the load
if [ "${FLUSH:-1}" = "1" ]; then
  nohup setsid bash "$RECIPE_DIR/scripts/flash_cache_flusher.sh" >/dev/null 2>&1 < /dev/null &
fi
echo "$(hostname) rank $R: $NAME started (ip $IP, avail before ${AVAIL:-?} GiB), log $LOG"
