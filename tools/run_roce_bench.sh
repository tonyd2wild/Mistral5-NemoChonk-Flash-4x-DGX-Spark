#!/bin/bash
# run_roce_bench.sh: run on rank 0. Standalone 4-node NCCL all-reduce sweep over RoCE at the Flash decode shapes
# (tools/bench_roce_ar.py) for several NCCL protocol/algorithm settings. Needs the fabric and GPUs free: refuses
# while a server answers on :$PORT.
set -u
# shellcheck source=../scripts/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/common.sh"
load_nodes || exit 1
if curl -s -m 3 -o /dev/null "http://127.0.0.1:$PORT/v1/models"; then
  echo "REFUSED: a server answers on :$PORT. Stop it first (scripts/stop_flash.sh)." >&2
  exit 1
fi

cleanup() {
  for r in 3 2 1 0; do J $r "docker rm -f roce-bench-r$r >/dev/null 2>&1 || true" >/dev/null 2>&1; done
}

run_one() {
  local tag=$1 rails=$2 extra="$3" port=${4:-29645}
  echo "=== Running RoCE AR bench: $tag (RAILS=$rails, $extra) ==="
  cleanup
  local hca="$HCA" range=""
  [ -n "$ADDR_RANGE" ] && range="NCCL_IB_ADDR_RANGE=$ADDR_RANGE"
  [ "$rails" = "2" ] && { hca="$HCA,$HCA2"; range=""; }
  local pids=()
  for r in 3 2 1 0; do
    local p=$RT_DIR rd=$RECIPE_DIR; [ $r = 0 ] || { p=$WORKER_RT_DIR; rd=$WORKER_RECIPE_DIR; }
    local o=$p/omni-rootfs
    local ldp="/opt/vllm-omni-cudnn/nvidia/cudnn/lib:/usr/local/nvidia/lib64:/usr/local/cuda-13.0/lib64:/usr/local/nvidia/lib"
    local cmd="docker run --rm --name roce-bench-r$r --gpus all --network host --ipc host --ulimit memlock=-1:-1 --ulimit stack=67108864 --cap-add IPC_LOCK --device /dev/infiniband:/dev/infiniband -v $o/usr/local/lib/python3.12/dist-packages:/usr/local/lib/python3.12/dist-packages:ro -v $o/usr/local/cuda-13.0:/usr/local/cuda-13.0:ro -v $o/opt/vllm-omni-cudnn:/opt/vllm-omni-cudnn:ro -v $p/work:/work:ro -v $rd:/recipe:ro $IMAGE env -i PATH=/work/venv/bin:/usr/local/cuda-13.0/bin:/usr/bin:/bin LD_LIBRARY_PATH=$ldp CUDA_HOME=/usr/local/cuda-13.0 NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility HOME=/tmp LANG=C.UTF-8 PYTHONPATH=/work/src NCCL_NET=IB NCCL_IB_DISABLE=0 NCCL_IB_HCA=$hca NCCL_IB_GID_INDEX=$GID NCCL_IB_ROCE_VERSION_NUM=2 NCCL_IB_ADDR_FAMILY=AF_INET $range NCCL_SOCKET_IFNAME=$NIC GLOO_SOCKET_IFNAME=$NIC NCCL_NVLS_ENABLE=0 NCCL_CROSS_NIC=0 NCCL_IB_MERGE_NICS=0 NCCL_CUMEM_ENABLE=0 NCCL_IGNORE_CPU_AFFINITY=1 NCCL_DEBUG=WARN MASTER_ADDR=${NODE_IPS[0]} MASTER_PORT=$port RANK=$r WORLD_SIZE=4 BENCH_TAG=$tag $extra timeout 35 /work/venv/bin/python /recipe/tools/bench_roce_ar.py"
    if [ "$r" != 0 ]; then
      J $r "$cmd" >/dev/null 2>&1 &
      pids+=($!)
    else
      J 0 "$cmd" || echo "[$tag] TIMED OUT OR FAILED (exit $?)"
    fi
  done
  wait "${pids[@]}" 2>/dev/null || true
  cleanup
}

run_one "1rail_default" 1 "" 29645
run_one "1rail_LL_Tree" 1 "NCCL_PROTO=LL NCCL_ALGO=Tree" 29646
run_one "1rail_LL_Ring" 1 "NCCL_PROTO=LL NCCL_ALGO=Ring" 29647
run_one "1rail_LL128_Tree" 1 "NCCL_PROTO=LL128 NCCL_ALGO=Tree" 29648
run_one "1rail_LL_Tree_1ch" 1 "NCCL_PROTO=LL NCCL_ALGO=Tree NCCL_MIN_NCHANNELS=1 NCCL_MAX_NCHANNELS=1" 29649
run_one "1rail_LL_Tree_2ch" 1 "NCCL_PROTO=LL NCCL_ALGO=Tree NCCL_MIN_NCHANNELS=2 NCCL_MAX_NCHANNELS=2" 29650
