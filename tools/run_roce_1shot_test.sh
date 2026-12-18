#!/bin/bash
# run_roce_1shot_test.sh: run on rank 0. Standalone 4-node test of Roce1ShotAllReduce (correctness over 50 eager calls
# and 200 CUDA-graph replays, then latency) against NCCL. Needs the fabric and GPUs free: refuses while a server
# answers on :$PORT. Needs src/roce_1shot_all_reduce.py in the fork and libroce_1shot_verbs.so in $RT_DIR/syslib.
set -u
# shellcheck source=../scripts/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/common.sh"
load_nodes || exit 1
if curl -s -m 3 -o /dev/null "http://127.0.0.1:$PORT/v1/models"; then
  echo "REFUSED: a server answers on :$PORT. Stop it first (scripts/stop_flash.sh)." >&2
  exit 1
fi
RANGE=""; [ -n "$ADDR_RANGE" ] && RANGE="NCCL_IB_ADDR_RANGE=$ADDR_RANGE"
cleanup() { for r in 3 2 1 0; do J $r "docker rm -f roce-1shot-r$r >/dev/null 2>&1 || true" >/dev/null 2>&1; done; }
cleanup
pids=()
for r in 3 2 1 0; do
  p=$RT_DIR; rd=$RECIPE_DIR; [ $r = 0 ] || { p=$WORKER_RT_DIR; rd=$WORKER_RECIPE_DIR; }
  o=$p/omni-rootfs
  ldp="/opt/vllm-omni-cudnn/nvidia/cudnn/lib:/usr/local/nvidia/lib64:/usr/local/cuda-13.0/lib64:/usr/local/nvidia/lib:/opt/flash-syslib"
  cmd="docker run --rm --name roce-1shot-r$r --gpus all --network host --ipc host --ulimit memlock=-1:-1 --ulimit stack=67108864 --cap-add IPC_LOCK --device /dev/infiniband:/dev/infiniband -v $o/usr/local/lib/python3.12/dist-packages:/usr/local/lib/python3.12/dist-packages:ro -v $o/usr/local/cuda-13.0:/usr/local/cuda-13.0:ro -v $o/opt/vllm-omni-cudnn:/opt/vllm-omni-cudnn:ro -v $p/syslib:/opt/flash-syslib:ro -v $p/work:/work:ro -v $rd:/recipe:ro $IMAGE env -i PATH=/work/venv/bin:/usr/local/cuda-13.0/bin:/usr/bin:/bin LD_LIBRARY_PATH=$ldp CUDA_HOME=/usr/local/cuda-13.0 NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility HOME=/tmp LANG=C.UTF-8 PYTHONPATH=/work/src NCCL_NET=IB NCCL_IB_DISABLE=0 NCCL_IB_HCA=$HCA NCCL_IB_GID_INDEX=$GID NCCL_IB_ROCE_VERSION_NUM=2 NCCL_IB_ADDR_FAMILY=AF_INET $RANGE NCCL_SOCKET_IFNAME=$NIC GLOO_SOCKET_IFNAME=$NIC NCCL_NVLS_ENABLE=0 NCCL_CROSS_NIC=0 NCCL_IB_MERGE_NICS=0 NCCL_CUMEM_ENABLE=0 NCCL_IGNORE_CPU_AFFINITY=1 NCCL_DEBUG=WARN VLLM_ROCE_1SHOT_DEV=$HCA MASTER_ADDR=${NODE_IPS[0]} MASTER_PORT=29655 RANK=$r WORLD_SIZE=4 timeout 75 /work/venv/bin/python /recipe/tools/test_roce_1shot_ar.py"
  if [ "$r" != 0 ]; then
    J $r "$cmd" 2>&1 | sed "s/^/[r$r] /" >/dev/null &
    pids+=($!)
  else
    J 0 "$cmd"
  fi
done
wait "${pids[@]}" 2>/dev/null || true
cleanup
