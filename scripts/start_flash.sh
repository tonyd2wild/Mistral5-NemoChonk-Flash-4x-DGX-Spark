#!/bin/bash
# start_flash.sh: run on rank 0 (the head). NemoChonk Flash 422B-A24B, TP4 over the four nodes in the node list,
# OpenAI API on rank 0 :$PORT (default 8000). Worker-first: ranks 3, 2, 1, then 0 (head).
# Knobs (env, forwarded to every node): PORT GMU MAXLEN MAXSEQS MAXBATCHED MTP MTP_TOKENS EAGER CG_SIZES ONLINE_MXFP8
#   MXFP8_LM_HEAD SKIP_PLAIN_CHAT_GRAMMAR ROCE_1SHOT SERVED_NAMES VLLM_EXTRA NCCL_EXTRA FLASH_ENV_EXTRA RAILS FLUSH FLUSH_GIB FLUSH_SECS MIN_AVAIL
#   NCCL_DEBUG MASTER_PORT CUDA_COMPAT plus the fabric/path settings in common.sh. Local only: WAIT_MIN (45), HEAD_DELAY (20).
# Variants:  EAGER=1 MTP=0 ./scripts/start_flash.sh   (bring-up without graphs or MTP)  |  GMU=0.78 ...  (more host headroom)
# Rollback to the stock code path: ONLINE_MXFP8=0 MXFP8_LM_HEAD=0 ROCE_1SHOT=0 CG_SIZES=0 ./scripts/start_flash.sh
# Stop: ./scripts/stop_flash.sh
set -u
KN=""
for v in PORT GMU MAXLEN MAXSEQS MAXBATCHED MTP MTP_TOKENS EAGER SERVED_NAMES VLLM_EXTRA NCCL_EXTRA RAILS FLUSH MIN_AVAIL NCCL_DEBUG \
         MASTER_PORT FLASH_ENV_EXTRA CUDA_COMPAT FLUSH_GIB FLUSH_SECS ONLINE_MXFP8 MXFP8_LM_HEAD SKIP_PLAIN_CHAT_GRAMMAR CG_SIZES ROCE_1SHOT VLLM_DISABLED_KERNELS \
         IMAGE CONTAINER NODE_DIR NIC HCA HCA2 GID ADDR_RANGE BUSY_CONTAINERS; do
  [ -n "${!v+x}" ] && KN+="$v=$(printf %q "${!v}") "
done
# shellcheck source=common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
load_nodes || exit 1
P=$PORT
HEADLOG=$NODE_DIR/logs/flash-r0-latest.log
echo "== $(date -u +%FT%TZ) start_flash knobs: ${KN:-defaults}"
echo "   nodes: ${NODE_IPS[*]}"
if ss -ltn "sport = :$P" | grep -q LISTEN; then echo "REFUSED: something listens on :$P" >&2; exit 1; fi
for r in 0 1 2 3; do
  node_sh $r status $r || { echo "REFUSED: cannot reach rank $r" >&2; exit 1; }
done
abort() { echo "ABORT: $*" >&2; bash "$RECIPE_DIR/scripts/stop_flash.sh"; exit 1; }
for r in 3 2 1; do node_sh $r start $r || abort "rank $r did not start"; done
sleep "${HEAD_DELAY:-20}"
node_sh 0 start 0 || abort "head did not start"
T0=$(date +%s); LIM=$(( ${WAIT_MIN:-45} * 60 )); last=""
while :; do
  if curl -sf -m 3 "http://127.0.0.1:$P/v1/models" >/dev/null; then echo "UP on :$P after $(( $(date +%s) - T0 )) s"; break; fi
  for r in 0 1 2 3; do
    st=$(J $r "docker inspect -f '{{.State.Status}}' $CONTAINER 2>/dev/null || echo gone")
    [ "$st" = running ] || { node_sh $r log $r >&2; abort "rank $r container $st"; }
  done
  s=$(grep -aE "Loading weights took|Model loading took|Available KV cache|GPU KV cache size|Maximum concurrency|Capturing CUDA graph|Graph capturing finished|init engine|Application startup complete" "$HEADLOG" 2>/dev/null | tail -1 | cut -c1-200)
  [ -n "$s" ] && [ "$s" != "$last" ] && { echo "  $(( $(date +%s) - T0 ))s r0: $s"; last=$s; }
  if [ -z "${warned:-}" ] && grep -aqE "EngineCore failed|Traceback \(most recent|NCCL error|CUDA error|out of memory" "$HEADLOG" 2>/dev/null; then
    warned=1
    grep -aE -m5 -B2 -A8 "EngineCore failed|Traceback|NCCL error|CUDA error|out of memory" "$HEADLOG" >&2
    echo "ERROR lines in the head log (container still up?) - inspect, then stop_flash.sh" >&2
  fi
  [ $(( $(date +%s) - T0 )) -gt $LIM ] && abort "not up after ${WAIT_MIN:-45} min"
  sleep 15
done
for r in 0 1 2 3; do J $r "free -g | awk '/^Mem:/{print \"rank $r avail \" \$7 \" GiB\"}'"; done
grep -aE "Loading weights took|Model loading took|GPU KV cache size|Maximum concurrency|Graph capturing finished" "$HEADLOG" | cut -c1-220
echo "next: python3 $RECIPE_DIR/scripts/smoke_flash.py --port $P"
