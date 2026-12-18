#!/bin/bash
# serve_flash.sh: runs INSIDE the nemochonk-flash container on each node (started by flash_node.sh).
# Rank 0 = API server on :$PORT; ranks 1-3 = --headless workers. Same argv on every node.
set -u
R=${FLASH_RANK:?FLASH_RANK unset}
mkdir -p /node/cache /node/logs /node/home
SPEC_ARGS=()
if [ "${MTP:-1}" = "1" ]; then
  SPEC_ARGS=(--speculative-config "{\"method\": \"mtp\", \"num_speculative_tokens\": ${MTP_TOKENS:-3}}")
fi
EAGER_ARGS=(); [ "${EAGER:-0}" = "1" ] && EAGER_ARGS=(--enforce-eager)
ROLE_ARGS=();  [ "$R" != "0" ] && ROLE_ARGS=(--headless)
CG_DEFAULT="1,2,3,4,5,6,8,10,12,15,16,20,24,25,30,32,40,48,64,80,96,128"
CG_EFF=${CG_SIZES:-$CG_DEFAULT}
CG_ARGS=();    [ "$CG_EFF" != "0" ] && CG_ARGS=(--compilation-config "{\"cudagraph_capture_sizes\": [${CG_EFF}]}")
# shellcheck disable=SC2086
exec ${VLLM_BIN:-/work/venv/bin/vllm} serve /model \
  --served-model-name ${SERVED_NAMES:-nemochonk-flash} \
  --host 0.0.0.0 --port "${PORT:-8000}" \
  --tokenizer-mode mistral --config-format mistral --load-format mistral --dtype bfloat16 \
  --reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice \
  --mm-encoder-attn-backend TORCH_SDPA \
  --tensor-parallel-size 4 --distributed-executor-backend mp \
  --nnodes 4 --node-rank "$R" --master-addr "${MASTER_ADDR:?MASTER_ADDR unset}" --master-port "${MASTER_PORT:-29641}" \
  --disable-custom-all-reduce \
  --max-model-len "${MAXLEN:-1048576}" \
  --max-num-seqs "${MAXSEQS:-32}" \
  --max-num-batched-tokens "${MAXBATCHED:-8192}" \
  --gpu-memory-utilization "${GMU:-0.79}" \
  "${SPEC_ARGS[@]}" "${EAGER_ARGS[@]}" "${CG_ARGS[@]}" "${ROLE_ARGS[@]}" ${VLLM_EXTRA:-}
