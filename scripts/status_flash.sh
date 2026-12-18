#!/bin/bash
# status_flash.sh: run on rank 0. Container state and free memory on all four nodes, then the API on :$PORT.
# shellcheck source=common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
load_nodes || exit 1
for r in 0 1 2 3; do node_sh $r status $r || echo "rank $r: unreachable"; done
if curl -sf -m 3 "http://127.0.0.1:$PORT/v1/models" >/dev/null; then echo "API: up on :$PORT"; else echo "API: not answering on :$PORT"; fi
