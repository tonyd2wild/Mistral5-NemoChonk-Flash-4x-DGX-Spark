#!/bin/bash
# stop_flash.sh: run on rank 0. Removes the Flash container on all four nodes (head first), stops the boot cache
# flushers and drops the page caches.
# shellcheck source=common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
load_nodes || exit 1
for r in 0 1 2 3; do
  J $r "docker rm -f $CONTAINER >/dev/null 2>&1; pkill -f '[f]lash_cache_flusher'; sync; echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null; echo \"\$(hostname): flash \$(docker ps -a --format '{{.Names}}' | grep -x $CONTAINER || echo gone), avail \$(free -g | awk '/^Mem:/{print \$7}') GiB\""
done
