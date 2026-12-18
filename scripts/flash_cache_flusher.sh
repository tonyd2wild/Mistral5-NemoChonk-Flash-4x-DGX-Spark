#!/bin/bash
# flash_cache_flusher.sh: started by flash_node.sh on each node during a Flash boot. Drops the page cache whenever
# Cached > FLUSH_GIB (default 16) GiB, for FLUSH_SECS (default 1800 s). Needs passwordless `sudo tee`.
# Why: on GB10 the GPU and the page cache share one memory pool. Reading ~258 GB of weights over NFS fills the
# page cache, and that memory is then missing when vLLM sizes the KV cache and captures CUDA graphs after the load.
end=$((SECONDS + ${FLUSH_SECS:-1800}))
while [ $SECONDS -lt $end ]; do
  c=$(awk '/^Cached:/{print int($2/1048576)}' /proc/meminfo)
  if [ "${c:-0}" -gt "${FLUSH_GIB:-16}" ]; then sync; echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null; fi
  sleep 5
done
