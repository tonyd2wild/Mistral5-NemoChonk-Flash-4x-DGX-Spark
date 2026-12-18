# Shared settings for the Flash TP4 scripts (sourced, not run). Override any of these in the environment.
#
# Paths are as rank 0 (the head) sees them. The WORKER_* paths are the same directories as the workers see
# them over NFS; they default to the head's paths, so the simplest setup mounts the share at the same path
# on all four nodes.
RECIPE_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)                 # this repo; mounted read-only at /recipe
RT_DIR=${RT_DIR:-$HOME/nemochonk-flash/rt}                                  # runtime: omni-rootfs/, work/, syslib/ (README, section 3)
MODEL_DIR=${MODEL_DIR:-$HOME/nemochonk-flash/NemoChonk-Flash-422B-A24B-Preview}   # the weights; mounted read-only at /model
WORKER_RECIPE_DIR=${WORKER_RECIPE_DIR:-$RECIPE_DIR}
WORKER_RT_DIR=${WORKER_RT_DIR:-$RT_DIR}
WORKER_MODEL_DIR=${WORKER_MODEL_DIR:-$MODEL_DIR}
NODE_DIR=${NODE_DIR:-$HOME/.cache/nemochonk-flash}                          # per-node local disk: JIT caches + logs (/node)

IMAGE=${IMAGE:-nvcr.io/nvidia/pytorch:26.07-py3}   # must be present on every node
CONTAINER=${CONTAINER:-nemochonk-flash}
PORT=${PORT:-8000}
MASTER_PORT=${MASTER_PORT:-29641}

# Fabric (DGX Spark ConnectX-7 names; check yours with `ip -br addr` and `ibv_devices` / `show_gids`)
NIC=${NIC:-enp1s0f0np0}          # netdev of the RoCE port: NCCL / Gloo / vLLM sockets
HCA=${HCA:-rocep1s0f0}           # RDMA device on that port: NCCL IB and the 1-shot all-reduce
HCA2=${HCA2:-roceP2p1s0f0}       # second rail, used only with RAILS=2
GID=${GID:-3}                    # RoCE v2 IPv4 GID index
ADDR_RANGE=${ADDR_RANGE:-}       # optional NCCL_IB_ADDR_RANGE (your fabric subnet in CIDR form)
BUSY_CONTAINERS=${BUSY_CONTAINERS:-}   # optional regex of other GPU containers that must not run during start

NODES_CONF=${NODES_CONF:-$RECIPE_DIR/scripts/nodes.conf}

# load_nodes: fill NODE_IPS[0..3] (fabric IP per rank) and NODE_SSH[1..3] (how rank 0 reaches each worker).
# Source: NODES="ip0 ip1 ip2 ip3" (+ optional SSH_TARGETS="local user@w1 user@w2 user@w3"), else $NODES_CONF.
load_nodes() {
  NODE_IPS=(); NODE_SSH=()
  if [ -n "${NODES:-}" ]; then
    read -r -a NODE_IPS <<< "$NODES"
    [ -n "${SSH_TARGETS:-}" ] && read -r -a NODE_SSH <<< "$SSH_TARGETS"
  elif [ -f "$NODES_CONF" ]; then
    local rank ip ssh_target _
    while read -r rank ip ssh_target _; do
      case "$rank" in 0|1|2|3) NODE_IPS[$rank]=$ip; NODE_SSH[$rank]=${ssh_target:-} ;; esac
    done < "$NODES_CONF"
  else
    echo "no node list: set NODES=\"ip0 ip1 ip2 ip3\" or copy scripts/nodes.conf.example to $NODES_CONF" >&2; return 1
  fi
  local r
  for r in 0 1 2 3; do
    [ -n "${NODE_IPS[$r]:-}" ] || { echo "node list: rank $r has no IP" >&2; return 1; }
    [ -n "${NODE_SSH[$r]:-}" ] || NODE_SSH[$r]=${NODE_IPS[$r]}
  done
  NODE_SSH[0]=local
}

# J <rank> <command>: run a shell command on that rank (rank 0 = this machine, the others over ssh).
J() { local r=$1; shift; if [ "$r" = 0 ]; then bash -c "$*"; else ssh -n -o BatchMode=yes -o ConnectTimeout=10 "${NODE_SSH[$r]}" "$*"; fi; }

# node_sh <rank> <args>: run scripts/flash_node.sh on that rank with the paths that node sees, its fabric IP,
# rank 0's IP as MASTER_ADDR, and the knobs in $KN (set by start_flash.sh).
node_sh() {
  local r=$1; shift
  local rd=$RECIPE_DIR rt=$RT_DIR md=$MODEL_DIR
  [ "$r" = 0 ] || { rd=$WORKER_RECIPE_DIR; rt=$WORKER_RT_DIR; md=$WORKER_MODEL_DIR; }
  J "$r" "${KN:-}RT_DIR=$(printf %q "$rt") MODEL_DIR=$(printf %q "$md") NODE_IP=${NODE_IPS[$r]} MASTER_ADDR=${NODE_IPS[0]} bash $(printf %q "$rd/scripts/flash_node.sh") $*"
}
