# Mistral 5 Flash (NemoChonk 422B-A24B Preview) on four DGX Sparks: vLLM, tensor parallel 4 over RoCE, 1M context, MTP

**Status: tested (2026-12-17).** The model serves across four DGX Sparks with tensor parallel 4 over one 200 GbE RoCE link, at its full 1,048,576-token context, with MTP, reasoning, tool calling and vision. The default config quantizes the BF16 trunk to MXFP8 at load time and runs it on FlashInfer's b12x kernel, shards an MXFP8 `lm_head` across the four ranks, cuts 2 GiB from the warmup memory peak, and sends small all-reduces through a custom 1-shot RoCE RDMA all-reduce instead of NCCL. With MTP 3: **55.3 tok/s** for one user at temp 0 (stock 36.8, +50%), **57.3 tok/s** at temp 0.3 (stock 36.2), **38.6 tok/s per user and 71.5 tok/s combined** with 4 users (stock 27.2 / 48.2), **17/17** functional checks, **49/50** on GSM8K-50, and a **3,392,153-token KV pool** (3.24 full 1M-token requests at once).

Mistral's model card lists 8x H100, 4x H200, 2x B200 or 2x B300 for this model, and its reference engine is a [vLLM fork](https://github.com/mistral/Mistral5-NemoChonk-Preview) for Hopper (sm_90) and Blackwell datacenter GPUs (sm_100/103). A DGX Spark has one GB10 (sm_121) with 128 GB of unified memory, so the 258 GB checkpoint needs four of them. This recipe takes the same sm_121 route as our Nano recipe (Humming's SM12x MXFP4 MoE kernels, the vllm-omni nightly libraries) and adds what TP4 across four separate machines needs.

Related: [tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark](https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark) (Nano on one DGX Spark) and [tonyd2wild/Mistral5-NemoChonk-Nano-4x-RTX3090](https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-4x-RTX3090) (Nano on four RTX 3090s).

Unofficial community recipe. Not affiliated with Mistral AI or NVIDIA. This repo has no weights.

| | Default (MTP 3) | Optional MTP 4 | Stock code path |
|---|---|---|---|
| Launch | `./scripts/start_flash.sh` | `MTP_TOKENS=4 ./scripts/start_flash.sh` | `ONLINE_MXFP8=0 MXFP8_LM_HEAD=0 ROCE_1SHOT=0 CG_SIZES=0 ./scripts/start_flash.sh` |
| Trunk / `lm_head` | MXFP8 on b12x / MXFP8, sharded over 4 ranks | same | BF16 / BF16 |
| Small all-reduces | 1-shot RoCE RDMA | 1-shot RoCE RDMA | NCCL |
| Weights per rank | 60.92 GiB | 60.92 GiB | 63.95 GiB |
| Decode, 1 user, temp 0 | **55.3 tok/s** | 57.7 tok/s | 36.8 tok/s |
| Decode, 1 user, temp 0.3 | **57.3 tok/s** | 59.5 tok/s | 36.2 tok/s |
| Decode per user / combined, 4 users | **38.6 / 71.5 tok/s** | 38.7 / 69.8 tok/s | 27.2 / 48.2 tok/s |
| Time to first token, 1 / 4 users | **0.49 / 1.38 s** | 0.50 / 1.35 s | 0.57 / 1.49 s |
| Smoke test (`scripts/smoke_flash.py`) | **5/5** | 4/5 (one forced tool call missed) | 5/5 |
| End-to-end, 400 tokens, 1 user | **42.0 tok/s** | 40.7 tok/s | 24.8 tok/s |
| GSM8K-50 (effort low) | **49/50** (44 s) | 49/50 (43 s) | 49/50 (53 s) |
| Functional checks | **17/17** | 17/17 | 17/17 |
| KV pool at 1M context | **3,392,153 tokens (3.24x)** | 3,384,592 tokens (3.23x) | 2,968,768 tokens (2.83x) |
| Lowest free memory while serving, head / workers | 9.13 / 10.66 GiB | 9.41 / 10.91 GiB | 8.4 / 9.4 GiB |
| `--gpu-memory-utilization` | 0.79 | 0.79 | 0.82 |

The speed numbers come from real prompts, not a counting prompt: 24 prompts, 3 from each of 8 categories (coding with hidden tests, reasoning, JSON, HTML, prose, narrative, summary, format rules), streamed, 600-token cap, `reasoning_effort: low`. MTP 3 stays the default: MTP 4 is a little faster for one user, but its 4-user combined throughput is lower and it missed the forced tool call in the smoke test. The stock column was measured on the first boot, with the sm_121 dispatch fix but none of the other changes in this repo (BF16 trunk, NCCL, vLLM's default graph sizes, GMU 0.82, MTP 3).

**1-shot RoCE all-reduce vs NCCL** (BF16, four nodes, time per all-reduce inside a CUDA graph; `eval/roce_1shot_test.txt` vs `eval/roce_ar_bench.txt`):

| Shape | Payload | NCCL | 1-shot RoCE | Speedup |
|---|---|---|---|---|
| 1 x 5632 | 11 KiB | 120.3 us | **13.2 us** | **9.1x** |
| 4 x 5632 | 44 KiB | 153.7 us | **27.3 us** | **5.6x** |
| 6 x 5632 | 66 KiB | 159.3 us | **36.1 us** | **4.4x** |
| 16 x 5632 | 176 KiB | 196.2 us | **75.2 us** | **2.6x** |
| 32 x 5632 | 352 KiB | not measured | 133.5 us | |

Checked against NCCL over 50 eager calls and 200 CUDA graph replays per shape (25 full passes of its 8-slot ring): max abs difference 0.0156, one BF16 step at these magnitudes.

## Quick start

On rank 0:

```bash
git clone https://github.com/tonyd2wild/Mistral5-NemoChonk-Flash-4x-DGX-Spark.git ~/nemochonk-flash/recipe
cd ~/nemochonk-flash/recipe
# one-time setup: weights, NFS share, runtime, node list (section 3)
cp scripts/nodes.conf.example scripts/nodes.conf     # then edit: rank, fabric IP, ssh target
./scripts/start_flash.sh                             # all four nodes, OpenAI API on rank 0, port 8000
python3 scripts/smoke_flash.py                       # 5 checks + one speed run
./scripts/status_flash.sh
./scripts/stop_flash.sh
```

## 1. The model

- **Mistral 5 Flash Preview** (NemoChonk family), jointly pretrained by Mistral and NVIDIA. 422.1B total parameters, 24.1B active. 1,048,576-token context. Text and image in, text out. Tool calling. Reasoning effort `low`, `high` (default) or `max`. Mistral recommends `temperature 1.0`, `top_p 1.0`, `min_p 0.005`.
- Layers, as vLLM builds them: 40 GDP linear-attention layers, 12 sparse-MQA attention layers with their indexers, 36 MoE layers with packed MXFP4 routed experts and a shared expert, one MTP layer, a vision encoder. Hidden size 5632, vocabulary 262,144.
- Checkpoint: [mistralai/NemoChonk-Flash-422B-A24B-Preview](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview), 258.3 GB (13 safetensors shards, `params.json`, `tekken.json`). The routed experts are MXFP4. The rest of the trunk (GDP, MQA, shared experts, latent projections, MTP) and the `lm_head` are BF16.
- License: Mistral 5 Ecosystem Open-Weight License, a modified MIT license (see `MODEL_LICENSE.md`).

```bash
export RT_DIR=~/nemochonk-flash/rt MODEL_DIR=~/nemochonk-flash/NemoChonk-Flash-422B-A24B-Preview   # the defaults in scripts/common.sh
hf download mistralai/NemoChonk-Flash-422B-A24B-Preview --local-dir "$MODEL_DIR"
```

## 2. Hardware and software (as tested)

| Item | Value |
|---|---|
| Nodes | 4x DGX Spark: GB10 (sm_121), 128 GB unified memory each (about 119.7 GiB visible to CUDA) |
| Fabric | one ConnectX-7 port per node at 200 GbE, RoCE v2, all four on one switch and one subnet (one rail) |
| Storage | weights and runtime on rank 0, shared read-only to ranks 1 to 3 over NFS on the same fabric |
| Driver | r580 (580.142 and 580.159), CUDA 13.0 |
| Container | `nvcr.io/nvidia/pytorch:26.07-py3` on every node, started under `env -i` with a clean environment |
| Libraries | bind-mounted from the rootfs of `vllm/vllm-omni:nightly-f6e0087788a977e906200deb77e2605f5a9ca5d1`: torch 2.14.0+cu132, flashinfer 0.7.6.post1 (sm121a JIT cache), humming 0.1.20, triton 3.8.0, NCCL 2.30.7, CUDA 13.0, cuDNN |
| Engine | Mistral's fork at `16916ca8d880553d3fa46e40715654c1b6d2f2c3` (`patches/BASE_COMMIT`), editable install on the precompiled kernels, + `patches/flash_00_all_combined.diff` + `src/roce_1shot_all_reduce.py` |

Rank 0 is the head: it serves the OpenAI API and runs the start and stop scripts. Ranks 1 to 3 are headless workers. The workers load their weights over NFS. Every node keeps its JIT caches on its own disk.

## 3. Setup (once)

Layout. `RT_DIR` and `MODEL_DIR` live on rank 0 and are shared read-only with the workers. `NODE_DIR` is per node, on local disk. The commands below run on rank 0 from this repo's directory, with `RT_DIR` and `MODEL_DIR` set as in section 1.

```
$RT_DIR/omni-rootfs/   rootfs of the vllm-omni nightly image (we use its dist-packages, CUDA 13.0, cuDNN)
$RT_DIR/work/src/      Mistral's fork at patches/BASE_COMMIT + patches/flash_00_all_combined.diff + src/roce_1shot_all_reduce.py
$RT_DIR/work/venv/     venv with the fork installed editable
$RT_DIR/syslib/        libroce_1shot_verbs.so + the X11/GL libraries opencv needs and NGC lacks
$MODEL_DIR/            the weights
$NODE_DIR/             JIT caches and logs (created by the scripts; default ~/.cache/nemochonk-flash)
```

Steps:

1. **Weights** on rank 0 (`hf download` above).
2. **NFS.** Export the directory that holds `RT_DIR`, `MODEL_DIR` and a clone of this repo from rank 0, read-only, and mount it on the workers. Mount it at the same path as on rank 0, or set `WORKER_RT_DIR`, `WORKER_MODEL_DIR` and `WORKER_RECIPE_DIR` to the workers' paths. The workers run `scripts/flash_node.sh` and `scripts/serve_flash.sh` from that clone. With the defaults, export `~/nemochonk-flash` and clone this repo into `~/nemochonk-flash/recipe`.
3. **omni-rootfs.** Extract the image once on rank 0, for example (as root if `tar` complains about device files):

   ```bash
   docker pull vllm/vllm-omni:nightly-f6e0087788a977e906200deb77e2605f5a9ca5d1
   docker create --name omni-export vllm/vllm-omni:nightly-f6e0087788a977e906200deb77e2605f5a9ca5d1
   mkdir -p "$RT_DIR/omni-rootfs" && docker export omni-export | tar -x -C "$RT_DIR/omni-rootfs" && docker rm omni-export
   ```

4. **work/.** Build the fork and its venv with the Nano Spark recipe's `install.sh`, pointed at the Flash patch, then add the all-reduce module:

   ```bash
   git clone https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark.git ../nano-recipe
   NEMO_HOME="$RT_DIR/work" MODEL_DIR="$MODEL_DIR" CONTAINER=flash-build \
     PATCH="$PWD/patches/flash_00_all_combined.diff" ../nano-recipe/scripts/install.sh
   cp src/roce_1shot_all_reduce.py "$RT_DIR/work/src/vllm/distributed/device_communicators/"
   docker rm -f flash-build
   ```

5. **syslib/.** Build the verbs library in the NGC image:

   ```bash
   mkdir -p "$RT_DIR/syslib"
   docker run --rm -v "$PWD":/recipe:ro -v "$RT_DIR/syslib":/out nvcr.io/nvidia/pytorch:26.07-py3 \
     g++ -O3 -Wall -Wextra -Werror -std=c++17 -shared -fPIC /recipe/src/roce_1shot_verbs.cpp \
       -o /out/libroce_1shot_verbs.so -libverbs -lpthread
   ```

   Then copy the libraries that `cv2` (opencv-python, used for image input) needs and the NGC image lacks from `$RT_DIR/omni-rootfs/usr/lib/aarch64-linux-gnu/` into `$RT_DIR/syslib/`: libxcb, libGL and their X11 dependencies (10 files, 4.7 MB for us). To list what is still missing:

   ```bash
   docker run --rm -v "$RT_DIR/omni-rootfs/usr/local/lib/python3.12/dist-packages":/dp:ro -v "$RT_DIR/syslib":/opt/flash-syslib:ro \
     -e LD_LIBRARY_PATH=/opt/flash-syslib nvcr.io/nvidia/pytorch:26.07-py3 \
     bash -c 'find /dp/cv2 -name "*.so" -exec ldd {} \; | grep "not found" | sort -u'
   ```

6. **Container image** on all four nodes: `docker pull nvcr.io/nvidia/pytorch:26.07-py3`.
7. **Node list.** `cp scripts/nodes.conf.example scripts/nodes.conf` and edit it: one line per rank with its fabric IP and, for the workers, an ssh target. Or set `NODES="ip0 ip1 ip2 ip3"` (and `SSH_TARGETS="local w1 w2 w3"`) in the environment. Rank 0 needs passwordless ssh (BatchMode) to the workers.
8. **Permissions.** Every node needs passwordless `sudo tee /proc/sys/vm/drop_caches`: the scripts drop the page cache before the load and during boot.
9. **Fabric check.** The RoCE port's IP must be on `$NIC`, `$HCA` must be `ACTIVE`, and GID index `$GID` (default 3) must be its RoCE v2 IPv4 GID (`show_gids`).

`tools/run_cpucheck.sh probe` and `tools/run_cpucheck.sh check` run the CPU-only checks from `docs/NOTES.md` (imports, engine config, model build on the meta device, KV plan, weight-name mapping) in a 2 GiB container with no GPU. They are safe next to a running GPU job.

## 4. Run

```bash
./scripts/start_flash.sh                  # default: MXFP8 trunk + TP4 MXFP8 lm_head + 1-shot all-reduce, MTP 3, 1M context, port 8000
./scripts/status_flash.sh                 # container state and free memory on all four nodes, API up or not
python3 scripts/smoke_flash.py            # math, tool call (auto + forced), streaming, vision, one 400-token speed run
./scripts/stop_flash.sh                   # remove the container on all four nodes, drop page caches
MTP_TOKENS=4 ./scripts/start_flash.sh     # optional MTP 4
EAGER=1 MTP=0 ./scripts/start_flash.sh    # bring-up without CUDA graphs or MTP
```

Run them on rank 0. `start_flash.sh` refuses if something already listens on the port or a node is unreachable. Each node then refuses to start if a file is missing, its fabric IP is not on `$NIC`, `$HCA` is not active, or less than `MIN_AVAIL` (100) GiB is free after dropping the page cache. It starts the workers first (3, 2, 1), then the head, prints progress from the head log, and stops everything if a container dies or the API is not up after `WAIT_MIN` (45) minutes. The first boot on the stock code path was up after 571 s: about 2 minutes NCCL init, 126 s of weight loading, 102 s engine init, then graph capture. JIT caches stay in `$NODE_DIR`.

Settings (`scripts/common.sh`, all overridable from the environment):

| Setting | Default | Meaning |
|---|---|---|
| `RT_DIR`, `MODEL_DIR` | `~/nemochonk-flash/rt`, `~/nemochonk-flash/NemoChonk-Flash-422B-A24B-Preview` | runtime and weights on rank 0 |
| `WORKER_RT_DIR`, `WORKER_MODEL_DIR`, `WORKER_RECIPE_DIR` | same as rank 0 | the same directories as the workers see them |
| `NODE_DIR` | `~/.cache/nemochonk-flash` | per-node caches and logs (`logs/flash-r<rank>-latest.log`) |
| `NODES_CONF` / `NODES`, `SSH_TARGETS` | `scripts/nodes.conf` | node list (rank to fabric IP, ssh target) |
| `NIC`, `HCA`, `HCA2`, `GID` | `enp1s0f0np0`, `rocep1s0f0`, `roceP2p1s0f0`, `3` | RoCE netdev, RDMA device, second-rail device, GID index |
| `ADDR_RANGE` | unset | optional `NCCL_IB_ADDR_RANGE` (your fabric subnet; we set it) |
| `IMAGE`, `CONTAINER` | `nvcr.io/nvidia/pytorch:26.07-py3`, `nemochonk-flash` | container image and name |
| `PORT`, `MASTER_PORT` | `8000`, `29641` | API port on rank 0, torch distributed port |
| `BUSY_CONTAINERS` | unset | regex of other GPU containers that block a start |

Knobs (forwarded to every node):

| Knob | Default | What it does |
|---|---|---|
| `GMU` | `0.79` | `--gpu-memory-utilization` |
| `MAXLEN`, `MAXSEQS`, `MAXBATCHED` | `1048576`, `32`, `8192` | context, max sequences, max batched tokens |
| `MTP`, `MTP_TOKENS` | `1`, `3` | MTP speculative decoding and draft tokens |
| `CG_SIZES` | `1,2,3,4,5,6,8,10,12,15,16,20,24,25,30,32,40,48,64,80,96,128` | CUDA graph capture sizes; `0` = vLLM's default list |
| `EAGER` | `0` | `1` = `--enforce-eager` |
| `ONLINE_MXFP8` | `1` | sets `VLLM_ML5_ONLINE_MXFP8=1` (patch 02) |
| `MXFP8_LM_HEAD` | `1` | sets `VLLM_ML5_MXFP8_LM_HEAD=1` (patch 02) |
| `ROCE_1SHOT` | `1` | sets `VLLM_ROCE_1SHOT_ALLREDUCE=1` (patch 03) |
| `VLLM_DISABLED_KERNELS` | the three non-b12x MXFP8 kernels | set when either MXFP8 knob is on, so MXFP8 layers pick b12x |
| `RAILS` | `1` | `2` = NCCL also uses `$HCA2` (set up the second port first); the 1-shot all-reduce stays on `$HCA` |
| `FLUSH`, `FLUSH_GIB`, `FLUSH_SECS` | `1`, `16`, `1800` | boot-time page cache flusher (below) |
| `CUDA_COMPAT` | `0` | `1` = NGC's CUDA 13.3 forward-compatibility libcuda, for "driver version insufficient" |
| `MIN_AVAIL` | `100` | GiB that must be free on each node before start |
| `SERVED_NAMES`, `VLLM_EXTRA` | `nemochonk-flash`, empty | model id; extra `vllm serve` arguments |
| `NCCL_DEBUG`, `NCCL_EXTRA`, `FLASH_ENV_EXTRA` | `WARN`, empty, empty | NCCL log level; extra `K=V` pairs for the container |

`scripts/flash_cache_flusher.sh` runs on each node for the first 30 minutes of a boot and drops the page cache whenever it holds more than 16 GiB. On GB10 the page cache and the GPU share one memory pool. Reading 258 GB of weights over NFS fills the page cache, and that memory is then missing when vLLM sizes the KV cache and captures graphs. Turn it off with `FLUSH=0`.

### Using it

OpenAI-compatible at `http://<rank 0>:8000/v1`, model id `nemochonk-flash`. Through the Mistral tokenizer path, `reasoning_effort` accepts `low`, `high` and `max`; `chat_template_kwargs` is rejected.

```bash
curl http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "nemochonk-flash",
  "messages": [{"role": "user", "content": "How many primes are there below 100?"}],
  "reasoning_effort": "low", "temperature": 1.0, "top_p": 1.0, "min_p": 0.005}'
```

## 5. The patches

All against Mistral's fork at `16916ca8d880553d3fa46e40715654c1b6d2f2c3`. Apply `patches/flash_00_all_combined.diff` (+227 -7 in 8 files); it is the other four combined. Each part also applies alone to a clean checkout, but `sm121_dispatch.diff` and `flash_02` share one hunk, so do not stack the parts.

| Patch | Env switch | What it does |
|---|---|---|
| `sm121_dispatch.diff` | none | GB10 takes the Hopper MoE route (packed MXFP4 experts on Humming's SM12x kernels; the fork's Blackwell W4A8 path needs tcgen05, which GB10 lacks). Sparse MQA accepts capability 12. |
| `flash_01_prompt_logprob_peak.diff` | none | `CHUNK_SIZE` 1024 to 128 in `prompt_logprob.py`. The warmup peak drops from 2.34 to 1.54 GiB and torch's reservation growth from 4.07 to 2.07 GiB, which vLLM then gives to the KV cache. |
| `flash_02_online_mxfp8_trunk_and_tp4_lm_head.diff` | `VLLM_ML5_ONLINE_MXFP8=1`, `VLLM_ML5_MXFP8_LM_HEAD=1` | Quantizes the BF16 trunk (dense, GDP, sparse-MQA, shared-expert, latent and MTP projections) to MXFP8 at load time, tensor by tensor as it streams in, with the checkpoint's own scale rule (E4M3 values, one E8M0 scale per 32). Vision, `.w_decay_beta`, `.conv1d`, the indexers, the router gate and the embeddings stay BF16/FP32. Adds an MXFP8 `lm_head` that works at TP > 1 (`ColumnParallelLinear`, one 65,536-row slice per rank); logits come out in BF16 and are upcast. Weights per rank: 63.95 to 60.92 GiB. |
| `flash_03_roce_1shot_all_reduce.diff` + `src/` | `VLLM_ROCE_1SHOT_ALLREDUCE=1` | Adds the `ROCE_1SHOT` all-reduce backend, tried before NCCL, for contiguous BF16 tensors up to 512 KiB in a TP group of 4. Larger all-reduces (prefill) still go to NCCL. |

How the 1-shot all-reduce works (`src/roce_1shot_verbs.cpp`, `src/roce_1shot_all_reduce.py`):

- Each rank registers one pinned 8-slot staging buffer with `ibv_reg_mr` and maps it into CUDA with `cudaHostRegister` (zero copy). It opens one RC queue pair to each of the 3 peers.
- A one-CTA kernel (NVRTC, then `ptxas` for the GPU's own arch) copies the input into the send slot with write-through stores and publishes a sequence number with a system-scope release.
- A background C++ thread sees it, posts 3 `RDMA_WRITE_WITH_IMM` (inline up to 256 B) and publishes "ready" once all 3 peers' writes have landed.
- The kernel waits for "ready" with a system-scope acquire, reads the 3 peer slots with cache-volatile loads and sums the 4 ranks in FP32. A GPU-side sequence counter means CUDA graph replays need no host sync.
- Other variables: `VLLM_ROCE_1SHOT_DEV` (RDMA device, default `rocep1s0f0`; the scripts pass `$HCA`), `NCCL_IB_GID_INDEX` (GID, default 3), `VLLM_ROCE_1SHOT_LIB` (path to `libroce_1shot_verbs.so`; default `/opt/flash-syslib`, then next to the module).
- The container needs `--device /dev/infiniband`, `--cap-add IPC_LOCK` and an unlimited memlock limit; `flash_node.sh` sets them.

## 6. How the numbers were measured

- The serving numbers use the test harness from the Nano Spark repo (`eval/suite.sh` with `eval/bench_categories_mistral.py`, `eval/gsm8k.py` and `eval/checks.py`), pointed at this server. Raw summaries are in `eval/w2_mtp3_suite.log` and `eval/w2_mtp4_suite.log`; the smoke runs are `eval/w2_mtp3_smoke.txt` and `eval/w2_mtp4_smoke.txt`.
- **Decode tok/s** = (completion tokens - 1) / (last token time - first token time) per request, median over the prompts. Reasoning tokens count.
- **TTFT** = time to the first streamed token, reasoning or content.
- **4-user combined** = all completion tokens of a batch of 4 different prompts divided by that batch's wall time, median over the batches.
- **Functional checks** (17): chat (math, code, plain), 9 tool-calling cases, reasoning effort `none` (must return HTTP 400), `low`, `high`, `max`, and vision.
- **Smoke test** end-to-end tok/s includes prefill and reasoning (400 tokens, temp 0, `ignore_eos`).
- KV pool sizes, weights per rank and free memory come from the vLLM server logs and `free` on each node during the runs. Those logs are not in this repo; the values are recorded in `docs/NOTES.md`.
- `eval/roce_ar_bench.txt` (`tools/run_roce_bench.sh`) sweeps NCCL settings at the decode shapes. None was much better than the default: LL with Ring was 2 to 10% faster at 4 to 16 rows and LL with Tree 12% faster at 1 row, but both were far slower at larger sizes (3x and more), so NCCL keeps its defaults. `eval/roce_1shot_test.txt` (`tools/run_roce_1shot_test.sh`) is the 1-shot test. Both need the fabric and GPUs free.

## 7. Known limits

- **Exactly four nodes.** The scripts and the 1-shot all-reduce assume TP 4 across 4 machines with one GPU each.
- **The 1-shot all-reduce covers small messages only**: contiguous BF16, up to 512 KiB, element count a multiple of 8. Everything else uses NCCL. It runs on one RDMA port.
- **Memory headroom is tight.** GB10 shares 128 GB between the OS, the page cache and the GPU. With the patches, GMU 0.82 left the head with 6.15 GiB and the workers with about 7.4 GiB, so the default is 0.79. Use `GMU=0.78` if a node runs other things.
- **MTP acceptance was not recorded for the optimized runs.** The suite's log parser found no MTP lines in this multi-node layout. On the stock run the mean acceptance length was 2.85 to 3.04 with 3 draft tokens.
- **Reasoning cannot be switched off.** `reasoning_effort: "none"` returns HTTP 400 (one of the 17 checks). `low` is the cheapest.
- **The 600-token bench cap cuts long answers.** On the stock run the 3 narrative prompts spent all 600 tokens on reasoning.
- **Not tested yet:** long-context retrieval near 1M tokens, logit agreement (KL) against the stock path, more than 4 concurrent users, image-heavy prompts beyond the checks, and the second rail (`RAILS=2`).
- The model is a preview release.

## 8. Rollback

Rollback is the stock flags. Everything this repo adds is behind an env switch, except the two always-on patch parts (the sm_121 dispatch, which the model needs on GB10, and the warmup fix):

```bash
./scripts/stop_flash.sh
ONLINE_MXFP8=0 MXFP8_LM_HEAD=0 ROCE_1SHOT=0 CG_SIZES=0 ./scripts/start_flash.sh
```

This serves the BF16 trunk and `lm_head` on the stock kernels, with NCCL for every all-reduce and vLLM's default graph sizes. Keep the default GMU 0.79: the stock column above used 0.82 on a tree without the warmup fix, and with the fix 0.82 leaves too little free memory.

## 9. Files

```
patches/BASE_COMMIT                         fork commit the patches are made against
patches/flash_00_all_combined.diff          sm121 dispatch + 01 + 02 + 03 in one patch (apply this one)
patches/sm121_dispatch.diff                 part: GB10 Hopper MoE route + sparse MQA on sm_12x
patches/flash_01_prompt_logprob_peak.diff   part: warmup peak fix
patches/flash_02_online_mxfp8_trunk_and_tp4_lm_head.diff   part: MXFP8 trunk + TP4 MXFP8 lm_head
patches/flash_03_roce_1shot_all_reduce.diff part: ROCE_1SHOT backend in cuda_communicator.py
src/roce_1shot_all_reduce.py                the all-reduce module (copy into vllm/distributed/device_communicators/)
src/roce_1shot_verbs.cpp                    its libibverbs backend (build into $RT_DIR/syslib/libroce_1shot_verbs.so)
scripts/common.sh                           settings and helpers (sourced by the others)
scripts/nodes.conf.example                  node list template (rank, fabric IP, ssh target)
scripts/start_flash.sh, stop_flash.sh, status_flash.sh   run on rank 0
scripts/flash_node.sh                       per-node start/stop/status/log (called by the above)
scripts/serve_flash.sh                      the vllm serve command (inside the container)
scripts/flash_cache_flusher.sh              boot-time page cache flusher
scripts/smoke_flash.py                      5 functional checks + one speed run (standard library only)
tools/run_cpucheck.sh, flash_cpu_check.py, gb10_fake.py, env_probe.sh   CPU-only checks (fake GB10, no GPU)
tools/run_roce_bench.sh, bench_roce_ar.py   NCCL all-reduce sweep over RoCE
tools/run_roce_1shot_test.sh, test_roce_1shot_ar.py   1-shot all-reduce correctness and latency test
eval/                                       raw logs of the runs in the tables
docs/NOTES.md                               engineering notes: CPU checks, memory plan, first boot, each change and its numbers
```

Hostnames in the logs were replaced with `<host>`.

## Credits

- [Mistral AI](https://mistral.ai) for Mistral 5 Flash and the [NemoChonk vLLM fork](https://github.com/mistral/Mistral5-NemoChonk-Preview) (Apache-2.0); NVIDIA, Mistral's pretraining partner on this model.
- The [vLLM](https://github.com/vllm-project/vllm) project (Apache-2.0) and the vllm-omni nightly image.
- [FlashInfer](https://github.com/flashinfer-ai/flashinfer) (b12x MXFP8 GEMMs), Humming kernels (SM12x MXFP4 MoE), [flash-linear-attention](https://github.com/fla-org/flash-linear-attention) (GDP recurrence), [Triton](https://github.com/triton-lang/triton), NCCL and rdma-core (libibverbs).
- [GSM8K](https://github.com/openai/grade-school-math) (Cobbe et al., 2021) for test items used by the harness.

## License

Our patches, the all-reduce source, scripts and tools are Apache-2.0 (`LICENSE`), the same license as vLLM and Mistral's fork, since the patches modify that fork. See `NOTICE`. This repo contains no model weights; the weights are under the Mistral 5 Ecosystem Open-Weight License, reproduced in `MODEL_LICENSE.md`. The MXFP8 trunk and `lm_head` are built in GPU memory at load time from those weights and fall under the same license.
