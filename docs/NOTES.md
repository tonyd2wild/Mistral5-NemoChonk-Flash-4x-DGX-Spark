# Engineering notes: Mistral 5 Flash, TP4 on four DGX Sparks

These are the working notes behind the README: what we checked before the first GPU run, what the first boot looked like, what we changed and what each change measured. Times are December 2026, UTC. "Head" is rank 0 (API server), "workers" are ranks 1 to 3.

## 1. Layout

- **Weights.** One copy on the head: 258.3 GB, 13 safetensors shards plus `params.json` and `tekken.json` (19 files). All sha256 sums matched the Hugging Face LFS hashes. The head exports the directory read-only over NFS and the workers mount it.
- **Runtime.** The rootfs of the vllm-omni nightly image that the Nano Spark recipe runs in, extracted once (33 GB) into the shared runtime directory. We use only its Python dist-packages (torch 2.14.0+cu132, flashinfer 0.7.6.post1 with the sm121a JIT cache, humming 0.1.20, triton 3.8.0, NCCL 2.30.7), its CUDA 13.0 and its cuDNN.
- **Engine.** Mistral's fork at `16916ca`, installed editable on the precompiled kernels with a venv, as in the Nano Spark recipe, plus the patches in `patches/`.
- **Container.** `nvcr.io/nvidia/pytorch:26.07-py3` on every node, with the omni libraries, the engine tree and the weights bind-mounted read-only. It runs under `env -i` with a clean environment that copies the omni image's variables. Each node writes its JIT caches and logs to its own local disk. Nothing is installed on the workers.
- `env -i` also drops `NCCL_NET_PLUGIN=spcx`, which the NGC image sets.

## 2. Ranks and fabric

- Rank 0 serves the API. Ranks 1 to 3 run `--headless`. Launch order is worker-first: 3, 2, 1, then the head 20 s later. Master port 29641.
- One rail: the first ConnectX-7 port of each node (200 GbE, RoCE v2), all four on one subnet.
- NCCL environment that worked:

  ```
  NCCL_NET=IB NCCL_IB_DISABLE=0 NCCL_IB_HCA=rocep1s0f0 NCCL_IB_GID_INDEX=3
  NCCL_IB_ROCE_VERSION_NUM=2 NCCL_IB_ADDR_FAMILY=AF_INET NCCL_IB_ADDR_RANGE=<fabric subnet>
  NCCL_SOCKET_IFNAME=enp1s0f0np0 GLOO_SOCKET_IFNAME=enp1s0f0np0 TP_SOCKET_IFNAME=enp1s0f0np0
  NCCL_NVLS_ENABLE=0 NCCL_CROSS_NIC=0 NCCL_IB_MERGE_NICS=0 NCCL_CUMEM_ENABLE=0 NCCL_IGNORE_CPU_AFFINITY=1
  TORCH_NCCL_ASYNC_ERROR_HANDLING=1
  ```

- vLLM side: `--disable-custom-all-reduce`, `VLLM_MISTRAL_FUSED_AR_WIDE_RESIDUAL=0`, `VLLM_ALLREDUCE_USE_SYMM_MEM=0`. There is no NVLink or multicast between Sparks, so every fused or IPC all-reduce path stays off.

## 3. Serve command

Same argv on every rank. Ranks 1 to 3 add `--headless`.

```
vllm serve /model --served-model-name nemochonk-flash --host 0.0.0.0 --port 8000
  --tokenizer-mode mistral --config-format mistral --load-format mistral --dtype bfloat16
  --reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice
  --mm-encoder-attn-backend TORCH_SDPA
  --tensor-parallel-size 4 --distributed-executor-backend mp
  --nnodes 4 --node-rank R --master-addr <head fabric IP> --master-port 29641
  --disable-custom-all-reduce --max-model-len 1048576 --max-num-seqs 32 --max-num-batched-tokens 8192
  --gpu-memory-utilization 0.79
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}'
  --compilation-config '{"cudagraph_capture_sizes": [1,2,3,4,5,6,8,10,12,15,16,20,24,25,30,32,40,48,64,80,96,128]}'
```

vLLM's own argument parser accepted the head and worker argv and resolved the engine config before the first GPU run.

## 4. CPU-only checks before the first GPU run

`tools/run_cpucheck.sh` runs `tools/flash_cpu_check.py` in a container with 2 GiB, 2 CPUs, no GPU and no network. `tools/gb10_fake.py` makes vLLM believe it runs on one GB10 (capability 12.1). The model is built on the meta device as TP rank 0 of 4. Findings:

- **The Flash quant path is covered by the sm_121 dispatch patch.**
  - The config auto-selects `mistral_bf16_mxfp4_mxfp8_routed_experts` (packed MXFP4 experts).
  - 36/36 MoE layers resolve to `Mxfp4MoEMethod` on Humming (`HummingIndexedExperts`).
  - All trunk linears are `UnquantizedLinearMethod` (BF16), as the checkpoint intends.
  - 12 MQA layers use `MISTRAL_SPARSE_MQA` (Triton kernels on SM12x, 8 heads per rank).
  - 40 GDP layers use `GDN_ATTN` (FLA path; Cake off; cuDNN prefill off).
  - 12 indexers use `DEEPSEEK_V32_INDEXER`.
  - The MTP drafter mirrors this.
- **`--dtype bfloat16` is required.** Without it the dtype is inferred as float32 from the F32 router biases.
- **TP > 1 hazard: the fused all-reduce + wide-residual path.** It is on by default on capability >= 10 when the variable is unset. It needs a symmetric-memory workspace that four separate Sparks cannot share. `VLLM_MISTRAL_FUSED_AR_WIDE_RESIDUAL=0` turns it off; the config check confirmed "enabled at TP4: False". No patch needed.
- Off on SM12x anyway: SP residual (SM100 only), all-reduce + RMS fusion, LL-bf16 decay, cuDNN GDP, the routed-MoE side stream (not used with Humming).
- The GDP decay lower bound (-20, new in Flash compared to Nano) takes the plain torch `clamp_min` path in `compute_log_decay` on GB10. No new kernel.
- **Weight mapping.** We streamed all 77,432 checkpoint headers through `load_weights`.
  - Everything maps.
  - The only parameters never loaded are the per-layer attention k/v/q/prob scalar scales. They are not in the checkpoint, so they keep their 1.0 defaults; `fp8_ds_mla` carries its own per-token scales.
  - `pre_mm_projector_norm` showed up as never loaded, but it loads through `default_weight_loader` and is in the checkpoint.
  - The drafter's embedding and `lm_head` are shared with the target.
- **At that point the MXFP8 switches did nothing for Flash.** `VLLM_ML5_ONLINE_MXFP8` only touched layers that already had MXFP8 methods, and Flash has none: its trunk is BF16. `VLLM_ML5_MXFP8_LM_HEAD` was TP=1 only and ignored for this quant config. `flash_02` fixes both (section 7).

## 5. Memory plan per Spark

GB10 reports about 119.7 GiB to CUDA. The plan below used GMU 0.80 (95.8 GiB for vLLM).

- Rank weights from the meta build: 61.8 GiB.
  - Target 60.13 GiB: routed experts 50.20, GDP + MQA 4.30, embedding + head 1.38, shared experts 1.35, latent projections 1.16, vision 0.88, other 0.86.
  - MTP layer (not shared): 1.63 GiB.
- Sparse-MQA prefill workspace: 2.0 GiB. It scales with `--max-model-len`; `MAXLEN=262144` shrinks it to 0.5 GiB.
- Activations, graphs and NCCL buffers: about 3 to 4 GiB (estimate).
- That leaves about 28 to 30 GiB per rank for KV. vLLM's own planner at TP4 (13 MQA KV layers including MTP, 40 GDP state layers, 13 indexer layers, block 64):

  | KV per rank | Tokens | Full 1M requests at once |
  |---|---|---|
  | 20 GiB | 2.47M | 2.36x |
  | 24 GiB | 2.97M | 2.83x |
  | 28 GiB | 3.46M | 3.30x |
  | 30 GiB | 3.71M | 3.54x |
  | 32 GiB | 3.96M | 3.77x |

- The KV cache stays small for a 1M context because only the sparse-MQA layers and their indexers keep a per-token cache. The GDP layers keep a fixed-size state per request.
- The host keeps about 24 GiB per node for the OS, the vLLM processes and the page cache. During boot, `scripts/flash_cache_flusher.sh` drops the page cache whenever it grows past 16 GiB, for 30 minutes. On GB10 the page cache and the GPU share one memory pool, and the NFS weight reads would otherwise fill it right before vLLM sizes the KV cache.

## 6. First boot (stock code path)

Stock code path = BF16 trunk, BF16 `lm_head`, NCCL all-reduce: the fork with the sm_121 dispatch fix but none of the other changes in this repo.

- Boot 1 died after about a minute. `cv2` (opencv-python, used by `mistral_common` for images) needs libxcb and libGL, which the NGC image lacks. Fix: 10 libraries (4.7 MB) copied from the omni rootfs into `syslib/`, mounted at `/opt/flash-syslib`.
- Boot 2 (GMU 0.82, `--max-num-seqs 32`, MTP 3) was up 571 s after launch, with no fallback switches.
  - NCCL init: about 2 minutes.
  - Weights 90 s plus MTP 36 s: 63.95 GiB per rank. The workers finished their NFS load about 1.5 minutes after the head.
  - Engine init: 102 s. CUDA graphs: 16 s, 3.99 GiB.
- KV: the cache committed 5,855 blocks (23.96 GiB) = **2,968,768 tokens, 2.83x at 1M**. The attention block size is forced to 512 to match the GDP page.
- Free memory after the full KV commit: head 8.5 to 9.0 GiB (8.4 GiB lowest during the suite), workers 9.6 to 10.3 GiB (9.4 GiB lowest).
- Smoke test 5/5. End-to-end single stream 24.8 tok/s (400 tokens, temp 0).
- Suite (the Nano Spark repo's harness, 24 prompts, 600-token cap, effort `low`):

  | Run | Auto score | TTFT median | Decode | MTP accepted (mean length) |
  |---|---|---|---|---|
  | 1 user, temp 0 | 0.833 | 0.57 s | 36.8 tok/s | 0.643 (2.93) |
  | 4 users, temp 0 | 0.875 | 1.49 s | 27.2 tok/s per user, 48.2 tok/s combined | 0.617 (2.85) |
  | 1 user, temp 0.3 | 0.880 | 0.57 s | 36.2 tok/s | 0.629 (2.89) |
  | GSM8K-50 (effort low) | 49/50, 53 s | | | 0.681 (3.04) |

  - Functional checks: 17/17.
  - The 3 narrative prompts scored 0/3: all 600 tokens went to reasoning. The Nano runs hit the same cap.

## 7. Optimization pass

### Changes

1. **Warmup peak (`flash_01_prompt_logprob_peak.diff`).** `CHUNK_SIZE` 1024 to 128 in `vllm/v1/worker/gpu/sample/prompt_logprob.py`. The warmup transient allocation peak fell from 2.34 to 1.54 GiB and the torch reservation growth from 4.07 to 2.07 GiB. vLLM sizes the KV cache after that warmup, so the freed memory goes to KV.
2. **Online MXFP8 trunk and TP4 MXFP8 `lm_head` (`flash_02_online_mxfp8_trunk_and_tp4_lm_head.diff`).**
   - `MistralBf16Mxfp4Mxfp8RoutedExpertsConfig` (`mxfp4_routed_experts.py`) hands eligible `LinearBase` layers to `ModelOptMxFp8LinearMethod` when `VLLM_ML5_ONLINE_MXFP8=1`. Excluded: `vision_encoder`, `patch_merger`, `vision_language_adapter`, `.w_decay_beta`, `.conv1d`, `.indexer.`, router `.gate`, `embed_tokens`, `lm_head`. With `VLLM_DISABLED_KERNELS=FlashInferCutedslMxfp8LinearKernel,FlashInferCutlassMxfp8LinearKernel,MarlinMxfp8LinearKernel` these run on `B12xMxfp8LinearKernel`.
   - `prepare_ml5_weights` (`model.py`) quantizes each BF16 tensor as it streams in (`stream_online_mxfp8`) instead of buffering about 30 GiB of BF16 weights in `pending_bf16`. Block scales follow the checkpoint's own rule: one E8M0 scale per 1x32 block, 2^ceil(log2(amax / 448)). `online_mxfp8_block_scale` only moves a CPU tensor to the GPU once CUDA is initialized.
   - `_maybe_add_mxfp8_lm_head` (`model.py`) supports TP > 1 with `ColumnParallelLinear(gather_output=False)`: each rank holds a (65536, 5632) MXFP8 slice of the 262,144 x 5632 head. It now also accepts the Flash quant config.
   - Loaded weights per rank: 63.95 to 60.92 GiB.
3. **1-shot RoCE all-reduce (`src/roce_1shot_verbs.cpp`, `src/roce_1shot_all_reduce.py`, `flash_03_roce_1shot_all_reduce.diff`).**
   - A C++ libibverbs library with 3 RC queue pairs per rank on the RoCE port (GID 3), an 8-slot lock-free ring, `IBV_WR_RDMA_WRITE_WITH_IMM` writes (inline up to 256 B) and a background poller thread.
   - The staging buffer is registered with `ibv_reg_mr` and mapped into CUDA with `cudaHostRegister` (zero copy). A one-CTA BF16 kernel, compiled with NVRTC and then `ptxas` for sm_121, copies the input out with write-through stores (`st.global.wt.v4.u32`), signals with a system-scope release, waits with a system-scope acquire, reads the three peers with cache-volatile loads (`ld.global.cv.v4.u32`) and sums the four ranks in FP32. A GPU-side sequence counter (`dev_seq`) means CUDA graph replays need no host sync.
   - Wired into `cuda_communicator.py` as backend `ROCE_1SHOT`, tried before `PYNCCL`, opt-in with `VLLM_ROCE_1SHOT_ALLREDUCE=1`. It takes contiguous BF16 tensors up to 512 KiB in a TP group of 4; everything else goes to NCCL.
4. **CUDA graph sizes (`CG_SIZES`).** `1,2,3,4,5,6,8,10,12,15,16,20,24,25,30,32,40,48,64,80,96,128` cut graph capture to 7 s and 0.85 GiB at MTP 3 (from 16 s and 3.99 GiB).

### Microbenchmarks

1. **NCCL all-reduce over one RoCE rail (`eval/roce_ar_bench.txt`, `tools/run_roce_bench.sh`).** Default settings: `1x5632` 47.0 us eager / **120.3 us** per all-reduce inside a CUDA graph; `4x5632` 56.4 / **153.7**; `6x5632` 57.5 / **159.3**; `16x5632` 88.0 / **196.2**; `64x5632` 572.7 / **720.7**. LL with Ring was 2 to 10% faster at 4 to 16 rows (150.8, 145.8 and 177.4 us) but took 2,160.5 us at 64x5632, about 3x slower at prefill sizes. LL with Tree was slower from 4 rows up. LL128 with Tree, and LL with Tree on 1 or 2 channels, were slower at 1 to 16 rows (decode sizes) and faster only at 64 rows. We kept the defaults as the fallback.
2. **1-shot all-reduce (`eval/roce_1shot_test.txt`, `tools/run_roce_1shot_test.sh`).** 50 eager calls and 200 CUDA graph replays per shape (25 full passes of the 8-slot ring). Max abs difference from NCCL 0.0156 for every shape, one BF16 step at these magnitudes.

   | Shape (BF16) | Payload | Eager | In a CUDA graph | vs NCCL in a graph |
   |---|---|---|---|---|
   | 1x5632 | 11 KiB | 16.5 us | 13.2 us | 9.11x |
   | 4x5632 | 44 KiB | 29.9 us | 27.3 us | 5.63x |
   | 6x5632 | 66 KiB | 38.1 us | 36.1 us | 4.41x |
   | 16x5632 | 176 KiB | 77.1 us | 75.2 us | 2.61x |
   | 32x5632 | 352 KiB | 136.4 us | 133.5 us | not measured for NCCL |

   The NGC entrypoint banner in both logs reports CUDA forward-compatibility mode as enabled. Each `TIMED OUT OR FAILED (exit 124)` line in `roce_ar_bench.txt` comes after all five shapes had printed: the 35 s `timeout` fired during teardown.

### Windows

- **Window 1, GMU 0.82 with all changes.** With the warmup peak gone and 3.03 GiB less weight per rank, the extensible KV cache filled to 3,764,326 tokens (3.59x at 1M). That left the head with 6.15 GiB and the workers with 7.38 to 7.45 GiB `MemAvailable`, below the floors we keep (7.5 GiB head, 9.0 GiB workers). We aborted the evals, stopped the server and lowered the default to GMU 0.79.
- **Window 2, GMU 0.79, `ONLINE_MXFP8=1 MXFP8_LM_HEAD=1 ROCE_1SHOT=1`, trimmed `CG_SIZES`.** Logs: `eval/w2_mtp3_*`, `eval/w2_mtp4_*`.

| Config | 1 user, temp 0 | 4 users: per user / combined | 1 user, temp 0.3 | Smoke (end-to-end) | GSM8K-50 | Checks | KV tokens at 1M | Lowest free memory, head / workers |
|---|---|---|---|---|---|---|---|---|
| Stock code path (GMU 0.82) | 36.8 tok/s (TTFT 0.57 s) | 27.2 / 48.2 tok/s | 36.2 tok/s | 5/5 (24.8 tok/s) | 49/50 (53 s) | 17/17 | 2,968,768 (2.83x) | 8.4 / 9.4 GiB |
| **Default, `MTP_TOKENS=3`** | **55.3 tok/s (TTFT 0.49 s)** | **38.6 / 71.5 tok/s** | **57.3 tok/s** | **5/5 (42.0 tok/s)** | **49/50 (44 s)** | **17/17** | **3,392,153 (3.24x)** | **9.13 / 10.66 GiB** |
| `MTP_TOKENS=4` | 57.7 tok/s (TTFT 0.50 s) | 38.7 / 69.8 tok/s | 59.5 tok/s | 4/5 (40.7 tok/s; forced tool call missed) | 49/50 (43 s) | 17/17 | 3,384,592 (3.23x) | 9.41 / 10.91 GiB |

- The script defaults are the window 2 default row: `GMU=0.79 ONLINE_MXFP8=1 MXFP8_LM_HEAD=1 ROCE_1SHOT=1 MTP_TOKENS=3` and the trimmed `CG_SIZES`.
- The suite found no MTP acceptance lines for window 2 ("no MTP metrics" in the logs), so acceptance numbers exist for the stock run only.
- GSM8K-50 misses the same item in every run (item 12: answers 12, expected 13).

## 8. Fallback switches

Set in the environment before `scripts/start_flash.sh`:

- `EAGER=1` if CUDA graph capture fails.
- `MTP=0` if the drafter misbehaves.
- `CUDA_COMPAT=1` on "driver version insufficient". It puts NGC's CUDA 13.3 forward-compatibility libcuda first. The default is the driver's own libcuda.
- `GMU=0.78` and `FLUSH_GIB=8` on a KV out-of-memory error.
- `NCCL_DEBUG=INFO` for NCCL bring-up.
- `MAXLEN=262144` shrinks the 2 GiB sparse-MQA prefill workspace to 0.5 GiB.

## 9. Drivers

Our nodes ran r580 drivers 580.142 and 580.159. The Nano Spark recipe was tested on 580.178. All results here used the default `CUDA_COMPAT=0`.

## 10. Speed model

Before the first boot we estimated about 27 decode steps per second per stream from bandwidth alone: about 10 GB read per step per rank, mostly the BF16 trunk, times the MTP tokens per step, minus 100+ TP all-reduces per step over RoCE. The changes in section 7 go after both terms: MXFP8 roughly halves the trunk and `lm_head` bytes, and the 1-shot all-reduce cuts the cost of each small all-reduce.
