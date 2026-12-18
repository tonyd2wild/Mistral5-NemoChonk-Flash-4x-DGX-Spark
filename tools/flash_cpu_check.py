"""CPU-only dry run of the NemoChonk Flash TP4 launch on 4x GB10, as TP rank 0 (fake GB10, no GPU).
1) engine config (same knobs as start_flash.sh), 2) meta-device target + MTP drafter build with
quant methods / MoE backends / attention backends, 3) rank-0 weight bytes by category,
4) vLLM's own KV planner at several per-rank KV budgets, 5) checkpoint header stream through
load_weights (name/shape mapping, never-loaded params). Env: MODEL, FAKE_TP, KV_GIB, MAXLEN, SEQS."""
import collections, glob, json, os, re, struct, sys, time
t0 = time.time()
import gb10_fake  # noqa: F401  (must precede vllm imports below)
import torch
MODEL = os.environ.get("MODEL", "/model")
TP = int(os.environ.get("FAKE_TP", "4"))
MAXLEN = int(os.environ.get("MAXLEN", "1048576"))
SEQS = int(os.environ.get("SEQS", "16"))
STEPS = os.environ.get("STEPS", "config,model,kv,load").split(",")

from vllm.engine.arg_utils import EngineArgs
args = EngineArgs(
    model=MODEL, served_model_name=["nemochonk-flash"], tokenizer_mode="mistral", config_format="mistral",
    load_format="mistral", dtype=os.environ.get("DTYPE", "bfloat16"), tensor_parallel_size=TP,
    distributed_executor_backend="mp", nnodes=TP, node_rank=0, master_addr=os.environ.get("MASTER_ADDR", "127.0.0.1"), master_port=29641,
    max_model_len=MAXLEN, max_num_seqs=SEQS, max_num_batched_tokens=8192, gpu_memory_utilization=0.80,
    mm_encoder_attn_backend="TORCH_SDPA", disable_custom_all_reduce=True,
    speculative_config={"method": "mtp", "num_speculative_tokens": 3} if os.environ.get("MTP", "1") == "1" else None,
)
cfg = args.create_engine_config()
mc = cfg.model_config; tc = mc.hf_text_config
print("== CONFIG  (%.1fs)" % (time.time() - t0))
print("arch", mc.architectures, "dtype", mc.dtype, "max_model_len", mc.max_model_len)
print("quantization", mc.quantization, type(cfg.quant_config).__name__,
      "packed_experts", getattr(cfg.quant_config, "packed_routed_experts", None))
print("cache_dtype", cfg.cache_config.cache_dtype, "block_size", cfg.cache_config.block_size,
      "prefix caching", cfg.cache_config.enable_prefix_caching, "mamba_cache_mode", getattr(cfg.cache_config, "mamba_cache_mode", None))
print("parallel: tp", cfg.parallel_config.tensor_parallel_size, "nnodes", cfg.parallel_config.nnodes,
      "world", cfg.parallel_config.world_size, "custom_ar_disabled", cfg.parallel_config.disable_custom_all_reduce)
for k in ("hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "head_dim",
          "dsa_fp8_indexer", "dsa_fp8_kv_cache", "index_topk", "index_n_heads", "index_head_dim",
          "linear_num_key_heads", "linear_num_value_heads", "linear_num_householder", "linear_decay_lower_bound",
          "n_routed_experts", "num_experts_per_tok", "moe_intermediate_size", "moe_latent_size",
          "router_bias_space", "routed_scaling_factor", "num_residual_streams", "max_position_embeddings"):
    print(f"  text.{k} =", getattr(tc, k, "<unset>"))
print("compilation mode", cfg.compilation_config.mode, "cudagraph", cfg.compilation_config.cudagraph_mode,
      "fuse_allreduce_rms", cfg.compilation_config.pass_config.fuse_allreduce_rms)
qc = getattr(mc.hf_config, "quantization_config", None)
print("hf quantization_config", json.dumps(qc)[:300] if qc else None)
if cfg.speculative_config is not None:
    sc = cfg.speculative_config
    print("spec", sc.method, sc.num_speculative_tokens, type(sc.draft_model_config.hf_config).__name__)
from vllm.models.mistral.mistral_large5.nvidia.all_reduce_wide_residual import is_fused_allreduce_wide_residual_enabled
print("fused AR+wide-residual enabled at TP%d:" % TP, end=" ")
try:
    print(is_fused_allreduce_wide_residual_enabled(tc.hidden_size, tp_size=TP))
except Exception as e:
    print("ERR", e)
if "model" not in STEPS:
    sys.exit(0)

from vllm.distributed import parallel_state as ps
from vllm.config import set_current_vllm_config
_tp, _nn = cfg.parallel_config.tensor_parallel_size, cfg.parallel_config.nnodes
cfg.parallel_config.tensor_parallel_size = 1; cfg.parallel_config.nnodes = 1
with set_current_vllm_config(cfg):
    ps.init_distributed_environment(world_size=1, rank=0, local_rank=0,
        distributed_init_method="tcp://127.0.0.1:29571", backend="gloo")
    ps.initialize_model_parallel(1, 1)
cfg.parallel_config.tensor_parallel_size = _tp; cfg.parallel_config.nnodes = _nn
tpg = ps.get_tp_group(); tpg.world_size = TP; tpg.rank_in_group = 0
print("fake TP world", ps.get_tensor_model_parallel_world_size(), "rank", ps.get_tensor_model_parallel_rank())

from vllm.model_executor.model_loader.utils import get_model_architecture, initialize_model
from vllm.utils.torch_utils import set_default_torch_dtype
from torch.overrides import TorchFunctionMode
def _is_cuda(d):
    try: return isinstance(d, (str, torch.device)) and torch.device(d).type == "cuda"
    except Exception: return False
class CudaToMeta(TorchFunctionMode):
    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = dict(kwargs or {})
        if _is_cuda(kwargs.get("device")): kwargs["device"] = "meta"
        args = tuple("meta" if _is_cuda(a) else a for a in args)
        return func(*args, **kwargs)

from vllm.v1.worker.workspace import init_workspace_manager, current_workspace_manager
init_workspace_manager(torch.device("meta"))
model_cls, arch = get_model_architecture(mc)
print("== MODEL", model_cls.__name__, arch)
with set_current_vllm_config(cfg), set_default_torch_dtype(torch.bfloat16), torch.device("meta"), CudaToMeta():
    model = model_cls(vllm_config=cfg, prefix="")
print("target constructed %.1fs" % (time.time() - t0))
draft = None
if cfg.speculative_config is not None:
    spec = cfg.speculative_config
    dcfg = spec.apply_draft_overrides(cfg) if hasattr(spec, "apply_draft_overrides") else cfg
    with set_current_vllm_config(dcfg), set_default_torch_dtype(torch.bfloat16), torch.device("meta"), CudaToMeta():
        draft = initialize_model(vllm_config=dcfg, model_config=spec.draft_model_config)
    print("draft", type(draft).__name__)

def describe(m, tag):
    qm = collections.Counter(); ab = collections.Counter()
    for name, mod in m.named_modules():
        q = getattr(mod, "quant_method", None)
        if q is not None:
            extra = ""
            for attr in ("mxfp4_backend", "backend", "moe_backend", "experts_cls"):
                v = getattr(q, attr, None)
                if v is not None: extra += f" {attr}={getattr(v, '__name__', v)}"
            kern = getattr(q, "kernel", None)
            if kern is not None: extra += f" kernel={type(kern).__name__}"
            qm[(type(mod).__name__, type(q).__name__ + extra)] += 1
        if hasattr(mod, "get_attn_backend"):
            try: ab[(type(mod).__name__, mod.get_attn_backend().get_name())] += 1
            except Exception as e: ab[(type(mod).__name__, f"ERR {str(e)[:80]}")] += 1
    for (a, b), n in sorted(qm.items()): print(f"  [{tag}] {n:4d} x {a:34s} -> {b}")
    for (a, b), n in sorted(ab.items()): print(f"  [{tag}] attn {n:3d} x {a:28s} -> {b}")
    for name, mod in m.named_modules():
        if type(mod).__name__ == "ClampedReLU2RoutedExperts":
            mcfg = mod.moe_config
            print(f"  [{tag}] EXPERTS {name} backend={getattr(mcfg, 'moe_backend', None)}",
                  {pn: (tuple(pp.shape), str(pp.dtype)) for pn, pp in mod.named_parameters(recurse=False)})
            break
    flags = collections.Counter()
    for name, mod in m.named_modules():
        for attr in ("use_fused_allreduce_wide_residual", "_fused_ar", "fused_allreduce", "sp_residual", "prefills_in_cudnn", "ll_bf16_decay_beta", "cake_windows"):
            if hasattr(mod, attr): flags[(attr, str(getattr(mod, attr))[:40])] += 1
    for (a, v), n in sorted(flags.items()): print(f"  [{tag}] flag {a}={v} x{n}")
try:
    wm = current_workspace_manager()
    ws = [getattr(w, "numel", lambda: 0)() for w in getattr(wm, "_current_workspaces", []) if w is not None]
    print("workspace manager buffers (bytes):", ws or {k: str(v)[:120] for k, v in vars(wm).items()})
except Exception as e:
    print("workspace introspection failed", e)
describe(model, "target")
if draft is not None: describe(draft, "draft")

def cat(n):
    if ".experts." in n or n.endswith(("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale")): return "routed_experts"
    if n.startswith(("vision", "patch_merger", "vision_language_adapter", "pre_mm")) or ".vision" in n: return "vision"
    if "embed" in n or "lm_head" in n or n.endswith("output.weight"): return "embed+head"
    if "shared_expert" in n: return "shared_experts"
    if "routed_expert_down" in n or "routed_expert_up" in n or "latent" in n: return "latent_proj"
    if ".attention." in n or "attn" in n or "mixer" in n: return "attn/gdp"
    return "other_trunk"
def rank_bytes(m, tag):
    by = collections.Counter()
    for n, p in list(m.named_parameters()) + list(m.named_buffers()):
        by[cat(n)] += p.numel() * p.element_size()
    for k, v in sorted(by.items(), key=lambda x: -x[1]): print(f"  rank0 [{tag}] {k:15s} {v/2**30:8.3f} GiB")
    tot = sum(by.values()); print(f"  rank0 [{tag}] TOTAL           {tot/2**30:8.3f} GiB"); return tot
tb = rank_bytes(model, "target"); db = rank_bytes(draft, "draft") if draft is not None else 0
if draft is not None:
    shared = [n for n, p in draft.named_parameters() if "embed" in n or "lm_head" in n]
    print("  draft embed/lm_head params (shared with target at load):", shared[:4])

if "kv" in STEPS:
    print("== KV PLAN (vLLM planner, per rank)")
    try:
        from vllm.v1.worker.gpu.attn_utils import get_kv_cache_layer_configs
        from vllm.v1.core.kv_cache_planning import get_global_kv_cache_groups, plan_kv_cache
        from vllm.v1.core.kv_cache_utils import get_kv_cache_capacity
        with set_current_vllm_config(cfg):
            lc = get_kv_cache_layer_configs(cfg)
        kinds = collections.Counter()
        for name, c in lc.items():
            s = c.spec
            kinds[(type(s).__name__, getattr(s, "page_size_bytes", None), getattr(s, "block_size", None), str(getattr(s, "dtype", "")))] += 1
        print("KV layers", len(lc))
        for k, n in sorted(kinds.items(), key=str): print(f"  {n:3d} x {k}")
        from vllm.v1.core.kv_cache_planning import resolve_mamba_block_size
        from vllm.v1.attention.backends.utils import resolve_kv_cache_layout, get_supported_kv_cache_layouts
        from vllm.distributed.kv_transfer.kv_connector.utils import get_current_attn_backends
        with set_current_vllm_config(cfg):
            mbs = resolve_mamba_block_size(cfg, [lc] * TP)
            if mbs is not None:
                cfg.cache_config.mamba_block_size = mbs; lc = get_kv_cache_layer_configs(cfg)
            sup = [l.name for l in get_supported_kv_cache_layouts(get_current_attn_backends(cfg))]
            layout = resolve_kv_cache_layout(cfg, [sup] * TP, [c for layers in [lc] * TP for c in layers.values()])
        print("mamba_block_size", mbs, "cache_config.mamba_block_size", cfg.cache_config.mamba_block_size, "supported layouts", sup, "-> layout", getattr(layout, "name", layout))
        for gib in [float(x) for x in os.environ.get("KV_GIB", "16,20,24,28,30,32,34").split(",")]:
            layer_configs = [lc] * TP
            with set_current_vllm_config(cfg):
                groups = get_global_kv_cache_groups(cfg, layer_configs)
                try:
                    sched, workers = plan_kv_cache(cfg, layer_configs, [int(gib * 2**30)] * TP, groups)
                    if gib == float(os.environ.get("KV_GIB", "16").split(",")[0]):
                        for gi, g in enumerate(sched.kv_cache_groups):
                            print(f"   group {gi}: {type(g.kv_cache_spec).__name__} block {g.block_size} layers {len(g.layer_names)} page {getattr(g.kv_cache_spec, 'page_size_bytes', '?')}")
                        print("   tensors", len(sched.kv_cache_tensors), "sizes GiB", sorted(set(round(t.size / 2**30, 3) for t in sched.kv_cache_tensors))[:6])
                except Exception as e:
                    print(f"KV {gib} GiB/rank: plan failed: {str(e)[:300]}"); continue
                tokens, conc = get_kv_cache_capacity(cfg, sched)
            bs = sorted(set(g.block_size for g in sched.kv_cache_groups))
            print(f"KV {gib:5.1f} GiB/rank: blocks {sched.num_blocks}, block sizes {bs}, groups {len(sched.kv_cache_groups)}, "
                  f"capacity {tokens:,} tokens, concurrency at {mc.max_model_len:,}: {conc:.2f}x")
    except Exception as e:
        import traceback; traceback.print_exc(); print("KV PLAN FAILED", e)

if "load" in STEPS:
    print("== LOAD DRY RUN (headers only)")
    DT = {"BF16": torch.bfloat16, "F32": torch.float32, "U8": torch.uint8, "F16": torch.float16,
          "F8_E4M3": torch.float8_e4m3fn, "I32": torch.int32, "I64": torch.int64}
    def weights(filter_fn):
        for f in sorted(glob.glob(os.path.join(MODEL, "consolidated-*.safetensors"))):
            with open(f, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]; h = json.loads(fh.read(n))
            for k, v in h.items():
                if k == "__metadata__" or not filter_fn(k): continue
                dt = DT[v["dtype"]]; nb = v["data_offsets"][1] - v["data_offsets"][0]
                dev = "cpu" if (nb <= (4 << 20) or dt == torch.float32) else "meta"
                yield k, torch.zeros(v["shape"], dtype=dt, device=dev)
    from vllm.model_executor.model_loader.weight_utils import default_weight_loader
    def dry(m, tag, filter_fn):
        params = dict(m.named_parameters()); hits = collections.Counter()
        def _wrap(name, orig):
            def loader(*a, **k):
                hits[name] += 1; return orig(*a, **k)
            return loader
        for n, p in params.items():
            p.weight_loader = _wrap(n, getattr(p, "weight_loader", default_weight_loader))
        seen = collections.Counter()
        def counted():
            for k, t in weights(filter_fn):
                seen["n"] += 1; seen["b"] += t.numel() * t.element_size(); yield k, t
        try:
            with set_current_vllm_config(cfg), set_default_torch_dtype(torch.bfloat16), CudaToMeta():
                m.load_weights(counted())
        except Exception as e:
            import traceback; traceback.print_exc(); print(f"[{tag}] LOAD_WEIGHTS RAISED: {e}")
        missing = sorted(n for n in params if hits[n] == 0)
        print(f"[{tag}] streamed {seen['n']} tensors {seen['b']/1e9:.1f} GB; params {len(params)}, loaded {len(params)-len(missing)}, never loaded {len(missing)}")
        for n in missing[:50]: print(f"  [{tag}] NEVER LOADED", n, tuple(params[n].shape), params[n].dtype)
    dry(model, "target", lambda k: True)
    if draft is not None:
        dry(draft, "draft", lambda k: True)
print("DONE %.1fs" % (time.time() - t0))
