"""Standalone 4-node RoCE TP4 AllReduce microbenchmark for DGX Spark (Flash shapes)."""
import os
import statistics
import time
import torch
import torch.distributed as dist

SHAPES = [(1, 5632), (4, 5632), (6, 5632), (16, 5632), (64, 5632)]


def main():
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(0)
    dist.init_process_group(
        backend="nccl",
        init_method=f"tcp://{os.environ['MASTER_ADDR']}:{os.environ['MASTER_PORT']}",
        rank=rank,
        world_size=world,
    )
    # Warm up communicator
    w = torch.ones((1, 5632), dtype=torch.bfloat16, device="cuda")
    for _ in range(10):
        dist.all_reduce(w)
    torch.cuda.synchronize()
    dist.barrier()

    tag = os.environ.get("BENCH_TAG", "default")
    iters = int(os.environ.get("BENCH_ITERS", "300"))
    for m, h in SHAPES:
        x = torch.randn((m, h), dtype=torch.bfloat16, device="cuda")
        # 1) Eager timing
        for _ in range(20):
            dist.all_reduce(x)
        torch.cuda.synchronize()
        dist.barrier()
        starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        for i in range(iters):
            starts[i].record()
            dist.all_reduce(x)
            ends[i].record()
        torch.cuda.synchronize()
        eager_us = sorted(s.elapsed_time(e) * 1000.0 for s, e in zip(starts, ends))
        eager_med = statistics.median(eager_us)

        # 2) CUDA-graphed timing (10 all-reduces per replay to amortize graph launch overhead)
        cg_med = None
        try:
            gx = torch.randn((m, h), dtype=torch.bfloat16, device="cuda")
            g = torch.cuda.CUDAGraph()
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                dist.all_reduce(gx)
            torch.cuda.current_stream().wait_stream(s)
            with torch.cuda.graph(g):
                for _ in range(10):
                    dist.all_reduce(gx)
            for _ in range(10):
                g.replay()
            torch.cuda.synchronize()
            dist.barrier()
            gs = [torch.cuda.Event(enable_timing=True) for _ in range(iters // 5)]
            ge = [torch.cuda.Event(enable_timing=True) for _ in range(iters // 5)]
            for i in range(iters // 5):
                gs[i].record()
                g.replay()
                ge[i].record()
            torch.cuda.synchronize()
            cg_us = sorted(a.elapsed_time(b) * 1000.0 / 10.0 for a, b in zip(gs, ge))
            cg_med = statistics.median(cg_us)
        except Exception as exc:
            if rank == 0:
                print(f"[{tag}] ({m}x{h}) CUDA graph capture failed: {exc}", flush=True)

        if rank == 0:
            kb = m * h * 2 / 1024.0
            cg_str = f"{cg_med:6.1f} us" if cg_med is not None else "   N/A   "
            print(
                f"[{tag:24s}] {m:2d}x{h} ({kb:6.1f} KiB) | eager med: {eager_med:6.1f} us (p10 {eager_us[len(eager_us)//10]:6.1f}, p90 {eager_us[9*len(eager_us)//10]:6.1f}) | cg/AR: {cg_str}",
                flush=True,
            )
        dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
