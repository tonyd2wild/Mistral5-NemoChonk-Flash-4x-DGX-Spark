"""Standalone 4-node correctness, CUDA graph wrap, and latency test for Roce1ShotAllReduce."""
import os
import statistics
import torch
import torch.distributed as dist

from vllm.distributed.device_communicators.roce_1shot_all_reduce import (
    Roce1ShotAllReduce,
)

SHAPES = [(1, 5632), (4, 5632), (6, 5632), (16, 5632), (32, 5632)]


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
    gloo_group = dist.new_group(backend="gloo")
    ar = Roce1ShotAllReduce(gloo_group, torch.device("cuda:0"))
    assert not ar.disabled, "Roce1ShotAllReduce failed to initialize"
    if rank == 0:
        print("Roce1ShotAllReduce initialized across 4 Sparks!", flush=True)

    # Warm up both backends
    w = torch.ones((1, 5632), dtype=torch.bfloat16, device="cuda")
    for _ in range(5):
        _ = ar.all_reduce(w)
        w2 = w.clone()
        dist.all_reduce(w2)
    torch.cuda.synchronize()
    dist.barrier()

    for m, h in SHAPES:
        # 1) Eager correctness across 50 random iterations
        max_err_eager = 0.0
        for step in range(50):
            torch.manual_seed(1000 + step * 7 + rank)
            x = torch.randn((m, h), dtype=torch.bfloat16, device="cuda") * 0.25
            got = ar.all_reduce(x)
            ref = x.clone()
            dist.all_reduce(ref)
            torch.cuda.synchronize()
            err = float((got.float() - ref.float()).abs().max().item())
            if err > max_err_eager:
                max_err_eager = err
            assert err <= 0.05, f"Eager mismatch shape=({m},{h}) step={step} err={err}"

        # 2) CUDA graph correctness across 200 replays (25 full 8-slot wraps)
        static_x = torch.zeros((m, h), dtype=torch.bfloat16, device="cuda")
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            static_y = ar.all_reduce(static_x)
        max_err_cg = 0.0
        for rep in range(200):
            torch.manual_seed(5000 + rep * 13 + rank)
            fresh = torch.randn((m, h), dtype=torch.bfloat16, device="cuda") * 0.25
            static_x.copy_(fresh)
            g.replay()
            if rep % 20 == 0 or rep == 199:
                ref = fresh.clone()
                dist.all_reduce(ref)
                torch.cuda.synchronize()
                err = float((static_y.float() - ref.float()).abs().max().item())
                if err > max_err_cg:
                    max_err_cg = err
                assert err <= 0.05, f"CG mismatch shape=({m},{h}) rep={rep} err={err}"

        # 3) Latency benchmark: 300 eager + 100x10 graphed replays (aligned with RoCE bench)
        iters = 300
        bx = torch.randn((m, h), dtype=torch.bfloat16, device="cuda") * 0.25
        for _ in range(20):
            _ = ar.all_reduce(bx)
        torch.cuda.synchronize()
        dist.barrier()
        es = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        ee = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        for i in range(iters):
            es[i].record()
            _ = ar.all_reduce(bx)
            ee[i].record()
        torch.cuda.synchronize()
        eager_us = statistics.median(s.elapsed_time(e) * 1000.0 for s, e in zip(es, ee))

        # Graph with 10x in-graph all-reduce + in-place buffer copy avoids alloc noise
        bg = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            _ = ar.all_reduce(bx)
        torch.cuda.current_stream().wait_stream(s)
        with torch.cuda.graph(bg):
            for _ in range(10):
                _ = ar.all_reduce(bx)
        for _ in range(10):
            bg.replay()
        torch.cuda.synchronize()
        dist.barrier()
        gs = [torch.cuda.Event(enable_timing=True) for _ in range(100)]
        ge = [torch.cuda.Event(enable_timing=True) for _ in range(100)]
        for i in range(100):
            gs[i].record()
            bg.replay()
            ge[i].record()
        torch.cuda.synchronize()
        cg_us = statistics.median(a.elapsed_time(b) * 1000.0 / 10.0 for a, b in zip(gs, ge))

        if rank == 0:
            kb = m * h * 2 / 1024.0
            print(
                f"[ROCE_1SHOT] {m:2d}x{h} ({kb:6.1f} KiB) | max_err eager={max_err_eager:.4f} cg={max_err_cg:.4f} | eager={eager_us:6.1f} us | cg/AR={cg_us:6.1f} us",
                flush=True,
            )
        dist.barrier()

    ar.close()
    dist.destroy_process_group(gloo_group)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
