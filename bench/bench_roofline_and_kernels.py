"""Reproducible A800 (SM80) Roofline Calibration & L2-Cold CUDA Graph Benchmark."""
import pathlib
import statistics
import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load

ROOT = pathlib.Path(__file__).resolve().parent.parent


def calibrate_a800_roofline(k: int = 8192, n_valid: int = 260) -> tuple[float, float]:
    # 1. Sustained HBM bandwidth via 256 MB device-to-device copy (512 MB RW)
    n_elems = 64 * 1024 * 1024  # 256 MB fp32
    src = torch.empty(n_elems, dtype=torch.float32, device="cuda")
    dst = torch.empty_like(src)
    for _ in range(5):
        dst.copy_(src)
    torch.cuda.synchronize()
    times = []
    for _ in range(25):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        dst.copy_(src)
        e.record()
        e.synchronize()
        times.append(s.elapsed_time(e))
    bw_gbs = (2 * n_elems * 4 / 1e9) / (statistics.median(times) / 1e3)

    # 2. L2-cold CUDA Graph floor for reading 1 weight matrix (~4.26 MB) across 14 buffers (> 40 MB L2)
    w_bytes = n_valid * k * 2
    bufs_a = [torch.empty(w_bytes // 4, dtype=torch.float32, device="cuda") for _ in range(14)]
    bufs_b = [torch.empty_like(a) for a in bufs_a]
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for a, b in zip(bufs_a, bufs_b):
            b.copy_(a)
    torch.cuda.synchronize()
    for _ in range(5):
        g.replay()
    torch.cuda.synchronize()
    ct = []
    for _ in range(31):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        g.replay()
        e.record()
        e.synchronize()
        ct.append(s.elapsed_time(e) * 1000.0 / 14.0)
    copy_us = statistics.median(ct)
    # 2x transfer takes 2 * w_bytes / bw_gbs; remaining fixed overhead is CUDA Graph launch/drain
    launch_floor_us = max(0.0, copy_us - (2 * w_bytes / 1e9) / bw_gbs * 1e6)
    read_floor_us = (w_bytes / 1e9) / bw_gbs * 1e6 + launch_floor_us
    print(
        f"ROOFLINE | GPU={torch.cuda.get_device_name(0)} | Sustained HBM={bw_gbs:.1f} GB/s | "
        f"4.26MB copy={copy_us:.2f} us | Launch floor~{launch_floor_us:.2f} us | "
        f"Hard read floor~{read_floor_us:.2f} us"
    )
    return bw_gbs, read_floor_us


def main() -> None:
    ext = load(
        name="qwen4_hc_sm80_ext",
        sources=[str(ROOT / "csrc/binding.cpp"), str(ROOT / "csrc/hc_down_sm80_kernels.cu")],
        extra_cuda_cflags=["-O3", "-arch=sm_80", "--use_fast_math"],
        verbose=False,
    )
    K, RANK, HC = 8192, 256, 4
    N_VALID = RANK + HC
    N_PAD = 272
    _, floor_us = calibrate_a800_roofline(K, N_VALID)

    # 14 distinct weight buffers (~62 MB > 40 MB A800 L2) to enforce true L2-cold reads inside CUDA Graph
    ws = [torch.randn(N_PAD, K, dtype=torch.bfloat16, device="cuda") * (K**-0.5) for _ in range(14)]
    partial = torch.empty((16 * 17 * 32 * 256,), dtype=torch.float32, device="cuda")
    counter = torch.zeros((16 * 17,), dtype=torch.int32, device="cuda")

    print("\n=== L2-Cold CUDA Graph Benchmark (K=8192, rank=256, hc=4, 14x buffers > 40MB L2) ===")
    for M in [1, 2, 4, 8, 16]:
        x = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
        out_l = torch.empty(M, RANK, dtype=torch.bfloat16, device="cuda")
        out_i = torch.empty(M, HC, dtype=torch.bfloat16, device="cuda")

        # Correctness vs PyTorch FP32->BF16->SiLU reference
        ext.hc_down_silu_sm80(x, ws[0], out_l, out_i, partial, counter, RANK, HC)
        ref = F.linear(x.float(), ws[0][:N_VALID].float()).bfloat16()
        ref_l = (ref[:, :RANK].float() / HC * torch.sigmoid(ref[:, :RANK].float() / HC)).bfloat16()
        ref_i = ref[:, RANK:]
        err = max((out_l - ref_l).abs().max().item(), (out_i - ref_i).abs().max().item())

        def time_14(fn):
            for _ in range(3):
                fn()
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                fn()
            torch.cuda.synchronize()
            ts = []
            for _ in range(31):
                s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                s.record()
                g.replay()
                e.record()
                e.synchronize()
                ts.append(s.elapsed_time(e) * 1000.0 / 14.0)
            return statistics.median(ts)

        def run_ref():
            for w in ws:
                d = F.linear(x, w)
                z = d[:, :RANK].float() / HC
                _ = (z * torch.sigmoid(z)).bfloat16()

        def run_fused():
            for w in ws:
                ext.hc_down_silu_sm80(x, w, out_l, out_i, partial, counter, RANK, HC)

        t_ref = time_14(run_ref)
        t_fused = time_14(run_fused)
        path = "ilp256_u4" if M <= 2 else "tc_wmma_sk32"
        pct = f" ({floor_us / t_fused * 100:.1f}% of roof)" if M == 1 else ""
        print(
            f"M={M:2d} | unfused={t_ref:5.2f} us | {path:12s}={t_fused:5.2f} us | "
            f"speedup={t_ref / t_fused:.2f}x | max_err={err:.4f}{pct}"
        )


if __name__ == "__main__":
    main()
