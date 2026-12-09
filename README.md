# Qwen4-35B-A3B SM80 (A800) CUDA Kernel Optimization & Roofline Analysis

Hardware-calibrated CUDA C++ / PTX / WMMA optimization and roofline engineering for **Qwen4-35B-A3B-FP8** decode on **NVIDIA A800 80GB PCIe (SM80)**, alongside upstream **vLLM** CuTe-DSL PRs.

## 1. Upstream vLLM Contributions & Engineering Trade-Off

| Track | Artifact | Key Result on A800 (SM80) | Why This Track? |
|---|---|---|---|
| **Upstream PR #1 (Merged)** | [`vllm-project/vllm#72822`](https://github.com/vllm-project/vllm/pull/72822) | `c=1: +3.93%` (`125.57 → 130.50 tok/s`), `c=1..16: +1.76%..+3.93%` | Reuses existing CuTe-DSL `hc_up_gate_mix_small_m` for SM8x `M < 32` with zero CMake overhead |
| **Upstream PR #2 (Open)** | [`vllm-project/vllm#73057`](https://github.com/vllm-project/vllm/pull/73057) | `c=1: +5.70%` (`131.29 → 138.78 tok/s`), `c=2: +6.85%`, `c=16: +0.15%` | Unlocks global CuTe-DSL `CuteSkinnyGemm` on SM80 (`elect_one()` guard) + 11-layer A800 plans |
| **This Repo (Standalone CUDA C++)** | `csrc/hc_down_sm80_kernels.cu` | **`5.10 µs` vs `5.05 µs` physical floor (99% roof)**; `0.0000` 0-ULP error; **`+9.59%`** full ablation | Hand-written CUDA C++/PTX/WMMA beat CuTe-DSL (`5.40 µs`) by `0.3 µs`, kept standalone to avoid CMake bloat in vLLM `csrc/` |

> **Cumulative upstream speedup on A800 (`Qwen4-35B-A3B-FP8`, `c=1`)**: `125.57 → 138.78 tok/s` (**`+10.5%`**) from two clean, zero-CMake-cost PRs.

---

## 2. Profiling Motivation & Physical Roofline Calibration

1. **Bottleneck Discovery (`torch.profiler`, CUDA Graph ON, `c=1`)**:
   - Unfused `HyperConnection` ops (80 calls/token) consumed **15.8% (`52.1 ms`)** of GPU time on SM80 — exceeding all 40 layers of 256-expert FP8 `MarlinExperts` MoE (`14.57%`).
2. **A800 Physical Ceiling Calibration** (ECC ON, 40 MB L2):
   - Sustained HBM copy bandwidth (256 MB D2D): **`1577.2 GB/s`**.
   - 14-buffer L2-cold CUDA Graph copy (`4.26 MB` × 2 RW = `8.52 MB`): **`7.75 µs`** → fixed CUDA Graph launch/drain floor **`~2.35 µs`**.
   - **Hard physical floor** to stream one `4.26 MB` (`260 × 8192` BF16) weight matrix from HBM:
     $$\frac{4.26\text{ MB}}{1577.2\text{ GB/s}} + 2.35\ \mu\text{s} \approx \mathbf{5.05\ \mu\text{s}}$$

---

## 3. Kernel Evolution (`fused_hc_down_silu`, `K=8192, rank=256, hc=4`, L2-Cold CUDA Graph)

### Track A: Memory-Bound Small-M (`M = 1, 2`)

| Version | Strategy | `M=1` Latency | Speedup vs Unfused | Effective BW | Max Error | Root Cause / Insight |
|---|---|---:|---:|---:|---:|---|
| Unfused Baseline | cuBLAS `gemv` + `hc_silu` | `9.30 µs` | `1.00×` | — | `0.0000` | 2 launches + intermediate `[M, 272]` HBM traffic |
| `v1` (65 CTA, 1W/row) | 4 rows/CTA | `15.08 µs` | `0.62×` | `283 GB/s` | `0.0000` | **Under-occupies 108 SMs** (only 65 CTAs!) |
| `v2_4W` (260 CTA, 4W/row) | 1 row/CTA, 128T | `7.40 µs` | `1.26×` | `576 GB/s` | `0.0000` | Saturates all 108 SMs (`2.4` waves) |
| `v2_8W` (260 CTA, 8W/row) | 1 row/CTA, 256T | `5.73 µs` | `1.62×` | `744 GB/s` | `0.0000` | Higher warp count hides HBM latency |
| **`v4` (`ilp256_u4`)** | **256T + 4× unroll MLP + `ld.global.cs/ca`** | **`5.10 µs`** | **`1.82×`** | **`839 GB/s`** | **`0.0000`** | **99% of `5.05 µs` physical floor** (beats CuTe-DSL `5.40 µs` & Triton `7.59 µs`) |

> Why **no shared-memory double buffering (`cp.async`)** at `M=1`? Each weight element is used **exactly once** (zero spatial/temporal reuse); staging weights through smem adds latency without reducing DRAM traffic. Issuing 4 independent 128-bit streaming loads (`ld.global.cs.v4.f32`) before FMA maximizes memory-level parallelism (MLP) directly into registers, while keeping tiny 16 KB activations hot in L1/L2 via `ld.global.ca.v4.f32`.

### Track B: Medium-M SM80 BF16 Tensor Core WMMA + Split-K (`M = 4, 8, 16`)

| `M` | Unfused Baseline | `tc_wmma_sk32` | Speedup | Max Error |
|---:|---:|---:|---:|---:|
| `4` | `10.23 µs` | **`8.14 µs`** | **`1.26×`** | `0.0000` |
| `8` | `10.29 µs` | **`8.42 µs`** | **`1.22×`** | `0.0020` |
| `16` | `10.41 µs` | **`9.66 µs`** | **`1.08×`** | `0.0039` |

---

## 4. Compiler (`ptxas -v`), Occupancy & SM80 SASS Verification

> Shared A800 server restricts hardware performance counters (`ERR_NVGPUCTRPERM`), so microarchitectural claims are verified directly via `nvcc -O3 -arch=sm_80 -Xptxas=-v`, `cudaOccupancyMaxActiveBlocksPerMultiprocessor`, and `cuobjdump --dump-sass`:

| Kernel | Registers | Local/Spill | Shared Mem | Theoretical Occupancy (A800, 108 SMs) | SM80 SASS Verification |
|---|---:|---:|---:|---:|---|
| `hc_down_sm80_ilp256_u4_kernel` | **36** | **0 B / 0 `STL`/`LDL`** | `32 B` | **75.0%** (`6 blocks/SM`, `48 warps/SM`) | `18 LDG.128` (`9 LDG.E.EF` streaming `W`), `8 SHFL`, `1 BAR.SYNC` |
| `hc_down_sm80_tc_wmma_kernel<32>` | **40** (cu13.2) / **43** (cu12.0) | **0 B / 0 `STL`/`LDL`** | `8708 B` | **75.0%** (cu13.2, `12 blocks/SM`) / **62.5%** (cu12.0, `10 blocks/SM`) | **`10 HMMA`**, `10 LDG.128` (`5 LDG.E.EF`), **`1 MEMBAR`**, `0 spill` |

---

## 5. Real Production Bugs Caught & Controlled Verification

1. **Cross-CTA Concurrency Bug Caught in Code Review (`__threadfence()` thread scope)**:
   - Initial draft called `__threadfence()` only inside `if (tid == 0)` after `__syncthreads()`, while all 128 threads wrote to global `partial[]`. Because `__threadfence()` only orders global stores issued by the **calling thread**, threads `1..127` could have uncommitted global writes when `tid == 0` executed `atomicAdd(&counter[tile_id], 1)` and retired the tile.
   - **Fix**: Moved `__threadfence()` **before** `__syncthreads()` so all 128 writing threads fence their own global writes prior to barrier + atomic retire; verified `0/16` failures across `M=1..16` (80 layers × 20 CUDA Graph replays).
2. **Controlled Accuracy Root-Cause Check**:
   - Observed `step0` top-5 logprob diff (`max=0.489, mean=0.198`) between baseline and fused E2E runs. Ran a controlled baseline-vs-baseline self-comparison (`run1 vs run2`) and measured `max=0.494, mean=0.209` (strictly larger than baseline-vs-fused, `4/4` top-1 match), proving variance stems from 256-expert `MarlinExperts` atomic non-determinism rather than our 0-ULP fused kernel.
3. **Roofline Stop-Loss Example — GDN (`fused_recurrent_gated_delta_rule_packed_decode`)**:
   - At `c=32`, GDN ranked #2 (`11.24%`, `82.5 µs`/call). Rather than blindly rewriting it, roofline calculation showed `32 seqs × 32 heads × 128 × 128 × FP32 × 2 (RW) = 134.2 MB` → **`85.1 µs` hard HBM floor** on A800 (`1577 GB/s`). Microbenchmark confirmed existing FLA Triton already hits **`90–93%`** of A800 HBM bandwidth (`91.1–94.2 µs`), triggering an immediate engineering stop-loss.

---

## 6. Reproduction

```bash
# 1. Verify registers, 0 spills, occupancy, and SM80 SASS instructions
bash bench/audit_sass_and_occupancy.sh

# 2. Run A800 roofline calibration + L2-cold CUDA Graph benchmark & 0-ULP check
#    (Standalone PyTorch eager baseline ~16.75 us vs vLLM cuBLAS+Triton baseline ~9.30 us;
#     ilp256_u4 reproduces ~5.10-5.34 us, 95-99% of the 5.05 us physical floor, 0.0000 max error)
python3 bench/bench_roofline_and_kernels.py
```
