# Qwen4-35B-A3B SM80 (A800) CUDA Kernel Optimization & Roofline Analysis

Hardware-calibrated CUDA C++ / PTX / WMMA optimization and roofline engineering for **Qwen4-35B-A3B-FP8** decode on **NVIDIA A800 80GB PCIe (SM80)**, alongside upstream **vLLM** CuTe-DSL PRs.

## 1. Upstream vLLM Contributions & Engineering Trade-Off

| Track | Artifact | Key Result on A800 (SM80) | Why This Track? |
|---|---|---|---|
| **Upstream PR #1 (Merged)** | [`vllm-project/vllm#72822`](https://github.com/vllm-project/vllm/pull/72822) | Same-base `c=1`: **TPOT `-4.50%`** (`7.626 → 7.282 ms/tok`), E2E `+4.08%`, Decode `+4.72%`; `c=16`: TPOT `-1.44%` | Enables existing CuTe-DSL `hc_up_gate_mix_small_m` (`M < 32`, `family(80)` guard, benchmarked on A800 SM80) with zero CMake overhead |
| **Upstream PR #2 (Merged)** | [`vllm-project/vllm#73057`](https://github.com/vllm-project/vllm/pull/73057) | Same-base `c=1`: **TPOT `-5.91%`** (`7.626 → 7.175 ms/tok`), `c=2`: **TPOT `-6.40%`** (`8.493 → 7.950 ms/tok`); `c=16`: TPOT `+0.19%` (flat within jitter) | Unlocks global CuTe-DSL `CuteSkinnyGemm` on SM80 (`elect_one()` guard) + 11-layer A800 plans pruned against high-concurrency regression |
| **This Repo (Standalone CUDA C++)** | `csrc/hc_down_sm80_kernels.cu` | **`fused_hc_down_silu`** (distinct path from PR #1's `up_gate`): **`5.10–5.34 µs`** vs `~5.0 µs` single-kernel latency floor (`~2.56 µs` DRAM + `~2.42 µs` launch/drain); `0.0000` 0-ULP | Hand-written CUDA C++/PTX/WMMA beat CuTe-DSL (`5.40 µs`), kept standalone to avoid CMake bloat in vLLM `csrc/` |

> **Same-base mirrored interleaved ablation (`A→B→C→D→D→C→B→A`, base commit `d1a4c11`, `Qwen4-35B-A3B-FP8`, A800 SM80, 128 output tokens, `enable_prefix_caching=False`, 2 containers × 3 trials = 6 trials/arm)**:
>
> | Concurrency | `A` Baseline TPOT (ms) | `B` +PR1 TPOT | `D` +PR2 TPOT | `C` +PR1+PR2 TPOT (min..max) | `C vs A` TPOT / Decode / E2E |
> |---:|---:|---:|---:|---:|---:|
> | **`c=1`** | `7.626` `[7.624..7.630]` | `7.282` (`-4.50%`) | `7.175` (`-5.91%`) | **`6.845`** `[6.838..6.853]` | **`-10.24%`** / **`+11.40%`** / **`+10.50%`** (`125.94 → 139.17 tok/s`) |
> | **`c=2`** | `8.493` `[8.478..8.524]` | `8.260` (`-2.74%`) | `7.950` (`-6.40%`) | **`7.679`** `[7.641..7.704]` | **`-9.58%`** / **`+10.56%`** / **`+9.57%`** (`215.47 → 236.07 tok/s`) |
> | **`c=4`** | `9.646` `[9.559..9.820]` | `9.493` (`-1.59%`) | `9.604` (`-0.43%`) | **`9.393`** `[9.221..9.453]` | **`-2.62%`** / **`+2.67%`** / **`+2.45%`** (`383.29 → 392.67 tok/s`) |
> | **`c=8`** | `11.696` `[11.625..11.771]` | `11.509` (`-1.60%`) | `11.634` (`-0.53%`) | **`11.526`** `[11.319..11.609]` | **`-1.45%`** / **`+1.41%`** / **`+1.31%`** (`638.31 → 646.64 tok/s`) |
> | **`c=16`** | `14.340` `[14.137..14.551]` | `14.134` (`-1.44%`) | `14.367` (`+0.19%`) | **`14.105`** `[13.809..14.283]` | **`-1.64%`** / **`+1.55%`** / **`+0.81%`** (`1053.08 → 1061.61 tok/s`) |
>
> *(TPOT is measured directly from per-token streaming timestamps `(t_last - t_first) / 127`, separate from TTFT; `c=1` TTFT stays `47.4–50.5 ms` across arms. Note: standalone `fused_hc_down_silu` benchmarks a different compute path than PR #1's `hc_up_gate_mix_small_m`.)*

---

## 2. Profiling Motivation & Physical Roofline Calibration

1. **Bottleneck Discovery (`torch.profiler`, CUDA Graph ON, `c=1`)**:
   - Unfused `HyperConnection` ops (80 calls/token) consumed **15.8% (`52.1 ms`)** of GPU time on SM80 — exceeding all 40 layers of 256-expert FP8 `MarlinExperts` MoE (`14.57%`).
2. **A800 Physical Ceiling Calibration** (ECC ON, 40 MB L2):
   - Sustained HBM copy bandwidth: **`1662.5 GB/s`** (1 GB D2D copy, peak `1669.4 GB/s`; `1618.1 GB/s` at 256 MB).
   - 14-buffer L2-cold CUDA Graph copy (`4.26 MB` × 2 RW = `8.52 MB`): **`7.68 µs`** → pure DRAM time `5.12 µs` + fixed single-kernel CUDA Graph launch/drain floor **`~2.4–2.5 µs`**.
   - **Single-kernel latency floor** to stream one `4.26 MB` (`260 × 8192` BF16) weight matrix from HBM:
     $$\underbrace{\frac{4.26\text{ MB}}{1662.5\text{ GB/s}}}_{\approx\,2.56\ \mu\text{s}\text{ pure DRAM}} + \underbrace{2.42\ \mu\text{s}}_{\text{fixed launch/drain}} \approx \mathbf{4.98\text{–}5.05\ \mu\text{s}}$$
   - **Engineering implication**: Even when DRAM transfer approaches hardware limit, ~48% of total latency for a `4.26 MB` kernel is fixed launch/drain overhead (capping net effective payload bandwidth around `~800–839 GB/s`). Further end-to-end gains therefore require **cross-operator fusion** (eliminating separate kernel launches) rather than intra-kernel micro-tuning.

---

## 3. Kernel Evolution (`fused_hc_down_silu`, `K=8192, rank=256, hc=4`, L2-Cold CUDA Graph)

### Track A: Memory-Bound Small-M (`M = 1, 2`)

| Version | Strategy | `M=1` Latency | Speedup vs Unfused | Effective BW | Max Error | Root Cause / Insight |
|---|---|---:|---:|---:|---:|---|
| Unfused Baseline | cuBLAS `gemv` + `hc_silu` | `9.30 µs` | `1.00×` | — | `0.0000` | 2 launches + intermediate `[M, 272]` HBM traffic |
| `v1` (65 CTA, 1W/row) | 4 rows/CTA | `15.08 µs` | `0.62×` | `283 GB/s` | `0.0000` | **Under-occupies 108 SMs** (only 65 CTAs!) |
| `v2_4W` (260 CTA, 4W/row) | 1 row/CTA, 128T | `7.40 µs` | `1.26×` | `576 GB/s` | `0.0000` | Saturates all 108 SMs (`2.4` waves) |
| `v2_8W` (260 CTA, 8W/row) | 1 row/CTA, 256T | `5.73 µs` | `1.62×` | `744 GB/s` | `0.0000` | Higher warp count hides HBM latency |
| **`v4` (`ilp256_u4`)** | **256T + 4× unroll MLP + `ld.global.cs/ca`** | **`5.10–5.34 µs`** | **`1.82×` (vs vLLM)** | **`800–839 GB/s`** | **`0.0000`** | **Hits `~5.0 µs` single-kernel latency floor** (beats CuTe-DSL `5.40 µs` & Triton `7.59 µs`) |

> Why **no shared-memory double buffering (`cp.async`)** at `M=1`? Each weight element is used **exactly once** (zero spatial/temporal reuse); staging weights through smem adds latency without reducing DRAM traffic. Issuing 4 independent 128-bit streaming loads (`ld.global.cs.v4.f32`) before FMA maximizes memory-level parallelism (MLP) directly into registers, while keeping tiny 16 KB activations hot in L1/L2 via `ld.global.ca.v4.f32`.

### Track B: Medium-M SM80 BF16 Tensor Core WMMA + Split-K (`M = 4, 8, 16`)

| `M` | Unfused Baseline | `tc_wmma_sk32` | Speedup | Max Error |
|---:|---:|---:|---:|---:|
| `4` | `10.23 µs` | **`8.14 µs`** | **`1.26×`** | `0.0000` |
| `8` | `10.29 µs` | **`8.42 µs`** | **`1.22×`** | `0.0020` |
| `16` | `10.41 µs` | **`9.66 µs`** | **`1.08×`** | `0.0039` |

---

## 4. Nsight Compute (`ncu`), Compiler (`ptxas -v`), Occupancy & SM80 SASS Verification

### 4.1 Progressive `ncu` Hardware Counter Audit (`M = 1, K = 8192, N = 260`, Grid `(260, 1)`, Block `256`)
*(Measured directly via `ncu --section SpeedOfLight --section Occupancy --section WarpStateStats`; `ncu` locks SM base clock to `~1.04 GHz` vs `1.41 GHz` CUDA Graph boost clock.)*

| Stage | Kernel | `ncu` Duration (1.04 GHz) | CUDA Graph L2-Cold (1.41 GHz) | `DRAM Throughput` | `SM Active / Elapsed Cycles` | `Long Scoreboard Stall` (Cycles / %) | `Theoretical / Achieved Occupancy` |
|---|---|---:|---:|---:|---:|---:|---:|
| `v1` | `hc_down_v1_naive` (2 B scalar) | `25.06 µs` | `19.97 µs` | `8.99%` | `22,206 / 26,077` | `31.7 cyc (82.0%)` | `100% / 29.5%` |
| `v2` | `hc_down_v2_float4` (16 B `float4`) | `8.48 µs` | `6.00 µs` | `27.62%` | `5,847 / 8,442` | `15.5 cyc (61.3%)` | `100% / 28.3%` |
| `v3` | `hc_down_v3_unroll4` (4× ILP unroll) | `7.87 µs` | `5.41 µs` | `28.13%` | `5,118 / 8,288` | **`11.9 cyc (52.9%)`** | `100% / 28.1%` |
| `v4` | `hc_down_v4_ptx_cs_ca` (+ `ld.global.cs/ca`) | `7.87 µs` | **`5.10–5.34 µs`** | **`28.84%`** | **`5,094 / 8,093`** | `12.4 cyc (54.3%)` | `100% / 28.0%` |

> **Key `ncu` insights**:
> - `Achieved Occupancy` caps at `~28%` (`0.3 full waves` across 108 SMs) solely because the problem emits `260` output rows (`260 / 864 = 0.30` waves, `~2.4 blocks/SM = 18 warps/SM`), not due to register/smem pressure (`Theoretical Occupancy = 100%`).
> - Going from `v2` (`total LDG = 2` in SASS, no auto-unroll) to `v3` (explicit 4× ILP) cuts `Long Scoreboard` stall from `15.5 → 11.9 cycles` and `SM Active Cycles` by `12.5%` (`5,847 → 5,118`) at constant `28%` occupancy, while `Elapsed - SM Active ≈ 3,170 cycles (38%)` reflects both fixed launch/drain tail overhead and partial-wave SM imbalance (`260 / 108 = 2.41` waves leaves 64 of 108 SMs idle on the final tail wave).

### 4.2 Compiler (`ptxas -v`) & SM80 SASS Verification

| Kernel | Registers | Local/Spill | Shared Mem | Theoretical Occupancy (A800, 108 SMs) | SM80 SASS Verification |
|---|---:|---:|---:|---:|---|
| `hc_down_sm80_ilp256_u4_kernel` *(no `--use_fast_math`)* | **36** *(32 w/ fast-math)* | **0 B / 0 `STL`/`LDL`** | `32 B` | **75.0%** (`6 blocks/SM`) / **100%** *(w/ fast-math)* | `18 LDG.128` (`9 LDG.E.EF` streaming `W`), `8 SHFL`, `1 BAR.SYNC` |
| `hc_down_sm80_tc_wmma_kernel<32>` | **40** *(union saves 3 regs on cu12.0)* | **0 B / 0 `STL`/`LDL`** | **`4612 B`** *(via `union`, -47%)* | **75.0%** (`12 blocks/SM`, `48 warps/SM`) | **`10 HMMA`**, `10 LDG.128` (`5 LDG.E.EF`), **`1 MEMBAR`**, `0 spill` |

---

## 5. Concurrency Bug Caught in Code Review & Controlled Verification

1. **Cross-CTA Concurrency Bug Caught in Code Review (`__threadfence()` thread scope)**:
   - Initial draft called `__threadfence()` only inside `if (tid == 0)` after `__syncthreads()`, while all 128 threads wrote to global `partial[]`. Because `__threadfence()` only orders global stores issued by the **calling thread**, threads `1..127` could have uncommitted global writes when `tid == 0` executed `atomicAdd(&counter[tile_id], 1)` and retired the tile.
   - **Fix**: Moved `__threadfence()` **before** `__syncthreads()` so all 128 writing threads fence their own global writes prior to barrier + atomic retire; verified `0/16` failures across `M=1..16` (80 layers × 20 CUDA Graph replays).
2. **Controlled Accuracy Sanity Check (Open Non-Determinism Follow-Up)**:
   - Observed `step0` top-5 logprob diff (`max=0.489, mean=0.198`) between baseline and fused E2E runs. Ran a controlled baseline-vs-baseline self-comparison (`run1 vs run2`) and measured `max=0.494, mean=0.209` (`4/4` top-1 match). This shows the baseline itself exhibits same-magnitude run-to-run variance and is **consistent with / suspected** to stem from MoE atomic non-determinism rather than our 0-ULP fused kernel (full layer-level isolation under `VLLM_BATCH_INVARIANT` is tracked as follow-up work).
3. **Roofline Stop-Loss Example — GDN (`fused_recurrent_gated_delta_rule_packed_decode`)**:
   - At `c=32`, `torch.profiler` (CUPTI pure GPU kernel timestamps) ranked GDN #2 (`11.24%`, **`82.52 µs`/call** across 930 calls).
   - State traffic per call: `32 seqs × 32 heads × 128 × 128 × 4 B (FP32) × 2 (in-place RW) = 134.22 MB`. Against calibrated 1 GB sustained HBM bandwidth (**`1662.5 GB/s`**), the **pure DRAM transfer floor is `80.7 µs`** — meaning the existing FLA Triton kernel achieves **`1626 GB/s`** effective state bandwidth (**`97.8%`** of calibrated sustained D2D HBM bandwidth, derived from theoretical state bytes / kernel time rather than an `ncu` DRAM utilization counter) in end-to-end execution (where small `qkv/a/b` inputs sit hot in L2).
   - In an isolated L2-flushed CUDA Graph microbenchmark (`64 MB` zero-flush before each replay), latency measured **`91.1–94.2 µs`**, reflecting `~2.4 µs` graph launch/drain overhead plus dirty-L2 writeback eviction from the flush buffer. Both measurements confirm HBM saturation and trigger an immediate engineering stop-loss.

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
