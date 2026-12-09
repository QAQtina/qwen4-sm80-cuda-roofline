#!/usr/bin/env bash
set -euo pipefail

# Standalone compiler/SASS/occupancy verification for SM80 kernels (requires nvcc + cuobjdump).
ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

NVCC="${NVCC:-$(command -v nvcc || ls -d /usr/local/cuda*/bin/nvcc 2>/dev/null | sort -V | tail -n 1 || true)}"
CUOBJDUMP="${CUOBJDUMP:-$(command -v cuobjdump || ls -d /usr/local/cuda*/bin/cuobjdump 2>/dev/null | sort -V | tail -n 1 || true)}"
if [[ -z "$NVCC" || -z "$CUOBJDUMP" ]]; then
    echo "ERROR: nvcc or cuobjdump not found in PATH or /usr/local/cuda*/bin" >&2
    exit 1
fi

python3 - "$ROOT_DIR/csrc/hc_down_sm80_kernels.cu" "$TMP_DIR/audit_main.cu" << 'PYEOF'
import pathlib, sys
src = pathlib.Path(sys.argv[1]).read_text()
body = src[src.find("__device__"):src.find("void launch_hc_down_silu_sm80")]
standalone = """
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <mma.h>
#include <cstdio>
using namespace nvcuda;
""" + body + """
template __global__ void hc_down_sm80_tc_wmma_kernel<32>(
    const __nv_bfloat16* __restrict__, const __nv_bfloat16* __restrict__,
    __nv_bfloat16* __restrict__, __nv_bfloat16* __restrict__,
    float* __restrict__, int* __restrict__, int, int, int, int);

int main() {
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    int b1 = 0, b2 = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b1, hc_down_sm80_ilp256_u4_kernel, 256, 0);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b2, hc_down_sm80_tc_wmma_kernel<32>, 128, 0);
    printf("DEVICE: %s | SMs=%d | maxThreadsPerSM=%d\\n",
           prop.name, prop.multiProcessorCount, prop.maxThreadsPerMultiProcessor);
    printf("OCCUPANCY | ilp256_u4 (256T): %d blocks/SM = %d warps/SM (%.1f%% theoretical)\\n",
           b1, b1 * 8, 100.0 * (b1 * 256) / prop.maxThreadsPerMultiProcessor);
    printf("OCCUPANCY | tc_wmma_sk32 (128T): %d blocks/SM = %d warps/SM (%.1f%% theoretical)\\n",
           b2, b2 * 4, 100.0 * (b2 * 128) / prop.maxThreadsPerMultiProcessor);
    return 0;
}
"""
pathlib.Path(sys.argv[2]).write_text(standalone)
PYEOF

echo "=== 1. NVCC -Xptxas=-v (Registers, Shared Memory, Zero Spills) ==="
"$NVCC" -O3 -arch=sm_80 -Xptxas=-v "$TMP_DIR/audit_main.cu" -o "$TMP_DIR/audit_main"

echo "=== 2. Theoretical Occupancy on Current GPU ==="
"$TMP_DIR/audit_main"

echo "=== 3. SM80 SASS Instruction Breakdown (cuobjdump --dump-sass) ==="
python3 - "$TMP_DIR/audit_main" "$CUOBJDUMP" << 'PYEOF'
import re, subprocess, sys
sass = subprocess.check_output([sys.argv[2], "--dump-sass", sys.argv[1]], text=True)
for f in re.split(r"(?=\tFunction : )", sass)[1:]:
    header = f.splitlines()[0].strip()
    if "hc_down_sm80" not in header:
        continue
    ldg_128 = len(re.findall(r"LDG\.E(?:\.[A-Z0-9]+)*\.128", f))
    ldg_ef  = len(re.findall(r"LDG\.E\.EF", f))
    hmma    = len(re.findall(r"HMMA\.", f))
    membar  = len(re.findall(r"MEMBAR\.", f))
    bar     = len(re.findall(r"BAR\.SYNC", f))
    shfl    = len(re.findall(r"SHFL\.", f))
    spill   = len(re.findall(r"\b(?:STL|LDL)\b", f))
    print(header)
    print(f"  LDG.128={ldg_128} | LDG.EF(cs)={ldg_ef} | HMMA={hmma} | MEMBAR={membar} | BAR.SYNC={bar} | SHFL={shfl} | SPILL(STL/LDL)={spill}")
PYEOF
