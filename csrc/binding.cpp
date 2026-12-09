#include <torch/extension.h>

void launch_hc_down_silu_sm80(
    torch::Tensor X, torch::Tensor W,
    torch::Tensor Out_low, torch::Tensor Out_inj,
    torch::Tensor partial, torch::Tensor counter,
    int rank, int hc_count
);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("hc_down_silu_sm80", &launch_hc_down_silu_sm80,
          "SM80 fused HyperConnection down+inject+SiLU (ILP-4x & WMMA Split-K)");
}
