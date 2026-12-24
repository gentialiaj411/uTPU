#define UTPU_VNNI 0
#include "kernels_x86.inl"

namespace utpu {
const Kernels* avx2_kernels() {
    static const Kernels k{"avx2", matvec_block, peak_abs, quantize, key_dots, rescale_scores, normalize,
                           accumulate_values, rotate, rms_scale, swiglu};
    return __builtin_cpu_supports("avx2") ? &k : nullptr;
}
}  // namespace utpu
