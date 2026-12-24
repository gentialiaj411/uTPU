#define UTPU_VNNI 1
#include "kernels_x86.inl"

namespace utpu {
const Kernels* avxvnni_kernels() {
    static const Kernels k{"avxvnni", matvec_block, peak_abs, quantize, key_dots, rescale_scores, normalize,
                           accumulate_values, rotate, rms_scale, swiglu};
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("avxvnni") ? &k : nullptr;
}
}  // namespace utpu
