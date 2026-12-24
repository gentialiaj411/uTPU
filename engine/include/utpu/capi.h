/* C interface to the engine, used by Python (tools/engine/native.py) and the RTL co-simulation.
   Functions returning int give 0 on success and -1 on error; utpu_last_error() describes the error on this thread. */
#pragma once
#include <stdint.h>

#if defined(_WIN32)
#define UTPU_API __declspec(dllexport)
#else
#define UTPU_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct utpu_engine utpu_engine;

UTPU_API const char* utpu_last_error(void);
/* kernels: "auto", "scalar", "avx2" or "avxvnni". Returns NULL on error. */
UTPU_API utpu_engine* utpu_open(const char* bundle_path, const char* kernels, int threads, int max_batch);
UTPU_API void utpu_close(utpu_engine*);
UTPU_API int utpu_vocab(const utpu_engine*);
UTPU_API int utpu_max_seq(const utpu_engine*);
UTPU_API int utpu_position(const utpu_engine*);
UTPU_API const char* utpu_kernels(const utpu_engine*);
/* Runs n tokens in one pass over the weights. argmax receives n tokens; logits may be NULL or receive n * vocab values. */
UTPU_API int utpu_forward(utpu_engine*, const int32_t* tokens, int n, int32_t* argmax, int32_t* logits);
UTPU_API int utpu_truncate(utpu_engine*, int position);

/* The arithmetic primitives, exposed so tests can compare them with fixed.py. */
UTPU_API int64_t utpu_rshift_rne(int64_t x, unsigned shift);
UTPU_API int64_t utpu_div_rne(int64_t numerator, int64_t denominator);
UTPU_API int64_t utpu_div_const(int64_t value, uint32_t denominator);
UTPU_API uint64_t utpu_isqrt_shifted(uint64_t value, unsigned shift); /* floor(sqrt(value << shift)) */

#ifdef __cplusplus
}
#endif
