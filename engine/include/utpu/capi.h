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

/* The PC side's guess table and vocabulary, exposed so tests can compare them with tools/specdec/drafters.py. */
typedef struct utpu_drafter utpu_drafter;
typedef struct utpu_vocabulary utpu_vocabulary;
UTPU_API utpu_drafter* utpu_drafter_open(const char* path);
UTPU_API void utpu_drafter_close(utpu_drafter*);
/* Writes up to `count` guesses and the chance of each. Returns how many, or -1 on error. */
UTPU_API int utpu_drafter_propose(const utpu_drafter*, const int32_t* text, int n, int count, int32_t* tokens, double* chances);
UTPU_API double utpu_drafter_min_chance(const utpu_drafter*, int tokens_per_pass);
UTPU_API utpu_vocabulary* utpu_vocabulary_open(const char* path);
UTPU_API void utpu_vocabulary_close(utpu_vocabulary*);
/* Returns the number of tokens or bytes, which can be more than `space`, or -1 on error. Only `space` of them are written. */
UTPU_API int utpu_vocabulary_encode(const utpu_vocabulary*, const char* text, int32_t* tokens, int space);
UTPU_API int utpu_vocabulary_decode(const utpu_vocabulary*, const int32_t* tokens, int n, char* text, int space);

/* The arithmetic primitives, exposed so tests can compare them with fixed.py. */
UTPU_API int64_t utpu_rshift_rne(int64_t x, unsigned shift);
UTPU_API int64_t utpu_div_rne(int64_t numerator, int64_t denominator);
UTPU_API int64_t utpu_div_const(int64_t value, uint32_t denominator);
UTPU_API uint64_t utpu_isqrt_shifted(uint64_t value, unsigned shift); /* floor(sqrt(value << shift)) */

#ifdef __cplusplus
}
#endif
