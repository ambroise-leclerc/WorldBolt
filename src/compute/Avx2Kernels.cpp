// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.compute.avx2
// Role: the vector kernels, compiled with -mavx2 -mfma (src/CMakeLists.txt).
//
// Nothing of the standard library is used here beyond <cstddef>, on purpose: an inline function of
// the library compiled in this file would be compiled for AVX2, and the linker could pick that
// copy for the whole program.

#include "Avx2Kernels.hpp"

#include <immintrin.h>

namespace worldbolt::compute::avx2 {

namespace {

float dot(const float* a, const float* b, std::size_t count) noexcept {
    __m256 sum0 = _mm256_setzero_ps();
    __m256 sum1 = _mm256_setzero_ps();
    __m256 sum2 = _mm256_setzero_ps();
    __m256 sum3 = _mm256_setzero_ps();
    std::size_t i = 0;
    for (; i + 32 <= count; i += 32) {
        sum0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), sum0);
        sum1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), sum1);
        sum2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), sum2);
        sum3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), sum3);
    }
    for (; i + 8 <= count; i += 8) {
        sum0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), sum0);
    }
    const __m256 total = _mm256_add_ps(_mm256_add_ps(sum0, sum1), _mm256_add_ps(sum2, sum3));
    const __m128 halves = _mm_add_ps(_mm256_castps256_ps128(total), _mm256_extractf128_ps(total, 1));
    const __m128 pairs = _mm_add_ps(halves, _mm_movehl_ps(halves, halves));
    float sum = _mm_cvtss_f32(_mm_add_ss(pairs, _mm_shuffle_ps(pairs, pairs, 1)));
    for (; i < count; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

} // namespace

void linear(const float* x, const float* w, const float* b, float* y, std::size_t rows, std::size_t in,
            std::size_t out) noexcept {
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t o = 0; o < out; ++o) {
            y[r * out + o] = dot(x + r * in, w + o * in, in) + b[o];
        }
    }
}

} // namespace worldbolt::compute::avx2
