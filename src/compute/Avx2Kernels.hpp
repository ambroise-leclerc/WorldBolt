// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.compute.avx2
// Role: the boundary with the code compiled for AVX2. A plain header: GCC 16.1 does not accept the
//       `target` attribute in a module, so the vector kernels are in a translation unit of their
//       own, compiled with -mavx2 -mfma, and reached through these declarations.
//
// Calling one of these functions on a processor without AVX2 and fused multiply-add, or under a
// system that does not save the 256-bit registers, stops the program. Avx2Backend::create is what
// checks it.

#pragma once

#include <cstddef>

namespace worldbolt::compute::avx2 {

/// y[r * out + o] = b[o] + the sum over k of x[r * in + k] * w[o * in + k], for every row and
/// output. Each sum is made in four lanes of eight 32-bit floats.
void linear(const float* x, const float* w, const float* b, float* y, std::size_t rows, std::size_t in,
            std::size_t out) noexcept;

} // namespace worldbolt::compute::avx2
