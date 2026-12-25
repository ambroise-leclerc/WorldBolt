// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - what the kernels of the Vulkan backend compute in (ADR-006, point 3)
// Role: a kernel is compiled twice. As it is, its tensors are 32-bit floats and so is all it
//       computes. With WORLDBOLT_HALF, the tensors it reads and writes are 16-bit floats; the
//       products and sums of the linear layer and of attention are made in 16-bit floats too,
//       by runs of `runOfHalves` products whose sums are added in 32-bit floats: the error of a
//       sum is then that of a run, however long the sum. The products of an attention are written in
//       32-bit floats, which only their softmax reads. The other kernels compute in 32-bit
//       floats on what they read, and only their result is rounded.

#ifdef WORLDBOLT_HALF
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#define STORED float16_t
const uint runOfHalves = 64;
#else
#define STORED float
#endif
