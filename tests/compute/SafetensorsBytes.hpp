// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests
// Role: builds the bytes of a safetensors file from a header text and 32-bit floats, for the
//       scenarios that read one. Included after `import std;`.

#pragma once

namespace worldbolt::test {

/// The 8 bytes of the header's length, the header, then the floats in little-endian order.
inline std::vector<std::uint8_t> safetensorsBytes(std::string_view header, std::span<const float> data) {
    std::vector<std::uint8_t> bytes;
    for (std::size_t i = 0; i < 8; ++i) {
        bytes.push_back(static_cast<std::uint8_t>(static_cast<std::uint64_t>(header.size()) >> (8 * i)));
    }
    for (const char c : header) {
        bytes.push_back(static_cast<std::uint8_t>(c));
    }
    for (const float value : data) {
        const auto bits = std::bit_cast<std::uint32_t>(value);
        for (std::size_t i = 0; i < 4; ++i) {
            bytes.push_back(static_cast<std::uint8_t>(bits >> (8 * i)));
        }
    }
    return bytes;
}

} // namespace worldbolt::test
