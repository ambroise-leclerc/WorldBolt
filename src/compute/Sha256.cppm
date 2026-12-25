// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.compute.sha256
// Role: SHA-256 (FIPS 180-4), to identify a weights file by its content (ADR-006). Written here
//       so that the identity of a model does not depend on a library.

export module worldbolt.compute.sha256;

import std;

namespace worldbolt::compute {

constexpr std::array<std::uint32_t, 64> roundConstants{
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01,
    0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc,
    0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
    0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08,
    0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
    0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};

void compress(std::array<std::uint32_t, 8>& state, std::span<const std::uint8_t, 64> block) {
    std::array<std::uint32_t, 64> w{};
    for (std::size_t i = 0; i < 16; ++i) {
        w[i] = (static_cast<std::uint32_t>(block[4 * i]) << 24) | (static_cast<std::uint32_t>(block[4 * i + 1]) << 16) |
               (static_cast<std::uint32_t>(block[4 * i + 2]) << 8) | static_cast<std::uint32_t>(block[4 * i + 3]);
    }
    for (std::size_t i = 16; i < 64; ++i) {
        const std::uint32_t s0 = std::rotr(w[i - 15], 7) ^ std::rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const std::uint32_t s1 = std::rotr(w[i - 2], 17) ^ std::rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    std::array<std::uint32_t, 8> v = state;
    for (std::size_t i = 0; i < 64; ++i) {
        const std::uint32_t s1 = std::rotr(v[4], 6) ^ std::rotr(v[4], 11) ^ std::rotr(v[4], 25);
        const std::uint32_t choice = (v[4] & v[5]) ^ (~v[4] & v[6]);
        const std::uint32_t t1 = v[7] + s1 + choice + roundConstants[i] + w[i];
        const std::uint32_t s0 = std::rotr(v[0], 2) ^ std::rotr(v[0], 13) ^ std::rotr(v[0], 22);
        const std::uint32_t majority = (v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]);
        const std::uint32_t t2 = s0 + majority;
        v = {t1 + t2, v[0], v[1], v[2], v[3] + t1, v[4], v[5], v[6]};
    }
    for (std::size_t i = 0; i < 8; ++i) {
        state[i] += v[i];
    }
}

} // namespace worldbolt::compute

export namespace worldbolt::compute {

/// A SHA-256 digest computed piece by piece: bytes are given as they come, in any pieces, and
/// the digest is that of all of them one after the other. What is too large to hold whole, a
/// file, is hashed this way.
class Sha256 {
public:
    /// Adds bytes to what is hashed.
    void add(std::span<const std::uint8_t> bytes) noexcept {
        length_ += bytes.size();
        // What was left of the pieces before is completed first.
        if (held_ != 0) {
            const std::size_t taken = std::min(bytes.size(), block_.size() - held_);
            std::ranges::copy(bytes.first(taken), block_.begin() + static_cast<std::ptrdiff_t>(held_));
            held_ += taken;
            bytes = bytes.subspan(taken);
            if (held_ < block_.size()) {
                return;
            }
            compress(state_, std::span<const std::uint8_t, 64>{block_});
            held_ = 0;
        }
        for (; bytes.size() >= 64; bytes = bytes.subspan(64)) {
            compress(state_, std::span<const std::uint8_t, 64>{bytes.data(), 64});
        }
        std::ranges::copy(bytes, block_.begin());
        held_ = bytes.size();
    }

    /// The digest of everything added so far, as 64 lower-case hexadecimal digits. More can be
    /// added after it.
    [[nodiscard]] std::string digest() const {
        // The last block or two: the bytes left, a 1 bit, zeros, and the length in bits.
        std::array<std::uint32_t, 8> state = state_;
        std::array<std::uint8_t, 128> tail{};
        std::ranges::copy(std::span{block_}.first(held_), tail.begin());
        tail[held_] = 0x80;
        const std::size_t padded = held_ + 9 <= 64 ? 64 : 128;
        const std::uint64_t bits = length_ * 8;
        for (std::size_t i = 0; i < 8; ++i) {
            tail[padded - 1 - i] = static_cast<std::uint8_t>(bits >> (8 * i));
        }
        for (std::size_t block = 0; block < padded; block += 64) {
            compress(state, std::span<const std::uint8_t, 64>{tail.data() + block, 64});
        }
        std::string text;
        for (const std::uint32_t word : state) {
            text += std::format("{:08x}", word);
        }
        return text;
    }

private:
    std::array<std::uint32_t, 8> state_{0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    std::array<std::uint8_t, 64> block_{};
    std::size_t held_{0};     ///< Bytes of a block that is not complete yet.
    std::uint64_t length_{0}; ///< Bytes added in all.
};

/// The SHA-256 digest of `bytes`, as 64 lower-case hexadecimal digits.
[[nodiscard]] std::string sha256(std::span<const std::uint8_t> bytes) {
    Sha256 hashed;
    hashed.add(bytes);
    return hashed.digest();
}

} // namespace worldbolt::compute
