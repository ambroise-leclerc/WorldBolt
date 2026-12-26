// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/sources
// Role: builds the bytes of PNG files for the scenarios, part by part, so that no image of a person
//       is needed to test the reader. The rows are in blocks that are not compressed: reading those
//       that are is what the scenarios of the zlib format check. Included after `import std;`.

#pragma once

namespace worldbolt::test {

using PngBytes = std::vector<std::uint8_t>;

inline void pngNumberTo(PngBytes& bytes, std::uint32_t value) {
    for (int shift = 24; shift >= 0; shift -= 8) {
        bytes.push_back(static_cast<std::uint8_t>(value >> shift));
    }
}

/// CRC-32 by its definition, bit after bit.
inline std::uint32_t pngSumOf(std::span<const std::uint8_t> bytes) {
    std::uint32_t sum = 0xFFFF'FFFFU;
    for (const std::uint8_t byte : bytes) {
        for (int bit = 0; bit < 8; ++bit) {
            const bool one = ((sum ^ (std::uint32_t{byte} >> bit)) & 1U) != 0;
            sum = (sum >> 1) ^ (one ? 0xEDB8'8320U : 0U);
        }
    }
    return ~sum;
}

inline void pngPartTo(PngBytes& bytes, std::string_view name, std::span<const std::uint8_t> held) {
    pngNumberTo(bytes, static_cast<std::uint32_t>(held.size()));
    const std::size_t from = bytes.size();
    bytes.insert(bytes.end(), name.begin(), name.end());
    bytes.insert(bytes.end(), held.begin(), held.end());
    pngNumberTo(bytes, pngSumOf(std::span{bytes}.subspan(from)));
}

/// An image to write. The samples are given pixel after pixel, row after row.
struct PngImageSpec {
    std::uint32_t width{0};
    std::uint32_t height{0};
    std::uint8_t bits{8};
    std::uint8_t kind{0}; ///< 0 grey, 2 colours, 3 palette, 4 grey and opacity, 6 colours and opacity.
    std::vector<unsigned> samples{};
    std::vector<std::uint8_t> filters{};                             ///< Of the rows, in turn; none: not filtered.
    std::vector<std::pair<std::string, PngBytes>> before{};          ///< Parts between the first and the pixels.
    std::size_t part{0};                                             ///< The most bytes of pixels in a part; 0: one part.
    std::uint8_t interlaced{0};
};

/// The rows of an image, each after the number of its filter, filtered.
inline PngBytes pngRowsOf(const PngImageSpec& spec) {
    const std::size_t channels = spec.kind == 2 ? 3 : spec.kind == 4 ? 2 : spec.kind == 6 ? 4 : 1;
    const std::size_t rowBytes = (spec.width * channels * spec.bits + 7) / 8;
    const std::size_t apart = std::max<std::size_t>(1, channels * spec.bits / 8);
    PngBytes rows;
    PngBytes above(rowBytes);
    for (std::size_t y = 0; y < spec.height; ++y) {
        PngBytes row(rowBytes);
        for (std::size_t i = 0; i < spec.width * channels; ++i) {
            const unsigned sample = spec.samples.at(y * spec.width * channels + i);
            if (spec.bits == 16) {
                row[2 * i] = static_cast<std::uint8_t>(sample >> 8);
                row[2 * i + 1] = static_cast<std::uint8_t>(sample);
            } else {
                const std::size_t bit = i * spec.bits;
                row[bit / 8] = static_cast<std::uint8_t>(row[bit / 8] | (sample << (8 - spec.bits - bit % 8)));
            }
        }
        const std::uint8_t filter = spec.filters.empty() ? std::uint8_t{0} : spec.filters[y % spec.filters.size()];
        rows.push_back(filter);
        for (std::size_t i = 0; i < rowBytes; ++i) {
            const int a = i >= apart ? row[i - apart] : 0;
            const int b = above[i];
            const int c = i >= apart ? above[i - apart] : 0;
            const int p = a + b - c;
            const int nearest = std::abs(p - a) <= std::abs(p - b) && std::abs(p - a) <= std::abs(p - c) ? a : std::abs(p - b) <= std::abs(p - c) ? b : c;
            const std::array<int, 5> taken{0, a, b, (a + b) / 2, nearest};
            rows.push_back(static_cast<std::uint8_t>(row[i] - (filter < 5 ? taken[filter] : 0)));
        }
        above = row;
    }
    return rows;
}

/// Bytes in the zlib format, in blocks that are not compressed.
inline PngBytes pngStoredOf(const PngBytes& held) {
    PngBytes stream{0x78, 0x01};
    for (std::size_t at = 0; at == 0 || at < held.size(); at += 65535) {
        const auto size = static_cast<std::uint32_t>(std::min<std::size_t>(65535, held.size() - at));
        stream.push_back(at + size == held.size() ? 1 : 0);
        for (const std::uint32_t said : {size, ~size}) {
            stream.push_back(static_cast<std::uint8_t>(said));
            stream.push_back(static_cast<std::uint8_t>(said >> 8));
        }
        stream.insert(stream.end(), held.begin() + static_cast<std::ptrdiff_t>(at), held.begin() + static_cast<std::ptrdiff_t>(at + size));
    }
    std::uint32_t low = 1;
    std::uint32_t high = 0;
    for (const std::uint8_t byte : held) {
        low = (low + byte) % 65521;
        high = (high + low) % 65521;
    }
    pngNumberTo(stream, (high << 16) | low);
    return stream;
}

/// The file that holds `stream` as its pixels, whatever it is.
inline PngBytes pngFileOf(const PngImageSpec& spec, const PngBytes& stream) {
    PngBytes bytes{0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
    PngBytes head;
    pngNumberTo(head, spec.width);
    pngNumberTo(head, spec.height);
    head.insert(head.end(), {spec.bits, spec.kind, 0, 0, spec.interlaced});
    pngPartTo(bytes, "IHDR", head);
    for (const auto& [name, held] : spec.before) {
        pngPartTo(bytes, name, held);
    }
    const std::size_t most = spec.part == 0 ? std::max<std::size_t>(1, stream.size()) : spec.part;
    for (std::size_t at = 0; at < stream.size(); at += most) {
        pngPartTo(bytes, "IDAT", std::span{stream}.subspan(at, std::min(most, stream.size() - at)));
    }
    pngPartTo(bytes, "IEND", {});
    return bytes;
}

inline PngBytes pngOf(const PngImageSpec& spec) { return pngFileOf(spec, pngStoredOf(pngRowsOf(spec))); }

inline void writePng(const std::filesystem::path& path, const PngBytes& bytes) {
    std::ofstream file{path, std::ios::binary};
    file.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
}

} // namespace worldbolt::test
