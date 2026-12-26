// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/sources
// Role: scenarios for worldbolt.sources.inflate. The two streams written here as numbers were made
//       by the library zlib 1.3.2 from bytes a formula gives again; the others are built bit by bit
//       from RFC 1951.

import std;
import speclab;
import worldbolt.core;
import worldbolt.sources.inflate;

namespace {

using namespace worldbolt;
using speclab::core::Assertions;
using Bytes = std::vector<std::uint8_t>;

/// What the two streams of zlib hold: 480 bytes.
Bytes held() {
    Bytes bytes;
    for (std::size_t i = 0; i < 480; ++i) {
        bytes.push_back(static_cast<std::uint8_t>(i % 50 == 0 ? 10 : (i * i / 11 + (i % 7) * 5) % 23 + 97));
    }
    return bytes;
}

/// At its best level: a block that carries its own codes.
constexpr std::string_view ownCodes =
    "78da4d90c76100210c04ff74491041241184dab7cefe781b989d31b1d2830a75bb42b27d3da1f10efde50dbe4b7dc837dfc2f8a47b8a079b59596642b7d09f461878165fc25b"
    "2d879afc3bd479d3689817cdd15b133122d68d49fb3e3be83c0759426e74dd1640c5bf3ffcc7bed0f18011bc1ba6ebb6d557a5d9fe0b2fe228710be78df866b6f0b1efb813c1"
    "ecc1ab97e82583133ecb3b2b4fbf7f2bfadeba10338b8fa5cd88633f93adba73c08024693049265bd690a2fac2ea4f610ed7ddf073c2ce5c8d5ff975b8aaff8f7ec667df2f69"
    "00cb7a40e1d32afaec65e05bdce7b2b8b00edb90d042e98b7fdd2707fec3978fed301aabfab3ab7fda511f10ac183fb8965375bf8aead770bbe6bf23bbe48cda8b86dfa366ea"
    "98c05bcc2942f05df7038d3dc717";
/// With the codes of the format.
constexpr std::string_view fixedCodes =
    "7801e34acb2e284bcd4ecd2e4aca2c282f4ace2e4ec9292d4ac92dcb284a4dce2dcf2ecb2a2dc928c92ccd2a2bcf4d2e482bcecae12acc28cf4fcf4a2acc4a2ece29c84a29cd"
    "cf4cce4c292bccc948c94e4f2e2b2ec82d2d2ac8cbc9ca282cc8cfcbcdc9292fe72a2f4f4ccacb2f282a294bcc2b282e4b4acd284fc9c82928492a2a4fcd025a5f06b11e6477"
    "496a6e56712a57795649516a7e526e624e765976794e622ed8f2ccf2a482f4d29c94e2b2bcb4b2fc8cc45490dd257925f959a95c4579a585b99969c9e519a949e5a5c585c949"
    "89e56540b7834026d0f58949296919a5e5c9699939f969597945655c198940bf97a664a5641594a7e79516946714246616e6956702bd5f5e0af47f414a7e5e526e525e727e7e"
    "6a5146693657726146596e6a09d0fb48b617e7817c9f5b52000c80c452a0038096e72702ad2e2e2ae44a0581b4a2e292d2f2a494c2e2d2c494f4acc4d4ccdcc252b0dff34b53"
    "4a21d66782ec4eca4ae34a047a3f3f17e8fff4a234a00b0a520bd3d2409603430ee8f5e4c24ca0f7b3534a7281c15f929791949ec405f47d3930e08bf2b2330a72b3d2539313"
    "b332d2d3525392738100008d3dc717";

Bytes bytesOf(std::string_view digits) {
    Bytes bytes;
    for (std::size_t i = 0; i + 1 < digits.size(); i += 2) {
        std::uint8_t byte = 0;
        std::from_chars(digits.data() + i, digits.data() + i + 2, byte, 16);
        bytes.push_back(byte);
    }
    return bytes;
}

/// An input that gives `bytes`, at most `most` at a time.
Inflater::Input from(const Bytes& bytes, std::size_t most) {
    return [&bytes, most, at = std::size_t{0}](std::span<std::uint8_t> into) mutable {
        const std::size_t given = std::min({most, into.size(), bytes.size() - at});
        std::copy_n(bytes.begin() + static_cast<std::ptrdiff_t>(at), given, into.begin());
        at += given;
        return given;
    };
}

/// All of a stream that must hold `size` bytes, asked `each` at a time.
Result<Bytes> inflated(const Bytes& stream, std::size_t size, std::size_t each = 1U << 20, std::size_t most = 1U << 20) {
    Inflater inflater{from(stream, most)};
    Bytes out(size);
    for (std::size_t at = 0; at < size; at += each) {
        if (auto read = inflater.read(std::span{out}.subspan(at, std::min(each, size - at))); !read) {
            return std::unexpected(read.error());
        }
    }
    if (auto ended = inflater.finish(); !ended) {
        return std::unexpected(ended.error());
    }
    return out;
}

/// The sum of the zlib format, by its definition and slowly.
std::uint32_t sumOf(const Bytes& bytes) {
    std::uint32_t low = 1;
    std::uint32_t high = 0;
    for (const std::uint8_t byte : bytes) {
        low = (low + byte) % 65521;
        high = (high + low) % 65521;
    }
    return (high << 16) | low;
}

/// A stream written bit by bit.
struct Writer {
    Bytes bytes{0x78, 0x01};
    unsigned used{8}; ///< Bits of the last byte.

    void number(std::uint32_t value, unsigned bits) { // lowest bit first
        for (unsigned bit = 0; bit < bits; ++bit) {
            if (used == 8) {
                bytes.push_back(0);
                used = 0;
            }
            bytes.back() = static_cast<std::uint8_t>(bytes.back() | (((value >> bit) & 1U) << used++));
        }
    }
    void code(std::uint32_t value, unsigned bits) { // highest bit first
        for (unsigned bit = bits; bit-- > 0;) {
            number((value >> bit) & 1U, 1);
        }
    }
    void stored(const Bytes& content, bool last) {
        number(last ? 1 : 0, 3);
        used = 8;
        const auto size = static_cast<std::uint32_t>(content.size());
        number(size, 16);
        number(~size & 0xFFFFU, 16);
        bytes.insert(bytes.end(), content.begin(), content.end());
    }
    Bytes ended(const Bytes& content) {
        const std::uint32_t sum = sumOf(content);
        for (int shift = 24; shift >= 0; shift -= 8) {
            bytes.push_back(static_cast<std::uint8_t>(sum >> shift));
        }
        return bytes;
    }
};

const speclab::Register readsStreams{"Bytes compressed in the zlib format come out as they were", "sources,unit", [] {
    return speclab::Test("SRC-INFLATE-001")
        .Then("streams made by zlib, with their own codes and with those of the format, give their bytes, however the input comes and however they are asked; so do blocks that are stored, and a copy from as far back as the format can refer to", [] {
            const Bytes wanted = held();
            for (const std::string_view digits : {ownCodes, fixedCodes}) {
                const Bytes stream = bytesOf(digits);
                for (const std::size_t each : {std::size_t{1}, std::size_t{7}, std::size_t{480}}) {
                    for (const std::size_t most : {std::size_t{1}, std::size_t{3}, std::size_t{4096}}) {
                        const auto out = inflated(stream, wanted.size(), each, most);
                        Assertions::require(out.has_value(), "the stream must be read: {}", out ? "" : out.error().message);
                        Assertions::assertTrue(*out == wanted, "its bytes are those it was made of");
                    }
                }
            }
            // 32768 stored bytes, an empty stored block, then with the codes of the format: 258 bytes from 32768 back, the end.
            Bytes content;
            std::uint32_t state = 5;
            for (std::size_t i = 0; i < 32768; ++i) {
                state = state * 1664525U + 1013904223U;
                content.push_back(static_cast<std::uint8_t>(state >> 24));
            }
            Writer writer;
            writer.stored(content, false);
            writer.stored({}, false);
            writer.number(0b011, 3);         // the last block, of the codes of the format
            writer.code(0b11000101, 8);      // a length of 258
            writer.code(29, 5);              // a distance from 24577 on
            writer.number(32768 - 24577, 13);
            writer.code(0, 7);               // the end of the block
            Bytes far = content;
            far.insert(far.end(), content.begin(), content.begin() + 258);
            const auto copied = inflated(writer.ended(far), far.size(), 1000, 77);
            Assertions::require(copied.has_value(), "it must be read: {}", copied ? "" : copied.error().message);
            Assertions::assertTrue(*copied == far, "the last bytes are the first ones again");
        })
        .Execute();
}};

const speclab::Register refusesDamage{"A damaged compressed stream is refused, and never gives other bytes", "sources,unit", [] {
    return speclab::Test("SRC-INFLATE-002")
        .Then("a stream cut anywhere is refused; one with any bit changed is refused, or gives the bytes it held; so is one that holds more or less than was asked, refers to what is before it, needs a dictionary, or is of gzip; and what was refused stays so", [] {
            const Bytes wanted = held();
            for (const std::string_view digits : {ownCodes, fixedCodes}) {
                const Bytes stream = bytesOf(digits);
                for (std::size_t kept = 0; kept < stream.size(); ++kept) {
                    const auto cut = inflated(Bytes(stream.begin(), stream.begin() + static_cast<std::ptrdiff_t>(kept)), wanted.size());
                    Assertions::require(!cut.has_value() && cut.error().code == ErrorCode::Format, "the first {} bytes of a stream are not the stream", kept);
                }
                std::size_t harmless = 0;
                for (std::size_t bit = 0; bit < stream.size() * 8; ++bit) {
                    Bytes changed = stream;
                    changed[bit / 8] = static_cast<std::uint8_t>(changed[bit / 8] ^ (1U << (bit % 8)));
                    const auto out = inflated(changed, wanted.size());
                    Assertions::require(!out.has_value() || *out == wanted, "with bit {} changed, no other bytes come out", bit);
                    harmless += out.has_value() ? 1U : 0U;
                }
                Assertions::require(harmless < 8, "only the bits that fill the last byte before the sum mean nothing, not {}", harmless);
            }
            const Bytes stream = bytesOf(ownCodes);
            const auto said = [](const Bytes& bytes, std::size_t size) {
                const auto out = inflated(bytes, size);
                Assertions::require(!out.has_value(), "it must be refused");
                return out.error();
            };
            Assertions::assertTrue(said(stream, 479).message.contains("holds more than what was declared"), "one byte more than was asked");
            Assertions::assertTrue(said(stream, 481).message.contains("ends before what was declared"), "one byte less");
            Writer before;
            before.number(0b011, 3);
            before.code(0x30 + 'a', 8);
            before.code(0b0000001, 7); // a length of 3
            before.code(1, 5);         // from 2 back, where there is one byte
            before.code(0, 7);
            Assertions::assertTrue(said(before.ended({'a', 'a', 'a', 'a'}), 4).message.contains("before its beginning"), "a copy of what is before the stream");
            Writer kind;
            kind.number(0b111, 3);
            Assertions::assertTrue(said(kind.ended({}), 1).message.contains("of no kind"), "a block of the kind the format keeps for nothing");
            Assertions::assertTrue(said({0x1F, 0x8B, 8, 0}, 1).code == ErrorCode::Unsupported, "a stream of gzip is said to be one");
            Assertions::assertTrue(said({0x78, 0x20, 0, 0}, 1).code == ErrorCode::Unsupported, "and so is a dictionary that is not there");

            const Bytes cut{stream.begin(), stream.begin() + 20};
            Inflater inflater{from(cut, 100)};
            Bytes out(480);
            const auto first = inflater.read(out);
            const auto again = inflater.read(out);
            Assertions::assertTrue(!first.has_value() && !again.has_value() && !inflater.finish().has_value(), "a stream that was refused stays refused");
        })
        .Execute();
}};

} // namespace
