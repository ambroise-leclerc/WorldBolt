// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.sources.inflate
// Role: reads bytes stored in the zlib format (RFC 1950), which wraps the DEFLATE compressed format
//       (RFC 1951): what the elements of a compressed MetaImage file are in. Written here so that
//       reading a file does not depend on a library.
//
// The bytes come out in order, as many at a time as are asked, from an input that is read as it is
// needed: what is held is the last 32 KiB that came out, which the format can refer to, and a part
// of the input. Every length, code and distance is checked before it is used, and the sum the
// format carries is checked at the end: damaged data is refused, and nothing outside what is held
// is ever read or written.

export module worldbolt.sources.inflate;

import std;
import worldbolt.core;

namespace worldbolt {

constexpr std::size_t deflateWindow = 32768; ///< How far back the format can refer to.
constexpr unsigned longestCode = 15;
constexpr unsigned quickBits = 10; ///< Codes up to this length are found in one look.

/// The codes of a block: canonical, from the length of the code of each symbol.
class DeflateCodes {
public:
    /// Whether the lengths are those of a code: none shared by two symbols, and none left without a
    /// symbol, but for a code of one symbol, or of none, which the format lets be.
    [[nodiscard]] bool set(std::span<const std::uint8_t> lengths) {
        count_.fill(0);
        for (const std::uint8_t length : lengths) {
            ++count_[length];
        }
        count_[0] = 0;
        int left = 1;
        unsigned longest = 0;
        for (unsigned length = 1; length <= longestCode; ++length) {
            left = 2 * left - count_[length];
            if (left < 0) {
                return false;
            }
            longest = count_[length] != 0 ? length : longest;
        }
        if (left > 0 && longest > 1) {
            return false;
        }
        std::array<std::uint16_t, longestCode + 2> place{};
        std::array<std::uint32_t, longestCode + 2> code{};
        for (unsigned length = 1; length <= longestCode; ++length) {
            place[length + 1] = static_cast<std::uint16_t>(place[length] + count_[length]);
            code[length + 1] = (code[length] + count_[length]) << 1;
        }
        quick_.fill(0);
        for (std::size_t symbol = 0; symbol < lengths.size(); ++symbol) {
            const unsigned length = lengths[symbol];
            if (length == 0) {
                continue;
            }
            symbols_[place[length]++] = static_cast<std::uint16_t>(symbol);
            const std::uint32_t own = code[length]++;
            if (length <= quickBits) {
                // The bits of a code come first to last, those of a number last to first.
                std::uint32_t turned = 0;
                for (unsigned bit = 0; bit < length; ++bit) {
                    turned |= ((own >> bit) & 1U) << (length - 1 - bit);
                }
                for (std::size_t at = turned; at < quick_.size(); at += std::size_t{1} << length) {
                    quick_[at] = static_cast<std::uint16_t>((symbol << 4) | length);
                }
            }
        }
        return true;
    }

    struct Found {
        unsigned symbol{0};
        unsigned length{0}; ///< 0: the bits are the code of no symbol.
    };
    /// The symbol whose code the bits begin with, the first bit being the lowest.
    [[nodiscard]] Found find(std::uint64_t bits) const noexcept {
        if (const std::uint16_t quick = quick_[bits & (quick_.size() - 1)]; quick != 0) {
            return {.symbol = static_cast<unsigned>(quick >> 4), .length = static_cast<unsigned>(quick & 15U)};
        }
        std::uint32_t code = 0;
        std::uint32_t first = 0;
        std::uint32_t before = 0;
        for (unsigned length = 1; length <= longestCode; ++length) {
            code |= static_cast<std::uint32_t>(bits & 1U);
            bits >>= 1;
            if (code < first + count_[length]) {
                return {.symbol = symbols_[before + code - first], .length = length};
            }
            before += count_[length];
            first = (first + count_[length]) << 1;
            code <<= 1;
        }
        return {};
    }

private:
    std::array<std::uint16_t, longestCode + 1> count_{};
    std::array<std::uint16_t, 288> symbols_{};
    std::array<std::uint16_t, std::size_t{1} << quickBits> quick_{};
};

} // namespace worldbolt

export namespace worldbolt {

/// The most bytes one byte of DEFLATE can stand for, all but the first few of a stream: 258 bytes for
/// two codes of one bit. What declares more is not what it says.
constexpr std::uint64_t mostInflation = 1032;

class Inflater {
public:
    /// Gives the next bytes of the input, as many as it can into the span; 0 when there are no more.
    using Input = std::move_only_function<std::size_t(std::span<std::uint8_t>)>;

    explicit Inflater(Input input) : input_{std::move(input)}, held_(1U << 16), window_(deflateWindow) {}

    /// The next `out.size()` bytes. Refused when the stream is damaged, or ends before them.
    [[nodiscard]] Result<void> read(std::span<std::uint8_t> out) {
        const auto made = produce(out);
        if (!made) {
            return std::unexpected(made.error());
        }
        if (*made != out.size()) {
            return fail(ErrorCode::Format, "the compressed stream ends before what was declared of it");
        }
        return {};
    }

    /// Says that nothing more is expected: refused when the stream has more, or when its sum is not that of what came out.
    [[nodiscard]] Result<void> finish() {
        std::array<std::uint8_t, 1> more{};
        const auto made = produce(more);
        if (!made) {
            return std::unexpected(made.error());
        }
        if (*made != 0) {
            return fail(ErrorCode::Format, "the compressed stream holds more than what was declared of it");
        }
        return {};
    }

private:
    enum class State : std::uint8_t { Head, Block, Stored, Coded, Sum, Ended };

    /// Brings bits in: at least 56 of them, unless the input ends.
    void fill() {
        while (bits_ <= 56) {
            if (at_ == size_) {
                if (inputEnded_) {
                    return;
                }
                size_ = std::min(input_(held_), held_.size());
                at_ = 0;
                if (size_ == 0) {
                    inputEnded_ = true;
                    return;
                }
            }
            buffer_ |= static_cast<std::uint64_t>(held_[at_++]) << bits_;
            bits_ += 8;
        }
    }
    void drop(unsigned count) {
        if (count > bits_) {
            missing_ = true; // the input ended in the middle of something
            count = bits_;
        }
        buffer_ = count < 64 ? buffer_ >> count : 0;
        bits_ -= count;
    }
    /// The next `count` bits, at most 32, as a number whose lowest bit comes first.
    [[nodiscard]] std::uint32_t take(unsigned count) {
        if (bits_ < count) {
            fill();
        }
        const auto value = static_cast<std::uint32_t>(buffer_ & ((std::uint64_t{1} << count) - 1));
        drop(count);
        return value;
    }
    [[nodiscard]] unsigned symbolOf(const DeflateCodes& codes) {
        if (bits_ < longestCode) {
            fill();
        }
        const auto found = codes.find(buffer_);
        if (found.length == 0) {
            wrongCode_ = true;
            return 0;
        }
        drop(found.length);
        return found.symbol;
    }

    [[nodiscard]] static std::unexpected<Error> damaged(std::string_view what) { return fail(ErrorCode::Format, std::format("the compressed stream is damaged: {}", what)); }
    [[nodiscard]] static std::unexpected<Error> endsEarly() { return fail(ErrorCode::Format, "the compressed stream ends in the middle"); }

    /// The codes of a block that carries its own.
    [[nodiscard]] Result<void> readCodes() {
        static constexpr std::array<std::uint8_t, 19> order{16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};
        const std::size_t literals = take(5) + 257U;
        const std::size_t distances = take(5) + 1U;
        const std::size_t ofLengths = take(4) + 4U;
        if (literals > 286 || distances > 30) {
            return damaged("a block declares more codes than there are");
        }
        std::array<std::uint8_t, 19> first{};
        for (std::size_t i = 0; i < ofLengths; ++i) {
            first[order[i]] = static_cast<std::uint8_t>(take(3));
        }
        if (missing_) {
            return endsEarly();
        }
        DeflateCodes& codes = literals_; // until it is given its own
        if (std::ranges::count_if(first, [](std::uint8_t length) { return length != 0; }) < 2 || !codes.set(first)) {
            return damaged("the lengths of its codes are not those of a code");
        }
        std::array<std::uint8_t, 286 + 30> lengths{};
        for (std::size_t i = 0; i < literals + distances;) {
            const unsigned symbol = symbolOf(codes);
            if (wrongCode_) {
                return damaged("a length of its codes is none");
            }
            if (symbol < 16) {
                lengths[i++] = static_cast<std::uint8_t>(symbol);
            } else {
                if (symbol == 16 && i == 0) {
                    return damaged("a length repeats one that was not given");
                }
                const std::uint8_t repeated = symbol == 16 ? lengths[i - 1] : std::uint8_t{0};
                const std::size_t times = symbol == 16 ? 3 + take(2) : symbol == 17 ? 3 + take(3) : 11 + take(7);
                if (times > literals + distances - i) {
                    return damaged("its codes have more lengths than was declared");
                }
                std::fill_n(lengths.begin() + static_cast<std::ptrdiff_t>(i), times, repeated);
                i += times;
            }
            if (missing_) {
                return endsEarly();
            }
        }
        if (lengths[256] == 0) {
            return damaged("a block has no code for its end");
        }
        const std::span<const std::uint8_t> all{lengths};
        if (!literals_.set(all.first(literals)) || !distances_.set(all.subspan(literals, distances))) {
            return damaged("the lengths of its codes are not those of a code");
        }
        return {};
    }

    void setFixedCodes() {
        std::array<std::uint8_t, 288> literals{};
        std::fill_n(literals.begin(), 144, std::uint8_t{8});
        std::fill_n(literals.begin() + 144, 112, std::uint8_t{9});
        std::fill_n(literals.begin() + 256, 24, std::uint8_t{7});
        std::fill_n(literals.begin() + 280, 8, std::uint8_t{8});
        std::array<std::uint8_t, 32> distances{};
        distances.fill(5);
        // Both are the codes of the format itself: complete.
        static_cast<void>(literals_.set(literals));
        static_cast<void>(distances_.set(distances));
    }

    void put(std::uint8_t byte) noexcept {
        window_[static_cast<std::size_t>(total_ % deflateWindow)] = byte;
        ++total_;
    }

    /// Adler-32, the sum of the zlib format.
    void sum(std::span<const std::uint8_t> bytes) noexcept {
        while (!bytes.empty()) {
            const auto part = bytes.first(std::min<std::size_t>(bytes.size(), 5552)); // as many as can be added before 32 bits are full
            for (const std::uint8_t byte : part) {
                low_ += byte;
                high_ += low_;
            }
            low_ %= 65521;
            high_ %= 65521;
            bytes = bytes.subspan(part.size());
        }
    }

    /// Fills `out`, or less of it when the stream ends; how much.
    [[nodiscard]] Result<std::size_t> produce(std::span<std::uint8_t> out) {
        if (failed_) {
            return std::unexpected(*failed_);
        }
        auto made = produced(out);
        if (!made) {
            failed_ = made.error(); // a stream found damaged stays so
        }
        return made;
    }

    [[nodiscard]] Result<std::size_t> produced(std::span<std::uint8_t> out) {
        static constexpr std::array<std::uint16_t, 29> lengthFrom{3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
        static constexpr std::array<std::uint8_t, 29> lengthBits{0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
        static constexpr std::array<std::uint16_t, 30> distanceFrom{1,   2,   3,   4,   5,   7,    9,    13,   17,   25,   33,   49,   65,    97,    129,
                                                                    193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
        static constexpr std::array<std::uint8_t, 30> distanceBits{0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};
        std::size_t made = 0;
        std::size_t summed = 0;
        while (made < out.size() && state_ != State::Ended) {
            if (repeat_ > 0) {
                const std::uint8_t byte = window_[static_cast<std::size_t>((total_ - back_) % deflateWindow)];
                out[made++] = byte;
                put(byte);
                --repeat_;
                continue;
            }
            switch (state_) {
            case State::Head: {
                const std::uint32_t method = take(8);
                const std::uint32_t flags = take(8);
                if (missing_) {
                    return endsEarly();
                }
                if (method == 0x1F && flags == 0x8B) {
                    return fail(ErrorCode::Unsupported, "the compressed stream is in the gzip format: only that of zlib is read");
                }
                if ((method & 15U) != 8 || (method >> 4) > 7 || (method * 256 + flags) % 31 != 0) {
                    return damaged("it does not begin as the zlib format does");
                }
                if ((flags & 0x20U) != 0) {
                    return fail(ErrorCode::Unsupported, "the compressed stream needs a dictionary that it does not carry");
                }
                state_ = State::Block;
                break;
            }
            case State::Block: {
                if (last_) {
                    state_ = State::Sum;
                    break;
                }
                last_ = take(1) != 0;
                const std::uint32_t kind = take(2);
                if (missing_) {
                    return endsEarly();
                }
                if (kind == 0) {
                    drop(bits_ % 8);
                    const std::uint32_t length = take(16);
                    const std::uint32_t again = take(16);
                    if (missing_) {
                        return endsEarly();
                    }
                    if ((length ^ again) != 0xFFFFU) {
                        return damaged("the length of a block is not said twice the same");
                    }
                    stored_ = length;
                    state_ = State::Stored;
                } else if (kind == 1) {
                    setFixedCodes();
                    state_ = State::Coded;
                } else if (kind == 2) {
                    if (auto codes = readCodes(); !codes) {
                        return std::unexpected(codes.error());
                    }
                    state_ = State::Coded;
                } else {
                    return damaged("a block is of no kind there is");
                }
                break;
            }
            case State::Stored: {
                if (stored_ == 0) {
                    state_ = State::Block;
                    break;
                }
                const auto byte = static_cast<std::uint8_t>(take(8));
                if (missing_) {
                    return endsEarly();
                }
                out[made++] = byte;
                put(byte);
                --stored_;
                break;
            }
            case State::Coded: {
                const unsigned symbol = symbolOf(literals_);
                if (missing_) {
                    return endsEarly();
                }
                if (wrongCode_) {
                    return damaged("a code is that of nothing");
                }
                if (symbol < 256) {
                    out[made++] = static_cast<std::uint8_t>(symbol);
                    put(static_cast<std::uint8_t>(symbol));
                    break;
                }
                if (symbol == 256) {
                    state_ = State::Block;
                    break;
                }
                if (symbol - 257 >= lengthFrom.size()) {
                    return damaged("a length is none there is");
                }
                const std::uint32_t length = lengthFrom[symbol - 257] + take(lengthBits[symbol - 257]);
                const unsigned far = symbolOf(distances_);
                if (missing_) {
                    return endsEarly();
                }
                if (wrongCode_ || far >= distanceFrom.size()) {
                    return damaged("a distance is none there is");
                }
                const std::uint32_t back = distanceFrom[far] + take(distanceBits[far]);
                if (missing_) {
                    return endsEarly();
                }
                if (back > total_) {
                    return damaged("it refers to what is before its beginning");
                }
                back_ = back;
                repeat_ = length;
                break;
            }
            case State::Sum: {
                sum(out.subspan(summed, made - summed));
                summed = made;
                drop(bits_ % 8);
                std::uint32_t declared = 0;
                for (int byte = 0; byte < 4; ++byte) {
                    declared = (declared << 8) | take(8);
                }
                if (missing_) {
                    return endsEarly();
                }
                if (declared != ((high_ << 16) | low_)) {
                    return damaged("its sum is not that of what it holds");
                }
                state_ = State::Ended;
                break;
            }
            case State::Ended: break;
            }
        }
        sum(out.subspan(summed, made - summed));
        return made;
    }

    Input input_;
    std::vector<std::uint8_t> held_;
    std::size_t at_{0};
    std::size_t size_{0};
    bool inputEnded_{false};
    std::uint64_t buffer_{0};
    unsigned bits_{0};
    bool missing_{false};
    bool wrongCode_{false};
    State state_{State::Head};
    bool last_{false};
    std::uint32_t stored_{0};
    std::uint32_t repeat_{0};
    std::uint32_t back_{0};
    DeflateCodes literals_{};
    DeflateCodes distances_{};
    std::vector<std::uint8_t> window_;
    std::uint64_t total_{0};
    std::uint32_t low_{1};
    std::uint32_t high_{0};
    std::optional<Error> failed_{};
};

} // namespace worldbolt
