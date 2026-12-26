// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.compute.safetensors
// Role: reads a weights file in the safetensors layout into tensors of host memory (ADR-006).
//
//   8 bytes   length N of the header, little-endian
//   N bytes   JSON: {"name": {"dtype": "F32", "shape": [..], "data_offsets": [begin, end]}, ...,
//             "__metadata__": {"key": "text", ...}}
//   the rest  the data; offsets are relative to its first byte
//
// The file is untrusted input: every length is bounded before it is used, an offset outside the
// data is refused, and so is anything the reader does not know how to read. The whole file is read
// in memory, which suits the small models of today; streaming large ones is the read lanes of
// ADR-012.

export module worldbolt.compute.safetensors;

import std;
import worldbolt.core;
import worldbolt.compute.tensor;
import worldbolt.compute.sha256;
import worldbolt.compute.lanes;

namespace worldbolt::compute {

/// The JSON a safetensors header is made of: objects, arrays, strings and non-negative integers. A record of a download
/// has besides what is true, false or null, which its reader takes as nothing.
struct JsonValue {
    std::variant<std::monostate, std::uint64_t, std::string, std::vector<JsonValue>,
                 std::vector<std::pair<std::string, JsonValue>>>
        value;
};

class JsonReader {
public:
    explicit JsonReader(std::string_view text, bool takesLiterals = false) : text_{text}, takesLiterals_{takesLiterals} {}

    [[nodiscard]] Result<JsonValue> document() {
        auto value = this->value(0);
        if (!value) {
            return value;
        }
        skipSpaces();
        if (position_ != text_.size()) {
            return error("something follows the JSON value");
        }
        return value;
    }

private:
    static constexpr int maxDepth = 8;

    [[nodiscard]] std::unexpected<Error> error(std::string_view what) const {
        return fail(ErrorCode::Format, std::format("header: {} at byte {}", what, position_));
    }

    void skipSpaces() {
        while (position_ < text_.size() && (text_[position_] == ' ' || text_[position_] == '\n' || text_[position_] == '\t' ||
                                            text_[position_] == '\r')) {
            ++position_;
        }
    }

    [[nodiscard]] bool take(char expected) {
        skipSpaces();
        if (position_ < text_.size() && text_[position_] == expected) {
            ++position_;
            return true;
        }
        return false;
    }

    [[nodiscard]] Result<std::string> string() {
        if (!take('"')) {
            return error("a string was expected");
        }
        std::string out;
        while (position_ < text_.size()) {
            const char c = text_[position_++];
            if (c == '"') {
                return out;
            }
            if (static_cast<unsigned char>(c) < 0x20) {
                return error("a control character is in a string");
            }
            if (c != '\\') {
                out.push_back(c);
                continue;
            }
            if (position_ >= text_.size()) {
                break;
            }
            const char escaped = text_[position_++];
            switch (escaped) {
            case '"': out.push_back('"'); break;
            case '\\': out.push_back('\\'); break;
            case '/': out.push_back('/'); break;
            case 'b': out.push_back('\b'); break;
            case 'f': out.push_back('\f'); break;
            case 'n': out.push_back('\n'); break;
            case 'r': out.push_back('\r'); break;
            case 't': out.push_back('\t'); break;
            case 'u': {
                if (position_ + 4 > text_.size()) {
                    return error("an escape is cut short");
                }
                std::uint32_t code = 0;
                const char* first = text_.data() + position_;
                const auto [end, failed] = std::from_chars(first, first + 4, code, 16);
                if (failed != std::errc{} || end != first + 4 || (code >= 0xD800 && code <= 0xDFFF)) {
                    return error("an escape this reader does not accept");
                }
                position_ += 4;
                if (code < 0x80) {
                    out.push_back(static_cast<char>(code));
                } else if (code < 0x800) {
                    out.push_back(static_cast<char>(0xC0 | (code >> 6)));
                    out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
                } else {
                    out.push_back(static_cast<char>(0xE0 | (code >> 12)));
                    out.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
                    out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
                }
                break;
            }
            default: return error("an unknown escape");
            }
        }
        return error("a string is not closed");
    }

    [[nodiscard]] Result<JsonValue> value(int depth) {
        if (depth > maxDepth) {
            return error("the header is nested too deeply");
        }
        skipSpaces();
        if (position_ >= text_.size()) {
            return error("a value was expected");
        }
        const char c = text_[position_];
        if (c == '"') {
            auto text = string();
            if (!text) {
                return std::unexpected(text.error());
            }
            return JsonValue{std::move(*text)};
        }
        if (c >= '0' && c <= '9') {
            std::uint64_t number = 0;
            const char* first = text_.data() + position_;
            const auto [end, failed] = std::from_chars(first, text_.data() + text_.size(), number);
            if (failed != std::errc{}) {
                return error("a number does not fit");
            }
            position_ += static_cast<std::size_t>(end - first);
            if (position_ < text_.size() && (text_[position_] == '.' || text_[position_] == 'e' || text_[position_] == 'E')) {
                return error("only whole numbers are expected");
            }
            return JsonValue{number};
        }
        if (c == '[') {
            ++position_;
            std::vector<JsonValue> items;
            if (take(']')) {
                return JsonValue{std::move(items)};
            }
            for (;;) {
                auto item = value(depth + 1);
                if (!item) {
                    return item;
                }
                items.push_back(std::move(*item));
                if (take(']')) {
                    return JsonValue{std::move(items)};
                }
                if (!take(',')) {
                    return error("',' or ']' was expected");
                }
            }
        }
        if (c == '{') {
            ++position_;
            std::vector<std::pair<std::string, JsonValue>> members;
            if (take('}')) {
                return JsonValue{std::move(members)};
            }
            for (;;) {
                auto key = string();
                if (!key) {
                    return std::unexpected(key.error());
                }
                if (std::ranges::contains(members, *key, &std::pair<std::string, JsonValue>::first)) {
                    return error("a name is given twice");
                }
                if (!take(':')) {
                    return error("':' was expected");
                }
                auto member = value(depth + 1);
                if (!member) {
                    return member;
                }
                members.emplace_back(std::move(*key), std::move(*member));
                if (take('}')) {
                    return JsonValue{std::move(members)};
                }
                if (!take(',')) {
                    return error("',' or '}' was expected");
                }
            }
        }
        if (takesLiterals_) {
            for (const std::string_view literal : {"true", "false", "null"}) {
                if (text_.substr(position_).starts_with(literal)) {
                    position_ += literal.size();
                    return JsonValue{};
                }
            }
        }
        return error("a value this reader does not accept");
    }

    std::string_view text_;
    std::size_t position_{0};
    bool takesLiterals_;
};

using JsonObject = std::vector<std::pair<std::string, JsonValue>>;

[[nodiscard]] const JsonValue* member(const JsonObject& object, std::string_view name) {
    const auto found = std::ranges::find(object, name, &std::pair<std::string, JsonValue>::first);
    return found == object.end() ? nullptr : &found->second;
}

/// The bytes one element takes in the file, for the element types safetensors names. 0: unknown.
[[nodiscard]] constexpr std::size_t storedElementBytes(std::string_view type) noexcept {
    if (type == "F64" || type == "I64" || type == "U64") { return 8; }
    if (type == "F32" || type == "I32" || type == "U32") { return 4; }
    if (type == "F16" || type == "BF16" || type == "I16" || type == "U16") { return 2; }
    if (type == "I8" || type == "U8" || type == "BOOL") { return 1; }
    return 0;
}

/// True for the element types the engine reads: floats of 32 bits, and of 16 bits widened.
[[nodiscard]] constexpr bool readableElementType(std::string_view type) noexcept {
    return type == "F32" || type == "F16" || type == "BF16";
}

/// The 32-bit float with the value of an IEEE half-precision float: every half is one exactly.
export [[nodiscard]] constexpr float widenHalf(std::uint16_t half) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(half >> 15) << 31;
    const std::uint32_t exponent = (half >> 10) & 0x1FU;
    std::uint32_t fraction = half & 0x3FFU;
    if (exponent == 0x1FU) {
        return std::bit_cast<float>(sign | 0x7F80'0000U | (fraction << 13)); // infinity or not a number
    }
    if (exponent != 0) {
        return std::bit_cast<float>(sign | ((exponent + 112U) << 23) | (fraction << 13));
    }
    if (fraction == 0) {
        return std::bit_cast<float>(sign); // zero, with its sign
    }
    // A subnormal half: shift its fraction until its leading bit is the implicit one.
    std::uint32_t shifted = 113U;
    while ((fraction & 0x400U) == 0) {
        fraction <<= 1;
        --shifted;
    }
    return std::bit_cast<float>(sign | (shifted << 23) | ((fraction & 0x3FFU) << 13));
}

/// The values a file stores as `type`, one of those the engine reads, as 32-bit floats: whatever
/// the file stores, the engine computes in these, and widening 16-bit floats of either kind changes
/// no value.
void widenInto(std::span<float> elements, std::string_view type, std::span<const std::uint8_t> source) noexcept {
    if (storedElementBytes(type) == 4) {
        for (std::size_t i = 0; i < elements.size(); ++i) {
            const std::uint32_t bits = static_cast<std::uint32_t>(source[4 * i]) | (static_cast<std::uint32_t>(source[4 * i + 1]) << 8) |
                                       (static_cast<std::uint32_t>(source[4 * i + 2]) << 16) | (static_cast<std::uint32_t>(source[4 * i + 3]) << 24);
            elements[i] = std::bit_cast<float>(bits);
        }
        return;
    }
    const bool brainFloat = type == "BF16";
    for (std::size_t i = 0; i < elements.size(); ++i) {
        const auto bits = static_cast<std::uint16_t>(source[2 * i] | (source[2 * i + 1] << 8));
        elements[i] = brainFloat ? std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16) : widenHalf(bits);
    }
}

} // namespace worldbolt::compute

export namespace worldbolt::compute {

/// The content of a weights file.
struct WeightsFile {
    std::map<std::string, Tensor, std::less<>> tensors{};
    std::map<std::string, std::string, std::less<>> metadata{};
    std::string sha256{};       ///< Of the whole file: what identifies the model.
    std::uint64_t bytes{0};
    /// Tensors that were left out because the engine does not read their element type, with that
    /// type. Empty unless the reader was told to leave them out.
    std::map<std::string, std::string, std::less<>> skipped{};

    [[nodiscard]] const Tensor* find(std::string_view name) const {
        const auto found = tensors.find(name);
        return found == tensors.end() ? nullptr : &found->second;
    }
};

/// The largest header this reader accepts.
constexpr std::uint64_t maxSafetensorsHeader = 16ULL << 20;

struct SafetensorsOptions {
    /// A tensor of an element type the engine does not read is left out and named in `skipped`,
    /// instead of refusing the file. Files published by others often carry a few such tensors
    /// (integer buffers); the workshop's own files never do.
    bool skipUnreadable{false};
};

/// Reads safetensors bytes. Tensors of 32-bit floats are read as they are; tensors of 16-bit
/// floats, IEEE half precision (`F16`) or the truncated 32-bit kind (`BF16`), are widened to 32-bit
/// floats, exactly. Fails with Format when the layout is not respected, and with Unsupported when
/// a tensor has another element type, unless the options say to leave such tensors out.
[[nodiscard]] Result<WeightsFile> parseSafetensors(std::span<const std::uint8_t> file, const SafetensorsOptions& options = {}) {
    if (file.size() < 8) {
        return fail(ErrorCode::Format, "the file is too short to be a safetensors file");
    }
    std::uint64_t headerBytes = 0;
    for (std::size_t i = 0; i < 8; ++i) {
        headerBytes |= static_cast<std::uint64_t>(file[i]) << (8 * i);
    }
    if (headerBytes > maxSafetensorsHeader || headerBytes > file.size() - 8) {
        return fail(ErrorCode::Format, std::format("the file declares a header of {} bytes", headerBytes));
    }
    const std::string_view headerText{reinterpret_cast<const char*>(file.data()) + 8, static_cast<std::size_t>(headerBytes)};
    const std::span<const std::uint8_t> data = file.subspan(8 + static_cast<std::size_t>(headerBytes));
    auto header = JsonReader{headerText}.document();
    if (!header) {
        return std::unexpected(header.error());
    }
    const auto* root = std::get_if<JsonObject>(&header->value);
    if (root == nullptr) {
        return fail(ErrorCode::Format, "the header is not a JSON object");
    }

    WeightsFile weights;
    weights.bytes = file.size();
    weights.sha256 = sha256(file);
    for (const auto& [name, value] : *root) {
        const auto* object = std::get_if<JsonObject>(&value.value);
        if (object == nullptr) {
            return fail(ErrorCode::Format, std::format("'{}' is not described by an object", name));
        }
        if (name == "__metadata__") {
            for (const auto& [key, text] : *object) {
                const auto* string = std::get_if<std::string>(&text.value);
                if (string == nullptr) {
                    return fail(ErrorCode::Format, std::format("the metadata '{}' is not text", key));
                }
                weights.metadata.emplace(key, *string);
            }
            continue;
        }
        const JsonValue* dtype = member(*object, "dtype");
        const JsonValue* shape = member(*object, "shape");
        const JsonValue* offsets = member(*object, "data_offsets");
        const auto* dtypeText = dtype != nullptr ? std::get_if<std::string>(&dtype->value) : nullptr;
        const auto* shapeItems = shape != nullptr ? std::get_if<std::vector<JsonValue>>(&shape->value) : nullptr;
        const auto* offsetItems = offsets != nullptr ? std::get_if<std::vector<JsonValue>>(&offsets->value) : nullptr;
        if (dtypeText == nullptr || shapeItems == nullptr || offsetItems == nullptr || offsetItems->size() != 2) {
            return fail(ErrorCode::Format, std::format("the tensor '{}' lacks its type, its shape or its offsets", name));
        }
        const std::size_t storedBytes = storedElementBytes(*dtypeText);
        if (!readableElementType(*dtypeText)) {
            if (options.skipUnreadable) {
                weights.skipped.emplace(name, *dtypeText);
                continue;
            }
            return fail(ErrorCode::Unsupported,
                        std::format("the tensor '{}' holds {} elements, which the engine does not read yet", name, *dtypeText));
        }
        std::vector<std::size_t> extents;
        for (const JsonValue& item : *shapeItems) {
            const auto* extent = std::get_if<std::uint64_t>(&item.value);
            if (extent == nullptr) {
                return fail(ErrorCode::Format, std::format("the shape of '{}' is not a list of whole numbers", name));
            }
            extents.push_back(static_cast<std::size_t>(*extent));
        }
        const auto* begin = std::get_if<std::uint64_t>(&(*offsetItems)[0].value);
        const auto* end = std::get_if<std::uint64_t>(&(*offsetItems)[1].value);
        if (begin == nullptr || end == nullptr || *begin > *end || *end > data.size()) {
            return fail(ErrorCode::Format, std::format("the offsets of '{}' are outside the data", name));
        }
        auto tensor = Tensor::create(std::move(extents));
        if (!tensor) {
            return fail(ErrorCode::Format, std::format("the shape of '{}' is refused: {}", name, tensor.error().message));
        }
        if (tensor->elementCount() * storedBytes != *end - *begin) {
            return fail(ErrorCode::Format, std::format("'{}' declares {} bytes for a shape of {} bytes", name, *end - *begin,
                                                       tensor->elementCount() * storedBytes));
        }
        widenInto(*tensor->floats(), *dtypeText, data.subspan(static_cast<std::size_t>(*begin), static_cast<std::size_t>(*end - *begin)));
        weights.tensors.emplace(name, std::move(*tensor));
    }
    return weights;
}

/// Reads a safetensors file whole through a read lane (ADR-012): its bytes arrive as one contiguous
/// range, by several requests at a time, and are then read as `parseSafetensors` reads them.
[[nodiscard]] Result<WeightsFile> readSafetensors(ReadLane& lane, const ReadThroughOptions& options = {},
                                                  const SafetensorsOptions& reading = {}) {
    ReadThroughOptions whole = options;
    whole.limitBytes = std::numeric_limits<std::uint64_t>::max();
    const auto file = readThrough(lane, whole);
    if (!file) {
        return std::unexpected(file.error());
    }
    const std::span<const std::byte> bytes = file->bytes();
    return parseSafetensors(std::span<const std::uint8_t>{reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size()}, reading);
}

/// What a file says of one tensor, without its values.
struct TensorDescription {
    std::string name{};
    std::string elementType{}; ///< As the file names it: "F32", "BF16", "I64" ...
    std::vector<std::uint64_t> shape{};
    std::uint64_t elements{0};
    std::uint64_t bytes{0};    ///< In the file.
    bool readable{false};      ///< The engine reads this element type.
    std::uint64_t begin{0};    ///< Where its bytes start in the file.
};

/// What a weights file says of itself: its tensors by name, and its metadata. No value is read.
struct WeightsDescription {
    std::vector<TensorDescription> tensors{}; ///< By name.
    std::map<std::string, std::string, std::less<>> metadata{};
    std::uint64_t fileBytes{0};
    std::uint64_t headerBytes{0};
    std::string headerSha256{}; ///< Of the length of the header and the header, as they were read.
};

/// Describes a safetensors file from its header alone, read through a lane: the file may be far
/// larger than memory. The same checks as for reading are made on what the header says: lengths,
/// offsets inside the data, sizes that fit the shapes. An element type the file names and this
/// reader does not know is listed, with the size its offsets give.
[[nodiscard]] Result<WeightsDescription> describeSafetensors(ReadLane& lane) {
    const std::uint64_t fileBytes = lane.fileBytes();
    const auto start = readThrough(lane, {.chunkBytes = 4096, .inFlight = 1, .limitBytes = 8});
    if (!start) {
        return std::unexpected(start.error());
    }
    if (fileBytes < 8 || start->size() < 8) {
        return fail(ErrorCode::Format, "the file is too short to be a safetensors file");
    }
    std::uint64_t headerBytes = 0;
    for (std::size_t i = 0; i < 8; ++i) {
        headerBytes |= static_cast<std::uint64_t>(std::to_integer<std::uint8_t>(start->bytes()[i])) << (8 * i);
    }
    if (headerBytes > maxSafetensorsHeader || headerBytes > fileBytes - 8) {
        return fail(ErrorCode::Format, std::format("the file declares a header of {} bytes", headerBytes));
    }
    const auto head = readThrough(lane, {.chunkBytes = 1ULL << 20, .inFlight = 4, .limitBytes = 8 + headerBytes});
    if (!head) {
        return std::unexpected(head.error());
    }
    if (head->size() < 8 + headerBytes) {
        return fail(ErrorCode::Io, "the header of the file could not be read whole");
    }
    const std::string_view headerText{reinterpret_cast<const char*>(head->bytes().data()) + 8, static_cast<std::size_t>(headerBytes)};
    auto header = JsonReader{headerText}.document();
    if (!header) {
        return std::unexpected(header.error());
    }
    const auto* root = std::get_if<JsonObject>(&header->value);
    if (root == nullptr) {
        return fail(ErrorCode::Format, "the header is not a JSON object");
    }
    const std::uint64_t dataBytes = fileBytes - 8 - headerBytes;
    WeightsDescription description{.tensors = {}, .metadata = {}, .fileBytes = fileBytes, .headerBytes = headerBytes,
                                   .headerSha256 = sha256({reinterpret_cast<const std::uint8_t*>(head->bytes().data()), static_cast<std::size_t>(8 + headerBytes)})};
    for (const auto& [name, value] : *root) {
        const auto* object = std::get_if<JsonObject>(&value.value);
        if (object == nullptr) {
            return fail(ErrorCode::Format, std::format("'{}' is not described by an object", name));
        }
        if (name == "__metadata__") {
            for (const auto& [key, text] : *object) {
                const auto* string = std::get_if<std::string>(&text.value);
                if (string == nullptr) {
                    return fail(ErrorCode::Format, std::format("the metadata '{}' is not text", key));
                }
                description.metadata.emplace(key, *string);
            }
            continue;
        }
        const JsonValue* dtype = member(*object, "dtype");
        const JsonValue* shape = member(*object, "shape");
        const JsonValue* offsets = member(*object, "data_offsets");
        const auto* dtypeText = dtype != nullptr ? std::get_if<std::string>(&dtype->value) : nullptr;
        const auto* shapeItems = shape != nullptr ? std::get_if<std::vector<JsonValue>>(&shape->value) : nullptr;
        const auto* offsetItems = offsets != nullptr ? std::get_if<std::vector<JsonValue>>(&offsets->value) : nullptr;
        if (dtypeText == nullptr || shapeItems == nullptr || offsetItems == nullptr || offsetItems->size() != 2) {
            return fail(ErrorCode::Format, std::format("the tensor '{}' lacks its type, its shape or its offsets", name));
        }
        const auto* begin = std::get_if<std::uint64_t>(&(*offsetItems)[0].value);
        const auto* end = std::get_if<std::uint64_t>(&(*offsetItems)[1].value);
        if (begin == nullptr || end == nullptr || *begin > *end || *end > dataBytes) {
            return fail(ErrorCode::Format, std::format("the offsets of '{}' are outside the data", name));
        }
        TensorDescription tensor{.name = name, .elementType = *dtypeText, .shape = {}, .elements = 1, .bytes = *end - *begin,
                                 .readable = readableElementType(*dtypeText), .begin = 8 + headerBytes + *begin};
        for (const JsonValue& item : *shapeItems) {
            const auto* extent = std::get_if<std::uint64_t>(&item.value);
            if (extent == nullptr || (*extent != 0 && tensor.elements > std::numeric_limits<std::uint64_t>::max() / *extent)) {
                return fail(ErrorCode::Format, std::format("the shape of '{}' is not a list of whole numbers that fit", name));
            }
            tensor.shape.push_back(*extent);
            tensor.elements *= *extent;
        }
        if (const std::size_t stored = storedElementBytes(*dtypeText); stored != 0 && tensor.elements * stored != tensor.bytes) {
            return fail(ErrorCode::Format,
                        std::format("'{}' declares {} bytes for a shape of {} bytes", name, tensor.bytes, tensor.elements * stored));
        }
        description.tensors.push_back(std::move(tensor));
    }
    std::ranges::sort(description.tensors, {}, &TensorDescription::name);
    return description;
}

/// Reads a safetensors file whole through the reference lane, the mapping of the file. Fails with
/// Io when it cannot be read.
[[nodiscard]] Result<WeightsFile> readSafetensors(const std::filesystem::path& path) {
    const auto lane = MappedLane::open(path);
    if (!lane) {
        return std::unexpected(lane.error());
    }
    auto weights = readSafetensors(**lane);
    if (!weights) {
        return fail(weights.error().code, std::format("'{}': {}", path.string(), weights.error().message));
    }
    return weights;
}

/// What the record beside a fetched file says of it (`tools/weights`): where it came from, and the licence its repository
/// stated on the day it was fetched, quoted.
struct FetchRecord {
    std::string repository{};
    std::string licence{}; ///< Empty: the repository stated none.
    std::string fetchedOn{};
};

/// The record beside `file`, which has the digest `sha256`, or nothing when there is none. Fails with Format when it cannot
/// be read, or is of other bytes: what it says is then not of this file.
[[nodiscard]] Result<std::optional<FetchRecord>> fetchRecordOf(const std::filesystem::path& file, std::string_view sha256) {
    constexpr std::uintmax_t largest = 64 * 1024;
    std::filesystem::path beside = file;
    beside += ".PROVENANCE.json";
    std::error_code error;
    if (!std::filesystem::exists(beside, error)) {
        return std::optional<FetchRecord>{};
    }
    const auto size = std::filesystem::file_size(beside, error);
    std::ifstream stream{beside, std::ios::binary};
    if (error || size > largest || !stream) {
        return fail(ErrorCode::Format, std::format("'{}': the record of the download cannot be read", beside.string()));
    }
    const std::string text{std::istreambuf_iterator<char>{stream}, std::istreambuf_iterator<char>{}};
    const auto read = JsonReader{text, true}.document();
    const JsonObject* const said = read ? std::get_if<JsonObject>(&read->value) : nullptr;
    if (said == nullptr) {
        return fail(ErrorCode::Format, std::format("'{}': this is not the record of a download", beside.string()));
    }
    const auto textOf = [&](std::string_view name) {
        const JsonValue* const found = member(*said, name);
        const std::string* const words = found != nullptr ? std::get_if<std::string>(&found->value) : nullptr;
        return words != nullptr ? *words : std::string{};
    };
    if (textOf("sha256") != sha256) {
        return fail(ErrorCode::Format, std::format("'{}' is the record of another file: its digest is not that of the weights beside it", beside.string()));
    }
    return std::optional{FetchRecord{.repository = textOf("repository"), .licence = textOf("licence_stated_by_the_repository"), .fetchedOn = textOf("fetched_on")}};
}

/// The bytes of a safetensors file that holds these tensors, as 32-bit floats in the order of
/// their names, and this metadata: what the workshop writes when it trains a model. The same
/// tensors and metadata give the same bytes. Fails with InvalidArgument when a tensor is not of
/// 32-bit floats the program can read, or is named as the metadata are.
[[nodiscard]] Result<std::vector<std::uint8_t>> encodeSafetensors(const std::map<std::string, Tensor, std::less<>>& tensors,
                                                                 const std::map<std::string, std::string, std::less<>>& metadata) {
    const auto quoted = [](std::string_view text) {
        std::string result{"\""};
        for (const char character : text) {
            const auto code = static_cast<unsigned char>(character);
            if (character == '"' || character == '\\') {
                result += '\\';
                result += character;
            } else if (code < 0x20) {
                result += std::format("\\u{:04x}", code);
            } else {
                result += character;
            }
        }
        result += '"';
        return result;
    };
    std::string header{"{\"__metadata__\":{"};
    bool first = true;
    for (const auto& [key, value] : metadata) {
        header += std::format("{}{}:{}", first ? "" : ",", quoted(key), quoted(value));
        first = false;
    }
    header += '}';
    std::uint64_t offset = 0;
    for (const auto& [name, tensor] : tensors) {
        if (name == "__metadata__") {
            return fail(ErrorCode::InvalidArgument, "a tensor cannot be named as the metadata of the file are");
        }
        const auto values = tensor.floats();
        if (!values) {
            return fail(ErrorCode::InvalidArgument, std::format("the tensor '{}' is not of 32-bit floats the program can read", name));
        }
        std::string shape;
        for (const std::size_t side : tensor.shape()) {
            shape += std::format("{}{}", shape.empty() ? "" : ",", side);
        }
        const std::uint64_t bytes = static_cast<std::uint64_t>(values->size()) * 4;
        header += std::format(",{}:{{\"dtype\":\"F32\",\"shape\":[{}],\"data_offsets\":[{},{}]}}", quoted(name), shape, offset, offset + bytes);
        offset += bytes;
    }
    header += '}';
    header.append((8 - header.size() % 8) % 8, ' ');
    std::vector<std::uint8_t> file;
    file.reserve(8 + header.size() + offset);
    for (int shift = 0; shift < 64; shift += 8) {
        file.push_back(static_cast<std::uint8_t>((static_cast<std::uint64_t>(header.size()) >> shift) & 0xFFU));
    }
    file.insert(file.end(), header.begin(), header.end());
    for (const auto& [name, tensor] : tensors) {
        for (const float value : *tensor.floats()) {
            const auto bits = std::bit_cast<std::uint32_t>(value);
            for (int shift = 0; shift < 32; shift += 8) {
                file.push_back(static_cast<std::uint8_t>((bits >> shift) & 0xFFU));
            }
        }
    }
    return file;
}

/// The weights of a file taken part by part, so that a model larger than host memory can be placed
/// on a card: a part is read when it is asked for, and given back when nobody holds it any more.
///
/// The file is read twice. The first time, by pieces of a bounded size, gives the digest that
/// identifies the model, and the digest of each tensor. The second time, a tensor is read when its
/// part is asked for, and refused when it no longer has that digest: what is computed is what was
/// identified, even if the file is written over in between.
class WeightsByParts {
public:
    /// Reads the file once. Fails with Format when the layout is not respected, and with
    /// Unsupported when a tensor has an element type the engine does not read.
    [[nodiscard]] static Result<WeightsByParts> open(std::unique_ptr<ReadLane> lane, const ReadThroughOptions& options = {}) {
        if (lane == nullptr || options.chunkBytes == 0 || options.inFlight == 0) {
            return fail(ErrorCode::InvalidArgument, "weights are read by parts through a lane, by requests of some size, at least one at a time");
        }
        const auto before = std::chrono::steady_clock::now();
        auto described = describeSafetensors(*lane);
        if (!described) {
            return std::unexpected(described.error());
        }
        for (const TensorDescription& tensor : described->tensors) {
            if (!tensor.readable) {
                return fail(ErrorCode::Unsupported, std::format("the tensor '{}' holds {} elements, which the engine does not read yet", tensor.name, tensor.elementType));
            }
        }
        WeightsByParts weights;
        weights.shared_ = std::make_shared<Shared>();
        std::vector<Sha256> ofTensors(described->tensors.size());
        Sha256 ofFile;
        Sha256 ofHeader;
        const std::uint64_t headerEnd = 8 + described->headerBytes;
        const std::uint64_t file = lane->fileBytes();
        const std::uint64_t piece = options.chunkBytes > file / options.inFlight ? std::max<std::uint64_t>(file, 1) : options.chunkBytes * options.inFlight;
        for (std::uint64_t at = 0; at < file; at += piece) {
            const std::uint64_t length = std::min(piece, file - at);
            const auto range = readRange(*lane, at, length, options);
            if (!range) {
                return std::unexpected(range.error());
            }
            const Taken taken{*weights.shared_, range->read.size()};
            const std::span<const std::uint8_t> bytes{reinterpret_cast<const std::uint8_t*>(range->bytes().data()), range->bytes().size()};
            // The digest of the file on a thread of its own: each of the two takes as long as the other.
            const std::jthread whole{[&] { ofFile.add(bytes); }};
            if (at < headerEnd) {
                ofHeader.add(bytes.first(static_cast<std::size_t>(std::min(length, headerEnd - at))));
            }
            for (std::size_t i = 0; i < ofTensors.size(); ++i) {
                const std::uint64_t first = std::max(at, described->tensors[i].begin);
                const std::uint64_t last = std::min(at + length, described->tensors[i].begin + described->tensors[i].bytes);
                if (first < last) {
                    ofTensors[i].add(bytes.subspan(static_cast<std::size_t>(first - at), static_cast<std::size_t>(last - first)));
                }
            }
        }
        // Where the tensors are, and what the file says of itself, were read before: they must be of the file that is identified.
        if (ofHeader.digest() != described->headerSha256) {
            return fail(ErrorCode::Format, "the header is no longer what it was when the file was opened: the file was written over");
        }
        weights.sha256_ = ofFile.digest();
        for (const Sha256& one : ofTensors) {
            weights.digests_.push_back(one.digest());
        }
        weights.described_ = std::move(*described);
        weights.lane_ = std::move(lane);
        weights.options_ = options;
        weights.identified_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - before).count();
        return weights;
    }

    /// Of the whole file: what identifies the model.
    [[nodiscard]] const std::string& sha256() const noexcept { return sha256_; }
    [[nodiscard]] const std::map<std::string, std::string, std::less<>>& metadata() const noexcept { return described_.metadata; }
    /// The tensors of the file, by name, without their values.
    [[nodiscard]] const std::vector<TensorDescription>& tensors() const noexcept { return described_.tensors; }
    [[nodiscard]] std::uint64_t fileBytes() const noexcept { return described_.fileBytes; }
    [[nodiscard]] std::string_view lane() const noexcept { return lane_->name(); }

    /// The tensors whose names begin with `prefix`, with their values. They count among what is held
    /// until what is returned is given back; a copy a model makes of them does not.
    [[nodiscard]] Result<std::shared_ptr<const WeightsFile>> part(std::string_view prefix) const {
        const std::lock_guard lock{shared_->reading}; // a lane has one user at a time
        const auto before = std::chrono::steady_clock::now();
        struct Held {
            std::shared_ptr<Shared> shared;
            std::uint64_t bytes{0};
            WeightsFile file{};
            ~Held() { shared->give(bytes); }
        };
        auto held = std::make_shared<Held>();
        held->shared = shared_;
        for (std::size_t i = 0; i < described_.tensors.size(); ++i) {
            const TensorDescription& one = described_.tensors[i];
            if (!one.name.starts_with(prefix)) {
                continue;
            }
            std::vector<std::size_t> shape;
            for (const std::uint64_t extent : one.shape) {
                shape.push_back(static_cast<std::size_t>(extent));
            }
            auto tensor = Tensor::create(std::move(shape));
            if (!tensor) {
                return fail(ErrorCode::Format, std::format("the shape of '{}' is refused: {}", one.name, tensor.error().message));
            }
            held->bytes += tensor->byteSize();
            shared_->take(tensor->byteSize());
            const auto range = readRange(*lane_, one.begin, one.bytes, options_);
            if (!range) {
                return std::unexpected(range.error());
            }
            const Taken taken{*shared_, range->read.size()};
            const std::span<const std::uint8_t> bytes{reinterpret_cast<const std::uint8_t*>(range->bytes().data()), range->bytes().size()};
            if (compute::sha256(bytes) != digests_[i]) {
                return fail(ErrorCode::Format, std::format("the tensor '{}' is no longer what it was when the file was identified: the file was written over", one.name));
            }
            widenInto(*tensor->floats(), one.elementType, bytes);
            shared_->read.fetch_add(one.bytes);
            held->file.tensors.emplace(one.name, std::move(*tensor));
        }
        const double took = std::chrono::duration<double>(std::chrono::steady_clock::now() - before).count();
        shared_->seconds.fetch_add(took);
        const WeightsFile* const file = &held->file;
        return std::shared_ptr<const WeightsFile>{std::move(held), file};
    }

    /// The most host memory the parts and what they were read into took together, so far, in bytes.
    [[nodiscard]] std::uint64_t mostHeldBytes() const noexcept { return shared_->most.load(); }
    /// What the parts that nobody gave back take now.
    [[nodiscard]] std::uint64_t heldBytes() const noexcept { return shared_->held.load(); }
    /// Bytes of the file read as parts, each time they were asked for.
    [[nodiscard]] std::uint64_t partBytes() const noexcept { return shared_->read.load(); }
    [[nodiscard]] double secondsToIdentify() const noexcept { return identified_; }
    [[nodiscard]] double secondsToReadParts() const noexcept { return shared_->seconds.load(); }

private:
    struct Shared {
        std::mutex reading;
        std::atomic<std::uint64_t> held{0};
        std::atomic<std::uint64_t> most{0};
        std::atomic<std::uint64_t> read{0};
        std::atomic<double> seconds{0.0};

        void take(std::uint64_t bytes) noexcept {
            const std::uint64_t now = held.fetch_add(bytes) + bytes;
            std::uint64_t before = most.load();
            while (before < now && !most.compare_exchange_weak(before, now)) {
            }
        }
        void give(std::uint64_t bytes) noexcept { held.fetch_sub(bytes); }
    };
    /// Bytes that count among what is held as long as it lives.
    class Taken {
    public:
        Taken(Shared& shared, std::uint64_t bytes) noexcept : shared_{shared}, bytes_{bytes} { shared_.take(bytes_); }
        ~Taken() { shared_.give(bytes_); }
        Taken(const Taken&) = delete;
        Taken& operator=(const Taken&) = delete;

    private:
        Shared& shared_;
        std::uint64_t bytes_;
    };

    WeightsByParts() = default;

    std::shared_ptr<Shared> shared_;
    std::unique_ptr<ReadLane> lane_;
    ReadThroughOptions options_{};
    WeightsDescription described_{};
    std::string sha256_{};
    std::vector<std::string> digests_{}; ///< Of each tensor of `described_`, in its order.
    double identified_{0.0};
};

/// Where a model takes its weights from: a file that was read whole, or one that is read part by
/// part. It refers to one of the two, which must outlive it.
class WeightsSource {
public:
    WeightsSource(const WeightsFile& whole) : whole_{&whole} {}        // NOLINT(google-explicit-constructor): a file is a source
    WeightsSource(const WeightsByParts& parts) : parts_{&parts} {}     // NOLINT(google-explicit-constructor)

    [[nodiscard]] const std::string& sha256() const noexcept { return whole_ != nullptr ? whole_->sha256 : parts_->sha256(); }
    [[nodiscard]] bool byParts() const noexcept { return parts_ != nullptr; }
    /// What reading them takes of host memory: every tensor of a file read whole; of one read by parts, the most that
    /// was held so far, which is what a model takes once one of the same weights was assembled.
    [[nodiscard]] std::uint64_t hostBytes() const noexcept {
        if (parts_ != nullptr) {
            return parts_->mostHeldBytes();
        }
        std::uint64_t bytes = 0;
        for (const auto& [name, tensor] : whole_->tensors) {
            bytes += tensor.byteSize();
        }
        return bytes;
    }
    [[nodiscard]] std::vector<std::string> names() const {
        std::vector<std::string> all;
        if (whole_ != nullptr) {
            for (const auto& [name, tensor] : whole_->tensors) {
                all.push_back(name);
            }
            return all;
        }
        for (const TensorDescription& tensor : parts_->tensors()) {
            all.push_back(tensor.name);
        }
        return all;
    }
    /// The tensors whose names begin with `prefix`, and others when the file was read whole. It is
    /// to be given back once they are placed.
    [[nodiscard]] Result<std::shared_ptr<const WeightsFile>> part(std::string_view prefix) const {
        if (whole_ != nullptr) {
            return std::shared_ptr<const WeightsFile>{std::shared_ptr<const WeightsFile>{}, whole_}; // not owned
        }
        return parts_->part(prefix);
    }

private:
    const WeightsFile* whole_{nullptr};
    const WeightsByParts* parts_{nullptr};
};

} // namespace worldbolt::compute
