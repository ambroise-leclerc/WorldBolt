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

/// The JSON a safetensors header is made of: objects, arrays, strings and non-negative integers.
struct JsonValue {
    std::variant<std::monostate, std::uint64_t, std::string, std::vector<JsonValue>,
                 std::vector<std::pair<std::string, JsonValue>>>
        value;
};

class JsonReader {
public:
    explicit JsonReader(std::string_view text) : text_{text} {}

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
        return error("a value this reader does not accept");
    }

    std::string_view text_;
    std::size_t position_{0};
};

using JsonObject = std::vector<std::pair<std::string, JsonValue>>;

[[nodiscard]] const JsonValue* member(const JsonObject& object, std::string_view name) {
    const auto found = std::ranges::find(object, name, &std::pair<std::string, JsonValue>::first);
    return found == object.end() ? nullptr : &found->second;
}

} // namespace worldbolt::compute

export namespace worldbolt::compute {

/// The content of a weights file.
struct WeightsFile {
    std::map<std::string, Tensor, std::less<>> tensors{};
    std::map<std::string, std::string, std::less<>> metadata{};
    std::string sha256{};       ///< Of the whole file: what identifies the model.
    std::uint64_t bytes{0};

    [[nodiscard]] const Tensor* find(std::string_view name) const {
        const auto found = tensors.find(name);
        return found == tensors.end() ? nullptr : &found->second;
    }
};

/// The largest header this reader accepts.
constexpr std::uint64_t maxSafetensorsHeader = 16ULL << 20;

/// Reads safetensors bytes. Fails with Format when the layout is not respected, and with
/// Unsupported when a tensor has an element type the engine does not read yet.
[[nodiscard]] Result<WeightsFile> parseSafetensors(std::span<const std::uint8_t> file) {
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
        if (*dtypeText != "F32") {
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
        if (tensor->byteSize() != *end - *begin) {
            return fail(ErrorCode::Format,
                        std::format("'{}' declares {} bytes for a shape of {} bytes", name, *end - *begin, tensor->byteSize()));
        }
        const auto elements = *tensor->floats();
        const std::uint8_t* source = data.data() + static_cast<std::size_t>(*begin);
        for (std::size_t i = 0; i < elements.size(); ++i) {
            const std::uint32_t bits = static_cast<std::uint32_t>(source[4 * i]) | (static_cast<std::uint32_t>(source[4 * i + 1]) << 8) |
                                       (static_cast<std::uint32_t>(source[4 * i + 2]) << 16) |
                                       (static_cast<std::uint32_t>(source[4 * i + 3]) << 24);
            elements[i] = std::bit_cast<float>(bits);
        }
        weights.tensors.emplace(name, std::move(*tensor));
    }
    return weights;
}

/// Reads a safetensors file whole through a read lane (ADR-012): its bytes arrive as one contiguous
/// range, by several requests at a time, and are then read as `parseSafetensors` reads them.
[[nodiscard]] Result<WeightsFile> readSafetensors(ReadLane& lane, const ReadThroughOptions& options = {}) {
    ReadThroughOptions whole = options;
    whole.limitBytes = std::numeric_limits<std::uint64_t>::max();
    const auto file = readThrough(lane, whole);
    if (!file) {
        return std::unexpected(file.error());
    }
    const std::span<const std::byte> bytes = file->bytes();
    return parseSafetensors(std::span<const std::uint8_t>{reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size()});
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

} // namespace worldbolt::compute
