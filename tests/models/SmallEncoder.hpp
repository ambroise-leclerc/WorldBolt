// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests
// Role: the weights of a small image encoder, under the names their publisher gives them, for the
//       scenarios that assemble one. Included after `import std;`, `import speclab;` and the
//       modules of tensors and of safetensors files.

#pragma once

namespace worldbolt::test {

using Tensors = std::map<std::string, compute::Tensor, std::less<>>;

/// A value in [-1, 1) that depends only on its arguments.
inline double patterned(std::size_t i, std::size_t salt) {
    const std::uint64_t mixed = (i * 0x9E3779B97F4A7C15ULL + salt * 0xBF58476D1CE4E5B9ULL) ^ ((i + salt) << 21);
    return static_cast<double>((mixed >> 11) % 2'000'001) / 1'000'000.0 - 1.0;
}

inline void put(Tensors& tensors, std::string name, std::vector<std::size_t> shape, std::size_t salt, double scale, double middle = 0.0) {
    auto tensor = compute::Tensor::create(std::move(shape));
    speclab::core::Assertions::require(tensor.has_value(), "the tensor '{}' must be creatable", name);
    const auto values = *tensor->floats();
    for (std::size_t i = 0; i < values.size(); ++i) {
        values[i] = static_cast<float>(middle + scale * patterned(i, salt));
    }
    tensors.emplace(std::move(name), std::move(*tensor));
}

/// The sizes of a small encoder.
struct Sizes {
    std::size_t width{8};
    std::size_t heads{2};
    std::size_t patch{2};
    std::size_t across{2};
    std::size_t down{3};
    std::size_t hidden{16};
    std::size_t blocks{2};
};

/// The weights of a small encoder, under the names their publisher gives them. The first block has
/// the scales of its two halves; the second has none.
inline Tensors smallEncoder(const Sizes& sizes) {
    Tensors tensors;
    std::size_t salt = 1;
    const std::size_t width = sizes.width;
    put(tensors, "embeddings.patch_embeddings.projection.weight", {width, 3, sizes.patch, sizes.patch}, salt++, 0.4);
    put(tensors, "embeddings.patch_embeddings.projection.bias", {width}, salt++, 0.2);
    put(tensors, "embeddings.cls_token", {1, 1, width}, salt++, 0.5);
    put(tensors, "embeddings.position_embeddings", {1, 1 + sizes.across * sizes.down, width}, salt++, 0.3);
    for (std::size_t block = 0; block < sizes.blocks; ++block) {
        const std::string prefix = std::format("encoder.layer.{}", block);
        put(tensors, prefix + ".norm1.weight", {width}, salt++, 0.2, 1.0);
        put(tensors, prefix + ".norm1.bias", {width}, salt++, 0.1);
        for (const std::string_view part : {"query", "key", "value"}) {
            put(tensors, std::format("{}.attention.attention.{}.weight", prefix, part), {width, width}, salt++, 0.6);
            put(tensors, std::format("{}.attention.attention.{}.bias", prefix, part), {width}, salt++, 0.1);
        }
        put(tensors, prefix + ".attention.output.dense.weight", {width, width}, salt++, 0.4);
        put(tensors, prefix + ".attention.output.dense.bias", {width}, salt++, 0.1);
        put(tensors, prefix + ".norm2.weight", {width}, salt++, 0.2, 1.0);
        put(tensors, prefix + ".norm2.bias", {width}, salt++, 0.1);
        put(tensors, prefix + ".mlp.fc1.weight", {sizes.hidden, width}, salt++, 0.4);
        put(tensors, prefix + ".mlp.fc1.bias", {sizes.hidden}, salt++, 0.1);
        put(tensors, prefix + ".mlp.fc2.weight", {width, sizes.hidden}, salt++, 0.4);
        put(tensors, prefix + ".mlp.fc2.bias", {width}, salt++, 0.1);
        if (block == 0) {
            put(tensors, prefix + ".layer_scale1.lambda1", {width}, salt++, 0.3, 0.7);
            put(tensors, prefix + ".layer_scale2.lambda1", {width}, salt++, 0.3, 0.7);
        }
    }
    put(tensors, "layernorm.weight", {width}, salt++, 0.2, 1.0);
    put(tensors, "layernorm.bias", {width}, salt++, 0.1);
    return tensors;
}

/// The same encoder with its places told by a table of what each attention adds, in place of a position added to each token,
/// and with keys without a bias. The image is square. The names are still those of `smallEncoder`, for the definition.
inline Tensors smallEncoderOfPlacesApart(const Sizes& sizes) {
    Tensors tensors = smallEncoder(sizes);
    tensors.erase("embeddings.position_embeddings");
    for (std::size_t block = 0; block < sizes.blocks; ++block) {
        tensors.erase(std::format("encoder.layer.{}.attention.attention.key.bias", block));
        put(tensors, std::format("encoder.layer.{}.places_apart", block), {(2 * sizes.down - 1) * (2 * sizes.across - 1) + 3, sizes.heads}, 700 + block, 1.2);
    }
    return tensors;
}

/// The same tensors under the names a publisher gives them who tells places by such a table (BEiT).
inline Tensors underBeitNames(const Tensors& tensors) {
    constexpr std::array<std::pair<std::string_view, std::string_view>, 7> names{{{".norm1.", ".layernorm_before."},
                                                                                  {".norm2.", ".layernorm_after."},
                                                                                  {".mlp.fc1.", ".intermediate.dense."},
                                                                                  {".mlp.fc2.", ".output.dense."},
                                                                                  {".layer_scale1.lambda1", ".lambda_1"},
                                                                                  {".layer_scale2.lambda1", ".lambda_2"},
                                                                                  {".places_apart", ".attention.attention.relative_position_bias.relative_position_bias_table"}}};
    Tensors renamed;
    for (const auto& [name, tensor] : tensors) {
        std::string other = name;
        for (const auto& [from, to] : names) {
            if (const std::size_t at = other.find(from); at != std::string::npos) {
                other.replace(at, from.size(), to);
            }
        }
        renamed.emplace(std::move(other), tensor);
    }
    return renamed;
}

inline compute::WeightsFile asFile(const Tensors& tensors) {
    const auto bytes = compute::encodeSafetensors(tensors, {});
    speclab::core::Assertions::require(bytes.has_value(), "the weights must be written");
    auto file = compute::parseSafetensors(*bytes);
    speclab::core::Assertions::require(file.has_value(), "what the workshop writes it reads: {}", file ? "" : file.error().message);
    return std::move(*file);
}

} // namespace worldbolt::test
