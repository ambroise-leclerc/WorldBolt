// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests
// Role: the weights of a small video encoder and of its predictor, under the names their publisher gives them, for the
//       scenarios that assemble them. Included after SmallEncoder.hpp and the module of video models.

#pragma once

namespace worldbolt::test {

/// A small video encoder: heads of 14 columns, 4 that turn for each of the time, the row and the
/// column, 2 that do not; blocks of 2 frames of 2 x 2 pixels.
struct VideoSizes {
    std::size_t heads{2};
    std::size_t each{14};
    std::size_t together{2};
    std::size_t patch{2};
    std::size_t hidden{20};
    std::size_t blocks{2};
    VideoShape shape{.frames = 6, .width = 4, .height = 6};
    [[nodiscard]] std::size_t width() const { return heads * each; }
};

inline Tensors smallVideoEncoder(const VideoSizes& sizes) {
    Tensors tensors;
    std::size_t salt = 201;
    const std::size_t width = sizes.width();
    const auto layer = [&](const std::string& name, std::size_t outputs, std::size_t inputs, double scale) {
        put(tensors, name + ".weight", {outputs, inputs}, salt++, scale);
        put(tensors, name + ".bias", {outputs}, salt++, 0.1);
    };
    const auto normalisation = [&](const std::string& name) {
        put(tensors, name + ".weight", {width}, salt++, 0.2, 1.0);
        put(tensors, name + ".bias", {width}, salt++, 0.1);
    };
    put(tensors, "encoder.embeddings.patch_embeddings.proj.weight", {width, 3, sizes.together, sizes.patch, sizes.patch}, salt++, 0.4);
    put(tensors, "encoder.embeddings.patch_embeddings.proj.bias", {width}, salt++, 0.2);
    for (std::size_t block = 0; block < sizes.blocks; ++block) {
        const std::string prefix = std::format("encoder.layer.{}", block);
        normalisation(prefix + ".norm1");
        for (const std::string_view part : {"query", "key", "value", "proj"}) {
            layer(std::format("{}.attention.{}", prefix, part), width, width, 0.4);
        }
        normalisation(prefix + ".norm2");
        layer(prefix + ".mlp.fc1", sizes.hidden, width, 0.3);
        layer(prefix + ".mlp.fc2", width, sizes.hidden, 0.3);
    }
    normalisation("encoder.layernorm");
    return tensors;
}

/// A small predictor for the tokens of the small encoder: tokens of 28 numbers brought to 42, three
/// heads of 14 columns.
inline Tensors smallPredictor(std::size_t blocks) {
    constexpr std::size_t given = 28;
    constexpr std::size_t width = 42;
    Tensors tensors;
    std::size_t salt = 401;
    const auto layer = [&](const std::string& name, std::size_t outputs, std::size_t inputs, double scale) {
        put(tensors, name + ".weight", {outputs, inputs}, salt++, scale);
        put(tensors, name + ".bias", {outputs}, salt++, 0.1);
    };
    const auto normalisation = [&](const std::string& name) {
        put(tensors, name + ".weight", {width}, salt++, 0.2, 1.0);
        put(tensors, name + ".bias", {width}, salt++, 0.1);
    };
    layer("predictor.embeddings.predictor_embeddings", width, given, 0.4);
    put(tensors, "predictor.embeddings.mask_tokens", {3, 1, 1, width}, salt++, 0.8);
    for (std::size_t block = 0; block < blocks; ++block) {
        const std::string prefix = std::format("predictor.layer.{}", block);
        normalisation(prefix + ".norm1");
        for (const std::string_view part : {"query", "key", "value", "proj"}) {
            layer(std::format("{}.attention.{}", prefix, part), width, width, 0.3);
        }
        normalisation(prefix + ".norm2");
        layer(prefix + ".mlp.fc1", 60, width, 0.3);
        layer(prefix + ".mlp.fc2", width, 60, 0.3);
    }
    normalisation("predictor.layernorm");
    layer("predictor.proj", given, width, 0.3);
    return tensors;
}

} // namespace worldbolt::test
