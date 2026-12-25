// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/app
// Role: a weights file that states terms of use, made for a scenario from the weights of version 6.
//       Included after the modules it uses: worldbolt.core and worldbolt.compute.safetensors.

#pragma once

namespace worldbolt::test {

/// Writes the weights of version 6 with these entries added to what their file states.
inline void writeWeights(const std::filesystem::path& file, const std::map<std::string, std::string>& added) {
    using speclab::core::Assertions;
    auto weights = compute::readSafetensors(std::filesystem::path{WORLDBOLT_MODELS_DIR} / "patch-predictor-v6.safetensors");
    Assertions::require(weights.has_value(), "the committed weights must be readable");
    for (const auto& [key, text] : added) {
        weights->metadata[key] = text;
    }
    const auto bytes = compute::encodeSafetensors(weights->tensors, weights->metadata);
    Assertions::require(bytes.has_value(), "the weights must be written");
    std::ofstream out{file, std::ios::binary};
    out.write(reinterpret_cast<const char*>(bytes->data()), static_cast<std::streamsize>(bytes->size()));
    Assertions::require(out.good(), "the file must be written");
}

} // namespace worldbolt::test
