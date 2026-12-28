// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests
// Role: a file path that is unique to a scenario and removed when the scenario ends. Included
//       after `import std;`.

#pragma once

namespace worldbolt::test {

class TempFile {
public:
    explicit TempFile(std::string_view name)
        : path_{std::filesystem::temp_directory_path() /
                std::format("worldbolt-{}-{}-{}", std::chrono::steady_clock::now().time_since_epoch().count(), made_++, name)} {}
    TempFile(const TempFile&) = delete;
    TempFile& operator=(const TempFile&) = delete;
    ~TempFile() {
        std::error_code ignored;
        std::filesystem::remove_all(path_, ignored);
    }

    [[nodiscard]] const std::filesystem::path& path() const noexcept { return path_; }

private:
    /// Two threads can ask at the same nanosecond: with one name, the first to end would remove the file of the other.
    static inline std::atomic<unsigned> made_{0};
    std::filesystem::path path_;
};

} // namespace worldbolt::test
