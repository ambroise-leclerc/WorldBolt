// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - the workshop application
// Role: where the panels of a window were left, kept from one run to the next (ADR-017, point 4).
//       A page says where its panels are as one line of text, which the workshop keeps for it
//       and gives back without reading it: one line for each kind of window, in one small file
//       of the user's configuration. What the file holds is a convenience: a file that is missing,
//       cannot be read or holds something else is as if nothing had been kept.

export module worldbolt.app.places;

import std;
import worldbolt.core;

export namespace worldbolt::app {

class Places {
public:
    /// The longest line kept for a window, and the most windows kept.
    static constexpr std::size_t longestLine = 4096;
    static constexpr std::size_t mostWindows = 8;

    /// `file` is where the places are kept. Empty: nowhere, and nothing is kept.
    explicit Places(std::filesystem::path file) : file_{std::move(file)} { read(); }

    /// The file of the user's configuration: `worldbolt/window-places` under XDG_CONFIG_HOME, or
    /// under `.config` in the home directory. Empty when neither is known.
    [[nodiscard]] static std::filesystem::path defaultFile(std::string_view configHome, std::string_view home) {
        if (!configHome.empty()) {
            return std::filesystem::path{configHome} / "worldbolt" / "window-places";
        }
        if (!home.empty()) {
            return std::filesystem::path{home} / ".config" / "worldbolt" / "window-places";
        }
        return {};
    }

    /// What was kept for `window`. Empty when nothing was.
    [[nodiscard]] std::string of(std::string_view window) const {
        const std::lock_guard lock{mutex_};
        const auto found = std::ranges::find(kept_, window, &std::pair<std::string, std::string>::first);
        return found != kept_.end() ? found->second : std::string{};
    }

    /// Keeps `text` for `window`, in memory and in the file. Refused, and nothing changed, when
    /// the name or the text is empty, too long, or holds a character that is not printable: the
    /// file is made of lines, and nothing a page sends may add one.
    [[nodiscard]] Result<void> keep(std::string_view window, std::string_view text) {
        const auto printable = [](std::string_view value) {
            return std::ranges::all_of(value, [](char c) { return static_cast<unsigned char>(c) >= 0x20 && c != 0x7F; });
        };
        if (window.empty() || window.size() > 32 || !printable(window) || window.contains(' ')) {
            return fail(ErrorCode::InvalidArgument, "the name of a window is one short word");
        }
        if (text.empty() || text.size() > longestLine || !printable(text)) {
            return fail(ErrorCode::InvalidArgument, std::format("the places of a window are one line of at most {} printable characters", longestLine));
        }
        const std::lock_guard lock{mutex_};
        const auto found = std::ranges::find(kept_, window, &std::pair<std::string, std::string>::first);
        if (found != kept_.end()) {
            found->second = std::string{text};
        } else if (kept_.size() < mostWindows) {
            kept_.emplace_back(std::string{window}, std::string{text});
        } else {
            return fail(ErrorCode::InvalidArgument, std::format("places are kept for {} windows at most", mostWindows));
        }
        return write();
    }

private:
    /// What the file holds, when it is what this class writes: lines of a word, a space and a text.
    void read() {
        if (file_.empty()) {
            return;
        }
        std::ifstream input{file_, std::ios::binary};
        std::string line;
        while (kept_.size() < mostWindows && std::getline(input, line)) {
            const std::size_t space = line.find(' ');
            if (space == std::string::npos || space == 0 || space > 32 || line.size() - space - 1 > longestLine || space + 1 >= line.size()) {
                continue;
            }
            if (!std::ranges::all_of(line, [](char c) { return static_cast<unsigned char>(c) >= 0x20 && c != 0x7F; })) {
                continue;
            }
            kept_.emplace_back(line.substr(0, space), line.substr(space + 1));
        }
    }

    /// Writes the file whole, beside itself first, so that a file half written is never read.
    [[nodiscard]] Result<void> write() const {
        if (file_.empty()) {
            return {};
        }
        std::error_code failed;
        std::filesystem::create_directories(file_.parent_path(), failed);
        std::filesystem::path beside = file_;
        beside += ".new";
        {
            std::ofstream output{beside, std::ios::binary | std::ios::trunc};
            for (const auto& [window, text] : kept_) {
                output << window << ' ' << text << '\n';
            }
            if (!output.flush()) {
                return fail(ErrorCode::Io, std::format("the places of the windows could not be written to {}", beside.string()));
            }
        }
        std::filesystem::rename(beside, file_, failed);
        if (failed) {
            return fail(ErrorCode::Io, std::format("the places of the windows could not be kept in {}: {}", file_.string(), failed.message()));
        }
        return {};
    }

    std::filesystem::path file_;
    mutable std::mutex mutex_;
    std::vector<std::pair<std::string, std::string>> kept_;
};

} // namespace worldbolt::app
