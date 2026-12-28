// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.app.armdevices
// Role: which arms and which cameras are plugged in, by the names that the system has read of them, and what a person
//       chooses of these. NOTHING IS OPENED HERE: only text files of the system are read, and no device is asked anything.

export module worldbolt.app.armdevices;

import std;
import worldbolt.core;
import worldbolt.sources.camera;

export namespace worldbolt::app {

/// A device that is plugged in: where it is opened, and the name that it gave the system.
struct PluggedDevice {
    std::string path;
    std::string name;
    [[nodiscard]] bool operator==(const PluggedDevice&) const = default;
};

struct PluggedDevices {
    std::vector<PluggedDevice> arms; ///< The serial ports on USB: whether an arm is at the other end is not known.
    std::vector<PluggedDevice> cameras;
    [[nodiscard]] bool operator==(const PluggedDevices&) const = default;
};

/// What `system` says is plugged in: "/sys" on Linux. Empty where there is no such folder.
[[nodiscard]] PluggedDevices pluggedDevices(const std::filesystem::path& system) {
    const auto text = [](const std::filesystem::path& file) {
        std::ifstream in{file};
        std::string line;
        std::getline(in, line);
        // A device names itself: what it says is shown and kept, and is no more than some printable words.
        std::ranges::replace_if(line, [](char c) { return static_cast<unsigned char>(c) < 0x20 || static_cast<unsigned char>(c) > 0x7E || c == '|' || c == '='; }, ' ');
        return line.substr(0, 80);
    };
    const auto each = [&](std::string_view kind, const auto& take) {
        std::error_code none;
        std::vector<std::filesystem::path> found;
        for (std::filesystem::directory_iterator at{system / "class" / kind, none}, end; !none && at != end; at.increment(none)) {
            found.push_back(at->path());
        }
        std::ranges::sort(found);
        std::ranges::for_each(found, take);
    };
    PluggedDevices plugged;
    each("tty", [&](const std::filesystem::path& port) {
        const std::string name = port.filename().string();
        if (!name.starts_with("ttyACM") && !name.starts_with("ttyUSB")) {
            return;
        }
        // The name is that of the USB device, one or two folders above the one of its port.
        std::error_code none;
        std::filesystem::path device = std::filesystem::canonical(port / "device", none);
        std::string product;
        for (int up = 0; !none && up < 4 && product.empty(); ++up, device = device.parent_path()) {
            product = text(device / "product");
        }
        plugged.arms.push_back({"/dev/" + name, product.empty() ? "a serial port" : product});
    });
    each("video4linux", [&](const std::filesystem::path& camera) {
        // A camera has several devices: the first one gives its images.
        if (const std::string name = camera.filename().string(); name.starts_with("video") && text(camera / "index") == "0") {
            const std::string product = text(camera / "name");
            plugged.cameras.push_back({"/dev/" + name, product.empty() ? "a camera" : product});
        }
    });
    return plugged;
}

/// What a person chose. No camera: the arm alone.
struct ArmChoice {
    PluggedDevice arm;
    PluggedDevice camera;
    std::string side; ///< Between two discs of a card, as it was typed.
};

/// The side of a card in millimetres, or nothing when it is not one: as `--card-side` has it.
[[nodiscard]] std::optional<double> cardSideOf(std::string_view text) {
    double side = 0.0;
    const auto [end, wrong] = std::from_chars(text.data(), text.data() + text.size(), side);
    return wrong == std::errc{} && end == text.data() + text.size() && side >= 5.0 && side <= 200.0 ? std::optional{side} : std::nullopt;
}

/// One line that `choiceOf` reads again.
[[nodiscard]] std::string lineOf(const ArmChoice& choice) { return std::format("{}|{}|{}|{}|{}", choice.arm.path, choice.arm.name, choice.camera.path, choice.camera.name, choice.side); }

[[nodiscard]] std::optional<ArmChoice> choiceOf(std::string_view line) {
    std::vector<std::string> parts;
    for (const auto part : std::views::split(line, '|')) {
        parts.emplace_back(std::string_view{part});
    }
    return parts.size() == 5 ? std::optional{ArmChoice{.arm = {parts[0], parts[1]}, .camera = {parts[2], parts[3]}, .side = cardSideOf(parts[4]) ? parts[4] : ""}} : std::nullopt;
}

/// Which of `plugged` is shown as chosen before a person says: `last`, that was chosen before, by its name when it is at another place now, or none when it is not
/// there: another is never put in its place. With no `last`, the only one, or none.
[[nodiscard]] PluggedDevice firstOf(const std::vector<PluggedDevice>& plugged, const PluggedDevice& last) {
    if (std::ranges::contains(plugged, last)) {
        return last;
    }
    if (std::ranges::count(plugged, last.name, &PluggedDevice::name) == 1) {
        return *std::ranges::find(plugged, last.name, &PluggedDevice::name);
    }
    return last.path.empty() && plugged.size() == 1 ? plugged.front() : PluggedDevice{};
}

/// What a window is given to reach the devices of an arm's screen: a scenario gives imitated ones.
struct WindowDevices {
    std::function<Result<std::shared_ptr<CameraDevice>>(const std::filesystem::path&)> opensCamera;
    std::function<PluggedDevices()> plugged;
};

} // namespace worldbolt::app
