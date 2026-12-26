// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/sources
// Role: scenarios for worldbolt.sources.camera, on images given as numbers: no camera is used, and
//       none is opened. What a camera of the world gives is tried by hand (ADR-024).

import std;
import speclab;
import worldbolt.core;
import worldbolt.sources;
import worldbolt.sources.camera;

#include "../TempFile.hpp"

namespace {

using namespace worldbolt;
using speclab::core::Assertions;
using worldbolt::test::TempFile;

/// A camera that gives the images it was given, then fails as one that is unplugged.
class ScriptedCamera final : public CameraDevice {
public:
    ScriptedCamera(CameraFormat format, std::vector<CameraImage> images) : format_{std::move(format)}, images_{std::move(images)} {}
    [[nodiscard]] const CameraFormat& format() const noexcept override { return format_; }
    [[nodiscard]] Result<CameraImage> newest() override {
        if (at_ == images_.size()) {
            return fail(ErrorCode::Io, "unplugged");
        }
        return images_[at_++];
    }

private:
    CameraFormat format_;
    std::vector<CameraImage> images_;
    std::size_t at_{0};
};

/// An image whose grey at a column and a row is `grey` of them, and whose colours, and what pads its rows, are 255.
CameraImage imageOf(const CameraFormat& format, std::uint64_t sequence, std::chrono::milliseconds time, const std::function<int(std::uint32_t, std::uint32_t)>& grey) {
    CameraImage image{.bytes = std::vector<std::uint8_t>(format.bytesPerRow * format.geometry.height, 255), .sequence = sequence, .time = time};
    for (std::uint32_t y = 0; y < format.geometry.height; ++y) {
        for (std::uint32_t x = 0; x < format.geometry.width; ++x) {
            image.bytes[y * format.bytesPerRow + std::size_t{2} * x] = static_cast<std::uint8_t>(grey(x, y));
        }
    }
    return image;
}

const speclab::Register cameraSource{"A camera gives grey frames of the middle of its images", "sources,unit", [] {
    return speclab::Test("SRC-CAM-001")
        .Then("each pixel is the mean of the greys it covers in the largest middle part of the same proportions, no colour is read, and the stream says it is of the world and of a camera", [] {
            const CameraFormat format{.name = "a scripted camera", .geometry = {12, 6}, .bytesPerRow = 28, .framesPerSecond = 25.0};
            const auto grey = [](std::uint32_t x, std::uint32_t y) { return static_cast<int>(10 * x + 3 * y); };
            const auto framed = [&](FrameGeometry geometry) {
                auto source = CameraSource::create(std::make_shared<ScriptedCamera>(format, std::vector{imageOf(format, 0, std::chrono::milliseconds{0}, grey)}), geometry);
                Assertions::require(source.has_value(), "the source must be made");
                auto frame = (*source)->next();
                Assertions::require(frame.has_value(), "and give a frame");
                return std::pair{(*source)->description(), std::move(*frame)};
            };
            // 3 x 3 of 12 x 6: the 6 x 6 of the middle, from column 3, two pixels to one. A mean of a plane is its value at the middle.
            const auto [said, square] = framed({3, 3});
            for (std::uint32_t y = 0; y < 3; ++y) {
                for (std::uint32_t x = 0; x < 3; ++x) {
                    Assertions::assertNear((10.0 * (3.5 + 2.0 * x) + 3.0 * (0.5 + 2.0 * y)) / 255.0, static_cast<double>(square.at(x, y)), 1e-6, "a pixel is the mean of four");
                }
            }
            Assertions::assertTrue(said.modality == Modality::Camera && said.provenance == Provenance::Real && said.origin == Provenance::Real && said.framesPerSecond == 25.0 &&
                                       said.name == "camera a scripted camera" && said.metresPerColumn == 0.0,
                                   "what the stream says of itself");
            // 4 x 4: a pixel and a half to one. The first covers columns 3 and half of 4, rows 0 and half of 1.
            const auto [ignored, uneven] = framed({4, 4});
            Assertions::assertNear((10.0 * (3.0 + 1.0 / 3.0) + 3.0 * (1.0 / 3.0)) / 255.0, static_cast<double>(uneven.at(0, 0)), 1e-6, "a part of a pixel counts for that part");
            // The whole image, as it is.
            const auto [also, whole] = framed({12, 6});
            Assertions::assertNear((10.0 * 11 + 3.0 * 5) / 255.0, static_cast<double>(whole.at(11, 5)), 1e-6, "one pixel to one");

            const auto refused = [&](FrameGeometry geometry) {
                const auto source = CameraSource::create(std::make_shared<ScriptedCamera>(format, std::vector<CameraImage>{}), geometry);
                return !source.has_value() && source.error().code == ErrorCode::InvalidArgument;
            };
            Assertions::assertTrue(refused({7, 7}) && refused({13, 1}) && refused({0, 3}) && !CameraSource::create(nullptr, {3, 3}).has_value(), "nothing is made up between the pixels, and there is no source without a camera");
        })
        .Execute();
}};

const speclab::Register cameraTimes{"The frames of a camera bear its own numbers and times", "sources,unit", [] {
    return speclab::Test("SRC-CAM-002")
        .Then("the first frame is number 0 at time 0; an image nobody took is a gap in the numbers and is counted; an image that is short, or not after the last, is refused; and what ends the camera ends the stream with its reason", [] {
            const CameraFormat format{.name = "a scripted camera", .geometry = {4, 4}, .bytesPerRow = 8, .framesPerSecond = 30.0};
            const auto flat = [](std::uint32_t, std::uint32_t) { return 51; };
            const auto at = [&](std::uint64_t sequence, int milliseconds) { return imageOf(format, sequence, std::chrono::milliseconds{milliseconds}, flat); };
            auto source = CameraSource::create(std::make_shared<ScriptedCamera>(format, std::vector{at(40, 5000), at(41, 5052), at(45, 5260)}), {2, 2});
            Assertions::require(source.has_value(), "the source must be made");
            for (const auto& [sequence, milliseconds, missed] : {std::tuple{0ULL, 0, 0ULL}, std::tuple{1ULL, 52, 0ULL}, std::tuple{5ULL, 260, 3ULL}}) {
                const auto frame = (*source)->next();
                Assertions::require(frame.has_value(), "a frame for each image");
                Assertions::assertTrue(frame->sequence() == sequence && frame->time() == std::chrono::milliseconds{milliseconds} && (*source)->missed() == missed,
                                       std::format("frame {} at {} ms, {} missed", frame->sequence(), frame->time(), (*source)->missed()));
                Assertions::assertNear(0.2, static_cast<double>(frame->at(1, 1)), 1e-6, "51 of 255");
            }
            const auto ended = (*source)->next();
            Assertions::assertTrue(!ended.has_value() && ended.error().code == ErrorCode::Io && ended.error().message == "unplugged", "a camera that stops is a fault, not the end of a stream");

            auto twice = CameraSource::create(std::make_shared<ScriptedCamera>(format, std::vector{at(7, 0), at(7, 0)}), {2, 2});
            Assertions::assertTrue((*twice)->next().has_value() && !(*twice)->next().has_value(), "the same image twice is refused");
            auto back = CameraSource::create(std::make_shared<ScriptedCamera>(format, std::vector{at(7, 40), at(8, 39)}), {2, 2});
            Assertions::assertTrue((*back)->next().has_value() && !(*back)->next().has_value(), "and so is one from before the last");
            CameraImage cut = at(0, 0);
            cut.bytes.pop_back();
            auto shorter = CameraSource::create(std::make_shared<ScriptedCamera>(format, std::vector{cut}), {2, 2});
            Assertions::assertTrue((*shorter)->next().error().code == ErrorCode::Format, "and so is a part of one");
        })
        .Execute();
}};

const speclab::Register cameraTaken{"A camera says when its last image was taken, and what it missed", "sources,unit", [] {
    return speclab::Test("SRC-CAM-004")
        .Then("nothing before the first; then the time of the image given on the clock of the machine, whether the driver gave it, and the images missed since the first", [] {
            const CameraFormat format{.name = "a scripted camera", .geometry = {4, 4}, .bytesPerRow = 8, .framesPerSecond = 30.0};
            const auto at = [&](std::uint64_t sequence, int milliseconds) { return imageOf(format, sequence, std::chrono::milliseconds{milliseconds}, [](std::uint32_t, std::uint32_t) { return 51; }); };
            CameraImage untimed = at(13, 5200);
            untimed.timed = false;
            const auto source = CameraSource::create(std::make_shared<ScriptedCamera>(format, std::vector{at(10, 5000), at(11, 5040), untimed}), {2, 2});
            Assertions::require(source.has_value() && !(*source)->taken().has_value(), "no image was given yet");
            for (const auto& [milliseconds, timed, missed] : {std::tuple{5000, true, 0ULL}, std::tuple{5040, true, 0ULL}, std::tuple{5200, false, 1ULL}}) {
                Assertions::require((*source)->next().has_value(), "a frame for each image");
                const auto taken = (*source)->taken();
                Assertions::assertTrue(taken && taken->at.time_since_epoch() == std::chrono::milliseconds{milliseconds} && taken->byTheDevice == timed && taken->missed == missed,
                                       std::format("the image of {} ms", milliseconds));
            }
        })
        .Execute();
}};

const speclab::Register notCameras{"What is not a camera is refused with the reason", "sources,unit", [] {
    return speclab::Test("SRC-CAM-003")
        .Then("a path where there is nothing, and a file that is no camera", [] {
            const TempFile file{"not-a-camera"};
            const auto absent = openCamera(file.path());
            Assertions::assertTrue(!absent.has_value() && !absent.error().message.empty(), "nothing is there");
            std::ofstream{file.path()} << "no camera";
            const auto plain = openCamera(file.path());
            Assertions::assertTrue(!plain.has_value() && plain.error().code == ErrorCode::Unsupported, "a file is no camera");
        })
        .Execute();
}};

} // namespace
