// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/sources
// Role: scenarios for worldbolt.sources: the synthetic phantom is reproducible and has the
//       structure its documentation states, and a replay returns what was recorded.

import std;
import speclab;
import worldbolt.core;
import worldbolt.recording;
import worldbolt.sources;

#include "../TempFile.hpp"

namespace {

using namespace worldbolt;
using speclab::core::Assertions;
using worldbolt::test::TempFile;

std::unique_ptr<SyntheticUltrasoundSource> makeSource(const SyntheticUltrasoundConfig& config) {
    auto source = SyntheticUltrasoundSource::create(config);
    Assertions::require(source.has_value(), "the configuration must be accepted");
    return std::move(*source);
}

Frame nextFrame(Source& source) {
    auto frame = source.next();
    Assertions::require(frame.has_value(), "the source must still have a frame");
    return *frame;
}

double meanOf(const Frame& frame, std::uint32_t x0, std::uint32_t y0, std::uint32_t x1, std::uint32_t y1) {
    double sum = 0.0;
    for (std::uint32_t y = y0; y < y1; ++y) {
        for (std::uint32_t x = x0; x < x1; ++x) {
            sum += static_cast<double>(frame.at(x, y));
        }
    }
    return sum / (static_cast<double>(x1 - x0) * static_cast<double>(y1 - y0));
}

const speclab::Register describesItself{"The synthetic source says what it produces", "sources,unit", [] {
    return speclab::Test("SRC-SYN-001")
        .Then("the description is a synthetic ultrasound stream of the configured geometry and rate", [] {
            const auto source = makeSource({.geometry = {48, 32}, .framesPerSecond = 20.0});
            const StreamDescription& stream = source->description();
            Assertions::assertTrue(stream.geometry == FrameGeometry{48, 32}, "geometry");
            Assertions::assertTrue(stream.modality == Modality::Ultrasound, "modality");
            Assertions::assertTrue(stream.provenance == Provenance::Synthetic, "provenance");
            Assertions::assertTrue(stream.origin == Provenance::Synthetic, "origin");
            Assertions::assertEqual(20.0, stream.framesPerSecond);
        })
        .Execute();
}};

const speclab::Register sameSeedSameFrames{"The same seed gives the same frames", "sources,determinism", [] {
    return speclab::Test("SRC-SYN-002")
        .Then("two sources with one configuration agree bit for bit, and another seed differs", [] {
            const SyntheticUltrasoundConfig config{.geometry = {32, 32}, .seed = 42};
            const auto first = makeSource(config);
            const auto second = makeSource(config);
            SyntheticUltrasoundConfig otherConfig = config;
            otherConfig.seed = 43;
            const auto other = makeSource(otherConfig);
            for (int i = 0; i < 5; ++i) {
                const Frame a = nextFrame(*first);
                const Frame b = nextFrame(*second);
                const Frame c = nextFrame(*other);
                Assertions::require(std::ranges::equal(a.pixels(), b.pixels()), "frame {} differs between two runs", i);
                Assertions::require(!std::ranges::equal(a.pixels(), c.pixels()), "frame {} ignores the seed", i);
            }
        })
        .Execute();
}};

const speclab::Register framesAreAddressable{"Any frame can be computed without those before it", "sources,determinism", [] {
    return speclab::Test("SRC-SYN-003")
        .Then("render(config, 7) equals the eighth frame of the stream, with its sequence and time", [] {
            const SyntheticUltrasoundConfig config{.geometry = {24, 24}, .framesPerSecond = 10.0, .seed = 5};
            const auto source = makeSource(config);
            Frame streamed = nextFrame(*source);
            for (int i = 0; i < 7; ++i) {
                streamed = nextFrame(*source);
            }
            const auto direct = SyntheticUltrasoundSource::render(config, 7);
            Assertions::require(direct.has_value(), "frame 7 must be renderable");
            Assertions::assertTrue(std::ranges::equal(streamed.pixels(), direct->pixels()), "same pixels");
            Assertions::assertEqual(7, streamed.sequence());
            Assertions::assertTrue(streamed.time() == std::chrono::milliseconds{700}, "frame 7 at 10 Hz is at 0.7 s");
        })
        .Execute();
}};

const speclab::Register phantomHasItsStructure{"The phantom has a dark cavity in echogenic tissue", "sources,unit", [] {
    return speclab::Test("SRC-SYN-004")
        .Then("every intensity is in [0, 1], the cavity is darker than the tissue and it changes size", [] {
            const SyntheticUltrasoundConfig config{.geometry = {128, 128}, .framesPerSecond = 30.0,
                                                   .cyclesPerSecond = 1.0, .noiseLevel = 0.0};
            const auto wide = SyntheticUltrasoundSource::render(config, 7);    // sine near +1
            const auto narrow = SyntheticUltrasoundSource::render(config, 22); // sine near -1
            Assertions::require(wide.has_value() && narrow.has_value(), "both frames must be renderable");
            Assertions::assertTrue(std::ranges::all_of(wide->pixels(), [](float p) { return p >= 0.0F && p <= 1.0F; }),
                                   "intensities stay in [0, 1]");
            const double cavity = meanOf(*wide, 56, 56, 72, 72);
            const double tissue = meanOf(*wide, 0, 0, 128, 12);
            Assertions::require(cavity < 0.1, "the centre of the cavity is anechoic, mean {}", cavity);
            Assertions::require(tissue > 3.0 * cavity, "tissue ({}) is brighter than the cavity ({})", tissue, cavity);
            // A band the cavity covers when it is wide and leaves when it is narrow.
            const double covered = meanOf(*wide, 56, 36, 72, 42);
            const double uncovered = meanOf(*narrow, 56, 36, 72, 42);
            Assertions::require(uncovered > 2.0 * covered, "the cavity pulsates: {} then {}", covered, uncovered);
        })
        .Execute();
}};

const speclab::Register streamEnds{"A bounded synthetic stream ends", "sources,unit", [] {
    return speclab::Test("SRC-SYN-005")
        .Then("after frameCount frames the source answers EndOfStream, every time", [] {
            const auto source = makeSource({.geometry = {8, 8}, .frameCount = 3});
            for (int i = 0; i < 3; ++i) {
                (void)nextFrame(*source);
            }
            for (int i = 0; i < 2; ++i) {
                const auto end = source->next();
                Assertions::require(!end.has_value(), "the stream has three frames");
                Assertions::assertTrue(end.error().code == ErrorCode::EndOfStream, "EndOfStream");
            }
        })
        .Execute();
}};

const speclab::Register refusesBadConfiguration{"The synthetic source refuses a configuration it cannot honour", "sources,unit", [] {
    return speclab::Test("SRC-SYN-006")
        .Then("an invalid geometry, a null or infinite rate and negative levels are InvalidArgument", [] {
            const double infinity = std::numeric_limits<double>::infinity();
            const double nan = std::numeric_limits<double>::quiet_NaN();
            for (const SyntheticUltrasoundConfig& config : {
                     SyntheticUltrasoundConfig{.geometry = {0, 16}},
                     SyntheticUltrasoundConfig{.framesPerSecond = 0.0},
                     SyntheticUltrasoundConfig{.framesPerSecond = infinity},
                     SyntheticUltrasoundConfig{.framesPerSecond = nan},
                     SyntheticUltrasoundConfig{.cyclesPerSecond = -1.0},
                     SyntheticUltrasoundConfig{.noiseLevel = -0.1},
                     SyntheticUltrasoundConfig{.noiseLevel = nan},
                 }) {
                const auto source = SyntheticUltrasoundSource::create(config);
                Assertions::require(!source.has_value(), "the configuration must be refused");
                Assertions::assertTrue(source.error().code == ErrorCode::InvalidArgument, "InvalidArgument");
            }
        })
        .Execute();
}};

const speclab::Register replayReturnsTheRecording{"A replay returns the recorded frames and keeps their origin", "sources,integration", [] {
    return speclab::Test("SRC-REPLAY-001")
        .Then("the replayed stream is 'replayed' synthetic data, identical to what was recorded", [] {
            const TempFile file{"replay.wbrec"};
            const SyntheticUltrasoundConfig config{.geometry = {16, 12}, .frameCount = 6, .seed = 9};
            const auto live = makeSource(config);
            auto writer = RecordingWriter::create(file.path(), live->description());
            Assertions::require(writer.has_value(), "the recording must be creatable");
            std::vector<Frame> recorded;
            for (int i = 0; i < 6; ++i) {
                recorded.push_back(nextFrame(*live));
                Assertions::require(writer->write(recorded.back()).has_value(), "frame {} must be written", i);
            }
            Assertions::require(writer->close().has_value(), "the recording must close");

            auto replay = ReplaySource::open(file.path());
            Assertions::require(replay.has_value(), "the recording must open");
            const StreamDescription& stream = (*replay)->description();
            Assertions::assertTrue(stream.provenance == Provenance::Replayed, "provenance is replayed");
            Assertions::assertTrue(stream.origin == Provenance::Synthetic, "origin stays synthetic");
            Assertions::assertEqual(live->description().name, stream.name);
            for (const Frame& expected : recorded) {
                const Frame frame = nextFrame(**replay);
                Assertions::assertEqual(expected.sequence(), frame.sequence());
                Assertions::assertTrue(expected.time() == frame.time(), "time");
                Assertions::assertTrue(std::ranges::equal(expected.pixels(), frame.pixels()), "pixels");
            }
            Assertions::assertTrue(!(*replay)->next().has_value(), "the replay ends with the recording");
        })
        .Execute();
}};

const speclab::Register replayOfMissingFile{"Replaying a file that does not exist is an input/output error", "sources,unit", [] {
    return speclab::Test("SRC-REPLAY-002")
        .Then("open gives Io", [] {
            const TempFile file{"missing.wbrec"};
            const auto replay = ReplaySource::open(file.path());
            Assertions::require(!replay.has_value(), "a missing file cannot be replayed");
            Assertions::assertTrue(replay.error().code == ErrorCode::Io, "Io");
        })
        .Execute();
}};

} // namespace
