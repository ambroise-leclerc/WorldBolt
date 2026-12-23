// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/recording
// Role: scenarios for worldbolt.recording: what is written is read back bit for bit, and a file
//       that is not a sound recording is refused instead of being believed.

import std;
import speclab;
import worldbolt.core;
import worldbolt.recording;

#include "../TempFile.hpp"

namespace {

using namespace worldbolt;
using speclab::core::Assertions;
using worldbolt::test::TempFile;

StreamDescription description(FrameGeometry geometry) {
    return {.name = "spec stream",
            .geometry = geometry,
            .modality = Modality::Ultrasound,
            .provenance = Provenance::Simulated,
            .origin = Provenance::Simulated,
            .framesPerSecond = 25.0};
}

Frame patternFrame(FrameGeometry geometry, std::uint64_t sequence) {
    auto frame = Frame::create(geometry, sequence, Timestamp{std::chrono::milliseconds{40} * sequence});
    Assertions::require(frame.has_value(), "the pattern frame must be creatable");
    const auto pixels = frame->pixels();
    for (std::size_t i = 0; i < pixels.size(); ++i) {
        pixels[i] = static_cast<float>((i * 7 + sequence * 13) % 101) / 100.0F;
    }
    return *frame;
}

void writeRecording(const std::filesystem::path& path, FrameGeometry geometry, std::uint64_t frames) {
    auto writer = RecordingWriter::create(path, description(geometry));
    Assertions::require(writer.has_value(), "the recording must be creatable");
    for (std::uint64_t i = 0; i < frames; ++i) {
        Assertions::require(writer->write(patternFrame(geometry, i)).has_value(), "frame {} must be written", i);
    }
    Assertions::require(writer->close().has_value(), "the recording must close");
}

std::string readFile(const std::filesystem::path& path) {
    std::ifstream file{path, std::ios::binary};
    return {std::istreambuf_iterator<char>{file}, std::istreambuf_iterator<char>{}};
}

void writeFile(const std::filesystem::path& path, std::string_view bytes) {
    std::ofstream file{path, std::ios::binary | std::ios::trunc};
    file.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

void requireFormatError(const std::filesystem::path& path, std::string_view what) {
    const auto reader = RecordingReader::open(path);
    Assertions::require(!reader.has_value(), "{} must be refused", what);
    Assertions::require(reader.error().code == ErrorCode::Format, "{} must be a Format error, not '{}'", what,
                        toString(reader.error().code));
}

const speclab::Register roundTrip{"A recording is read back bit for bit", "recording,unit", [] {
    return speclab::Test("REC-ROUNDTRIP-001")
        .Then("the description, the frames and the end of the stream are those that were written", [] {
            const TempFile file{"roundtrip.wbrec"};
            const FrameGeometry geometry{5, 3};
            writeRecording(file.path(), geometry, 4);

            auto reader = RecordingReader::open(file.path());
            Assertions::require(reader.has_value(), "the recording must open");
            const StreamDescription& read = reader->description();
            Assertions::assertEqual("spec stream", read.name);
            Assertions::assertTrue(read.geometry == geometry, "geometry");
            Assertions::assertTrue(read.modality == Modality::Ultrasound, "modality");
            Assertions::assertTrue(read.provenance == Provenance::Replayed, "a recording read back is replayed");
            Assertions::assertTrue(read.origin == Provenance::Simulated, "the origin of the data is kept");
            Assertions::assertEqual(25.0, read.framesPerSecond);

            for (std::uint64_t i = 0; i < 4; ++i) {
                const auto frame = reader->next();
                Assertions::require(frame.has_value(), "frame {} must be read", i);
                const Frame expected = patternFrame(geometry, i);
                Assertions::assertEqual(expected.sequence(), frame->sequence());
                Assertions::assertTrue(expected.time() == frame->time(), "time");
                Assertions::assertTrue(std::ranges::equal(expected.pixels(), frame->pixels()), "pixels, bit for bit");
            }
            const auto end = reader->next();
            Assertions::require(!end.has_value(), "there is no fifth frame");
            Assertions::assertTrue(end.error().code == ErrorCode::EndOfStream, "EndOfStream");
        })
        .Execute();
}};

const speclab::Register layoutIsFixed{"The layout of a recording does not depend on the machine", "recording,unit", [] {
    return speclab::Test("REC-LAYOUT-001")
        .Then("the header and the first frame are the documented little-endian bytes", [] {
            const TempFile file{"layout.wbrec"};
            writeRecording(file.path(), {2, 1}, 1);
            const std::string bytes = readFile(file.path());
            // 32 fixed bytes, the 11 bytes of "spec stream", then 16 + 2 * 4 bytes for the frame.
            Assertions::assertEqual(32 + 11 + 24, bytes.size());
            Assertions::assertEqual("WBREC001", bytes.substr(0, 8));
            Assertions::assertEqual(std::string{"\x02\x00\x00\x00\x01\x00\x00\x00", 8}, bytes.substr(8, 8));
            Assertions::assertEqual(std::string{"\x01\x02\x00\x00", 4}, bytes.substr(16, 4)); // ultrasound, simulated
            // 25.0 as a binary64 is 0x4039000000000000.
            Assertions::assertEqual(std::string{"\x00\x00\x00\x00\x00\x00\x39\x40", 8}, bytes.substr(20, 8));
            Assertions::assertEqual(std::string{"\x0B\x00\x00\x00", 4}, bytes.substr(28, 4));
            // Second pixel of frame 0: (1 * 7) % 101 / 100 = 0.07f = 0x3D8F5C29.
            Assertions::assertEqual(std::string{"\x29\x5C\x8F\x3D", 4}, bytes.substr(32 + 11 + 16 + 4, 4));
        })
        .Execute();
}};

const speclab::Register refusesForeignFile{"A file that is not a recording is refused", "recording,robustness", [] {
    return speclab::Test("REC-REFUSE-001")
        .Then("an empty file, a short file and a wrong signature are Format errors", [] {
            const TempFile file{"foreign.wbrec"};
            writeFile(file.path(), "");
            requireFormatError(file.path(), "an empty file");
            writeFile(file.path(), "WBREC001");
            requireFormatError(file.path(), "a file that ends after the signature");
            writeFile(file.path(), std::string(64, 'x'));
            requireFormatError(file.path(), "a file with another signature");
        })
        .Execute();
}};

const speclab::Register refusesHostileHeader{"A header that asks for too much is refused before any allocation", "recording,robustness", [] {
    return speclab::Test("REC-REFUSE-002")
        .Then("an oversized geometry, an unknown modality, a replayed origin, a bad rate and a long name are Format errors", [] {
            const TempFile file{"hostile.wbrec"};
            writeRecording(file.path(), {2, 2}, 1);
            const std::string sound = readFile(file.path());

            std::string bytes = sound;
            bytes.replace(8, 4, std::string{"\xFF\xFF\xFF\xFF", 4});
            writeFile(file.path(), bytes);
            requireFormatError(file.path(), "a width of 4294967295");

            bytes = sound;
            bytes[16] = '\x7F';
            writeFile(file.path(), bytes);
            requireFormatError(file.path(), "an unknown modality");

            bytes = sound;
            bytes[17] = '\x03';
            writeFile(file.path(), bytes);
            requireFormatError(file.path(), "an origin that says 'replayed'");

            bytes = sound;
            bytes.replace(20, 8, std::string{"\x00\x00\x00\x00\x00\x00\xF8\x7F", 8}); // NaN
            writeFile(file.path(), bytes);
            requireFormatError(file.path(), "a frame rate that is not a number");

            bytes = sound;
            bytes.replace(28, 4, std::string{"\xFF\xFF\xFF\x7F", 4});
            writeFile(file.path(), bytes);
            requireFormatError(file.path(), "a name of two gigabytes");
        })
        .Execute();
}};

const speclab::Register reportsTruncatedFrame{"A recording cut in the middle of a frame is an error, not an end", "recording,robustness", [] {
    return speclab::Test("REC-REFUSE-003")
        .Then("the complete frames are read, then the cut one gives Format", [] {
            const TempFile file{"truncated.wbrec"};
            writeRecording(file.path(), {4, 4}, 2);
            const std::string sound = readFile(file.path());
            writeFile(file.path(), std::string_view{sound}.substr(0, sound.size() - 5));

            auto reader = RecordingReader::open(file.path());
            Assertions::require(reader.has_value(), "the header is intact, so the recording opens");
            Assertions::require(reader->next().has_value(), "the first frame is complete");
            const auto cut = reader->next();
            Assertions::require(!cut.has_value(), "the second frame is cut short");
            Assertions::assertTrue(cut.error().code == ErrorCode::Format, "Format, not EndOfStream");
        })
        .Execute();
}};

const speclab::Register refusesWrongInput{"The writer refuses what a recording cannot hold", "recording,unit", [] {
    return speclab::Test("REC-WRITE-001")
        .Then("a replayed origin, a long name and a frame of another geometry are refused", [] {
            const TempFile file{"writer.wbrec"};
            StreamDescription replayed = description({2, 2});
            replayed.origin = Provenance::Replayed;
            Assertions::assertTrue(!RecordingWriter::create(file.path(), replayed).has_value(), "replayed origin");

            StreamDescription longName = description({2, 2});
            longName.name.assign(257, 'n');
            Assertions::assertTrue(!RecordingWriter::create(file.path(), longName).has_value(), "257-byte name");

            auto writer = RecordingWriter::create(file.path(), description({2, 2}));
            Assertions::require(writer.has_value(), "a sound description must be accepted");
            const auto mismatch = writer->write(patternFrame({3, 2}, 0));
            Assertions::require(!mismatch.has_value(), "a 3x2 frame does not fit a 2x2 recording");
            Assertions::assertTrue(mismatch.error().code == ErrorCode::ShapeMismatch, "ShapeMismatch");
            Assertions::assertEqual(0, writer->frameCount());
        })
        .Execute();
}};

} // namespace
