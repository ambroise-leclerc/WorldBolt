// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/recording
// Role: scenarios for worldbolt.recording: what is written is read back bit for bit, with the
//       action of each frame when the recording carries actions; a file of the first version is
//       still read; and a file that is not a sound recording is refused instead of being believed.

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
            .framesPerSecond = 25.0,
            .metresPerColumn = 0.5};
}

/// The action that led to frame `sequence` of a recording with actions: a number that no two
/// frames share, and that a 64-bit float holds exactly.
Action patternAction(std::uint64_t sequence) { return {.probeLateralMetres = -0.25 + 0.125 * static_cast<double>(sequence)}; }

Frame patternFrame(FrameGeometry geometry, std::uint64_t sequence) {
    auto frame = Frame::create(geometry, sequence, Timestamp{std::chrono::milliseconds{40} * sequence});
    Assertions::require(frame.has_value(), "the pattern frame must be creatable");
    const auto pixels = frame->pixels();
    for (std::size_t i = 0; i < pixels.size(); ++i) {
        pixels[i] = static_cast<float>((i * 7 + sequence * 13) % 101) / 100.0F;
    }
    return *frame;
}

void writeRecording(const std::filesystem::path& path, FrameGeometry geometry, std::uint64_t frames, bool withActions = false) {
    auto writer = RecordingWriter::create(path, description(geometry), withActions);
    Assertions::require(writer.has_value(), "the recording must be creatable");
    for (std::uint64_t i = 0; i < frames; ++i) {
        const Action action = patternAction(i);
        Assertions::require(writer->write(patternFrame(geometry, i), withActions ? &action : nullptr).has_value(), "frame {} must be written", i);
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
            Assertions::assertEqual(0.5, read.metresPerColumn);
            Assertions::assertTrue(reader->version() == 2 && !reader->carriesActions(), "it is of version 2, and carries no action");

            // What a camera saw stays that, and real.
            const TempFile seen{"seen.wbrec"};
            StreamDescription ofCamera = description(geometry);
            ofCamera.modality = Modality::Camera;
            ofCamera.provenance = ofCamera.origin = Provenance::Real;
            auto writer = RecordingWriter::create(seen.path(), ofCamera, false);
            Assertions::require(writer.has_value() && writer->write(patternFrame(geometry, 0), nullptr).has_value() && writer->close().has_value(), "it is recorded");
            const auto kept = RecordingReader::open(seen.path());
            Assertions::assertTrue(kept.has_value() && kept->description().modality == Modality::Camera && kept->description().origin == Provenance::Real && readFile(seen.path())[16] == 5,
                                   "the modality of a camera is 5 in the format, and its data is real");

            for (std::uint64_t i = 0; i < 4; ++i) {
                const auto frame = reader->next();
                Assertions::require(frame.has_value(), "frame {} must be read", i);
                const Frame expected = patternFrame(geometry, i);
                Assertions::assertEqual(expected.sequence(), frame->sequence());
                Assertions::assertTrue(expected.time() == frame->time(), "time");
                Assertions::assertTrue(std::ranges::equal(expected.pixels(), frame->pixels()), "pixels, bit for bit");
                Assertions::assertTrue(!reader->actionOfLast().has_value(), "a recording without actions gives none");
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
            // 40 fixed bytes, the 11 bytes of "spec stream", then 24 + 2 * 4 bytes for the frame.
            Assertions::assertEqual(40 + 11 + 32, bytes.size());
            Assertions::assertEqual("WBREC002", bytes.substr(0, 8));
            Assertions::assertEqual(std::string{"\x02\x00\x00\x00\x01\x00\x00\x00", 8}, bytes.substr(8, 8));
            Assertions::assertEqual(std::string{"\x01\x02\x00\x00", 4}, bytes.substr(16, 4)); // ultrasound, simulated, no flag
            // 25.0 as a binary64 is 0x4039000000000000, and 0.5 is 0x3FE0000000000000.
            Assertions::assertEqual(std::string{"\x00\x00\x00\x00\x00\x00\x39\x40", 8}, bytes.substr(20, 8));
            Assertions::assertEqual(std::string{"\x00\x00\x00\x00\x00\x00\xE0\x3F", 8}, bytes.substr(28, 8));
            Assertions::assertEqual(std::string{"\x0B\x00\x00\x00", 4}, bytes.substr(36, 4));
            Assertions::assertEqual("spec stream", bytes.substr(40, 11));
            // The frame: its sequence, its time, an action of zero, since nothing told one, then its pixels.
            Assertions::assertEqual(std::string(24, '\0'), bytes.substr(51, 24));
            // Second pixel of frame 0: (1 * 7) % 101 / 100 = 0.07f = 0x3D8F5C29.
            Assertions::assertEqual(std::string{"\x29\x5C\x8F\x3D", 4}, bytes.substr(40 + 11 + 24 + 4, 4));

            // With actions: the first flag is set, and each frame holds its action. -0.25 is 0xBFD0000000000000.
            writeRecording(file.path(), {2, 1}, 1, true);
            const std::string told = readFile(file.path());
            Assertions::assertEqual(bytes.size(), told.size());
            Assertions::assertEqual(std::string{"\x01\x02\x01\x00", 4}, told.substr(16, 4));
            Assertions::assertEqual(std::string{"\x00\x00\x00\x00\x00\x00\xD0\xBF", 8}, told.substr(51 + 16, 8));
            Assertions::assertEqual(bytes.substr(0, 18), told.substr(0, 18));
            Assertions::assertEqual(bytes.substr(20, 47), told.substr(20, 47));
            Assertions::assertEqual(bytes.substr(75), told.substr(75));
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
            requireFormatError(file.path(), "a file of the first version that ends after the signature");
            writeFile(file.path(), "WBREC002");
            requireFormatError(file.path(), "a file that ends after the signature");
            writeFile(file.path(), std::string{"WBREC003"} + std::string(64, '\0'));
            requireFormatError(file.path(), "a version that does not exist");
            writeFile(file.path(), std::string(64, 'x'));
            requireFormatError(file.path(), "a file with another signature");
        })
        .Execute();
}};

const speclab::Register refusesHostileHeader{"A header that asks for too much is refused before any allocation", "recording,robustness", [] {
    return speclab::Test("REC-REFUSE-002")
        .Then("an oversized geometry, an unknown modality, a replayed origin, an unknown flag, a bad rate, a bad width of a column and a long name are Format errors", [] {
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

            for (const auto& [at, flag] : {std::pair{18, '\x02'}, std::pair{19, '\x01'}}) {
                bytes = sound;
                bytes[static_cast<std::size_t>(at)] = flag;
                writeFile(file.path(), bytes);
                requireFormatError(file.path(), "a flag this version does not know");
            }

            bytes = sound;
            bytes.replace(28, 8, std::string{"\x00\x00\x00\x00\x00\x00\xF8\x7F", 8}); // NaN
            writeFile(file.path(), bytes);
            requireFormatError(file.path(), "a width of a column that is not a number");

            bytes = sound;
            bytes.replace(28, 8, std::string{"\x00\x00\x00\x00\x00\x00\xE0\xBF", 8}); // -0.5
            writeFile(file.path(), bytes);
            requireFormatError(file.path(), "a negative width of a column");

            bytes = sound;
            bytes.replace(36, 4, std::string{"\xFF\xFF\xFF\x7F", 4});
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

const speclab::Register keepsActions{"A recording keeps the action that led to each frame", "recording,unit", [] {
    return speclab::Test("REC-ACTION-001")
        .Then("the actions are read back bit for bit with their frames, and one that is not a number is a Format error", [] {
            const TempFile file{"actions.wbrec"};
            const FrameGeometry geometry{5, 3};
            writeRecording(file.path(), geometry, 4, true);
            auto reader = RecordingReader::open(file.path());
            Assertions::require(reader.has_value(), "the recording must open");
            Assertions::assertTrue(reader->carriesActions() && reader->version() == 2, "it says that it carries actions");
            Assertions::assertTrue(!reader->actionOfLast().has_value(), "before the first frame there is no action");
            for (std::uint64_t i = 0; i < 4; ++i) {
                const auto frame = reader->next();
                Assertions::require(frame.has_value(), "frame {} must be read", i);
                Assertions::assertTrue(std::ranges::equal(patternFrame(geometry, i).pixels(), frame->pixels()), "pixels, bit for bit");
                Assertions::require(reader->actionOfLast().has_value(), "frame {} has its action", i);
                Assertions::assertEqual(patternAction(i).probeLateralMetres, reader->actionOfLast()->probeLateralMetres);
            }
            Assertions::assertTrue(!reader->next().has_value(), "there is no fifth frame");

            // The action of the second frame made not a number: the first frame is read, the second is refused.
            std::string bytes = readFile(file.path());
            const std::size_t frameBytes = 24 + geometry.pixelCount() * 4;
            bytes.replace(40 + 11 + frameBytes + 16, 8, std::string{"\x00\x00\x00\x00\x00\x00\xF8\x7F", 8});
            writeFile(file.path(), bytes);
            auto damaged = RecordingReader::open(file.path());
            Assertions::require(damaged.has_value() && damaged->next().has_value(), "the first frame is sound");
            const auto refused = damaged->next();
            Assertions::require(!refused.has_value() && refused.error().code == ErrorCode::Format, "an action that is not a number is a Format error");
        })
        .Execute();
}};

const speclab::Register readsTheFirstVersion{"A recording of the first version is still read", "recording,unit", [] {
    return speclab::Test("REC-V1-001")
        .Then("its description and its frames are read as they were written, and it says neither what a column covers nor what was done", [] {
            // A file of version 1, byte by byte as its layout was documented: 32 fixed bytes, the name, then for each
            // frame 16 bytes and its pixels.
            const FrameGeometry geometry{2, 1};
            std::string bytes{"WBREC001"};
            bytes += std::string{"\x02\x00\x00\x00\x01\x00\x00\x00", 8};
            bytes += std::string{"\x01\x02\x00\x00", 4};                         // ultrasound, simulated, two reserved bytes
            bytes += std::string{"\x00\x00\x00\x00\x00\x00\x39\x40", 8};     // 25 frames a second
            bytes += std::string{"\x03\x00\x00\x00", 4} + "old";
            for (std::uint64_t i = 0; i < 2; ++i) {
                bytes += std::string(1, static_cast<char>(i)) + std::string(7, '\0'); // sequence
                bytes += std::string(8, '\0');                                          // time
                bytes += i == 0 ? std::string{"\x00\x00\x00\x00\x29\x5C\x8F\x3D", 8}   // 0 and 0.07
                                : std::string{"\x00\x00\x80\x3F\x00\x00\x00\x3F", 8}; // 1 and 0.5
            }
            const TempFile file{"version1.wbrec"};
            writeFile(file.path(), bytes);
            auto reader = RecordingReader::open(file.path());
            Assertions::require(reader.has_value(), "a recording of the first version must open: {}", reader ? "" : reader.error().message);
            Assertions::assertTrue(reader->version() == 1 && !reader->carriesActions(), "it is of version 1, and carries no action");
            Assertions::assertEqual("old", reader->description().name);
            Assertions::assertTrue(reader->description().geometry == geometry && reader->description().origin == Provenance::Simulated, "its description is read");
            Assertions::assertEqual(25.0, reader->description().framesPerSecond);
            Assertions::assertEqual(0.0, reader->description().metresPerColumn);
            const auto first = reader->next();
            const auto second = reader->next();
            Assertions::require(first.has_value() && second.has_value(), "both frames are read");
            Assertions::assertTrue(first->at(0, 0) == 0.0F && first->at(1, 0) == 0.07F && second->at(0, 0) == 1.0F && second->at(1, 0) == 0.5F, "pixels, bit for bit");
            Assertions::assertTrue(second->sequence() == 1 && !reader->actionOfLast().has_value(), "the second frame is the second, and nothing says what was done");
            const auto end = reader->next();
            Assertions::assertTrue(!end.has_value() && end.error().code == ErrorCode::EndOfStream, "then the stream ends");
            // Two reserved bytes that are not zero are not looked at in version 1, as when it was the only one.
            bytes[18] = '\x07';
            writeFile(file.path(), bytes);
            Assertions::assertTrue(RecordingReader::open(file.path()).has_value(), "the reserved bytes of version 1 are not looked at");
            // Cut in a frame, it is a Format error as in version 2.
            writeFile(file.path(), std::string_view{bytes}.substr(0, bytes.size() - 3));
            auto cut = RecordingReader::open(file.path());
            Assertions::require(cut.has_value() && cut->next().has_value(), "the first frame is whole");
            const auto short_ = cut->next();
            Assertions::assertTrue(!short_.has_value() && short_.error().code == ErrorCode::Format, "a frame cut short is a Format error");
        })
        .Execute();
}};

const speclab::Register refusesWrongInput{"The writer refuses what a recording cannot hold", "recording,unit", [] {
    return speclab::Test("REC-WRITE-001")
        .Then("a replayed origin, a long name, a width of a column that is not one, a frame of another geometry and an action it cannot keep are refused", [] {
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

            StreamDescription badColumn = description({2, 2});
            badColumn.metresPerColumn = -1.0;
            Assertions::assertTrue(!RecordingWriter::create(file.path(), badColumn).has_value(), "a negative width of a column");
            badColumn.metresPerColumn = std::numeric_limits<double>::infinity();
            Assertions::assertTrue(!RecordingWriter::create(file.path(), badColumn).has_value(), "an infinite width of a column");

            // An action given to a recording made without actions would be lost without a word: it is refused.
            const Action action{.probeLateralMetres = 0.001};
            const auto lost = writer->write(patternFrame({2, 2}, 0), &action);
            Assertions::require(!lost.has_value() && lost.error().code == ErrorCode::InvalidArgument, "an action for a recording without actions is refused");
            auto telling = RecordingWriter::create(file.path(), description({2, 2}), true);
            Assertions::require(telling.has_value() && telling->carriesActions(), "a recording with actions must be creatable");
            const Action notANumber{.probeLateralMetres = std::numeric_limits<double>::quiet_NaN()};
            Assertions::assertTrue(!telling->write(patternFrame({2, 2}, 0), &notANumber).has_value(), "an action that is not a number is refused");
            // A frame without its action would be written as a probe that stayed still: it is refused too.
            const auto invented = telling->write(patternFrame({2, 2}, 0));
            Assertions::require(!invented.has_value() && invented.error().code == ErrorCode::InvalidArgument, "a frame without its action is refused by a recording with actions");
            Assertions::assertEqual(0, telling->frameCount());

            // Asked to create its file only if it is new, the writer leaves what is there as it is: a file, or a link that leads nowhere.
            const TempFile kept{"kept.wbrec"};
            {
                std::ofstream there{kept.path(), std::ios::binary};
                there << "what was there";
            }
            const auto refused = RecordingWriter::create(kept.path(), description({2, 2}), false, true);
            Assertions::require(!refused.has_value() && refused.error().code == ErrorCode::Io && refused.error().message.contains("a recording is not written over"),
                                "a file that exists is not written over");
            {
                std::ifstream still{kept.path(), std::ios::binary};
                const std::string text{std::istreambuf_iterator<char>{still}, std::istreambuf_iterator<char>{}};
                Assertions::assertEqual(std::string{"what was there"}, text);
            }
            std::filesystem::remove(kept.path());
            std::error_code noLink;
            std::filesystem::create_symlink(kept.path().string() + ".elsewhere", kept.path(), noLink);
            if (!noLink) {
                Assertions::assertTrue(!RecordingWriter::create(kept.path(), description({2, 2}), false, true).has_value() && std::filesystem::is_symlink(kept.path()) &&
                                           !std::filesystem::exists(kept.path().string() + ".elsewhere"),
                                       "a link that leads nowhere is not written through");
                std::filesystem::remove(kept.path());
            }
            auto fresh = RecordingWriter::create(kept.path(), description({2, 2}), false, true);
            Assertions::require(fresh.has_value() && fresh->write(patternFrame({2, 2}, 0)).has_value() && fresh->close().has_value(), "a name nothing has is taken, and written");
        })
        .Execute();
}};

const speclab::Register termsStay{"A recording keeps the terms under which its data may be used", "recording,unit", [] {
    return speclab::Test("REC-TERMS-001")
        .Then("the terms of a stream are read back as they were stated, in a file of version 3 that differs by nothing else; a recording of its replay keeps them; terms that cannot be told are neither written nor read", [] {
            const std::map<std::string, std::string, std::less<>> terms{
                {"licence", "CC BY-NC-SA 4.0"}, {"licence_from", "Test loops v1.2"}, {"licence_limits", "non-commercial, share-alike"}, {"licence_read", "2026-12-25"}};
            const TempFile stated{"terms.wbrec"};
            const TempFile plain{"no-terms.wbrec"};
            const TempFile again{"terms-again.wbrec"};
            const auto writeOne = [](const std::filesystem::path& path, const StreamDescription& of) {
                auto writer = RecordingWriter::create(path, of);
                Assertions::require(writer.has_value(), "the recording must be created: {}", writer ? "" : writer.error().message);
                Assertions::require(writer->write(patternFrame({2, 1}, 0)).has_value() && writer->close().has_value(), "a frame is written");
            };
            StreamDescription with = description({2, 1});
            with.terms = terms;
            writeOne(stated.path(), with);
            writeOne(plain.path(), description({2, 1}));

            auto reader = RecordingReader::open(stated.path());
            Assertions::require(reader.has_value() && reader->version() == 3 && reader->description().terms == terms, "the terms are those that were stated");
            const auto frame = reader->next();
            Assertions::assertTrue(frame.has_value() && std::ranges::equal(frame->pixels(), patternFrame({2, 1}, 0).pixels()), "and the frames follow them");
            // Recorded again from its replay: a copy does not lose them.
            writeOne(again.path(), reader->description());
            Assertions::assertTrue(readFile(again.path()) == readFile(stated.path()), "the recording of a replay is under the same terms");

            const std::string text = "licence\tCC BY-NC-SA 4.0\nlicence_from\tTest loops v1.2\nlicence_limits\tnon-commercial, share-alike\nlicence_read\t2026-12-25\n";
            const std::string bytes = readFile(stated.path());
            const std::string without = readFile(plain.path());
            const std::string length{static_cast<char>(text.size()), '\0', '\0', '\0'};
            Assertions::assertTrue(without.starts_with("WBREC002") && bytes == "WBREC003" + without.substr(8, 43) + length + text + without.substr(51),
                                   "a stream without terms is written as before; with them, they follow the name");

            // What cannot be told is not written...
            StreamDescription wrong = with;
            wrong.terms = {{"licence_limits", "non-commercial"}};
            const TempFile never{"terms-never.wbrec"};
            Assertions::assertTrue(!RecordingWriter::create(never.path(), wrong).has_value() && !std::filesystem::exists(never.path()), "limits without a licence make no recording");
            // ...and not read.
            const auto holding = [&](const std::string& lines, std::uint32_t declared) {
                std::string changed = "WBREC003" + without.substr(8, 43);
                for (int shift = 0; shift < 32; shift += 8) {
                    changed.push_back(static_cast<char>((declared >> shift) & 0xFFU));
                }
                writeFile(stated.path(), changed + lines + without.substr(51));
            };
            const auto refused = [&](const std::string& lines, std::string_view what) {
                holding(lines, static_cast<std::uint32_t>(lines.size()));
                requireFormatError(stated.path(), what);
            };
            refused("", "a version 3 without terms");
            refused("licence CC0\n", "a line without its key");
            refused("licence\tCC0", "a line without its end");
            refused("licence\tCC0\nlicence\tCC BY 4.0\n", "a licence said twice");
            refused("licence_limits\tnon-commercial\n", "limits without a licence");
            refused("note\tnothing\n", "lines that state no licence");
            holding("licence\tCC0\n", 0xFFFFFFFFU);
            requireFormatError(stated.path(), "terms of four gigabytes");
            holding("licence\tCC0\n", 1400);
            requireFormatError(stated.path(), "terms cut short");
        })
        .Execute();
}};

} // namespace
