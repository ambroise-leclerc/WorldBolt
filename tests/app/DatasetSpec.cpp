// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/app
// Role: scenarios for a published set brought into the workshop: that its manifest is read
//       whole or not at all, that no file is taken for another, and that a recording made from
//       a set says which set it is of. Every file is built here: no published set is used.

import std;
import speclab;
import worldbolt.core;
import worldbolt.sources;
import worldbolt.sources.metaimage;
import worldbolt.app.dataset;

#include "../TempFile.hpp"
#include "../sources/PngBytes.hpp"

namespace {

using namespace worldbolt;
using namespace worldbolt::app;
using speclab::core::Assertions;
using worldbolt::test::TempFile;

/// A set whose every word is chosen.
Dataset chosen() {
    return {.name = "Test loops",
            .version = "v1.2",
            .address = "https://example.org/sets/test-loops",
            .licence = "CC BY 4.0",
            .read = "2026-12-25",
            .origin = Provenance::Real,
            .files = {{.path = "loops/first.mha", .sha256 = std::string(64, 'a'), .modality = Modality::Ultrasound},
                      {.path = "second.mha", .sha256 = std::string(64, 'b'), .modality = Modality::Unknown}}};
}

const speclab::Register manifestIsReadWhole{"The manifest of a set is read whole, or not at all", "app,unit", [] {
    return speclab::Test("APP-DATA-001")
        .Then("what was written is what is read; a manifest cut short, with a path that leaves its folder, a digest that is none, a word said twice or missing, or a count that does not hold is refused with the reason", [] {
            const Dataset set = chosen();
            const std::string text = encodeDataset(set);
            Assertions::assertTrue(text.starts_with("WBDATASET 1\nn\tTest loops\nv\tv1.2\nu\thttps://example.org/sets/test-loops\nl\tCC BY 4.0\nr\t2026-12-25\no\treal\nf\tloops/first.mha\t") &&
                                       text.ends_with("\tunknown\nz\t9\n"),
                                   std::format("a manifest is text, a line for each thing: {}", text));
            const auto read = parseDataset(text);
            Assertions::require(read.has_value() && *read == set, "what was written is what is read: {}", read ? "" : read.error().message);
            // What the licence limits, when the manifest says it, in the words of the terms of weights (ADR-022).
            Dataset limited = set;
            limited.limits = "attribution, non-commercial";
            const auto told = parseDataset(encodeDataset(limited));
            Assertions::require(told.has_value() && *told == limited && encodeDataset(limited).ends_with("z\t10\n"), "the limits of the licence are read: {}", told ? "" : told.error().message);
            // The name of the stream of a recording: its set, its version, its file and its licence, in what a recording keeps of a name.
            Assertions::assertEqual(std::string{"Test loops v1.2, first.mha; licence as stated: CC BY 4.0; frames as stored (orientation and spacing not applied)"},
                                    streamNameOf(set, sequencesOf(set)->front()));
            Dataset longest = set;
            longest.name = std::string(longestSetWord, 'n');
            longest.version = std::string(longestSetWord, 'v');
            longest.licence = std::string(longestSetWord, 'l');
            longest.files[0].path = "a/" + std::string(longestSetWord, 'f');
            Assertions::assertTrue(parseDataset(encodeDataset(longest)).has_value() && streamNameOf(longest, sequencesOf(longest)->front()).size() <= 256,
                                   "the longest words a manifest may hold still make a name a recording keeps whole");

            const auto refused = [](std::string_view manifest, std::string_view said) {
                const auto result = parseDataset(manifest);
                Assertions::require(!result.has_value() && result.error().code == ErrorCode::Format && result.error().message.contains(said),
                                    "a manifest is refused with '{}', not accepted or refused with '{}'", said, result ? "nothing" : result.error().message);
            };
            const auto with = [&](std::string_view was, std::string_view now) {
                std::string changed = text;
                const std::size_t at = changed.find(was);
                Assertions::require(at != std::string::npos, "the manifest holds '{}'", was);
                changed.replace(at, was.size(), now);
                return changed;
            };
            refused(text.substr(0, text.size() - 3), "cut short");
            refused(text.substr(0, text.rfind("z\t")), "no last line");
            refused(with("WBDATASET 1", "WBDATASET 2"), "not the manifest of a set of the workshop, version 1");
            refused(with("z\t9", "z\t8"), "does not hold the lines it says it holds");
            refused(text + "f\tthird.mha\t" + std::string(64, 'c') + "\tunknown\n", "goes on after its last line");
            refused(with("f\tloops/first.mha", "f\t../first.mha"), "not a path inside the folder of the set");
            refused(with("f\tloops/first.mha", "f\t/etc/first.mha"), "not a path inside the folder of the set");
            refused(with("f\tloops/first.mha", "f\tloops/../../first.mha"), "not a path inside the folder of the set");
            refused(with(std::string(64, 'a'), std::string(63, 'a')), "the SHA-256 of a file is 64 digits");
            refused(with(std::string(64, 'a'), std::string(63, 'a') + "G"), "the SHA-256 of a file is 64 digits");
            refused(with("\tultrasound\n", "\tsonar\n"), "is not a modality the workshop names");
            refused(with("o\treal", "o\treplayed"), "is not real, simulated or synthetic");
            refused(with("l\tCC BY 4.0\n", "l\tCC BY 4.0\nl\tCC0\n"), "says its licence a second time");
            refused(with("l\tCC BY 4.0\n", "l\t\n"), "its licence is one field of 1 to 40 bytes");
            refused(with("l\tCC BY 4.0\n", "l\t" + std::string(41, 'x') + "\n"), "its licence is one field of 1 to 40 bytes");
            {
                // Without its licence, and with the count of its lines right: what it does not say is named.
                std::string unlicensed = with("l\tCC BY 4.0\n", "");
                unlicensed.replace(unlicensed.find("z\t9"), 3, "z\t8");
                refused(unlicensed, "does not say its licence");
            }
            refused(with("f\tsecond.mha", "f\tloops/first.mha"), "a second time");
            limited.limits = "none, non-commercial";
            refused(encodeDataset(limited), "its licence limits nothing, and what it limits");
            refused(with("f\tsecond.mha\t" + std::string(64, 'b') + "\tunknown\n", "q\tsomething\n"), "is not one of its kinds");
            refused("WBDATASET 1\nn\tA\nv\t1\nu\thttps://example.org\nl\tCC0\nr\t2026-12-25\no\treal\nz\t7\n", "names no file");
            refused("", "no last line");
            Assertions::assertTrue(!readDataset("/nonexistent/none.wbset").has_value(), "a manifest that does not exist is not a set");
        })
        .Execute();
}};

/// Writes a MetaImage sequence of `frames` frames of 4 x 2, 16-bit, whose values start at `first`.
void writeSequence(const std::filesystem::path& path, std::size_t frames, std::uint16_t first) {
    std::ofstream file{path, std::ios::binary};
    const std::string header = std::format("ObjectType = Image\nNDims = 3\nDimSize = 4 2 {}\nElementType = MET_USHORT\nBinaryData = True\nBinaryDataByteOrderMSB = False\n"
                                           "CompressedData = False\nElementSpacing = 0.2 0.2 1\nElementDataFile = LOCAL\n",
                                           frames);
    file.write(header.data(), static_cast<std::streamsize>(header.size()));
    for (std::size_t i = 0; i < frames * 8; ++i) {
        const auto value = static_cast<std::uint16_t>(first + 10 * i);
        file.put(static_cast<char>(value & 0xFFU));
        file.put(static_cast<char>(value >> 8));
    }
    Assertions::require(file.good(), "the test file must be written");
}

std::string textOf(const std::filesystem::path& path) {
    std::ifstream file{path, std::ios::binary};
    return {std::istreambuf_iterator<char>{file}, std::istreambuf_iterator<char>{}};
}

const speclab::Register folderIsDescribed{"The manifest of a set is written from the files of its folder", "app,integration", [] {
    return speclab::Test("APP-DATA-003")
        .Then("it names every sequence under the folder in the order of their paths, each with its digest, says what whoever writes it stated, and is one the import takes; what is not a sequence, a link, and what begins with a dot are left out and given back; a sequence that cannot be read, two that would make one recording, a word a manifest cannot hold and a manifest that exists stop it with nothing written", [] {
            const TempFile folder{"described-set"};
            const TempFile manifest{"described.wbset"};
            const TempFile into{"described-into"};
            for (const TempFile* each : {&folder, &manifest, &into}) {
                std::filesystem::remove_all(each->path());
            }
            std::filesystem::create_directories(folder.path() / "b");
            std::filesystem::create_directories(folder.path() / ".hidden");
            writeSequence(folder.path() / "b" / "first.mha", 3, 100);
            writeSequence(folder.path() / "a.mha", 2, 5000);
            writeSequence(folder.path() / ".hidden" / "inside.mha", 1, 0);
            std::ofstream{folder.path() / "b" / "._first.mha"} << "what an archive made on another system adds";
            std::ofstream{folder.path() / "README.txt"} << "what the set is";
            std::filesystem::create_symlink(folder.path() / "a.mha", folder.path() / "link.mha");

            Dataset stated = chosen();
            stated.limits = "attribution";
            stated.files.clear();
            const auto described = writeManifest(stated, Modality::Ultrasound, folder.path(), manifest.path());
            Assertions::require(described.has_value(), "the folder must be described: {}", described ? "" : described.error().message);
            const auto read = readDataset(manifest.path());
            Assertions::require(read.has_value() && *read == described->set, "what is written is a manifest: {}", read ? "" : read.error().message);
            Dataset expected = stated;
            expected.files = {{.path = "a.mha", .sha256 = *digestOf(folder.path() / "a.mha"), .modality = Modality::Ultrasound},
                              {.path = "b/first.mha", .sha256 = *digestOf(folder.path() / "b" / "first.mha"), .modality = Modality::Ultrasound}};
            Assertions::assertTrue(*read == expected, "it says what was stated, and names each sequence with its digest");
            Assertions::assertTrue(described->left == std::vector<std::string>{".hidden/", "README.txt", "b/._first.mha", "link.mha"}, "what is left out is given back");
            std::ostringstream quiet;
            const auto imported = importDataset(*read, folder.path(), into.path(), quiet);
            Assertions::require(imported.has_value() && imported->size() == 2, "and the import takes it: {}", imported ? "" : imported.error().message);

            const std::string before = textOf(manifest.path());
            const auto again = writeManifest(stated, Modality::Ultrasound, folder.path(), manifest.path());
            Assertions::assertTrue(!again.has_value() && again.error().message.contains("is not written over") && textOf(manifest.path()) == before, "a manifest that exists is left as it is");
            std::filesystem::remove(manifest.path());
            const auto refused = [&](const Dataset& words, const std::filesystem::path& from, std::string_view said) {
                const auto result = writeManifest(words, Modality::Ultrasound, from, manifest.path());
                Assertions::require(!result.has_value() && result.error().message.contains(said) && !std::filesystem::exists(manifest.path()), "it is refused with '{}', not with '{}'", said,
                                    result ? "nothing" : result.error().message);
            };
            Dataset wrong = stated;
            wrong.licence = "CC BY 4.0\nl\tCC0";
            refused(wrong, folder.path(), "licence");
            wrong = stated;
            wrong.name = "";
            refused(wrong, folder.path(), "the name of the set is one field");
            wrong = stated;
            wrong.limits = "none, non-commercial";
            refused(wrong, folder.path(), "its licence limits nothing, and what it limits");
            refused(stated, folder.path() / "none", "cannot be read as a folder");
            writeSequence(folder.path() / "b" / "a.mha", 1, 0);
            refused(stated, folder.path(), "'a.mha' and 'b/a.mha' would make one recording");
            std::filesystem::remove(folder.path() / "b" / "a.mha");
            std::ofstream{folder.path() / "b" / "broken.mha"} << "ObjectType = Image\n";
            refused(stated, folder.path(), "broken.mha' ends before its header");
            std::filesystem::remove_all(folder.path() / "b");
            std::filesystem::remove(folder.path() / "a.mha");
            refused(stated, folder.path(), "holds no MetaImage sequence");
        })
        .Execute();
}};

const speclab::Register setBecomesRecordings{"A set is imported as recordings that say which set they are of, or not at all", "app,integration", [] {
    return speclab::Test("APP-DATA-002")
        .Then("every file is checked against its digest before anything is written; each sequence becomes a recording whose stream names its set, its version and its licence, whose data keeps its origin, and whose frames are those of the file; an index says what each was made from and what was lost; a file that is not the one the manifest states, a missing one, and anything that exists stop the import with nothing kept", [] {
            const TempFile fetched{"fetched-set"};
            const TempFile into{"imported-set"};
            std::filesystem::remove_all(fetched.path());
            std::filesystem::remove_all(into.path());
            std::filesystem::create_directories(fetched.path() / "loops");
            writeSequence(fetched.path() / "loops" / "first.mha", 3, 100);
            writeSequence(fetched.path() / "second.mha", 2, 5000);
            Dataset set = chosen();
            set.files[0].sha256 = *digestOf(fetched.path() / "loops" / "first.mha");
            set.files[1].sha256 = *digestOf(fetched.path() / "second.mha");
            set.limits = "attribution";
            Assertions::assertTrue(set.files[0].sha256.size() == 64 && set.files[0].sha256 != set.files[1].sha256 && !digestOf(fetched.path() / "none.mha").has_value() &&
                                       !digestOf(fetched.path()).has_value(),
                                   "a file has a digest, and what is not a file has none");

            // A file that is not the one the manifest states: nothing is imported, and both digests are said.
            Dataset wrong = set;
            wrong.files[1].sha256 = std::string(64, '0');
            std::ostringstream quiet;
            const auto notIt = importDataset(wrong, fetched.path(), into.path(), quiet);
            Assertions::require(!notIt.has_value() && notIt.error().code == ErrorCode::InvalidArgument && notIt.error().message.contains("is not the file the manifest states") &&
                                    notIt.error().message.contains(set.files[1].sha256) && notIt.error().message.contains(std::string(64, '0')),
                                "a file that is not the one stated stops the import, with both digests");
            Assertions::assertTrue(!std::filesystem::exists(into.path() / "first.wbrec") && quiet.str().empty(), "and nothing was written, not even of the file before it");
            Dataset missing = set;
            missing.files.push_back({.path = "third.mha", .sha256 = std::string(64, 'c'), .modality = Modality::Unknown});
            const auto notWhole = importDataset(missing, fetched.path(), into.path(), quiet);
            Assertions::require(!notWhole.has_value() && notWhole.error().message.contains("the set is not whole") && !std::filesystem::exists(into.path() / "first.wbrec"),
                                "a file that is missing stops the import");

            // The set as it is stated.
            std::ostringstream said;
            const auto imported = importDataset(set, fetched.path(), into.path(), said);
            Assertions::require(imported.has_value() && imported->size() == 2, "the set must be imported: {}", imported ? "" : imported.error().message);
            Assertions::assertTrue(said.str().contains("imported    first.wbrec: 3 frames of 4 x 2, from loops/first.mha") &&
                                       said.str().contains("recordings of \"Test loops\" v1.2, licence as stated: CC BY 4.0") &&
                                       said.str().contains("limits      whoever made the data is credited\n"),
                                   said.str());
            for (std::size_t i = 0; i < 2; ++i) {
                const Imported& done = (*imported)[i];
                Assertions::require(std::filesystem::exists(done.recording) && done.sha256 == *digestOf(done.recording) && done.sourceSha256 == set.files[i].sha256 &&
                                        done.source == set.files[i].path && done.frames == (i == 0 ? 3U : 2U) && done.geometry == FrameGeometry{4, 2},
                                    "the recording of '{}' is told of with its digest, its frames and what it was made from", set.files[i].path);
                // Replayed, it says which set it is of, keeps the origin of its data, and gives the frames of the file.
                auto replayed = ReplaySource::open(done.recording);
                auto original = MetaImageSource::open(fetched.path() / set.files[i].path, {.modality = set.files[i].modality});
                Assertions::require(replayed.has_value() && original.has_value(), "the recording and the file must open");
                const StreamDescription& stream = (*replayed)->description();
                Assertions::assertTrue(stream.name == streamNameOf(set, sequencesOf(set)->at(i)) && stream.origin == Provenance::Real && stream.provenance == Provenance::Replayed &&
                                           stream.modality == set.files[i].modality,
                                       std::format("the stream names its set and its licence, and its data is still real: {}", stream.name));
                Assertions::assertTrue(stream.terms == std::map<std::string, std::string, std::less<>>{{"licence", "CC BY 4.0"},
                                                                                                       {"licence_from", "Test loops v1.2"},
                                                                                                       {"licence_limits", "attribution"},
                                                                                                       {"licence_read", "2026-12-25"}},
                                       "and it keeps the terms of its set");
                Assertions::assertTrue(done.window == (*original)->window(), "the window that was applied is told");
                for (std::uint64_t frame = 0; frame < done.frames; ++frame) {
                    const auto fromRecording = (*replayed)->next();
                    const auto fromFile = (*original)->next();
                    Assertions::require(fromRecording.has_value() && fromFile.has_value() && std::ranges::equal(fromRecording->pixels(), fromFile->pixels()),
                                        "frame {} of the recording is that of the file", frame);
                }
                Assertions::assertTrue(!(*replayed)->next().has_value(), "and it has no other");
            }
            // The index: what each recording was made from, and what was lost.
            const std::string index = textOf(into.path() / indexNameOf(set));
            Assertions::assertTrue(indexNameOf(set) == "Test loops v1.2.imported" && index.contains("Fetched from: https://example.org/sets/test-loops") &&
                                       index.contains("Licence, as its publisher stated it, read on 2026-12-25: CC BY 4.0") && index.contains("What it limits, as the manifest states: attribution") && index.contains("Its data is real") &&
                                       index.contains("does not interpret it") && index.contains("the orientation and the spacing of the images are not applied") &&
                                       index.contains("A recording is never committed") &&
                                       index.contains(std::format("first.wbrec\n  sha256 {}\n  3 frames of 4 x 2\n  made from loops/first.mha\n  sha256 {}\n  values 100 to 330 shown as black to white",
                                                                  (*imported)[0].sha256, set.files[0].sha256)),
                                   index);

            // Into another folder, the same set gives the same recordings, byte for byte: a recording holds nothing of the day.
            {
                const TempFile elsewhere{"imported-elsewhere"};
                std::filesystem::remove_all(elsewhere.path());
                const auto second = importDataset(set, fetched.path(), elsewhere.path(), quiet);
                Assertions::require(second.has_value() && (*second)[0].sha256 == (*imported)[0].sha256 && (*second)[1].sha256 == (*imported)[1].sha256,
                                    "the same manifest and the same files give the same recordings");
                std::filesystem::remove_all(elsewhere.path());
            }
            // Imported again: the set at this version is here already, and nothing is touched.
            const std::string before = (*imported)[0].sha256;
            const auto again = importDataset(set, fetched.path(), into.path(), quiet);
            Assertions::require(!again.has_value() && again.error().message.contains("is not written over") && *digestOf((*imported)[0].recording) == before,
                                "a recording that exists is not written over");
            std::filesystem::remove(into.path() / "first.wbrec");
            std::filesystem::remove(into.path() / "second.wbrec");
            const auto indexed = importDataset(set, fetched.path(), into.path(), quiet);
            Assertions::require(!indexed.has_value() && indexed.error().message.contains("was imported here already") && !std::filesystem::exists(into.path() / "first.wbrec"),
                                "nor is the index of a set that was imported");
            // A file the reader does not read: nothing of the set is kept.
            std::filesystem::remove(into.path() / indexNameOf(set));
            {
                std::ofstream broken{fetched.path() / "second.mha", std::ios::binary};
                broken << "ObjectType = Image\nNDims = 3\nDimSize = 4 2 2\nElementType = MET_USHORT\nCompressedData = True\nElementDataFile = LOCAL\n";
            }
            Dataset compressed = set;
            compressed.files[1].sha256 = *digestOf(fetched.path() / "second.mha");
            std::ostringstream ofTheFailure;
            const auto unread = importDataset(compressed, fetched.path(), into.path(), ofTheFailure);
            Assertions::assertTrue(ofTheFailure.str().empty(), std::format("an import that keeps nothing says of no recording that it was imported: {}", ofTheFailure.str()));
            Assertions::require(!unread.has_value() && unread.error().message.contains("Nothing of the set is kept") && !std::filesystem::exists(into.path() / "first.wbrec") &&
                                    !std::filesystem::exists(into.path() / "second.wbrec") && !std::filesystem::exists(into.path() / indexNameOf(set)),
                                "a file that cannot be read leaves no recording, not even of the files before it: {}", unread ? "" : unread.error().message);
            // A link where a recording would go, even one that leads nowhere, is not written through: the import stops, and the link stays.
            {
                std::error_code noLink;
                std::filesystem::create_symlink(into.path() / "elsewhere.wbrec", into.path() / "first.wbrec", noLink);
                if (!noLink) {
                    Dataset alone = set;
                    alone.files = {set.files[0]};
                    const auto through = importDataset(alone, fetched.path(), into.path(), quiet);
                    Assertions::require(!through.has_value() && std::filesystem::is_symlink(into.path() / "first.wbrec") && !std::filesystem::exists(into.path() / "elsewhere.wbrec"),
                                        "a link at the name of a recording is neither followed nor removed: {}", through ? "" : through.error().message);
                    std::filesystem::remove(into.path() / "first.wbrec");
                }
            }
            // A link in the folder of the set that leads out of it: the file it names is not of the set.
            {
                const TempFile outside{"outside.mha"};
                writeSequence(outside.path(), 2, 40);
                std::error_code refusedLink;
                std::filesystem::create_symlink(outside.path(), fetched.path() / "linked.mha", refusedLink);
                if (!refusedLink) {
                    Dataset linked = set;
                    linked.files = {{.path = "linked.mha", .sha256 = *digestOf(outside.path()), .modality = Modality::Unknown}};
                    const auto escaped = importDataset(linked, fetched.path(), into.path(), quiet);
                    Assertions::require(!escaped.has_value() && escaped.error().message.contains("is not in the folder of the set once its links are followed") &&
                                            !std::filesystem::exists(into.path() / "linked.wbrec"),
                                        "a file reached through a link that leaves the folder is refused");
                }
            }
            // A file whose name begins with two dots is a file of the folder like any other.
            {
                writeSequence(fetched.path() / "..dotted.mha", 2, 60);
                Dataset dotted = set;
                dotted.files = {{.path = "..dotted.mha", .sha256 = *digestOf(fetched.path() / "..dotted.mha"), .modality = Modality::Unknown}};
                const TempFile dottedInto{"imported-dotted"};
                std::filesystem::remove_all(dottedInto.path());
                const auto taken = importDataset(dotted, fetched.path(), dottedInto.path(), quiet);
                Assertions::require(taken.has_value() && taken->size() == 1 && taken->front().frames == 2, "a name that begins with two dots does not leave the folder: {}",
                                    taken ? "" : taken.error().message);
                std::filesystem::remove_all(dottedInto.path());
            }
            // A set whose name would be a path has an index that is in the folder all the same.
            Dataset slashed = set;
            slashed.name = "../a/set";
            slashed.version = "v/1";
            Assertions::assertTrue(indexNameOf(slashed) == "_._a_set v_1.imported" && !indexNameOf(slashed).contains('/') && indexNameOf(set) == "Test loops v1.2.imported",
                                   indexNameOf(slashed));
            // Two files that would make one recording are not a set to import.
            Dataset twice = set;
            twice.files[1].path = "loops/../first.mha";
            Assertions::assertTrue(!parseDataset(encodeDataset(twice)).has_value(), "a manifest does not name a path that leaves and comes back");
            std::filesystem::remove_all(fetched.path());
            std::filesystem::remove_all(into.path());
        })
        .Execute();
}};


const speclab::Register trackedSetTellsItsProbe{"A tracked set is imported with the motion of its probe, when its manifest gives the calibration", "app,integration", [] {
    return speclab::Test("APP-DATA-004")
        .Then("the calibration is read back to its last digit, and refused when it is not whole; each frame of a recording carries the motion the file tells and the recording says what a column covers; the index says what of the motion is not kept and how many frames are left out; without a calibration the same set gives recordings that tell no motion", [] {
            // A probe that goes 2 mm a frame along the rows of its image, 1 mm in depth and 3 mm out of the plane, its pose taken a tenth of a second late.
            const TempFile fetched{"tracked-set"};
            const TempFile into{"tracked-into"};
            const TempFile manifest{"tracked.wbset"};
            for (const TempFile* each : {&fetched, &into, &manifest}) {
                std::filesystem::remove_all(each->path());
            }
            std::filesystem::create_directories(fetched.path());
            {
                std::ofstream file{fetched.path() / "swept.mha", std::ios::binary};
                file << "ObjectType = Image\nNDims = 3\nDimSize = 4 2 6\nElementType = MET_UCHAR\nBinaryData = True\n";
                for (int frame = 0; frame < 6; ++frame) {
                    file << std::format("Seq_Frame{0:04}_ProbeToTrackerTransform = 1 0 0 {1} 0 1 0 {2} 0 0 1 {3} 0 0 0 1\nSeq_Frame{0:04}_ProbeToTrackerTransformStatus = OK\nSeq_Frame{0:04}_Timestamp = {4}\n",
                                        frame, 2.0 * frame, 1.0 * frame, 3.0 * frame, 0.1 * frame);
                }
                file << "ElementDataFile = LOCAL\n";
                for (int i = 0; i < 48; ++i) {
                    file.put(static_cast<char>(i));
                }
            }
            Dataset stated = chosen();
            stated.files.clear();
            stated.calibration = ProbeCalibration{.tool = "Probe", .pixelToTool = {0.1, 0.0, 0.0, 1.0 / 3.0, 0.0, 0.3, 0.0, 5.0, 0.0, 0.0, 0.0, -1e-7}, .delaySeconds = 0.1};
            const auto described = writeManifest(stated, Modality::Ultrasound, fetched.path(), manifest.path());
            Assertions::require(described.has_value(), "the set must be described: {}", described ? "" : described.error().message);
            const auto set = readDataset(manifest.path());
            Assertions::require(set.has_value() && *set == described->set && set->calibration == stated.calibration, "the calibration is read back to its last digit: {}", set ? "" : set.error().message);
            std::ostringstream quiet;
            const auto imported = importDataset(*set, fetched.path(), into.path(), quiet);
            Assertions::require(imported.has_value() && imported->size() == 1, "the set must be imported: {}", imported ? "" : imported.error().message);
            Assertions::assertTrue((*imported)[0].frames == 5 && (*imported)[0].left == 1 && (*imported)[0].travel.has_value(), "the last frame has no pose taken after it");
            auto replayed = ReplaySource::open((*imported)[0].recording);
            Assertions::require(replayed.has_value() && (*replayed)->carriesActions(), "the recording tells its probe");
            Assertions::assertNear(1e-4, (*replayed)->description().metresPerColumn, 1e-12, "what a column covers");
            for (int frame = 0; frame < 5; ++frame) {
                Assertions::require((*replayed)->next().has_value() && (*replayed)->actionOfLast().has_value(), "frame {} comes with its motion", frame);
                Assertions::assertNear(frame == 0 ? 0.0 : 2e-3, (*replayed)->actionOfLast()->probeLateralMetres, 1e-9, "the motion is that along the rows");
            }
            const std::string index = textOf(into.path() / indexNameOf(*set));
            Assertions::assertTrue(index.contains("from the poses of 'Probe' 0.1 s after") && index.contains("the probe went 2.000 mm across, 1.000 mm in depth and 3.000 mm out of the plane") &&
                                       index.contains("1 frames of the file are left out: their pose was not taken at that delay, or the tracker lost the probe") && index.contains("how it turned are not kept"),
                                   index);
            // The same set with no calibration.
            std::filesystem::remove_all(into.path());
            Dataset plain = *set;
            plain.calibration.reset();
            const auto untold = importDataset(plain, fetched.path(), into.path(), quiet);
            Assertions::require(untold.has_value(), "the set is imported without it: {}", untold ? "" : untold.error().message);
            auto still = ReplaySource::open((*untold)[0].recording);
            Assertions::assertTrue(still.has_value() && !(*still)->carriesActions() && (*still)->description().metresPerColumn == 0.0 && (*untold)[0].frames == 6, "its recording tells no motion");
            // A part of each image.
            {
                std::filesystem::remove_all(into.path());
                Dataset cut = *set;
                cut.region = ImageRegion{.column = 1, .row = 0, .geometry = {2, 2}};
                const auto read = parseDataset(encodeDataset(cut));
                Assertions::require(read.has_value() && *read == cut, "the part of the images is read back: {}", read ? "" : read.error().message);
                const auto some = importDataset(cut, fetched.path(), into.path(), quiet);
                Assertions::require(some.has_value() && (*some)[0].geometry == FrameGeometry{2, 2}, "only that part is brought in: {}", some ? "" : some.error().message);
                auto of = ReplaySource::open((*some)[0].recording);
                const auto first = (*of)->next();
                Assertions::require(first.has_value(), "its recording is replayed");
                const std::array<float, 4> expected{1.0F / 47.0F, 2.0F / 47.0F, 5.0F / 47.0F, 6.0F / 47.0F};
                for (std::size_t i = 0; i < expected.size(); ++i) {
                    Assertions::assertNear(expected[i], first->pixels()[i], 1e-6F, "with the black and the white of the whole file");
                }
                const std::string told = textOf(into.path() / indexNameOf(cut));
                Assertions::assertTrue(told.contains("only 2 x 2 pixels from column 1, row 0, are kept"), told);
                const std::string written = encodeDataset(cut);
                const std::string stating = "i\t1\t0\t2\t2\n";
                Assertions::assertTrue(written.contains(stating), written);
                for (const std::string_view wrong : {"i\t1\t0\t2\n", "i\t1\t0\t2\t0\n", "i\t-1\t0\t2\t2\n", "i\t1\t0\t2\t2\t2\n", "i\t1\t0\t2.5\t2\n", "i\t1\t0\t2\t2\ni\t1\t0\t2\t2\n"}) {
                    std::string changed = written;
                    changed.replace(changed.find(stating), stating.size(), wrong);
                    Assertions::assertTrue(!parseDataset(changed).has_value(), std::format("'{}' states no part of an image", wrong));
                }
                std::filesystem::remove_all(into.path());
                cut.region = ImageRegion{.column = 3, .row = 0, .geometry = {2, 2}};
                const auto outside = importDataset(cut, fetched.path(), into.path(), quiet);
                Assertions::require(!outside.has_value() && outside.error().message.contains("is not a part of them"), "a part outside the images stops the import: {}", outside ? "" : outside.error().message);
            }
            // A calibration that is not whole, or given twice.
            const std::string text = encodeDataset(*set);
            const std::size_t at = text.find("p\tProbe");
            const std::string line = text.substr(at, text.find('\n', at) + 1 - at);
            const auto refused = [&](const std::string& now, std::string_view said) {
                std::string changed = text;
                changed.replace(at, line.size(), now);
                const auto read = parseDataset(changed);
                Assertions::require(!read.has_value() && read.error().message.contains(said), "it is refused with '{}', not with '{}'", said, read ? "nothing" : read.error().message);
            };
            refused(line.substr(0, line.rfind('\t')) + "\n", "twelve numbers");
            refused(line.substr(0, line.size() - 1) + "\t1\n", "twelve numbers");
            refused("p\tProbe\tsoon" + line.substr(line.find("\t0.1") + 4), "twelve numbers");
            refused("p\tProbe\tnan" + line.substr(line.find("\t0.1") + 4), "twelve numbers");
            refused(line + line, "a second time");
            for (const TempFile* each : {&fetched, &into, &manifest}) {
                std::filesystem::remove_all(each->path());
            }
        })
        .Execute();
}};

const speclab::Register importsImages{"The PNG images of a folder become one recording when the manifest says they are a sequence", "app,unit", [] {
    return speclab::Test("APP-DATA-005")
        .Then("without that statement they are left out of a manifest, and refused in one; with it each folder is one recording, named by its path, whose frames are its images in the order of the manifest, 2 before 10, in the part asked for; the index says how many images and what their digests make; and an image with a colour, one that changed and one in no folder stop it", [] {
            const TempFile folder{"images-set"};
            const TempFile kept{"images-kept"};
            std::filesystem::create_directories(kept.path());
            const auto image = [](unsigned value, bool coloured = false) {
                test::PngImageSpec spec{.width = 4, .height = 2, .kind = 2};
                for (unsigned i = 0; i < 8; ++i) {
                    spec.samples.insert(spec.samples.end(), {value + i, value + i, value + i + (coloured && i == 7 ? 1U : 0U)});
                }
                return test::pngOf(spec);
            };
            for (const std::string_view at : {"one/loop", "two/loop"}) {
                std::filesystem::create_directories(folder.path() / at);
                for (const unsigned number : {1U, 2U, 10U}) {
                    test::writePng(folder.path() / at / std::format("{}.png", number), image((at.starts_with("one") ? 100 : 200) + number));
                }
            }
            Dataset stated = chosen();
            stated.files.clear();
            const auto unsaid = writeManifest(stated, Modality::Ultrasound, folder.path(), kept.path() / "unsaid.wbset");
            Assertions::assertTrue(!unsaid.has_value() && unsaid.error().message.contains("holds no MetaImage sequence"), "images nobody said are a sequence are not described as one");

            stated.pngSeries = true;
            stated.region = ImageRegion{1, 1, {3, 1}};
            const auto described = writeManifest(stated, Modality::Ultrasound, folder.path(), kept.path() / "set.wbset");
            Assertions::require(described.has_value(), "the folders must be described: {}", described ? "" : described.error().message);
            const Dataset set = described->set;
            std::vector<std::string> named;
            std::ranges::transform(set.files, std::back_inserter(named), &DatasetFile::path);
            Assertions::assertTrue(named == std::vector<std::string>{"one/loop/1.png", "one/loop/2.png", "one/loop/10.png", "two/loop/1.png", "two/loop/2.png", "two/loop/10.png"}, "each image is named, the numbers in the order of numbers");
            const std::string text = encodeDataset(set);
            const auto read = readDataset(kept.path() / "set.wbset");
            Assertions::assertTrue(read.has_value() && *read == set && text.contains("\ns\tpng\n"), "and the statement is in the manifest");
            const auto refused = [](std::string changed, std::string_view was, std::string_view now, std::string_view said) {
                changed.replace(changed.find(was), was.size(), now);
                const auto result = parseDataset(changed);
                Assertions::require(!result.has_value() && result.error().message.contains(said), "refused with '{}', and not: {}", said, result ? "nothing" : result.error().message);
            };
            refused(text, "s\tpng", "s\tjpg", "is not a format whose images make a sequence");
            refused(text, "one/loop/1.png", "1.png", "is not in a folder of the set");
            refused(text, "one/loop/1.png", std::string(20, 'a') + "/" + std::string(20, 'b') + "/1.png", "is not in a folder of the set");
            Dataset silent = set;
            silent.pngSeries = false;
            const auto without = parseDataset(encodeDataset(silent));
            Assertions::assertTrue(!without.has_value() && without.error().message.contains("does not say that the PNG images"), "a manifest that names images says what they are");
            Dataset mixed = set;
            mixed.files[1].modality = Modality::Unknown;
            Assertions::assertTrue(!sequencesOf(mixed).has_value(), "the images of a sequence are of one modality");

            std::ostringstream out;
            const auto imported = importDataset(set, folder.path(), kept.path() / "in", out);
            Assertions::require(imported.has_value() && imported->size() == 2, "the set must be imported: {}", imported ? "" : imported.error().message);
            for (std::size_t i = 0; i < 2; ++i) {
                const Imported& one = (*imported)[i];
                Assertions::assertTrue(one.recording.filename() == (i == 0 ? "one-loop.wbrec" : "two-loop.wbrec") && one.images == 3 && one.window == std::pair{0.0, 255.0}, "a recording is named by the path of its folder");
                auto replay = ReplaySource::open(one.recording);
                Assertions::require(replay.has_value(), "it must open: {}", replay ? "" : replay.error().message);
                const StreamDescription& stream = (*replay)->description();
                Assertions::assertTrue(stream.geometry == FrameGeometry{3, 1} && stream.modality == Modality::Ultrasound && stream.origin == Provenance::Real && stream.framesPerSecond == 0.0 && !(*replay)->carriesActions() &&
                                           stream.name.contains(i == 0 ? ", one-loop; licence as stated" : ", two-loop; licence as stated"),
                                       "its stream says what it is of, that no rate is known, and nothing of a probe");
                for (const unsigned number : {1U, 2U, 10U}) {
                    const auto frame = (*replay)->next();
                    Assertions::require(frame.has_value(), "the image {} must be there", number);
                    for (unsigned x = 0; x < 3; ++x) {
                        Assertions::assertNear(static_cast<float>((i == 0 ? 100 : 200) + number + 5 + x) / 255.0F, frame->pixels()[x], 1e-6F, "the part asked for, on the scale of the format");
                    }
                }
                Assertions::assertTrue((*replay)->next().error().code == ErrorCode::EndOfStream, "and nothing more");
                std::string digests;
                for (std::size_t j = 0; j < 3; ++j) {
                    digests += set.files[3 * i + j].sha256 + "\n";
                }
                const std::filesystem::path listed = kept.path() / "digests.txt";
                std::ofstream{listed, std::ios::binary} << digests;
                Assertions::assertEqual(*digestOf(listed), one.sourceSha256);
            }
            std::ifstream index{kept.path() / "in" / indexNameOf(set), std::ios::binary};
            const std::string said{std::istreambuf_iterator<char>{index}, {}};
            Assertions::assertTrue(said.contains("made from one/loop, 3 PNG images") && said.contains("of the SHA-256 of these images, one a line") && said.contains("times of the\nrecording are ranks"), said);

            // An image that is not the one stated, then one of a colour: nothing is left.
            test::writePng(folder.path() / "two/loop/10.png", image(1));
            const auto changed = importDataset(set, folder.path(), kept.path() / "again", out);
            Assertions::assertTrue(!changed.has_value() && changed.error().message.contains("is not the file the manifest states"), "one image that changed stops the import");
            test::writePng(folder.path() / "two/loop/10.png", image(1, true));
            const auto coloured = writeManifest(stated, Modality::Ultrasound, folder.path(), kept.path() / "coloured.wbset");
            Assertions::assertTrue(!coloured.has_value() && coloured.error().message.contains("only greys are read") && !std::filesystem::exists(kept.path() / "coloured.wbset"), "an image with a colour is found before a manifest is written");
            Dataset forced = set;
            forced.files[5].sha256 = *digestOf(folder.path() / "two/loop/10.png");
            const auto stopped = importDataset(forced, folder.path(), kept.path() / "again", out);
            Assertions::assertTrue(!stopped.has_value() && stopped.error().message.contains("Nothing of the set is kept") && std::filesystem::is_empty(kept.path() / "again"), "and stops an import, the sequences before it taken away");
        })
        .Execute();
}};

} // namespace
