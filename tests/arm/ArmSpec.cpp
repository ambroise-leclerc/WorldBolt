// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/arm
// Role: scenarios for worldbolt.arm. No arm is opened: the serial port is a pseudo-terminal whose
//       other end is an imitated arm, which keeps every byte that reaches it. It answers as the arm
//       that was read on 2026-12-27 did (ADR-025).

#include <fcntl.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

import std;
import speclab;
import worldbolt.core;
import worldbolt.arm;

#include "../TempFile.hpp"

namespace {

using namespace worldbolt;
using namespace std::chrono_literals;
using speclab::core::Assertions;

/// The arm at the other end of a port: it answers the lines it knows, and keeps every byte.
class ImitatedArm {
public:
    using Answers = std::map<std::string, std::string, std::less<>>;

    explicit ImitatedArm(Answers answers, std::string_view first = "") : answers_{std::move(answers)} {
        file_ = ::posix_openpt(O_RDWR | O_NOCTTY);
        Assertions::require(file_ >= 0 && ::grantpt(file_) == 0 && ::unlockpt(file_) == 0, "a pseudo-terminal must open");
        port_ = ::ptsname(file_);
        // Held open once, so that the end the arm reads is not hung up before the reader comes.
        held_ = ::open(port_.c_str(), O_RDWR | O_NOCTTY);
        Assertions::require(held_ >= 0, "and its other end");
        // No program a scenario starts has them, and an arm that nobody listens to does not wait.
        static_cast<void>(::fcntl(held_, F_SETFD, FD_CLOEXEC));
        static_cast<void>(::fcntl(file_, F_SETFD, FD_CLOEXEC));
        static_cast<void>(::fcntl(file_, F_SETFL, O_RDWR | O_NONBLOCK));
        first_ = first;
        thread_ = std::jthread{[this](const std::stop_token& stop) { run(stop); }};
    }
    ImitatedArm(const ImitatedArm&) = delete;
    ImitatedArm& operator=(const ImitatedArm&) = delete;
    ~ImitatedArm() {
        thread_.request_stop();
        thread_.join();
        ::close(held_);
        ::close(file_);
    }

    [[nodiscard]] const std::string& port() const noexcept { return port_; }
    /// Lets the arm speak first, once the port was opened and set.
    void speak() const { static_cast<void>(::write(file_, first_.data(), first_.size())); }
    /// Says more, whenever it is.
    void say(std::string_view more) const { static_cast<void>(::write(file_, more.data(), more.size())); }
    /// Everything that reached it, once nothing more did for a while.
    [[nodiscard]] std::string received() const {
        std::this_thread::sleep_for(50ms);
        const std::lock_guard lock{mutex_};
        return received_;
    }

private:
    void run(const std::stop_token& stop) {
        std::string line;
        while (!stop.stop_requested()) {
            pollfd waited{.fd = file_, .events = POLLIN, .revents = 0};
            if (::poll(&waited, 1, 10) <= 0) {
                continue;
            }
            char byte = 0;
            if (::read(file_, &byte, 1) != 1) {
                continue;
            }
            {
                const std::lock_guard lock{mutex_};
                received_ += byte;
            }
            if (byte != '\n') {
                line += byte;
                continue;
            }
            const auto answer = answers_.find(line);
            const std::string said = answer == answers_.end() ? "echo:Unknown command: \"" + line + "\"\r\nok\r\n" : answer->second;
            static_cast<void>(::write(file_, said.data(), said.size()));
            line.clear();
        }
    }

    Answers answers_;
    std::string first_;
    int file_{-1};
    int held_{-1};
    std::string port_;
    mutable std::mutex mutex_;
    std::string received_;
    std::jthread thread_;
};

const ImitatedArm::Answers asItAnswered{
    {"M114", "X:35.09 Y:291.83 Z:-19.24 E:0.00 Count A:3308 B:29560 C:-31342\r\n Count A:3308 B:29560 C:-31342\r\nReal position X:35.09 Y:291.83 Z:-19.24 E:0.00\r\nDEXARM Theta A:6.86  Theta B:61.26  Theta C:-64.95\r\nok\r\n"},
    {"M2010", "Firmware V2.4.4\r\nok\r\n"},
    {"M2011", "wait\r\nHardware V3.2\r\nok\r\n"},
    {"M888", "The current module is LASER\r\nok\r\n"},
    {"M895", "X:35.11 Y:291.80 Z:-19.20\r\nok\r\n"}, // as the source of its firmware writes it: this one was not read
};

[[nodiscard]] ArmReader readerOf(const ImitatedArm& arm, std::chrono::milliseconds patience = 1000ms) {
    auto link = openArm(arm.port());
    Assertions::require(link.has_value(), "the port must open: {}", link ? "" : link.error().message);
    arm.speak();
    return ArmReader{std::move(*link), 60ms, patience};
}

const speclab::Register everyQuestion{"An arm is asked where it is and what it is, and nothing else reaches it", "arm,integration", [] {
    return speclab::Test("ARM-READ-001")
        .Then("the bytes that reach an arm asked every question are the five questions of the list; what it said before is heard and answers none, and the port is refused to another reader meanwhile", [] {
            const ImitatedArm arm{asItAnswered, "start\r\nX:7.00 Y:7.00 Z:7.00\r\nok\r\n"};
            {
                ArmReader reader = readerOf(arm);
                Assertions::assertTrue(arm.received().empty(), "nothing is sent when a port is opened");
                const auto other = openArm(arm.port());
                Assertions::require(!other.has_value() && other.error().code == ErrorCode::Io && other.error().message.contains("another program"), "a second reader is refused the port");

                const auto early = reader.says(ArmQuestion::Firmware);
                Assertions::require(!early.has_value() && early.error().code == ErrorCode::NotReady, "nothing is asked before the arm said that it is one");
                Assertions::assertTrue(arm.received().empty(), "and nothing was sent for it");

                const auto place = reader.place();
                Assertions::require(place.has_value(), "it says where it is: {}", place ? "" : place.error().message);
                Assertions::assertTrue(*place == ArmPlace{35.09, 291.83, -19.24}, "as it said, and not what it said before it was asked");
                Assertions::assertTrue(reader.says(ArmQuestion::Firmware).value_or("") == "Firmware V2.4.4", "its firmware");
                Assertions::assertTrue(reader.says(ArmQuestion::Hardware).value_or("") == "Hardware V3.2", "its hardware");
                Assertions::assertTrue(reader.says(ArmQuestion::Module).value_or("") == "The current module is LASER", "the module it was set to");
                Assertions::assertTrue(placeIn(reader.says(ArmQuestion::Sensors).value_or("")) == ArmPlace{35.11, 291.80, -19.20}, "where its sensors say it is");
                Assertions::assertEqual(std::string{"M114\nM2010\nM2011\nM888\nM895\n"}, arm.received());

                const auto& kept = reader.exchanges();
                Assertions::require(kept.size() == 6, "what was heard and five answers are kept, not {}", kept.size());
                Assertions::assertTrue(kept[0].sent.empty() && kept[0].received.size() == 3 && kept[1].sent == "M114" && kept[1].received.size() == 5 && kept[1].answered, "with what was sent and every line that came");
            }
            Assertions::assertEqual(std::string{"M114\nM2010\nM2011\nM888\nM895\n"}, arm.received()); // nothing when the port is closed
            Assertions::assertTrue(openArm(arm.port()).has_value(), "the port is free again");
        })
        .Then("a line that was started when the arm is about to be asked is waited for, and is no part of the answer; one that never ends leaves nothing to be sent; and what comes between two questions answers neither", [] {
            const ImitatedArm slow{asItAnswered, "start\r\nX:7.00 Y:7.00 "};
            ArmReader reader = readerOf(slow);
            std::jthread later{[&] {
                std::this_thread::sleep_for(200ms);
                // Its end fills what is read of the port at once, and an ok is behind it.
                slow.say("Z:7.00" + std::string(248, '.') + "\r\nok\r\n");
            }};
            const auto place = reader.place();
            later.join();
            Assertions::require(place.has_value() && *place == ArmPlace{35.09, 291.83, -19.24}, "where it is, and not what it was saying");
            slow.say("ok\r\nwait\r\n");
            std::this_thread::sleep_for(50ms);
            Assertions::assertTrue(reader.says(ArmQuestion::Firmware).value_or("") == "Firmware V2.4.4", "its firmware, and not the ok that came before");
            Assertions::assertEqual(std::size_t{4}, reader.exchanges().size());
            // More than is read of the port at once, the first of it lines that hold nothing.
            std::string blank;
            for (int i = 0; i < 400; ++i) {
                blank += "\r\n";
            }
            slow.say(blank + "ok\r\n");
            std::this_thread::sleep_for(50ms);
            Assertions::assertTrue(reader.says(ArmQuestion::Hardware).value_or("") == "Hardware V3.2", "nor one behind many lines that hold nothing");

            const ImitatedArm cut{asItAnswered, "sta"};
            Assertions::assertTrue(!readerOf(cut, 150ms).place().has_value() && cut.received().empty(), "nothing is sent in the middle of a line");
        })
        .Then("a reader that is refused the port leaves it to the one that has it", [] {
            const ImitatedArm arm{asItAnswered};
            const ArmReader reader = readerOf(arm);
            for (int again = 0; again < 3; ++again) {
                Assertions::assertTrue(!openArm(arm.port()).has_value(), "each time it is asked for");
            }
            if (::geteuid() != 0) { // the kernel lets an administrator through
                Assertions::assertTrue(::open(arm.port().c_str(), O_RDWR | O_NOCTTY | O_NONBLOCK) == -1, "and a program that locks nothing is refused too");
            }
        })
        .Then("a port that another program had open already is refused, and nothing is sent to it", [] {
            const ImitatedArm arm{asItAnswered};
            std::FILE* const other = ::popen(std::format("exec 3<>{}; echo open; exec sleep 2", arm.port()).c_str(), "re");
            Assertions::require(other != nullptr, "another program must start");
            std::array<char, 16> said{};
            Assertions::require(std::fgets(said.data(), said.size(), other) != nullptr, "and open the port");
            const auto refused = openArm(arm.port());
            Assertions::require(!refused.has_value() && refused.error().code == ErrorCode::Io && refused.error().message.contains("another program, number"), "it is said to be used, and by which: {}", refused ? "" : refused.error().message);
            Assertions::assertTrue(arm.received().empty(), "nothing reached the arm");
            static_cast<void>(::pclose(other));
            Assertions::assertTrue(openArm(arm.port()).has_value(), "and it is free once that program ended");
        })
        .Then("no question is a command that moves, sets, releases or stops: the list is the five, each without a parameter", [] {
            std::vector<std::string_view> words;
            for (int value = 0; value < 256; ++value) {
                if (const auto said = wordsOf(static_cast<ArmQuestion>(value)); !said.empty()) {
                    words.push_back(said);
                }
            }
            Assertions::assertTrue(words == std::vector<std::string_view>{"M114", "M2010", "M2011", "M888", "M895"}, "whatever value is given for a question");
        })
        .Execute();
}};

const speclab::Register anAnswerAmiss{"After an answer that is missing or amiss, nothing more is sent to an arm", "arm,integration", [] {
    return speclab::Test("ARM-STOP-001")
        .Then("a device that is not the arm, one that does not know the question, one that says no place, one that never ends its answer and one that sends without end are each asked one thing, then nothing", [] {
            struct Case {
                std::string_view what;
                std::string answer;
                ErrorCode code;
            };
            std::string endless;
            for (int i = 0; i < 80; ++i) {
                endless += "busy\r\n";
            }
            const std::array cases{
                Case{"another machine that takes G-code", "X:0.00 Y:0.00 Z:0.00 E:0.00 Count X:0 Y:0 Z:0\r\nok\r\n", ErrorCode::Unsupported},
                Case{"a modem", "ERROR\r\n", ErrorCode::Io},
                Case{"an error, then a place", "Error:Printer halted. kill() called!\r\n" + asItAnswered.at("M114"), ErrorCode::Io},
                Case{"a fault, then a place", "!! fault\r\n" + asItAnswered.at("M114"), ErrorCode::Io},
                Case{"one that does not know it", "echo:Unknown command: \"M114\"\r\nok\r\n", ErrorCode::Unsupported},
                Case{"no place", "DEXARM Theta A:1 B:2 C:3\r\nX:nan Y:300.00 Z:0.00\r\nX:1.0 Y:2.0\r\nok\r\n", ErrorCode::Format},
                Case{"no end", "X:0.00 Y:300.00 Z:0.00 E:0.00\r\nDEXARM Theta A:1 B:2 C:3\r\n", ErrorCode::Io},
                Case{"no end of lines", endless, ErrorCode::Format},
                Case{"no end of a line", std::string(1500, 'x'), ErrorCode::Format},
                Case{"nothing", "", ErrorCode::Io},
            };
            for (const Case& one : cases) {
                const ImitatedArm arm{{{"M114", one.answer}}};
                ArmReader reader = readerOf(arm, 150ms);
                const auto place = reader.place();
                Assertions::require(!place.has_value(), "{}: it is not read", one.what);
                Assertions::require(place.error().code == one.code, "{}: '{}' and not '{}': {}", one.what, toString(one.code), toString(place.error().code), place.error().message);
                Assertions::assertTrue(!reader.place().has_value() && !reader.says(ArmQuestion::Module).has_value(), "it is asked again, and refused");
                Assertions::require(arm.received() == "M114\n", "{}: one question reached it, not '{}'", one.what, arm.received());
                Assertions::assertTrue(openArm(arm.port()).has_value(), "its port was closed");
            }
        })
        .Then("an arm that answers the first question and not the second is not asked the third", [] {
            const ImitatedArm arm{{{"M114", asItAnswered.at("M114")}, {"M2010", "Firm"}}};
            ArmReader reader = readerOf(arm, 150ms);
            Assertions::assertTrue(reader.place().has_value(), "it is the arm");
            Assertions::assertTrue(!reader.says(ArmQuestion::Firmware).has_value() && !reader.says(ArmQuestion::Hardware).has_value() && !reader.place().has_value(), "then it falls silent");
            Assertions::assertEqual(std::string{"M114\nM2010\n"}, arm.received());
        })
        .Then("an answer that ends and holds nothing, or only that the arm waits, is a missing one: the next question is not sent", [] {
            for (const std::string_view nothing : {"ok\r\n", "wait\r\nok\r\n"}) {
                const ImitatedArm arm{{{"M114", asItAnswered.at("M114")}, {"M2010", std::string{nothing}}, {"M2011", asItAnswered.at("M2011")}}};
                ArmReader reader = readerOf(arm);
                Assertions::assertTrue(reader.place().has_value(), "it is the arm");
                const auto said = reader.says(ArmQuestion::Firmware);
                Assertions::require(!said.has_value() && said.error().code == ErrorCode::Format, "no answer is not one");
                Assertions::assertTrue(!reader.says(ArmQuestion::Hardware).has_value(), "and the reading ended");
                Assertions::assertEqual(std::string{"M114\nM2010\n"}, arm.received());
            }
        })
        .Then("an error in the answer to a later question ends the reading too, though the answer ends as another; and one said before anything was asked leaves nothing to be sent", [] {
            const ImitatedArm later{{{"M114", asItAnswered.at("M114")}, {"M2010", "Error: command failed\r\nok\r\n"}}};
            ArmReader reader = readerOf(later);
            Assertions::assertTrue(reader.place().has_value(), "it is the arm");
            const auto said = reader.says(ArmQuestion::Firmware);
            Assertions::require(!said.has_value() && said.error().message.contains("command failed"), "the error is given as one");
            Assertions::assertTrue(!reader.says(ArmQuestion::Hardware).has_value(), "and nothing more is asked");
            Assertions::assertEqual(std::string{"M114\nM2010\n"}, later.received());

            const ImitatedArm before{asItAnswered, "Error:MINTEMP triggered\r\n"};
            Assertions::assertTrue(!readerOf(before).place().has_value() && before.received().empty(), "an arm that starts with an error is asked nothing");
        })
        .Then("lines that hold nothing and never stop do not make the reading last", [] {
            const ImitatedArm arm{{{"M114", ""}}};
            ArmReader reader = readerOf(arm, 150ms);
            std::jthread flood{[&](const std::stop_token& stop) {
                for (const auto end = std::chrono::steady_clock::now() + 10s; !stop.stop_requested() && std::chrono::steady_clock::now() < end;) {
                    arm.say("\r\n\r\n\r\n\r\n");
                    std::this_thread::yield();
                }
            }};
            const auto start = std::chrono::steady_clock::now();
            Assertions::assertTrue(!reader.place().has_value(), "no answer came");
            Assertions::assertTrue(std::chrono::steady_clock::now() - start < 5s, "and it is said while they still come");
        })
        .Then("a question the port did not take whole is kept among what was sent, and said to be so", [] {
            class Refusing final : public ArmLink {
            public:
                [[nodiscard]] Result<void> ask(ArmQuestion) override { return fail(ErrorCode::Io, "a part only"); }
                [[nodiscard]] Result<std::optional<std::string>> line(std::chrono::milliseconds) override { return std::nullopt; }
                [[nodiscard]] bool midLine() const noexcept override { return false; }
            };
            ArmReader reader{std::make_shared<Refusing>(), 0ms};
            Assertions::assertTrue(!reader.place().has_value() && !reader.place().has_value(), "the reading ends");
            const auto& kept = reader.exchanges();
            Assertions::assertTrue(kept.size() == 2 && kept[1].sent == "M114" && !kept[1].whole && !kept[1].answered, "with what was tried, once");
        })
        .Then("what is no serial port, and what is not there, are refused with the reason", [] {
            const test::TempFile file{"no-port"};
            std::ofstream{file.path()} << "not a port";
            const auto plain = openArm(file.path());
            Assertions::require(!plain.has_value() && plain.error().code == ErrorCode::Unsupported, "a file is not a port");
            const auto absent = openArm(file.path().string() + "-absent");
            Assertions::require(!absent.has_value() && absent.error().code == ErrorCode::Io, "nor is nothing");
        })
        .Execute();
}};

const speclab::Register movesAreShown{"The moves an arm would be given stay within the limits, and are words", "arm,unit", [] {
    return speclab::Test("ARM-DRY-001")
        .Then("from any place of the box to any other, each move is 5 mm at most as it is written, ends in the box, says a speed of 10, and the last ends where it was asked", [] {
            std::mt19937 random{11};
            std::uniform_real_distribution<double> aside{-ArmLimits::sideMillimetres, ArmLimits::sideMillimetres};
            const auto somewhere = [&] { return ArmPlace{ArmLimits::origin.x + aside(random), ArmLimits::origin.y + aside(random), ArmLimits::origin.z + std::abs(aside(random))}; };
            const auto written = [](const std::string& words) {
                ArmPlace at;
                double feed = 0.0;
                Assertions::require(std::sscanf(words.c_str(), "G1 X%lf Y%lf Z%lf F%lf", &at.x, &at.y, &at.z, &feed) == 4 && feed == 10.0, "a move is a straight line at a speed of 10: {}", words);
                return at;
            };
            for (int trial = 0; trial < 500; ++trial) {
                const ArmPlace from = trial == 0 ? ArmPlace{0.0, 300.0, 0.0} : somewhere();
                const ArmPlace to = trial == 0 ? ArmPlace{0.0, 330.0, 0.0} : somewhere();
                const auto moves = movesToward(from, to);
                Assertions::require(moves.has_value() && !moves->empty(), "a way in the box is given");
                ArmPlace at = from;
                for (const MoveShown& move : *moves) {
                    const ArmPlace next = written(move.words);
                    Assertions::require(std::hypot(next.x - at.x, next.y - at.y, next.z - at.z) <= 5.0, "'{}' is longer than 5 mm", move.words);
                    Assertions::require(ArmLimits::holds(next), "'{}' leaves the box", move.words);
                    at = next;
                }
                Assertions::assertTrue(std::abs(at.x - to.x) < 0.006 && std::abs(at.y - to.y) < 0.006 && std::abs(at.z - to.z) < 0.006, "it ends where it was asked");
            }
            Assertions::assertTrue(movesToward(ArmLimits::origin, ArmLimits::origin)->empty(), "and there is no move to where it is");
        })
        .Then("a place out of the box, at either end, or that is not a number is refused whole", [] {
            const ArmPlace in = ArmLimits::origin;
            const double none = std::numeric_limits<double>::quiet_NaN();
            for (const ArmPlace& out : {ArmPlace{30.01, 300, 0}, ArmPlace{-30.01, 300, 0}, ArmPlace{0, 269.9, 0}, ArmPlace{0, 330.1, 0}, ArmPlace{0, 300, -0.01}, ArmPlace{0, 300, 30.01}, ArmPlace{none, 300, 0}, ArmPlace{0, 300, none}}) {
                const auto to = movesToward(in, out);
                const auto from = movesToward(out, in);
                Assertions::assertTrue(!to.has_value() && to.error().code == ErrorCode::InvalidArgument && !from.has_value(), "no move is given to it or from it");
            }
        })
        .Execute();
}};

} // namespace
