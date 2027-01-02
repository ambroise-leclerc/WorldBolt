// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.mover
// Role: the serial port of an arm that is moved, and the files of the program that asks, on Linux. With
//       src/arm/ArmLinux.cpp, which only reads, the only file that opens a serial port (ADR-026). It writes the
//       words of a question, of a checked move, and of the stop.

module;

#include <cerrno>
#include <csignal>
#include <cstring>
#include <fcntl.h>
#include <poll.h>
#include <sys/file.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <termios.h>
#include <unistd.h>

module worldbolt.mover;

import std;

namespace worldbolt::mover {

namespace {

constexpr std::size_t longestLine = 1024;
constexpr std::chrono::milliseconds emptying{20}; ///< To read what is there already, when no time is given to wait for more.

/// Another program that this user is shown to have the device open.
[[nodiscard]] std::optional<std::string> whoElseHas(dev_t device) {
    const std::string self = std::to_string(::getpid());
    std::error_code ignored;
    for (std::filesystem::directory_iterator program{"/proc", ignored}, none; program != none; program.increment(ignored)) {
        const std::string number = program->path().filename().string();
        if (number == self || !std::ranges::all_of(number, [](char c) { return c >= '0' && c <= '9'; })) {
            continue;
        }
        std::error_code unseen;
        for (std::filesystem::directory_iterator file{program->path() / "fd", unseen}, last; !unseen && file != last; file.increment(unseen)) {
            struct stat open{};
            if (::stat(file->path().c_str(), &open) == 0 && S_ISCHR(open.st_mode) && open.st_rdev == device) {
                return number;
            }
        }
    }
    return std::nullopt;
}

class SerialPort final : public Port {
public:
    explicit SerialPort(std::filesystem::path path) : path_{std::move(path)} {}
    ~SerialPort() override {
        if (file_ >= 0) {
            if (alone_) {
                ::ioctl(file_, TIOCNXCL);
            }
            ::close(file_);
        }
    }

    [[nodiscard]] std::expected<void, std::string> start() {
        file_ = ::open(path_.c_str(), O_RDWR | O_NOCTTY | O_NONBLOCK | O_CLOEXEC);
        if (file_ < 0) {
            return failed("cannot be opened");
        }
        termios settings{};
        if (::tcgetattr(file_, &settings) != 0) {
            return failed("is not a serial port");
        }
        if (::flock(file_, LOCK_EX | LOCK_NB) != 0) {
            return std::unexpected(std::format("the port '{}' is used by another program", path_.string()));
        }
        if (::ioctl(file_, TIOCEXCL) != 0) {
            return failed("cannot be kept for this program alone");
        }
        alone_ = true;
        struct stat port{};
        if (::fstat(file_, &port) != 0) {
            return failed("cannot be looked at");
        }
        if (const auto other = whoElseHas(port.st_rdev)) {
            return std::unexpected(std::format("the port '{}' is used by another program, number {}", path_.string(), *other));
        }
        ::cfmakeraw(&settings);
        settings.c_cflag |= CLOCAL | CREAD;
        settings.c_cflag &= ~static_cast<tcflag_t>(CSTOPB | CRTSCTS | HUPCL);
        if (::cfsetispeed(&settings, B115200) != 0 || ::cfsetospeed(&settings, B115200) != 0 || ::tcsetattr(file_, TCSANOW, &settings) != 0) {
            return failed("cannot be set to 115200 bauds");
        }
        return {};
    }

    [[nodiscard]] std::expected<void, std::string> ask(Question question) override {
        const std::string_view words = wordsOf(question);
        return words.empty() ? std::unexpected(std::string{"this is not a question for an arm"}) : write(std::format("{}\n", words));
    }
    [[nodiscard]] std::expected<void, std::string> move(const Step& step) override { return write(step.words() + "\n"); }
    [[nodiscard]] std::expected<void, std::string> stop() override {
        // The firmware looks for the stop at the start of a line only, so a line that was cut has to be ended. It is ended as it was meant to be:
        // a move without its last numbers would be another move, that nothing checked.
        std::string left = std::format("{}{}\n", rest_, stopWords);
        const auto until = std::chrono::steady_clock::now() + Limits::answer; // a port that is full is waited for
        while (true) {
            const ssize_t written = ::write(file_, left.data(), left.size());
            if (written < 0 && errno != EAGAIN && errno != EINTR) {
                return failed("cannot be written to");
            }
            left.erase(0, static_cast<std::size_t>(std::max<ssize_t>(written, 0)));
            if (left.empty()) {
                return {};
            }
            const auto time = std::chrono::ceil<std::chrono::milliseconds>(until - std::chrono::steady_clock::now());
            if (time.count() <= 0) {
                return std::unexpected(std::format("the port '{}' takes nothing more", path_.string()));
            }
            pollfd waited{.fd = file_, .events = POLLOUT, .revents = 0};
            static_cast<void>(::poll(&waited, 1, static_cast<int>(time.count())));
        }
    }

    [[nodiscard]] std::expected<std::optional<std::string>, std::string> line(std::chrono::milliseconds patience) override {
        const auto until = std::chrono::steady_clock::now() + patience;
        while (true) {
            if (const std::size_t end = pending_.find('\n'); end != std::string::npos) {
                std::string whole = pending_.substr(0, end);
                pending_.erase(0, end + 1);
                while (!whole.empty() && (whole.back() == '\r' || whole.back() == ' ')) {
                    whole.pop_back();
                }
                if (whole.empty()) {
                    continue;
                }
                std::ranges::replace_if(whole, [](char c) { return c < ' ' || c > '~'; }, '?');
                return whole;
            }
            if (pending_.size() > longestLine) {
                return std::unexpected(std::format("what is at '{}' sent {} bytes and no end of line", path_.string(), pending_.size()));
            }
            const auto left = std::chrono::ceil<std::chrono::milliseconds>(until - std::chrono::steady_clock::now());
            pollfd waited{.fd = file_, .events = POLLIN, .revents = 0};
            const int ready = ::poll(&waited, 1, static_cast<int>(std::max<std::int64_t>(0, left.count())));
            if (ready < 0 && errno != EINTR) {
                return failed("cannot be waited for");
            }
            const auto now = std::chrono::steady_clock::now();
            if (now >= until && (ready <= 0 || patience.count() > 0)) {
                return std::nullopt; // the time is over, even if bytes still come
            }
            if (now >= until + emptying) {
                return std::unexpected(std::format("what is at '{}' does not stop sending", path_.string()));
            }
            if (ready > 0) {
                std::array<char, 256> bytes{};
                const ssize_t count = ::read(file_, bytes.data(), bytes.size());
                if (count > 0) {
                    pending_.append(bytes.data(), static_cast<std::size_t>(count));
                } else if (count == 0 || (errno != EAGAIN && errno != EINTR)) {
                    return std::unexpected(std::format("the port '{}' is gone", path_.string()));
                }
            }
        }
    }

private:
    [[nodiscard]] std::expected<void, std::string> write(const std::string& bytes) {
        const ssize_t written = ::write(file_, bytes.data(), bytes.size());
        if (written < 0) {
            return failed("cannot be written to");
        }
        rest_ = bytes.substr(static_cast<std::size_t>(written));
        return rest_.empty() ? std::expected<void, std::string>{} : std::unexpected(std::format("the port '{}' took a part of a line only", path_.string()));
    }
    [[nodiscard]] std::unexpected<std::string> failed(std::string_view what) const {
        return std::unexpected(std::format("the port '{}' {}: {}", path_.string(), what, std::strerror(errno)));
    }

    std::filesystem::path path_;
    int file_{-1};
    bool alone_{false};
    std::string rest_; ///< What the port did not take of the last line, when it took a part of it.
    std::string pending_;
};

volatile std::sig_atomic_t ended = 0;

} // namespace

std::expected<std::unique_ptr<Port>, std::string> openPort(const std::filesystem::path& path) {
    auto port = std::make_unique<SerialPort>(path);
    if (auto started = port->start(); !started) {
        return std::unexpected(started.error());
    }
    return port;
}

void serve(std::unique_ptr<Port> port, int in, int out) {
    ended = 0;
    struct sigaction end{};
    end.sa_handler = [](int) { ended = 1; };
    for (const int signal : {SIGINT, SIGTERM, SIGHUP}) {
        ::sigaction(signal, &end, nullptr);
    }
    struct sigaction none{};
    none.sa_handler = SIG_IGN;
    ::sigaction(SIGPIPE, &none, nullptr);

    std::string pending; // what the program that asks wrote and that was not looked at
    bool gone = false;
    // When a line came is not known, only that none was there at the last look: it is given the time of that look, the earliest it can
    // have come, so that a wait for the arm never makes the program that asks look alive for longer than it was.
    auto empty = Mover::Clock::now();
    auto last = empty;
    auto held = empty; // the same of the last line that says that the control is held
    const auto waits = [&](std::string_view line) { return pending.starts_with(std::format("{}\n", line)) || pending.contains(std::format("\n{}\n", line)); };
    // Takes what is there, without waiting for more than `patience`.
    const auto take = [&](int patience) {
        while (!gone && pending.size() <= longestLine) {
            pollfd waited{.fd = in, .events = POLLIN, .revents = 0};
            const int ready = ::poll(&waited, 1, std::exchange(patience, 0));
            if (ready == 0) {
                empty = Mover::Clock::now();
            }
            if (ready != 1) {
                return;
            }
            std::array<char, 256> bytes{};
            const ssize_t count = ::read(in, bytes.data(), bytes.size());
            gone = count == 0 || (count < 0 && errno != EAGAIN && errno != EINTR);
            if (std::ranges::contains(bytes.begin(), bytes.begin() + std::max<ssize_t>(count, 0), '\n')) {
                last = empty; // a line that has no end says nothing
            }
            // The lines that are whole since this read, the first of which may have begun before it.
            const std::size_t whole = pending.rfind('\n') + 1; // 0 when there is none
            pending.append(bytes.data(), static_cast<std::size_t>(std::max<ssize_t>(count, 0)));
            const std::string_view news = std::string_view{pending}.substr(whole);
            if (news.starts_with("held\n") || news.contains("\nheld\n")) {
                held = empty;
            }
        }
    };
    Mover mover{std::move(port),
                [&](const std::string& line) {
                    // With its time: this is what is kept of a run (ADR-025, point 20), by the one that reads it.
                    const std::string whole = std::format("{:%FT%TZ} {}\n", std::chrono::floor<std::chrono::milliseconds>(std::chrono::system_clock::now()), line);
                    pollfd ready{.fd = out, .events = POLLOUT, .revents = 0};
                    // A pipe that is ready takes a line this short whole; one that is full is not waited for.
                    return ::poll(&ready, 1, 0) == 1 && (ready.revents & POLLOUT) != 0 && ::write(out, whole.data(), whole.size()) == static_cast<ssize_t>(whole.size());
                },
                [&]() -> Mover::Asker {
                    take(0);
                    if (ended != 0) {
                        return {.amiss = "the program was told to end", .last = last};
                    }
                    if (gone) {
                        return {.amiss = "the program that asks is gone", .last = last};
                    }
                    // A stop does not wait for the lines that were written before it.
                    if (waits("stop")) {
                        return {.amiss = "it was asked to", .last = last};
                    }
                    return {.amiss = pending.size() > longestLine ? "the program that asks sent too much at once" : "", .last = last, .held = held, .released = waits("released")};
                }};
    // A failure of this program stops the arm too, as far as it still can. No scenario makes one.
    try {
        while (!mover.over()) {
            take(pending.contains('\n') ? 0 : 20);
            if (const std::size_t at = pending.find('\n'); at != std::string::npos) {
                const std::string line = pending.substr(0, at);
                // The stop is seen in what is pending: it is left there until it was.
                if (line != "stop") {
                    pending.erase(0, at + 1);
                }
                mover.heard(line);
            }
            mover.tick();
        }
    } catch (const std::exception& error) {
        mover.stop(std::format("this program failed: {}", error.what()));
    }
}

} // namespace worldbolt::mover
