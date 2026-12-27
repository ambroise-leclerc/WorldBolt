// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.arm
// Role: the serial port of an arm on Linux, with no library (ADR-025). The only file that opens a
//       serial port, and the only one that writes to an arm: what it writes is `wordsOf` a question.

module;

#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <poll.h>
#include <sys/file.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <termios.h>
#include <unistd.h>

module worldbolt.arm;

import std;
import worldbolt.core;

namespace worldbolt {

namespace {

constexpr std::size_t longestLine = 1024;
/// What is read of what is still there once the time is over. More is a device that does not stop.
constexpr std::size_t mostWaiting = 65536;

/// Another program that has the device open, as the system tells this user: its number, or nothing. The programs of another user
/// are not shown to this one, and are not found.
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

class SerialArm final : public ArmLink {
public:
    explicit SerialArm(std::filesystem::path path) : path_{std::move(path)} {}
    ~SerialArm() override {
        if (file_ >= 0) {
            if (alone_) { // another reader may have made it so, which this one was refused for
                ::ioctl(file_, TIOCNXCL);
            }
            ::close(file_);
        }
    }

    [[nodiscard]] Result<void> start() {
        file_ = ::open(path_.c_str(), O_RDWR | O_NOCTTY | O_NONBLOCK | O_CLOEXEC);
        if (file_ < 0) {
            return errno == EBUSY ? fail(ErrorCode::Io, std::format("the port '{}' is used by another program", path_.string())) : failed("cannot be opened");
        }
        termios settings{};
        if (::tcgetattr(file_, &settings) != 0) {
            return fail(ErrorCode::Unsupported, std::format("'{}' is not a serial port", path_.string()));
        }
        // For this program alone: whoever opens it next is refused, and who locked it already is not disturbed.
        if (::flock(file_, LOCK_EX | LOCK_NB) != 0) {
            return fail(ErrorCode::Io, std::format("the port '{}' is used by another program", path_.string()));
        }
        if (::ioctl(file_, TIOCEXCL) != 0) {
            return failed("cannot be kept for this program alone");
        }
        alone_ = true;
        // Nobody can open it any more; who had it open before still has it.
        struct stat port{};
        if (::fstat(file_, &port) != 0) {
            return failed("cannot be looked at");
        }
        if (const auto other = whoElseHas(port.st_rdev)) {
            return fail(ErrorCode::Io, std::format("the port '{}' is used by another program, number {}", path_.string(), *other));
        }
        ::cfmakeraw(&settings);
        settings.c_cflag |= CLOCAL | CREAD;
        settings.c_cflag &= ~static_cast<tcflag_t>(CSTOPB | CRTSCTS | HUPCL); // one stop bit, no flow control, and nothing said to the arm when the port is closed
        if (::cfsetispeed(&settings, B115200) != 0 || ::cfsetospeed(&settings, B115200) != 0 || ::tcsetattr(file_, TCSANOW, &settings) != 0) {
            return failed("cannot be set to 115200 bauds");
        }
        return {};
    }

    [[nodiscard]] Result<void> ask(ArmQuestion question) override {
        const std::string_view words = wordsOf(question);
        if (words.empty()) {
            return fail(ErrorCode::InvalidArgument, "this is not a question for an arm");
        }
        const std::string sent = std::format("{}\n", words);
        // A few bytes into an empty port: they go at once, or the port is not one to go on with.
        const ssize_t written = ::write(file_, sent.data(), sent.size());
        if (written < 0) {
            return failed("cannot be written to");
        }
        if (static_cast<std::size_t>(written) != sent.size()) {
            return fail(ErrorCode::Io, std::format("the port '{}' took a part of a question only", path_.string()));
        }
        return {};
    }

    [[nodiscard]] Result<std::optional<std::string>> line(std::chrono::milliseconds patience) override {
        const auto until = std::chrono::steady_clock::now() + patience;
        std::size_t late = 0; // read once the time was over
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
                // What is shown is what can be read: a byte that is no plain character is said to be one.
                std::ranges::replace_if(whole, [](char c) { return c < ' ' || c > '~'; }, '?');
                return whole;
            }
            if (pending_.size() > longestLine) {
                return fail(ErrorCode::Format, std::format("what is at '{}' sent {} bytes and no end of line", path_.string(), pending_.size()));
            }
            const auto left = std::chrono::ceil<std::chrono::milliseconds>(until - std::chrono::steady_clock::now());
            pollfd waited{.fd = file_, .events = POLLIN, .revents = 0};
            const int ready = ::poll(&waited, 1, static_cast<int>(std::max<std::int64_t>(0, left.count())));
            if (ready < 0 && errno != EINTR) {
                return failed("cannot be waited for");
            }
            const bool over = std::chrono::steady_clock::now() >= until;
            if (ready == 0 && over) {
                return std::nullopt; // and nothing is left in the port
            }
            if (ready > 0) {
                std::array<char, 256> bytes{};
                const ssize_t count = ::read(file_, bytes.data(), bytes.size());
                if (count > 0) {
                    late += over ? static_cast<std::size_t>(count) : 0;
                    if (late > mostWaiting) {
                        return fail(ErrorCode::Format, std::format("what is at '{}' does not stop sending", path_.string()));
                    }
                    pending_.append(bytes.data(), static_cast<std::size_t>(count));
                    continue;
                }
                if (count == 0 || (errno != EAGAIN && errno != EINTR)) {
                    return fail(ErrorCode::Io, std::format("the port '{}' is gone", path_.string()));
                }
            }
        }
    }

    [[nodiscard]] bool midLine() const noexcept override { return !pending_.empty(); }

private:
    [[nodiscard]] std::unexpected<Error> failed(std::string_view what) const {
        return fail(ErrorCode::Io, std::format("the port '{}' {}: {}", path_.string(), what, std::strerror(errno)));
    }

    std::filesystem::path path_;
    int file_{-1};
    bool alone_{false}; ///< This reader made the port exclusive.
    std::string pending_; ///< What came after the last whole line.
};

} // namespace

Result<std::shared_ptr<ArmLink>> openArm(const std::filesystem::path& port) {
    auto arm = std::make_shared<SerialArm>(port);
    if (auto started = arm->start(); !started) {
        return std::unexpected(started.error());
    }
    return arm;
}

} // namespace worldbolt
