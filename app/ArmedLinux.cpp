// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.app.armed
// Role: the program that moves a real arm, started by the window and joined to it by two files (ADR-026).

module;

#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

module worldbolt.app.armed;

import std;
import worldbolt.core;

namespace worldbolt::app {
namespace {

class Started final : public ArmProgram {
public:
    Started(::pid_t program, int in, int out) : program_{program}, in_{in}, out_{out} {}
    Started(const Started&) = delete;
    Started& operator=(const Started&) = delete;
    ~Started() override {
        leave();
        ::close(in_);
        ::close(out_);
        // It ends by itself once nobody asks it anything. It is not killed: it may be stopping the arm.
        for (int i = 0; i < 20; ++i) {
            if (::waitpid(program_, nullptr, WNOHANG) != 0) {
                return;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds{10});
        }
        // It takes longer: it is not waited for here, and leaves nothing behind when it ends.
        std::thread{[program = program_] { ::waitpid(program, nullptr, 0); }}.detach();
    }

    [[nodiscard]] bool tell(std::string_view line) override {
        const std::string whole = std::string{line} + "\n";
        // A program that is gone gives an error, and no signal.
        return ::send(in_, whole.data(), whole.size(), MSG_NOSIGNAL | MSG_DONTWAIT) == static_cast<ssize_t>(whole.size());
    }
    void leave() override { ::shutdown(in_, SHUT_RDWR); }

    [[nodiscard]] Said said(std::chrono::milliseconds patience) override {
        if (!pending_.contains('\n') && !ended_) {
            pollfd waited{.fd = out_, .events = POLLIN, .revents = 0};
            if (::poll(&waited, 1, static_cast<int>(patience.count())) == 1) {
                std::array<char, 4096> bytes{};
                const ssize_t count = ::read(out_, bytes.data(), bytes.size());
                ended_ = count == 0 || (count < 0 && errno != EINTR && errno != EAGAIN);
                pending_.append(bytes.data(), static_cast<std::size_t>(std::max<ssize_t>(count, 0)));
            }
        }
        if (const std::size_t at = pending_.find('\n'); at != std::string::npos) {
            Said next{.line = pending_.substr(0, at)};
            pending_.erase(0, at + 1);
            return next;
        }
        return {.ended = ended_};
    }

private:
    ::pid_t program_;
    int in_;
    int out_;
    bool ended_{false};
    std::string pending_;
};

} // namespace

Result<std::unique_ptr<ArmProgram>> startArmProgram(const std::filesystem::path& program, const std::filesystem::path& port) {
    // All four are closed in what is started, but for the two that become its files: it alone holds its ends, and this program the others.
    std::array<int, 2> asks{-1, -1};
    std::array<int, 2> says{-1, -1};
    if (::socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, asks.data()) != 0) {
        return fail(ErrorCode::Io, std::format("the way to the program that moves the arm cannot be made: {}", std::strerror(errno)));
    }
    if (::pipe2(says.data(), O_CLOEXEC) != 0) {
        const int wrong = errno;
        ::close(asks[0]);
        ::close(asks[1]);
        return fail(ErrorCode::Io, std::format("the way to the program that moves the arm cannot be made: {}", std::strerror(wrong)));
    }
    ::posix_spawn_file_actions_t files{};
    ::posix_spawn_file_actions_init(&files);
    ::posix_spawn_file_actions_adddup2(&files, asks[1], 0);
    ::posix_spawn_file_actions_adddup2(&files, says[1], 1);
    ::posix_spawn_file_actions_adddup2(&files, says[1], 2);
    // The signals that end it reach it, whatever the thread that starts it blocks.
    ::posix_spawnattr_t how{};
    ::sigset_t none{};
    ::sigemptyset(&none);
    ::posix_spawnattr_init(&how);
    ::posix_spawnattr_setsigmask(&how, &none);
    ::posix_spawnattr_setflags(&how, POSIX_SPAWN_SETSIGMASK);
    std::string name = program.string();
    std::string device = port.string();
    std::array<char*, 3> arguments{name.data(), device.data(), nullptr};
    ::pid_t started = 0;
    // The path as it was named: it is not looked for elsewhere.
    const int wrong = ::posix_spawn(&started, name.c_str(), &files, &how, arguments.data(), environ);
    ::posix_spawnattr_destroy(&how);
    ::posix_spawn_file_actions_destroy(&files);
    ::close(asks[1]);
    ::close(says[1]);
    if (wrong != 0) {
        ::close(asks[0]);
        ::close(says[0]);
        return fail(ErrorCode::Io, std::format("'{}' cannot be started: {}", name, std::strerror(wrong)));
    }
    return std::make_unique<Started>(started, asks[0], says[0]);
}

} // namespace worldbolt::app
