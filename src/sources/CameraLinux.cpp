// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.sources.camera
// Role: a camera read through the video interface of the Linux kernel (V4L2), with no library
//       (ADR-024). The only file that includes linux/videodev2.h.

module;

#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <linux/videodev2.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

module worldbolt.sources.camera;

import std;
import worldbolt.core;

namespace worldbolt {

namespace {

/// How long an image is waited for. A camera takes a tenth of a second to start, and a few when it wakes.
constexpr int waitedMilliseconds = 5000;
/// The buffers the driver fills while the session computes.
constexpr std::uint32_t buffersAsked = 4;

[[nodiscard]] int asked(int file, unsigned long request, void* argument) noexcept {
    int done = 0;
    do {
        done = ::ioctl(file, request, argument);
    } while (done == -1 && errno == EINTR);
    return done;
}

class LinuxCamera final : public CameraDevice {
public:
    explicit LinuxCamera(std::filesystem::path path) : path_{std::move(path)} {}

    ~LinuxCamera() override {
        if (file_ < 0) {
            return;
        }
        int type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        static_cast<void>(asked(file_, VIDIOC_STREAMOFF, &type));
        for (const Buffer& buffer : buffers_) {
            ::munmap(buffer.start, buffer.length);
        }
        ::close(file_);
    }

    [[nodiscard]] Result<void> start() {
        file_ = ::open(path_.c_str(), O_RDWR | O_NONBLOCK | O_CLOEXEC);
        if (file_ < 0) {
            return fail(ErrorCode::Io, std::format("cannot open the camera '{}': {}", path_.string(), std::strerror(errno)));
        }
        v4l2_capability can{};
        if (asked(file_, VIDIOC_QUERYCAP, &can) == -1) {
            return fail(ErrorCode::Unsupported, std::format("'{}' is not a camera", path_.string()));
        }
        const std::uint32_t capabilities = (can.capabilities & V4L2_CAP_DEVICE_CAPS) != 0 ? can.device_caps : can.capabilities;
        if ((capabilities & V4L2_CAP_VIDEO_CAPTURE) == 0 || (capabilities & V4L2_CAP_STREAMING) == 0) {
            return fail(ErrorCode::Unsupported, std::format("'{}' gives no images: a camera often has a second path that only describes them", path_.string()));
        }
        v4l2_format format{};
        format.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        format.fmt.pix.width = 640;
        format.fmt.pix.height = 480;
        format.fmt.pix.pixelformat = V4L2_PIX_FMT_YUYV;
        format.fmt.pix.field = V4L2_FIELD_NONE;
        if (asked(file_, VIDIOC_S_FMT, &format) == -1) {
            return failed("cannot be asked for images");
        }
        if (format.fmt.pix.pixelformat != V4L2_PIX_FMT_YUYV) {
            return fail(ErrorCode::Unsupported, std::format("the camera '{}' gives no images that are not compressed (YUYV): others are not read", path_.string()));
        }
        const auto* const name = reinterpret_cast<const char*>(can.card);
        format_.name.assign(name, ::strnlen(name, sizeof can.card));
        format_.geometry = {.width = format.fmt.pix.width, .height = format.fmt.pix.height};
        format_.bytesPerRow = std::max<std::size_t>(format.fmt.pix.bytesperline, std::size_t{2} * format.fmt.pix.width);
        v4l2_streamparm rate{};
        rate.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        const v4l2_fract& each = rate.parm.capture.timeperframe;
        format_.framesPerSecond = asked(file_, VIDIOC_G_PARM, &rate) == 0 && each.numerator != 0 && each.denominator != 0 ? static_cast<double>(each.denominator) / each.numerator : 0.0;

        v4l2_requestbuffers wanted{};
        wanted.count = buffersAsked;
        wanted.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        wanted.memory = V4L2_MEMORY_MMAP;
        if (asked(file_, VIDIOC_REQBUFS, &wanted) == -1) {
            return failed("cannot be read");
        }
        if (wanted.count < 2) {
            return fail(ErrorCode::Unsupported, std::format("the camera '{}' has too few buffers to be read as it goes", path_.string()));
        }
        for (std::uint32_t index = 0; index < wanted.count; ++index) {
            v4l2_buffer buffer = described(index);
            if (asked(file_, VIDIOC_QUERYBUF, &buffer) == -1) {
                return failed("does not say where its images are");
            }
            void* const start = ::mmap(nullptr, buffer.length, PROT_READ, MAP_SHARED, file_, buffer.m.offset);
            if (start == MAP_FAILED) {
                return failed("does not give its images to be read");
            }
            buffers_.push_back({start, buffer.length});
            if (asked(file_, VIDIOC_QBUF, &buffer) == -1) {
                return failed("does not take its buffers");
            }
        }
        int type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        if (asked(file_, VIDIOC_STREAMON, &type) == -1) {
            return failed("cannot be started");
        }
        return {};
    }

    [[nodiscard]] const CameraFormat& format() const noexcept override { return format_; }

    [[nodiscard]] Result<CameraImage> newest() override {
        const std::lock_guard lock{mutex_};
        const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds{waitedMilliseconds};
        while (true) {
            std::optional<v4l2_buffer> kept;
            std::size_t taken = 0;
            while (true) {
                v4l2_buffer buffer = described(0);
                if (asked(file_, VIDIOC_DQBUF, &buffer) == -1) {
                    if (errno == EAGAIN) {
                        break;
                    }
                    return failed("no longer gives images");
                }
                ++taken;
                if (kept) {
                    if (const auto back = giveBack(*kept); !back) {
                        return std::unexpected(back.error());
                    }
                }
                kept = buffer;
            }
            // With every buffer full the camera had nowhere to put what came next: even the last of them waited.
            const bool waited = taken >= buffers_.size();
            if (kept) {
                const bool whole = (kept->flags & V4L2_BUF_FLAG_ERROR) == 0 && kept->bytesused >= format_.bytesPerRow * format_.geometry.height && kept->bytesused <= buffers_[kept->index].length;
                CameraImage image;
                if (whole && !waited) {
                    const auto* const start = static_cast<const std::uint8_t*>(buffers_[kept->index].start);
                    image.bytes.assign(start, start + kept->bytesused);
                    image.sequence = count(kept->sequence);
                    // A driver that does not say on what clock its times are is not believed: the image is of when it came.
                    image.timed = (kept->flags & V4L2_BUF_FLAG_TIMESTAMP_MASK) == V4L2_BUF_FLAG_TIMESTAMP_MONOTONIC;
                    image.time = image.timed
                                     ? Timestamp{std::chrono::seconds{kept->timestamp.tv_sec} + std::chrono::microseconds{kept->timestamp.tv_usec}}
                                     : std::chrono::duration_cast<Timestamp>(std::chrono::steady_clock::now().time_since_epoch());
                }
                if (const auto back = giveBack(*kept); !back) {
                    return std::unexpected(back.error());
                }
                if (!image.bytes.empty()) {
                    return image;
                }
            }
            const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(until - std::chrono::steady_clock::now()).count();
            pollfd ready{.fd = file_, .events = POLLIN, .revents = 0};
            const int found = left > 0 ? ::poll(&ready, 1, static_cast<int>(left)) : 0;
            if (found == 0) {
                return fail(ErrorCode::Io, std::format("the camera '{}' gave no whole image in {} s", path_.string(), waitedMilliseconds / 1000));
            }
            if (found == -1 && errno != EINTR) {
                return failed("cannot be waited for");
            }
            if (found > 0 && (ready.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) {
                return fail(ErrorCode::Io, std::format("the camera '{}' stopped: it may have been unplugged", path_.string()));
            }
        }
    }

private:
    struct Buffer {
        void* start;
        std::size_t length;
    };

    [[nodiscard]] static v4l2_buffer described(std::uint32_t index) noexcept {
        v4l2_buffer buffer{};
        buffer.index = index;
        buffer.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        buffer.memory = V4L2_MEMORY_MMAP;
        return buffer;
    }

    [[nodiscard]] Result<void> giveBack(v4l2_buffer& buffer) {
        if (asked(file_, VIDIOC_QBUF, &buffer) == -1) {
            return failed("no longer takes its buffers");
        }
        return {};
    }

    /// The driver counts on 32 bits: a count that goes back went round.
    [[nodiscard]] std::uint64_t count(std::uint32_t sequence) noexcept {
        counted_ += static_cast<std::uint32_t>(sequence - static_cast<std::uint32_t>(counted_));
        return counted_;
    }

    [[nodiscard]] std::unexpected<Error> failed(std::string_view what) const {
        return fail(ErrorCode::Io, std::format("the camera '{}' {}: {}", path_.string(), what, std::strerror(errno)));
    }

    std::filesystem::path path_;
    int file_{-1};
    CameraFormat format_;
    std::vector<Buffer> buffers_;
    std::uint64_t counted_{0};
    std::mutex mutex_;
};

} // namespace

Result<std::shared_ptr<CameraDevice>> openCamera(const std::filesystem::path& path) {
    static std::mutex mutex;
    static std::map<std::filesystem::path, std::weak_ptr<CameraDevice>> open;
    std::error_code ignored;
    const std::filesystem::path real = std::filesystem::weakly_canonical(path, ignored);
    const std::lock_guard lock{mutex};
    if (auto already = open[real].lock()) {
        return already;
    }
    auto camera = std::make_shared<LinuxCamera>(path);
    if (const auto started = camera->start(); !started) {
        return std::unexpected(started.error());
    }
    open[real] = camera;
    return camera;
}

} // namespace worldbolt
