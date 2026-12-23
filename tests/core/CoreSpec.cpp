// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/core
// Role: scenarios for worldbolt.core: frame creation and the measures that compare frames.

import std;
import speclab;
import worldbolt.core;

namespace {

using namespace worldbolt;
using speclab::core::Assertions;

Frame makeFrame(FrameGeometry geometry, float value) {
    auto frame = Frame::create(geometry, 0, Timestamp{0});
    Assertions::require(frame.has_value(), "a {}x{} frame must be creatable", geometry.width, geometry.height);
    std::ranges::fill(frame->pixels(), value);
    return *frame;
}

const speclab::Register createsBlackFrame{"A new frame is black and keeps its identity", "core,unit", [] {
    return speclab::Test("CORE-FRAME-001")
        .Then("the frame has the asked geometry, sequence and time, and every pixel is 0", [] {
            const auto frame = Frame::create({4, 3}, 7, Timestamp{std::chrono::milliseconds{250}});
            Assertions::require(frame.has_value(), "a 4x3 frame must be creatable");
            Assertions::assertEqual(12, frame->pixels().size());
            Assertions::assertEqual(7, frame->sequence());
            Assertions::assertTrue(frame->time() == std::chrono::milliseconds{250}, "time is kept");
            Assertions::assertTrue(std::ranges::all_of(frame->pixels(), [](float p) { return p == 0.0F; }),
                                   "every pixel starts at 0");
        })
        .Execute();
}};

const speclab::Register refusesInvalidGeometry{"A frame with an invalid geometry is refused", "core,unit", [] {
    return speclab::Test("CORE-FRAME-002")
        .Then("empty and oversized geometries give InvalidArgument", [] {
            for (const FrameGeometry geometry : {FrameGeometry{0, 8}, FrameGeometry{8, 0},
                                                 FrameGeometry{FrameGeometry::maxSide + 1, 8},
                                                 FrameGeometry{8, FrameGeometry::maxSide + 1}}) {
                const auto frame = Frame::create(geometry, 0, Timestamp{0});
                Assertions::require(!frame.has_value(), "{}x{} must be refused", geometry.width, geometry.height);
                Assertions::assertTrue(frame.error().code == ErrorCode::InvalidArgument, "InvalidArgument");
            }
            Assertions::assertTrue(Frame::create({FrameGeometry::maxSide, 1}, 0, Timestamp{0}).has_value(),
                                   "the largest side is accepted");
        })
        .Execute();
}};

const speclab::Register pixelAccessIsRowMajor{"Pixels are stored row by row", "core,unit", [] {
    return speclab::Test("CORE-FRAME-003")
        .Then("at(x, y) is pixel y * width + x", [] {
            auto frame = makeFrame({3, 2}, 0.0F);
            frame.at(2, 1) = 0.5F;
            Assertions::assertEqual(0.5F, frame.pixels()[5]);
        })
        .Execute();
}};

const speclab::Register measuresKnownError{"The mean squared error of two frames is the mean of the squared differences", "core,unit", [] {
    return speclab::Test("CORE-MSE-001")
        .Then("identical frames give 0 and a uniform difference of 0.5 gives 0.25", [] {
            const auto a = makeFrame({8, 8}, 0.25F);
            const auto b = makeFrame({8, 8}, 0.75F);
            const auto same = meanSquaredError(a, a);
            const auto different = meanSquaredError(a, b);
            Assertions::require(same.has_value() && different.has_value(), "both comparisons must succeed");
            Assertions::assertEqual(0.0, *same);
            Assertions::assertNear(0.25, *different, 1e-12, "mean squared error");
        })
        .Execute();
}};

const speclab::Register refusesDifferentGeometries{"Frames of different geometries cannot be compared", "core,unit", [] {
    return speclab::Test("CORE-MSE-002")
        .Then("the comparison gives ShapeMismatch, even with the same pixel count", [] {
            const auto error = meanSquaredError(makeFrame({4, 2}, 0.0F), makeFrame({2, 4}, 0.0F));
            Assertions::require(!error.has_value(), "a 4x2 and a 2x4 frame must not be comparable");
            Assertions::assertTrue(error.error().code == ErrorCode::ShapeMismatch, "ShapeMismatch");
        })
        .Execute();
}};

const speclab::Register convertsToDecibels{"PSNR is -10 log10 of the mean squared error", "core,unit", [] {
    return speclab::Test("CORE-PSNR-001")
        .Then("0.01 gives 20 dB and 0 gives infinity", [] {
            Assertions::assertNear(20.0, peakSignalToNoiseRatio(0.01), 1e-9, "PSNR of 0.01");
            Assertions::assertTrue(std::isinf(peakSignalToNoiseRatio(0.0)), "no error is an infinite PSNR");
        })
        .Execute();
}};

} // namespace
