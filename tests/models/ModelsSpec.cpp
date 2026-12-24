// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/models
// Role: scenarios for the two reference predictors of worldbolt.models.

import std;
import speclab;
import worldbolt.core;
import worldbolt.models;

namespace {

using namespace worldbolt;
using speclab::core::Assertions;

Frame uniformFrame(float value, std::uint64_t sequence, FrameGeometry geometry = {4, 4}) {
    auto frame = Frame::create(geometry, sequence, Timestamp{std::chrono::milliseconds{100} * sequence});
    Assertions::require(frame.has_value(), "the frame must be creatable");
    std::ranges::fill(frame->pixels(), value);
    return *frame;
}

void observe(WorldModel& model, const Frame& frame) {
    Assertions::require(model.observe(frame).has_value(), "frame {} must be accepted", frame.sequence());
}

void requireError(const Result<Frame>& result, ErrorCode expected, std::string_view what) {
    Assertions::require(!result.has_value(), "{} must fail", what);
    Assertions::require(result.error().code == expected, "{} must give '{}', not '{}'", what, toString(expected),
                        toString(result.error().code));
}

const speclab::Register persistenceRepeats{"Persistence predicts the last observed frame", "models,unit", [] {
    return speclab::Test("MOD-PERSIST-001")
        .Then("the prediction has the last pixels, and the sequence and time of the frame to come", [] {
            PersistenceModel model;
            observe(model, uniformFrame(0.2F, 4));
            observe(model, uniformFrame(0.6F, 5));
            const auto next = model.predict(1);
            const auto later = model.predict(3);
            Assertions::require(next.has_value() && later.has_value(), "both predictions must succeed");
            Assertions::assertTrue(std::ranges::all_of(next->pixels(), [](float p) { return p == 0.6F; }), "pixels");
            Assertions::assertEqual(6, next->sequence());
            Assertions::assertTrue(next->time() == std::chrono::milliseconds{600}, "one period after the last frame");
            Assertions::assertEqual(8, later->sequence());
            Assertions::assertTrue(later->time() == std::chrono::milliseconds{800}, "three periods after");
        })
        .Execute();
}};

const speclab::Register persistenceNeedsOneFrame{"Persistence is not ready before its first frame", "models,unit", [] {
    return speclab::Test("MOD-PERSIST-002")
        .Then("predict gives NotReady before an observation and after a reset, and refuses horizon 0", [] {
            PersistenceModel model;
            requireError(model.predict(1), ErrorCode::NotReady, "a prediction with no observation");
            observe(model, uniformFrame(0.5F, 0));
            Assertions::assertTrue(model.predict(1).has_value(), "one observation is enough");
            requireError(model.predict(0), ErrorCode::InvalidArgument, "a horizon of 0");
            model.reset();
            requireError(model.predict(1), ErrorCode::NotReady, "a prediction after a reset");
        })
        .Execute();
}};

const speclab::Register linearFollowsARamp{"Linear extrapolation continues a constant change exactly", "models,unit", [] {
    return speclab::Test("MOD-LINEAR-001")
        .Then("0.25 then 0.375 gives 0.5 one step ahead and 0.625 two steps ahead", [] {
            LinearExtrapolationModel model;
            observe(model, uniformFrame(0.25F, 0));
            observe(model, uniformFrame(0.375F, 1));
            const auto one = model.predict(1);
            const auto two = model.predict(2);
            Assertions::require(one.has_value() && two.has_value(), "both predictions must succeed");
            Assertions::assertTrue(std::ranges::all_of(one->pixels(), [](float p) { return p == 0.5F; }), "one step");
            Assertions::assertTrue(std::ranges::all_of(two->pixels(), [](float p) { return p == 0.625F; }), "two steps");
            Assertions::assertEqual(2, one->sequence());
            Assertions::assertTrue(two->time() == std::chrono::milliseconds{300}, "two periods after the last frame");
        })
        .Execute();
}};

const speclab::Register linearStaysInRange{"Linear extrapolation never leaves [0, 1]", "models,unit", [] {
    return speclab::Test("MOD-LINEAR-002")
        .Then("a rise towards 1 saturates at 1 and a fall towards 0 saturates at 0", [] {
            LinearExtrapolationModel rising;
            observe(rising, uniformFrame(0.5F, 0));
            observe(rising, uniformFrame(0.9F, 1));
            LinearExtrapolationModel falling;
            observe(falling, uniformFrame(0.5F, 0));
            observe(falling, uniformFrame(0.1F, 1));
            const auto high = rising.predict(1);
            const auto low = falling.predict(1);
            Assertions::require(high.has_value() && low.has_value(), "both predictions must succeed");
            Assertions::assertTrue(std::ranges::all_of(high->pixels(), [](float p) { return p == 1.0F; }), "clamped to 1");
            Assertions::assertTrue(std::ranges::all_of(low->pixels(), [](float p) { return p == 0.0F; }), "clamped to 0");
        })
        .Execute();
}};

const speclab::Register linearNeedsTwoFrames{"Linear extrapolation is not ready before its second frame", "models,unit", [] {
    return speclab::Test("MOD-LINEAR-003")
        .Then("predict gives NotReady with zero or one observation", [] {
            LinearExtrapolationModel model;
            requireError(model.predict(1), ErrorCode::NotReady, "a prediction with no observation");
            observe(model, uniformFrame(0.5F, 0));
            requireError(model.predict(1), ErrorCode::NotReady, "a prediction with one observation");
            observe(model, uniformFrame(0.5F, 1));
            Assertions::assertTrue(model.predict(1).has_value(), "two observations are enough");
            requireError(model.predict(0), ErrorCode::InvalidArgument, "a horizon of 0");
        })
        .Execute();
}};

/// A frame of one row whose pixels are the given values.
Frame rowFrame(std::initializer_list<float> values, std::uint64_t sequence) {
    auto frame = Frame::create({static_cast<std::uint32_t>(values.size()), 1}, sequence, Timestamp{std::chrono::milliseconds{100} * sequence});
    Assertions::require(frame.has_value(), "the frame must be creatable");
    std::ranges::copy(values, frame->pixels().begin());
    return *frame;
}

const speclab::Register shiftFollowsTheProbe{"Shifted persistence moves the last frame as the probe was moved", "models,unit", [] {
    return speclab::Test("MOD-SHIFT-001")
        .Then("a probe moved to the right sees the scene to the left, by whole columns or parts of one; without an action it is persistence", [] {
            const auto created = ProbeShiftModel::create(0.001); // a column is a millimetre
            Assertions::require(created.has_value(), "the model must be creatable");
            ProbeShiftModel& model = **created;
            Assertions::assertEqual("shifted persistence", model.name());
            requireError(model.predict(1), ErrorCode::NotReady, "predicting before a frame");
            observe(model, rowFrame({0.0F, 0.2F, 0.4F, 0.6F, 0.8F}, 3));
            const auto same = model.predict(1);
            Assertions::require(same.has_value(), "one frame is enough");
            Assertions::assertTrue(std::ranges::equal(same->pixels(), std::array{0.0F, 0.2F, 0.4F, 0.6F, 0.8F}), "without an action, the last frame");
            Assertions::assertEqual(4, same->sequence());

            // Two millimetres to the right: what was at column x + 2 is now at column x; the edge is repeated.
            model.act({.probeLateralMetres = 0.002});
            const auto right = model.predict(1);
            Assertions::require(right.has_value(), "the prediction must be computed");
            Assertions::assertTrue(std::ranges::equal(right->pixels(), std::array{0.4F, 0.6F, 0.8F, 0.8F, 0.8F}), "the scene two columns to the left");
            // Half a millimetre to the left: each column is half of itself and half of the one to its left.
            model.act({.probeLateralMetres = -0.0005});
            const auto left = model.predict(1);
            Assertions::require(left.has_value(), "the prediction must be computed");
            const std::array expected{0.0F, 0.1F, 0.3F, 0.5F, 0.7F};
            for (std::size_t i = 0; i < expected.size(); ++i) {
                Assertions::assertNear(static_cast<double>(expected[i]), static_cast<double>(left->pixels()[i]), 1e-6,
                                       std::format("column {} half a column to the right", i));
            }
            // Two steps ahead the probe is taken to keep moving.
            const auto further = model.predict(2);
            Assertions::require(further.has_value(), "two steps ahead must be computed");
            Assertions::assertTrue(std::ranges::equal(further->pixels(), std::array{0.0F, 0.0F, 0.2F, 0.4F, 0.6F}), "a whole column in two steps");
            Assertions::assertEqual(5, further->sequence());

            // An action is forgotten once the frame it led to is observed.
            observe(model, rowFrame({1.0F, 0.0F, 1.0F, 0.0F, 1.0F}, 4));
            Assertions::assertTrue(std::ranges::equal(model.predict(1)->pixels(), std::array{1.0F, 0.0F, 1.0F, 0.0F, 1.0F}), "persistence again");
            model.act({.probeLateralMetres = 0.001});
            model.reset();
            requireError(model.predict(1), ErrorCode::NotReady, "predicting after a reset");
            requireError(model.predict(0), ErrorCode::InvalidArgument, "a horizon of 0");
            Assertions::assertTrue(!ProbeShiftModel::create(0.0).has_value() && !ProbeShiftModel::create(-1.0).has_value(),
                                   "a column has a positive width");
            // The other models take an action and ignore it.
            PersistenceModel persistence;
            observe(persistence, rowFrame({0.1F, 0.9F}, 0));
            persistence.act({.probeLateralMetres = 0.001});
            Assertions::assertTrue(std::ranges::equal(persistence.predict(1)->pixels(), std::array{0.1F, 0.9F}), "persistence is not moved by an action");
        })
        .Execute();
}};

const speclab::Register modelsRefuseAGeometryChange{"A model refuses a stream whose geometry changes", "models,unit", [] {
    return speclab::Test("MOD-SHAPE-001")
        .Then("observing a frame of another geometry gives ShapeMismatch and keeps the previous state", [] {
            PersistenceModel persistence;
            LinearExtrapolationModel linear;
            for (WorldModel* model : {static_cast<WorldModel*>(&persistence), static_cast<WorldModel*>(&linear)}) {
                observe(*model, uniformFrame(0.3F, 0));
                observe(*model, uniformFrame(0.3F, 1));
                const auto changed = model->observe(uniformFrame(0.9F, 2, {8, 2}));
                Assertions::require(!changed.has_value(), "{} must refuse an 8x2 frame after 4x4 frames", model->name());
                Assertions::assertTrue(changed.error().code == ErrorCode::ShapeMismatch, "ShapeMismatch");
                const auto prediction = model->predict(1);
                Assertions::require(prediction.has_value(), "{} must still predict", model->name());
                Assertions::assertEqual(2, prediction->sequence());
                Assertions::assertEqual(16, prediction->pixels().size());
            }
        })
        .Execute();
}};

} // namespace
