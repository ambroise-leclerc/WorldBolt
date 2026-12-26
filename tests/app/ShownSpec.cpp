// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/app
// Role: scenarios for what a window shows of a session. The scene is drawn on an adapter and
//       compared, pixel by pixel, with what the frames of the session say it must be; and the
//       counters of the adapter say what crossed to host memory, and for whom. A machine or a
//       build without Vulkan has no adapter to draw on: there the scenarios check nothing.

import std;
import speclab;
import worldbolt.core;
import worldbolt.events;
import worldbolt.sources;
import worldbolt.models;
import worldbolt.models.learned;
import worldbolt.sinks;
import worldbolt.session;
import worldbolt.compute.backend;
import worldbolt.compute.machine;
import worldbolt.compute.vulkan.backend;
import worldbolt.app.options;
import worldbolt.app.engine;
import worldbolt.app.run;
import worldbolt.app.shown;

namespace {

using namespace worldbolt;
using namespace worldbolt::app;
using compute::VulkanBackend;
using speclab::core::Assertions;

const std::filesystem::path weights = std::filesystem::path{WORLDBOLT_MODELS_DIR} / "patch-predictor-v3.safetensors";

/// Keeps the frames of the last step as the session gave them.
class LastStep final : public Sink {
public:
    [[nodiscard]] Result<void> consume(const Step& step) override {
        observed = std::make_unique<Frame>(step.observed);
        predicted = step.predicted != nullptr ? std::make_unique<Frame>(*step.predicted) : nullptr;
        return {};
    }
    std::unique_ptr<Frame> observed;
    std::unique_ptr<Frame> predicted;
};

std::uint8_t grey(float value) { return static_cast<std::uint8_t>(std::clamp(value, 0.0F, 1.0F) * 255.0F + 0.5F); }

/// The scene of a session whose frames are `side` by `side`: three images of that size, a gap
/// around and between them, so that a pixel of the scene is a pixel of a frame.
struct Expected {
    std::uint32_t side;
    [[nodiscard]] std::uint32_t width() const { return 3 * side + 4 * ShownSession::gap; }
    [[nodiscard]] std::uint32_t height() const { return side + 2 * ShownSession::gap; }

    /// The largest distance, in grey levels, between what was drawn and what the frames say.
    [[nodiscard]] int farthest(std::span<const std::uint8_t> pixels, const Frame& observed, const Frame* predicted, float gain) const {
        int worst = 0;
        for (std::uint32_t y = 0; y < height(); ++y) {
            for (std::uint32_t x = 0; x < width(); ++x) {
                const std::size_t at = (static_cast<std::size_t>(y) * width() + x) * 4;
                const std::uint32_t tile = x / (side + ShownSession::gap);
                const std::uint32_t column = x % (side + ShownSession::gap);
                std::array<int, 3> expected{0x16, 0x11, 0x0E}; // the ground: blue, green, red
                if (y >= ShownSession::gap && y < ShownSession::gap + side && column >= ShownSession::gap && tile < 3 &&
                    (tile == 0 || predicted != nullptr)) {
                    const float seen = observed.at(column - ShownSession::gap, y - ShownSession::gap);
                    const float said = predicted != nullptr ? predicted->at(column - ShownSession::gap, y - ShownSession::gap) : 0.0F;
                    const int value = tile == 0 ? grey(seen) : tile == 1 ? grey(said) : grey(std::abs(seen - said) * gain);
                    expected = {value, value, value};
                }
                for (std::size_t channel = 0; channel < 3; ++channel) {
                    worst = std::max(worst, std::abs(static_cast<int>(pixels[at + channel]) - expected[channel]));
                }
                worst = std::max(worst, 255 - static_cast<int>(pixels[at + 3]));
            }
        }
        return worst;
    }
};

/// The first card a Vulkan driver shows, or nothing on a machine or in a build without one.
std::shared_ptr<const VulkanBackend> firstCard(const std::shared_ptr<EventStream>& events = nullptr) {
    const auto machine = compute::surveyMachine();
    if (!machine) {
        return nullptr;
    }
    const auto made = makeVulkanBackend(*machine, std::nullopt, events);
    return made ? std::dynamic_pointer_cast<const VulkanBackend>(*made) : nullptr;
}

const speclab::Register drawnFromTheCard{"A session computed on a card is shown from the card", "app,integration", [] {
    return speclab::Test("APP-SHOWN-001")
        .Then("the scene is the observed frame, the prediction and their difference, and drawing it brings no frame back to host memory", [] {
            Options options;
            options.model = ModelKind::Learned;
            options.weights = weights;
            options.backend = BackendKind::Vulkan;
            auto run = prepareRun(options, nullptr);
            if (!run) {
                Assertions::require(run.error().code == ErrorCode::Unsupported, "only a machine without Vulkan refuses: {}", run.error().message);
                return;
            }
            const PatchPredictor* const learned = (*run)->chosen.learned;
            Assertions::require(learned != nullptr, "the model is the learned one");
            const auto card = std::dynamic_pointer_cast<const VulkanBackend>(learned->sharedBackend());
            Assertions::require(card != nullptr, "the model is computed on a card");
            LastStep last;
            ShownSession shown{card, learned, "the model under test"};
            Session& session = *(*run)->session;
            session.attach(last);
            session.attach(shown);

            const FrameGeometry geometry = (*run)->scene.source->description().geometry;
            const Expected expected{geometry.width};
            const std::uint64_t frameBytes = static_cast<std::uint64_t>(geometry.width) * geometry.height * 4;
            const auto formats = card->exportFormats();
            const VulkanBackend::Activity atStart = card->activity();
            std::uint64_t predictions = 0;
            std::uint64_t drawnToHost = 0;
            int worst = 0;
            for (int step = 0; step < 6; ++step) {
                const auto more = session.step();
                Assertions::require(more.has_value() && *more, "step {} must run", step);
                predictions += last.predicted ? 1U : 0U;
                Assertions::assertEqual(last.predicted != nullptr, shown.predictionWasOnTheAdapter());

                // Handed over: nothing comes back, whatever the number of images.
                if (formats) {
                    const VulkanBackend::Activity before = card->activity();
                    for (int image = 0; image < 3; ++image) {
                        const auto handed = shown.handOver(View::Session, expected.width(), expected.height(), formats->front());
                        Assertions::require(handed.has_value(), "the scene must be handed over: {}", handed ? "" : handed.error().message);
                        Assertions::assertTrue(handed->sequence == last.observed->sequence(), "an image says which frame it was drawn from");
                        card->releaseImage(handed->image.ticket);
                    }
                    Assertions::assertEqual(before.bytesFetched, card->activity().bytesFetched);
                    Assertions::assertEqual(before.imagesExported + 3, card->activity().imagesExported);
                }
                // Brought back on purpose, to look at it: it is the frames of the step.
                const auto pixels = shown.pixels(View::Session, expected.width(), expected.height());
                Assertions::require(pixels.has_value(), "the scene must be drawn: {}", pixels ? "" : pixels.error().message);
                drawnToHost += pixels->size();
                worst = std::max(worst, expected.farthest(*pixels, *last.observed, last.predicted.get(), 4.0F));
            }
            // One grey level: the adapter and the processor do not round a difference the same way.
            Assertions::assertTrue(worst <= 1, std::format("the scene is the frames of the session within one grey level, not {}", worst));
            Assertions::assertEqual(4U, predictions);
            Assertions::assertEqual(6U, shown.steps());
            Assertions::assertEqual(drawnToHost, shown.bytesBroughtBackToDraw());

            // What crossed, and for whom. To host memory: each prediction once, for the session to score it, and what this
            // scenario asked to look at. To the card: two frames for each prediction, and each observed frame once to be shown.
            const VulkanBackend::Activity atEnd = card->activity();
            Assertions::assertEqual(predictions * frameBytes + drawnToHost, atEnd.bytesFetched - atStart.bytesFetched);
            Assertions::assertEqual(predictions * 2 * frameBytes + 6 * frameBytes, atEnd.bytesPlaced - atStart.bytesPlaced);

            // The source alone, for the window it has when it is detached.
            const auto alone = shown.pixels(View::Source, geometry.width + 2 * ShownSession::gap, geometry.height + 2 * ShownSession::gap);
            Assertions::require(alone.has_value(), "the source must be drawn alone");
            const std::size_t middle = (static_cast<std::size_t>(ShownSession::gap + 40) * (geometry.width + 2 * ShownSession::gap) + ShownSession::gap + 50) * 4;
            Assertions::assertTrue(std::abs(static_cast<int>((*alone)[middle]) - grey(last.observed->at(50, 40))) <= 1, "a pixel of the source is where it is");
            const auto captions = shown.captions(View::Session, expected.width(), expected.height());
            Assertions::require(captions.size() == 3, "three images, three captions");
            // Once the session no longer steps, the observed image names its frame; while it runs, it does not.
            Assertions::assertEqual(std::format("observed, frame {}", last.observed->sequence()),
                                    shown.captions(View::Session, expected.width(), expected.height(), true).front().text);
            Assertions::assertTrue(captions[0].text == "observed" && captions[1].text.contains("the model under test") &&
                                       captions[2].text == "difference, 4 times brighter",
                                   "each image says what it is");
            Assertions::assertTrue(std::abs(captions[1].x * expected.width() - (geometry.width + 2.0 * ShownSession::gap)) < 1e-9 &&
                                       std::abs(captions[1].width * expected.width() - geometry.width) < 1e-9,
                                   "a caption is where its image is");
            Assertions::assertEqual(1U, shown.captions(View::Source, 200, 200).size());

            // The session without the image of its source, which is what the first window keeps when the source has a
            // window of its own: the place of that image is the ground, and the two others are as they were.
            const auto whole = shown.pixels(View::Session, expected.width(), expected.height());
            const auto without = shown.pixels(View::SessionWithoutSource, expected.width(), expected.height());
            Assertions::require(whole.has_value() && without.has_value(), "both scenes must be drawn");
            const auto place = ShownSession::placeOfTheSource(expected.width(), expected.height());
            Assertions::require(place.has_value() && place->x == static_cast<float>(ShownSession::gap) && place->y == static_cast<float>(ShownSession::gap) &&
                                    place->width == static_cast<float>(geometry.width) && place->height == static_cast<float>(geometry.height),
                                "the place of the source is where its image is");
            bool placeIsGround = true;
            bool restIsTheSame = true;
            for (std::uint32_t y = 0; y < expected.height(); ++y) {
                for (std::uint32_t x = 0; x < expected.width(); ++x) {
                    const std::size_t at = (static_cast<std::size_t>(y) * expected.width() + x) * 4;
                    if (x < geometry.width + 2 * ShownSession::gap) {
                        placeIsGround = placeIsGround && (*without)[at] == 0x16 && (*without)[at + 1] == 0x11 && (*without)[at + 2] == 0x0E;
                    } else {
                        restIsTheSame = restIsTheSame && (*without)[at] == (*whole)[at] && (*without)[at + 1] == (*whole)[at + 1];
                    }
                }
            }
            Assertions::assertTrue(placeIsGround, "where the image of the source was, there is the ground");
            Assertions::assertTrue(restIsTheSame, "the prediction and the difference are drawn as before: the frame is still on the card");
            const auto fewer = shown.captions(View::SessionWithoutSource, expected.width(), expected.height());
            Assertions::assertTrue(fewer.size() == 2 && fewer[0].text.starts_with("predicted by"), "and the image that is gone has no caption");
            // A scene without an image, for a view made of shapes.
            const auto nothing = shown.pixels(View::Nothing, 64, 32);
            Assertions::assertTrue(nothing.has_value() && std::ranges::all_of(std::views::iota(std::size_t{0}, nothing->size() / 4), [&](std::size_t pixel) {
                                       return (*nothing)[pixel * 4] == 0x16 && (*nothing)[pixel * 4 + 3] == 0xFF;
                                   }),
                                   "a scene without an image is its ground");
            Assertions::assertTrue(shown.captions(View::Nothing, 200, 200).empty(), "and has no caption");

        })
        .Execute();
}};

const speclab::Register placedToBeShown{"A session computed elsewhere is placed on the card to be shown", "app,integration", [] {
    return speclab::Test("APP-SHOWN-002")
        .Then("the scene is the same frames, the observed frame and the prediction each cross once to the card, and nothing comes back", [] {
            const auto card = firstCard();
            if (!card) {
                return; // no adapter to draw on
            }
            for (const ModelKind kind : {ModelKind::Persistence, ModelKind::Learned}) {
                Options options;
                options.model = kind;
                options.weights = weights;
                options.backend = BackendKind::Reference;
                auto run = prepareRun(options, nullptr);
                Assertions::require(run.has_value(), "the run must be prepared: {}", run ? "" : run.error().message);
                LastStep last;
                ShownSession shown{card, (*run)->chosen.learned, std::string{(*run)->chosen.model->name()}};
                Session& session = *(*run)->session;
                session.attach(last);
                session.attach(shown);
                const FrameGeometry geometry = (*run)->scene.source->description().geometry;
                const Expected expected{geometry.width};
                const std::uint64_t frameBytes = static_cast<std::uint64_t>(geometry.width) * geometry.height * 4;

                // Before the first step there is nothing to show but the ground.
                const auto empty = shown.pixels(View::Session, 64, 32);
                Assertions::require(empty.has_value(), "a scene without a step must be drawn");
                Assertions::assertTrue((*empty)[0] == 0x16 && (*empty)[1] == 0x11 && (*empty)[2] == 0x0E && (*empty)[3] == 0xFF,
                                       "before the first step the scene is its ground");

                const VulkanBackend::Activity atStart = card->activity();
                std::uint64_t predictions = 0;
                int worst = 0;
                for (int step = 0; step < 5; ++step) {
                    const auto more = session.step();
                    Assertions::require(more.has_value() && *more, "step {} must run", step);
                    predictions += last.predicted ? 1U : 0U;
                    Assertions::assertTrue(!shown.predictionWasOnTheAdapter(), "a prediction computed by the processor was not on the card");
                    const auto pixels = shown.pixels(View::Session, expected.width(), expected.height());
                    Assertions::require(pixels.has_value(), "the scene must be drawn: {}", pixels ? "" : pixels.error().message);
                    worst = std::max(worst, expected.farthest(*pixels, *last.observed, last.predicted.get(), 4.0F));
                }
                Assertions::assertTrue(worst <= 1, std::format("the scene is the frames of the session within one grey level, not {}", worst));
                Assertions::assertTrue(predictions >= 3, "the model predicted");
                const VulkanBackend::Activity atEnd = card->activity();
                Assertions::assertEqual((5 + predictions) * frameBytes, atEnd.bytesPlaced - atStart.bytesPlaced);
                Assertions::assertEqual(shown.bytesBroughtBackToDraw() - 64 * 32 * 4, atEnd.bytesFetched - atStart.bytesFetched);
            }
        })
        .Execute();
}};

const speclab::Register pointsAtAPixel{"A point of a scene is a pixel of one of its images, as the images are drawn", "app,unit", [] {
    return speclab::Test("APP-SHOWN-003")
        .Then("every pixel of the scene a block of an image covers points back at that block, and what is beside the images points at nothing", [] {
            // Frames wider than high in a scene of three tall rectangles: each image has a margin above and below.
            const FrameGeometry geometry{128, 96};
            constexpr std::uint32_t width = 1280;
            constexpr std::uint32_t height = 700;
            for (const View view : {View::Session, View::SessionWithoutSource, View::Source}) {
                for (std::size_t image = 0; image < 3; ++image) {
                    const bool has = view == View::Session || (view == View::Source && image == 0) || (view == View::SessionWithoutSource && image != 0);
                    // The patch of 8 by 8 pixels at column 40 and row 88: the last row of patches.
                    const auto place = ShownSession::placeOf(view, geometry, width, height, image, 40, 88, 8, 8);
                    Assertions::require(place.has_value() == has, "a view places the images it has, and only those");
                    if (!has) {
                        continue;
                    }
                    Assertions::assertTrue(place->width >= 1.0F && place->height >= 1.0F, "the block covers pixels of the scene");
                    const auto left = static_cast<std::uint32_t>(place->x);
                    const auto top = static_cast<std::uint32_t>(place->y);
                    const auto right = left + static_cast<std::uint32_t>(place->width);
                    const auto bottom = top + static_cast<std::uint32_t>(place->height);
                    for (const auto& [x, y] : {std::pair{left, top}, std::pair{right - 1, top}, std::pair{left, bottom - 1}, std::pair{right - 1, bottom - 1},
                                                std::pair{(left + right) / 2, (top + bottom) / 2}}) {
                        const auto pointed = ShownSession::pointedAt(view, geometry, width, height, x, y);
                        Assertions::require(pointed.has_value() && pointed->image == image, "a pixel of the block is of image {}", image);
                        Assertions::assertTrue(pointed->column >= 40 && pointed->column < 48 && pointed->row >= 88 && pointed->row < 96, "and of the block");
                    }
                    // One pixel further each way is the next block, or nothing: below the last row there is no image.
                    const auto before = ShownSession::pointedAt(view, geometry, width, height, left - 1, top);
                    const auto above = ShownSession::pointedAt(view, geometry, width, height, left, top - 1);
                    const auto below = ShownSession::pointedAt(view, geometry, width, height, left, bottom);
                    Assertions::assertTrue(before.has_value() && before->column == 39 && above.has_value() && above->row == 87, "beside the block is the pixel beside it");
                    Assertions::assertTrue(!below.has_value(), "under the last row of an image there is no image");
                }
            }
            // The first pixel of the first image, and what is not an image.
            const auto first = ShownSession::placeOf(View::Session, geometry, width, height, 0, 0, 0, 1, 1);
            Assertions::require(first.has_value(), "the first pixel has a place");
            const auto corner = ShownSession::pointedAt(View::Session, geometry, width, height, static_cast<std::uint32_t>(first->x), static_cast<std::uint32_t>(first->y));
            Assertions::assertTrue(corner.has_value() && corner->image == 0 && corner->column == 0 && corner->row == 0, "the first pixel of the first image");
            Assertions::assertTrue(!ShownSession::pointedAt(View::Session, geometry, width, height, 2, 2).has_value(), "the margin of the scene is no image");
            Assertions::assertTrue(!ShownSession::pointedAt(View::Session, geometry, width, height, static_cast<std::uint32_t>(first->x), 10).has_value(),
                                   "nor is what an image leaves of its rectangle to keep its proportions");
            Assertions::assertTrue(!ShownSession::pointedAt(View::Nothing, geometry, width, height, 400, 300).has_value(), "a view without images has none to point at");
            Assertions::assertTrue(!ShownSession::placeOf(View::Session, geometry, width, height, 3, 0, 0, 8, 8).has_value() &&
                                       !ShownSession::placeOf(View::Session, geometry, width, height, 0, 124, 0, 8, 8).has_value(),
                                   "an image the view does not have and a block past the frame have no place");
        })
        .Execute();
}};

const speclab::Register agesWhenShown{"The age of an image is kept when it is first given to a window", "app,integration", [] {
    return speclab::Test("APP-SHOWN-004")
        .Then("once for an image, however many times it is drawn, and only by a scene that has it, which one too small has not; no older than when the scene was given; and nothing for a frame that has no age", [] {
            using namespace std::chrono_literals;
            const auto card = firstCard();
            if (!card) {
                return; // no adapter to draw on
            }
            ShownSession shown{card, nullptr, "none"};
            const auto observe = [&](std::uint64_t sequence, std::optional<Lateness> late) {
                const auto frame = Frame::create({8, 8}, sequence, Timestamp{0});
                Assertions::require(frame.has_value() && shown.consume(Step{.observed = *frame, .late = late}).has_value(), "a frame is shown");
            };
            const auto draw = [&](View view) { Assertions::require(shown.pixels(view, 64, 32).has_value(), "the scene must be drawn"); };
            observe(0, std::nullopt);
            draw(View::Session);
            Assertions::assertEqual(std::uint64_t{0}, shown.ages().count);
            const auto taken = std::chrono::steady_clock::now() - 25ms;
            observe(1, Lateness{.taken = {.at = taken}, .received = 20ms});
            draw(View::SessionWithoutSource);
            draw(View::Nothing);
            Assertions::require(shown.pixels(View::Session, 12, 12).has_value(), "a scene too small for its images is drawn, with none");
            Assertions::assertEqual(std::uint64_t{0}, shown.ages().count);
            draw(View::Source);
            const double most = std::chrono::duration<double>{std::chrono::steady_clock::now() - taken}.count();
            const Ages once = shown.ages();
            Assertions::assertTrue(once.count == 1 && once.last >= 0.025 && once.last <= most, std::format("{} s, and {} at most", once.last, most));
            draw(View::Session);
            Assertions::assertTrue(shown.ages().count == 1 && shown.ages().last == once.last, "drawn again, it is the same image");
            observe(2, Lateness{.taken = {.at = std::chrono::steady_clock::now()}, .received = 1ms});
            draw(View::Session);
            Assertions::assertEqual(std::uint64_t{2}, shown.ages().count);
        })
        .Execute();
}};

} // namespace
