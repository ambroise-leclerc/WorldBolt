// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/app
// Role: scenarios for the view of the tokens of a video model: the drawing, from tokens whose
//       every figure is chosen; the trace that follows a session on a thread of its own, compared
//       with the same clip computed here; and the view as a scene offers it.

import std;
import speclab;
import worldbolt.core;
import worldbolt.sources;
import worldbolt.models;
import worldbolt.models.video;
import worldbolt.sinks;
import worldbolt.session;
import worldbolt.compute.tensor;
import worldbolt.compute.backend;
import worldbolt.compute.vulkan.backend;
import worldbolt.compute.safetensors;
import worldbolt.app.shown;
import worldbolt.app.devices;
import worldbolt.app.latentview;
import worldbolt.app.videoahead;
import worldbolt.app.videoview;

#include "../models/SmallEncoder.hpp"
#include "../models/SmallVideoEncoder.hpp"

namespace {

using namespace worldbolt;
using namespace worldbolt::app;
using speclab::core::Assertions;
using Shape = compute::VulkanBackend::Shape;

std::vector<Shape> dots(const DeviceDrawing& drawing, std::uint32_t colour, float side) {
    std::vector<Shape> found;
    std::ranges::copy_if(drawing.shapes, std::back_inserter(found), [&](const Shape& shape) {
        return shape.kind != Shape::Kind::Line && shape.colour == colour && std::abs(shape.x1 - shape.x0 - side) < 1e-3F;
    });
    return found;
}

std::string firstWords(const DeviceDrawing& drawing) { return drawing.captions.empty() ? std::string{} : drawing.captions.front().text; }

const speclab::Register drawsTheTokens{"The tokens of a video model are drawn along two directions, those seen and those predicted", "app,unit", [] {
    return speclab::Test("APP-VIDEOVIEW-001")
        .Then("each time of the last clip is where its token is, at one scale; the older clip is fainter; the blocks have the colour of their side; and what is waited for, or went wrong, is said", [] {
            VideoShown video;
            video.assembled = true;
            video.file = "model.safetensors";
            video.fitted = true;
            video.clips = 5;
            video.shares = {0.6, 0.25};
            video.paths = {{.seen = {{-1.0F, 0.0F}, {0.0F, 1.0F}}, .predicted = {{0.5F, 0.5F}}}, {.seen = {{1.0F, 0.0F}, {2.0F, -1.0F}}, .predicted = {{-4.0F, 2.0F}}}};
            video.blocks = {-2.0F, 0.0F, 1.0F, 2.0F};
            video.across = 2;
            video.firstFrame = 12;
            video.lastFrame = 40;
            const Area area{100.0F, 50.0F, 620.0F, 330.0F};
            const DeviceDrawing drawing = drawVideo(area, video);
            // The plot is the square with an outline; the farthest point, four from the centre, is at 0.46 of its side.
            const auto plot = std::ranges::find_if(drawing.shapes, [](const Shape& shape) { return shape.outline > 0.0F; });
            Assertions::require(plot != drawing.shapes.end(), "the paths are in a frame");
            const float side = plot->x1 - plot->x0;
            const float centreX = 0.5F * (plot->x0 + plot->x1);
            const float centreY = 0.5F * (plot->y0 + plot->y1);
            const auto isAt = [&](const Shape& dot, float x, float y) {
                return std::abs(0.5F * (dot.x0 + dot.x1) - (centreX + x * 0.46F * side / 4.0F)) < 1e-2F && std::abs(0.5F * (dot.y0 + dot.y1) - (centreY - y * 0.46F * side / 4.0F)) < 1e-2F;
            };
            const auto seen = dots(drawing, LatentColours::ofLast, 7.0F);
            const auto predicted = dots(drawing, LatentColours::predicted, 7.0F);
            Assertions::require(seen.size() == 2 && predicted.size() == 1, "two times seen and one predicted, of the last clip, whole");
            Assertions::assertTrue(isAt(seen[0], 1.0F, 0.0F) && isAt(seen[1], 2.0F, -1.0F) && isAt(predicted[0], -4.0F, 2.0F), "each where its token is");
            const auto marked = dots(drawing, LatentColours::newest, 3.2F);
            Assertions::assertTrue(marked.size() == 1 && isAt(marked[0], 2.0F, -1.0F), "the last time seen is marked");
            const auto older = std::ranges::count_if(drawing.shapes, [](const Shape& shape) {
                return shape.kind != Shape::Kind::Line && (shape.colour & 0x00FFFFFFU) == (LatentColours::ofLast & 0x00FFFFFFU) && (shape.colour >> 24) < 0xFFU;
            });
            Assertions::assertTrue(older == 2, "the clip before is there, fainter");
            const auto cell = [&](std::uint32_t colour) { return std::ranges::count_if(drawing.shapes, [&](const Shape& shape) { return shape.colour == colour && shape.radius == 1.0F; }); };
            Assertions::assertTrue(cell(LatentColours::ofLast) == 1 && cell(LatentColours::predicted) == 1 && cell(LatentColours::nothing) == 1 &&
                                       cell(between(LatentColours::nothing, LatentColours::predicted, 0.5F)) == 1,
                                   "the blocks go from one colour to the other through dark");
            Assertions::assertTrue(firstWords(drawing).contains("60 % and 25 %"), "what the directions hold is said");
            Assertions::assertTrue(std::ranges::any_of(drawing.rows, [](const auto& row) { return row.first == "Clip" && row.second.contains("from number 12 to 40"); }), "and so are the frames it is of");

            // A block that was picked has its own paths, about the middle of where it was seen, and its square is framed.
            VideoShown picking = video;
            picking.picked = 2;
            picking.pickedPaths = {{.seen = {{10.0F, 5.0F}, {12.0F, 5.0F}}, .predicted = {{11.0F, 6.0F}}}, {.seen = {{10.0F, 7.0F}, {12.0F, 7.0F}}, .predicted = {{13.0F, 4.0F}}}};
            const DeviceDrawing picked = drawVideo(area, picking);
            const auto green = dots(picked, LatentColours::picked, 7.0F);
            const auto paler = dots(picked, pickedPredicted, 7.0F);
            Assertions::require(green.size() == 2 && paler.size() == 1, "the last clip of the block, seen then predicted");
            Assertions::assertTrue(isAt(green[0], -1.0F, 1.0F) && isAt(green[1], 1.0F, 1.0F) && isAt(paler[0], 2.0F, -2.0F), "each from the middle of where it was seen, at the scale of the mean");
            const auto framed = std::ranges::find_if(picked.shapes, [](const Shape& shape) { return shape.outline == 2.0F && shape.colour == LatentColours::picked; });
            Assertions::require(framed != picked.shapes.end(), "its square is framed");
            Assertions::assertTrue(blockAt(area, picking, 0.5F * (framed->x0 + framed->x1), 0.5F * (framed->y0 + framed->y1)) == std::size_t{2}, "and is the one found under a pointer there");
            Assertions::assertTrue(!blockAt(area, picking, centreX, centreY).has_value(), "there is none on the paths");
            Assertions::assertTrue(std::ranges::any_of(picked.rows, [](const auto& row) { return row.first == "Picked" && row.second.contains("column 1 and row 2 of 2 x 2"); }), "and it is said which");

            // The pixels of a frame that are of a block are those whose block it is, even when a block is no whole number of them.
            for (const FrameGeometry geometry : {FrameGeometry{128, 128}, FrameGeometry{100, 37}, FrameGeometry{16, 250}}) {
                std::size_t counted = 0;
                for (std::size_t block = 0; block < 256; ++block) {
                    const Pixels covered = pixelsOfBlock(geometry, 16, block);
                    for (std::uint32_t row = covered.row; row < covered.row + covered.rows; ++row) {
                        for (std::uint32_t column = covered.column; column < covered.column + covered.columns; ++column) {
                            Assertions::require(row < geometry.height && column < geometry.width && blockOfPixel(geometry, 16, column, row) == block, "the pixel {}, {} of {}x{} is of the block {}", column, row,
                                                geometry.width, geometry.height, block);
                            ++counted;
                        }
                    }
                }
                Assertions::assertEqual(geometry.pixelCount(), counted);
            }
            for (std::size_t block = 0; block < 256; ++block) {
                const Pixels covered = pixelsOfBlock({5, 3}, 16, block);
                Assertions::assertTrue(covered.columns == 1 && covered.rows == 1 && covered.column < 5 && covered.row < 3, "with fewer pixels than blocks, each has one");
            }

            // Scored, the errors are bars from one floor, as high as they are, in the place of the blocks.
            VideoShown scored = video;
            scored.shape = {.seen = 4, .ahead = 4, .every = 3};
            scored.scoring = true;
            scored.scored = 7;
            scored.errors = {{.predicted = 0.5, .persistence = 1.0, .mean = 0.25, .nearer = 0}, {.predicted = 0.75, .persistence = 0.5, .mean = 0.5, .nearer = 1}};
            const DeviceDrawing bars = drawVideo(area, scored);
            Assertions::assertTrue(!blockAt(area, scored, 0.5F * (framed->x0 + framed->x1), 0.5F * (framed->y0 + framed->y1)).has_value(), "no block is under the bars, where its square was");
            const auto high = [&](std::uint32_t colour, std::size_t which) {
                std::vector<float> found;
                for (const Shape& shape : bars.shapes) {
                    if (shape.kind != Shape::Kind::Line && shape.colour == colour && shape.radius == 1.0F) {
                        found.push_back(shape.y1 - shape.y0);
                    }
                }
                Assertions::require(found.size() == 2, "a bar of each colour for each of two times ahead");
                return found[which];
            };
            const float whole = high(LatentColours::ofLast, 0);
            Assertions::assertTrue(whole > 100.0F && std::abs(high(LatentColours::predicted, 0) - 0.5F * whole) < 0.01F && std::abs(high(meanOfTheSeen, 0) - 0.25F * whole) < 0.01F &&
                                       std::abs(high(LatentColours::predicted, 1) - 0.75F * whole) < 0.01F && std::abs(high(LatentColours::ofLast, 1) - 0.5F * whole) < 0.01F,
                                   "each as high as its error, at one scale from zero");
            Assertions::assertTrue(std::ranges::any_of(bars.captions, [](const Caption& caption) { return caption.text == "+12 frames"; }) &&
                                       std::ranges::any_of(bars.rows, [](const auto& row) { return row.first == "Error" && row.second.contains("0.750 predicted") && row.second.contains("not between images"); }),
                                   "how far ahead, and what an error is, are said");

            VideoShown waiting;
            waiting.shape = {.seen = 8, .ahead = 8, .every = 4};
            waiting.needed = 8;
            waiting.fitAfter = 4;
            Assertions::assertTrue(firstWords(drawVideo(area, waiting)).contains("being read and put together"), "a model takes time to be put together");
            waiting.assembled = true;
            waiting.held = 3;
            Assertions::assertTrue(firstWords(drawVideo(area, waiting)).contains("3 of the 8 frames"), "then its first clip has to come");
            waiting.clips = 2;
            Assertions::assertTrue(firstWords(drawVideo(area, waiting)).contains("2 of the 4 clips"), "then the directions have to be fitted");
            waiting.refused = "no card";
            Assertions::assertTrue(firstWords(drawVideo(area, waiting)).contains("no card. The session goes on"), "what went wrong is said");
            Assertions::assertTrue(firstWords(drawVideo({0.0F, 0.0F, 200.0F, 100.0F}, video)).contains("too small"), "and that the view is too small");
            Assertions::assertTrue(drawVideo({0.0F, 0.0F, 0.0F, 0.0F}, video).shapes.empty(), "a view with no size draws nothing");
        })
        .Execute();
}};

/// The weights of a small video model, made up.
compute::WeightsFile smallWeights() {
    test::Tensors tensors = test::smallVideoEncoder({});
    for (auto& [name, tensor] : test::smallPredictor(2)) {
        tensors.emplace(name, std::move(tensor));
    }
    return test::asFile(tensors);
}

/// The model of these weights, for clips of `shape`.
Result<VideoModel> smallVideoModel(const ClipShape& shape) {
    const compute::WeightsFile weights = smallWeights();
    const auto backend = std::make_shared<const compute::ReferenceBackend>();
    auto seeing = VideoEncoder::create(weights, {.heads = 2}, {.frames = shape.seen, .width = shape.side, .height = shape.side}, backend);
    if (!seeing) {
        return std::unexpected(seeing.error());
    }
    auto predictor = predictorOf(weights, {.heads = 3}, **seeing, shape, backend);
    if (!predictor) {
        return std::unexpected(predictor.error());
    }
    return VideoModel{.seeing = std::move(*seeing), .predictor = std::move(*predictor), .looking = [weights, backend, shape] {
        return VideoEncoder::create(weights, {.heads = 2}, {.frames = shape.seen + shape.ahead, .width = shape.side, .height = shape.side}, backend); }, .file = "small", .computedBy = "the reference", .terms = "none"};
}

const speclab::Register followsTheSession{"A video model follows a session while someone looks, and the session measures the same", "app,integration", [] {
    return speclab::Test("APP-VIDEOVIEW-002")
        .Then("the clip shown is of the last frames, one in two, its tokens those of the same clip computed here; nobody looking, nothing is computed; a stream that starts again forgets what was followed; a model that cannot be had is said and stops nothing", [] {
            const ClipShape shape{.seen = 4, .ahead = 4, .every = 2, .side = 6};
            const auto session = [](Sink* sink, std::uint64_t frames, const std::function<void(std::uint64_t)>& before) {
                auto source = SyntheticUltrasoundSource::create({.geometry = {12, 12}, .frameCount = 200, .seed = 5});
                Assertions::require(source.has_value(), "the source must be creatable");
                PersistenceModel model;
                MetricsSink metrics;
                Session run{**source, model};
                run.attach(metrics);
                if (sink != nullptr) {
                    run.attach(*sink);
                }
                for (std::uint64_t frame = 0; frame < frames; ++frame) {
                    before(frame);
                    Assertions::require(run.step().has_value(), "the session must run");
                }
                return metrics.statistics().meanSquaredError;
            };
            const double alone = session(nullptr, 40, [](std::uint64_t) {});
            VideoTrace trace{[shape] { return smallVideoModel(shape); }, shape};
            const double unseen = session(&trace, 40, [](std::uint64_t) {});
            Assertions::assertTrue(!trace.shown().assembled && trace.shown().clips == 0 && trace.shown().held == 0, "nobody looks: the model is not even put together");
            trace.want(true);
            trace.settle(); // the model is there before the first frame
            const double seen = session(&trace, 40, [&](std::uint64_t) { trace.settle(); });
            trace.settle();
            Assertions::assertTrue(alone == unseen && alone == seen, "the session measures the same, followed or not");
            // One frame in two from the first: the first clip whole at the seventh frame, then another at each frame that is kept.
            const VideoShown shown = trace.shown();
            Assertions::require(shown.refused.empty() && shown.fitted, "the clips must be followed: {}", shown.refused);
            Assertions::assertTrue(shown.clips == 17 && shown.firstFrame == 32 && shown.lastFrame == 38 && shown.paths.size() == VideoTrace::clipsKept, std::format("{} clips, the last from {} to {}", shown.clips, shown.firstFrame, shown.lastFrame));
            Assertions::assertTrue(shown.paths.back().seen.size() == 2 && shown.paths.back().predicted.size() == 2 && shown.blocks.size() == 9 && shown.across == 3 && shown.width == 28, "two times seen, two predicted, nine blocks");

            // The same here: the clips the directions were fitted on, and the last one.
            const auto model = smallVideoModel(shape);
            Assertions::require(model.has_value(), "the model must be creatable");
            auto source = SyntheticUltrasoundSource::create({.geometry = {12, 12}, .frameCount = 200, .seed = 5});
            std::vector<Frame> kept;
            for (std::uint64_t frame = 0; frame < 40; ++frame) {
                auto next = (*source)->next();
                if (frame % 2 == 0) {
                    kept.push_back(std::move(*next));
                }
            }
            const auto meansOf = [&](std::size_t first, std::vector<std::vector<double>>* blocks) {
                const auto encoded = model->seeing->encode(*videoOf(std::span{kept}.subspan(first, 4), 6));
                std::vector<std::vector<double>> means(2, std::vector<double>(28, 0.0));
                for (std::size_t token = 0; token < 18; ++token) {
                    std::vector<double> row;
                    normaliseRow(encoded->tokens.floats()->subspan(token * 28, 28), row);
                    for (std::size_t i = 0; i < 28; ++i) {
                        means[token / 9][i] += row[i] / 9.0;
                    }
                    if (blocks != nullptr && token >= 9) {
                        blocks->push_back(row);
                    }
                }
                return means;
            };
            std::vector<std::vector<double>> rows;
            for (std::size_t first = 0; first < VideoTrace::fitAfterClips; ++first) {
                rows.append_range(meansOf(first, nullptr));
            }
            const auto axes = principalAxes(rows, 2);
            std::vector<std::vector<double>> fitted;
            meansOf(VideoTrace::fitAfterClips - 1, &fitted);
            const auto ofBlocks = principalAxes(fitted, 1);
            Assertions::require(axes.has_value() && ofBlocks.has_value(), "the directions must be found");
            std::vector<std::vector<double>> blocks;
            const auto last = meansOf(16, &blocks);
            for (std::size_t time = 0; time < 2; ++time) {
                const auto placed = axes->project(last[time]);
                Assertions::assertNear(placed[0], static_cast<double>(shown.paths.back().seen[time][0]), 1e-5, "where the mean token is along the first direction");
                Assertions::assertNear(placed[1], static_cast<double>(shown.paths.back().seen[time][1]), 1e-5, "and along the second");
            }
            for (std::size_t block = 0; block < 9; ++block) {
                Assertions::assertNear(ofBlocks->project(blocks[block])[0], static_cast<double>(shown.blocks[block]), 1e-5, "where a block is along the direction of the blocks");
            }
            const auto predicted = model->predictor->predict(model->seeing->encode(*videoOf(std::span{kept}.subspan(16, 4), 6))->tokens);
            std::vector<double> ahead(28, 0.0);
            for (std::size_t token = 0; token < 9; ++token) {
                for (std::size_t i = 0; i < 28; ++i) {
                    ahead[i] += static_cast<double>((*predicted->floats())[token * 28 + i]) / 9.0;
                }
            }
            Assertions::assertNear(axes->project(ahead)[0], static_cast<double>(shown.paths.back().predicted[0][0]), 1e-5, "and the first time predicted");

            // A block that is picked has its path at once in the clips that are kept, its last point where its token is here.
            trace.pick(4);
            const VideoShown following = trace.shown();
            Assertions::require(following.picked == std::size_t{4} && following.pickedPaths.size() == VideoTrace::clipsKept && following.pickedPaths.back().seen.size() == 2 && following.pickedPaths.back().predicted.size() == 2,
                                "two times seen and two predicted in each clip");
            const auto ofBlock = axes->project(blocks[4]);
            Assertions::assertNear(ofBlock[0], static_cast<double>(following.pickedPaths.back().seen[1][0]), 1e-4, "where its own token is, along the first direction");
            Assertions::assertNear(ofBlock[1], static_cast<double>(following.pickedPaths.back().seen[1][1]), 1e-4, "and along the second");
            std::vector<double> guessed((*predicted->floats()).begin() + 4 * 28, (*predicted->floats()).begin() + 5 * 28);
            Assertions::assertNear(axes->project(guessed)[0], static_cast<double>(following.pickedPaths.back().predicted[0][0]), 1e-4, "and where the model predicts it");
            trace.pick(9);
            Assertions::assertTrue(!trace.shown().picked.has_value() && trace.shown().pickedPaths.empty(), "a block there is not is let go");

            trace.want(false);
            session(&trace, 20, [](std::uint64_t) {});
            trace.settle();
            Assertions::assertTrue(trace.shown().clips == 17 && trace.shown().held == 0, "nobody looks any more: nothing is followed, and no clip will have a gap");
            trace.pick(4);
            Assertions::assertTrue(trace.shown().picked == std::size_t{4}, "a block is picked in what is shown still");
            trace.startAgain();
            Assertions::assertTrue(!trace.shown().picked.has_value() && trace.shown().pickedPaths.empty(), "it is of the images that are left");
            Assertions::assertTrue(trace.shown().clips == 0 && !trace.shown().fitted && trace.shown().paths.empty() && trace.shown().assembled, "a stream that starts again keeps nothing but the model");

            // Scored, a clip has the frames that follow too, and its errors are those of the same clips scored apart.
            trace.want(true);
            trace.score(true);
            Assertions::assertTrue(trace.shown().needed == 8 && trace.shown().scoring && trace.shown().scored == 0, "four frames more");
            Assertions::assertTrue(session(&trace, 40, [&](std::uint64_t) { trace.settle(); }) == alone, "the session measures the same");
            trace.settle();
            const VideoShown scored = trace.shown();
            std::vector<std::vector<Frame>> clips;
            for (std::size_t first = 0; first + 8 <= kept.size(); ++first) {
                clips.emplace_back(kept.begin() + static_cast<std::ptrdiff_t>(first), kept.begin() + static_cast<std::ptrdiff_t>(first) + 8);
            }
            const auto apart = measureVideoAhead(smallWeights(), {.heads = 2}, {.heads = 3}, shape, clips, std::make_shared<const compute::ReferenceBackend>());
            Assertions::require(apart.has_value() && scored.scored == 13 && clips.size() == 13 && scored.errors.size() == 2 && scored.refused.empty(), "thirteen clips: {} {}", scored.scored, scored.refused);
            for (std::size_t time = 0; time < 2; ++time) {
                Assertions::assertNear(apart->ahead[time].predicted, scored.errors[time].predicted, 1e-9, "of the prediction");
                Assertions::assertNear(apart->ahead[time].persistence, scored.errors[time].persistence, 1e-9, "of the last tokens seen");
                Assertions::assertNear(apart->ahead[time].mean, scored.errors[time].mean, 1e-9, "of the mean of those seen");
                Assertions::assertEqual(apart->ahead[time].nearer, scored.errors[time].nearer);
            }
            Assertions::assertTrue(scored.firstFrame == 24 && scored.lastFrame == 30, "what it shows ends before the frames it was scored on");
            trace.score(false);
            Assertions::assertTrue(trace.shown().errors.empty() && trace.shown().scored == 0 && trace.shown().needed == 4, "no longer scored, nothing is kept of it");
            trace.want(false);
            trace.startAgain();

            // A clip that cannot be computed, its frames of two sizes, stops the following and not the session; the next stream is followed.
            const auto give = [&](std::uint32_t side) {
                const auto frame = Frame::create({side, side}, 0, {});
                Assertions::require(frame.has_value() && trace.consume({.observed = *frame}).has_value(), "a frame that is given stops nothing");
            };
            trace.want(true);
            for (const std::uint32_t side : {12U, 12U, 12U, 12U, 12U, 12U, 16U}) {
                give(side);
            }
            trace.settle();
            Assertions::assertTrue(trace.shown().refused.contains("one size") && trace.shown().clips == 0, "what went wrong with a clip is said");
            trace.want(false);
            trace.want(true);
            for (const std::uint32_t side : {12U, 12U, 12U, 12U, 12U, 12U, 16U}) {
                give(side);
            }
            // Closed and opened again at once, whether that clip was computed, is being computed, or was not begun.
            trace.want(false);
            trace.want(true);
            trace.settle();
            Assertions::assertTrue(trace.shown().refused.empty() && trace.shown().clips == 0 && trace.shown().held == 0, "looked at again, what went wrong was with frames that are forgotten");
            for (const std::uint32_t side : {12U, 12U, 12U, 12U, 12U, 12U, 16U}) {
                give(side);
            }
            trace.settle();
            Assertions::assertTrue(!trace.shown().refused.empty(), "it goes wrong again with such frames");
            trace.startAgain();
            Assertions::assertTrue(trace.shown().refused.empty(), "it was of the stream that is left");
            for (int frame = 0; frame < 7; ++frame) {
                give(12);
            }
            trace.settle();
            Assertions::assertTrue(trace.shown().refused.empty() && trace.shown().clips == 1, "and the one that starts is followed");

            // An encoder that scoring needs and cannot be had stops the following until scoring is no longer asked for.
            VideoTrace unscored{[&]() -> Result<VideoModel> {
                                    auto made = smallVideoModel(shape);
                                    if (made) {
                                        made->looking = []() -> Result<std::unique_ptr<VideoEncoder>> { return fail(ErrorCode::Unsupported, "no room for another encoder"); };
                                    }
                                    return made;
                                },
                                shape};
            unscored.want(true);
            unscored.score(true);
            session(&unscored, 40, [&](std::uint64_t) { unscored.settle(); });
            Assertions::assertTrue(unscored.shown().refused.contains("no room") && unscored.shown().clips == 0, "why it shows nothing is said");
            unscored.score(false);
            session(&unscored, 40, [&](std::uint64_t) { unscored.settle(); });
            Assertions::assertTrue(unscored.shown().refused.empty() && unscored.shown().clips > 0, "no longer scored, it is followed");

            VideoTrace broken{[]() -> Result<VideoModel> { return fail(ErrorCode::Unsupported, "no such model"); }, shape};
            broken.want(true);
            Assertions::assertTrue(session(&broken, 40, [](std::uint64_t) {}) == alone, "a model that cannot be had stops nothing");
            broken.settle();
            Assertions::assertTrue(broken.shown().refused == "no such model" && broken.shown().clips == 0, "and it is said");
        })
        .Execute();
}};

} // namespace
