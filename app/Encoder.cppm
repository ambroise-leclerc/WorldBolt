// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - the workshop application
// Role: where an image encoder is computed on this machine (ADR-012; roadmap, W2): what it asks of
//       a backend, found by a backend that computes nothing; a plan for each backend the machine
//       offers, refused with its reason when it does not hold; and the choice among them, on the
//       measured time of a whole encoding and on nothing else.
//
// An image encoder is no world model, and no session runs it: this is what `worldbolt
// --encoder-info` prints, and what a view of it would be given.

export module worldbolt.app.encoder;

import std;
import worldbolt.core;
import worldbolt.events;
import worldbolt.terms;
import worldbolt.models.vision;
import worldbolt.models.video;
import worldbolt.compute.inventory;
import worldbolt.compute.tensor;
import worldbolt.compute.backend;
import worldbolt.compute.machine;
import worldbolt.compute.vulkan.backend;
import worldbolt.compute.links;
import worldbolt.compute.safetensors;
import worldbolt.compute.plan;
import worldbolt.compute.splitplan;
import worldbolt.app.options;
import worldbolt.app.engine;

export namespace worldbolt::app {

/// The image the weights of an encoder hold positions for, when it is a square: its side in pixels.
/// Fails with Unsupported when the positions are not those of a square image: nothing says then
/// what image to plan for.
[[nodiscard]] Result<std::size_t> sideOf(const VisionEncoder& encoder) {
    const auto across = static_cast<std::size_t>(std::llround(std::sqrt(static_cast<double>(encoder.patches()))));
    if (across == 0 || across * across != encoder.patches()) {
        return fail(ErrorCode::Unsupported, std::format("the weights hold positions for {} patches, which is not a square image: no image to plan for", encoder.patches()));
    }
    return across * encoder.patch();
}

/// What an image encoder asks of a backend, when it is assembled and for one image: found on a
/// backend that computes nothing.
struct EncoderProgram {
    compute::Program program;
    std::size_t side{0};    ///< Of the image, in pixels.
    std::size_t patch{0};
    std::size_t width{0};   ///< The numbers of a token.
    std::size_t blocks{0};
    std::size_t heads{0};
    std::size_t tokens{0};  ///< The token of the image and one for each patch.
    std::uint64_t tokenBytes{0}; ///< Of all the tokens of an image: what goes from one block to the next.
    /// The bytes of the weights two backends would hold, by the number of blocks the first computes.
    std::vector<std::pair<std::uint64_t, std::uint64_t>> weightsShared{};
    /// What reading its weights takes of host memory. Of a file read by parts it is measured: the encoder was assembled
    /// once, on a backend that computes nothing, and asked for each part as it does on any other.
    compute::WeightsInHost reading{};
    /// Of a video encoder: the video it was assembled for, whose frames are squares of `side`, and the frames of a token.
    std::optional<VideoShape> video{};
    std::size_t together{0};
};

[[nodiscard]] Result<EncoderProgram> traceEncoder(compute::WeightsSource weights, VisionEncoderConfig config) {
    const auto tracing = std::make_shared<const compute::TracingBackend>();
    const auto encoder = VisionEncoder::create(weights, config, tracing);
    if (!encoder) {
        return std::unexpected(encoder.error());
    }
    const auto side = sideOf(**encoder);
    if (!side) {
        return std::unexpected(side.error());
    }
    const std::vector<float> image(VisionEncoder::channels * *side * *side, 0.0F);
    tracing->beginStep();
    if (const auto encoded = (*encoder)->encode(image, *side, *side); !encoded) {
        return std::unexpected(encoded.error());
    }
    std::vector<std::pair<std::uint64_t, std::uint64_t>> shared;
    for (std::size_t firstBlocks = 0; firstBlocks <= (*encoder)->blocks(); ++firstBlocks) {
        shared.push_back((*encoder)->weightBytes(firstBlocks));
    }
    return EncoderProgram{.program = tracing->program(),
                          .side = *side,
                          .patch = (*encoder)->patch(),
                          .width = (*encoder)->width(),
                          .blocks = (*encoder)->blocks(),
                          .heads = (*encoder)->heads(),
                          .tokens = 1 + (*encoder)->patches(),
                          .tokenBytes = (*encoder)->tokenBytes(),
                          .weightsShared = std::move(shared),
                          .reading = {.bytes = weights.hostBytes(), .byParts = weights.byParts()}};
}

/// Whether the weights are those of a video encoder: they have the layer that turns blocks of frames into tokens, under
/// the name its publisher gives it.
[[nodiscard]] bool encodesVideos(const compute::WeightsSource& weights) {
    return std::ranges::contains(weights.names(), std::string_view{"encoder.embeddings.patch_embeddings.proj.weight"});
}

/// The most the pixels of a video may take to be described: an encoding goes through them twice, once as they are given
/// and once as rows, even on a backend that computes nothing.
inline constexpr std::uint64_t mostVideoBytes = std::uint64_t{512} << 20;

/// What a video encoder asks of a backend for a video of `shape`, whose frames are squares: its weights hold no
/// position, so nothing in them says what video to plan for.
[[nodiscard]] Result<EncoderProgram> traceVideoEncoder(compute::WeightsSource weights, VideoEncoderConfig config, VideoShape shape) {
    if (shape.width != shape.height) {
        return fail(ErrorCode::Unsupported, std::format("a video of {} x {} is asked for: the frames a video encoder is described for are squares", shape.width, shape.height));
    }
    constexpr std::size_t most = std::size_t{1} << 16; // of frames and of pixels: their product then fits 64 bits
    if (shape.frames > most || shape.width > most || shape.frames * VideoEncoder::channels * sizeof(float) * shape.width > mostVideoBytes / std::max<std::size_t>(shape.height, 1)) {
        return fail(ErrorCode::Unsupported, std::format("a video of {} frames of {} x {} takes more than {} of pixels, which is the most one is described for", shape.frames, shape.width,
                                                        shape.height, compute::planBytes(mostVideoBytes)));
    }
    const auto tracing = std::make_shared<const compute::TracingBackend>();
    const auto encoder = VideoEncoder::create(weights, config, shape, tracing);
    if (!encoder) {
        return std::unexpected(encoder.error());
    }
    const std::vector<float> video(shape.frames * VideoEncoder::channels * shape.width * shape.height, 0.0F);
    tracing->beginStep();
    if (const auto encoded = (*encoder)->encode(video); !encoded) {
        return std::unexpected(encoded.error());
    }
    const std::size_t tokens = (*encoder)->tokens();
    return EncoderProgram{.program = tracing->program(),
                          .side = shape.width,
                          .patch = (*encoder)->patch(),
                          .width = (*encoder)->width(),
                          .blocks = (*encoder)->blocks(),
                          .heads = (*encoder)->heads(),
                          .tokens = tokens,
                          .tokenBytes = tokens * (*encoder)->width() * sizeof(float),
                          .reading = {.bytes = weights.hostBytes(), .byParts = weights.byParts()},
                          .video = shape,
                          .together = (*encoder)->framesTogether()};
}

/// As many numbers, each a formula, between -1 and 1: what an encoding is timed on.
[[nodiscard]] std::vector<float> patternedPixels(std::size_t count) {
    std::vector<float> pixels(count);
    for (std::size_t i = 0; i < pixels.size(); ++i) {
        pixels[i] = static_cast<float>(static_cast<double>((i * 2654435761ULL) % 2001) / 1000.0 - 1.0);
    }
    return pixels;
}

/// An image of such numbers, in three channels.
[[nodiscard]] std::vector<float> patternedImage(std::size_t side) {
    return patternedPixels(VisionEncoder::channels * side * side);
}

/// And a video of them.
[[nodiscard]] std::vector<float> patternedVideo(VideoShape shape) {
    return patternedPixels(shape.frames * VideoEncoder::channels * shape.width * shape.height);
}

/// One encoding, waited for up to a bound.
struct TimedEncoding {
    double seconds{0.0};     ///< What it took; given up, what it had taken when it ended.
    Result<void> encoded{};  ///< NotReady when it was given up.
};

/// One encoding by an encoder that is ready, given up when a block ends once the flag is set.
using Encoding = std::function<Result<void>(const std::atomic<bool>* stop)>;

/// Encodes on a thread of its own, and gives it up when its block ends once `bound` seconds have
/// passed. Without a bound it is waited for.
[[nodiscard]] TimedEncoding encodeWithin(const Encoding& encode, std::optional<double> bound) {
    std::atomic<bool> stop{false};
    std::mutex mutex;
    std::condition_variable ended;
    bool done = false;
    TimedEncoding timed;
    const auto began = std::chrono::steady_clock::now();
    {
        const std::jthread encoding{[&] {
            auto encoded = encode(&stop);
            const std::lock_guard lock{mutex};
            timed.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
            timed.encoded = std::move(encoded);
            done = true;
            ended.notify_all();
        }};
        std::unique_lock lock{mutex};
        if (bound && !ended.wait_for(lock, std::chrono::duration<double>(*bound), [&] { return done; })) {
            stop.store(true); // it ends with its block; the thread is then joined
        }
        ended.wait(lock, [&] { return done; });
    }
    return timed;
}

/// The same for an image encoder and a square image.
[[nodiscard]] TimedEncoding encodeWithin(const VisionEncoder& encoder, std::span<const float> image, std::size_t side, std::optional<double> bound) {
    return encodeWithin(
        [&](const std::atomic<bool>* stop) -> Result<void> {
            if (const auto encoded = encoder.encode(image, side, side, stop); !encoded) {
                return std::unexpected(encoded.error());
            }
            return {};
        },
        bound);
}

/// A backend the encoder was offered, with its plan or the reason it has none, and the time of one
/// encoding when it was measured.
struct EncoderOffer {
    compute::Candidate candidate;
    bool givenUp{false}; ///< Its encoding was given up part of the way: its time is that of what it did.
    std::string device;  ///< The adapter and its driver. Empty for the processor.
    /// The most the backend said it held in its memory, its weights among them, until the encoding that was measured
    /// ended. Empty when it was not measured, and for a backend that does not say.
    std::optional<std::uint64_t> held{};
};

/// An encoder ready to compute, on the backend that was chosen for it.
template <typename Encoder>
struct Prepared {
    std::unique_ptr<Encoder> encoder;
    std::shared_ptr<const compute::Backend> backend;
    EncoderProgram asked;
    compute::ExecutionPlan plan;
    std::vector<EncoderOffer> offers; ///< Every backend it was offered, the chosen one first.
    std::string choice;               ///< How the backend was chosen, in words.
};
using EncoderPrepared = Prepared<VisionEncoder>;
using VideoEncoderPrepared = Prepared<VideoEncoder>;

/// How an encoder is made on a backend, and what one encoding of it is.
template <typename Encoder>
struct EncoderMade {
    std::function<Result<std::unique_ptr<Encoder>>(std::shared_ptr<const compute::Backend>)> on;
    std::function<Result<void>(const Encoder&, const std::atomic<bool>* stop)> encode;
    /// An encoding is waited for up to this many times the shortest so far, a number and how it is written.
    std::pair<double, std::string_view> patience{20.0, "twenty"};
};

/// An encoder on the backend the options ask for; left to choose, on the backend where one whole
/// encoding is measured to be the fastest.
///
/// Each backend is measured alone: its encoder is made, timed, and given back with what it
/// placed before the next is made, so that the weights are never held once for each backend,
/// which the plans, each made alone, do not count. The one chosen is made again at the end.
///
/// An encoding that has not ended after twenty times the shortest whole encoding so far is given
/// up when its block ends: until then it did the work of any encoding, so what is known of it is
/// that its whole encoding takes longer than that, and it cannot be chosen. Fails with the
/// reason when no backend holds a plan.
template <typename Encoder>
[[nodiscard]] Result<Prepared<Encoder>> prepareFrom(EncoderProgram asked, const EncoderMade<Encoder>& make, BackendKind kind, std::optional<std::size_t> adapter,
                                                    std::shared_ptr<EventStream> events) {
    using namespace compute;
    const auto machine = surveyMachine();
    if (!machine) {
        return std::unexpected(machine.error());
    }
    using Maker = std::function<Result<std::shared_ptr<const Backend>>(std::shared_ptr<EventStream>)>;
    struct Made {
        EncoderOffer offer;
        Maker backend; ///< Makes the backend again: nothing of it is kept while the others are measured.
        std::optional<Error> error;
    };
    std::vector<Made> made;
    const bool measured = kind == BackendKind::Fastest;
    const auto offer = [&](std::string label, Maker maker, std::optional<std::size_t> accelerator) {
        Made one{.offer = {.candidate = {.label = std::move(label), .plan = {}, .step = {}, .reason = {}}, .givenUp = false, .device = {}}, .backend = std::move(maker), .error = {}};
        const auto refuse = [&](const Error& error) {
            one.offer.candidate.plan.reset();
            one.offer.candidate.reason = error.message;
            one.error = error;
            made.push_back(std::move(one));
        };
        // What it holds while it is measured is told to a stream of its own.
        const auto said = std::make_shared<EventStream>();
        const auto backend = one.backend(said);
        if (!backend) {
            refuse(backend.error());
            return;
        }
        one.offer.device = (*backend)->device();
        const auto vulkan = std::dynamic_pointer_cast<const VulkanBackend>(*backend);
        const Executor executor = executorOf(**backend, accelerator, vulkan ? std::optional{vulkan->largestTensorBytes()} : std::nullopt,
                                             vulkan ? std::optional{VulkanBackend::largeAttention} : std::nullopt);
        auto plan = planOn(asked.program, executor, machine->inventory, measureLinksFor(asked.program, executor, *machine), asked.reading);
        if (!plan) {
            refuse(plan.error());
            return;
        }
        one.offer.candidate.plan = std::move(*plan);
        const auto encoder = make.on(*backend);
        if (!encoder) {
            refuse(encoder.error());
            return;
        }
        if (measured) {
            // One whole encoding, on a thread of its own, and waited for up to twenty times the shortest so far.
            std::optional<double> bound;
            for (const Made& other : made) {
                if (other.offer.candidate.step && !other.offer.givenUp) {
                    bound = std::min(bound.value_or(std::numeric_limits<double>::infinity()), make.patience.first * other.offer.candidate.step->medianSeconds);
                }
            }
            const TimedEncoding timed = encodeWithin([&](const std::atomic<bool>* stop) { return make.encode(**encoder, stop); }, bound);
            const Result<void>& encoded = timed.encoded;
            const double seconds = timed.seconds;
            const Totals totals = said->totals();
            if (const auto most = totals.mostHeld.find((*backend)->domain().value); most != totals.mostHeld.end() && most->second > 0) {
                one.offer.held = static_cast<std::uint64_t>(most->second);
            }
            if (!encoded && encoded.error().code != ErrorCode::NotReady) {
                one.offer.candidate.reason = encoded.error().message;
            } else {
                one.offer.givenUp = !encoded;
                one.offer.candidate.step = LinkMeasure{.transferBytes = asked.program.placedBytesPerStep, .passes = 1, .medianSeconds = seconds, .percentile95Seconds = seconds};
                if (one.offer.givenUp) {
                    one.offer.candidate.reason = std::format("{}: not ended after {} times the shortest so far", encoded.error().message, make.patience.second);
                }
            }
        }
        made.push_back(std::move(one));
        // The encoder and its backend end here, with what they placed: the next is measured alone.
    };

    if (computesOnACard(kind)) {
        const auto accelerator = adapter ? adapter : machine->firstVulkanAccelerator();
        offer(kind == BackendKind::VulkanHalf ? "Vulkan in 16-bit floats" : "Vulkan", [&](std::shared_ptr<EventStream> to) { return makeVulkanBackend(*machine, adapter, std::move(to), precisionOf(kind)); }, accelerator);
    } else if (kind != BackendKind::Fastest) {
        offer(kind == BackendKind::Avx2 ? "AVX2" : kind == BackendKind::Half ? "half-precision" : "reference", [&](std::shared_ptr<EventStream> to) { return makeBackend(kind, {}, std::move(to)); }, std::nullopt);
    } else {
        for (std::size_t accelerator = 0; accelerator < machine->inventory.accelerators.size(); ++accelerator) {
            if (machine->vulkanAdapterOf(accelerator)) {
                offer(std::format("Vulkan on accelerator {}", accelerator), [&, accelerator](std::shared_ptr<EventStream> to) { return makeVulkanBackend(*machine, accelerator, std::move(to)); }, accelerator);
            }
        }
        if (makeBackend(BackendKind::Avx2, {}, nullptr)) {
            offer("AVX2", [](std::shared_ptr<EventStream> to) { return makeBackend(BackendKind::Avx2, {}, std::move(to)); }, std::nullopt);
        }
        offer("reference", [](std::shared_ptr<EventStream> to) { return makeBackend(BackendKind::Reference, {}, std::move(to)); }, std::nullopt);
    }

    std::size_t chosen = 0;
    std::string choice = "by the command line";
    if (measured) {
        // A candidate that was given up has a time, that of what it did: it is not that of an encoding, and cannot be chosen.
        std::vector<Candidate> candidates;
        for (const Made& one : made) {
            Candidate candidate = one.offer.candidate;
            if (one.offer.givenUp) {
                candidate.step.reset();
            }
            candidates.push_back(std::move(candidate));
        }
        const auto best = chooseByMeasure(candidates);
        if (!best) {
            return std::unexpected(best.error());
        }
        chosen = *best;
        choice = "by measuring one encoding";
    } else if (!made.front().offer.candidate.plan) {
        return std::unexpected(*made.front().error);
    }
    // The one chosen is made again, alone.
    auto backend = made[chosen].backend(std::move(events));
    if (!backend) {
        return std::unexpected(backend.error());
    }
    auto encoder = make.on(*backend);
    if (!encoder) {
        return std::unexpected(encoder.error());
    }
    Prepared<Encoder> prepared{.encoder = std::move(*encoder),
                             .backend = std::move(*backend),
                             .asked = std::move(asked),
                             .plan = *made[chosen].offer.candidate.plan,
                             .offers = {},
                             .choice = std::move(choice)};
    prepared.offers.push_back(std::move(made[chosen].offer));
    for (std::size_t i = 0; i < made.size(); ++i) {
        if (i != chosen) {
            prepared.offers.push_back(std::move(made[i].offer));
        }
    }
    return prepared;
}

/// The image encoder of a weights file, prepared for the square image its positions are for.
[[nodiscard]] Result<EncoderPrepared> prepareEncoder(compute::WeightsSource weights, VisionEncoderConfig config, BackendKind kind = BackendKind::Fastest,
                                                     std::optional<std::size_t> adapter = std::nullopt, std::shared_ptr<EventStream> events = nullptr) {
    auto asked = traceEncoder(weights, config);
    if (!asked) {
        return std::unexpected(asked.error());
    }
    const std::size_t side = asked->side;
    const EncoderMade<VisionEncoder> make{.on = [=](std::shared_ptr<const compute::Backend> backend) { return VisionEncoder::create(weights, config, std::move(backend)); },
                                          .encode = [side, image = patternedImage(side)](const VisionEncoder& encoder, const std::atomic<bool>* stop) -> Result<void> {
                                              if (const auto encoded = encoder.encode(image, side, side, stop); !encoded) {
                                                  return std::unexpected(encoded.error());
                                              }
                                              return {};
                                          }};
    return prepareFrom<VisionEncoder>(std::move(*asked), make, kind, adapter, std::move(events));
}

/// The video encoder of a weights file, prepared for videos of `shape`, whose frames are squares.
[[nodiscard]] Result<VideoEncoderPrepared> prepareVideoEncoder(compute::WeightsSource weights, VideoEncoderConfig config, VideoShape shape, BackendKind kind = BackendKind::Fastest,
                                                               std::optional<std::size_t> adapter = std::nullopt, std::shared_ptr<EventStream> events = nullptr) {
    auto asked = traceVideoEncoder(weights, config, shape);
    if (!asked) {
        return std::unexpected(asked.error());
    }
    const EncoderMade<VideoEncoder> make{.on = [=](std::shared_ptr<const compute::Backend> backend) { return VideoEncoder::create(weights, config, shape, std::move(backend)); },
                                         .encode = [video = patternedVideo(shape)](const VideoEncoder& encoder, const std::atomic<bool>* stop) -> Result<void> {
                                             if (const auto encoded = encoder.encode(video, stop); !encoded) {
                                                 return std::unexpected(encoded.error());
                                             }
                                             return {};
                                         },
                                         .patience = {3.0, "three"}}; // an encoding of a video takes seconds where that of an image takes a tenth of one
    return prepareFrom<VideoEncoder>(std::move(*asked), make, kind, adapter, std::move(events));
}

/// What an encoder is made of and asks of a backend: what is known of it before any computes it.
[[nodiscard]] std::string describeAsked(const EncoderProgram& asked, std::string_view file, std::string_view digest) {
    std::string text = std::format("encoder     {}\n", file);
    text += std::format("weights sha256 {}\n", digest);
    const std::string_view one = asked.video ? "a video" : "an image";
    if (asked.video) {
        text += std::format("made of     {} blocks of {} heads, tokens of {} numbers; a video of {} frames of {} x {} is {} tokens, each of {} frames of {} x {}\n", asked.blocks, asked.heads,
                            asked.width, asked.video->frames, asked.side, asked.side, asked.tokens, asked.together, asked.patch, asked.patch);
        text += "it is       a video encoder: alone, it predicts nothing\n";
    } else {
        text += std::format("made of     {} blocks of {} heads, tokens of {} numbers; an image of {} x {} is {} patches of {} x {}, and a token for the image\n", asked.blocks,
                            asked.heads, asked.width, asked.side, asked.side, asked.tokens - 1, asked.patch, asked.patch);
        text += "it is       an image encoder: it predicts nothing, and is no world model\n";
    }
    // The operations of one encoding, counted by name, in the order they first appear.
    std::vector<std::pair<std::string, std::size_t>> counted;
    for (const compute::OperationRecord& operation : asked.program.operations) {
        const auto found = std::ranges::find_if(counted, [&](const auto& entry) { return entry.first == operation.name; });
        if (found == counted.end()) {
            counted.emplace_back(operation.name, 1);
        } else {
            ++found->second;
        }
    }
    std::string operations;
    for (const auto& [name, count] : counted) {
        operations += std::format("{}{} {}", operations.empty() ? "" : ", ", count, name);
    }
    text += std::format("asks        {} operations for {}: {}\n", asked.program.operations.size(), one, operations);
    text += std::format("            {} of weights placed once; for {} {} placed, {} of results, the largest tensor {}, {} brought back\n",
                        compute::planBytes(asked.program.weightBytes), one, compute::planBytes(asked.program.placedBytesPerStep),
                        compute::planBytes(asked.program.resultBytesPerStep), compute::planBytes(asked.program.largestTensorBytes),
                        compute::planBytes(asked.program.fetchedBytesPerStep));
    return text;
}

/// What `worldbolt --encoder-info` prints: what the encoder is, what it asks of a backend, the
/// backends it was offered with the time of an encoding on each, and the plan it is given.
template <typename Encoder>
[[nodiscard]] std::string describeEncoder(const Prepared<Encoder>& prepared, std::string_view file, std::string_view digest) {
    std::string text = describeAsked(prepared.asked, file, digest);
    text += std::format("chosen      {}\n", prepared.choice);
    for (std::size_t i = 0; i < prepared.offers.size(); ++i) {
        const EncoderOffer& offer = prepared.offers[i];
        const compute::Candidate& candidate = offer.candidate;
        const std::string where = offer.device.empty() ? candidate.label : std::format("{}, {}", candidate.label, offer.device);
        std::string said;
        if (!candidate.plan) {
            said = std::format("no plan: {}", candidate.reason);
        } else if (offer.givenUp) {
            said = std::format("over {:.2f} s, {}", candidate.step ? candidate.step->medianSeconds : 0.0, candidate.reason);
        } else if (candidate.step) {
            said = std::format("{:.3f} s for one {}{}", candidate.step->medianSeconds, prepared.asked.video ? "video" : "image",
                               offer.held ? std::format("; it held {} at most", compute::planBytes(*offer.held)) : std::string{});
        } else if (!candidate.reason.empty()) {
            said = std::format("not measured: {}", candidate.reason);
        } else {
            said = "not measured: it was asked for";
        }
        text += std::format("  {:<10}{}: {}\n", i == 0 ? "taken" : "", where, said);
    }
    text += std::format("plan        {}\n", compute::summarise(prepared.plan));
    const std::string whole = compute::describe(prepared.plan);
    for (const auto line : std::views::split(std::string_view{whole}.substr(0, whole.empty() ? 0 : whole.size() - 1), '\n')) {
        text += std::format("            {}\n", std::string_view{line});
    }
    return text;
}

/// An encoder computed by two backends, as it was measured: one whole encoding of an image, what
/// the backends said they moved during it, and how far its tokens are from those of an encoder
/// computed by the first backend alone.
struct EncoderSplitMeasured {
    std::size_t blocks{0};
    std::size_t firstBlocks{0}; ///< The blocks the first backend computes.
    std::string first;          ///< The two backends, as they name themselves, with their devices.
    std::string second;
    double seconds{0.0};        ///< One whole encoding, after one that was not timed.
    double aloneSeconds{0.0};   ///< The same by the first backend alone, measured the same way.
    std::uint64_t tokenBytes{0}; ///< The tokens of an image: what crosses from the first to the second.
    std::uint64_t placedBytes{0};  ///< What the backends published of that encoding.
    std::uint64_t fetchedBytes{0};
    bool published{false};         ///< Whether one of the two is on an adapter, which says what it moves.
    std::uint64_t weightsOfFirst{0}; ///< The bytes of the weights of the blocks each computes.
    std::uint64_t weightsOfSecond{0};
    double farthest{0.0};           ///< The largest difference of a number of a token from the first backend alone.
    std::string_view of{"image"};   ///< What one encoding is of.
};

/// A backend as a report names it.
[[nodiscard]] std::string namedInAReport(const compute::Backend& backend) {
    return backend.device().empty() ? std::format("the {} backend, on the processor", backend.name())
                                    : std::format("the {} backend{}, on {}", backend.name(), backend.precision() == compute::ElementType::Float16 ? " in 16-bit floats" : "", backend.device());
}

/// What a backend of this kind takes for tensors that take `bytes` in 32-bit floats.
[[nodiscard]] constexpr std::uint64_t heldBy(BackendKind kind, std::uint64_t bytes) noexcept {
    return kind == BackendKind::VulkanHalf ? bytes / sizeof(float) * compute::elementSize(compute::ElementType::Float16) : bytes;
}

/// How an encoder is made, split or not, and the tokens of one encoding of it.
template <typename Encoder>
struct SplitMade {
    std::function<Result<std::unique_ptr<Encoder>>(std::shared_ptr<const compute::Backend>, std::optional<typename Encoder::Split>)> on;
    std::function<Result<std::vector<float>>(const Encoder&)> pixels; ///< What is encoded, made once and before anything is timed.
    std::function<Result<compute::Tensor>(const Encoder&, std::span<const float> pixels)> tokens;
    std::string_view of; ///< What one encoding is of: "image", "video".
};

/// Computes the encoder with two backends, its first `firstBlocks` blocks on one and the others
/// on the other, and measures one encoding. Each backend is made new for it. A split that leaves
/// one of the two no block is refused with its reason, not moved.
template <typename Encoder>
[[nodiscard]] Result<EncoderSplitMeasured> measureSplitFrom(const SplitMade<Encoder>& make, BackendKind firstKind, BackendKind secondKind, std::size_t firstBlocks,
                                                            std::optional<std::size_t> adapter) {
    const auto events = std::make_shared<EventStream>();
    auto first = makeBackend(firstKind, adapter, events);
    auto second = makeBackend(secondKind, adapter, events);
    if (!first || !second) {
        return std::unexpected(!first ? first.error() : second.error());
    }
    auto split = make.on(*first, typename Encoder::Split{.from = firstBlocks, .backend = *second});
    if (!split) {
        return std::unexpected(split.error());
    }
    const auto pixels = make.pixels(**split);
    if (!pixels) {
        return std::unexpected(pixels.error());
    }
    EncoderSplitMeasured measured{.blocks = (*split)->blocks(), .firstBlocks = firstBlocks, .first = namedInAReport(**first), .second = namedInAReport(**second), .of = make.of};
    measured.tokenBytes = (*split)->tokenBytes();
    measured.published = !(*first)->computesAtOnce() || !(*second)->computesAtOnce();
    std::tie(measured.weightsOfFirst, measured.weightsOfSecond) = (*split)->weightBytes(firstBlocks);
    measured.weightsOfFirst = heldBy(firstKind, measured.weightsOfFirst);
    measured.weightsOfSecond = heldBy(secondKind, measured.weightsOfSecond);
    // One encoding that is not timed: a card compiles its kernels at the first.
    if (const auto warm = make.tokens(**split, *pixels); !warm) {
        return std::unexpected(warm.error());
    }
    const Totals before = events->totals();
    const auto began = std::chrono::steady_clock::now();
    const auto encoded = make.tokens(**split, *pixels);
    measured.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
    if (!encoded) {
        return std::unexpected(encoded.error());
    }
    const Totals during = since(events->totals(), before);
    for (const auto& [executor, did] : during.executors) {
        measured.placedBytes += did.bytesPlaced;
        measured.fetchedBytes += did.bytesFetched;
    }
    // Against the first backend alone, made new: the same encoding.
    split->reset();
    auto alone = makeBackend(firstKind, adapter);
    if (!alone) {
        return std::unexpected(alone.error());
    }
    auto whole = make.on(*alone, std::nullopt);
    if (!whole) {
        return std::unexpected(whole.error());
    }
    if (const auto warm = make.tokens(**whole, *pixels); !warm) {
        return std::unexpected(warm.error());
    }
    const auto aloneBegan = std::chrono::steady_clock::now();
    const auto expected = make.tokens(**whole, *pixels);
    measured.aloneSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - aloneBegan).count();
    if (!expected) {
        return std::unexpected(expected.error());
    }
    const auto wanted = *expected->floats();
    const auto computed = *encoded->floats();
    for (std::size_t i = 0; i < wanted.size() && i < computed.size(); ++i) {
        const double apart = std::abs(static_cast<double>(wanted[i]) - static_cast<double>(computed[i]));
        measured.farthest = apart > measured.farthest || std::isnan(apart) ? apart : measured.farthest;
    }
    return measured;
}

/// The same for the image encoder of a weights file and the square image its positions are for.
[[nodiscard]] Result<EncoderSplitMeasured> measureSplitEncoder(compute::WeightsSource weights, VisionEncoderConfig config, BackendKind firstKind,
                                                               BackendKind secondKind, std::size_t firstBlocks, std::optional<std::size_t> adapter = std::nullopt) {
    const SplitMade<VisionEncoder> make{.on = [=](std::shared_ptr<const compute::Backend> first, std::optional<VisionEncoder::Split> split) {
                                            return VisionEncoder::create(weights, config, std::move(first), std::move(split));
                                        },
                                        .pixels = [](const VisionEncoder& encoder) -> Result<std::vector<float>> {
                                            const auto side = sideOf(encoder);
                                            if (!side) {
                                                return std::unexpected(side.error());
                                            }
                                            return patternedImage(*side);
                                        },
                                        .tokens = [](const VisionEncoder& encoder, std::span<const float> pixels) -> Result<compute::Tensor> {
                                            const auto side = sideOf(encoder);
                                            if (!side) {
                                                return std::unexpected(side.error());
                                            }
                                            auto encoded = encoder.encode(pixels, *side, *side);
                                            if (!encoded) {
                                                return std::unexpected(encoded.error());
                                            }
                                            return std::move(encoded->tokens);
                                        },
                                        .of = "image"};
    return measureSplitFrom<VisionEncoder>(make, firstKind, secondKind, firstBlocks, adapter);
}

/// And for its video encoder and videos of `shape`.
[[nodiscard]] Result<EncoderSplitMeasured> measureSplitVideoEncoder(compute::WeightsSource weights, VideoEncoderConfig config, VideoShape shape, BackendKind firstKind,
                                                                    BackendKind secondKind, std::size_t firstBlocks, std::optional<std::size_t> adapter = std::nullopt) {
    const SplitMade<VideoEncoder> make{.on = [=](std::shared_ptr<const compute::Backend> first, std::optional<VideoEncoder::Split> split) {
                                           return VideoEncoder::create(weights, config, shape, std::move(first), std::move(split));
                                       },
                                       .pixels = [=](const VideoEncoder&) -> Result<std::vector<float>> { return patternedVideo(shape); },
                                       .tokens = [](const VideoEncoder& encoder, std::span<const float> pixels) -> Result<compute::Tensor> {
                                           auto encoded = encoder.encode(pixels);
                                           if (!encoded) {
                                               return std::unexpected(encoded.error());
                                           }
                                           return std::move(encoded->tokens);
                                       },
                                       .of = "video"};
    return measureSplitFrom<VideoEncoder>(make, firstKind, secondKind, firstBlocks, adapter);
}

/// What a measured split says, as the lines a report prints.
[[nodiscard]] std::string describeSplit(const EncoderSplitMeasured& split) {
    std::string text = std::format("split       blocks 1 to {} on {}; blocks {} to {} on {}\n", split.firstBlocks, split.first, split.firstBlocks + 1, split.blocks, split.second);
    text += std::format("            one {}: {:.3f} s, where the first backend alone takes {:.3f} s; each measured once, after an encoding that was not timed\n", split.of, split.seconds,
                        split.aloneSeconds);
    text += std::format("            between the two, at each {}, the tokens are fetched from the first and placed on the second: {}\n", split.of, compute::planBytes(split.tokenBytes));
    text += split.published ? std::format("            during that {} the backend on an adapter said it placed {} and brought back {}: what it was given, and what was read from it\n", split.of,
                                          compute::planBytes(split.placedBytes), compute::planBytes(split.fetchedBytes))
                            : std::string{"            both compute in host memory the program reads: nothing moves, and nothing is published of a transfer\n"};
    text += std::format("            weights: {} with the first, {} with the second; those of one never go to the other\n", compute::planBytes(split.weightsOfFirst),
                        compute::planBytes(split.weightsOfSecond));
    text += std::format("            its tokens are within {:.1e} of those of the first backend alone\n", split.farthest);
    text += "            it is not a plan: nothing chose where to split, and a split is not preferred to a backend alone unless a measure says so\n";
    return text;
}

/// A way to share an encoder out between two backends, as it was tried under a budget.
struct SplitTried {
    std::size_t firstBlocks{0};       ///< The blocks on the first backend: none, all, or some.
    std::uint64_t weightsOfFirst{0};
    std::optional<double> seconds{};  ///< One whole encoding, after one that was not timed. Absent: not measured whole.
    std::optional<std::uint64_t> held{}; ///< The most the first backend said it held in its memory. Absent: it was not made, or said nothing.
    std::uint64_t placedBytes{0};     ///< What both said they moved during the encoding that was timed.
    std::uint64_t fetchedBytes{0};
    std::string reason{};             ///< Why it cannot be taken, when it cannot.
    std::optional<compute::SplitPlan> plan{}; ///< The plan of this way, when it was made.
};

/// The sharing out that was taken: the fastest measured among those the budget holds.
struct SplitThatFits {
    std::uint64_t budget{0}; ///< The most the first backend was allowed to hold, in bytes.
    std::size_t blocks{0};
    std::string first{};
    std::string second{};
    std::uint64_t tokenBytes{0};
    std::size_t taken{0};          ///< Index in `tried`.
    std::vector<SplitTried> tried{}; ///< From all the blocks on the first backend to none.
};

/// The way to share an encoder out that is tried: who computes the first blocks, who the others.
struct WayToShare {
    BackendKind first{BackendKind::Reference};
    BackendKind second{BackendKind::Reference};
    std::size_t firstBlocks{0};
    std::optional<std::size_t> adapter{};
    std::optional<std::uint64_t> budget{}; ///< The most the first may hold in its memory, in bytes.
};

/// Makes the backends and the encoder of one way, computes an image that is not timed, then one
/// that is, given up once it has taken longer than `best`. What the way holds is what the first
/// backend published while it computed. A way that cannot be taken has its reason; a backend that
/// cannot be made fails. With `expected`, the way is computed only if its plan is that one, and
/// fails with what differs when it is not.
[[nodiscard]] Result<SplitTried> tryWay(compute::WeightsSource weights, VisionEncoderConfig config, const EncoderProgram& asked, std::span<const float> image, const WayToShare& way,
                                        std::optional<double> best = std::nullopt, const compute::SplitPlan* expected = nullptr) {
    SplitTried one{.firstBlocks = way.firstBlocks};
    const bool whole = way.firstBlocks == asked.blocks;
    const auto [ofFirstBlocks, ofOthers] = asked.weightsShared[way.firstBlocks];
    if (way.firstBlocks > 0) {
        one.weightsOfFirst = heldBy(way.first, whole ? ofFirstBlocks + ofOthers : ofFirstBlocks);
    }
    if (way.budget && one.weightsOfFirst > *way.budget) {
        one.reason = std::format("not made: its weights alone take {}", compute::planBytes(one.weightsOfFirst));
        return one;
    }
    // Each backend tells a stream of its own what it holds, so that two in one memory are told apart.
    const auto ofFirst = std::make_shared<EventStream>();
    const auto ofSecond = std::make_shared<EventStream>();
    std::shared_ptr<const compute::Backend> first;
    std::shared_ptr<const compute::Backend> second;
    for (const auto& [backend, kind, stream, computes] :
         {std::tuple{&first, way.first, ofFirst, way.firstBlocks > 0}, std::tuple{&second, way.second, ofSecond, !whole}}) {
        if (computes) {
            auto made = makeBackend(kind, way.adapter, stream);
            if (!made) {
                return std::unexpected(made.error());
            }
            *backend = std::move(*made);
        }
    }
    // The plan of this way: what it says is known before anything is computed.
    const auto acceleratorOf = [&](const compute::Backend& backend) -> Result<std::optional<std::size_t>> {
        if (backend.computesAtOnce()) {
            return std::optional<std::size_t>{};
        }
        if (way.adapter) {
            return way.adapter;
        }
        const auto machine = compute::surveyMachine();
        if (!machine) {
            return std::unexpected(machine.error());
        }
        return machine->firstVulkanAccelerator();
    };
    compute::SplitPlan plan{.weights = weights.sha256(), .program = compute::digestOf(asked.program), .blocks = asked.blocks, .heads = asked.heads};
    if (first) {
        const auto accelerator = acceleratorOf(*first);
        if (!accelerator) {
            return std::unexpected(accelerator.error());
        }
        plan.budget = way.budget;
        plan.segments.push_back(compute::segmentOn(*first, *accelerator, 1, way.firstBlocks, one.weightsOfFirst));
    }
    if (second) {
        const auto accelerator = acceleratorOf(*second);
        if (!accelerator) {
            return std::unexpected(accelerator.error());
        }
        plan.segments.push_back(compute::segmentOn(*second, *accelerator, way.firstBlocks + 1, asked.blocks, heldBy(way.second, first ? ofOthers : ofFirstBlocks + ofOthers)));
    }
    plan.transfers = compute::transfersOf(plan.segments, asked.program.placedBytesPerStep, asked.tokenBytes, asked.program.fetchedBytesPerStep);
    if (expected != nullptr) {
        if (const auto why = compute::whyNotHeld(*expected, plan)) {
            return fail(ErrorCode::Unsupported, std::format("the plan {} does not hold here: {}", compute::identityOf(*expected), *why));
        }
    }
    auto encoder = !first   ? VisionEncoder::create(weights, config, second)
                   : !second ? VisionEncoder::create(weights, config, first)
                             : VisionEncoder::create(weights, config, first, VisionEncoder::Split{.from = way.firstBlocks, .backend = second});
    if (!encoder) {
        one.reason = encoder.error().message;
        return one;
    }
    one.plan = std::move(plan);
    // One encoding that is not timed, and is let go to its end: a card compiles its kernels at the first, and what that
    // takes says nothing of the next.
    TimedEncoding timed = encodeWithin(**encoder, image, asked.side, std::nullopt);
    const auto heldByFirst = [&]() -> std::optional<std::uint64_t> {
        if (!first) {
            return std::nullopt;
        }
        const Totals said = ofFirst->totals();
        const auto held = said.mostHeld.find(first->domain().value);
        return held != said.mostHeld.end() ? std::optional{static_cast<std::uint64_t>(std::max<std::int64_t>(held->second, 0))} : std::nullopt;
    };
    one.held = heldByFirst();
    // What went over the budget already is not timed, nor what may have: a backend that does not say what it held is not known to be within it.
    const bool bound = first && way.budget;
    if (timed.encoded && (!bound || (one.held && *one.held <= *way.budget))) {
        const Totals firstBefore = ofFirst->totals();
        const Totals secondBefore = ofSecond->totals();
        timed = encodeWithin(**encoder, image, asked.side, best);
        for (const Totals& during : {since(ofFirst->totals(), firstBefore), since(ofSecond->totals(), secondBefore)}) {
            for (const auto& [executor, did] : during.executors) {
                one.placedBytes += did.bytesPlaced;
                one.fetchedBytes += did.bytesFetched;
            }
        }
        one.held = heldByFirst();
    }
    if (timed.encoded && bound && !one.held) {
        one.reason = "refused: the first backend does not say what it holds";
    } else if (bound && one.held && *one.held > *way.budget) {
        one.reason = std::format("over the budget: it held {} while it computed", compute::planBytes(*one.held));
    } else if (!timed.encoded && timed.encoded.error().code == ErrorCode::NotReady) {
        one.reason = std::format("given up after {:.3f} s, longer than the fastest so far", timed.seconds);
    } else if (!timed.encoded) {
        one.reason = timed.encoded.error().message;
    } else {
        one.seconds = timed.seconds;
    }
    return one;
}

/// Shares an encoder out between two backends so that the first holds at most `budget` bytes in
/// its memory, and takes the way that is measured to be the fastest, a backend alone among them.
///
/// Every way whose weights leave the first within its budget is made and timed, from the most
/// blocks on the first to none; one whose weights alone are over it is not made. What a way holds
/// is what the backend published while it computed, its tensors and what it needs besides, and
/// not an estimate: a way that went over the budget is refused with that figure, having held it.
/// A timed encoding is given up once it has taken longer than the fastest so far: it cannot be
/// taken any more. Fails when no way holds.
[[nodiscard]] Result<SplitThatFits> shareOutWithin(compute::WeightsSource weights, VisionEncoderConfig config, BackendKind firstKind, BackendKind secondKind, std::uint64_t budget,
                                                   std::optional<std::size_t> adapter = std::nullopt) {
    const auto asked = traceEncoder(weights, config);
    if (!asked) {
        return std::unexpected(asked.error());
    }
    const std::vector<float> image = patternedImage(asked->side);
    SplitThatFits fits{.budget = budget, .blocks = asked->blocks, .tokenBytes = asked->tokenBytes};
    for (const auto& [kind, name] : {std::pair{firstKind, &fits.first}, std::pair{secondKind, &fits.second}}) {
        const auto backend = makeBackend(kind, adapter);
        if (!backend) {
            return std::unexpected(backend.error());
        }
        *name = namedInAReport(**backend);
    }
    std::optional<double> best;
    for (std::size_t firstBlocks = asked->blocks + 1; firstBlocks-- > 0;) {
        auto one = tryWay(weights, config, *asked, image, {.first = firstKind, .second = secondKind, .firstBlocks = firstBlocks, .adapter = adapter, .budget = budget}, best);
        if (!one) {
            return std::unexpected(one.error());
        }
        if (one->seconds && (!best || *one->seconds < *best)) {
            best = one->seconds;
            fits.taken = fits.tried.size();
        }
        fits.tried.push_back(std::move(*one));
    }
    if (!best) {
        return fail(ErrorCode::Unsupported, std::format("no way to share this encoder out leaves the first backend within {}: {}", compute::planBytes(budget), fits.tried.back().reason));
    }
    return fits;
}

/// Computes an encoder as a plan says, without choosing anything, and times one image. A plan
/// that does not hold is refused with its reason: other weights, another program, another device
/// or driver, a budget that is passed, or bytes that moved and are not those it states.
[[nodiscard]] Result<SplitTried> runPlan(compute::WeightsSource weights, const compute::SplitPlan& plan) {
    const auto refused = [&](std::string_view why) { return fail(ErrorCode::Unsupported, std::format("the plan {} does not hold here: {}", compute::identityOf(plan), why)); };
    if (plan.weights != weights.sha256()) {
        return refused(std::format("it was made for the weights {}, and these are {}", plan.weights.substr(0, 12), weights.sha256().substr(0, 12)));
    }
    const auto asked = traceEncoder(weights, {.heads = plan.heads});
    if (!asked) {
        return std::unexpected(asked.error());
    }
    if (plan.blocks != asked->blocks || plan.segments.empty() || plan.segments.back().lastBlock != asked->blocks) {
        return refused(std::format("it says who computes {} blocks, and the encoder has {}", plan.blocks, asked->blocks));
    }
    const auto first = kindOf(plan.segments.front());
    const auto second = kindOf(plan.segments.back());
    if (!first || !second) {
        return refused(std::format("this version has no {} backend", (!first ? plan.segments.front() : plan.segments.back()).backend));
    }
    std::optional<std::size_t> adapter;
    for (const compute::PlanSegment& segment : plan.segments) {
        if (segment.accelerator) {
            adapter = segment.accelerator;
        }
    }
    auto one = tryWay(weights, {.heads = plan.heads}, *asked, patternedImage(asked->side),
                      {.first = *first, .second = *second, .firstBlocks = plan.segments.front().lastBlock, .adapter = adapter, .budget = plan.budget}, std::nullopt, &plan);
    if (!one) {
        return std::unexpected(one.error());
    }
    if (!one->seconds) {
        return refused(one->reason);
    }
    if (const auto [placed, fetched] = plan.movedPerStep(); one->placedBytes != placed || one->fetchedBytes != fetched) {
        return refused(std::format("it says {} placed and {} brought back at each image, and the backends said {} and {}", compute::planBytes(placed), compute::planBytes(fetched),
                                   compute::planBytes(one->placedBytes), compute::planBytes(one->fetchedBytes)));
    }
    return one;
}

/// The weights of an encoder as a command reads them: whole, or part by part through a lane.
class EncoderWeights {
public:
    [[nodiscard]] static Result<EncoderWeights> read(const std::filesystem::path& file, std::optional<LaneKind> byParts) {
        EncoderWeights weights;
        const auto recorded = [&]() -> Result<EncoderWeights> {
            auto record = compute::fetchRecordOf(file, weights.sha256());
            if (!record) {
                return std::unexpected(record.error());
            }
            weights.fetched_ = std::move(*record);
            return std::move(weights);
        };
        if (!byParts) {
            auto whole = compute::readSafetensors(file);
            if (!whole) {
                return std::unexpected(whole.error());
            }
            weights.whole_ = std::make_unique<compute::WeightsFile>(std::move(*whole));
            return recorded();
        }
        auto lane = openLane(file, *byParts);
        if (!lane) {
            return std::unexpected(lane.error());
        }
        auto parts = compute::WeightsByParts::open(std::move(*lane));
        if (!parts) {
            return fail(parts.error().code, std::format("'{}': {}", file.string(), parts.error().message));
        }
        weights.parts_ = std::make_unique<compute::WeightsByParts>(std::move(*parts));
        return recorded();
    }

    [[nodiscard]] compute::WeightsSource source() const { return whole_ ? compute::WeightsSource{*whole_} : compute::WeightsSource{*parts_}; }
    [[nodiscard]] const std::string& sha256() const { return whole_ ? whole_->sha256 : parts_->sha256(); }
    [[nodiscard]] const std::map<std::string, std::string, std::less<>>& metadata() const { return whole_ ? whole_->metadata : parts_->metadata(); }

    /// The terms of their use: those the file states; and when it states none, the licence its repository stated when it was
    /// fetched, as the record beside it says, whose limits are then to be read there. Nothing when neither says any.
    [[nodiscard]] Result<std::optional<Terms>> terms() const {
        auto stated = termsOf(metadata());
        if (!stated || *stated || !fetched_ || fetched_->licence.empty()) {
            return stated;
        }
        std::map<std::string, std::string, std::less<>> entries{{"licence", fetched_->licence}};
        if (!fetched_->repository.empty()) {
            entries.emplace("licence_from", std::format("the repository {}", fetched_->repository));
        }
        if (!fetched_->fetchedOn.empty()) {
            entries.emplace("licence_read", fetched_->fetchedOn);
        }
        return termsOf(entries);
    }

    /// The same, as the lines of a report, which say who states them.
    [[nodiscard]] Result<std::string> describeTheirTerms() const {
        const auto stated = termsOf(metadata());
        const auto known = terms();
        if (!stated || !known) {
            return std::unexpected(!stated ? stated.error() : known.error());
        }
        if (*stated || !*known) {
            return describeTerms(*stated);
        }
        return std::format("licence     {}, as {} stated it{}; the file itself states none\nlimits      not said there: read the licence", (*known)->licence,
                           (*known)->from.empty() ? std::string{"its repository"} : (*known)->from,
                           (*known)->read.empty() ? std::string{" when it was fetched"} : std::format(" when it was fetched, on {}", (*known)->read));
    }

    /// How they were read, when it was part by part, as the lines a report ends with.
    [[nodiscard]] std::string describeReading() const {
        if (!parts_) {
            return {};
        }
        return std::format("read        part by part through the {} lane, never whole: {} identified in {:.2f} s, then {} read in {:.2f} s, each time a backend was given them\n"
                           "            the parts and what they were read into took {} of host memory at most, together; what a backend keeps on their way to a card is not counted\n",
                           parts_->lane(), compute::planBytes(parts_->fileBytes()), parts_->secondsToIdentify(), compute::planBytes(parts_->partBytes()), parts_->secondsToReadParts(),
                           compute::planBytes(parts_->mostHeldBytes()));
    }

private:
    std::unique_ptr<compute::WeightsFile> whole_;
    std::unique_ptr<compute::WeightsByParts> parts_;
    std::optional<compute::FetchRecord> fetched_{}; ///< What the record beside the file says, when there is one.
};

/// What running a plan says: the plan, the time of one image, and beside each transfer what its
/// link gives now at that size, which is a measure of the link and not a part of that time.
[[nodiscard]] Result<std::string> planReport(const std::filesystem::path& file, const std::filesystem::path& planFile, std::optional<LaneKind> byParts = std::nullopt) {
    const auto plan = compute::readPlan(planFile);
    if (!plan) {
        return std::unexpected(plan.error());
    }
    const auto weights = EncoderWeights::read(file, byParts);
    if (!weights) {
        return std::unexpected(weights.error());
    }
    const auto terms = weights->describeTheirTerms();
    if (!terms) {
        return std::unexpected(terms.error());
    }
    const auto ran = runPlan(weights->source(), *plan);
    if (!ran) {
        return std::unexpected(ran.error());
    }
    std::string text = std::format("encoder     {}\nweights sha256 {}\n{}\n", file.string(), weights->sha256(), *terms);
    text += compute::describe(*plan);
    text += std::format("            read from {}: it holds, and nothing was chosen again\n", planFile.string());
    text += std::format("one image   {:.3f} s, after one that was not timed{}\n", *ran->seconds,
                        ran->held ? std::format("; the first held {} at most", compute::planBytes(*ran->held)) : std::string{});
    text += weights->describeReading();
    if (plan->transfers.empty()) {
        return text;
    }
    text += "            the backends moved the bytes the plan says\n";
    const auto machine = compute::surveyMachine();
    if (!machine) {
        return std::unexpected(machine.error());
    }
    for (const compute::PlanSegment& segment : plan->segments) {
        if (!segment.accelerator || *segment.accelerator >= machine->inventory.accelerators.size()) {
            continue;
        }
        const std::string there = std::format("accelerator {}", *segment.accelerator);
        for (const compute::StepTransfer& transfer : plan->transfers) {
            const bool up = transfer.to == there;
            if (!up && transfer.from != there) {
                continue;
            }
            const compute::Program moved{.placedBytesPerStep = up ? transfer.bytes : 0, .fetchedBytesPerStep = up ? 0 : transfer.bytes};
            const compute::Executor executor{.accelerator = segment.accelerator, .domain = machine->inventory.accelerators[*segment.accelerator].domain, .holdsItsTensors = true};
            const compute::MeasuredLinks links = measureLinksFor(moved, executor, *machine);
            // An adapter that draws from host memory is reached by copies within it, as a plan has it; a card only by its own link.
            const auto& ofTheCard = up ? links.toAccelerator : links.fromAccelerator;
            const auto found = ofTheCard.find(*segment.accelerator);
            const compute::Link* const link = executor.domain == compute::hostDomain ? (links.hostToHost ? &*links.hostToHost : nullptr) : found != ofTheCard.end() ? &found->second : nullptr;
            const auto measure = link != nullptr ? compute::nearestMeasure(*link, transfer.bytes) : std::nullopt;
            text += std::format("            {} from {} to {}: {}\n", compute::planBytes(transfer.bytes), transfer.from, transfer.to,
                                measure ? std::format("{:.2f} ms on that link now, alone (median of {})", static_cast<double>(transfer.bytes) / measure->medianBytesPerSecond() * 1e3, measure->passes)
                                        : std::string{"that link was not measured"});
        }
    }
    return text;
}

/// What the sharing out under a budget says, as the lines a report prints.
[[nodiscard]] std::string describeFit(const SplitThatFits& fits) {
    const auto shared = [&](std::size_t firstBlocks) {
        return firstBlocks == 0             ? std::string{"every block on the second"}
               : firstBlocks == fits.blocks ? std::string{"every block on the first"}
                                            : std::format("blocks 1 to {} on the first, {} to {} on the second", firstBlocks, firstBlocks + 1, fits.blocks);
    };
    const SplitTried& taken = fits.tried[fits.taken];
    std::string text = std::format("shared out  between {}, the first, and {}, the second\n", fits.first, fits.second);
    text += std::format("            the first may hold {} at most in its memory: {} is taken, the fastest measured of those that stay within it\n", compute::planBytes(fits.budget), shared(taken.firstBlocks));
    for (std::size_t i = 0; i < fits.tried.size(); ++i) {
        const SplitTried& one = fits.tried[i];
        std::string said = one.seconds ? std::format("{:.3f} s for one image", *one.seconds) : one.reason;
        if (one.seconds && one.held) {
            said += std::format("; the first held {} at most, {} of weights among them", compute::planBytes(*one.held), compute::planBytes(one.weightsOfFirst));
        }
        text += std::format("  {:<10}{}: {}\n", i == fits.taken ? "taken" : "", shared(one.firstBlocks), said);
    }
    if (taken.firstBlocks > 0 && taken.firstBlocks < fits.blocks) {
        text += std::format("            at each image the tokens cross from the first to the second, {}; during the image that was timed the backends said they placed {} and brought back {}\n",
                            compute::planBytes(fits.tokenBytes), compute::planBytes(taken.placedBytes), compute::planBytes(taken.fetchedBytes));
    }
    text += "            each was timed once, after an encoding that was not: two that are close may change places from one run to the next\n";
    return text;
}

/// Reads a weights file, prepares its video encoder for videos of `shape` and describes it. With
/// `split`, the encoder is also computed by two backends, that of `kind` for its first blocks.
[[nodiscard]] Result<std::string> videoEncoderReport(const std::filesystem::path& file, std::size_t heads, VideoShape shape, BackendKind kind, std::optional<std::size_t> adapter,
                                                     std::optional<LaneKind> byParts = std::nullopt, std::optional<std::pair<std::size_t, BackendKind>> split = std::nullopt) {
    const auto weights = EncoderWeights::read(file, byParts);
    if (!weights) {
        return std::unexpected(weights.error());
    }
    const auto terms = weights->describeTheirTerms();
    if (!terms) {
        return std::unexpected(terms.error());
    }
    if (!encodesVideos(weights->source())) {
        return fail(ErrorCode::Unsupported, std::format("'{}' holds no video encoder: --encoder-video is for one", file.string()));
    }
    std::string text;
    if (const auto prepared = prepareVideoEncoder(weights->source(), {.heads = heads}, shape, kind, adapter); prepared) {
        text = describeEncoder(*prepared, file.string(), weights->sha256()) + *terms + "\n";
    } else {
        return std::unexpected(prepared.error());
    } // what it placed is given back before the split places its own
    if (split) {
        const auto measured = measureSplitVideoEncoder(weights->source(), {.heads = heads}, shape, kind, split->second, split->first, adapter);
        if (!measured) {
            return fail(measured.error().code, std::format("the split that was asked for does not hold: {}", measured.error().message));
        }
        text += describeSplit(*measured);
    }
    return text + weights->describeReading();
}

/// Reads a weights file, prepares its encoder and describes it. With `split`, the encoder is also
/// computed by two backends, that of `kind` for its first blocks and the one named for the rest;
/// with `within`, it is shared out between the two so that the first holds at most that many bytes,
/// and the plan that was taken is written to `savePlan` when it names a file.
[[nodiscard]] Result<std::string> encoderReport(const std::filesystem::path& file, std::size_t heads, BackendKind kind, std::optional<std::size_t> adapter,
                                                std::optional<std::pair<std::size_t, BackendKind>> split = std::nullopt,
                                                std::optional<std::pair<std::uint64_t, BackendKind>> within = std::nullopt,
                                                const std::filesystem::path& savePlan = {}, std::optional<LaneKind> byParts = std::nullopt) {
    if (std::error_code ignored; !savePlan.empty() && std::filesystem::exists(std::filesystem::symlink_status(savePlan, ignored))) {
        return fail(ErrorCode::Io, std::format("cannot create '{}': a file that exists is not written over", savePlan.string())); // said before the search, not after
    }
    const auto weights = EncoderWeights::read(file, byParts);
    if (!weights) {
        return std::unexpected(weights.error());
    }
    // What the file states of its use, before anything is computed with it.
    const auto terms = weights->describeTheirTerms();
    if (!terms) {
        return std::unexpected(terms.error());
    }
    if (encodesVideos(weights->source())) {
        return fail(ErrorCode::Unsupported, std::format("'{}' holds a video encoder: say the video it is described for, --encoder-video FRAMES:SIDE", file.string()));
    }
    std::string text;
    if (within) {
        // Under a budget the whole encoder is computed by the first backend only if the search finds that it fits.
        const auto asked = traceEncoder(weights->source(), {.heads = heads});
        if (!asked) {
            return std::unexpected(asked.error());
        }
        text = describeAsked(*asked, file.string(), weights->sha256());
    } else {
        const auto prepared = prepareEncoder(weights->source(), {.heads = heads}, kind, adapter);
        if (!prepared) {
            return std::unexpected(prepared.error());
        }
        text = describeEncoder(*prepared, file.string(), weights->sha256());
    } // what it placed is given back before the split places its own
    text += *terms + "\n";
    if (split) {
        const auto measured = measureSplitEncoder(weights->source(), {.heads = heads}, kind, split->second, split->first, adapter);
        if (!measured) {
            return fail(measured.error().code, std::format("the split that was asked for does not hold: {}", measured.error().message));
        }
        text += describeSplit(*measured);
    }
    if (within) {
        const auto fits = shareOutWithin(weights->source(), {.heads = heads}, kind, within->second, within->first, adapter);
        if (!fits) {
            return std::unexpected(fits.error());
        }
        text += describeFit(*fits);
        const compute::SplitPlan& taken = *fits->tried[fits->taken].plan;
        text += compute::describe(taken);
        if (!savePlan.empty()) {
            if (const auto written = compute::writePlan(savePlan, taken); !written) {
                return std::unexpected(written.error());
            }
            text += std::format("            written to {}: --encoder-plan runs it again, and chooses nothing\n", savePlan.string());
        }
    }
    text += weights->describeReading();
    return text;
}

} // namespace worldbolt::app
