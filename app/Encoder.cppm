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
import worldbolt.compute.inventory;
import worldbolt.compute.tensor;
import worldbolt.compute.backend;
import worldbolt.compute.machine;
import worldbolt.compute.vulkan.backend;
import worldbolt.compute.links;
import worldbolt.compute.safetensors;
import worldbolt.compute.plan;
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
    /// The bytes of the weights two backends would hold, by the number of blocks the first computes.
    std::vector<std::pair<std::uint64_t, std::uint64_t>> weightsShared{};
};

[[nodiscard]] Result<EncoderProgram> traceEncoder(const compute::WeightsFile& weights, VisionEncoderConfig config) {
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
                          .weightsShared = std::move(shared)};
}

/// An image whose every number is a formula, between -1 and 1: what an encoding is timed on.
[[nodiscard]] std::vector<float> patternedImage(std::size_t side) {
    std::vector<float> pixels(VisionEncoder::channels * side * side);
    for (std::size_t i = 0; i < pixels.size(); ++i) {
        pixels[i] = static_cast<float>(static_cast<double>((i * 2654435761ULL) % 2001) / 1000.0 - 1.0);
    }
    return pixels;
}

/// One encoding, waited for up to a bound.
struct TimedEncoding {
    double seconds{0.0};     ///< What it took; given up, what it had taken when it ended.
    Result<void> encoded{};  ///< NotReady when it was given up.
};

/// Encodes an image on a thread of its own, and gives it up when its block ends once `bound`
/// seconds have passed. Without a bound it is waited for.
[[nodiscard]] TimedEncoding encodeWithin(const VisionEncoder& encoder, std::span<const float> image, std::size_t side, std::optional<double> bound) {
    std::atomic<bool> stop{false};
    std::mutex mutex;
    std::condition_variable ended;
    bool done = false;
    TimedEncoding timed;
    const auto began = std::chrono::steady_clock::now();
    {
        const std::jthread encoding{[&] {
            auto tokens = encoder.encode(image, side, side, &stop);
            const std::lock_guard lock{mutex};
            timed.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
            if (!tokens) {
                timed.encoded = std::unexpected(tokens.error());
            }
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

/// A backend the encoder was offered, with its plan or the reason it has none, and the time of one
/// encoding when it was measured.
struct EncoderOffer {
    compute::Candidate candidate;
    bool givenUp{false}; ///< Its encoding was given up part of the way: its time is that of what it did.
    std::string device;  ///< The adapter and its driver. Empty for the processor.
};

/// An image encoder ready to compute, on the backend that was chosen for it.
struct EncoderPrepared {
    std::unique_ptr<VisionEncoder> encoder;
    std::shared_ptr<const compute::Backend> backend;
    EncoderProgram asked;
    compute::ExecutionPlan plan;
    std::vector<EncoderOffer> offers; ///< Every backend it was offered, the chosen one first.
    std::string choice;               ///< How the backend was chosen, in words.
};

/// The encoder of a weights file on the backend the options ask for; left to choose, on the
/// backend where one whole encoding of an image is measured to be the fastest.
///
/// Each backend is measured alone: its encoder is made, timed, and given back with what it
/// placed before the next is made, so that the weights are never held once for each backend,
/// which the plans, each made alone, do not count. The one chosen is made again at the end.
///
/// An encoding that has not ended after twenty times the shortest whole encoding so far is given
/// up when its block ends: until then it did the work of any encoding, so what is known of it is
/// that its whole encoding takes longer than that, and it cannot be chosen. Fails with the
/// reason when no backend holds a plan.
[[nodiscard]] Result<EncoderPrepared> prepareEncoder(const compute::WeightsFile& weights, VisionEncoderConfig config, BackendKind kind = BackendKind::Fastest,
                                                     std::optional<std::size_t> adapter = std::nullopt, std::shared_ptr<EventStream> events = nullptr) {
    using namespace compute;
    auto asked = traceEncoder(weights, config);
    if (!asked) {
        return std::unexpected(asked.error());
    }
    const auto machine = surveyMachine();
    if (!machine) {
        return std::unexpected(machine.error());
    }
    const std::vector<float> image = patternedImage(asked->side);
    using Maker = std::function<Result<std::shared_ptr<const Backend>>()>;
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
        const auto backend = one.backend();
        if (!backend) {
            refuse(backend.error());
            return;
        }
        one.offer.device = (*backend)->device();
        const auto vulkan = std::dynamic_pointer_cast<const VulkanBackend>(*backend);
        const Executor executor = executorOf(**backend, accelerator, vulkan ? std::optional{vulkan->largestTensorBytes()} : std::nullopt);
        auto plan = planOn(asked->program, executor, machine->inventory, measureLinksFor(asked->program, executor, *machine));
        if (!plan) {
            refuse(plan.error());
            return;
        }
        one.offer.candidate.plan = std::move(*plan);
        const auto encoder = VisionEncoder::create(weights, config, *backend);
        if (!encoder) {
            refuse(encoder.error());
            return;
        }
        if (measured) {
            // One whole encoding, on a thread of its own, and waited for up to twenty times the shortest so far.
            std::optional<double> bound;
            for (const Made& other : made) {
                if (other.offer.candidate.step && !other.offer.givenUp) {
                    bound = std::min(bound.value_or(std::numeric_limits<double>::infinity()), 20.0 * other.offer.candidate.step->medianSeconds);
                }
            }
            const TimedEncoding timed = encodeWithin(**encoder, image, asked->side, bound);
            const Result<void>& encoded = timed.encoded;
            const double seconds = timed.seconds;
            if (!encoded && encoded.error().code != ErrorCode::NotReady) {
                one.offer.candidate.reason = encoded.error().message;
            } else {
                one.offer.givenUp = !encoded;
                one.offer.candidate.step = LinkMeasure{.transferBytes = asked->program.placedBytesPerStep, .passes = 1, .medianSeconds = seconds, .percentile95Seconds = seconds};
                if (one.offer.givenUp) {
                    one.offer.candidate.reason = std::format("{}: not ended after twenty times the shortest so far", encoded.error().message);
                }
            }
        }
        made.push_back(std::move(one));
        // The encoder and its backend end here, with what they placed: the next is measured alone.
    };

    if (kind == BackendKind::Vulkan) {
        const auto accelerator = adapter ? adapter : machine->firstVulkanAccelerator();
        offer("Vulkan", [&] { return makeVulkanBackend(*machine, adapter, events); }, accelerator);
    } else if (kind != BackendKind::Fastest) {
        offer(kind == BackendKind::Avx2 ? "AVX2" : kind == BackendKind::Half ? "half-precision" : "reference", [&] { return makeBackend(kind, {}, events); }, std::nullopt);
    } else {
        for (std::size_t accelerator = 0; accelerator < machine->inventory.accelerators.size(); ++accelerator) {
            if (machine->vulkanAdapterOf(accelerator)) {
                offer(std::format("Vulkan on accelerator {}", accelerator), [&, accelerator] { return makeVulkanBackend(*machine, accelerator, events); }, accelerator);
            }
        }
        if (makeBackend(BackendKind::Avx2, {}, nullptr)) {
            offer("AVX2", [&] { return makeBackend(BackendKind::Avx2, {}, events); }, std::nullopt);
        }
        offer("reference", [&] { return makeBackend(BackendKind::Reference, {}, events); }, std::nullopt);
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
    auto backend = made[chosen].backend();
    if (!backend) {
        return std::unexpected(backend.error());
    }
    auto encoder = VisionEncoder::create(weights, config, *backend);
    if (!encoder) {
        return std::unexpected(encoder.error());
    }
    EncoderPrepared prepared{.encoder = std::move(*encoder),
                             .backend = std::move(*backend),
                             .asked = std::move(*asked),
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

/// What an encoder is made of and asks of a backend: what is known of it before any computes it.
[[nodiscard]] std::string describeAsked(const EncoderProgram& asked, std::string_view file, std::string_view digest) {
    std::string text = std::format("encoder     {}\n", file);
    text += std::format("weights sha256 {}\n", digest);
    text += std::format("made of     {} blocks of {} heads, tokens of {} numbers; an image of {} x {} is {} patches of {} x {}, and a token for the image\n", asked.blocks,
                        asked.heads, asked.width, asked.side, asked.side, asked.tokens - 1, asked.patch, asked.patch);
    text += "it is       an image encoder: it predicts nothing, and is no world model\n";
    // The operations of one image, counted by name, in the order they first appear.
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
    text += std::format("asks        {} operations for an image: {}\n", asked.program.operations.size(), operations);
    text += std::format("            {} of weights placed once; for an image {} placed, {} of results, the largest tensor {}, {} brought back\n",
                        compute::planBytes(asked.program.weightBytes), compute::planBytes(asked.program.placedBytesPerStep),
                        compute::planBytes(asked.program.resultBytesPerStep), compute::planBytes(asked.program.largestTensorBytes),
                        compute::planBytes(asked.program.fetchedBytesPerStep));
    return text;
}

/// What `worldbolt --encoder-info` prints: what the encoder is, what it asks of a backend, the
/// backends it was offered with the time of an encoding on each, and the plan it is given.
[[nodiscard]] std::string describeEncoder(const EncoderPrepared& prepared, std::string_view file, std::string_view digest) {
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
            said = std::format("{:.3f} s for one image", candidate.step->medianSeconds);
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
};

/// A backend as a report names it.
[[nodiscard]] std::string namedInAReport(const compute::Backend& backend) {
    return backend.device().empty() ? std::format("the {} backend, on the processor", backend.name()) : std::format("the {} backend, on {}", backend.name(), backend.device());
}

/// Computes the encoder with two backends, its first `firstBlocks` blocks on one and the others
/// on the other, and measures one encoding of an image. Each backend is made new for it. A split
/// that leaves one of the two no block is refused with its reason, not moved.
[[nodiscard]] Result<EncoderSplitMeasured> measureSplitEncoder(const compute::WeightsFile& weights, VisionEncoderConfig config, BackendKind firstKind,
                                                               BackendKind secondKind, std::size_t firstBlocks, std::optional<std::size_t> adapter = std::nullopt) {
    const auto events = std::make_shared<EventStream>();
    auto first = makeBackend(firstKind, adapter, events);
    auto second = makeBackend(secondKind, adapter, events);
    if (!first || !second) {
        return std::unexpected(!first ? first.error() : second.error());
    }
    auto split = VisionEncoder::create(weights, config, *first, VisionEncoder::Split{.from = firstBlocks, .backend = *second});
    if (!split) {
        return std::unexpected(split.error());
    }
    const auto side = sideOf(**split);
    if (!side) {
        return std::unexpected(side.error());
    }
    const std::vector<float> image = patternedImage(*side);
    EncoderSplitMeasured measured{.blocks = (*split)->blocks(), .firstBlocks = firstBlocks, .first = namedInAReport(**first), .second = namedInAReport(**second)};
    measured.tokenBytes = (*split)->tokenBytes();
    measured.published = !(*first)->computesAtOnce() || !(*second)->computesAtOnce();
    std::tie(measured.weightsOfFirst, measured.weightsOfSecond) = (*split)->weightBytes(firstBlocks);
    // One encoding that is not timed: a card compiles its kernels at the first.
    if (const auto warm = (*split)->encode(image, *side, *side); !warm) {
        return std::unexpected(warm.error());
    }
    const Totals before = events->totals();
    const auto began = std::chrono::steady_clock::now();
    const auto encoded = (*split)->encode(image, *side, *side);
    measured.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
    if (!encoded) {
        return std::unexpected(encoded.error());
    }
    const Totals during = since(events->totals(), before);
    for (const auto& [executor, did] : during.executors) {
        measured.placedBytes += did.bytesPlaced;
        measured.fetchedBytes += did.bytesFetched;
    }
    // Against the first backend alone, made new: the same image.
    split->reset();
    auto alone = makeBackend(firstKind, adapter);
    if (!alone) {
        return std::unexpected(alone.error());
    }
    auto whole = VisionEncoder::create(weights, config, *alone);
    if (!whole) {
        return std::unexpected(whole.error());
    }
    if (const auto warm = (*whole)->encode(image, *side, *side); !warm) {
        return std::unexpected(warm.error());
    }
    const auto aloneBegan = std::chrono::steady_clock::now();
    const auto expected = (*whole)->encode(image, *side, *side);
    measured.aloneSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - aloneBegan).count();
    if (!expected) {
        return std::unexpected(expected.error());
    }
    const auto wanted = *expected->tokens.floats();
    const auto computed = *encoded->tokens.floats();
    for (std::size_t i = 0; i < wanted.size() && i < computed.size(); ++i) {
        const double apart = std::abs(static_cast<double>(wanted[i]) - static_cast<double>(computed[i]));
        measured.farthest = apart > measured.farthest || std::isnan(apart) ? apart : measured.farthest;
    }
    return measured;
}

/// What a measured split says, as the lines a report prints.
[[nodiscard]] std::string describeSplit(const EncoderSplitMeasured& split) {
    std::string text = std::format("split       blocks 1 to {} on {}; blocks {} to {} on {}\n", split.firstBlocks, split.first, split.firstBlocks + 1, split.blocks, split.second);
    text += std::format("            one image: {:.3f} s, where the first backend alone takes {:.3f} s; each measured once, after an encoding that was not timed\n", split.seconds,
                        split.aloneSeconds);
    text += std::format("            between the two, at each image, the tokens are fetched from the first and placed on the second: {}\n", compute::planBytes(split.tokenBytes));
    text += split.published ? std::format("            during that image the backend on an adapter said it placed {} and brought back {}: what it was given, and what was read from it\n",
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

/// Shares an encoder out between two backends so that the first holds at most `budget` bytes in
/// its memory, and takes the way that is measured to be the fastest, a backend alone among them.
///
/// Every way whose weights leave the first within its budget is made and timed, from the most
/// blocks on the first to none; one whose weights alone are over it is not made. What a way holds
/// is what the backend published while it computed, its tensors and what it needs besides, and
/// not an estimate: a way that went over the budget is refused with that figure, having held it.
/// A timed encoding is given up once it has taken longer than the fastest so far: it cannot be
/// taken any more. Fails when no way holds.
[[nodiscard]] Result<SplitThatFits> shareOutWithin(const compute::WeightsFile& weights, VisionEncoderConfig config, BackendKind firstKind, BackendKind secondKind, std::uint64_t budget,
                                                   std::optional<std::size_t> adapter = std::nullopt) {
    const auto asked = traceEncoder(weights, config);
    if (!asked) {
        return std::unexpected(asked.error());
    }
    const std::vector<float> image = patternedImage(asked->side);
    SplitThatFits fits{.budget = budget, .blocks = asked->blocks};
    std::optional<double> best;
    for (std::size_t firstBlocks = asked->blocks + 1; firstBlocks-- > 0;) {
        SplitTried one{.firstBlocks = firstBlocks};
        const bool whole = firstBlocks == asked->blocks;
        if (firstBlocks > 0) {
            const auto [ofFirst, ofSecond] = asked->weightsShared[firstBlocks];
            one.weightsOfFirst = whole ? ofFirst + ofSecond : ofFirst;
        }
        if (one.weightsOfFirst > budget) {
            one.reason = std::format("not made: its weights alone take {}", compute::planBytes(one.weightsOfFirst));
            fits.tried.push_back(std::move(one));
            continue;
        }
        // Each backend tells a stream of its own what it holds, so that two in one memory are told apart.
        const auto ofFirst = std::make_shared<EventStream>();
        const auto ofSecond = std::make_shared<EventStream>();
        auto first = makeBackend(firstKind, adapter, ofFirst);
        auto second = makeBackend(secondKind, adapter, ofSecond);
        if (!first || !second) {
            return std::unexpected(!first ? first.error() : second.error());
        }
        fits.first = namedInAReport(**first);
        fits.second = namedInAReport(**second);
        auto encoder = firstBlocks == 0 ? VisionEncoder::create(weights, config, *second)
                       : whole          ? VisionEncoder::create(weights, config, *first)
                                        : VisionEncoder::create(weights, config, *first, VisionEncoder::Split{.from = firstBlocks, .backend = *second});
        if (!encoder) {
            one.reason = encoder.error().message;
            fits.tried.push_back(std::move(one));
            continue;
        }
        fits.tokenBytes = (*encoder)->tokenBytes();
        // One encoding that is not timed, and is let go to its end: a card compiles its kernels at the first, and what that
        // takes says nothing of the next.
        TimedEncoding timed = encodeWithin(**encoder, image, asked->side, std::nullopt);
        const auto heldByFirst = [&]() -> std::optional<std::uint64_t> {
            const Totals said = ofFirst->totals();
            const auto held = said.mostHeld.find((*first)->domain().value);
            return firstBlocks > 0 && held != said.mostHeld.end() ? std::optional{static_cast<std::uint64_t>(std::max<std::int64_t>(held->second, 0))} : std::nullopt;
        };
        one.held = heldByFirst();
        // What went over the budget already is not timed, nor what may have: a backend that does not say what it held is not known to be within it.
        const bool within = firstBlocks == 0 || (one.held && *one.held <= budget);
        if (timed.encoded && within) {
            const Totals firstBefore = ofFirst->totals();
            const Totals secondBefore = ofSecond->totals();
            timed = encodeWithin(**encoder, image, asked->side, best);
            for (const Totals& during : {since(ofFirst->totals(), firstBefore), since(ofSecond->totals(), secondBefore)}) {
                for (const auto& [executor, did] : during.executors) {
                    one.placedBytes += did.bytesPlaced;
                    one.fetchedBytes += did.bytesFetched;
                }
            }
            one.held = heldByFirst();
        }
        if (timed.encoded && firstBlocks > 0 && !one.held) {
            one.reason = "refused: the first backend does not say what it holds";
        } else if (one.held && *one.held > budget) {
            one.reason = std::format("over the budget: it held {} while it computed", compute::planBytes(*one.held));
        } else if (!timed.encoded && timed.encoded.error().code == ErrorCode::NotReady) {
            one.reason = std::format("given up after {:.3f} s, longer than the fastest so far", timed.seconds);
        } else if (!timed.encoded) {
            one.reason = timed.encoded.error().message;
        } else {
            one.seconds = timed.seconds;
            if (!best || timed.seconds < *best) {
                best = timed.seconds;
                fits.taken = fits.tried.size();
            }
        }
        fits.tried.push_back(std::move(one));
    }
    if (!best) {
        return fail(ErrorCode::Unsupported, std::format("no way to share this encoder out leaves the first backend within {}: {}", compute::planBytes(budget), fits.tried.back().reason));
    }
    return fits;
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

/// Reads a weights file, prepares its encoder and describes it. With `split`, the encoder is also
/// computed by two backends, that of `kind` for its first blocks and the one named for the rest;
/// with `within`, it is shared out between the two so that the first holds at most that many bytes.
[[nodiscard]] Result<std::string> encoderReport(const std::filesystem::path& file, std::size_t heads, BackendKind kind, std::optional<std::size_t> adapter,
                                                std::optional<std::pair<std::size_t, BackendKind>> split = std::nullopt,
                                                std::optional<std::pair<std::uint64_t, BackendKind>> within = std::nullopt) {
    const auto weights = compute::readSafetensors(file);
    if (!weights) {
        return std::unexpected(weights.error());
    }
    // What the file states of its use, before anything is computed with it.
    const auto terms = termsOf(weights->metadata);
    if (!terms) {
        return std::unexpected(terms.error());
    }
    std::string text;
    if (within) {
        // Under a budget the whole encoder is computed by the first backend only if the search finds that it fits.
        const auto asked = traceEncoder(*weights, {.heads = heads});
        if (!asked) {
            return std::unexpected(asked.error());
        }
        text = describeAsked(*asked, file.string(), weights->sha256);
    } else {
        const auto prepared = prepareEncoder(*weights, {.heads = heads}, kind, adapter);
        if (!prepared) {
            return std::unexpected(prepared.error());
        }
        text = describeEncoder(*prepared, file.string(), weights->sha256);
    } // what it placed is given back before the split places its own
    text += describeTerms(*terms) + "\n";
    if (split) {
        const auto measured = measureSplitEncoder(*weights, {.heads = heads}, kind, split->second, split->first, adapter);
        if (!measured) {
            return fail(measured.error().code, std::format("the split that was asked for does not hold: {}", measured.error().message));
        }
        text += describeSplit(*measured);
    }
    if (within) {
        const auto fits = shareOutWithin(*weights, {.heads = heads}, kind, within->second, within->first, adapter);
        if (!fits) {
            return std::unexpected(fits.error());
        }
        text += describeFit(*fits);
    }
    return text;
}

} // namespace worldbolt::app
