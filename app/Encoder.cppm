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
    return EncoderProgram{.program = tracing->program(),
                          .side = *side,
                          .patch = (*encoder)->patch(),
                          .width = (*encoder)->width(),
                          .blocks = (*encoder)->blocks(),
                          .heads = (*encoder)->heads(),
                          .tokens = 1 + (*encoder)->patches()};
}

/// An image whose every number is a formula, between -1 and 1: what an encoding is timed on.
[[nodiscard]] std::vector<float> patternedImage(std::size_t side) {
    std::vector<float> pixels(VisionEncoder::channels * side * side);
    for (std::size_t i = 0; i < pixels.size(); ++i) {
        pixels[i] = static_cast<float>(static_cast<double>((i * 2654435761ULL) % 2001) / 1000.0 - 1.0);
    }
    return pixels;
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
            std::atomic<bool> stop{false};
            std::mutex mutex;
            std::condition_variable ended;
            bool done = false;
            Result<void> encoded{};
            const auto began = std::chrono::steady_clock::now();
            double seconds = 0.0;
            {
                const std::jthread encoding{[&] {
                    auto tokens = (*encoder)->encode(image, asked->side, asked->side, &stop);
                    const std::lock_guard lock{mutex};
                    seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
                    if (!tokens) {
                        encoded = std::unexpected(tokens.error());
                    }
                    done = true;
                    ended.notify_all();
                }};
                std::unique_lock lock{mutex};
                if (bound) {
                    if (!ended.wait_for(lock, std::chrono::duration<double>(*bound), [&] { return done; })) {
                        stop.store(true); // it ends with its block; the thread is then joined
                    }
                }
                ended.wait(lock, [&] { return done; });
            }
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

/// What `worldbolt --encoder-info` prints: what the encoder is, what it asks of a backend, the
/// backends it was offered with the time of an encoding on each, and the plan it is given.
[[nodiscard]] std::string describeEncoder(const EncoderPrepared& prepared, std::string_view file, std::string_view digest) {
    const EncoderProgram& asked = prepared.asked;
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

/// Reads a weights file, prepares its encoder and describes it.
[[nodiscard]] Result<std::string> encoderReport(const std::filesystem::path& file, std::size_t heads, BackendKind kind, std::optional<std::size_t> adapter) {
    const auto weights = compute::readSafetensors(file);
    if (!weights) {
        return std::unexpected(weights.error());
    }
    const auto prepared = prepareEncoder(*weights, {.heads = heads}, kind, adapter);
    if (!prepared) {
        return std::unexpected(prepared.error());
    }
    return describeEncoder(*prepared, file.string(), weights->sha256);
}

} // namespace worldbolt::app
