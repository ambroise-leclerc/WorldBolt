// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/app
// Role: scenarios for the plan of an image encoder: what it asks of a backend, counted here from
//       its sizes; the plan it is given; and the choice of a backend on the measure of an encoding.

import std;
import speclab;
import worldbolt.core;
import worldbolt.terms;
import worldbolt.models.vision;
import worldbolt.models.video;
import worldbolt.compute.tensor;
import worldbolt.compute.backend;
import worldbolt.compute.lanes;
import worldbolt.compute.safetensors;
import worldbolt.compute.plan;
import worldbolt.compute.splitplan;
import worldbolt.app.options;
import worldbolt.app.encoder;
import worldbolt.app.encoderphase;
import worldbolt.sources.simulated;

#include "../TempFile.hpp"
#include "../models/SmallEncoder.hpp"
#include "../models/SmallVideoEncoder.hpp"

namespace {

using namespace worldbolt;
using namespace worldbolt::app;
using speclab::core::Assertions;
using worldbolt::test::asFile;
using worldbolt::test::Sizes;
using worldbolt::test::smallEncoder;
using worldbolt::test::smallEncoderOfPlacesApart;
using worldbolt::test::underBeitNames;
using worldbolt::test::TempFile;
using worldbolt::test::Tensors;

const speclab::Register saysTheLicenceItWasFetchedUnder{"Fetched weights that state no terms are used under the licence their repository stated", "app,integration", [] {
    return speclab::Test("APP-ENCODER-010")
        .Then("read whole or by parts, the report quotes the licence of the record beside the file, says who stated it and when, and that its limits are to be read; terms the file states itself come first; a record of other bytes, or that is no record, is refused; without one, nothing is said to be known", [] {
            const TempFile weights{"fetched.safetensors"};
            const std::filesystem::path record = weights.path().string() + ".PROVENANCE.json";
            const auto write = [](const std::filesystem::path& path, std::span<const char> bytes) {
                std::ofstream{path, std::ios::binary}.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
            };
            const auto store = [&](const std::map<std::string, std::string, std::less<>>& metadata) {
                const auto bytes = compute::encodeSafetensors(smallEncoder(Sizes{}), metadata);
                Assertions::require(bytes.has_value(), "the weights must be written");
                write(weights.path(), std::span{reinterpret_cast<const char*>(bytes->data()), bytes->size()});
                return compute::readSafetensors(weights.path())->sha256;
            };
            const auto recorded = [&](std::string_view sha256) {
                write(record, std::format("{{\n  \"source\": \"huggingface\",\n  \"repository\": \"someone/encoder\",\n  \"bytes\": 12,\n  \"sha256\": \"{}\",\n"
                                          "  \"licence_stated_by_the_repository\": \"cc-by-nc-4.0\",\n  \"gated\": false,\n  \"fetched_on\": \"2026-12-26\"\n}}\n", sha256));
            };
            const auto said = [&](std::optional<LaneKind> byParts = std::nullopt) {
                const auto read = EncoderWeights::read(weights.path(), byParts);
                Assertions::require(read.has_value(), "the weights must be read: {}", read ? "" : read.error().message);
                const auto text = read->describeTheirTerms();
                Assertions::require(text.has_value(), "and say their terms");
                return *text;
            };
            const std::string digest = store({});
            Assertions::assertTrue(said().contains("not stated"), "no record: nothing is known");
            recorded(digest);
            for (const auto& lane : {std::optional<LaneKind>{}, std::optional{LaneKind::Mapping}}) {
                const std::string text = said(lane);
                Assertions::require(text.contains("cc-by-nc-4.0, as the repository someone/encoder stated it") && text.contains("2026-12-26") && text.contains("read the licence"), "it is quoted: {}", text);
            }
            const auto terms = EncoderWeights::read(weights.path(), std::nullopt)->terms();
            Assertions::assertTrue(terms.has_value() && *terms && (*terms)->restricted() && statementOf(*terms).contains("cc-by-nc-4.0"), "and a window states it beside the data");
            recorded(store({{"licence", "MIT"}, {"licence_limits", "none"}}));
            Assertions::assertTrue(said().contains("MIT, as the weights file states it") && !said().contains("cc-by-nc"), "what the file states comes first");
            recorded(digest); // of the bytes before
            const auto other = EncoderWeights::read(weights.path(), std::nullopt);
            Assertions::assertTrue(!other.has_value() && other.error().code == ErrorCode::Format && other.error().message.contains("another file"), "a record of other bytes is refused");
            write(record, std::string_view{"licence: free"});
            Assertions::assertTrue(!EncoderWeights::read(weights.path(), std::nullopt).has_value(), "and what is no record");
            std::filesystem::remove(record);
        })
        .Execute();
}};

const speclab::Register asksAnImageEncoderThePhase{"The tokens of an image encoder are asked for the phase of the cavity's cycle", "app,integration", [] {
    return speclab::Test("APP-ENCODER-011")
        .Then("two images tell the phase from their pixels and from the tokens of a small encoder of either kind, one tells it worse; it is the same twice; an encoder whose image is no square, and clips that serve both to fit and to try, are refused", [] {
            const Sizes sizes{.width = 12, .heads = 3, .patch = 4, .across = 4, .down = 4, .hidden = 20, .blocks = 2};
            SimulatedUltrasoundConfig config;
            config.geometry = {32, 32};
            const EncoderPhaseConditions conditions{.fitClips = 24, .testClips = 8, .ridge = 1e-3};
            const auto backend = std::make_shared<const compute::ReferenceBackend>();
            for (const Tensors& tensors : {smallEncoder(sizes), underBeitNames(smallEncoderOfPlacesApart(sizes))}) {
                const compute::WeightsFile weights = asFile(tensors);
                const auto ask = [&](const EncoderPhaseConditions& of) { return measureEncoderPhase(weights, {.heads = 3}, config, of, backend); };
                const auto measured = ask(conditions);
                Assertions::require(measured.has_value(), "the tokens must be asked: {}", measured ? "" : measured.error().message);
                std::println("a small image encoder of made-up weights: one image {:.1f} degrees, its pixels {:.1f}; two {:.1f}, the whole {:.1f}, pixels {:.1f}", measured->patches.degrees,
                             measured->pixels.degrees, measured->patchesOfTwo.degrees, measured->imagesOfTwo.degrees, measured->pixelsOfTwo.degrees);
                Assertions::assertTrue(measured->side == 16 && measured->fitted == 24 * 4 && measured->tested == 8 * 4 && measured->patches.features == 12 && measured->pixels.features == 16 &&
                                           measured->patchesOfTwo.features == 24 && measured->imagesOfTwo.features == 24 && measured->pixelsOfTwo.features == 32,
                                       "a row for each pair, of the numbers of one token or patch, or of two");
                Assertions::assertTrue(measured->pixelsOfTwo.degrees < 45.0 && measured->patchesOfTwo.degrees < 45.0, "two images say how large the cavity is and whether it grows");
                Assertions::assertTrue(measured->patchesOfTwo.degrees < measured->patches.degrees && measured->pixelsOfTwo.degrees < measured->pixels.degrees, "one says less");
                const auto again = ask(conditions);
                Assertions::assertTrue(again.has_value() && again->patchesOfTwo.degrees == measured->patchesOfTwo.degrees && again->imagesOfTwo.degrees == measured->imagesOfTwo.degrees, "nothing in it is left to chance");
                const std::string text = describeEncoderPhase(*measured, conditions, 30.0);
                Assertions::assertTrue(text.contains("fitted on 24 clips and tried on 8 others, of other tissue: 96 pairs and 32") && text.contains("0.13 s from one to the next") &&
                                           text.contains("a line that tells nothing is 90 degrees away"),
                                       std::format("what was fitted, tried and told is said: {}", text));
                for (const EncoderPhaseConditions& wrong : {EncoderPhaseConditions{.fitClips = 1}, EncoderPhaseConditions{.testClips = 0}, EncoderPhaseConditions{.fitClips = 10, .fitSeed = 1, .testSeed = 10}}) {
                    Assertions::assertTrue(!ask(wrong).has_value(), "too few clips, or clips that serve both to fit and to try");
                }
            }
            const auto oblong = measureEncoderPhase(asFile(smallEncoder(Sizes{})), {.heads = 2}, config, conditions, backend);
            Assertions::assertTrue(!oblong.has_value() && oblong.error().code == ErrorCode::Unsupported, "an encoder of 2 x 3 patches is not asked");
        })
        .Execute();
}};

const speclab::Register asksWhatItsSizesSay{"An image encoder asks of a backend what its sizes say", "app,integration", [] {
    return speclab::Test("APP-ENCODER-001")
        .Then("for a small encoder the program has the operations of its blocks, counted from their number, and the bytes of its weights, of an image and of its tokens, counted from its sizes; an encoder whose positions are not a square image has no image to plan for", [] {
            const Sizes sizes{.width = 12, .heads = 3, .patch = 2, .across = 3, .down = 3, .hidden = 20, .blocks = 3};
            const Tensors tensors = smallEncoder(sizes);
            const compute::WeightsFile weights = asFile(tensors);
            const auto asked = traceEncoder(weights, {.heads = sizes.heads});
            Assertions::require(asked.has_value(), "the encoder must be traced: {}", asked ? "" : asked.error().message);
            Assertions::assertTrue(asked->side == 6 && asked->patch == 2 && asked->width == 12 && asked->blocks == 3 && asked->heads == 3 && asked->tokens == 10,
                                   "an image of 6 x 6 is 9 patches of 2 x 2, and a token for the image");
            const auto count = [&](std::string_view name) {
                return std::ranges::count_if(asked->program.operations, [&](const compute::OperationRecord& operation) { return operation.name == name; });
            };
            // A block: two normalisations, the three layers of an attention and the one after it, the attention, the two layers of
            // the perceptron and its activation, and two sums. Before the blocks, a layer and a sum; after them, a normalisation.
            Assertions::assertEqual(3 * 6 + 1, count("linear"));
            Assertions::assertEqual(3 * 2 + 1, count("normalise_rows"));
            Assertions::assertEqual(3, count("attention of 3 heads"));
            Assertions::assertEqual(3, count("gelu"));
            Assertions::assertEqual(3 * 2 + 1, count("add"));
            Assertions::assertEqual(std::size_t{3 * 12 + 3}, asked->program.operations.size());
            // The attention of a block is given 10 rows of 12 numbers, three times, and gives as many.
            const auto attention = std::ranges::find_if(asked->program.operations, [](const compute::OperationRecord& operation) { return operation.name.starts_with("attention"); });
            Assertions::assertTrue(attention->operands == std::vector<std::vector<std::size_t>>{{10, 12}, {10, 12}, {10, 12}} && attention->result == std::vector<std::size_t>{10, 12},
                                   "an attention is recorded with the shapes of its queries, keys and values");
            // The weights placed: every tensor of the file but the scales, which are folded into the layers before them, and
            // the token of the image, which is in the positions; the positions once.
            std::uint64_t numbers = 0;
            for (const auto& [name, tensor] : tensors) {
                numbers += name.contains("layer_scale") || name == "embeddings.cls_token" ? 0 : tensor.elementCount();
            }
            Assertions::assertEqual(numbers * 4, asked->program.weightBytes);
            // An image: 10 rows of 3 channels of 2 x 2 numbers placed; its 10 tokens of 12 numbers brought back.
            Assertions::assertEqual(std::uint64_t{10 * 12 * 4}, asked->program.placedBytesPerStep);
            Assertions::assertEqual(std::uint64_t{10 * 12 * 4}, asked->program.fetchedBytesPerStep);
            // The largest tensor is the first layer of the perceptron of a block, or what it gives: 20 x 12 weights, 10 x 20 hidden.
            Assertions::assertEqual(std::uint64_t{20 * 12 * 4}, asked->program.largestTensorBytes);

            // Positions for 2 x 3 patches: not a square image.
            const auto oblong = traceEncoder(asFile(smallEncoder({.width = 8, .heads = 2, .patch = 2, .across = 2, .down = 3, .hidden = 16, .blocks = 1})), {.heads = 2});
            Assertions::require(!oblong.has_value() && oblong.error().code == ErrorCode::Unsupported && oblong.error().message.contains("not a square image"),
                                "positions that are not those of a square image are refused with the reason");
            Assertions::assertTrue(!traceEncoder(weights, {.heads = 5}).has_value(), "heads that do not divide a token are refused");
        })
        .Execute();
}};

const speclab::Register plannedAndChosen{"An image encoder is given a plan, and its backend is chosen on the measure of an encoding", "app,integration", [] {
    return speclab::Test("APP-ENCODER-002")
        .Then("on the backend that is asked for, the plan is that backend's and nothing is measured; left to choose, every backend offered is measured or says why not, the one taken has the shortest encoding, and its encoder gives the tokens of the reference", [] {
            const Sizes sizes{.width = 48, .heads = 3, .patch = 4, .across = 6, .down = 6, .hidden = 96, .blocks = 2};
            const compute::WeightsFile weights = asFile(smallEncoder(sizes));
            const VisionEncoderConfig config{.heads = sizes.heads};
            const auto asked = prepareEncoder(weights, config, BackendKind::Reference);
            Assertions::require(asked.has_value(), "the encoder must be prepared on the reference: {}", asked ? "" : asked.error().message);
            Assertions::assertTrue(asked->backend->name() == "reference" && asked->choice == "by the command line" && asked->offers.size() == 1 &&
                                       !asked->offers[0].candidate.step.has_value() && asked->plan.executor.name == "reference",
                                   "asked for, a backend is taken without a measure, and the plan is its own");
            const std::string text = describeEncoder(*asked, "small.safetensors", weights.sha256);
            Assertions::assertTrue(text.contains("made of     2 blocks of 3 heads, tokens of 48 numbers; an image of 24 x 24 is 36 patches of 4 x 4") &&
                                       text.contains("it is       an image encoder: it predicts nothing, and is no world model") &&
                                       text.contains("asks        27 operations for an image: 13 linear, 5 add, 5 normalise_rows, 2 attention of 3 heads, 2 gelu") &&
                                       text.contains("chosen      by the command line") && text.contains("reference: not measured: it was asked for") &&
                                       text.contains(std::format("weights sha256 {}", weights.sha256)) && text.contains("\nplan        "),
                                   std::format("what the encoder is, what it asks and how it was chosen are said: {}", text));

            const auto chosen = prepareEncoder(weights, config);
            Assertions::require(chosen.has_value(), "left to choose, the encoder must be prepared: {}", chosen ? "" : chosen.error().message);
            Assertions::assertTrue(chosen->choice == "by measuring one encoding" && chosen->offers.size() >= 1, "the choice is made by measuring");
            const compute::Candidate& taken = chosen->offers.front().candidate;
            Assertions::require(taken.plan.has_value() && taken.step.has_value() && !chosen->offers.front().givenUp, "the one taken has a plan and the time of a whole encoding");
            bool reference = false;
            for (const EncoderOffer& offer : chosen->offers) {
                const compute::Candidate& candidate = offer.candidate;
                reference = reference || candidate.label == "reference";
                Assertions::assertTrue(candidate.step.has_value() || !candidate.reason.empty(), std::format("{} is measured, or says why not", candidate.label));
                if (candidate.step && !offer.givenUp) {
                    Assertions::assertTrue(candidate.step->medianSeconds >= taken.step->medianSeconds, std::format("{} is no faster than the one taken", candidate.label));
                }
                if (offer.givenUp) {
                    Assertions::assertTrue(candidate.reason.contains("given up after") && candidate.reason.contains("not ended after twenty times the shortest so far"),
                                           "one that was given up says so");
                }
            }
            Assertions::assertTrue(reference, "the reference is always offered");
            Assertions::assertTrue(chosen->encoder != nullptr && chosen->backend != nullptr && &chosen->encoder->backend() == chosen->backend.get(),
                                   "the one taken was made again, alone, on its backend");
            Assertions::assertTrue(chosen->plan.executor.name == chosen->backend->name(), "the plan is that of the backend taken");
            const std::string measuredText = describeEncoder(*chosen, "small.safetensors", weights.sha256);
            Assertions::assertTrue(measuredText.contains("chosen      by measuring one encoding") && measuredText.contains("  taken     ") && measuredText.contains(" s for one image"),
                                   "what was measured on each backend is said");
            // The encoder that was taken computes what the reference computes.
            const std::vector<float> image = patternedImage(24);
            const auto wanted = asked->encoder->encode(image, 24, 24);
            const auto computed = chosen->encoder->encode(image, 24, 24);
            Assertions::require(wanted.has_value() && computed.has_value(), "both must encode");
            double largest = 0.0;
            for (std::size_t i = 0; i < wanted->tokens.floats()->size(); ++i) {
                const double apart = std::abs(static_cast<double>((*wanted->tokens.floats())[i]) - static_cast<double>((*computed->tokens.floats())[i]));
                Assertions::require(std::isfinite(apart), "a token is a number");
                largest = std::max(largest, apart);
            }
            Assertions::assertTrue(largest <= 5e-5, std::format("the encoder taken gives the tokens of the reference: {}", largest));
            Assertions::assertTrue(std::ranges::all_of(image, [](float pixel) { return pixel >= -1.0F && pixel <= 1.0F; }) && image[1] != image[0], "the image it is timed on is a pattern");
        })
        .Execute();
}};

const speclab::Register measuresASplit{"An image encoder is computed by two backends that are named, and what crosses is said", "app,integration", [] {
    return speclab::Test("APP-ENCODER-003")
        .Then("split between two backends of the processor, an encoder gives the tokens of the first alone, its weights are shared out between the two as its blocks are, and what its tokens weigh is said; nothing is said to move where nothing does; a split that leaves a backend no block does not hold, and is refused with its reason", [] {
            const Sizes sizes{.width = 12, .heads = 3, .patch = 2, .across = 3, .down = 3, .hidden = 20, .blocks = 3};
            const Tensors tensors = smallEncoder(sizes);
            const compute::WeightsFile weights = asFile(tensors);
            // What is placed, by hand: 12 numbers for each of the 12 of a patch and a bias, 10 places, three blocks and the last normalisation.
            constexpr std::uint64_t block = 2 * 24 + 4 * (144 + 12) + (240 + 20) + (240 + 12);
            constexpr std::uint64_t all = (12 * 12 + 12 + 10 * 12 + 3 * block + 24) * 4;
            const auto split = measureSplitEncoder(weights, {.heads = sizes.heads}, BackendKind::Reference, BackendKind::Reference, 2);
            Assertions::require(split.has_value(), "the split must hold: {}", split ? "" : split.error().message);
            // 10 tokens of 12 numbers of 4 bytes cross from the first to the second.
            Assertions::assertTrue(split->blocks == 3 && split->firstBlocks == 2 && split->tokenBytes == 10 * 12 * 4 && !split->published && split->placedBytes == 0 &&
                                       split->fetchedBytes == 0 && split->seconds > 0.0 && split->aloneSeconds > 0.0,
                                   "two blocks then one, tokens of 480 bytes, and nothing published by backends that move nothing");
            Assertions::assertTrue(split->farthest == 0.0, "two reference backends give the tokens of one");
            Assertions::assertTrue(split->weightsOfFirst + split->weightsOfSecond == all && split->weightsOfSecond == (block + 24) * 4,
                                   "the weights are shared out as the blocks are: everything that is placed with one of the two, the third block and the last normalisation with the second");
            const std::string said = describeSplit(*split);
            Assertions::assertTrue(said.starts_with("split       blocks 1 to 2 on the reference backend, on the processor; blocks 3 to 3 on the reference backend, on the processor\n") &&
                                       said.contains("the tokens are fetched from the first and placed on the second: 480 B") &&
                                       said.contains("both compute in host memory the program reads: nothing moves") && said.contains("its tokens are within 0.0e+00") &&
                                       said.contains("it is not a plan"),
                                   said);
            // One block then two: more of the weights are with the second.
            const auto early = measureSplitEncoder(weights, {.heads = sizes.heads}, BackendKind::Reference, BackendKind::Reference, 1);
            Assertions::require(early.has_value() && early->weightsOfSecond > split->weightsOfSecond && early->weightsOfFirst + early->weightsOfSecond == all,
                                "split one block earlier, the second holds one block more");
            // A split that leaves one of the two no block does not hold.
            for (const std::size_t first : {std::size_t{3}, std::size_t{7}}) {
                const auto refused = measureSplitEncoder(weights, {.heads = sizes.heads}, BackendKind::Reference, BackendKind::Reference, first);
                Assertions::require(!refused.has_value() && refused.error().code == ErrorCode::InvalidArgument && refused.error().message.contains("would compute none"),
                                    "a split after block {} of 3 is refused", first);
            }
            // With the AVX2 backend where the machine has it: within the tolerance of that backend.
            if (const auto mixed = measureSplitEncoder(weights, {.heads = sizes.heads}, BackendKind::Reference, BackendKind::Avx2, 1); mixed) {
                Assertions::assertTrue(mixed->farthest <= 1e-5 && mixed->second.contains("AVX2"), std::format("the reference then AVX2: {:.2e} from the reference alone", mixed->farthest));
            }
        })
        .Execute();
}};

const speclab::Register sharedOutWithinABudget{"An encoder is shared out so that one backend stays within a budget, the way that is measured to be the fastest", "app,integration", [] {
    return speclab::Test("APP-ENCODER-004")
        .Then("a way whose weights alone are over the budget is not made; every other is made, says what the first backend held, and is timed or given up; the one taken is the shortest that was timed and stays within the budget; with room for all, a backend alone can be taken; with room for no block, the second backend computes everything", [] {
            const Sizes sizes{.width = 12, .heads = 3, .patch = 2, .across = 3, .down = 3, .hidden = 20, .blocks = 3};
            const Tensors tensors = smallEncoder(sizes);
            compute::WeightsFile weights = asFile(tensors);
            // A tensor the encoder does not read, larger than all of those it does: it is in no share.
            weights.tensors.insert_or_assign("head.unread", *compute::Tensor::fromFloats({100, 100}, std::vector<float>(10'000, 1.0F)));
            const VisionEncoderConfig config{.heads = sizes.heads};
            const auto traced = traceEncoder(weights, config);
            Assertions::require(traced.has_value() && traced->weightsShared.size() == 4, "a share for each number of blocks");
            const auto one = traced->weightsShared[1];
            const auto two = traced->weightsShared[2];
            // By hand: 12 numbers for each of the 12 of a patch and a bias, 10 places; in a block two normalisations, four layers of 12 by 12 and two of 12 by 20.
            constexpr std::uint64_t before = 12 * 12 + 12 + 10 * 12;
            constexpr std::uint64_t block = 2 * 24 + 4 * (144 + 12) + (240 + 20) + (240 + 12);
            constexpr std::uint64_t all = (before + 3 * block + 24) * 4;
            Assertions::require(one.first == (before + block) * 4 && two.first == (before + 2 * block) * 4 && one.first + one.second == all && two.first + two.second == all,
                                   "the weights that are placed are shared out as the blocks are: {} and {} of {}", one.first, two.first, all);
            const auto shared = [&](std::uint64_t budget) {
                auto fits = shareOutWithin(weights, config, BackendKind::Reference, BackendKind::Half, budget);
                Assertions::require(fits.has_value(), "the encoder must be shared out: {}", fits ? "" : fits.error().message);
                Assertions::require(fits->tried.size() == 4 && fits->budget == budget && fits->blocks == 3 && fits->tokenBytes == 10 * 12 * 4, "from three blocks on the first to none");
                for (std::size_t i = 0; i < 4; ++i) {
                    const SplitTried& way = fits->tried[i];
                    Assertions::assertTrue(way.firstBlocks == 3 - i && way.seconds.has_value() == way.reason.empty(), "a way was timed whole, or says why not");
                    Assertions::assertTrue(!way.seconds || *way.seconds >= *fits->tried[fits->taken].seconds, "none that was timed is shorter than the one taken");
                    Assertions::assertTrue(!way.seconds || way.firstBlocks == 0 || (way.held && *way.held <= budget), "and none that was over the budget, or that does not say what it held, has a time");
                }
                return *std::move(fits);
            };
            // Room for everything: each way is made, and says what the first backend held, more than its weights.
            const SplitThatFits roomy = shared(1ULL << 30);
            for (const SplitTried& way : roomy.tried) {
                Assertions::assertTrue(!way.reason.starts_with("not made") && (way.firstBlocks == 0) == !way.held.has_value(), "every way is made, and the first backend says what it held when it was given something");
                Assertions::assertTrue(!way.held || *way.held > way.weightsOfFirst / 2, "which its weights are the most of");
            }
            Assertions::assertTrue(roomy.tried[0].weightsOfFirst == all && roomy.tried[1].weightsOfFirst == two.first && roomy.tried[2].weightsOfFirst == one.first && roomy.tried[3].weightsOfFirst == 0,
                                   "the weights of the first backend are those of its blocks");
            // Room for the weights of two blocks and not of three: the third way is made on what two hold. Whether it stays within is what it says it held.
            const SplitThatFits tight = shared(all - 1);
            Assertions::assertTrue(tight.tried[0].reason == std::format("not made: its weights alone take {}", compute::planBytes(all)) && !tight.tried[0].held && tight.taken != 0, tight.tried[0].reason);
            // Just the weights of one block and what comes before: it computes besides, and goes over.
            const std::uint64_t held = *roomy.tried[2].held;
            Assertions::require(held > one.first / 2, "one block on the first backend held {} bytes", held);
            if (held - 1 >= one.first) {
                const SplitThatFits over = shared(held - 1);
                Assertions::assertTrue(over.tried[2].reason.starts_with("over the budget: it held ") && !over.tried[2].seconds && over.taken == 3, over.tried[2].reason);
            }
            // Room for nothing: the second backend computes every block.
            const SplitThatFits none = shared(1);
            const std::string said = describeFit(none);
            Assertions::assertTrue(none.taken == 3 && none.tried[3].seconds && said.contains("may hold 1 B at most in its memory: every block on the second is taken") &&
                                       said.contains("  taken     every block on the second: ") && said.contains("every block on the first: not made: its weights alone take ") &&
                                       said.contains("blocks 1 to 2 on the first, 3 to 3 on the second: not made") && !said.contains("the tokens cross"),
                                   said);
            // The report of a file says what the encoder asks for, then what was found: under a budget no backend was given the whole before.
            const TempFile file{"small-encoder.safetensors"};
            {
                const auto bytes = compute::encodeSafetensors(tensors, {});
                Assertions::require(bytes.has_value(), "the weights must be written");
                std::ofstream{file.path(), std::ios::binary}.write(reinterpret_cast<const char*>(bytes->data()), static_cast<std::streamsize>(bytes->size()));
            }
            const auto report = encoderReport(file.path(), sizes.heads, BackendKind::Reference, std::nullopt, std::nullopt, std::pair{std::uint64_t{1}, BackendKind::Half});
            Assertions::require(report.has_value(), "the report must be made: {}", report ? "" : report.error().message);
            Assertions::assertTrue(report->contains("made of     3 blocks of 3 heads") && report->contains("operations for an image") && !report->contains("chosen      ") &&
                                       report->contains(": blocks 1 to 3 on the half-precision backend, on the processor\n") && report->contains("nothing moves: every block is computed in host memory") &&
                                       report->contains("every block on the first: not made: its weights alone take "),
                                   *report);
            const auto wholeReport = encoderReport(file.path(), sizes.heads, BackendKind::Reference, std::nullopt);
            Assertions::assertTrue(wholeReport.has_value() && wholeReport->contains("chosen      ") && wholeReport->contains("plan        "), "without a budget it is computed, and has its plan");
            Assertions::assertTrue(wholeReport->contains(" of the weights as they were read from the file, kept\n"), "which counts the weights that were read");
            // Read by parts: the plan counts what the parts took at most, which is what the report says they took.
            auto lane = compute::MappedLane::open(file.path());
            Assertions::require(lane.has_value(), "the file must be mapped");
            const auto byParts = compute::WeightsByParts::open(std::move(*lane));
            Assertions::require(byParts.has_value(), "its parts must be readable");
            const auto prepared = prepareEncoder(*byParts, config, BackendKind::Reference);
            Assertions::require(prepared.has_value(), "the encoder must be prepared");
            Assertions::assertTrue(prepared->asked.reading.byParts && prepared->asked.reading.bytes > 0, "the parts take something");
            Assertions::assertEqual(byParts->mostHeldBytes(), prepared->asked.reading.bytes); // assembled again for good, it took no more
            const auto counted = std::ranges::find_if(prepared->plan.holdings, [](const compute::Holding& holding) { return holding.what.starts_with("of parts of the weights"); });
            Assertions::assertTrue(counted != prepared->plan.holdings.end() && counted->bytes == byParts->mostHeldBytes(), "and the plan has it");
            Assertions::assertTrue(!shareOutWithin(weights, {.heads = 5}, BackendKind::Reference, BackendKind::Half, 1).has_value(), "an encoder that cannot be assembled is refused");
        })
        .Execute();
}};

const speclab::Register planIsKeptAndRun{"The plan of an encoder shared out is written to a file, and run again without choosing", "app,integration", [] {
    return speclab::Test("APP-ENCODER-005")
        .Then("the way that is taken has a plan with its blocks, its weights and what moves; written and read back it is the same, computes the encoder as it says, and is refused with its reason for other weights, heads, blocks or devices, a budget it passes and transfers it does not make; the report writes it, runs it, and writes over nothing", [] {
            const Sizes sizes{.width = 12, .heads = 3, .patch = 2, .across = 3, .down = 3, .hidden = 20, .blocks = 3};
            const Tensors tensors = smallEncoder(sizes);
            const auto write = [](const std::filesystem::path& path, const Tensors& what) {
                const auto bytes = compute::encodeSafetensors(what, {});
                Assertions::require(bytes.has_value(), "the weights must be written");
                std::ofstream{path, std::ios::binary}.write(reinterpret_cast<const char*>(bytes->data()), static_cast<std::streamsize>(bytes->size()));
            };
            const TempFile file{"small-encoder.safetensors"};
            write(file.path(), tensors);
            const auto weights = compute::readSafetensors(file.path());
            Assertions::require(weights.has_value(), "the weights must be read");
            const VisionEncoderConfig config{.heads = sizes.heads};
            const auto fits = shareOutWithin(*weights, config, BackendKind::Reference, BackendKind::Half, 1ULL << 30);
            Assertions::require(fits.has_value(), "the encoder must be shared out: {}", fits ? "" : fits.error().message);
            for (const SplitTried& way : fits->tried) {
                Assertions::require(way.plan.has_value(), "every way that is made has a plan");
                Assertions::assertTrue(way.plan->segments.size() == (way.firstBlocks == 0 || way.firstBlocks == 3 ? 1U : 2U) && way.plan->segments.back().lastBlock == 3 && way.plan->transfers.empty() &&
                                           way.plan->budget.has_value() == (way.firstBlocks > 0),
                                       "its segments hold every block once, and the budget is said of the backend that has one");
            }
            // Two blocks on the reference, one at half precision: the plan is data, and says nothing of the time.
            const compute::SplitPlan plan = *fits->tried[1].plan;
            Assertions::assertTrue(plan.segments[0].backend == "reference" && plan.segments[0].lastBlock == 2 && plan.segments[1].backend == "half-precision" && plan.segments[1].firstBlock == 3 &&
                                       plan.segments[0].weightBytes == fits->tried[1].weightsOfFirst && plan.weights == weights->sha256,
                                   compute::describe(plan));
            const auto twice = shareOutWithin(*weights, config, BackendKind::Reference, BackendKind::Half, 1ULL << 30);
            Assertions::assertTrue(twice.has_value() && twice->tried[1].plan == plan && compute::identityOf(*twice->tried[1].plan) == compute::identityOf(plan), "made again, it is the same plan");
            const TempFile kept{"kept.wbplan"};
            Assertions::require(compute::writePlan(kept.path(), plan).has_value(), "the plan must be written");
            const auto read = compute::readPlan(kept.path());
            Assertions::require(read.has_value() && *read == plan, "it is read back as it was: {}", read ? "" : read.error().message);
            const auto over = compute::writePlan(kept.path(), plan);
            Assertions::assertTrue(!over.has_value() && over.error().message.contains("is not written over"), "a plan is a record");
            const auto ran = runPlan(*weights, *read);
            Assertions::require(ran.has_value() && ran->seconds && ran->firstBlocks == 2 && ran->held && *ran->held <= 1ULL << 30, "the plan must run: {}", ran ? ran->reason : ran.error().message);

            // What it was not made for is refused, and nothing is adjusted.
            const auto refusal = [&](const compute::WeightsFile& with, const auto& change) {
                compute::SplitPlan other = plan;
                change(other);
                const auto refused = runPlan(with, other);
                Assertions::require(!refused.has_value() && refused.error().code == ErrorCode::Unsupported && refused.error().message.starts_with("the plan "), "it must be refused");
                return refused.error().message;
            };
            Assertions::assertTrue(refusal(*weights, [](auto& p) { p.weights = std::string(64, 'a'); }).contains("it was made for the weights aaaaaaaaaaaa, and these are "), "other weights");
            Assertions::assertTrue(refusal(*weights, [](auto& p) { p.heads = 2; }).contains("another program"), "other heads are another program");
            Assertions::assertTrue(refusal(*weights, [](auto& p) { p.blocks = 4; }).contains("it says who computes 4 blocks, and the encoder has 3"), "other blocks");
            Assertions::assertTrue(refusal(*weights, [](auto& p) { p.segments[0].backend = "abacus"; }).contains("no abacus backend"), "a backend this version does not have");
            Assertions::assertTrue(refusal(*weights, [](auto& p) { p.segments[0].device = "a card"; }).contains("this machine shows the reference backend"), "another device");
            Assertions::assertTrue(refusal(*weights, [](auto& p) { p.budget = p.segments[0].weightBytes; }).contains("over the budget: it held "), "a budget that is passed once it computes");
            Assertions::assertTrue(refusal(*weights, [](auto& p) { p.budget = 1; }).contains("its weights alone take "), "a budget its weights pass");
            Assertions::assertTrue(refusal(*weights, [](auto& p) { p.transfers.push_back({.from = "host", .to = "accelerator 0", .bytes = 480}); }).contains("its transfers"), "transfers that are not made");

            // On an adapter, whichever this machine has, what moves is what the plan says, to the byte.
            if (const auto card = shareOutWithin(*weights, config, BackendKind::Vulkan, BackendKind::Reference, 1ULL << 30); card) {
                for (const SplitTried& way : card->tried) {
                    if (way.firstBlocks > 0 && way.seconds) {
                        Assertions::assertTrue(way.plan->movedPerStep() == std::pair(way.placedBytes, way.fetchedBytes) && way.plan->transfers.size() == 2 && way.placedBytes == 480 && way.fetchedBytes == 480,
                                               std::format("480 bytes each way: {} and {}", way.placedBytes, way.fetchedBytes));
                    }
                }
                Assertions::assertTrue(card->tried[1].plan->segments[0].accelerator.has_value() && !card->tried[1].plan->segments[0].device.empty(), "the plan names the adapter and its driver");
                const auto onCard = runPlan(*weights, *card->tried[1].plan);
                Assertions::assertTrue(onCard.has_value() && onCard->seconds.has_value(), onCard ? onCard->reason : onCard.error().message);
            }

            // The reports: one writes the plan it took, the other runs it.
            const TempFile taken{"taken.wbplan"};
            const auto share = [&] { return encoderReport(file.path(), sizes.heads, BackendKind::Reference, std::nullopt, std::nullopt, std::pair{std::uint64_t{1} << 30, BackendKind::Half}, taken.path()); };
            const auto wrote = share();
            Assertions::require(wrote.has_value() && wrote->contains("written to ") && wrote->contains("plan        "), "the plan taken must be written: {}", wrote ? *wrote : wrote.error().message);
            const auto again = share();
            Assertions::assertTrue(!again.has_value() && again.error().message.contains("is not written over"), "a plan that is there is not written over");
            const auto report = planReport(file.path(), taken.path());
            Assertions::require(report.has_value(), "the plan must be run from the files: {}", report ? "" : report.error().message);
            Assertions::assertTrue(report->contains(compute::identityOf(*compute::readPlan(taken.path()))) && report->contains("it holds, and nothing was chosen again") && report->contains("one image   ") &&
                                       report->contains("licence"),
                                   *report);
            const TempFile others{"other-encoder.safetensors"};
            write(others.path(), smallEncoder({.width = 12, .heads = 3, .patch = 2, .across = 3, .down = 3, .hidden = 24, .blocks = 3}));
            const auto wrong = planReport(others.path(), taken.path());
            Assertions::assertTrue(!wrong.has_value() && wrong.error().message.contains("does not hold here: it was made for the weights"), "for other weights the report is the refusal");
        })
        .Execute();
}};

const speclab::Register weightsByParts{"An encoder is described, shared out and run by its plan with its weights read part by part", "app,integration", [] {
    return speclab::Test("APP-ENCODER-006")
        .Then("the report says the same encoder, digest and plan as when the weights are read whole, and how they were read; a plan made with weights read whole is run with weights read by parts; the direct lane is taken when it is named, or refused by the file system", [] {
            const Sizes sizes{.width = 12, .heads = 3, .patch = 2, .across = 3, .down = 3, .hidden = 20, .blocks = 3};
            const auto bytes = compute::encodeSafetensors(smallEncoder(sizes), {});
            Assertions::require(bytes.has_value(), "the weights must be written");
            const TempFile file{"by-parts.safetensors"};
            std::ofstream{file.path(), std::ios::binary}.write(reinterpret_cast<const char*>(bytes->data()), static_cast<std::streamsize>(bytes->size()));
            const auto whole = encoderReport(file.path(), sizes.heads, BackendKind::Reference, std::nullopt);
            const auto parts = encoderReport(file.path(), sizes.heads, BackendKind::Reference, std::nullopt, std::nullopt, std::nullopt, {}, LaneKind::Mapping);
            Assertions::require(whole.has_value() && parts.has_value(), "both must be described: {}", parts ? "" : parts.error().message);
            const auto lineOf = [](const std::string& text, std::string_view label) {
                const std::size_t at = text.find(label);
                return at == std::string::npos ? std::string{} : text.substr(at, text.find('\n', at) - at);
            };
            for (const std::string_view label : {"weights sha256", "encoder ", "licence "}) {
                Assertions::require(!lineOf(*whole, label).empty() && lineOf(*whole, label) == lineOf(*parts, label), "the line '{}' is the same", label);
            }
            Assertions::assertTrue(!whole->contains("part by part") && parts->contains("read        part by part through the mapping lane, never whole"), *parts);

            const TempFile kept{"by-parts.wbplan"};
            const auto shared = encoderReport(file.path(), sizes.heads, BackendKind::Reference, std::nullopt, std::nullopt, std::pair{std::uint64_t{1} << 30, BackendKind::Half}, kept.path());
            Assertions::require(shared.has_value(), "the encoder must be shared out: {}", shared ? "" : shared.error().message);
            const auto ran = planReport(file.path(), kept.path(), LaneKind::Mapping);
            Assertions::require(ran.has_value() && ran->contains("it holds, and nothing was chosen again") && ran->contains("part by part"), "the plan must run: {}", ran ? *ran : ran.error().message);

            const auto direct = encoderReport(file.path(), sizes.heads, BackendKind::Reference, std::nullopt, std::nullopt, std::nullopt, {}, LaneKind::Direct);
            Assertions::assertTrue(direct ? direct->contains("through the direct lane") : direct.error().code == ErrorCode::Unsupported, "the lane that is named, and no other in its place");
        })
        .Execute();
}};

const speclab::Register videoAsksWhatItsSizesSay{"A video encoder asks of a backend what its sizes and those of a video say", "app,integration", [] {
    return speclab::Test("APP-ENCODER-007")
        .Then("for a small video encoder the program has the operations of its blocks, the turns of its queries and keys among them, and the bytes of its weights, of a video and of its tokens, counted from its sizes; the report says them and that no plan is made; weights of the other kind are refused with what to say", [] {
            const test::VideoSizes sizes{.blocks = 3, .shape = {.frames = 6, .width = 4, .height = 4}};
            const Tensors tensors = test::smallVideoEncoder(sizes);
            const compute::WeightsFile weights = asFile(tensors);
            const auto asked = traceVideoEncoder(weights, {.heads = 2}, sizes.shape);
            Assertions::require(asked.has_value(), "the encoder must be traced: {}", asked ? "" : asked.error().message);
            // 3 times of 2 x 2 patches.
            Assertions::assertTrue(asked->video == sizes.shape && asked->together == 2 && asked->side == 4 && asked->patch == 2 && asked->width == 28 && asked->blocks == 3 && asked->heads == 2 &&
                                       asked->tokens == 12 && asked->tokenBytes == 12 * 28 * 4,
                                   "6 frames of 4 x 4 are 12 tokens of 28 numbers, each of 2 frames of 2 x 2");
            const auto count = [&](std::string_view name) {
                return std::ranges::count_if(asked->program.operations, [&](const compute::OperationRecord& operation) { return operation.name == name; });
            };
            // As a block of the image encoder, and the queries and the keys are turned; before the blocks a layer, after them a normalisation.
            Assertions::assertEqual(3 * 6 + 1, count("linear"));
            Assertions::assertEqual(3 * 2 + 1, count("normalise_rows"));
            Assertions::assertEqual(3 * 2, count("turn_pairs"));
            Assertions::assertEqual(3, count("attention of 2 heads"));
            Assertions::assertEqual(3, count("gelu"));
            Assertions::assertEqual(3 * 2, count("add"));
            Assertions::assertEqual(std::size_t{3 * 14 + 2}, asked->program.operations.size());
            // Placed once: every tensor of the file, and the cosines and the sines of the places, a number of each for each number of a head.
            std::uint64_t numbers = 0;
            for (const auto& [name, tensor] : tensors) {
                numbers += tensor.elementCount();
            }
            Assertions::assertEqual((numbers + 2 * 12 * 14) * 4, asked->program.weightBytes);
            // A video: 12 rows of 3 channels of 2 frames of 2 x 2 numbers; its 12 tokens brought back.
            Assertions::assertEqual(std::uint64_t{12 * 24 * 4}, asked->program.placedBytesPerStep);
            Assertions::assertEqual(std::uint64_t{12 * 28 * 4}, asked->program.fetchedBytesPerStep);
            Assertions::assertTrue(encodesVideos(weights), "the weights are those of a video encoder");

            const std::string text = describeAsked(*asked, "v.safetensors", weights.sha256);
            Assertions::assertTrue(text.contains("made of     3 blocks of 2 heads, tokens of 28 numbers; a video of 6 frames of 4 x 4 is 12 tokens, each of 2 frames of 2 x 2") &&
                                       text.contains("it is       a video encoder: alone, it predicts nothing") && text.contains("asks        44 operations for a video: 19 linear") && text.contains("6 turn_pairs"),
                                   std::format("what it is and what it asks are said: {}", text));
            Assertions::assertTrue(!traceVideoEncoder(weights, {.heads = 2}, {.frames = 5, .width = 4, .height = 4}).has_value(), "a video that cannot be cut into tokens is refused");
            const auto oblong = traceVideoEncoder(weights, {.heads = 2}, {.frames = 6, .width = 4, .height = 6});
            Assertions::assertTrue(!oblong.has_value() && oblong.error().code == ErrorCode::Unsupported, "frames that are not squares are refused");
            const auto large = traceVideoEncoder(weights, {.heads = 2}, {.frames = 256, .width = 1024, .height = 1024});
            Assertions::assertTrue(!large.has_value() && large.error().code == ErrorCode::Unsupported && large.error().message.contains("512 MiB"), "a video whose pixels take gigabytes is refused before any is made");
            Assertions::assertTrue(!encodesVideos(asFile(smallEncoder({}))), "those of an image encoder are not");
        })
        .Execute();
}};

const speclab::Register videoPlannedAndChosen{"A video encoder is given a plan, and its backend is chosen on the measure of an encoding", "app,integration", [] {
    return speclab::Test("APP-ENCODER-008")
        .Then("on the backend that is asked for the plan is that backend's; left to choose, the one taken has the shortest encoding and gives the tokens of the reference; a backend that says what it holds held no more than its plan counts; an encoding is given up when a block ends", [] {
            const test::VideoSizes sizes{.hidden = 96, .blocks = 2, .shape = {.frames = 8, .width = 16, .height = 16}};
            const compute::WeightsFile weights = asFile(test::smallVideoEncoder(sizes));
            const auto asked = prepareVideoEncoder(weights, {.heads = 2}, sizes.shape, BackendKind::Reference);
            Assertions::require(asked.has_value(), "the encoder must be prepared on the reference: {}", asked ? "" : asked.error().message);
            Assertions::assertTrue(asked->backend->name() == "reference" && asked->offers.size() == 1 && !asked->offers[0].candidate.step && asked->plan.executor.name == "reference",
                                   "asked for, a backend is taken without a measure, and the plan is its own");
            const auto chosen = prepareVideoEncoder(weights, {.heads = 2}, sizes.shape);
            Assertions::require(chosen.has_value(), "left to choose, the encoder must be prepared: {}", chosen ? "" : chosen.error().message);
            const compute::Candidate& taken = chosen->offers.front().candidate;
            Assertions::require(taken.plan.has_value() && taken.step.has_value() && chosen->choice == "by measuring one encoding", "the one taken has a plan and a measure");
            for (const EncoderOffer& offer : chosen->offers) {
                const compute::Candidate& candidate = offer.candidate;
                Assertions::assertTrue(candidate.step.has_value() || !candidate.reason.empty(), std::format("{} is measured, or says why not", candidate.label));
                if (candidate.step && !offer.givenUp) {
                    Assertions::assertTrue(candidate.step->medianSeconds >= taken.step->medianSeconds, std::format("{} is no faster than the one taken", candidate.label));
                }
                Assertions::assertTrue(offer.held.has_value() || !candidate.label.starts_with("Vulkan") || !candidate.step.has_value(), std::format("{} is on an adapter and says what it held", candidate.label));
                if (offer.held) {
                    // What is on the adapter: the domain of the executor. In host memory the plan counts more than the backend says.
                    const auto there = std::ranges::find_if(candidate.plan->domains, [&](const auto& domain) { return domain.domain == candidate.plan->executor.domain; });
                    Assertions::require(there != candidate.plan->domains.end(), "the plan says what it keeps where it computes");
                    Assertions::assertTrue(*offer.held <= there->bytes, std::format("{} held {} bytes, and its plan counts {}", candidate.label, *offer.held, there->bytes));
                }
            }
            const std::string text = describeEncoder(*chosen, "v.safetensors", weights.sha256);
            Assertions::assertTrue(text.contains(" s for one video") && text.contains("a video of 8 frames of 16 x 16 is 256 tokens") && text.contains("\nplan        "), std::format("what was measured is said: {}", text));

            const std::vector<float> video = patternedVideo(sizes.shape);
            const auto wanted = asked->encoder->encode(video);
            const auto computed = chosen->encoder->encode(video);
            Assertions::require(wanted.has_value() && computed.has_value(), "both must encode");
            double largest = 0.0;
            for (std::size_t i = 0; i < wanted->tokens.floats()->size(); ++i) {
                const double apart = std::abs(static_cast<double>((*wanted->tokens.floats())[i]) - static_cast<double>((*computed->tokens.floats())[i]));
                Assertions::require(std::isfinite(apart), "a token is a number");
                largest = std::max(largest, apart);
            }
            Assertions::assertTrue(largest <= 5e-5, std::format("the encoder taken gives the tokens of the reference: {}", largest));
            const std::atomic<bool> stop{true};
            const auto stopped = asked->encoder->encode(video, &stop);
            Assertions::assertTrue(!stopped && stopped.error().code == ErrorCode::NotReady && stopped.error().message == "given up after 1 of 2 blocks", "told to stop, it ends with its block and says how far it went");
        })
        .Execute();
}};

const speclab::Register videoOnTwoBackends{"A video encoder is computed by two backends, and says what crosses between them", "app,integration", [] {
    return speclab::Test("APP-ENCODER-009")
        .Then("split after any block but the last, on every second backend of the machine, it gives the tokens it gives alone; the weights of the two add up to those of the file, what crosses is its tokens; a split that leaves one backend nothing is refused", [] {
            const test::VideoSizes sizes{.blocks = 3, .shape = {.frames = 4, .width = 6, .height = 6}};
            const Tensors tensors = test::smallVideoEncoder(sizes);
            const compute::WeightsFile weights = asFile(tensors);
            std::uint64_t bytes = 0;
            for (const auto& [name, tensor] : tensors) {
                bytes += tensor.byteSize();
            }
            const std::uint64_t tokens = 2 * 3 * 3 * 28 * 4;
            std::uint64_t before = 0;
            for (const std::size_t first : {std::size_t{1}, std::size_t{2}}) {
                const auto same = measureSplitVideoEncoder(weights, {.heads = 2}, sizes.shape, BackendKind::Reference, BackendKind::Reference, first);
                Assertions::require(same.has_value(), "it must be split: {}", same ? "" : same.error().message);
                Assertions::assertTrue(same->farthest == 0.0 && same->blocks == 3 && same->firstBlocks == first && same->tokenBytes == tokens, "the same tokens, to the bit, from two of the same backend");
                Assertions::assertEqual(bytes, same->weightsOfFirst + same->weightsOfSecond);
                Assertions::assertTrue(same->weightsOfFirst > before, "one block more, more weights");
                before = same->weightsOfFirst;
                Assertions::assertTrue(describeSplit(*same).contains("one video: ") && describeSplit(*same).contains("between the two, at each video"), "what is said of it is of a video");
            }
            for (const BackendKind second : {BackendKind::Avx2, BackendKind::Vulkan}) {
                const auto mixed = measureSplitVideoEncoder(weights, {.heads = 2}, sizes.shape, BackendKind::Reference, second, 2);
                if (!mixed) {
                    std::println("no split with {}: {}", nameOf(second), mixed.error().message); // a machine without it
                    continue;
                }
                Assertions::assertTrue(mixed->farthest <= 5e-5, std::format("within the tolerance of a backend: {}", mixed->farthest));
                if (second == BackendKind::Vulkan) {
                    Assertions::assertTrue(mixed->placedBytes == tokens && mixed->fetchedBytes == tokens, "the tokens go to the card, and its own come back");
                }
            }
            for (const std::size_t first : {std::size_t{0}, std::size_t{3}}) {
                const auto refused = measureSplitVideoEncoder(weights, {.heads = 2}, sizes.shape, BackendKind::Reference, BackendKind::Reference, first);
                Assertions::assertTrue(!refused && refused.error().code == ErrorCode::InvalidArgument && refused.error().message.contains("would compute none"), "one of the two would compute nothing");
            }
        })
        .Execute();
}};

} // namespace
