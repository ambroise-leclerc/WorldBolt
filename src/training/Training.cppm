// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.training
// Role: trains the patch predictor (worldbolt.models.learned) in the workshop's own code, with no
//       framework (ADR-018). It holds the model once more, as plain arrays, with what inference
//       does not need: the derivative of its loss with respect to every weight, written by hand
//       for this one architecture, and the optimiser that follows it.
//
//       The loss is that of the first trainings: the decoded prediction against the next frame,
//       and the predicted latent against the latent a slowly updated copy of the encoder gives of
//       the next frame. A model told the motion of the probe is given its frames displaced as the
//       model itself displaces them, and the row that says by how much.
//
// What it is not: a part of the compute engine. The engine still computes inference only
// (ADR-006, point 8); nothing here is a backend, and no operation was added to one. What the two
// have in common is checked, not shared: a scenario gives the same weights and the same frames to
// this code and to the engine and compares what they predict.
//
// A training is the same on any number of threads: the gradient of each sample of a batch is
// computed alone and the samples are added in their order.

export module worldbolt.training;

import std;
import worldbolt.core;
import worldbolt.models;
import worldbolt.models.filter;
import worldbolt.models.learned;
import worldbolt.compute.tensor;

namespace worldbolt::training {

template <std::floating_point Real>
[[nodiscard]] Real gelu(Real x) {
    return static_cast<Real>(0.5) * x * (static_cast<Real>(1) + std::erf(x / std::numbers::sqrt2_v<Real>));
}

/// The derivative of `gelu`: the normal distribution up to x, plus x times its density at x.
template <std::floating_point Real>
[[nodiscard]] Real geluSlope(Real x) {
    const Real upTo = static_cast<Real>(0.5) * (static_cast<Real>(1) + std::erf(x / std::numbers::sqrt2_v<Real>));
    const Real density = std::exp(static_cast<Real>(-0.5) * x * x) * std::numbers::inv_sqrtpi_v<Real> / std::numbers::sqrt2_v<Real>;
    return upTo + x * density;
}

} // namespace worldbolt::training

export namespace worldbolt::training {

/// The sizes of a patch predictor.
struct Shape {
    std::size_t patch{8};
    std::size_t latent{64};
    std::size_t encoderHidden{128};
    std::size_t predictorHidden{192};
    std::size_t decoderHidden{128};
    bool actions{false}; ///< The model is told the motion of the probe.
    std::size_t margin{0}; ///< The pixels the encoder sees on each side of a patch. 0: the patch alone.
    bool filter{false};    ///< The change is added to the frame a filter predicts, not to the last one. Of a model told the motion.

    [[nodiscard]] constexpr std::size_t pixels() const noexcept { return patch * patch; }
    /// What the encoder is given for a patch: its pixels and those of its margin.
    [[nodiscard]] constexpr std::size_t seen() const noexcept { return (patch + 2 * margin) * (patch + 2 * margin); }
    /// What the predictor is given for a patch.
    [[nodiscard]] constexpr std::size_t joined() const noexcept { return 4 * latent + (actions ? PatchPredictor::motionFeatures : 0); }
    bool operator==(const Shape&) const = default;
};

/// One layer: its weights, a row for each output, and its biases.
template <std::floating_point Real>
struct Linear {
    std::size_t inputs{0};
    std::size_t outputs{0};
    std::vector<Real> weight; ///< [outputs][inputs], as a weights file holds it.
    std::vector<Real> bias;

    [[nodiscard]] static Linear sized(std::size_t inputs, std::size_t outputs) {
        return {.inputs = inputs, .outputs = outputs, .weight = std::vector<Real>(inputs * outputs), .bias = std::vector<Real>(outputs)};
    }
};

/// Two layers with a GELU between them.
template <std::floating_point Real>
struct Perceptron {
    Linear<Real> first;
    Linear<Real> second;

    [[nodiscard]] static Perceptron sized(std::size_t inputs, std::size_t hidden, std::size_t outputs) {
        return {.first = Linear<Real>::sized(inputs, hidden), .second = Linear<Real>::sized(hidden, outputs)};
    }
};

/// The weights of a patch predictor; and, with the same shape, their gradient or what an
/// optimiser keeps of each.
template <std::floating_point Real>
struct Weights {
    Shape shape;
    Perceptron<Real> encoder;
    Perceptron<Real> predictor;
    Perceptron<Real> decoder;
    /// Those of the filter the model starts from, empty when it starts from the last frame. They are fitted on the streams
    /// before the training and do not move in it: no gradient has them.
    std::vector<float> filter;

    /// Weights of that shape, all zero: a filter of zeros gives the last frame.
    [[nodiscard]] static Weights sized(const Shape& shape) {
        return {.shape = shape,
                .encoder = Perceptron<Real>::sized(shape.seen(), shape.encoderHidden, shape.latent),
                .predictor = Perceptron<Real>::sized(shape.joined(), shape.predictorHidden, shape.latent),
                .decoder = Perceptron<Real>::sized(shape.latent, shape.decoderHidden, shape.pixels()),
                .filter = std::vector<float>(shape.filter ? PixelFilter::numbers : 0)};
    }
};

/// Every array of numbers of weights, in a fixed order: for each of the encoder, the predictor and
/// the decoder, its first layer's weights and biases, then its second's.
template <typename W>
[[nodiscard]] auto parametersOf(W& weights) {
    return std::array{&weights.encoder.first.weight,   &weights.encoder.first.bias,   &weights.encoder.second.weight,   &weights.encoder.second.bias,
                      &weights.predictor.first.weight, &weights.predictor.first.bias, &weights.predictor.second.weight, &weights.predictor.second.bias,
                      &weights.decoder.first.weight,   &weights.decoder.first.bias,   &weights.decoder.second.weight,   &weights.decoder.second.bias};
}

/// The same weights in another precision.
template <std::floating_point To, std::floating_point From>
[[nodiscard]] Weights<To> converted(const Weights<From>& from) {
    Weights<To> to = Weights<To>::sized(from.shape);
    const auto source = parametersOf(from);
    const auto target = parametersOf(to);
    for (std::size_t i = 0; i < source.size(); ++i) {
        std::ranges::transform(*source[i], target[i]->begin(), [](From value) { return static_cast<To>(value); });
    }
    to.filter = from.filter;
    return to;
}

/// The weights as the tensors of a weights file, named as the model of the workshop reads them.
[[nodiscard]] Result<std::map<std::string, compute::Tensor, std::less<>>> tensorsOf(const Weights<float>& weights) {
    std::map<std::string, compute::Tensor, std::less<>> tensors;
    const std::array<std::pair<std::string_view, const Perceptron<float>*>, 3> parts{
        {{"encoder", &weights.encoder}, {"predictor", &weights.predictor}, {"decoder", &weights.decoder}}};
    for (const auto& [name, perceptron] : parts) {
        const std::array<std::pair<int, const Linear<float>*>, 2> layers{{{0, &perceptron->first}, {2, &perceptron->second}}};
        for (const auto& [index, layer] : layers) {
            auto weight = compute::Tensor::fromFloats({layer->outputs, layer->inputs}, layer->weight);
            auto bias = compute::Tensor::fromFloats({layer->outputs}, layer->bias);
            if (!weight || !bias) {
                return std::unexpected(!weight ? weight.error() : bias.error());
            }
            tensors.emplace(std::format("{}.{}.weight", name, index), std::move(*weight));
            tensors.emplace(std::format("{}.{}.bias", name, index), std::move(*bias));
        }
    }
    if (!weights.filter.empty()) {
        auto filter = compute::Tensor::fromFloats({weights.filter.size()}, weights.filter);
        if (!filter) {
            return std::unexpected(filter.error());
        }
        tensors.emplace("filter", std::move(*filter));
    }
    return tensors;
}

/// Some samples to learn from. A sample is two frames that follow each other and the one that
/// comes next, each as one row for every patch, patches and pixels in the order of the rows of
/// the frame: what the encoder sees of the patch, its margin included (`alone` gives the patch). For a model told the motion of the probe, the first two are displaced as the model
/// displaces them, and `told` holds the row it is given for the sample.
template <std::floating_point Real>
struct Batch {
    std::size_t samples{0};
    std::size_t patches{0}; ///< In one frame.
    std::vector<Real> previous;  ///< [samples * patches][seen]
    std::vector<Real> last;      ///< The same.
    std::vector<Real> following; ///< The same.
    std::vector<Real> start;     ///< [samples * patches][pixels]: what the change is added to, for a model that starts from a filter. Empty: `last`.
    std::vector<Real> told;      ///< [samples][PatchPredictor::motionFeatures]; empty for a model told nothing.

    /// The frames after `following` that each sample holds: the steps a prediction is carried
    /// over in the latent space, less one. 0: the prediction of one frame, and nothing below.
    std::size_t further{0};
    std::vector<Real> later;          ///< [samples * further * patches][seen]: those frames, in their order.
    std::vector<std::uint8_t> carried; ///< [samples]: whether the prediction of the sample is carried over them.
    std::vector<Real> toldLater;      ///< [samples][motionFeatures]: the row a model told the motion is given at the second step.
};

/// The patches alone of rows that hold what the encoder sees of them.
template <std::floating_point Real>
[[nodiscard]] std::vector<Real> alone(const Shape& shape, std::span<const Real> seen) {
    if (shape.margin == 0) {
        return {seen.begin(), seen.end()};
    }
    const std::size_t side = shape.patch + 2 * shape.margin;
    const std::size_t rows = seen.size() / shape.seen();
    std::vector<Real> patches(rows * shape.pixels());
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t y = 0; y < shape.patch; ++y) {
            std::copy_n(seen.data() + row * shape.seen() + (y + shape.margin) * side + shape.margin, shape.patch, patches.data() + row * shape.pixels() + y * shape.patch);
        }
    }
    return patches;
}

/// What the change of the sample `sample` of a batch is added to: the patches of its last frame, or of the frame the filter gives.
template <std::floating_point Real>
[[nodiscard]] std::vector<Real> startOf(const Shape& shape, const Batch<Real>& batch, std::size_t sample) {
    if (!batch.start.empty()) {
        const std::size_t each = batch.patches * shape.pixels();
        const auto from = batch.start.begin() + static_cast<std::ptrdiff_t>(sample * each);
        return {from, from + static_cast<std::ptrdiff_t>(each)};
    }
    const std::size_t each = batch.patches * shape.seen();
    return alone(shape, std::span<const Real>{batch.last.data() + sample * each, each});
}

/// The parts of the loss of a batch.
struct Losses {
    double image{0.0};  ///< The mean squared difference between the decoded prediction, not clamped, and the next frame.
    double latent{0.0}; ///< The mean squared difference between the predicted latent and the latent of the next frame.
    /// The same two, added, for the frames after the next, each predicted from the latent
    /// predicted before it: their mean over the further steps. 0 when no prediction is carried.
    double ahead{0.0};
    [[nodiscard]] double total() const noexcept { return image + latent + ahead; }
};

} // namespace worldbolt::training

namespace worldbolt::training {

/// A layer's weights with a row for each input: the layout in which a product is a sum of rows.
template <std::floating_point Real>
[[nodiscard]] std::vector<Real> turned(const Linear<Real>& layer) {
    std::vector<Real> result(layer.weight.size());
    for (std::size_t out = 0; out < layer.outputs; ++out) {
        for (std::size_t in = 0; in < layer.inputs; ++in) {
            result[in * layer.outputs + out] = layer.weight[out * layer.inputs + in];
        }
    }
    return result;
}

/// y = bias + x · weightᵀ, for `rows` rows. `byInput` is `turned(layer)`.
template <std::floating_point Real>
void affine(const Linear<Real>& layer, std::span<const Real> byInput, std::span<const Real> x, std::size_t rows, std::span<Real> y) {
    const std::size_t inputs = layer.inputs;
    const std::size_t outputs = layer.outputs;
    for (std::size_t row = 0; row < rows; ++row) {
        Real* const out = y.data() + row * outputs;
        std::ranges::copy(layer.bias, out);
        const Real* const in = x.data() + row * inputs;
        for (std::size_t k = 0; k < inputs; ++k) {
            const Real value = in[k];
            const Real* const weights = byInput.data() + k * outputs;
            for (std::size_t j = 0; j < outputs; ++j) {
                out[j] += value * weights[j];
            }
        }
    }
}

/// The gradient of a layer, its weights with a row for each input.
template <std::floating_point Real>
struct LayerSlope {
    std::vector<Real> byInput;
    std::vector<Real> bias;

    explicit LayerSlope(const Linear<Real>& layer) : byInput(layer.weight.size()), bias(layer.outputs) {}
};

/// What `affine` was given and what the loss asks of its result, `dy`: adds to the gradient of the
/// layer, and gives what the loss asks of its input in `dx` when `dx` is not empty.
template <std::floating_point Real>
void affineBack(const Linear<Real>& layer, std::span<const Real> x, std::size_t rows, std::span<const Real> dy, LayerSlope<Real>& slope,
                std::span<Real> dx) {
    const std::size_t inputs = layer.inputs;
    const std::size_t outputs = layer.outputs;
    for (std::size_t row = 0; row < rows; ++row) {
        const Real* const asked = dy.data() + row * outputs;
        const Real* const in = x.data() + row * inputs;
        for (std::size_t k = 0; k < inputs; ++k) {
            const Real value = in[k];
            Real* const weights = slope.byInput.data() + k * outputs;
            for (std::size_t j = 0; j < outputs; ++j) {
                weights[j] += value * asked[j];
            }
        }
        for (std::size_t j = 0; j < outputs; ++j) {
            slope.bias[j] += asked[j];
        }
        if (!dx.empty()) {
            Real* const back = dx.data() + row * inputs;
            std::fill_n(back, inputs, static_cast<Real>(0));
            for (std::size_t j = 0; j < outputs; ++j) {
                const Real value = asked[j];
                const Real* const weights = layer.weight.data() + j * inputs;
                for (std::size_t k = 0; k < inputs; ++k) {
                    back[k] += value * weights[k];
                }
            }
        }
    }
}

/// What a perceptron computed for some rows.
template <std::floating_point Real>
struct Pass {
    std::vector<Real> hidden;    ///< Before the GELU.
    std::vector<Real> activated; ///< After it.
    std::vector<Real> output;
};

/// A perceptron with its two layers turned, ready to compute.
template <std::floating_point Real>
struct Ready {
    const Perceptron<Real>* perceptron;
    std::vector<Real> first;
    std::vector<Real> second;

    explicit Ready(const Perceptron<Real>& of) : perceptron{&of}, first{turned(of.first)}, second{turned(of.second)} {}

    [[nodiscard]] Pass<Real> apply(std::span<const Real> x, std::size_t rows) const {
        Pass<Real> pass{.hidden = std::vector<Real>(rows * perceptron->first.outputs),
                        .activated = std::vector<Real>(rows * perceptron->first.outputs),
                        .output = std::vector<Real>(rows * perceptron->second.outputs)};
        affine<Real>(perceptron->first, first, x, rows, pass.hidden);
        std::ranges::transform(pass.hidden, pass.activated.begin(), [](Real value) { return gelu(value); });
        affine<Real>(perceptron->second, second, pass.activated, rows, pass.output);
        return pass;
    }
};

/// The gradient of a perceptron.
template <std::floating_point Real>
struct PerceptronSlope {
    LayerSlope<Real> first;
    LayerSlope<Real> second;

    explicit PerceptronSlope(const Perceptron<Real>& of) : first{of.first}, second{of.second} {}
};

/// From what the loss asks of the output of a perceptron: adds to its gradient, and gives what the
/// loss asks of its input when `dx` is not empty.
template <std::floating_point Real>
void back(const Perceptron<Real>& perceptron, std::span<const Real> x, std::size_t rows, const Pass<Real>& pass, std::span<const Real> dOutput,
          PerceptronSlope<Real>& slope, std::span<Real> dx) {
    std::vector<Real> dHidden(pass.hidden.size());
    affineBack<Real>(perceptron.second, pass.activated, rows, dOutput, slope.second, dHidden);
    for (std::size_t i = 0; i < dHidden.size(); ++i) {
        dHidden[i] *= geluSlope(pass.hidden[i]);
    }
    affineBack<Real>(perceptron.first, x, rows, dHidden, slope.first, dx);
}

/// The gradient of the whole model for one sample.
template <std::floating_point Real>
struct SampleSlope {
    PerceptronSlope<Real> encoder;
    PerceptronSlope<Real> predictor;
    PerceptronSlope<Real> decoder;
    double image{0.0};  ///< The sum of the squared differences of the sample, in image space.
    double latent{0.0}; ///< And in latent space.
    double aheadImage{0.0};  ///< The same for the further steps of the sample, each weighted as its step is.
    double aheadLatent{0.0};

    explicit SampleSlope(const Weights<Real>& of) : encoder{of.encoder}, predictor{of.predictor}, decoder{of.decoder} {}
};

/// What the model computes for one sample, up to the change it decodes.
template <std::floating_point Real>
struct SamplePass {
    Pass<Real> before;        ///< The encoder on the frame before.
    Pass<Real> current;       ///< The encoder on the last frame.
    std::vector<Real> joined; ///< What the predictor is given.
    Pass<Real> predicted;     ///< The predictor.
    Pass<Real> decoded;       ///< The decoder: the change of each patch.
};

template <std::floating_point Real>
struct ReadyWeights {
    const Weights<Real>* weights;
    Ready<Real> encoder;
    Ready<Real> predictor;
    Ready<Real> decoder;

    explicit ReadyWeights(const Weights<Real>& of) : weights{&of}, encoder{of.encoder}, predictor{of.predictor}, decoder{of.decoder} {}
};

/// What the predictor is given for some patches: for each, its latent in the frame before and in
/// the last one, the mean latent of each of the two frames, and the row the model is told.
template <std::floating_point Real>
[[nodiscard]] std::vector<Real> joinedFrom(const Shape& shape, std::span<const Real> before, std::span<const Real> current, std::size_t rows,
                                           std::span<const Real> told) {
    const std::size_t latent = shape.latent;
    std::vector<Real> meanBefore(latent);
    std::vector<Real> meanCurrent(latent);
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t i = 0; i < latent; ++i) {
            meanBefore[i] += before[row * latent + i];
            meanCurrent[i] += current[row * latent + i];
        }
    }
    for (std::size_t i = 0; i < latent; ++i) {
        meanBefore[i] /= static_cast<Real>(rows);
        meanCurrent[i] /= static_cast<Real>(rows);
    }
    const std::size_t width = shape.joined();
    std::vector<Real> joined(rows * width);
    for (std::size_t row = 0; row < rows; ++row) {
        Real* const out = joined.data() + row * width;
        std::copy_n(before.data() + row * latent, latent, out);
        std::copy_n(current.data() + row * latent, latent, out + latent);
        std::ranges::copy(meanBefore, out + 2 * latent);
        std::ranges::copy(meanCurrent, out + 3 * latent);
        if (shape.actions) {
            std::copy_n(told.data(), PatchPredictor::motionFeatures, out + 4 * latent);
        }
    }
    return joined;
}

/// What the loss asks of what the predictor was given, shared out to the latents it was made of:
/// adds to `dBefore` and `dCurrent`. The latents of a frame reach the predictor twice: each on
/// its own row, and all in the mean of the frame.
template <std::floating_point Real>
void shareOut(const Shape& shape, std::span<const Real> dJoined, std::size_t rows, std::span<Real> dBefore, std::span<Real> dCurrent) {
    const std::size_t latent = shape.latent;
    const std::size_t width = shape.joined();
    std::vector<Real> dMeanBefore(latent);
    std::vector<Real> dMeanCurrent(latent);
    for (std::size_t row = 0; row < rows; ++row) {
        const Real* const asked = dJoined.data() + row * width;
        for (std::size_t i = 0; i < latent; ++i) {
            dBefore[row * latent + i] += asked[i];
            dCurrent[row * latent + i] += asked[latent + i];
            dMeanBefore[i] += asked[2 * latent + i];
            dMeanCurrent[i] += asked[3 * latent + i];
        }
    }
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t i = 0; i < latent; ++i) {
            dBefore[row * latent + i] += dMeanBefore[i] / static_cast<Real>(rows);
            dCurrent[row * latent + i] += dMeanCurrent[i] / static_cast<Real>(rows);
        }
    }
}

/// A further step of a prediction carried in the latent space: what the predictor was given, what
/// it gave, and the change the decoder makes of it.
template <std::floating_point Real>
struct FurtherStep {
    std::vector<Real> joined;
    Pass<Real> predicted;
    Pass<Real> decoded;
};

/// The steps after the first, for a prediction carried over `count` more frames: the latent the
/// predictor gave stands for the latent of the frame it predicted, and the probe is taken to stay
/// where the first step left it. `toldSecond` is the row a model told the motion is given at the
/// second step; it is told that nothing moves after it.
template <std::floating_point Real>
[[nodiscard]] std::vector<FurtherStep<Real>> carriedOn(const ReadyWeights<Real>& ready, const SamplePass<Real>& pass, std::size_t rows, std::size_t count,
                                                       std::span<const Real> toldSecond) {
    const Shape& shape = ready.weights->shape;
    const std::array<Real, PatchPredictor::motionFeatures> still{};
    std::vector<FurtherStep<Real>> steps;
    steps.reserve(count);
    for (std::size_t further = 0; further < count; ++further) {
        const std::vector<Real>& before = further == 0 ? pass.current.output : further == 1 ? pass.predicted.output : steps[further - 2].predicted.output;
        const std::vector<Real>& current = further == 0 ? pass.predicted.output : steps[further - 1].predicted.output;
        FurtherStep<Real> step;
        step.joined = joinedFrom<Real>(shape, before, current, rows, further == 0 ? toldSecond : std::span<const Real>{still});
        step.predicted = ready.predictor.apply(step.joined, rows);
        step.decoded = ready.decoder.apply(step.predicted.output, rows);
        steps.push_back(std::move(step));
    }
    return steps;
}

/// The model on the sample `sample` of a batch.
template <std::floating_point Real>
[[nodiscard]] SamplePass<Real> forward(const ReadyWeights<Real>& ready, const Batch<Real>& batch, std::size_t sample) {
    const Shape& shape = ready.weights->shape;
    const std::size_t rows = batch.patches;
    const std::size_t seen = shape.seen();
    const std::span<const Real> previous{batch.previous.data() + sample * rows * seen, rows * seen};
    const std::span<const Real> last{batch.last.data() + sample * rows * seen, rows * seen};
    SamplePass<Real> pass;
    pass.before = ready.encoder.apply(previous, rows);
    pass.current = ready.encoder.apply(last, rows);
    // The mean latent of each frame is what a patch knows of the rest of its frame.
    pass.joined = joinedFrom<Real>(shape, pass.before.output, pass.current.output, rows,
                                   shape.actions ? std::span<const Real>{batch.told.data() + sample * PatchPredictor::motionFeatures, PatchPredictor::motionFeatures}
                                                 : std::span<const Real>{});
    pass.predicted = ready.predictor.apply(pass.joined, rows);
    pass.decoded = ready.decoder.apply(pass.predicted.output, rows);
    return pass;
}

/// Runs `work(index)` for every index below `count`, on `workers` threads. What each index does
/// must not depend on the others.
template <typename Work>
void forEach(std::size_t count, unsigned workers, Work&& work) {
    const unsigned threads = std::max(1U, std::min(workers, static_cast<unsigned>(count)));
    if (threads == 1) {
        for (std::size_t index = 0; index < count; ++index) {
            work(index);
        }
        return;
    }
    std::atomic<std::size_t> next{0};
    std::vector<std::jthread> running;
    running.reserve(threads);
    for (unsigned thread = 0; thread < threads; ++thread) {
        running.emplace_back([&] {
            for (std::size_t index = next.fetch_add(1); index < count; index = next.fetch_add(1)) {
                work(index);
            }
        });
    }
}

} // namespace worldbolt::training

export namespace worldbolt::training {

/// The loss of a batch and, when `gradient` is given, its derivative with respect to every weight.
/// `target` is the slowly updated copy of the encoder: it gives the latents the predictor aims at
/// and is not derived. The result does not depend on `workers`.
template <std::floating_point Real>
[[nodiscard]] Losses lossOf(const Weights<Real>& weights, const Perceptron<Real>& target, const Batch<Real>& batch, Weights<Real>* gradient = nullptr,
                            unsigned workers = 1) {
    const Shape& shape = weights.shape;
    const std::size_t rows = batch.patches;
    const std::size_t pixels = shape.pixels();
    const std::size_t latent = shape.latent;
    const std::size_t all = batch.samples * rows;
    const ReadyWeights<Real> ready{weights};
    const Ready<Real> aimed{target};
    std::vector<SampleSlope<Real>> slopes;
    slopes.reserve(batch.samples);
    for (std::size_t sample = 0; sample < batch.samples; ++sample) {
        slopes.emplace_back(weights);
    }
    forEach(batch.samples, workers, [&](std::size_t sample) {
        SampleSlope<Real>& slope = slopes[sample];
        const std::size_t seen = rows * shape.seen();
        const std::span<const Real> previousSeen{batch.previous.data() + sample * seen, seen};
        const std::span<const Real> lastSeen{batch.last.data() + sample * seen, seen};
        const std::span<const Real> followingSeen{batch.following.data() + sample * seen, seen};
        const std::vector<Real> last = startOf(shape, batch, sample);
        const std::vector<Real> following = alone(shape, followingSeen);
        const SamplePass<Real> pass = forward(ready, batch, sample);
        const Pass<Real> aim = aimed.apply(followingSeen, rows);
        // What the loss asks of the decoded change and of the predicted latent.
        std::vector<Real> dDecoded(rows * pixels);
        for (std::size_t i = 0; i < dDecoded.size(); ++i) {
            const Real difference = last[i] + pass.decoded.output[i] - following[i];
            slope.image += static_cast<double>(difference) * static_cast<double>(difference);
            dDecoded[i] = static_cast<Real>(2) * difference / static_cast<Real>(all * pixels);
        }
        std::vector<Real> dPredicted(rows * latent);
        for (std::size_t i = 0; i < dPredicted.size(); ++i) {
            const Real difference = pass.predicted.output[i] - aim.output[i];
            slope.latent += static_cast<double>(difference) * static_cast<double>(difference);
            dPredicted[i] = static_cast<Real>(2) * difference / static_cast<Real>(all * latent);
        }
        // The further steps of a prediction carried in the latent space: each is asked for the latent of its
        // frame and, once every change up to it is added to the last frame, for that frame. Together they
        // weigh as much as one step.
        const std::size_t further = sample < batch.carried.size() && batch.carried[sample] != 0 ? batch.further : 0;
        const std::vector<FurtherStep<Real>> steps =
            carriedOn<Real>(ready, pass, rows, further,
                            shape.actions && further != 0
                                ? std::span<const Real>{batch.toldLater.data() + sample * PatchPredictor::motionFeatures, PatchPredictor::motionFeatures}
                                : std::span<const Real>{});
        std::vector<std::vector<Real>> dFurtherPredicted(further);
        std::vector<std::vector<Real>> dFurtherDecoded(further);
        if (further != 0) {
            const Real weight = static_cast<Real>(1) / static_cast<Real>(further);
            std::vector<Real> changed(pass.decoded.output); // every change so far, added
            for (std::size_t step = 0; step < further; ++step) {
                const std::span<const Real> frameSeen{batch.later.data() + (sample * batch.further + step) * seen, seen};
                const std::vector<Real> frame = alone(shape, frameSeen);
                const Pass<Real> aimOfStep = aimed.apply(frameSeen, rows);
                dFurtherPredicted[step].resize(rows * latent);
                for (std::size_t i = 0; i < rows * latent; ++i) {
                    const Real difference = steps[step].predicted.output[i] - aimOfStep.output[i];
                    slope.aheadLatent += static_cast<double>(weight) * static_cast<double>(difference) * static_cast<double>(difference);
                    dFurtherPredicted[step][i] = weight * static_cast<Real>(2) * difference / static_cast<Real>(all * latent);
                }
                // What the frame of this step asks, it asks of every change up to it.
                dFurtherDecoded[step].resize(rows * pixels);
                for (std::size_t i = 0; i < rows * pixels; ++i) {
                    changed[i] += steps[step].decoded.output[i];
                    const Real difference = last[i] + changed[i] - frame[i];
                    slope.aheadImage += static_cast<double>(weight) * static_cast<double>(difference) * static_cast<double>(difference);
                    const Real asked = weight * static_cast<Real>(2) * difference / static_cast<Real>(all * pixels);
                    dDecoded[i] += asked;
                    for (std::size_t earlier = 0; earlier <= step; ++earlier) {
                        dFurtherDecoded[earlier][i] += asked;
                    }
                }
            }
        }
        if (gradient == nullptr) {
            return;
        }
        // From the last step back to the second: what each asks of the latents it was given goes to the step
        // that predicted them, and for the second step to the latent of the last frame.
        std::vector<Real> dCurrentFromFurther(further != 0 ? rows * latent : 0);
        for (std::size_t step = further; step-- > 0;) {
            std::vector<Real> through(rows * latent);
            back<Real>(weights.decoder, steps[step].predicted.output, rows, steps[step].decoded, dFurtherDecoded[step], slope.decoder, through);
            for (std::size_t i = 0; i < through.size(); ++i) {
                dFurtherPredicted[step][i] += through[i];
            }
            std::vector<Real> dJoinedOfStep(rows * shape.joined());
            back<Real>(weights.predictor, steps[step].joined, rows, steps[step].predicted, dFurtherPredicted[step], slope.predictor, dJoinedOfStep);
            std::vector<Real>& toBefore = step == 0 ? dCurrentFromFurther : step == 1 ? dPredicted : dFurtherPredicted[step - 2];
            std::vector<Real>& toCurrent = step == 0 ? dPredicted : dFurtherPredicted[step - 1];
            shareOut<Real>(shape, dJoinedOfStep, rows, toBefore, toCurrent);
        }
        std::vector<Real> throughDecoder(rows * latent);
        back<Real>(weights.decoder, pass.predicted.output, rows, pass.decoded, dDecoded, slope.decoder, throughDecoder);
        for (std::size_t i = 0; i < dPredicted.size(); ++i) {
            dPredicted[i] += throughDecoder[i];
        }
        const std::size_t width = shape.joined();
        std::vector<Real> dJoined(rows * width);
        back<Real>(weights.predictor, pass.joined, rows, pass.predicted, dPredicted, slope.predictor, dJoined);
        std::vector<Real> dBefore(rows * latent);
        std::vector<Real> dCurrent(rows * latent);
        shareOut<Real>(shape, dJoined, rows, dBefore, dCurrent);
        for (std::size_t i = 0; i < dCurrentFromFurther.size(); ++i) {
            dCurrent[i] += dCurrentFromFurther[i];
        }
        back<Real>(weights.encoder, previousSeen, rows, pass.before, dBefore, slope.encoder, {});
        back<Real>(weights.encoder, lastSeen, rows, pass.current, dCurrent, slope.encoder, {});
    });

    Losses losses;
    double aheadImage = 0.0;
    double aheadLatent = 0.0;
    for (const SampleSlope<Real>& slope : slopes) {
        losses.image += slope.image;
        losses.latent += slope.latent;
        aheadImage += slope.aheadImage;
        aheadLatent += slope.aheadLatent;
    }
    losses.image /= static_cast<double>(all * pixels);
    losses.latent /= static_cast<double>(all * latent);
    losses.ahead = aheadImage / static_cast<double>(all * pixels) + aheadLatent / static_cast<double>(all * latent);
    if (gradient != nullptr) {
        // The samples are added in their order, whatever thread computed each.
        *gradient = Weights<Real>::sized(shape);
        const auto add = [](Linear<Real>& into, const LayerSlope<Real>& from) {
            for (std::size_t out = 0; out < into.outputs; ++out) {
                for (std::size_t in = 0; in < into.inputs; ++in) {
                    into.weight[out * into.inputs + in] += from.byInput[in * into.outputs + out];
                }
                into.bias[out] += from.bias[out];
            }
        };
        for (const SampleSlope<Real>& slope : slopes) {
            add(gradient->encoder.first, slope.encoder.first);
            add(gradient->encoder.second, slope.encoder.second);
            add(gradient->predictor.first, slope.predictor.first);
            add(gradient->predictor.second, slope.predictor.second);
            add(gradient->decoder.first, slope.decoder.first);
            add(gradient->decoder.second, slope.decoder.second);
        }
    }
    return losses;
}

/// The frames the model predicts for the samples of a batch: the last frame of each plus the
/// decoded change, clamped to [0, 1], as rows of patches.
template <std::floating_point Real>
[[nodiscard]] std::vector<Real> predictedPatches(const Weights<Real>& weights, const Batch<Real>& batch, unsigned workers = 1) {
    const std::size_t each = batch.patches * weights.shape.pixels();
    const ReadyWeights<Real> ready{weights};
    std::vector<Real> result(batch.samples * each);
    forEach(batch.samples, workers, [&](std::size_t sample) {
        const SamplePass<Real> pass = forward(ready, batch, sample);
        const std::vector<Real> start = startOf(weights.shape, batch, sample);
        for (std::size_t i = 0; i < each; ++i) {
            result[sample * each + i] = std::clamp(start[i] + pass.decoded.output[i], static_cast<Real>(0), static_cast<Real>(1));
        }
    });
    return result;
}

/// Adam with a decay of the weights that is not part of the gradient (Loshchilov and Hutter),
/// as the first trainings of the workshop used it.
template <std::floating_point Real>
class AdamW {
public:
    explicit AdamW(const Shape& shape, Real decay = static_cast<Real>(1e-4))
        : mean_{Weights<Real>::sized(shape)}, square_{Weights<Real>::sized(shape)}, decay_{decay} {}

    /// Moves the weights one step against their gradient, at this rate.
    void step(Weights<Real>& weights, const Weights<Real>& gradient, Real rate) {
        ++steps_;
        constexpr Real keepMean = static_cast<Real>(0.9);
        constexpr Real keepSquare = static_cast<Real>(0.999);
        const Real meanScale = static_cast<Real>(1) / (static_cast<Real>(1) - std::pow(keepMean, static_cast<Real>(steps_)));
        const Real squareScale = static_cast<Real>(1) / (static_cast<Real>(1) - std::pow(keepSquare, static_cast<Real>(steps_)));
        const auto values = parametersOf(weights);
        const auto slopes = parametersOf(gradient);
        const auto means = parametersOf(mean_);
        const auto squares = parametersOf(square_);
        for (std::size_t array = 0; array < values.size(); ++array) {
            for (std::size_t i = 0; i < values[array]->size(); ++i) {
                const Real slope = (*slopes[array])[i];
                Real& mean = (*means[array])[i];
                Real& square = (*squares[array])[i];
                mean = keepMean * mean + (static_cast<Real>(1) - keepMean) * slope;
                square = keepSquare * square + (static_cast<Real>(1) - keepSquare) * slope * slope;
                Real& value = (*values[array])[i];
                value -= rate * decay_ * value;
                value -= rate * (mean * meanScale) / (std::sqrt(square * squareScale) + static_cast<Real>(1e-8));
            }
        }
    }

private:
    Weights<Real> mean_;
    Weights<Real> square_;
    Real decay_;
    std::uint64_t steps_{0};
};

/// Numbers that are the same on every machine for a seed: xoshiro256** (Blackman and Vigna),
/// started from the seed by splitmix64.
class Random {
public:
    explicit Random(std::uint64_t seed) noexcept {
        for (std::uint64_t& word : state_) {
            seed += 0x9E3779B97F4A7C15ULL;
            std::uint64_t mixed = seed;
            mixed = (mixed ^ (mixed >> 30)) * 0xBF58476D1CE4E5B9ULL;
            mixed = (mixed ^ (mixed >> 27)) * 0x94D049BB133111EBULL;
            word = mixed ^ (mixed >> 31);
        }
    }

    [[nodiscard]] std::uint64_t next() noexcept {
        const std::uint64_t result = std::rotl(state_[1] * 5, 7) * 9;
        const std::uint64_t shifted = state_[1] << 17;
        state_[2] ^= state_[0];
        state_[3] ^= state_[1];
        state_[1] ^= state_[2];
        state_[0] ^= state_[3];
        state_[2] ^= shifted;
        state_[3] = std::rotl(state_[3], 45);
        return result;
    }

    /// A whole number below `bound`, which is not 0.
    [[nodiscard]] std::size_t below(std::size_t bound) noexcept { return static_cast<std::size_t>(next() % bound); }
    /// A number in [0, 1).
    [[nodiscard]] double unit() noexcept { return static_cast<double>(next() >> 11) * 0x1.0p-53; }

private:
    std::array<std::uint64_t, 4> state_{};
};

/// Weights to start a training from: every weight and bias of a layer drawn evenly between minus
/// and plus one over the square root of the number of its inputs.
template <std::floating_point Real>
[[nodiscard]] Weights<Real> started(const Shape& shape, Random& random) {
    Weights<Real> weights = Weights<Real>::sized(shape);
    for (Perceptron<Real>* perceptron : {&weights.encoder, &weights.predictor, &weights.decoder}) {
        for (Linear<Real>* layer : {&perceptron->first, &perceptron->second}) {
            const double bound = 1.0 / std::sqrt(static_cast<double>(layer->inputs));
            for (std::vector<Real>* values : {&layer->weight, &layer->bias}) {
                for (Real& value : *values) {
                    value = static_cast<Real>((2.0 * random.unit() - 1.0) * bound);
                }
            }
        }
    }
    return weights;
}

/// A stream to learn from: its frames, and for each how far the image was displaced since the
/// frame before, in columns. `columns` is empty when nothing told how the probe moved.
struct Stream {
    std::vector<Frame> frames;
    std::vector<double> columns;

    /// How the probe moved around frame `last`, for a model that predicts the frame after it.
    [[nodiscard]] ImageMotion motionAt(std::size_t last) const noexcept {
        return columns.empty() ? ImageMotion{} : ImageMotion{.toLast = columns[last], .toNext = columns[last + 1]};
    }
};

/// Adds to a batch the sample made of three frames that follow each other. `later` is the frames
/// after them, as many for every sample of a batch; the prediction of the sample is carried over
/// them in the latent space when `carried` says so, which asks that the probe did not move
/// between `following` and the last of them: a latent cannot be displaced as a frame is. `filter` is the weights of the
/// filter a model starts from, when it does (`Weights::filter`).
template <std::floating_point Real>
void addSample(Batch<Real>& batch, const Shape& shape, std::span<const float> filter, const Frame& previous, const Frame& last, const Frame& following, ImageMotion motion,
               std::span<const Frame> later = {}, bool carried = false) {
    const std::size_t width = last.geometry().width;
    const std::size_t across = width / shape.patch;
    const std::size_t height = last.geometry().height;
    const std::size_t down = height / shape.patch;
    batch.patches = across * down;
    // A pixel of a margin outside the frame is the nearest of its edge.
    const auto rowsWith = [&](const Frame& frame, std::size_t margin, std::vector<Real>& into) {
        const auto within = [margin](std::size_t at, std::size_t size) { return at < margin ? 0 : std::min(at - margin, size - 1); };
        const auto pixels = frame.pixels();
        for (std::size_t py = 0; py < down; ++py) {
            for (std::size_t px = 0; px < across; ++px) {
                for (std::size_t y = 0; y < shape.patch + 2 * margin; ++y) {
                    for (std::size_t x = 0; x < shape.patch + 2 * margin; ++x) {
                        into.push_back(static_cast<Real>(pixels[within(py * shape.patch + y, height) * width + within(px * shape.patch + x, width)]));
                    }
                }
            }
        }
    };
    const auto rowsOf = [&](const Frame& frame, std::vector<Real>& into) { rowsWith(frame, shape.margin, into); };
    if (shape.actions) {
        // The frames as the model displaces them, and the row it is given.
        const Frame before = shiftedAcross(previous, motion.toLast + motion.toNext);
        const Frame current = shiftedAcross(last, motion.toNext);
        rowsOf(before, batch.previous);
        rowsOf(current, batch.last);
        if (shape.filter) {
            rowsWith(filtered<float>(current, before, filter), 0, batch.start);
        }
        for (const float told : PatchPredictor::featuresOf(motion)) {
            batch.told.push_back(static_cast<Real>(told));
        }
    } else {
        rowsOf(previous, batch.previous);
        rowsOf(last, batch.last);
    }
    rowsOf(following, batch.following);
    batch.further = later.size();
    for (const Frame& frame : later) {
        rowsOf(frame, batch.later);
    }
    if (!later.empty()) {
        batch.carried.push_back(carried ? 1 : 0);
        if (shape.actions) {
            // At the second step the frame before is the last one, displaced as it was; nothing moves after.
            for (const float told : PatchPredictor::featuresOf({.toLast = motion.toNext, .toNext = 0.0})) {
                batch.toldLater.push_back(static_cast<Real>(told));
            }
        }
    }
    ++batch.samples;
}

/// The frames the weights predict after two frames, one step and then `steps - 1` more carried in
/// the latent space, as the model of the workshop would (`PatchPredictor::ahead`): the changes
/// the decoder gives are added one after the other to the last frame, and each sum is clamped;
/// or, from a filter, each to what the filter makes of the two frames before.
template <std::floating_point Real>
[[nodiscard]] std::vector<Frame> predictedAhead(const Weights<Real>& weights, const Frame& previous, const Frame& last, std::size_t steps,
                                                ImageMotion motion = {}) {
    if (steps == 0) {
        return {};
    }
    Batch<Real> batch;
    const std::vector<Frame> later(steps - 1, last);
    addSample(batch, weights.shape, weights.filter, previous, last, last, motion, later, true);
    const ReadyWeights<Real> ready{weights};
    const SamplePass<Real> pass = forward(ready, batch, 0);
    const std::vector<FurtherStep<Real>> further =
        carriedOn<Real>(ready, pass, batch.patches, steps - 1,
                        weights.shape.actions && steps > 1 ? std::span<const Real>{batch.toldLater.data(), PatchPredictor::motionFeatures} : std::span<const Real>{});
    const std::size_t patch = weights.shape.patch;
    const std::size_t width = last.geometry().width;
    const std::size_t across = width / patch;
    const std::size_t down = last.geometry().height / patch;
    std::vector<Real> changed = startOf(weights.shape, batch, 0); // what the first change is added to, and every change so far
    std::vector<Frame> frames;
    frames.reserve(steps);
    for (std::size_t step = 0; step < steps; ++step) {
        const std::vector<Real>& change = step == 0 ? pass.decoded.output : further[step - 1].decoded.output;
        if (step != 0 && weights.shape.filter) {
            const Frame start = filtered<float>(frames[step - 1], step == 1 ? shiftedAcross(last, motion.toNext) : frames[step - 2], weights.filter);
            const auto from = start.pixels();
            for (std::size_t at = 0; at < changed.size(); ++at) {
                const std::size_t inPatch = at % (patch * patch);
                const std::size_t of = at / (patch * patch);
                changed[at] = static_cast<Real>(from[(of / across * patch + inPatch / patch) * width + of % across * patch + inPatch % patch]);
            }
        }
        Frame frame = last;
        const auto pixels = frame.pixels();
        for (std::size_t py = 0; py < down; ++py) {
            for (std::size_t px = 0; px < across; ++px) {
                for (std::size_t y = 0; y < patch; ++y) {
                    for (std::size_t x = 0; x < patch; ++x) {
                        const std::size_t at = (py * across + px) * patch * patch + y * patch + x;
                        changed[at] += change[at];
                        pixels[(py * patch + y) * width + px * patch + x] =
                            static_cast<float>(std::clamp(changed[at], static_cast<Real>(0), static_cast<Real>(1)));
                    }
                }
            }
        }
        frames.push_back(std::move(frame));
    }
    return frames;
}

/// The frame the weights predict after two frames, as the model of the workshop would.
template <std::floating_point Real>
[[nodiscard]] Frame predictedFrame(const Weights<Real>& weights, const Frame& previous, const Frame& last, ImageMotion motion = {}) {
    Batch<Real> batch;
    addSample(batch, weights.shape, weights.filter, previous, last, last, motion);
    const std::vector<Real> rows = predictedPatches(weights, batch);
    Frame result = last;
    const std::size_t patch = weights.shape.patch;
    const std::size_t width = last.geometry().width;
    const std::size_t across = width / patch;
    const std::size_t down = last.geometry().height / patch;
    const auto pixels = result.pixels();
    for (std::size_t py = 0; py < down; ++py) {
        for (std::size_t px = 0; px < across; ++px) {
            for (std::size_t y = 0; y < patch; ++y) {
                for (std::size_t x = 0; x < patch; ++x) {
                    pixels[(py * patch + y) * width + px * patch + x] = static_cast<float>(rows[(py * across + px) * patch * patch + y * patch + x]);
                }
            }
        }
    }
    return result;
}

/// The latents of a step as the trainer computes them, one row for each patch.
template <std::floating_point Real>
struct StepLatents {
    std::vector<Real> before;    ///< What the encoder gives of the frame before the last.
    std::vector<Real> ofLast;    ///< And of the last frame.
    std::vector<Real> predicted; ///< What the predictor gives for the frame to come.
};

/// The latents the weights give for two frames, as the model of the workshop would.
template <std::floating_point Real>
[[nodiscard]] StepLatents<Real> stepLatents(const Weights<Real>& weights, const Frame& previous, const Frame& last, ImageMotion motion = {}) {
    Batch<Real> batch;
    addSample(batch, weights.shape, weights.filter, previous, last, last, motion);
    SamplePass<Real> pass = forward(ReadyWeights<Real>{weights}, batch, 0);
    return {.before = std::move(pass.before.output), .ofLast = std::move(pass.current.output), .predicted = std::move(pass.predicted.output)};
}

/// How a training is run.
struct Config {
    Shape shape{};
    std::uint64_t steps{6000};
    std::size_t batch{16};
    std::uint64_t seed{1};
    unsigned workers{1};
    double rate{1e-3};      ///< At the first step; it follows half a cosine down to 0 at the last.
    double decay{1e-4};     ///< Of the weights, at each step.
    double targetKeeps{0.99}; ///< What the slow copy of the encoder keeps of itself at each step.
    /// The frames ahead a prediction is trained on: 1, the next frame, as every version up to the
    /// sixth; more, the frames after it too, each predicted in the latent space from the latent
    /// predicted before it, where the probe does not move after the next frame.
    std::size_t latentSteps{1};
};

/// What a model scores on a stream, with the references of its kind.
struct Measured {
    std::uint64_t frames{0};  ///< Frames scored.
    double learned{0.0};      ///< The mean squared error of the model.
    double persistence{0.0};  ///< Of repeating the last frame.
    double shifted{0.0};      ///< Of the last frame displaced as the probe moved: persistence again when nothing told it.
};

/// The mean squared error of the weights on every frame of a stream that has two before it.
template <std::floating_point Real>
[[nodiscard]] Measured measure(const Weights<Real>& weights, const Stream& stream, unsigned workers = 1) {
    if (stream.frames.size() < 3) {
        return {};
    }
    const std::size_t count = stream.frames.size() - 2;
    std::vector<std::array<double, 3>> each(count);
    forEach(count, workers, [&](std::size_t index) {
        const Frame& previous = stream.frames[index];
        const Frame& last = stream.frames[index + 1];
        const Frame& following = stream.frames[index + 2];
        const ImageMotion motion = stream.motionAt(index + 1);
        const Frame predicted = predictedFrame(weights, previous, last, motion);
        const Frame displaced = shiftedAcross(last, motion.toNext);
        const auto against = [&](const Frame& frame) {
            double sum = 0.0;
            const auto a = frame.pixels();
            const auto b = following.pixels();
            for (std::size_t i = 0; i < a.size(); ++i) {
                const double difference = static_cast<double>(a[i]) - static_cast<double>(b[i]);
                sum += difference * difference;
            }
            return sum / static_cast<double>(a.size());
        };
        each[index] = {against(predicted), against(last), against(displaced)};
    });
    Measured measured{.frames = count};
    for (const auto& [learned, persistence, shifted] : each) {
        measured.learned += learned;
        measured.persistence += persistence;
        measured.shifted += shifted;
    }
    measured.learned /= static_cast<double>(count);
    measured.persistence /= static_cast<double>(count);
    measured.shifted /= static_cast<double>(count);
    return measured;
}

/// Whether a model of this shape can be trained or measured on a stream: three frames at least,
/// all of one geometry whose sides are multiples of the patch, and a displacement for each frame
/// or for none. Fails with InvalidArgument and the reason.
[[nodiscard]] Result<void> fits(const Shape& shape, const Stream& stream) {
    if (shape.filter && !shape.actions) {
        return fail(ErrorCode::InvalidArgument, "a model that starts from a filter is told the motion of the probe");
    }
    if (shape.margin > shape.patch || (shape.margin != 0 && !shape.actions)) {
        return fail(ErrorCode::InvalidArgument, "a margin is at most the side of a patch, and is of a model that is told the motion of the probe");
    }
    if (stream.frames.size() < 3) {
        return fail(ErrorCode::InvalidArgument, "a stream to learn from or to measure on has three frames at least");
    }
    const FrameGeometry geometry = stream.frames.front().geometry();
    if (shape.patch == 0 || geometry.width % shape.patch != 0 || geometry.height % shape.patch != 0) {
        return fail(ErrorCode::InvalidArgument,
                    std::format("the patch predictor needs sides that are multiples of {}, not {}x{}", shape.patch, geometry.width, geometry.height));
    }
    if (std::ranges::any_of(stream.frames, [&](const Frame& frame) { return frame.geometry() != geometry; })) {
        return fail(ErrorCode::InvalidArgument, "the frames of a stream do not all have the same geometry");
    }
    if (!stream.columns.empty() && stream.columns.size() != stream.frames.size()) {
        return fail(ErrorCode::InvalidArgument, "a stream that tells how the probe moved tells it for each of its frames");
    }
    return {};
}

/// The weights of the filter that does best on streams, by least squares: each next frame from the two before it as a model
/// told the motion displaces them. A number of pixels of every frame are looked at, the same for the same streams, and the
/// streams are added in their order: the result does not depend on `workers`. Fails with InvalidArgument on a stream that
/// cannot be learned from (`fits`).
[[nodiscard]] Result<std::vector<float>> fittedFilter(std::span<const Stream> streams, unsigned workers = 1) {
    for (const Stream& stream : streams) {
        if (const auto fit = fits({.patch = 1, .actions = true, .filter = true}, stream); !fit) {
            return std::unexpected(fit.error());
        }
    }
    constexpr std::size_t pixelsOfAFrame = 1024;
    std::vector<FilterFit> each(streams.size());
    forEach(streams.size(), workers, [&](std::size_t index) {
        const Stream& stream = streams[index];
        for (std::size_t last = 1; last + 1 < stream.frames.size(); ++last) {
            const ImageMotion motion = stream.motionAt(last);
            each[index].learnFrom(shiftedAcross(stream.frames[last - 1], motion.toLast + motion.toNext), shiftedAcross(stream.frames[last], motion.toNext),
                                  stream.frames[last + 1], pixelsOfAFrame);
        }
    });
    FilterFit all;
    for (const FilterFit& fit : each) {
        all.add(fit);
    }
    const auto solved = all.solved();
    if (!solved) {
        return fail(ErrorCode::InvalidArgument, "no filter can be fitted on these streams");
    }
    return std::vector<float>{std::from_range, *solved | std::views::transform([](double weight) { return static_cast<float>(weight); })};
}

/// A training in progress: `step` after `step`, the same for a seed on any machine and any number
/// of threads.
class Training {
public:
    /// `streams` must outlive the training. Fails with InvalidArgument when a stream does not fit
    /// the model (`fits`), or when the streams do not all have the same geometry: the samples of
    /// a batch are drawn from all of them and have to be of one size.
    [[nodiscard]] static Result<Training> create(const Config& config, std::span<const Stream> streams) {
        if (streams.empty() || config.batch == 0 || config.steps == 0) {
            return fail(ErrorCode::InvalidArgument, "a training needs a stream, a batch and a number of steps");
        }
        if (config.latentSteps == 0 || config.latentSteps > 16) {
            return fail(ErrorCode::InvalidArgument, "a prediction is trained over 1 to 16 frames ahead");
        }
        // Further ahead such a model applies its filter to frames it predicted, and the loss does not go through that.
        if (config.latentSteps > 1 && config.shape.filter) {
            return fail(ErrorCode::InvalidArgument, "a model that starts from a filter is trained on the next frame only");
        }
        for (const Stream& stream : streams) {
            if (const auto fit = fits(config.shape, stream); !fit) {
                return std::unexpected(fit.error());
            }
            if (stream.frames.size() < config.latentSteps + 2) {
                return fail(ErrorCode::InvalidArgument, std::format("a stream to learn {} frames ahead from has {} frames at least", config.latentSteps,
                                                                    config.latentSteps + 2));
            }
            if (stream.frames.front().geometry() != streams.front().frames.front().geometry()) {
                return fail(ErrorCode::InvalidArgument, std::format("the streams of a training have one geometry: {}x{} and {}x{} cannot be learned from together",
                                                                    streams.front().frames.front().geometry().width,
                                                                    streams.front().frames.front().geometry().height,
                                                                    stream.frames.front().geometry().width, stream.frames.front().geometry().height));
            }
        }
        Training training{config, streams};
        if (config.shape.filter) {
            auto filter = fittedFilter(streams, config.workers);
            if (!filter) {
                return std::unexpected(filter.error());
            }
            training.weights_.filter = std::move(*filter);
        }
        return training;
    }

    /// One step: a batch is drawn, the weights follow its gradient, and the slow copy of the
    /// encoder follows the encoder. Gives the loss of the batch before the weights moved.
    Losses step() {
        Batch<float> batch;
        for (std::size_t sample = 0; sample < config_.batch; ++sample) {
            const Stream& stream = streams_[random_.below(streams_.size())];
            const std::size_t further = config_.latentSteps - 1;
            const std::size_t last = 1 + random_.below(stream.frames.size() - 2 - further);
            // A prediction is carried over the frames after the next where the probe did not move between them.
            const std::span<const Frame> later{stream.frames.data() + last + 2, further};
            const bool carried = further != 0 && (stream.columns.empty() ||
                                                  std::ranges::all_of(std::span{stream.columns}.subspan(last + 2, further), [](double moved) { return moved == 0.0; }));
            addSample(batch, config_.shape, weights_.filter, stream.frames[last - 1], stream.frames[last], stream.frames[last + 1], stream.motionAt(last), later, carried);
            if (sample == 0) {
                drawn_ = Drawn{.stream = &stream, .last = last};
            }
        }
        Weights<float> gradient;
        const Losses losses = lossOf(weights_, target_, batch, &gradient, config_.workers);
        const double along = static_cast<double>(done_) / static_cast<double>(config_.steps);
        optimiser_.step(weights_, gradient, static_cast<float>(0.5 * config_.rate * (1.0 + std::cos(std::numbers::pi * along))));
        const auto keeps = static_cast<float>(config_.targetKeeps);
        const auto follow = [&](std::vector<float>& slow, const std::vector<float>& fast) {
            for (std::size_t i = 0; i < slow.size(); ++i) {
                slow[i] = keeps * slow[i] + (1.0F - keeps) * fast[i];
            }
        };
        follow(target_.first.weight, weights_.encoder.first.weight);
        follow(target_.first.bias, weights_.encoder.first.bias);
        follow(target_.second.weight, weights_.encoder.second.weight);
        follow(target_.second.bias, weights_.encoder.second.bias);
        ++done_;
        return losses;
    }

    [[nodiscard]] const Weights<float>& weights() const noexcept { return weights_; }
    [[nodiscard]] std::uint64_t stepsDone() const noexcept { return done_; }

    /// A sample as it was drawn: its stream, and the place in it of the second of its frames.
    struct Drawn {
        const Stream* stream{nullptr};
        std::size_t last{0};
    };
    /// The first sample of the batch of the last step: what went in, for whoever shows it.
    /// Nothing before the first step.
    [[nodiscard]] const std::optional<Drawn>& firstOfLastBatch() const noexcept { return drawn_; }
    [[nodiscard]] const Config& config() const noexcept { return config_; }

private:
    Training(const Config& config, std::span<const Stream> streams)
        : config_{config}, streams_{streams}, random_{config.seed}, weights_{started<float>(config.shape, random_)}, target_{weights_.encoder},
          optimiser_{config.shape, static_cast<float>(config.decay)} {}

    Config config_;
    std::span<const Stream> streams_;
    Random random_;
    Weights<float> weights_;
    Perceptron<float> target_;
    AdamW<float> optimiser_;
    std::uint64_t done_{0};
    std::optional<Drawn> drawn_;
};

} // namespace worldbolt::training
