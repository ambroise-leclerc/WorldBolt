// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - where the error of a model is
// Role: a mean squared error says how much and not where. A patch predictor sees each patch alone, so a pixel at the
//       edge of a patch is predicted without half of what is around it: this gives the error by how far a pixel is
//       from the edge of its patch, beside the references, which have no patch and so say what the image itself does;
//       and by how much the image changed around a pixel, which tells averaging the noise from following a change.

export module worldbolt.app.errorplaces;

import std;
import worldbolt.core;
import worldbolt.sinks;
import worldbolt.models.learned;
import worldbolt.compute.backend;
import worldbolt.app.options;
import worldbolt.app.run;

export namespace worldbolt::app {

/// How much an image changed around each pixel since the one before: the magnitude of the mean, over the 5 x 5 pixels
/// around it, of what each gained. The noise of one pixel is worth a fifth of itself in it, a change of the scene all of itself.
[[nodiscard]] std::vector<float> changeAround(const Frame& now, const Frame& before) {
    constexpr std::size_t reach = 2;
    const auto [width, height] = now.geometry();
    const std::size_t stride = static_cast<std::size_t>(width) + 1;
    std::vector<double> summed(stride * (static_cast<std::size_t>(height) + 1), 0.0); // of every pixel above and to the left
    const auto to = now.pixels();
    const auto from = before.pixels();
    for (std::size_t y = 0; y < height; ++y) {
        double along = 0.0;
        for (std::size_t x = 0; x < width; ++x) {
            along += static_cast<double>(to[y * width + x]) - static_cast<double>(from[y * width + x]);
            summed[(y + 1) * stride + x + 1] = summed[y * stride + x + 1] + along;
        }
    }
    std::vector<float> change(now.geometry().pixelCount());
    for (std::size_t y = 0; y < height; ++y) {
        const std::size_t top = y - std::min(y, reach);
        const std::size_t bottom = std::min<std::size_t>(y + reach + 1, height);
        for (std::size_t x = 0; x < width; ++x) {
            const std::size_t left = x - std::min(x, reach);
            const std::size_t right = std::min<std::size_t>(x + reach + 1, width);
            const double sum = summed[bottom * stride + right] - summed[top * stride + right] - summed[bottom * stride + left] + summed[top * stride + left];
            change[y * width + x] = static_cast<float>(std::abs(sum) / static_cast<double>((bottom - top) * (right - left)));
        }
    }
    return change;
}

/// Adds up the squared error of each step by how far a pixel is from the edge of its patch, 0 on the edge, and by the
/// quarter of its frame it is in when the pixels are put in the order of how much the image changed around them.
class PlacedErrorSink final : public Sink {
public:
    static constexpr std::size_t quarters = 4;

    /// Frames before `from` are not scored, for models that need another number of frames to begin to be compared on the same.
    explicit PlacedErrorSink(std::size_t patch, std::uint64_t from = 0) : patch_{patch}, from_{from}, sums_((patch + 1) / 2, 0.0), counts_((patch + 1) / 2, 0) {}

    [[nodiscard]] Result<void> consume(const Step& step) override {
        const std::uint64_t at = seen_++;
        const std::optional<Frame> before = std::exchange(before_, step.observed);
        if (step.predicted == nullptr || at < from_) {
            return {};
        }
        const FrameGeometry geometry = step.observed.geometry();
        if (step.predicted->geometry() != geometry) {
            return fail(ErrorCode::ShapeMismatch, "the predicted frame is not of the size of the observed one");
        }
        const auto observed = step.observed.pixels();
        const auto predicted = step.predicted->pixels();
        const auto toEdge = [&](std::size_t along) { return std::min(along % patch_, patch_ - 1 - along % patch_); };
        for (std::size_t y = 0; y < geometry.height; ++y) {
            for (std::size_t x = 0; x < geometry.width; ++x) {
                const double apart = static_cast<double>(observed[y * geometry.width + x]) - static_cast<double>(predicted[y * geometry.width + x]);
                const std::size_t place = std::min(toEdge(x), toEdge(y));
                sums_[place] += apart * apart;
                ++counts_[place];
            }
        }
        if (before && before->geometry() == geometry) {
            const std::vector<float> change = changeAround(step.observed, *before);
            std::vector<std::uint32_t> order(change.size());
            std::ranges::iota(order, 0U);
            std::ranges::sort(order, [&](std::uint32_t a, std::uint32_t b) { return std::pair{change[a], a} < std::pair{change[b], b}; });
            for (std::size_t rank = 0; rank < order.size(); ++rank) {
                const std::size_t quarter = rank * quarters / order.size();
                const double apart = static_cast<double>(observed[order[rank]]) - static_cast<double>(predicted[order[rank]]);
                changedSums_[quarter] += apart * apart;
                ++changedCounts_[quarter];
            }
        }
        ++frames_;
        return {};
    }

    /// The mean squared error of the pixels so far from the edge of their patch.
    [[nodiscard]] double errorAt(std::size_t fromEdge) const { return counts_[fromEdge] == 0 ? 0.0 : sums_[fromEdge] / static_cast<double>(counts_[fromEdge]); }
    /// Takes what another scored as if this one had: a mean over both is over their pixels, not over their two means.
    void add(const PlacedErrorSink& other) {
        for (std::size_t place = 0; place < sums_.size(); ++place) {
            sums_[place] += other.sums_.at(place);
            counts_[place] += other.counts_.at(place);
        }
        for (std::size_t quarter = 0; quarter < quarters; ++quarter) {
            changedSums_[quarter] += other.changedSums_[quarter];
            changedCounts_[quarter] += other.changedCounts_[quarter];
        }
        frames_ += other.frames_;
    }
    /// The mean squared error of the pixels of a quarter: 0 where the image changed least around them, 3 where it changed most.
    [[nodiscard]] double errorWhereChanged(std::size_t quarter) const { return changedCounts_[quarter] == 0 ? 0.0 : changedSums_[quarter] / static_cast<double>(changedCounts_[quarter]); }
    [[nodiscard]] std::size_t places() const noexcept { return sums_.size(); }
    [[nodiscard]] std::uint64_t frames() const noexcept { return frames_; }

private:
    std::size_t patch_;
    std::uint64_t from_;
    std::vector<double> sums_;
    std::vector<std::uint64_t> counts_;
    std::array<double, quarters> changedSums_{};
    std::array<std::uint64_t, quarters> changedCounts_{};
    std::optional<Frame> before_;
    std::uint64_t seen_{0};
    std::uint64_t frames_{0};
};

/// Where the error of several models is, each on the same frames of the same recordings.
struct PlacedErrors {
    struct OfOne {
        std::string name{};
        std::vector<double> fromEdge{}; ///< The error of the pixels so far from the edge of their patch, over every frame of every recording.
        std::vector<double> whereChanged{}; ///< The error by quarter of each frame, from where the image changed least.
    };
    std::size_t patch{0};
    std::uint64_t frames{0};     ///< Scored, over the recordings: the same for each.
    std::vector<OfOne> models{}; ///< Persistence, the fitted filter, then each weights file.
};

/// Replays each recording, with the actions it carries, to persistence, to the fitted filter and to each weights file on the reference
/// backend. The recordings are replayed on several threads: the figures do not depend on how many.
[[nodiscard]] Result<PlacedErrors> placeErrors(std::span<const std::filesystem::path> weights, std::span<const std::filesystem::path> recordings, unsigned workers) {
    if (weights.empty() || recordings.empty()) {
        return fail(ErrorCode::InvalidArgument, "where the error of weights is takes one weights file and one recording at least");
    }
    PlacedErrors placed;
    placed.models.push_back({.name = "persistence"});
    placed.models.push_back({.name = "fitted filter"});
    for (const std::filesystem::path& file : weights) {
        const auto read = PatchPredictor::load(file, std::make_shared<compute::ReferenceBackend>());
        if (!read) {
            return std::unexpected(read.error());
        }
        const std::size_t patch = (*read)->patch();
        if (placed.patch != 0 && patch != placed.patch) {
            return fail(ErrorCode::InvalidArgument, std::format("'{}' cuts frames in patches of {} and another file in patches of {}: one place is not the same in both", file.string(), patch, placed.patch));
        }
        placed.patch = patch;
        placed.models.push_back({.name = file.filename().string()});
    }
    struct Measured {
        explicit Measured(std::size_t patch) : sink{patch, 2} {} // a learned model predicts from two frames: the others are scored from there too
        PlacedErrorSink sink;
        std::optional<Error> error{};
    };
    const std::size_t models = placed.models.size();
    std::deque<Measured> measured; // a sink stays where it is
    for (std::size_t job = 0; job < models * recordings.size(); ++job) {
        measured.emplace_back(placed.patch);
    }
    const auto one = [&](std::size_t job) -> Result<void> {
        const std::size_t model = job % models;
        Options options;
        options.source = SourceKind::Replay;
        options.input = recordings[job / models];
        options.frames = 0;
        options.model = model == 0 ? ModelKind::Persistence : model == 1 ? ModelKind::Filter : ModelKind::Learned;
        options.backend = BackendKind::Reference;
        if (model > 1) {
            options.weights = weights[model - 2];
        }
        auto run = prepareRun(options, nullptr);
        if (!run) {
            return std::unexpected(run.error());
        }
        (*run)->session->attach(measured[job].sink);
        if (const auto driven = drive(**run, 0); !driven) {
            return std::unexpected(driven.error());
        }
        if (measured[job].sink.frames() == 0) {
            return fail(ErrorCode::InvalidArgument, "it holds no frame a prediction was scored on");
        }
        return {};
    };
    {
        std::atomic<std::size_t> next{0};
        std::vector<std::jthread> running;
        for (unsigned thread = 0; thread < std::max(1U, std::min(workers, static_cast<unsigned>(measured.size()))); ++thread) {
            running.emplace_back([&] {
                for (std::size_t job = next.fetch_add(1); job < measured.size(); job = next.fetch_add(1)) {
                    if (const auto done = one(job); !done) {
                        measured[job].error = done.error();
                    }
                }
            });
        }
    }
    for (std::size_t job = 0; job < measured.size(); ++job) {
        if (measured[job].error) {
            return fail(measured[job].error->code, std::format("'{}': {}", recordings[job / models].string(), measured[job].error->message));
        }
    }
    for (std::size_t model = 0; model < models; ++model) {
        PlacedErrorSink all{placed.patch};
        for (std::size_t recording = 0; recording < recordings.size(); ++recording) {
            all.add(measured[recording * models + model].sink);
        }
        for (std::size_t place = 0; place < all.places(); ++place) {
            placed.models[model].fromEdge.push_back(all.errorAt(place));
        }
        for (std::size_t quarter = 0; quarter < PlacedErrorSink::quarters; ++quarter) {
            placed.models[model].whereChanged.push_back(all.errorWhereChanged(quarter));
        }
        placed.frames = all.frames();
    }
    return placed;
}

/// The same in words: each error, and what part it is of persistence on the same pixels.
[[nodiscard]] std::string placedErrorsInWords(const PlacedErrors& placed) {
    std::string said = std::format("where       mean squared error by how far a pixel is from the edge of its patch of {0} x {0}, over {1} frames; in brackets, the part it is of persistence there\n", placed.patch, placed.frames);
    const auto table = [&](std::string_view title, const std::vector<std::string>& columns, std::vector<double> PlacedErrors::OfOne::*figures) {
        said += std::format("  {:<34}", title);
        for (const std::string& column : columns) {
            said += std::format(" {:>16}", column);
        }
        said += '\n';
        for (const PlacedErrors::OfOne& model : placed.models) {
            said += std::format("  {:<34}", model.name);
            for (std::size_t place = 0; place < (model.*figures).size(); ++place) {
                const double persistence = (placed.models.front().*figures)[place];
                const double error = (model.*figures)[place];
                said += std::format(" {:>16}", persistence > 0.0 ? std::format("{:.6f} ({:.2f})", error, error / persistence) : std::format("{:.6f}", error));
            }
            said += '\n';
        }
    };
    std::vector<std::string> places;
    for (std::size_t place = 0; place < (placed.patch + 1) / 2; ++place) {
        places.push_back(std::to_string(place));
    }
    table("pixels from the edge", places, &PlacedErrors::OfOne::fromEdge);
    said += "and by quarter of each frame, its pixels in the order of how much the image changed around them, a mean over 5 x 5 pixels\n";
    table("the image changed", {"least", "less", "more", "most"}, &PlacedErrors::OfOne::whereChanged);
    return said;
}

} // namespace worldbolt::app
