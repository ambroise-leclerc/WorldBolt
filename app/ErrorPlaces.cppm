// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - where the error of a model is
// Role: a mean squared error says how much and not where. A patch predictor sees each patch alone, so a pixel at the
//       edge of a patch is predicted without half of what is around it: this gives the error by how far a pixel is
//       from the edge of its patch, beside the references, which have no patch and so say what the image itself does.

export module worldbolt.app.errorplaces;

import std;
import worldbolt.core;
import worldbolt.sinks;
import worldbolt.models.learned;
import worldbolt.compute.backend;
import worldbolt.app.options;
import worldbolt.app.run;

export namespace worldbolt::app {

/// Adds up the squared error of each step by how far a pixel is from the edge of its patch: 0 on the edge.
class PlacedErrorSink final : public Sink {
public:
    /// Frames before `from` are not scored, for models that need another number of frames to begin to be compared on the same.
    explicit PlacedErrorSink(std::size_t patch, std::uint64_t from = 0) : patch_{patch}, from_{from}, sums_((patch + 1) / 2, 0.0), counts_((patch + 1) / 2, 0) {}

    [[nodiscard]] Result<void> consume(const Step& step) override {
        const std::uint64_t at = seen_++;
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
        frames_ += other.frames_;
    }
    [[nodiscard]] std::size_t places() const noexcept { return sums_.size(); }
    [[nodiscard]] std::uint64_t frames() const noexcept { return frames_; }

private:
    std::size_t patch_;
    std::uint64_t from_;
    std::vector<double> sums_;
    std::vector<std::uint64_t> counts_;
    std::uint64_t seen_{0};
    std::uint64_t frames_{0};
};

/// Where the error of several models is, each on the same frames of the same recordings.
struct PlacedErrors {
    struct OfOne {
        std::string name{};
        std::vector<double> fromEdge{}; ///< The error of the pixels so far from the edge of their patch, over every frame of every recording.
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
        placed.frames = all.frames();
    }
    return placed;
}

/// The same in words: each error, and what part it is of persistence on the same pixels.
[[nodiscard]] std::string placedErrorsInWords(const PlacedErrors& placed) {
    std::string said = std::format("where       mean squared error by how far a pixel is from the edge of its patch of {0} x {0}, over {1} frames; in brackets, the part it is of persistence there\n", placed.patch, placed.frames);
    std::string heading = std::format("  {:<34}", "pixels from the edge");
    for (std::size_t place = 0; place < (placed.patch + 1) / 2; ++place) {
        heading += std::format(" {:>16}", place);
    }
    said += heading + '\n';
    for (const PlacedErrors::OfOne& model : placed.models) {
        std::string line = std::format("  {:<34}", model.name);
        for (std::size_t place = 0; place < model.fromEdge.size(); ++place) {
            const double persistence = placed.models.front().fromEdge[place];
            line += std::format(" {:>16}", persistence > 0.0 ? std::format("{:.6f} ({:.2f})", model.fromEdge[place], model.fromEdge[place] / persistence) : std::format("{:.6f}", model.fromEdge[place]));
        }
        said += line + '\n';
    }
    return said;
}

} // namespace worldbolt::app
