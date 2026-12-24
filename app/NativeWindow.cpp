// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - the native window (ADR-017)
// Role: the window. A window of WebFront's Linux adapter (GTK 4, a WebKitGTK view) shows a scene
//       under or beside a page; a second window can be opened for the source of the scene. Each
//       window is given images by a thread of its own. Asked to, it prints at the end what giving
//       them cost: the four measures of the trial of ADR-017, whether the import of the adapter's
//       images is validated, whether the display qualifies for the page over the scene, at what
//       rate images are given, what a detached window costs.
//
// Compiled without C++ modules: GCC 16.1 fails with an internal error on WebFront's dependencies
// when module support is on (ADR-004). Do not import anything here.

#include "NativeWindow.hpp"

#include <webfront/components/graphics/Desktop.hpp>
#include <webfront/frontend/Action.hpp>
#include <webfront/frontend/WebKitGTKSurface.hpp>
#include <webfront/WebFront.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <sstream>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <future>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <stop_token>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <vector>

#include "WindowPage.hpp"

namespace worldbolt::app::window {

namespace {

namespace gfx = webfront::graphics;
namespace gtk = webfront::frontend::gtksurface;
using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;

/// A frontend that only serves: the windows are the trial's, and each page is loaded by the web
/// view a session mounts.
struct ServerOnly {
    static constexpr webfront::frontend::Action action = webfront::frontend::Action::keepServerRunning;
    static void initialize() {}
    static void open(std::string_view, std::string_view) {}
    static void launch(std::string_view, std::string_view port, std::string_view) {
        const std::scoped_lock lock{mutex};
        bound = std::string{port};
    }
    static std::string port() {
        const std::scoped_lock lock{mutex};
        return bound;
    }
    static inline std::mutex mutex;
    static inline std::string bound;
};
using App = webfront::WebFrontWithFrontend<ServerOnly>;

/// The order of the fields is the contract with app/ui/window.js. Rows travel as lines: a label,
/// its value, and 1 when the row is a detail, with a tabulation between them.

/// origin of the data, "over" or "beside", heading of the panel, a note, the rows that do not change
using WireDescription = std::tuple<std::string, std::string, std::string, std::string, std::string>;
/// the rows that change, the captions of the scene, the controls, the charts, the views that float over the scene
using WireFigures = std::tuple<std::string, std::string, std::string, std::string, std::string>;
/// done, and the reason when it was not
using WireOutcome = std::tuple<bool, std::string>;

/// A text on one line, without the character that separates the fields.
std::string plain(std::string text) {
    std::ranges::replace(text, '\t', ' ');
    std::ranges::replace(text, '\n', ' ');
    return text;
}

std::string lines(const std::vector<Row>& rows) {
    std::string text;
    for (const Row& row : rows) {
        text += plain(row.label) + '\t' + plain(row.value) + '\t' + (row.detail ? '1' : '0') + '\n';
    }
    return text;
}

/// A control is a line: its name, its words, the answer in force, 1 when it can be used, and its
/// choices, each a value and its words joined by '=', with '|' between them.
std::string lines(const std::vector<Caption>& captions);

/// A view that floats is several lines, each starting with what it is and with the name of the
/// view: "I", its title and its note; then "C" and a caption, and "R" and a row, for each of its own.
std::string lines(const std::vector<Inset>& insets) {
    std::string text;
    for (const Inset& inset : insets) {
        const std::string id = plain(inset.id);
        text += "I\t" + id + '\t' + plain(inset.title) + '\t' + plain(inset.note) + '\n';
        std::istringstream captions{lines(inset.captions)};
        for (std::string caption; std::getline(captions, caption);) {
            text += "C\t" + id + '\t' + caption + '\n';
        }
        for (const Row& row : inset.rows) {
            text += "R\t" + id + '\t' + plain(row.label) + '\t' + plain(row.value) + '\n';
        }
    }
    return text;
}

std::string lines(const std::vector<Control>& controls) {
    const auto word = [](std::string text) {
        text = plain(std::move(text));
        std::ranges::replace(text, '|', ' ');
        std::ranges::replace(text, '=', ' ');
        return text;
    };
    std::string text;
    for (const Control& control : controls) {
        text += word(control.id) + '\t' + plain(control.label) + '\t' + word(control.value) + '\t' + (control.enabled ? '1' : '0') + '\t';
        for (std::size_t i = 0; i < control.choices.size(); ++i) {
            text += (i == 0 ? "" : "|") + word(control.choices[i].value) + '=' + word(control.choices[i].label);
        }
        text += '\n';
    }
    return text;
}

/// A chart is a line: its title, what its top, its bottom and its width are worth, and its points.
std::string lines(const std::vector<Chart>& charts) {
    std::string text;
    for (const Chart& chart : charts) {
        text += plain(chart.title) + '\t' + plain(chart.top) + '\t' + plain(chart.bottom) + '\t' + plain(chart.span) + '\t';
        char point[16];
        for (std::size_t i = 0; i < chart.points.size(); ++i) {
            std::snprintf(point, sizeof point, "%s%.4f", i == 0 ? "" : " ", static_cast<double>(std::clamp(chart.points[i], 0.0F, 1.0F)));
            text += point;
        }
        text += '\n';
    }
    return text;
}

/// A caption is a line: its text, the four fractions of its rectangle, and where its words go
/// (0 at its foot, 1 inside it, 2 around its middle). The lines of its text are separated by the
/// unit separator, since a line feed ends a caption.
std::string lines(const std::vector<Caption>& captions) {
    std::string text;
    for (const Caption& caption : captions) {
        std::string words = caption.text;
        std::ranges::replace(words, '\n', '\x1f');
        text += plain(std::move(words)) + '\t' + std::to_string(caption.x) + '\t' + std::to_string(caption.y) + '\t' +
                std::to_string(caption.width) + '\t' + std::to_string(caption.height) + '\t' +
                std::to_string(static_cast<int>(caption.place)) + '\n';
    }
    return text;
}

double milliseconds(Clock::duration duration) { return std::chrono::duration<double, std::milli>(duration).count(); }

/// The value below which `part` of the values are. 0 for none.
double quantile(std::vector<double> values, double part) {
    if (values.empty()) {
        return 0.0;
    }
    std::ranges::sort(values);
    return values[std::min(values.size() - 1, static_cast<std::size_t>(part * static_cast<double>(values.size())))];
}

void pumpFor(gtk::Window& window, std::chrono::milliseconds duration) {
    for (const auto until = Clock::now() + duration; Clock::now() < until;) {
        if (!window.pump()) {
            std::this_thread::sleep_for(2ms);
        }
    }
}

/// One image given to a window: when, and what drawing it and handing it over took.
struct Given {
    Clock::time_point at;
    double drawing{0.0};
};

/// What a thread that gives images counted. Read from other threads under `mutex`.
struct Count {
    mutable std::mutex mutex;
    std::vector<Given> given;
    std::uint64_t busy{0};    ///< No image was free: the window still held them all.
    std::uint64_t lost{0};    ///< The window did not take an image: its surface was being replaced, or was gone.
    std::uint64_t refused{0}; ///< The adapter could not draw an image.
    std::string failure;      ///< The last refusal.
    std::uint32_t width{0};   ///< Of the last image given, in pixels.
    std::uint32_t height{0};

    /// What giving images to the window costs, as rows of its panel.
    [[nodiscard]] std::vector<Row> rows() const {
        const std::scoped_lock lock{mutex};
        const auto now = Clock::now();
        const auto recent = std::ranges::count_if(given, [&](const Given& image) { return now - image.at <= 1s; });
        std::vector<double> drawing;
        for (std::size_t i = given.size() > 120 ? given.size() - 120 : 0; i < given.size(); ++i) {
            drawing.push_back(given[i].drawing);
        }
        char median[32];
        std::snprintf(median, sizeof median, "%.2f ms (median)", quantile(std::move(drawing), 0.5));
        return {{"Images given", std::to_string(given.size()), true},
                {"In the last second", std::to_string(recent) + " images", true},
                {"To draw and hand over", given.empty() ? std::string{"-"} : std::string{median}, true}};
    }
};

/// Gives a window the frames of the scene at a steady rate, from a thread of its own: it borrows
/// the surface for each image, draws the frame at the size of the surface and hands it over.
class Presenter {
public:
    Presenter(const Scene& scene, View view, gfx::Surface surface, std::optional<Format> format, double rate)
        : scene_{scene}, view_{view}, surface_{std::move(surface)}, format_{format},
          period_{std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(1.0 / rate))} {}
    Presenter(const Presenter&) = delete;
    Presenter& operator=(const Presenter&) = delete;

    void start() {
        worker_ = std::jthread{[this](std::stop_token stop) { run(stop); }};
    }
    void stop() {
        worker_.request_stop();
        if (worker_.joinable()) {
            worker_.join();
        }
    }
    [[nodiscard]] const Count& count() const noexcept { return count_; }

private:
    void run(const std::stop_token& stop) {
        std::uint64_t seen = 0;
        auto next = Clock::now();
        std::mutex sleeping;
        std::condition_variable_any woken;
        while (!stop.stop_requested()) {
            auto lease = surface_.borrow();
            if (!lease) {
                // Nothing to draw into: wait for the surface instead of turning.
                const auto snapshot = surface_.wait(seen, 100ms);
                seen = snapshot.revision;
                if (snapshot.state == gfx::SurfaceState::detached) {
                    return;
                }
                continue;
            }
            const auto geometry = surface_.snapshot().geometry;
            const auto pixels = geometry ? geometry->pixels() : gfx::PixelRect{};
            auto* const sink = static_cast<gfx::ImageSink*>(lease->native());
            if (lease->current() && sink != nullptr && pixels.width > 0 && pixels.height > 0) {
                give(*sink, static_cast<std::uint32_t>(pixels.width), static_cast<std::uint32_t>(pixels.height));
            }
            lease->release();
            // From deadline to deadline: a late image does not make the next ones hurry.
            next += period_;
            if (const auto now = Clock::now(); next < now) {
                next = now;
            }
            std::unique_lock lock{sleeping};
            woken.wait_until(lock, stop, next, [] { return false; });
        }
    }

    void give(gfx::ImageSink& sink, std::uint32_t width, std::uint32_t height) {
        const auto started = Clock::now();
        std::string failure;
        bool busy = false;
        bool lost = false; // the image was drawn, and the window did not take it
        if (format_) {
            if (const auto image = scene_.draw(view_, width, height, *format_); image) {
                const gfx::DmabufImage handed{.width = image->width,
                                              .height = image->height,
                                              .fourcc = image->format.fourcc,
                                              .modifier = image->format.modifier,
                                              .planes = {{image->descriptor, image->offset, image->rowBytes}},
                                              .premultiplied = true};
                const auto accepted = sink.presentDmabuf(handed, [&scene = scene_, ticket = image->ticket] { scene.release(ticket); });
                if (!accepted) {
                    scene_.release(image->ticket);
                    failure = accepted.error();
                    lost = true;
                }
            } else {
                failure = image.error();
                busy = failure.find("none was released") != std::string::npos;
            }
        } else if (const auto drawn = scene_.drawToHost(view_, width, height); drawn) {
            const auto accepted = sink.presentCpu({.width = width, .height = height, .stride = std::size_t{width} * 4, .pixels = drawn->data()});
            if (!accepted) {
                failure = accepted.error();
                lost = true;
            }
        } else {
            failure = drawn.error();
        }
        const auto finished = Clock::now();
        const std::scoped_lock lock{count_.mutex};
        count_.width = width;
        count_.height = height;
        if (failure.empty()) {
            if (count_.given.size() < 1'000'000) {
                count_.given.push_back({finished, milliseconds(finished - started)});
            }
        } else if (busy) {
            ++count_.busy;
        } else if (lost) {
            ++count_.lost;
        } else {
            ++count_.refused;
            count_.failure = std::move(failure);
        }
    }

    const Scene& scene_;
    View view_;
    gfx::Surface surface_;
    std::optional<Format> format_;
    Clock::duration period_;
    Count count_;
    std::jthread worker_;
};

/// A window of the trial, shown, with its renderer known. Empty when this machine cannot make one.
std::shared_ptr<gtk::Window> open(const gtk::Options& options) {
    std::shared_ptr<gtk::Window> window;
    try {
        window = gtk::Window::create(options);
    } catch (const std::exception& error) {
        std::cout << "no window: " << error.what() << '\n';
        return nullptr;
    }
    window->holdSurface(true); // the surface is made once the way of showing images is chosen
    window->show();
    // GTK has its renderer once the window has drawn.
    for (const auto limit = Clock::now() + 10s;
         Clock::now() < limit && !window->closed() && (window->pictureSize().first <= 0 || window->environment().renderer.empty());) {
        pumpFor(*window, 20ms);
    }
    return window;
}

/// Has the window import an image the adapter drew and read it back, in each format the adapter
/// and the display share until one is read as drawn. That format, or why there is none.
std::expected<Format, std::string> validate(gtk::Window& window, const Scene& scene) {
    const auto offered = scene.formats();
    if (!offered) {
        return std::unexpected(offered.error());
    }
    for (std::size_t index = 0;; ++index) {
        Format tried{};
        bool more = false;
        std::optional<std::uint64_t> ticket;
        const auto result = window.validateImport(
            [&](const std::vector<gfx::DmabufFormat>& accepted) -> std::expected<gtk::Window::Probe, std::string> {
                std::vector<Format> shared;
                for (const Format& format : *offered) {
                    if (std::ranges::find(accepted, gfx::DmabufFormat{format.fourcc, format.modifier}) != accepted.end()) {
                        shared.push_back(format);
                    }
                }
                if (index >= shared.size()) {
                    return std::unexpected("the adapter and the display share no format and modifier");
                }
                tried = shared[index];
                more = index + 1 < shared.size();
                std::uint32_t centre = 0;
                const auto image = scene.probe(tried, centre);
                if (!image) {
                    return std::unexpected(image.error());
                }
                ticket = image->ticket;
                return gtk::Window::Probe{.image = {.width = image->width,
                                                    .height = image->height,
                                                    .fourcc = image->format.fourcc,
                                                    .modifier = image->format.modifier,
                                                    .planes = {{image->descriptor, image->offset, image->rowBytes}},
                                                    .premultiplied = true},
                                          .centre = centre,
                                          .released = [&scene, kept = image->ticket] { scene.release(kept); }};
            });
        // The probe is over either way: its image comes back, whether or not the window said so.
        if (ticket) {
            scene.release(*ticket);
        }
        if (result) {
            return tried;
        }
        if (!more) {
            return std::unexpected(result.error());
        }
    }
}

/// A session of the window on the page at `url`, with the scene under the page or beside it.
std::expected<std::shared_ptr<gfx::Session>, std::string> attach(const std::shared_ptr<gtk::Window>& window, App& app, std::string url, bool over,
                                                                 bool import) {
    const auto composition = over ? gfx::Composition::overlay : gfx::Composition::adjacentViewport;
    // Over the scene the page covers it, and so receives the inputs.
    const auto input = over ? gfx::InputRouting::page : gfx::InputRouting::toolkit;
    const gfx::Configuration copy{composition, gfx::Presentation::cpuImageCopy, input};
    gfx::AttachOptions options;
    if (import) {
        options.capabilities = {.preferred = {composition, gfx::Presentation::imageImport, input}, .fallbacks = {copy}};
    } else {
        options.capabilities = {.preferred = copy, .fallbacks = {}};
    }
    options.url = std::move(url);
    options.proofs = app.viewProofs();
    auto attaching = gfx::attachDesktop(window->interfaceLoop().executor(), window, std::move(options));
    while (attaching.wait_for(0s) != std::future_status::ready) {
        pumpFor(*window, 10ms);
    }
    auto attached = attaching.get();
    if (!attached) {
        return std::unexpected(attached.error().message);
    }
    return std::make_shared<gfx::Session>(std::move(*attached));
}

/// What a window tells its page of itself.
struct Facts {
    std::string presentation{"not attached yet"};
    std::string layout{"beside"};
    std::string heading;
    std::string note;
};

/// What the pages ask, answered from any thread.
struct Board {
    std::mutex mutex;
    Facts main;
    Facts source;
    const Count* mainCount{nullptr};
    const Count* sourceCount{nullptr};
    bool sourceOpen{false};
};

/// The line of a report about the images given between two instants.
void reportGiven(std::string_view what, const Count& count, Clock::time_point from, Clock::time_point until) {
    std::vector<double> intervals;
    std::vector<double> drawing;
    std::optional<Clock::time_point> previous;
    std::size_t images = 0;
    {
        const std::scoped_lock lock{count.mutex};
        for (const Given& image : count.given) {
            if (image.at < from || image.at >= until) {
                continue;
            }
            ++images;
            drawing.push_back(image.drawing);
            if (previous) {
                intervals.push_back(milliseconds(image.at - *previous));
            }
            previous = image.at;
        }
    }
    const double seconds = std::chrono::duration<double>(until - from).count();
    std::printf("%.*s: %zu images given in %.1f s (%.1f a second); between two, median %.2f ms, 95 %% under %.2f ms, longest %.2f ms; "
                "to draw one on the adapter and hand it over, median %.2f ms, 95 %% under %.2f ms\n",
                static_cast<int>(what.size()), what.data(), images, seconds, seconds > 0 ? static_cast<double>(images) / seconds : 0.0,
                quantile(intervals, 0.5), quantile(intervals, 0.95), quantile(intervals, 1.0), quantile(drawing, 0.5),
                quantile(drawing, 0.95));
}

/// The line of a report about the frames GTK painted between two instants. GTK's frame times are
/// the monotonic clock's, in microseconds, as this program's clock is on Linux.
void reportPainted(std::string_view what, const std::vector<gtk::FrameTiming>& timings, Clock::time_point from, Clock::time_point until) {
    const auto micro = [](Clock::time_point at) {
        return std::chrono::duration_cast<std::chrono::microseconds>(at.time_since_epoch()).count();
    };
    std::vector<double> intervals;
    std::optional<std::int64_t> previous;
    std::size_t frames = 0;
    for (const gtk::FrameTiming& timing : timings) {
        if (timing.painted < micro(from) || timing.painted >= micro(until)) {
            continue;
        }
        ++frames;
        if (previous) {
            intervals.push_back(static_cast<double>(timing.painted - *previous) / 1000.0);
        }
        previous = timing.painted;
    }
    std::printf("%.*s: GTK painted %zu frames; between two, median %.2f ms, 95 %% under %.2f ms, longest %.2f ms\n",
                static_cast<int>(what.size()), what.data(), frames, quantile(intervals, 0.5), quantile(intervals, 0.95),
                quantile(intervals, 1.0));
}

} // namespace

int run(const Scene& scene, const Options& options) {
    constexpr int panelWidth = 360;
    gtk::Options first;
    first.title = options.title + " (research workshop, not a medical device)";
    first.width = 1280;
    first.height = 800;
    first.panelWidth = panelWidth;
    first.darkTheme = true;
    first.layout = options.overlay ? gtk::Layout::overlay : gtk::Layout::panel;
    auto window = open(first);
    if (!window) {
        return notShown;
    }
    const auto environment = window->environment();
    std::cout << "window: GTK " << environment.gtkMajor << '.' << environment.gtkMinor << '.' << environment.gtkMicro << " on "
              << gtk::toString(environment.backend) << ", renderer " << environment.renderer << '\n';

    // 1. Is the import of the adapter's images validated?
    std::optional<Format> format;
    std::string importNote = "asked not to import (--copy)";
    const auto validateOn = [&](gtk::Window& target) {
        format.reset();
        if (options.copy) {
            return;
        }
        if (const auto validated = validate(target, scene); validated) {
            format = *validated;
            importNote = target.environment().importDiagnostic;
        } else {
            importNote = validated.error();
        }
    };
    validateOn(*window);
    std::cout << "import: " << (format ? "validated" : "not offered") << ": " << importNote << '\n';

    // 2. Does the display qualify for the page over the scene? Before any session: the proof
    //    shows its own scene and page in the window.
    bool over = options.overlay;
    std::string overlayNote = "not asked (--beside)";
    if (over) {
        const auto asked = Clock::now();
        if (const auto proof = window->qualifyOverlay(); proof) {
            overlayNote = "the scene shows through the page, the page's control is drawn over the scene and the page receives the inputs";
            std::printf("overlay: qualified in %.0f ms: %s\n", milliseconds(Clock::now() - asked), overlayNote.c_str());
        } else {
            overlayNote = proof.error();
            std::cout << "overlay: refused: " << overlayNote << "\nThe page lies beside the scene instead.\n";
            over = false;
            first.layout = gtk::Layout::panel;
            window.reset();
            window = open(first);
            if (!window) {
                return failed;
            }
            validateOn(*window);
        }
    } else {
        std::cout << "overlay: " << overlayNote << '\n';
    }
    window->holdSurface(false);

    Board board;
    App app{webfront::WebFrontConfig{.port = "0"}};
    app.cppFunction("window.describe", [&](std::string which) -> WireDescription {
        std::vector<Row> rows = scene.facts();
        const std::scoped_lock lock{board.mutex};
        const Facts& facts = which == "source" ? board.source : board.main;
        rows.push_back({"Drawn on", scene.device(), true});
        rows.push_back({"Shown by", facts.presentation, true});
        rows.push_back({"Page", facts.layout == "over" ? "over the scene" : "beside the scene", true});
        return {scene.origin(), facts.layout, facts.heading, facts.note, lines(rows)};
    });
    app.cppFunction("window.figures", [&](std::string which) -> WireFigures {
        const bool source = which == "source";
        std::vector<Row> rows = scene.figures();
        std::uint32_t width = 0;
        std::uint32_t height = 0;
        {
            const std::scoped_lock lock{board.mutex};
            if (const Count* const count = source ? board.sourceCount : board.mainCount; count != nullptr) {
                for (Row& row : count->rows()) {
                    rows.push_back(std::move(row));
                }
                const std::scoped_lock counted{count->mutex};
                width = count->width;
                height = count->height;
            }
            if (!source) {
                rows.push_back({"Source window", board.sourceOpen ? "open" : "not open", true});
            }
        }
        const View view = source ? View::Source : View::Whole;
        // The controls and the charts are the session's: they are in the first window.
        return {lines(rows), width != 0 && height != 0 ? lines(scene.captions(view, width, height)) : std::string{},
                source ? std::string{} : lines(scene.controls()), source ? std::string{} : lines(scene.charts()),
                source ? std::string{} : lines(scene.insets())};
    });
    // Where the panel of a view that floats is: the scene draws the view there.
    app.cppFunction("window.placeInset", [&](App::UI ui, std::string id, bool open, double x, double y, double width, double height) -> bool {
        if (!ui.isEmbeddedView()) {
            return false;
        }
        const auto within = [](double value) { return std::isfinite(value) ? std::clamp(value, 0.0, 1.0) : 0.0; };
        scene.placeInset(id, open, within(x), within(y), within(width), within(height));
        return true;
    });
    // Only the view this program mounted acts: not a browser that reaches the server.
    app.cppFunction("window.act", [&](App::UI ui, std::string id, std::string value) -> WireOutcome {
        if (!ui.isEmbeddedView()) {
            return {false, "only the window of the workshop can do this"};
        }
        const auto done = scene.act(id, value);
        return {done.has_value(), done ? std::string{} : done.error()};
    });
    app.cppFunction("window.places", [&](std::string which) -> std::string { return scene.places(which == "source" ? "source" : "main"); });
    app.cppFunction("window.keepPlaces", [&](App::UI ui, std::string which, std::string text) -> bool {
        return ui.isEmbeddedView() && scene.keepPlaces(which == "source" ? "source" : "main", text);
    });
    app.onUIStarted([](App::UI ui) { ui.addScript(windowPage); });
    app.start(); // the server only: the windows are the trial's
    const std::string port = ServerOnly::port();
    if (port.empty()) {
        std::cerr << "the server did not report its port\n";
        return failed;
    }
    const std::string address = "http://127.0.0.1:" + port + "/";

    const auto describe = [](const gfx::Session& session) {
        return session.selection().configuration.presentation == gfx::Presentation::imageImport
                   ? std::string{"import of the adapter's image (DMA-BUF), no copy by the processor"}
                   : std::string{"copy through host memory"};
    };
    {
        const std::scoped_lock lock{board.mutex};
        board.main.layout = over ? "over" : "beside";
        board.main.heading = options.heading;
        board.main.note = over            ? "This panel is part of the page, which lies over the scene: drag it by its heading."
                          : options.overlay ? "The page lies beside the scene: " + overlayNote
                                            : "The page lies beside the scene, as asked.";
    }
    auto attachedFirst = attach(window, app, address, over, format.has_value());
    if (!attachedFirst) {
        std::cerr << "no surface: " << attachedFirst.error() << '\n';
        app.shutdown();
        return failed;
    }
    const auto session = *attachedFirst;
    const bool imported = session->selection().configuration.presentation == gfx::Presentation::imageImport;
    std::cout << "first window: page " << (over ? "over" : "beside") << " the scene, " << describe(*session) << '\n';

    const auto origin = Clock::now();
    const std::uint64_t broughtBackBefore = scene.bytesBroughtBack();
    Presenter presenter{scene, View::Whole, session->surface(), imported ? format : std::nullopt, options.rate};
    {
        const std::scoped_lock lock{board.mutex};
        board.main.presentation = describe(*session);
        board.mainCount = &presenter.count();
    }
    window->recordFrameTimings(true);
    presenter.start();

    // 3 and 4. Images are given to the first window alone, then a second window is opened for the
    //    source and both are given images.
    const bool bounded = options.seconds > 0.0;
    const auto length = std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(options.seconds));
    const auto end = bounded ? origin + length : Clock::time_point::max();
    const bool detach = options.detachAfter >= 0.0;
    const auto detachAt = origin + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(std::max(options.detachAfter, 0.0)));
    std::shared_ptr<gtk::Window> second;
    std::shared_ptr<gfx::Session> secondSession;
    std::unique_ptr<Presenter> secondPresenter;
    std::optional<Clock::time_point> detachAsked;
    std::optional<Clock::time_point> detachReady;
    std::string detachNote;
    bool detachTried = false;
    const auto closeSecond = [&] {
        {
            const std::scoped_lock lock{board.mutex};
            board.sourceOpen = false;
        }
        if (second && !second->closed()) {
            second->close();
            window->pump();
        }
        if (secondPresenter) {
            secondPresenter->stop();
        }
    };
    while (!window->closed() && Clock::now() < end) {
        pumpFor(*window, 10ms);
        if (detach && !detachTried && Clock::now() >= detachAt) {
            detachTried = true;
            detachAsked = Clock::now();
            gtk::Options detached;
            detached.title = "WorldBolt - source, detached (" + scene.origin() + " data; research workshop, not a medical device)";
            detached.width = 900;
            detached.height = 600;
            detached.panelWidth = 300;
            detached.darkTheme = true;
            detached.layout = gtk::Layout::panel;
            second = open(detached);
            if (!second) {
                detachNote = "the second window could not be made";
                continue;
            }
            std::optional<Format> secondFormat;
            if (!options.copy) {
                if (const auto validated = validate(*second, scene); validated) {
                    secondFormat = *validated;
                } else {
                    detachNote = "import not offered to the second window: " + validated.error();
                }
            }
            second->holdSurface(false);
            {
                const std::scoped_lock lock{board.mutex};
                board.source.layout = "beside";
                board.source.heading = "a device of the experiment, taken out of the machine";
                board.source.note = "A source is a device of the experiment: its window can be taken out of the machine's.";
            }
            auto attachedSecond = attach(second, app, address + "#source", false, secondFormat.has_value());
            if (!attachedSecond) {
                detachNote = "no surface in the second window: " + attachedSecond.error();
                second->close();
                second.reset();
                continue;
            }
            secondSession = *attachedSecond;
            const bool secondImported = secondSession->selection().configuration.presentation == gfx::Presentation::imageImport;
            secondPresenter = std::make_unique<Presenter>(scene, View::Source, secondSession->surface(),
                                                          secondImported ? secondFormat : std::nullopt, options.rate);
            {
                const std::scoped_lock lock{board.mutex};
                board.source.presentation = describe(*secondSession);
                board.sourceCount = &secondPresenter->count();
                board.sourceOpen = true;
            }
            second->recordFrameTimings(true);
            secondPresenter->start();
            detachReady = Clock::now();
            std::cout << "second window: page beside the scene, " << describe(*secondSession) << '\n';
        }
        if (second && second->closed() && secondPresenter) {
            closeSecond(); // its user closed it: the first window goes on
        }
    }
    const auto finished = Clock::now();

    // What GTK painted and how many images it turned into a texture, before the windows go.
    const auto painted = window->frameTimings();
    const auto shown = window->images()->shownFrames();
    std::vector<gtk::FrameTiming> secondPainted;
    std::uint64_t secondShown = 0;
    if (second && !second->closed()) {
        secondPainted = second->frameTimings();
        secondShown = second->images()->shownFrames();
    }
    closeSecond();
    if (!window->closed()) {
        window->close();
    }
    window->pump();
    presenter.stop();
    // The server first: a call of a page that is running has finished, and none starts, before the sessions are let go.
    app.shutdown();
    {
        const std::scoped_lock lock{board.mutex};
        board.mainCount = nullptr;
        board.sourceCount = nullptr;
    }
    bool returned = true;
    for (const auto& held : {session, secondSession}) {
        if (held) {
            const auto idle = held->awaitIdle(5s);
            returned = returned && idle && *idle == gfx::IdleStatus::idle;
        }
    }

    // The report: the measures of the trial, for whoever asked.
    if (options.report) {
        const auto alone = detachAsked.value_or(finished);
        std::cout << "\nWhat giving the windows their images cost on " << scene.device() << ":\n";
        reportGiven("first window alone", presenter.count(), origin, alone);
        reportPainted("first window alone", painted, origin, alone);
        std::printf("first window: GTK made a texture of %llu of the images it was given over the whole run\n",
                    static_cast<unsigned long long>(shown));
        if (detachAsked) {
            if (detachReady && secondPresenter) {
                std::optional<Clock::time_point> firstImage;
                {
                    const std::scoped_lock lock{secondPresenter->count().mutex};
                    if (!secondPresenter->count().given.empty()) {
                        firstImage = secondPresenter->count().given.front().at;
                    }
                }
                std::printf("detaching: the second window was open, validated and attached %.0f ms after it was asked; its first image was given "
                            "after %.0f ms\n",
                            milliseconds(*detachReady - *detachAsked), firstImage ? milliseconds(*firstImage - *detachAsked) : 0.0);
                reportGiven("first window while the second was opening", presenter.count(), *detachAsked, *detachReady);
                reportGiven("first window, both open", presenter.count(), *detachReady, finished);
                reportPainted("first window, both open", painted, *detachReady, finished);
                reportGiven("second window", secondPresenter->count(), *detachReady, finished);
                reportPainted("second window", secondPainted, *detachReady, finished);
                std::printf("second window: GTK made a texture of %llu of the images it was given\n",
                            static_cast<unsigned long long>(secondShown));
            }
            if (!detachNote.empty()) {
                std::cout << "detaching: " << detachNote << '\n';
            }
        }
        std::printf("the adapter gave %llu bytes back to host memory while the windows were given images\n",
                    static_cast<unsigned long long>(scene.bytesBroughtBack() - broughtBackBefore));
        std::cout << "The time at which the display showed a frame is not measured: on Wayland GTK only estimates it.\n";

    }

    const auto refusals = [](std::string_view what, const Count& count) {
        const std::scoped_lock lock{count.mutex};
        if (count.busy != 0) {
            std::printf("%.*s: %llu images not drawn because the window still held every image\n", static_cast<int>(what.size()), what.data(),
                        static_cast<unsigned long long>(count.busy));
        }
        if (count.lost != 0) {
            std::printf("%.*s: %llu images drawn and not taken by the window, whose surface was being replaced or was gone\n",
                        static_cast<int>(what.size()), what.data(), static_cast<unsigned long long>(count.lost));
        }
        if (count.refused != 0) {
            std::printf("%.*s: %llu images the adapter could not draw, the last with: %s\n", static_cast<int>(what.size()), what.data(),
                        static_cast<unsigned long long>(count.refused), count.failure.c_str());
        }
        return count.refused == 0 && !count.given.empty();
    };
    bool good = refusals("first window", presenter.count());
    if (secondPresenter) {
        good = refusals("second window", secondPresenter->count()) && good;
    }
    if (!returned) {
        std::cerr << "a surface was not given back\n";
        return failed;
    }
    if (shown == 0 || !good || (detach && detachAsked && !secondPresenter)) {
        std::cerr << "the window did not show what it was asked to\n";
        return failed;
    }
    return done;
}

} // namespace worldbolt::app::window
