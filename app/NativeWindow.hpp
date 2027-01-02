// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - the native window (ADR-017)
// Role: the boundary between a scene, which knows the workshop's modules, and the window, which
//       includes WebFront and is compiled without C++ modules (ADR-004). A plain header on purpose:
//       what crosses it is made of standard library types only. A file that also imports modules
//       includes this header before its imports.
//
// Two programs show a scene in the window: the workshop, for a session (`worldbolt --view`), and
// the trial that measured whether this route holds (`worldbolt-native-trial`).

#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace worldbolt::app::window {

/// A format of image an adapter hands over: a DRM fourcc and its modifier.
struct Format {
    std::uint32_t fourcc{0};
    std::uint64_t modifier{0};
};

/// An image drawn on the adapter, as a window imports it. The descriptor stays the scene's, and
/// the image is not drawn again until `Scene::release(ticket)`.
struct Image {
    std::uint32_t width{0};
    std::uint32_t height{0};
    Format format{};
    int descriptor{-1};
    std::uint32_t offset{0};
    std::uint32_t rowBytes{0};
    std::uint64_t ticket{0};
};

/// What a window shows of a scene is named by a word: the empty word is all of it, what the first
/// window shows; any other is the view of a device of the experiment, a source or a sink, which
/// can have a window of its own.
using View = std::string;

/// A view the scene wants in a window of its own, now.
struct DetachedView {
    View view;
    std::string title;   ///< What its window is called, before the statement of status the window adds.
    std::string heading; ///< What its panel is headed with.
    std::string note;
};

/// A line of a panel: what is told, and its value. Both are written by the scene: a page shows
/// them and computes nothing.
struct Row {
    std::string label;
    std::string value;
    /// True for what explains rather than what is watched: a page over the scene folds it away.
    bool detail{false};
    /// Where the value comes from: what counted or measured it, and when. A page shows it when
    /// the line is asked. Empty: the line says nothing of it.
    std::string from{};
    /// What tells the line from every other of its list when its label does not. Empty: its
    /// label does.
    std::string id{};
};

/// Where the words of a caption go in its rectangle: at its foot, as under an image; inside it
/// from its top, as in a box of a diagram; around its middle, as on a link; or told from its top
/// and from its left, as a text that is read. The page knows them by their numbers.
enum class CaptionPlace : std::uint8_t { Foot, Inside, Middle, Told };

/// What a rectangle of the scene shows, and where it is, in fractions of the width and of the
/// height of the scene: the scene draws no text, the page writes it. The lines of a text are
/// separated by a line feed.
struct Caption {
    std::string text;
    double x{0.0};
    double y{0.0};
    double width{0.0};
    double height{0.0};
    CaptionPlace place{CaptionPlace::Foot};
};

/// One of the answers a choice offers: what is sent back when it is taken, and its words.
struct Choice {
    std::string value;
    std::string label;
};

/// Something the user can do to what is shown: a button, or, with `choices`, a choice among them.
struct Control {
    std::string id;
    std::string label;
    std::vector<Choice> choices{}; ///< Empty: a button.
    std::string value{};           ///< Of a choice: the answer in force.
    bool enabled{true};
};

/// What needs the window to be watched: what is said of it, and the control that ends it.
struct Guarded {
    std::string id;    ///< Of the control, for `Scene::act`.
    std::string label; ///< Of the control.
    std::string words;
    std::string unheard; ///< What the page says when it no longer hears the program.
    bool key{true};      ///< Escape presses the control. Not that of a warning, which has to be read.
};

/// Values over time, already brought to the height of a drawing: the scene scales them, the page
/// only joins them. `points` are between 0 and 1, oldest first.
struct Chart {
    std::string title;
    std::string top;    ///< What the top of the drawing is worth, in words.
    std::string bottom; ///< And its bottom.
    std::string span;   ///< What its width covers.
    std::vector<float> points{};
    /// The same for something else to compare with, on the same scale and the same span. Empty: one line.
    std::vector<float> against{};
    std::string names{}; ///< Which line is which, in words. Empty with one line.
};

/// A small view that floats over what a window shows, in a panel of the page that the user opens,
/// moves and closes: the scene draws it where the page says the panel is, and the page writes its
/// words there. `captions` are in fractions of the view, not of the scene. A view that is closed
/// has neither captions nor rows.
struct Inset {
    std::string id;
    std::string title;
    std::string note; ///< What the view is, beside its title.
    /// The scene asks that the view be opened: a page unfolds its panel, once, and tells the scene
    /// where it is, which ends the asking. The user folds it again as any other.
    bool asked{false};
    /// The size its panel has when it is first unfolded, in pixels of the page, no larger than the window: what the
    /// view needs to be drawn whole.
    std::uint32_t width{640};
    std::uint32_t height{400};
    std::vector<Caption> captions{};
    std::vector<Row> rows{}; ///< What says more than the picture, folded under it.
};

/// Something that is pressed, ticked, chosen or typed on a screen of its own, and where: the page has one place for each word of `place`.
struct BenchControl {
    std::string id;
    std::string place;
    std::string label; ///< Its second line, after a line feed, says more.
    bool enabled{false};
    bool check{false}; ///< Ticked, and not pressed: `Scene::act` is told "yes", or nothing.
    bool ticked{false};
    std::string value{};           ///< Of what is chosen or typed: `Scene::act` is told the new one.
    std::vector<Choice> choices{}; ///< It is chosen among these.
    bool number{false};            ///< It is typed.
    bool held{false};              ///< It acts while it is held down: `Scene::act` is told "hold N" again and again, then "release N", N growing each time it is pressed.
};

/// A screen that takes the first window whole, for what is dangerous to mix with anything else: where one is in its steps, what to do
/// now, what can be done, and a drawing. The scene draws it where the page says that its stage is, under the name `drawn`.
struct Bench {
    std::string title;
    std::string state;
    std::string tone; ///< "quiet", "live" or "alert".
    std::vector<std::string> steps{};
    std::size_t step{0}; ///< The one that is done now.
    std::string told;
    std::vector<std::pair<std::string, std::string>> figures{}; ///< What is read first, large: a name and its value.
    std::string unit;                                           ///< Of the figures.
    std::string place;                                          ///< What is said of them.
    std::string way;                                            ///< What goes on, with `made` beside it, and a bar that is `part` full.
    std::string made;
    double part{0.0}; ///< From 0 to 1, scaled by the scene.
    std::vector<std::string> heads{};              ///< Of the table under its drawing, empty when there is none, and
    std::vector<std::vector<std::string>> table{}; ///< its lines, three at most.
    std::string each; ///< What stands in the middle of the moves.
    std::string foot; ///< What stays at its foot while nothing is guarded.
    std::string more; ///< What its lines are, which it folds.
    std::string drawn;
    std::vector<BenchControl> controls{};
    std::vector<Caption> captions{};
    std::vector<Row> rows{};
};

/// What a window shows, held on an adapter and drawn there. Every function can be called from any
/// thread.
class Scene {
public:
    Scene() = default;
    Scene(const Scene&) = delete;
    Scene& operator=(const Scene&) = delete;
    virtual ~Scene() = default;

    /// The adapter that draws, with its driver.
    [[nodiscard]] virtual std::string device() const = 0;
    /// The origin of the data shown: "synthetic", "real" or "simulated", and "replayed" with it
    /// when it comes from a recording (ADR-010). It is on every window.
    [[nodiscard]] virtual std::string origin() const = 0;
    /// What limits the use of what is shown, in words, such as the licence of the weights that
    /// predict (ADR-022). It is on every window, beside the origin. Empty: nothing to say.
    [[nodiscard]] virtual std::string terms() const { return {}; }
    /// What a view shows and does not change while it is shown: the source, the model.
    [[nodiscard]] virtual std::vector<Row> facts(const View& view) const = 0;
    /// What was measured so far, as a view tells it. Read again and again.
    [[nodiscard]] virtual std::vector<Row> figures(const View& view) const = 0;
    /// What each image of a view is, for a scene of that size.
    [[nodiscard]] virtual std::vector<Caption> captions(const View& view, std::uint32_t width, std::uint32_t height) const = 0;
    /// The views that are to be in windows of their own, now. Read again and again: a window is
    /// opened for a view that appears here, and closed when the view is gone from here.
    [[nodiscard]] virtual std::vector<DetachedView> detached() const = 0;
    /// Says that the window of a view is gone without the scene asking: its user closed it, or it
    /// could not be opened. The scene stops wanting it.
    virtual void closed(const View& view) const = 0;
    /// The pointer was pressed on the scene of a view, where no panel of the page is, or on the
    /// clear part of a panel that floats: at `x`, `y`, fractions of the width and of the height of
    /// the scene. The scene decides what is there.
    virtual void point(const View& view, double x, double y) const = 0;
    /// What the user can do now. Read again and again: a control changes with what is shown.
    [[nodiscard]] virtual std::vector<Control> controls() const = 0;
    /// Does what a control stands for: `value` is the answer taken, for a choice. The reason when
    /// it cannot be done.
    [[nodiscard]] virtual std::expected<void, std::string> act(const std::string& id, const std::string& value) const = 0;
    /// Something that goes on only as long as this window is watched, such as an arm that is armed, or nothing. The page of the first
    /// window asks it several times a second while there is something, which is the sign that it is alive; `watched` says that the
    /// one who asks is that page. Every window shows it above all else, with its control, which one key presses.
    [[nodiscard]] virtual std::optional<Guarded> guarded(bool watched) const {
        static_cast<void>(watched);
        return std::nullopt;
    }
    /// The screen that takes the first window whole, when there is one now. Read again and again.
    [[nodiscard]] virtual std::optional<Bench> bench() const { return std::nullopt; }
    /// The loop that takes the keys and the pointer turned. Said several times a second.
    virtual void turned() const {}
    /// What is drawn over time.
    [[nodiscard]] virtual std::vector<Chart> charts() const = 0;
    /// The views that can float over the scene of the first window.
    [[nodiscard]] virtual std::vector<Inset> insets() const = 0;
    /// Says where the panel of a view is, in fractions of the width and of the height of the scene,
    /// and whether it is open. A width of 0 is a panel that is not over the scene: the scene
    /// then draws the view where it chooses.
    virtual void placeInset(const std::string& id, bool open, double x, double y, double width, double height) const = 0;
    /// Where the panels of a window were left, as the page said it: `window` is "main", or the
    /// word of a detached view. Empty when nothing was kept.
    [[nodiscard]] virtual std::string places(const std::string& window) const = 0;
    /// Keeps where the panels of a window are. False when it is not kept.
    [[nodiscard]] virtual bool keepPlaces(const std::string& window, const std::string& text) const = 0;

    /// The formats in which the adapter hands over an image, or why it hands over none.
    [[nodiscard]] virtual std::expected<std::vector<Format>, std::string> formats() const = 0;
    /// A small image of one grey, for a window to prove that it reads what the adapter drew.
    /// `centre` receives its pixel: blue, green, red, alpha in the four bytes of a little-endian word.
    [[nodiscard]] virtual std::expected<Image, std::string> probe(Format format, std::uint32_t& centre) const = 0;
    /// The view as it is now, drawn on the adapter at that size, and handed over.
    [[nodiscard]] virtual std::expected<Image, std::string> draw(const View& view, std::uint32_t width, std::uint32_t height,
                                                                 Format format) const = 0;
    /// Says that the window no longer reads an image.
    virtual void release(std::uint64_t ticket) const = 0;
    /// The same view as pixels in host memory, four bytes each (blue, green, red, alpha): what a
    /// window that cannot import is given. It costs a transfer from the adapter.
    [[nodiscard]] virtual std::expected<std::vector<std::uint8_t>, std::string> drawToHost(const View& view, std::uint32_t width,
                                                                                         std::uint32_t height) const = 0;
    /// Bytes the adapter gave back to host memory to draw, since the scene was made. Handing an
    /// image over moves none.
    [[nodiscard]] virtual std::uint64_t bytesBroughtBack() const = 0;
};

struct Options {
    /// What the first window is called, before the statement of status the window adds.
    std::string title{"WorldBolt"};
    /// What the panel of the first window is headed with, under the name of the workshop.
    std::string heading{};
    /// How long the windows stay. 0: until the first one is closed.
    double seconds{0.0};
    /// How many images a second each window is given.
    double rate{60.0};
    /// The page lies over the scene, where the display qualifies for it; false: beside it.
    bool overlay{true};
    /// The images go through host memory even where the window could import them.
    bool copy{false};
    /// When the windows are gone, print what giving them images cost: the measures of the trial.
    bool report{false};
};

/// What a run of the window ended with.
inline constexpr int done = 0;
inline constexpr int failed = 1;
/// The machine lacks what the window needs (GTK 4, WebKitGTK 6, a display): nothing was shown.
inline constexpr int notShown = 77;

/// Opens the window, shows the scene under or beside its page, opens and closes a window for
/// each view the scene wants detached, and returns when the first window is closed or the time
/// is over. On the thread of
/// `main`. Defined in NativeWindow.cpp.
int run(const Scene& scene, const Options& options);

} // namespace worldbolt::app::window
