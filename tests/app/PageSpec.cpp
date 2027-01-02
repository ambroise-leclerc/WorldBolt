// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/app
// Role: a scenario for the colours of the page of the native window: the contrast of its words
//       against what is behind them, computed from the style as it is written, for the worst
//       the scene can draw under a panel. It is a computation on colours, not a measure on a
//       screen: no scenario looks at the window.

import std;
import speclab;
import worldbolt.core;
import worldbolt.app.shown;
import worldbolt.app.devices;
import worldbolt.app.modelview;
import worldbolt.app.conductor;
import worldbolt.app.explained;
import worldbolt.app.guided;

namespace {

using namespace worldbolt;
using namespace worldbolt::app;
using speclab::core::Assertions;

/// A colour, each part between 0 and 255.
struct Colour {
    double red{0.0};
    double green{0.0};
    double blue{0.0};
};

/// The relative luminance of a colour of a screen, as the accessibility guidelines for web
/// content define it (WCAG 2.1): each part made linear, then weighed.
double luminance(Colour colour) {
    const auto linear = [](double part) {
        const double c = part / 255.0;
        return c <= 0.04045 ? c / 12.92 : std::pow((c + 0.055) / 1.055, 2.4);
    };
    return 0.2126 * linear(colour.red) + 0.7152 * linear(colour.green) + 0.0722 * linear(colour.blue);
}

/// The contrast of two colours, between 1 and 21, by the same guidelines.
double contrast(Colour one, Colour other) {
    const double a = luminance(one);
    const double b = luminance(other);
    return (std::max(a, b) + 0.05) / (std::min(a, b) + 0.05);
}

/// A colour seen through another laid over it: `veil` of the one above, the rest of the one under.
Colour over(Colour above, double veil, Colour under) {
    return {veil * above.red + (1.0 - veil) * under.red, veil * above.green + (1.0 - veil) * under.green, veil * above.blue + (1.0 - veil) * under.blue};
}

/// A colour as a word reads: opacity, red, green, blue. Its opacity is given apart.
std::pair<Colour, double> ofWord(std::uint32_t word) {
    return {Colour{static_cast<double>((word >> 16) & 0xFFU), static_cast<double>((word >> 8) & 0xFFU), static_cast<double>(word & 0xFFU)},
            static_cast<double>(word >> 24) / 255.0};
}

/// The values the style of the page names at its root, by their names.
std::map<std::string, std::string> rootValues(std::string_view page) {
    std::map<std::string, std::string> values;
    const std::size_t root = page.find(":root {");
    Assertions::require(root != std::string_view::npos, "the style of the page names its colours at its root");
    const std::size_t end = page.find('}', root);
    std::string_view block = page.substr(root + 7, end - root - 7);
    while (true) {
        const std::size_t name = block.find("--");
        if (name == std::string_view::npos) {
            break;
        }
        const std::size_t colon = block.find(':', name);
        const std::size_t stop = block.find(';', colon);
        Assertions::require(colon != std::string_view::npos && stop != std::string_view::npos, "a value of the root is a name, a colon, a value and a semicolon");
        std::string value{block.substr(colon + 1, stop - colon - 1)};
        value.erase(0, value.find_first_not_of(" \n"));
        values.emplace(std::string{block.substr(name, colon - name)}, value);
        block.remove_prefix(stop + 1);
    }
    return values;
}

/// A value of the root as a colour: "#rrggbb", or "r, g, b".
Colour colourOf(const std::map<std::string, std::string>& values, const std::string& name) {
    const auto found = values.find(name);
    Assertions::require(found != values.end(), "the style names {}", name);
    const std::string& text = found->second;
    if (text.starts_with('#') && text.size() == 7) {
        const auto part = [&](std::size_t at) { return static_cast<double>(std::stoi(text.substr(at, 2), nullptr, 16)); };
        return {part(1), part(3), part(5)};
    }
    Colour colour;
    char comma = 0;
    std::istringstream parts{text};
    parts >> colour.red >> comma >> colour.green >> comma >> colour.blue;
    Assertions::require(!parts.fail() && comma == ',', "{} is three numbers with commas between them, not '{}'", name, text);
    return colour;
}

double numberOf(const std::map<std::string, std::string>& values, const std::string& name) {
    const auto found = values.find(name);
    Assertions::require(found != values.end(), "the style names {}", name);
    const double number = std::stod(found->second);
    Assertions::require(number > 0.0 && number <= 1.0, "{} is a part of what is under it, between 0 and 1", name);
    return number;
}

const speclab::Register wordsStandOut{"The words of the window stand out from what is behind them, whatever the scene draws there", "app,unit", [] {
    return speclab::Test("APP-PAGE-001")
        .Then("computed from the colours and the veils the style of the page names, and from the colours the scene draws, every word has a contrast of at least 4.5 to 1 against its ground laid over a white image and over the ground of the scene, and the line of a chart at least 3 to 1; the style has no colour of a ground that it does not name", [] {
            const std::filesystem::path file = std::filesystem::path{WORLDBOLT_APP_DIR} / "ui" / "window.js";
            std::ifstream in{file};
            Assertions::require(in.good(), "the page of the window must be read: {}", file.string());
            const std::string page{std::istreambuf_iterator<char>{in}, std::istreambuf_iterator<char>{}};
            const auto values = rootValues(page);

            // What is measured is what is used: each ground is written with the names of the root, and no veil is a bare number.
            for (const std::string_view rule : {"background: rgba(var(--panel), var(--veil));", "background: rgba(var(--panel), var(--veil-caption));",
                                                "background: rgba(var(--link-ground), var(--veil-link));", "background: rgba(var(--panel), var(--veil-more));",
                                                "background: rgba(var(--status), var(--veil-status));", "background-color: rgb(var(--button));",
                                                "background-color: rgb(var(--button-hover));", "color: var(--muted);", "color: var(--text);", "color: var(--warn);",
                                                "color: var(--alert);", "background: rgb(var(--guard)); color: var(--text);", "stroke: var(--accent);", "stroke: var(--against);"}) {
                Assertions::require(page.contains(rule), "the style uses what its root names: {}", rule);
            }
            const std::string_view style = std::string_view{page}.substr(page.find(":root {"), page.find("` }));") - page.find(":root {"));
            const std::string_view afterRoot = style.substr(style.find('}'));
            Assertions::assertTrue(!afterRoot.contains("rgba(var(--panel), 0") && !afterRoot.contains("rgba(2") && !afterRoot.contains("rgba(1") && !afterRoot.contains("#"),
                                   "after its root, the style writes no colour of words or of a ground by its numbers");

            const Colour text = colourOf(values, "--text");
            const Colour muted = colourOf(values, "--muted");
            const Colour warn = colourOf(values, "--warn");
            const Colour alert = colourOf(values, "--alert");
            const Colour accent = colourOf(values, "--accent");
            const Colour panel = colourOf(values, "--panel");
            const Colour white{255.0, 255.0, 255.0};
            const Colour ground = ofWord(ShownSession::ground).first;
            const auto [backdrop, backdropVeil] = ofWord(DeviceColours::backdrop);

            // The grounds words are written on, each over the brightest and over the darkest the scene draws under it.
            struct Ground {
                std::string name;
                Colour colour;
            };
            std::vector<Ground> grounds;
            double least = 21.0;
            std::string worst;
            const auto holds = [&](std::string_view what, Colour words, const Ground& on, double atLeast) {
                const double ratio = contrast(words, on.colour);
                if (atLeast > 4.0 && ratio < least) { // of the words: a line that is drawn is held to less
                    least = ratio;
                    worst = std::format("{} on {}", what, on.name);
                }
                Assertions::require(ratio >= atLeast, "{} on {} has a contrast of {:.2f} to 1, under {:.1f}", what, on.name, ratio, atLeast);
            };
            for (const auto& [under, said] : {std::pair{white, "a white image"}, std::pair{ground, "the ground of the scene"}}) {
                const Ground ofPanel{std::format("a panel over {}", said), over(panel, numberOf(values, "--veil"), under)};
                holds("the value of a line", text, ofPanel, 4.5);
                holds("the label of a line, and where a value comes from", muted, ofPanel, 4.5);
                holds("the reason something was refused", alert, ofPanel, 4.5);
                holds("the line of a chart", accent, ofPanel, 3.0);
                holds("the line of what a chart compares with", colourOf(values, "--against"), ofPanel, 3.0);
                holds("the statement of status", warn, {std::format("its band on a panel over {}", said), over(colourOf(values, "--status"), numberOf(values, "--veil-status"), ofPanel.colour)}, 4.5);
                holds("the words of a button", text, {std::format("a button on a panel over {}", said), colourOf(values, "--button")}, 4.5);
                holds("the words of a button under the pointer", text, {"a button under the pointer", colourOf(values, "--button-hover")}, 4.5);
                holds("the words under an image", text, {std::format("their ground over {}", said), over(panel, numberOf(values, "--veil-caption"), under)}, 4.5);
                const Ground ofView{std::format("the backdrop of a view over {}", said), over(backdrop, backdropVeil, under)};
                holds("the first line of the words of a view", text, ofView, 4.5);
                holds("the other lines of the words of a view", muted, ofView, 4.5);
                holds("the words of a link of a view", muted,
                      {std::format("their ground over the backdrop of a view over {}", said), over(colourOf(values, "--link-ground"), numberOf(values, "--veil-link"), ofView.colour)}, 4.5);
                // The station of the path that is explained is marked by a tint under its words.
                const auto [mark, markVeil] = ofWord(PathColours::filled);
                const Ground ofMark{std::format("the mark of a station over the backdrop of a view over {}", said), over(mark, markVeil, ofView.colour)};
                holds("the name of the station that is explained", text, ofMark, 4.5);
                holds("the figure of the station that is explained", muted, ofMark, 4.5);
                const Ground ofMore{std::format("the fold of a view over its backdrop over {}", said), over(panel, numberOf(values, "--veil-more"), ofView.colour)};
                holds("the value of a line of a view", text, ofMore, 4.5);
                holds("the label of a line of a view", muted, ofMore, 4.5);
            }
            holds("what is said of an arm that is armed", text, {"the band above everything", colourOf(values, "--guard")}, 4.5);
            // The screen of its own.
            for (const auto& [what, words, on] : {std::tuple{"what to do now", "--text", "--deep"}, {"what is said less loudly", "--muted", "--deep"}, {"a figure", "--text", "--panel"}, {"a step that is done", "--deep", "--done"}, {"the step that is done now", "--deep", "--accent"},
                                                  {"that it is armed", "--white", "--armed"}, {"a move", "--text", "--press"}, {"a move under the pointer", "--text", "--press-hover"}, {"one that cannot be asked", "--faint", "--still"}, {"what arms it", "--text", "--main"},
                                                  {"something to tick", "--text", "--still"}, {"something ticked", "--text", "--ticked"}, {"the stop", "--guard", "--white"}, {"the stop under the pointer", "--guard", "--stop-hover"}}) {
                holds(what, colourOf(values, words), {on, colourOf(values, on)}, 4.5);
            }
            // Where a device was taken out, the words are on the ground of the scene itself.
            holds("the words of a device that was taken out", text, {"the ground of the scene", ground}, 4.5);
            holds("their other lines", muted, {"the ground of the scene", ground}, 4.5);
            std::println("the least contrast of the words of the window, computed from its style: {:.2f} to 1, {}", least, worst);

            // The computation itself, on the two ends of its scale and on a pair whose contrast is published.
            Assertions::assertTrue(std::abs(contrast(white, {0.0, 0.0, 0.0}) - 21.0) < 1e-9 && std::abs(contrast(white, white) - 1.0) < 1e-12, "white on black is 21 to 1, a colour on itself 1 to 1");
            Assertions::assertTrue(std::abs(contrast({118.0, 118.0, 118.0}, white) - 4.54) < 0.01, "the grey 767676 on white is 4.54 to 1, as the guidelines give it");
            // The words that were there before this scenario did not hold, over a white image: the scenario sees it.
            const Colour before = over(panel, 0.74, white);
            Assertions::assertTrue(contrast({154.0, 164.0, 175.0}, before) < 3.0 && contrast(muted, over(panel, numberOf(values, "--veil"), white)) > 4.5,
                                   "the labels as they were, 9aa4af through a veil of 0.74, were under 3 to 1");
        })
        .Execute();
}};

const speclab::Register findsItsLinkAgain{"The page of the window makes its link with the program again when it is lost", "app,unit", [] {
    return speclab::Test("APP-PAGE-002")
        .Then("before its first call the page asks WebFront to make a lost link again, hides the figures it last read while the program does not answer, and runs once however many times the program gives it its script; it reads everything again once linked; a control that was used while the link was lost is not sent again, and the page says that what became of it is not known", [] {
            const std::filesystem::path file = std::filesystem::path{WORLDBOLT_APP_DIR} / "ui" / "window.js";
            std::ifstream in{file};
            Assertions::require(in.good(), "the page of the window must be read: {}", file.string());
            const std::string page{std::istreambuf_iterator<char>{in}, std::istreambuf_iterator<char>{}};
            const auto once = page.find("if (globalThis.worldboltPage) return;");
            const auto asks = page.find("webFront.reconnect = {");
            const auto firstCall = page.find("webFront.cppFunction(");
            Assertions::require(once != std::string::npos && asks != std::string::npos && firstCall != std::string::npos, "the page guards itself, asks for its link, and calls");
            Assertions::assertTrue(once < asks && asks < firstCall, "in that order: a second copy asks for nothing, and no call is made before the link is kept");
            const auto again = page.find("webFront.onReconnect(");
            Assertions::require(again != std::string::npos, "the page follows its link");
            Assertions::assertTrue(page.find("read(true);", again) != std::string::npos, "linked again, it reads everything again");
            Assertions::assertTrue(page.contains("classList.add(\"unanswered\")") && page.contains("classList.remove(\"unanswered\")") && page.contains(".unanswered .stage > div, .unanswered .chart"),
                                   "while the program does not answer, the figures it last gave are not shown");
            std::size_t sent = 0;
            for (auto at = page.find("\"window.act\""); at != std::string::npos; at = page.find("\"window.act\"", at + 1)) {
                ++sent;
            }
            Assertions::assertEqual(2U, sent); // the other is that of a control that is held, which is said again and again, and no more once a call failed
            const auto said = page.find("await call(\"window.act\", id, `hold ${press}`)");
            Assertions::require(said != std::string::npos, "it is the one that is held");
            const std::string failed = page.substr(page.find("} catch {", said), 120);
            Assertions::assertTrue(failed.contains("lets();") && failed.contains("return;"), "the link lost, it is let go");
            Assertions::assertTrue(!page.contains("answered(\"window.act\"") && page.contains("Whether this was done is not known"), "a control is sent once, and what is not known is said");

            // The page of the browser asks for its link in the same way, and waits instead of going on by itself.
            std::ifstream other{std::filesystem::path{WORLDBOLT_APP_DIR} / "ui" / "workshop.js"};
            const std::string workshop{std::istreambuf_iterator<char>{other}, std::istreambuf_iterator<char>{}};
            Assertions::assertTrue(workshop.find("if (globalThis.worldboltPage) return;") < workshop.find("webFront.reconnect = {") &&
                                       workshop.find("webFront.reconnect = {") < workshop.find("webFront.cppFunction(") && workshop.contains("webFront.onReconnect("),
                                   "the page of the browser makes its link again too");
        })
        .Execute();
}};

const speclab::Register watchesAnArmedArm{"The page of the window says that it is alive while an arm is armed, and stops it with one key", "app,unit", [] {
    return speclab::Test("APP-PAGE-003")
        .Then("the page asks what is guarded one call after the other, 200 ms apart, by nothing that would go on without it; Escape is taken before anything else of the page has it, presses the same control as the button, and is not repeated; what is said when the program no longer answers was given by the program", [] {
            std::ifstream in{std::filesystem::path{WORLDBOLT_APP_DIR} / "ui" / "window.js"};
            Assertions::require(in.good(), "the page of the window must be read");
            const std::string page{std::istreambuf_iterator<char>{in}, std::istreambuf_iterator<char>{}};
            Assertions::assertTrue(page.contains("await Promise.race([call(\"window.guarded\", which)") && page.contains("setTimeout(watch, guarded ? 200 : 500);") && !page.contains("setInterval") && !page.contains("new Worker"),
                                   "it is asked by the page itself, once at a time");
            const auto key = page.find("    addEventListener(\"keydown\"");
            Assertions::require(key != std::string::npos && page.find("    addEventListener(\"keydown\"", key + 1) == std::string::npos, "the page takes one key, in one place");
            const std::string taken = page.substr(key, page.find("}, true);", key) + 9 - key);
            Assertions::require(taken.contains("guarded[4] !== \"1\" || event.key !== \"Escape\"") && taken.contains("event.stopImmediatePropagation();") && taken.contains("if (!event.repeat) release();"), "it is Escape, before all else: {}", taken);
            Assertions::assertTrue(page.contains("guardStop.addEventListener(\"click\", release);") && page.contains("guardWords.textContent = guarded[3];"), "the button does the same");
            // The space bar is of one button, when it has the focus: it is held as the pointer holds it.
            const auto hold = page.find("const holdable = (button, id) =>");
            Assertions::require(hold != std::string::npos, "a control can be held");
            const std::string held = page.substr(hold, page.find("const showBench", hold) - hold);
            for (const std::string_view lets : {"\"pointerup\"", "\"pointercancel\"", "\"lostpointercapture\"", "\"blur\", \"contextmenu\"]) button", "addEventListener(\"blur\", lets)", "addEventListener(\"pagehide\", lets)", "if (document.hidden) lets();", "\"keyup\""}) {
                Assertions::require(held.contains(lets), "{} lets it go", lets);
            }
            Assertions::assertTrue(held.contains("while (mine === press) {") && held.contains("await call(\"window.act\", id, `hold ${press}`)") && held.contains("pressed = Math.max(pressed + 1, Date.now());") && held.contains("if (!event.repeat) press();"),
                                   "it is said again only once the last was answered, with a number that grows each time it is pressed");
            Assertions::assertTrue(page.contains("if (note.textContent !== small) note.textContent = small;"), "the heading of a view follows what the view is: it said that an arm that moved was not armed");
        })
        .Execute();
}};

const speclab::Register hidesTheRest{"A screen of its own hides the rest of the window, and is shown first", "app,unit", [] {
    return speclab::Test("APP-PAGE-004")
        .Then("the page asks for that screen before the session, hides the panels where they are, so that their places are kept, lays grounds that let nothing through and stays under the band of what is guarded; a control changes in place, never under the pointer", [] {
            std::ifstream in{std::filesystem::path{WORLDBOLT_APP_DIR} / "ui" / "window.js"};
            Assertions::require(in.good(), "the page of the window must be read");
            const std::string page{std::istreambuf_iterator<char>{in}, std::istreambuf_iterator<char>{}};
            const auto first = page.find("await call(\"window.bench\", which)");
            Assertions::assertTrue(first != std::string::npos && first < page.find("await call(\"window.figures\", which)"), "it is asked first: the session is not seen before it");
            Assertions::assertTrue(page.contains(".benched .panel, .benched .caption { ${over ? \"visibility: hidden;\""), "a panel that is not laid out would be kept with no size");
            Assertions::assertTrue(page.contains(".bench > * { background: var(--deep);") && page.contains("--deep: #0e1116;") && ShownSession::ground == 0xFF0E1116U && page.contains(".bench .does { overflow-wrap: anywhere; background: rgb(var(--panel));"), "its grounds are whole");
            Assertions::assertTrue(page.contains(".bench .does > .where { margin-top: -12px; min-height: 40px; line-height: 20px;"), "what is said of a place has two lines, used or not: a box to tick does not go away from under the pointer when the words get longer");
            Assertions::assertTrue(page.contains("inset: 0; z-index: 2147483646;") && page.contains(".guard { position: fixed; z-index: 2147483647;"), "the band is above it");
            const auto from = page.find("const showBench = ");
            const std::string shows = page.substr(from, page.find("// ----- Charts", from) - from);
            Assertions::assertTrue(!shows.contains("replaceWith") && !shows.contains("benchMoves.replaceChildren") && !shows.contains("benchChecks.replaceChildren") && shows.contains("node.disabled = enabled !== \"1\";"), "its controls are changed, not replaced");
            Assertions::assertTrue(shows.contains("benchPart.style.width = `${Number(going[2]) * 100}%`;"), "the bar is as full as the scene says");
            Assertions::assertTrue(shows.contains("...heads.map(line(\"th\")), ...of(\"L\").map(line(\"td\"))") && shows.contains("element(kind, { textContent })"), "its table holds the words it is given, and computes none");
            Assertions::assertTrue(shows.contains("if (document.activeElement !== field || choices !== \"\") field.value = value;") && shows.contains("field.dataset.shown !== choices"), "what is being typed is left alone, and an open list is replaced only when what is listed changed");
            Assertions::assertTrue(page.contains("...(over ? [benchSeen] : [benchWords, benchTabled]), benchDoes)") && shows.contains("over ? [] : of(\"W\")") && shows.contains("rows(benchWords, listed);"), "beside the scene, the words of its drawing are listed");
        })
        .Execute();
}};

} // namespace
