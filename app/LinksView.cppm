// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - the workshop application
// Role: what each link of the machine gives, by the size of a transfer (ADR-012, point 2; roadmap,
//       A4): a curve for each link through its measures, both axes by powers of two, with the size
//       the engine moves its bytes by marked on it. A link has no one figure: a small transfer to a
//       card is paid mostly in waiting, and a small copy in host memory can stay in the caches of
//       the processor.
//
// Every point is a measure of this machine; between two points the line is drawn for the eye. The
// words are written here; a page only places them.

export module worldbolt.app.linksview;

import std;
import worldbolt.core;
import worldbolt.events;
import worldbolt.compute.inventory;
import worldbolt.compute.links;
import worldbolt.compute.vulkan;
import worldbolt.compute.machine;
import worldbolt.compute.vulkan.backend;
import worldbolt.app.engine;
import worldbolt.app.shown;
import worldbolt.app.devices;
import worldbolt.app.machineview;

export namespace worldbolt::app {

/// The colours of the curves, as a word reads: opacity, red, green, blue.
struct LinkColours {
    static constexpr std::uint32_t host = 0xFFC9D4E0U;    ///< Copies in host memory: pale.
    static constexpr std::uint32_t toCard = 0xFF7EE787U;  ///< To a card: green, as what is placed.
    static constexpr std::uint32_t fromCard = 0xFFD2A8FFU; ///< Back from it: violet, as what is fetched.
    static constexpr std::uint32_t storage = 0xFFF2CC60U; ///< Reads of the weights file: amber.
    static constexpr std::uint32_t grid = 0xFF26303AU;
    static constexpr std::uint32_t used = 0xFFFFFFFFU;    ///< Around the size the bytes went by: white.
};

/// A link to draw: its measures at rest, the same under load, and what the engine moved over it.
struct LinkShown {
    std::string name;  ///< "to the card".
    std::uint32_t colour{0};
    compute::Link link{};
    std::optional<compute::Link> loaded{};
    LinkTotals went{};
    std::string when{}; ///< The day of the measure.
};

/// The links of a survey that have a measure, with what `totals`, the events of a session, say went
/// over each; `domainName` says what the memory domains of these events are.
[[nodiscard]] std::vector<LinkShown> linksShown(const MachineSurvey& survey, const Totals& totals, const std::function<std::string(std::uint32_t)>& domainName) {
    std::vector<LinkShown> shown;
    const auto add = [&](std::string name, std::uint32_t colour, const std::optional<compute::Link>& link, const std::optional<compute::Link>& loaded, LinkTotals went, std::string when) {
        if (link && !link->measures.empty()) {
            shown.push_back({.name = std::move(name), .colour = colour, .link = *link, .loaded = loaded, .went = std::move(went), .when = when.empty() ? survey.when : std::move(when)});
        }
    };
    add("copies in host memory", LinkColours::host, survey.hostCopy, survey.hostCopyLoaded, {}, survey.hostCopyWhen);
    const auto& accelerators = survey.machine.inventory.accelerators;
    const auto cards = std::ranges::count_if(survey.cards, [](const auto& links) { return links.has_value(); });
    for (std::size_t i = 0; i < survey.cards.size() && i < accelerators.size(); ++i) {
        if (!survey.cards[i]) {
            continue;
        }
        const auto way = [&](compute::Link compute::CardLinks::*side, bool to) {
            const std::string name = cards > 1 ? std::format("card {}", i) : std::string{"the card"};
            const std::optional<compute::Link> loaded = i < survey.cardsLoaded.size() && survey.cardsLoaded[i] ? std::optional{(*survey.cardsLoaded[i]).*side} : std::nullopt;
            add(to ? "to " + name : "back from " + name, to ? LinkColours::toCard : LinkColours::fromCard, (*survey.cards[i]).*side, loaded, wentOver(totals, survey.machine.inventory, i, to, domainName),
                i < survey.cardWhen.size() ? survey.cardWhen[i] : std::string{});
        };
        way(&compute::CardLinks::toCard, true);
        way(&compute::CardLinks::fromCard, false);
    }
    add("reads of the weights file", LinkColours::storage, survey.storageRead, std::nullopt, {}, {});
    return shown;
}

/// Where a throughput and a size are in the plot of some links: both by powers of two.
struct LinksPlot {
    Area where{};
    double leastSize{0.0}; ///< The exponents at the edges.
    double mostSize{1.0};
    double leastRate{0.0};
    double mostRate{1.0};

    [[nodiscard]] float xOf(double bytes) const { return where.x + where.width * static_cast<float>((std::log2(std::max(bytes, 1.0)) - leastSize) / (mostSize - leastSize)); }
    [[nodiscard]] float yOf(double rate) const { return where.y + where.height * (1.0F - static_cast<float>((std::log2(std::max(rate, 1.0)) - leastRate) / (mostRate - leastRate))); }
};

/// The least area in which the links are drawn; in a smaller one it says so.
constexpr float linksLeastWidth = 420.0F;
constexpr float linksLeastHeight = 220.0F;

[[nodiscard]] LinksPlot plotOf(Area where, std::span<const LinkShown> links) {
    LinksPlot plot{.where = {where.x + 74.0F, where.y + 16.0F, where.width - 74.0F - 190.0F, where.height - 16.0F - 44.0F}};
    double leastSize = std::numeric_limits<double>::max();
    double mostSize = 0.0;
    double leastRate = std::numeric_limits<double>::max();
    double mostRate = 0.0;
    for (const LinkShown& link : links) {
        for (const compute::LinkMeasure& measure : link.link.measures) {
            leastSize = std::min(leastSize, std::log2(static_cast<double>(std::max<std::uint64_t>(measure.transferBytes, 1))));
            mostSize = std::max(mostSize, std::log2(static_cast<double>(std::max<std::uint64_t>(measure.transferBytes, 1))));
            leastRate = std::min(leastRate, std::log2(std::max(measure.medianBytesPerSecond(), 1.0)));
            mostRate = std::max(mostRate, std::log2(std::max(measure.medianBytesPerSecond(), 1.0)));
        }
    }
    if (leastSize > mostSize) {
        return plot;
    }
    plot.leastSize = leastSize;
    plot.mostSize = std::max(mostSize, leastSize + 1.0); // one size alone is still somewhere
    plot.leastRate = std::floor(leastRate);
    plot.mostRate = std::max(std::ceil(mostRate), plot.leastRate + 1.0);
    return plot;
}

/// The throughput the curve of a link passes at for a size: between two measures, along the line
/// drawn from one to the other; nothing outside what was measured.
[[nodiscard]] std::optional<double> alongTheCurve(const compute::Link& link, double bytes) {
    for (std::size_t i = 0; i < link.measures.size(); ++i) {
        const double at = static_cast<double>(link.measures[i].transferBytes);
        if (at == bytes) {
            return link.measures[i].medianBytesPerSecond();
        }
        if (i > 0 && bytes < at && bytes > static_cast<double>(link.measures[i - 1].transferBytes)) {
            const double before = static_cast<double>(link.measures[i - 1].transferBytes);
            const double part = std::log2(bytes / before) / std::log2(at / before);
            return std::exp2(std::lerp(std::log2(std::max(link.measures[i - 1].medianBytesPerSecond(), 1.0)), std::log2(std::max(link.measures[i].medianBytesPerSecond(), 1.0)), part));
        }
    }
    return std::nullopt;
}

/// The view of the links in an area of a scene: a curve for each, a dot at each measure, and a ring
/// on the curve at the size most of what the engine moved went by.
[[nodiscard]] DeviceDrawing drawLinks(Area where, std::span<const LinkShown> links) {
    using Shape = compute::VulkanBackend::Shape;
    DeviceDrawing drawing;
    if (where.width <= 0.0F || where.height <= 0.0F) {
        return drawing;
    }
    std::vector<Shape>& shapes = drawing.shapes;
    const auto words = [&](std::string text, float left, float top, float right, float bottom, CaptionPlace place) {
        drawing.captions.push_back({.text = std::move(text),
                                    .x = static_cast<double>((left - where.x) / where.width),
                                    .y = static_cast<double>((top - where.y) / where.height),
                                    .width = static_cast<double>((right - left) / where.width),
                                    .height = static_cast<double>((bottom - top) / where.height),
                                    .place = place});
    };
    const auto line = [&](float x0, float y0, float x1, float y1, float half, std::uint32_t colour) {
        shapes.push_back({.kind = Shape::Kind::Line, .x0 = x0, .y0 = y0, .x1 = x1, .y1 = y1, .radius = half, .colour = colour});
    };
    // The lines: each measure of each link, and what went over it.
    const auto told = [](const compute::Link& link) {
        std::string text;
        for (const compute::LinkMeasure& measure : link.measures) {
            text += std::format("{}{} at {}", text.empty() ? "" : ", ", throughput(measure.medianBytesPerSecond()), amount(static_cast<double>(measure.transferBytes)));
        }
        return text;
    };
    for (const LinkShown& link : links) {
        std::string name = link.name;
        name.front() = static_cast<char>(std::toupper(static_cast<unsigned char>(name.front())));
        std::string text = std::format("{} a transfer: the median of {} passes for each size, at rest, measured {}", told(link.link), link.link.measures.front().passes, link.when);
        if (link.loaded && !link.loaded->measures.empty()) {
            text += std::format("; while {} other threads compute, {}", link.loaded->busyThreads, told(*link.loaded));
        }
        if (link.went.transfers != 0) {
            text += std::format("; the session moved {}", toldOf(link.went));
        }
        drawing.rows.emplace_back(std::move(name), std::move(text));
    }
    drawing.rows.emplace_back("The curves", "a dot is a measure of this machine; between two of them the line is drawn for the eye. Both axes go by powers of two: a step up is twice the throughput. "
                                            "A small transfer to a card, or a small read, is paid mostly in what it takes to ask for it. A small copy in host memory can stay in the caches of the processor: it is then not a measure of that memory. A link without a measure is not here: the view of the machine says why");
    drawing.rows.emplace_back("The rings", "where the size that most bytes of the session went by falls on the curve of a link; no ring when nothing was moved, or by a size outside those measured");

    shapes.push_back({.x0 = where.x, .y0 = where.y, .x1 = where.x + where.width, .y1 = where.y + where.height, .radius = 10.0F, .colour = DeviceColours::backdrop});
    if (links.empty() || where.width < linksLeastWidth || where.height < linksLeastHeight) {
        words(links.empty() ? "no link of this machine was measured" : "this view is too small for the links: enlarge it", where.x + 8.0F, where.y + 8.0F, where.x + where.width - 8.0F,
              where.y + where.height - 8.0F, CaptionPlace::Inside);
        return drawing;
    }
    const LinksPlot plot = plotOf(where, links);
    const float right = plot.where.x + plot.where.width;
    const float bottom = plot.where.y + plot.where.height;
    // Throughputs: a line every so many powers of two, so that their words stay apart.
    const double rates = plot.mostRate - plot.leastRate;
    const double every = std::max(1.0, std::ceil(rates * 22.0 / static_cast<double>(plot.where.height)));
    for (double exponent = plot.leastRate; exponent <= plot.mostRate; exponent += every) {
        const float y = plot.yOf(std::exp2(exponent));
        line(plot.where.x, y, right, y, 0.5F, LinkColours::grid);
        words(throughput(std::exp2(exponent)), where.x + 2.0F, y - 8.0F, plot.where.x - 6.0F, y + 8.0F, CaptionPlace::Middle);
    }
    // Sizes: those that were measured.
    std::set<std::uint64_t> sizes;
    for (const LinkShown& link : links) {
        for (const compute::LinkMeasure& measure : link.link.measures) {
            sizes.insert(measure.transferBytes);
        }
    }
    float lastWords = -std::numeric_limits<float>::max();
    for (const std::uint64_t size : sizes) {
        const float x = plot.xOf(static_cast<double>(size));
        line(x, plot.where.y, x, bottom, 0.5F, LinkColours::grid);
        if (x - lastWords >= 56.0F) {
            words(amount(static_cast<double>(size)), x - 32.0F, bottom + 3.0F, x + 32.0F, bottom + 19.0F, CaptionPlace::Middle);
            lastWords = x;
        }
    }
    words("bytes in a transfer", plot.where.x, bottom + 20.0F, right, bottom + 38.0F, CaptionPlace::Middle);

    // The curves, then their names at their ends, from the top, each under the one before when they are close.
    struct End {
        float y;
        const LinkShown* link;
    };
    std::vector<End> ends;
    for (const LinkShown& link : links) {
        const auto& measures = link.link.measures;
        for (std::size_t i = 0; i < measures.size(); ++i) {
            const float x = plot.xOf(static_cast<double>(measures[i].transferBytes));
            const float y = plot.yOf(measures[i].medianBytesPerSecond());
            if (i > 0) {
                line(plot.xOf(static_cast<double>(measures[i - 1].transferBytes)), plot.yOf(measures[i - 1].medianBytesPerSecond()), x, y, 1.1F, link.colour);
            }
            shapes.push_back({.x0 = x - 3.0F, .y0 = y - 3.0F, .x1 = x + 3.0F, .y1 = y + 3.0F, .radius = 3.0F, .colour = link.colour});
        }
        if (link.went.transfers != 0) {
            const double usual = static_cast<double>(link.went.usualBytes());
            if (const auto rate = alongTheCurve(link.link, usual); rate) {
                const float x = plot.xOf(usual);
                const float y = plot.yOf(*rate);
                shapes.push_back({.x0 = x - 7.0F, .y0 = y - 7.0F, .x1 = x + 7.0F, .y1 = y + 7.0F, .radius = 7.0F, .outline = 1.8F, .colour = LinkColours::used});
            }
        }
        ends.push_back({plot.yOf(measures.back().medianBytesPerSecond()), &link});
    }
    std::ranges::stable_sort(ends, {}, &End::y);
    float next = plot.where.y - 8.0F;
    const float lowest = where.y + where.height - 4.0F;
    // Two lines of words for each link when there is room for all, the name alone when there is not; and when even
    // the names are too many, those without room are counted, and are in the lines of the view as the others are.
    const bool rated = 40.0F * static_cast<float>(ends.size()) <= lowest - next;
    const float tall = rated ? 40.0F : 20.0F;
    const auto fitting = static_cast<std::size_t>((lowest - next) / tall);
    const std::size_t named = ends.size() <= fitting ? ends.size() : fitting - 1;
    if (named < ends.size()) {
        words(std::format("and {} more, in the lines", ends.size() - named), right + 24.0F, lowest - tall, where.x + where.width - 4.0F, lowest, CaptionPlace::Told);
    }
    const float lowestName = named < ends.size() ? lowest - tall : lowest;
    for (std::size_t i = 0; i < named; ++i) {
        const float room = lowestName - tall * static_cast<float>(named - i);
        const float top = std::max(next, std::min(ends[i].y - 0.5F * tall, room));
        shapes.push_back({.x0 = right + 12.0F, .y0 = top + 4.0F, .x1 = right + 18.0F, .y1 = top + tall - 4.0F, .radius = 2.0F, .colour = ends[i].link->colour});
        const compute::LinkMeasure& last = ends[i].link->link.measures.back();
        words(rated ? std::format("{}\n{} at {}", ends[i].link->name, throughput(last.medianBytesPerSecond()), amount(static_cast<double>(last.transferBytes))) : ends[i].link->name, right + 24.0F,
              top, where.x + where.width - 4.0F, top + tall, CaptionPlace::Told);
        next = top + tall;
    }
    return drawing;
}

} // namespace worldbolt::app
