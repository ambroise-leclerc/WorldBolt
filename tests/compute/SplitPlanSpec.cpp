// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/compute
// Role: scenarios for the plan on one or two executors as a file: its text, its identity, what
//       moves at each step, and every file that is refused.

import std;
import speclab;
import worldbolt.core;
import worldbolt.compute.splitplan;

#include "../TempFile.hpp"

namespace {

using namespace worldbolt;
using namespace worldbolt::compute;
using speclab::core::Assertions;
using worldbolt::test::TempFile;

const speclab::Register planIsData{"A plan on two executors is a text with an identity, read back as it was or refused", "compute,unit", [] {
    return speclab::Test("CMP-PLAN-007")
        .Then("what moves is found from who computes what; the text is the documented one and its identity changes with each thing it says; a file that was changed, cut short or says no whole plan is refused with its line", [] {
            const PlanSegment card{.firstBlock = 1, .lastBlock = 6, .backend = "Vulkan", .accelerator = 0, .precision = "float32", .weightBytes = 600, .device = "a card (a driver)"};
            const PlanSegment host{.firstBlock = 7, .lastBlock = 12, .backend = "AVX2", .accelerator = {}, .precision = "float32", .weightBytes = 700, .device = ""};
            // 10 bytes are given to a step, 20 go from a block to the next, 30 are its result.
            using Transfers = std::vector<StepTransfer>;
            const auto swapped = [&](PlanSegment first, PlanSegment second) {
                std::swap(first.firstBlock, second.firstBlock);
                std::swap(first.lastBlock, second.lastBlock);
                return std::vector{second, first};
            };
            Assertions::assertTrue(transfersOf(std::vector{card, host}, 10, 20, 30) == Transfers{{"host", "accelerator 0", 10}, {"accelerator 0", "host", 20}}, "the card first: its input goes there, its tokens come back");
            Assertions::assertTrue(transfersOf(swapped(card, host), 10, 20, 30) == Transfers{{"host", "accelerator 0", 20}, {"accelerator 0", "host", 30}}, "the card second: the tokens go there, the result comes back");
            Assertions::assertTrue(transfersOf(std::vector{card}, 10, 20, 30) == Transfers{{"host", "accelerator 0", 10}, {"accelerator 0", "host", 30}}, "the card alone");
            Assertions::assertTrue(transfersOf(std::vector{host}, 10, 20, 30).empty(), "the processor alone moves nothing");
            PlanSegment other = card;
            other.accelerator = 1;
            other.firstBlock = 7;
            other.lastBlock = 12;
            Assertions::assertTrue(transfersOf(std::vector{card, other}, 10, 20, 30) ==
                                       Transfers{{"host", "accelerator 0", 10}, {"accelerator 0", "host", 20}, {"host", "accelerator 1", 20}, {"accelerator 1", "host", 30}},
                                   "from one card to another the tokens go through host memory, which is two transfers");

            other.precision = "float16";
            Assertions::assertTrue(transfersOf(std::vector{card, other}, 12, 20, 32) ==
                                       Transfers{{"host", "accelerator 0", 12}, {"accelerator 0", "host", 20}, {"host", "accelerator 1", 10}, {"accelerator 1", "host", 16}},
                                   "to and from a card that holds 16-bit floats, half of it moves");

            const std::string sha(64, 'a');
            const std::string program(64, 'b');
            const SplitPlan plan{.weights = sha, .program = program, .blocks = 12, .heads = 6, .budget = 1000, .segments = {card, host}, .transfers = transfersOf(std::vector{card, host}, 10, 20, 30)};
            const std::string text = "WBPLAN 1\nw\t" + sha + "\np\t" + program + "\t12\t6\nb\t1000\ns\t1\t6\tVulkan\t0\tfloat32\t600\ta card (a driver)\ns\t7\t12\tAVX2\t-\tfloat32\t700\t\n"
                                     "t\thost\taccelerator 0\t10\nt\taccelerator 0\thost\t20\n";
            Assertions::assertTrue(textOf(plan) == text, textOf(plan));
            Assertions::assertTrue(plan.movedPerStep() == std::pair<std::uint64_t, std::uint64_t>{10, 20}, "10 bytes placed and 20 brought back");
            Assertions::assertTrue(describe(plan).contains(identityOf(plan) + ": blocks 1 to 6 on the Vulkan backend, on accelerator 0 (a card (a driver)); blocks 7 to 12 on the AVX2 backend, on the processor\n") &&
                                       describe(plan).contains("weights, placed once: 600 B and 700 B") && describe(plan).contains("the first may hold 1000 B at most") &&
                                       describe(plan).contains("at each image, 20 B from accelerator 0 to host"),
                                   describe(plan));
            for (const auto& [what, change] : std::initializer_list<std::pair<std::string_view, std::function<void(SplitPlan&)>>>{
                     {"weights", [](SplitPlan& p) { p.weights[0] = 'c'; }},
                     {"budget", [](SplitPlan& p) { p.budget.reset(); }},
                     {"driver", [](SplitPlan& p) { p.segments[0].device += "2"; }},
                     {"blocks", [](SplitPlan& p) { p.segments[0].lastBlock = 5; p.segments[1].firstBlock = 6; }},
                     {"bytes", [](SplitPlan& p) { p.transfers[0].bytes = 11; }}}) {
                SplitPlan changed = plan;
                change(changed);
                Assertions::assertTrue(identityOf(changed) != identityOf(plan) && whyNotHeld(plan, changed).has_value(), std::format("another {} is another plan", what));
            }
            Assertions::assertTrue(!whyNotHeld(plan, plan).has_value(), "a plan holds for itself");

            const auto put = [](const TempFile& file, std::string_view bytes) {
                std::ofstream out{file.path(), std::ios::binary | std::ios::trunc};
                out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
            };
            const auto closed = [](const std::string& lines) { return lines + "z\t" + digestOfText(lines) + "\n"; };
            const TempFile file{"plan.wbplan"};
            put(file, closed(text));
            Assertions::require(readPlan(file.path()).has_value() && *readPlan(file.path()) == plan, "the documented text is a plan");
            const std::string head = "WBPLAN 1\nw\t" + sha + "\np\t" + program + "\t12\t6\n";
            const std::string first = "s\t1\t6\tVulkan\t0\tfloat32\t600\ta card\n";
            for (const auto& [broken, what] : std::initializer_list<std::pair<std::string, std::string_view>>{
                     {"", "an empty file"},
                     {"WBPLAN 2\n", "another version"},
                     {text, "a plan without its last line"},
                     {text.substr(0, 40), "a line cut short"},
                     {closed(text) + "t\thost\thost\t1\n", "a line after the last"},
                     {closed(text).replace(closed(text).find("b\t1000"), 6, "b\t2000"), "a budget that was changed"},
                     {closed(head + first), "blocks nobody computes"},
                     {closed(head + first + "s\t8\t12\tAVX2\t-\tfloat32\t1\t\n"), "a block between two segments"},
                     {closed(head + first + "s\t6\t12\tAVX2\t-\tfloat32\t1\t\n"), "a block in two segments"},
                     {closed(head + first + "s\t7\t13\tAVX2\t-\tfloat32\t1\t\n"), "a block the model does not have"},
                     {closed(head + "s\t1\t12\tAVX2\tnone\tfloat32\t1\t\n"), "an accelerator that is no number"},
                     {closed("WBPLAN 1\np\t" + program + "\t12\t6\ns\t1\t12\tAVX2\t-\tfloat32\t1\t\n"), "no weights"},
                     {closed("WBPLAN 1\nw\tshort\n"), "weights that are no digest"},
                     {closed("WBPLAN 1\nw\t" + sha + "\np\t" + program + "\t0\t6\n"), "a model of no block"},
                     {closed(text + "x\tsomething\n"), "a line of another kind"},
                     {std::string(70000, 'x'), "a file longer than a plan"}}) {
                put(file, broken);
                const auto refused = readPlan(file.path());
                Assertions::require(!refused.has_value() && refused.error().code == ErrorCode::Format && refused.error().message.contains("line "), "{} is refused with its line", what);
            }
            Assertions::assertTrue(!readPlan("/nonexistent/none.wbplan").has_value(), "a file that is not there is said");
        })
        .Execute();
}};

} // namespace
