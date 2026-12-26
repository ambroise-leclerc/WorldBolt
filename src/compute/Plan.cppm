// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.compute.plan
// Role: where and how a model is computed on a machine (ADR-012). A *program* is what a model asks
//       of a backend, recorded by a backend that computes nothing. An *executor* is what a backend
//       offers. A *plan* puts a program on executors: it says what each memory domain holds, which
//       transfers go over which measured links, and it is refused when it exceeds a memory or
//       relies on a link that was not measured. A plan is data: it has a text and an identity.
//       For now a plan has one segment on one executor.

export module worldbolt.compute.plan;

import std;
import worldbolt.core;
import worldbolt.compute.inventory;
import worldbolt.compute.links;
import worldbolt.compute.tensor;
import worldbolt.compute.sha256;
import worldbolt.compute.backend;

export namespace worldbolt::compute {

// ---------------------------------------------------------------------------------------------
// Program
// ---------------------------------------------------------------------------------------------

/// One operation a model asked for, with the shapes of its operands and of its result.
struct OperationRecord {
    std::string name{};
    std::vector<std::vector<std::size_t>> operands{};
    std::vector<std::size_t> result{};
    bool operator==(const OperationRecord&) const = default;
};

/// What an attention makes on its way: a table of one number for each head, each query and each key, and the
/// multiplications that give it.
struct AttentionTable {
    std::uint64_t numbers{0};
    std::uint64_t multiplications{0};
};

/// What a model asks of a backend: once when it is assembled, then at every step.
struct Program {
    std::uint64_t weightBytes{0};         ///< Placed when the model is assembled, and kept.
    std::uint64_t placedBytesPerStep{0};  ///< Moved to where the backend computes, at each step.
    std::uint64_t fetchedBytesPerStep{0}; ///< Moved back, at each step.
    std::uint64_t resultBytesPerStep{0};  ///< The results of the operations of a step, all together.
    std::uint64_t largestTensorBytes{0};  ///< The largest tensor placed or produced.
    std::vector<OperationRecord> operations{}; ///< The operations of a step, in the order they are asked.
    /// The table of each attention of a step, in their order: an executor that computes an attention in several kernels
    /// keeps such tables between them. They follow from the operations, and are no part of the digest.
    std::vector<AttentionTable> attentions{};
};

/// The digest of a program: two programs with the same digest ask the same of a backend.
[[nodiscard]] std::string digestOf(const Program& program) {
    std::string text = std::format("weights {} placed {} fetched {} results {} largest {}\n", program.weightBytes,
                                   program.placedBytesPerStep, program.fetchedBytesPerStep, program.resultBytesPerStep,
                                   program.largestTensorBytes);
    for (const OperationRecord& operation : program.operations) {
        text += std::format("{} {} -> {}\n", operation.name, operation.operands, operation.result);
    }
    return sha256(std::span<const std::uint8_t>{reinterpret_cast<const std::uint8_t*>(text.data()), text.size()});
}

/// A backend that computes nothing and records what it is asked: a model assembled on it and run
/// for one step gives its program, at the cost of no arithmetic. It checks shapes as the
/// reference does. What it "holds" has no elements; what is fetched from it is zeros.
class TracingBackend final : public Backend {
public:
    [[nodiscard]] std::string_view name() const noexcept override { return "tracing"; }
    [[nodiscard]] ElementType precision() const noexcept override { return ElementType::Float32; }
    [[nodiscard]] DomainId domain() const noexcept override { return hostDomain; }

    /// From this call on, what is asked belongs to a step and no longer to the assembly.
    void beginStep() const {
        const std::lock_guard lock{mutex_};
        inStep_ = true;
    }

    /// What was recorded so far.
    [[nodiscard]] Program program() const {
        const std::lock_guard lock{mutex_};
        return program_;
    }

    [[nodiscard]] Result<Tensor> place(Tensor tensor) const override {
        if (tensor.heldElements() != nullptr) {
            if (tensor.heldElements()->holder() == this) {
                return tensor;
            }
            return fail(ErrorCode::InvalidArgument, "another executor holds this tensor: fetch it through its own backend first");
        }
        const std::lock_guard lock{mutex_};
        (inStep_ ? program_.placedBytesPerStep : program_.weightBytes) += tensor.byteSize();
        program_.largestTensorBytes = std::max<std::uint64_t>(program_.largestTensorBytes, tensor.byteSize());
        return traced({tensor.shape().begin(), tensor.shape().end()});
    }

    [[nodiscard]] Result<Tensor> fetch(Tensor tensor) const override {
        if (tensor.heldElements() == nullptr) {
            return tensor;
        }
        if (const auto mine = own(tensor); !mine) {
            return std::unexpected(mine.error());
        }
        const std::lock_guard lock{mutex_};
        program_.fetchedBytesPerStep += tensor.byteSize();
        return Tensor::create({tensor.shape().begin(), tensor.shape().end()});
    }

    [[nodiscard]] Result<Tensor> linear(const Tensor& input, const Tensor& weight, const Tensor& bias) const override {
        if (const auto mine = own(input, weight, bias); !mine) {
            return std::unexpected(mine.error());
        }
        if (input.rank() != 2 || weight.rank() != 2 || bias.rank() != 1 || weight.shape()[1] != input.shape()[1] ||
            bias.shape()[0] != weight.shape()[0]) {
            return fail(ErrorCode::ShapeMismatch, "the operands of a linear layer do not fit each other");
        }
        return record("linear", {&input, &weight, &bias}, {input.shape()[0], weight.shape()[0]});
    }

    [[nodiscard]] Result<Tensor> gelu(const Tensor& input) const override {
        if (const auto mine = own(input); !mine) {
            return std::unexpected(mine.error());
        }
        return record("gelu", {&input}, {input.shape().begin(), input.shape().end()});
    }

    [[nodiscard]] Result<Tensor> add(const Tensor& first, const Tensor& second) const override {
        if (const auto mine = own(first, second); !mine) {
            return std::unexpected(mine.error());
        }
        if (!std::ranges::equal(first.shape(), second.shape())) {
            return fail(ErrorCode::ShapeMismatch, "two tensors of different shapes cannot be added");
        }
        return record("add", {&first, &second}, {first.shape().begin(), first.shape().end()});
    }

    [[nodiscard]] Result<Tensor> concatenateColumns(std::span<const Tensor* const> parts) const override {
        if (parts.empty()) {
            return fail(ErrorCode::InvalidArgument, "there is nothing to concatenate");
        }
        std::size_t columns = 0;
        for (const Tensor* part : parts) {
            if (const auto mine = own(*part); !mine) {
                return std::unexpected(mine.error());
            }
            if (part->rank() != 2 || parts.front()->rank() != 2 || part->shape()[0] != parts.front()->shape()[0]) {
                return fail(ErrorCode::ShapeMismatch, "matrices with different numbers of rows cannot be put side by side");
            }
            columns += part->shape()[1];
        }
        return record("concatenateColumns", parts, {parts.front()->shape()[0], columns});
    }

    [[nodiscard]] Result<Tensor> meanOfRows(const Tensor& input) const override {
        if (const auto mine = own(input); !mine) {
            return std::unexpected(mine.error());
        }
        if (input.rank() != 2) {
            return fail(ErrorCode::ShapeMismatch, "the operand of a mean of rows must have 2 dimensions");
        }
        return record("meanOfRows", {&input}, {1, input.shape()[1]});
    }

    [[nodiscard]] Result<Tensor> repeatRow(const Tensor& row, std::size_t rows) const override {
        if (const auto mine = own(row); !mine) {
            return std::unexpected(mine.error());
        }
        if (row.rank() != 2 || row.shape()[0] != 1) {
            return fail(ErrorCode::ShapeMismatch, "only a matrix of one row can be repeated");
        }
        return record("repeatRow", {&row}, {rows, row.shape()[1]});
    }

    [[nodiscard]] Result<Tensor> clamp(const Tensor& input, float low, float high) const override {
        if (!(low <= high)) {
            return fail(ErrorCode::InvalidArgument, "the bounds of a clamp are not ordered");
        }
        if (const auto mine = own(input); !mine) {
            return std::unexpected(mine.error());
        }
        return record("clamp", {&input}, {input.shape().begin(), input.shape().end()});
    }

    [[nodiscard]] Result<Tensor> normaliseRows(const Tensor& input, const Tensor& weight, const Tensor& bias, float epsilon) const override {
        if (const auto mine = own(input, weight, bias); !mine) {
            return std::unexpected(mine.error());
        }
        if (input.rank() != 2 || weight.rank() != 1 || bias.rank() != 1 || input.shape()[1] == 0 || weight.shape()[0] != input.shape()[1] ||
            bias.shape()[0] != input.shape()[1]) {
            return fail(ErrorCode::ShapeMismatch, "the operands of a normalisation of rows do not fit each other");
        }
        if (!(epsilon >= 0.0F)) {
            return fail(ErrorCode::InvalidArgument, "what is added to the variance of a row is not negative");
        }
        return record("normalise_rows", {&input, &weight, &bias}, {input.shape().begin(), input.shape().end()});
    }

    [[nodiscard]] Result<Tensor> turnPairs(const Tensor& input, const Tensor& cosines, const Tensor& sines) const override {
        if (const auto mine = own(input, cosines, sines); !mine) {
            return std::unexpected(mine.error());
        }
        if (auto fits = pairsFit(input, cosines, sines); !fits) {
            return std::unexpected(fits.error());
        }
        return record("turn_pairs", {&input, &cosines, &sines}, {input.shape().begin(), input.shape().end()});
    }
    [[nodiscard]] Result<Tensor> attention(const Tensor& queries, const Tensor& keys, const Tensor& values, std::size_t heads) const override {
        return attended(queries, keys, values, heads, nullptr);
    }
    [[nodiscard]] Result<Tensor> biasedAttention(const Tensor& queries, const Tensor& keys, const Tensor& values, const Tensor& bias) const override {
        if (const auto mine = own(bias); !mine) {
            return std::unexpected(mine.error());
        }
        if (const auto fits = biasFits(queries, keys, bias); !fits) {
            return std::unexpected(fits.error());
        }
        return attended(queries, keys, values, bias.shape()[0], &bias);
    }

private:
    /// Records an attention, with a bias or with none.
    [[nodiscard]] Result<Tensor> attended(const Tensor& queries, const Tensor& keys, const Tensor& values, std::size_t heads, const Tensor* bias) const {
        if (const auto mine = own(queries, keys, values); !mine) {
            return std::unexpected(mine.error());
        }
        if (queries.rank() != 2 || keys.rank() != 2 || values.rank() != 2) {
            return fail(ErrorCode::ShapeMismatch, "an attention takes three matrices: queries, keys and values");
        }
        if (heads == 0 || queries.shape()[1] == 0 || queries.shape()[1] % heads != 0) {
            return fail(ErrorCode::InvalidArgument, std::format("{} columns cannot be shared out to {} heads", queries.shape()[1], heads));
        }
        if (keys.shape()[1] != queries.shape()[1] || values.shape()[1] != queries.shape()[1] || values.shape()[0] != keys.shape()[0] || keys.shape()[0] == 0) {
            return fail(ErrorCode::ShapeMismatch, "the operands of an attention do not fit each other");
        }
        // The heads are part of what is asked: two attentions of the same operands and other heads are not the same operation.
        const std::vector<std::size_t> shape{queries.shape()[0], queries.shape()[1]};
        auto result = bias != nullptr ? record(std::format("biased attention of {} heads", heads), {&queries, &keys, &values, bias}, shape)
                                      : record(std::format("attention of {} heads", heads), {&queries, &keys, &values}, shape);
        if (result) {
            const std::lock_guard lock{mutex_};
            const std::uint64_t numbers = std::uint64_t{heads} * queries.shape()[0] * keys.shape()[0];
            program_.attentions.push_back({.numbers = numbers, .multiplications = numbers * (queries.shape()[1] / heads)});
        }
        return result;
    }

    /// What a traced tensor holds: nothing, in the name of this backend.
    class Nothing final : public HeldElements {
    public:
        explicit Nothing(const void* holder) : holder_{holder} {}
        [[nodiscard]] const void* holder() const noexcept override { return holder_; }

    private:
        const void* holder_;
    };

    [[nodiscard]] Result<Tensor> traced(std::vector<std::size_t> shape) const {
        return Tensor::held(std::move(shape), ElementType::Float32, hostDomain, std::make_shared<Nothing>(this));
    }

    template <typename... Tensors>
    [[nodiscard]] Result<void> own(const Tensors&... tensors) const {
        for (const Tensor* tensor : {&tensors...}) {
            if (tensor->heldElements() == nullptr || tensor->heldElements()->holder() != this) {
                return fail(ErrorCode::InvalidArgument, "an operand was not placed on the backend that is asked to compute on it");
            }
        }
        return {};
    }

    [[nodiscard]] Result<Tensor> record(std::string_view name, std::span<const Tensor* const> operands,
                                        std::vector<std::size_t> shape) const {
        auto result = traced(shape);
        if (!result) {
            return result;
        }
        OperationRecord operation{.name = std::string{name}, .operands = {}, .result = std::move(shape)};
        for (const Tensor* operand : operands) {
            operation.operands.emplace_back(operand->shape().begin(), operand->shape().end());
        }
        const std::lock_guard lock{mutex_};
        program_.resultBytesPerStep += result->byteSize();
        program_.largestTensorBytes = std::max<std::uint64_t>(program_.largestTensorBytes, result->byteSize());
        program_.operations.push_back(std::move(operation));
        return result;
    }
    [[nodiscard]] Result<Tensor> record(std::string_view name, std::initializer_list<const Tensor*> operands,
                                        std::vector<std::size_t> shape) const {
        return record(name, std::span<const Tensor* const>{operands.begin(), operands.size()}, std::move(shape));
    }

    mutable std::mutex mutex_;
    mutable Program program_;
    mutable bool inStep_{false};
};

// ---------------------------------------------------------------------------------------------
// Executors and what was measured
// ---------------------------------------------------------------------------------------------

/// What a backend offers a plan.
struct Executor {
    std::string name{};   ///< The backend's name: "reference", "AVX2", "Vulkan".
    std::string device{}; ///< The adapter and its driver. Empty for the processor.
    /// The accelerator it computes on, as the inventory numbers it. Absent: the processor.
    std::optional<std::size_t> accelerator{};
    DomainId domain{hostDomain}; ///< The memory domain its tensors are in.
    ElementType precision{ElementType::Float32};
    /// True when it holds its tensors: every operand is placed and every result fetched, which
    /// takes transfers. False when it computes on what the program reads.
    bool holdsItsTensors{false};
    std::optional<std::uint64_t> largestTensorBytes{}; ///< Absent: no limit of its own.
    /// The multiplications of an attention from which it is computed at once, with what was asked before it, and what is
    /// kept between kernels given back. Absent: it may all be kept until the step is fetched.
    std::optional<std::uint64_t> attentionAtOnce{};
};

/// The executor a backend is, on the accelerator the inventory numbers `accelerator`.
[[nodiscard]] Executor executorOf(const Backend& backend, std::optional<std::size_t> accelerator = {},
                                  std::optional<std::uint64_t> largestTensorBytes = {}, std::optional<std::uint64_t> attentionAtOnce = {}) {
    return {.name = std::string{backend.name()},
            .device = backend.device(),
            .accelerator = accelerator,
            .domain = backend.domain(),
            .precision = backend.precision(),
            .holdsItsTensors = accelerator.has_value(),
            .largestTensorBytes = largestTensorBytes,
            .attentionAtOnce = attentionAtOnce};
}

/// The most numbers of the tables of attentions that `executor` keeps together: those of the attentions that wait for
/// one that is computed at once, and that one.
[[nodiscard]] std::uint64_t tablesTogether(const Program& program, const Executor& executor) {
    std::uint64_t together = 0;
    std::uint64_t most = 0;
    for (const AttentionTable& table : program.attentions) {
        together += table.numbers;
        most = std::max(most, together);
        if (executor.attentionAtOnce && table.multiplications >= *executor.attentionAtOnce) {
            together = 0;
        }
    }
    return most;
}

/// The links measured on a machine that a plan may rely on. A link that is absent, or has no
/// measure, was not measured: it is unknown (ADR-012).
struct MeasuredLinks {
    std::optional<Link> hostToHost{};
    /// By accelerator number: from host memory to it, and back.
    std::map<std::size_t, Link> toAccelerator{};
    std::map<std::size_t, Link> fromAccelerator{};
};

// ---------------------------------------------------------------------------------------------
// Plan
// ---------------------------------------------------------------------------------------------

/// Something a plan keeps in a memory domain. Each real allocation is counted once.
struct Holding {
    DomainId domain{};
    std::string what{};
    std::uint64_t bytes{0};
    bool operator==(const Holding&) const = default;
};

/// What a plan keeps in one memory domain, against what the domain has.
struct DomainUse {
    DomainId domain{};
    std::string name{};
    std::uint64_t bytes{0};
    /// What the domain has available. Absent: not given. The plan then holds only if its
    /// allocations are obtained; nothing is assumed in their place.
    std::optional<std::uint64_t> availableBytes{};
};

/// One transfer of a step and the measure of the link it relies on.
struct PlannedTransfer {
    std::string from{};
    std::string to{};
    std::uint64_t bytes{0};
    LinkMeasure reliedOn{}; ///< The measure of the link whose transfer size is nearest.
    /// The time this transfer would take at the median throughput of that measure.
    [[nodiscard]] double estimatedSeconds() const noexcept {
        const double throughput = reliedOn.medianBytesPerSecond();
        return throughput > 0.0 ? static_cast<double>(bytes) / throughput : 0.0;
    }
};

struct ExecutionPlan {
    Executor executor{};
    std::string programDigest{};
    std::size_t operations{0}; ///< All in one segment, on the one executor.
    std::vector<Holding> holdings{};
    std::vector<DomainUse> domains{};
    std::vector<PlannedTransfer> transfersPerStep{};

    /// The time the transfers of a step would take, from the links alone.
    [[nodiscard]] double estimatedTransferSeconds() const noexcept {
        double seconds = 0.0;
        for (const PlannedTransfer& transfer : transfersPerStep) {
            seconds += transfer.estimatedSeconds();
        }
        return seconds;
    }
};

[[nodiscard]] std::string planBytes(std::uint64_t bytes) {
    static constexpr std::array<std::string_view, 5> units{"B", "KiB", "MiB", "GiB", "TiB"};
    auto value = static_cast<double>(bytes);
    std::size_t unit = 0;
    while (value >= 1024.0 && unit + 1 < units.size()) {
        value /= 1024.0;
        ++unit;
    }
    return unit == 0 || value >= 100.0 || value == std::floor(value) ? std::format("{:.0f} {}", value, units[unit])
                                                                     : std::format("{:.1f} {}", value, units[unit]);
}

/// The text of a plan: what is printed, compared and stored. It holds no time. With
/// `withAvailableMemory` it also says what each memory domain had available when the plan was
/// made, which changes from one run to the next; without, two runs on the same machine with the
/// same model and the same choice give the same text.
[[nodiscard]] std::string describe(const ExecutionPlan& plan, bool withAvailableMemory = true) {
    const Executor& executor = plan.executor;
    std::string out = std::format("one segment of {} operations on the {} backend, {}", plan.operations, executor.name,
                                  toString(executor.precision));
    out += executor.accelerator ? std::format(", on accelerator {} ({})\n", *executor.accelerator, executor.device)
                                : std::string{", on the processor\n"};
    out += std::format("program {}\n", plan.programDigest.substr(0, 12));
    for (const DomainUse& use : plan.domains) {
        out += std::format("{}: {}", use.name, planBytes(use.bytes));
        if (withAvailableMemory) {
            out += use.availableBytes ? std::format(" of {} available", planBytes(*use.availableBytes))
                                      : std::string{", available memory unknown: holds only if the allocations are obtained"};
        }
        out += '\n';
        for (const Holding& holding : plan.holdings) {
            if (holding.domain == use.domain) {
                out += std::format("  {} {}\n", planBytes(holding.bytes), holding.what);
            }
        }
    }
    if (plan.transfersPerStep.empty()) {
        out += "no transfer: the executor computes on what the program reads\n";
    }
    for (const PlannedTransfer& transfer : plan.transfersPerStep) {
        out += std::format("each step {} from {} to {}, on the link measured at {} per transfer\n", planBytes(transfer.bytes),
                           transfer.from, transfer.to, planBytes(transfer.reliedOn.transferBytes));
    }
    return out;
}

/// What names a plan in a result: the first digits of the digest of its text, without what the
/// memory domains had available.
[[nodiscard]] std::string identityOf(const ExecutionPlan& plan) {
    const std::string text = describe(plan, false);
    return sha256(std::span<const std::uint8_t>{reinterpret_cast<const std::uint8_t*>(text.data()), text.size()}).substr(0, 12);
}

/// One line for a summary: the plan's identity, its executor, and what it moves at each step.
[[nodiscard]] std::string summarise(const ExecutionPlan& plan) {
    std::string out = std::format("{}: one segment of {} operations on ", identityOf(plan), plan.operations);
    out += plan.executor.accelerator ? std::format("accelerator {}", *plan.executor.accelerator) : std::string{"the processor"};
    if (plan.transfersPerStep.empty()) {
        return out + ", no transfer";
    }
    for (const PlannedTransfer& transfer : plan.transfersPerStep) {
        out += std::format(", {} {} per step", planBytes(transfer.bytes), transfer.to == "host" ? "back" : "to it");
    }
    return out;
}

/// The measure of a link whose transfer size is nearest to `bytes`, on a logarithmic scale.
/// Nothing when the link has no measure.
[[nodiscard]] std::optional<LinkMeasure> nearestMeasure(const Link& link, std::uint64_t bytes) {
    std::optional<LinkMeasure> nearest;
    double distance = std::numeric_limits<double>::infinity();
    for (const LinkMeasure& measure : link.measures) {
        if (measure.transferBytes == 0 || !(measure.medianSeconds > 0.0)) {
            continue;
        }
        const double d = std::abs(std::log(static_cast<double>(measure.transferBytes) / link.parallelTransfers) -
                                  std::log(static_cast<double>(std::max<std::uint64_t>(bytes, 1))));
        if (d < distance) {
            distance = d;
            nearest = measure;
        }
    }
    return nearest;
}

/// What reading the weights takes of host memory, beside what the model placed of them: the file read
/// whole, which stays; or the parts and what they are read into, at most together, each given back
/// once it is placed.
struct WeightsInHost {
    std::uint64_t bytes{0};
    bool byParts{false};
};

/// The plan that runs `program` on `executor`, on the machine `inventory` describes. With `reading`,
/// what reading the weights takes of host memory is counted there too.
///
/// An executor that computes on what the program reads keeps the weights and the results of a
/// step in host memory, and needs no transfer. An executor that holds its tensors keeps them in
/// its own domain, and in host memory what is on its way there and back; each step then makes two
/// transfers, each on a link that must have been measured.
///
/// Fails with Unsupported, and the reason, when the plan would keep more in a memory domain than
/// the domain has available, when a tensor or the table of an attention is larger than the executor accepts, or when a
/// transfer relies on a link that was not measured; and with InvalidArgument when the executor
/// names an accelerator or a domain the inventory does not have.
[[nodiscard]] Result<ExecutionPlan> planOn(const Program& program, const Executor& executor, const Inventory& inventory,
                                           const MeasuredLinks& links, const std::optional<WeightsInHost>& reading = std::nullopt) {
    const auto domainOf = [&](DomainId id) {
        return std::ranges::find_if(inventory.domains, [id](const MemoryDomain& d) { return d.id == id; });
    };
    if (executor.accelerator && *executor.accelerator >= inventory.accelerators.size()) {
        return fail(ErrorCode::InvalidArgument, std::format("the inventory has no accelerator {}", *executor.accelerator));
    }
    if (domainOf(executor.domain) == inventory.domains.end() || domainOf(hostDomain) == inventory.domains.end()) {
        return fail(ErrorCode::InvalidArgument, std::format("the inventory has no memory domain {}", executor.domain.value));
    }
    if (executor.accelerator && inventory.accelerators[*executor.accelerator].domain != executor.domain) {
        return fail(ErrorCode::InvalidArgument,
                    std::format("accelerator {} does not compute in memory domain {}", *executor.accelerator, executor.domain.value));
    }
    // A program is recorded in 32-bit floats. An executor that holds its tensors in 16-bit ones takes half of each, on its
    // side of the link and on the link; what is given and what is fetched are 32-bit floats in host memory.
    const auto held = [&executor](std::uint64_t bytes) { return executor.holdsItsTensors ? bytes / sizeof(float) * elementSize(executor.precision) : bytes; };
    if (executor.largestTensorBytes && held(program.largestTensorBytes) > *executor.largestTensorBytes) {
        return fail(ErrorCode::Unsupported,
                    std::format("the program has a tensor of {}, and the {} backend holds at most {} in one",
                                planBytes(held(program.largestTensorBytes)), executor.name, planBytes(*executor.largestTensorBytes)));
    }

    // An executor that holds its tensors computes an attention in kernels, and keeps two tables between them: the products,
    // in 32-bit floats at any precision, and the weights they become.
    std::uint64_t largest = 0;
    for (const AttentionTable& table : program.attentions) {
        largest = std::max(largest, table.numbers);
    }
    const std::uint64_t products = executor.holdsItsTensors ? largest * sizeof(float) : 0;
    if (executor.largestTensorBytes && products > *executor.largestTensorBytes) {
        return fail(ErrorCode::Unsupported,
                    std::format("the program has an attention whose products take {}, and the {} backend holds at most {} in one tensor", planBytes(products), executor.name,
                                planBytes(*executor.largestTensorBytes)));
    }

    ExecutionPlan plan{.executor = executor,
                       .programDigest = digestOf(program),
                       .operations = program.operations.size(),
                       .holdings = {},
                       .domains = {},
                       .transfersPerStep = {}};
    const auto hold = [&plan](DomainId domain, std::string_view what, std::uint64_t bytes) {
        if (bytes != 0) {
            plan.holdings.push_back({.domain = domain, .what = std::string{what}, .bytes = bytes});
        }
    };
    if (executor.holdsItsTensors) {
        hold(executor.domain, "of weights, placed once", held(program.weightBytes));
        hold(executor.domain, "placed at each step", held(program.placedBytesPerStep));
        hold(executor.domain, "of results of a step, kept until the step is fetched", held(program.resultBytesPerStep));
        const std::uint64_t together = tablesTogether(program, executor) * sizeof(float);
        hold(executor.domain, "between the kernels of attentions, at most together", together + held(together));
        hold(hostDomain, "on its way to the executor at each step", held(program.placedBytesPerStep));
        hold(hostDomain, "on its way back at each step", held(program.fetchedBytesPerStep));
        hold(hostDomain, "fetched at each step", program.fetchedBytesPerStep);
    } else {
        hold(hostDomain, "of weights", program.weightBytes);
        hold(hostDomain, "given to each step", program.placedBytesPerStep);
        hold(hostDomain, "of results of a step, at most together", program.resultBytesPerStep);
    }
    // Weights read whole are in host memory when the plan is made: what the system says is available is what is left
    // beside them. The parts of a file are not there yet, or not any more.
    std::uint64_t alreadyThere = 0;
    if (reading) {
        hold(hostDomain, reading->byParts ? "of parts of the weights on their way from the file, at most together, given back once placed" : "of the weights as they were read from the file, kept", reading->bytes);
        alreadyThere = reading->byParts ? 0 : reading->bytes;
    }

    // What each domain keeps, against what it has. The host has what the system says is
    // available; a card what its drivers say this program may take.
    for (const MemoryDomain& domain : inventory.domains) {
        std::uint64_t bytes = 0;
        for (const Holding& holding : plan.holdings) {
            bytes += holding.domain == domain.id ? holding.bytes : 0;
        }
        if (bytes == 0) {
            continue;
        }
        std::optional<std::uint64_t> available;
        if (domain.id == hostDomain) {
            available = inventory.memory.availableBytes;
        } else {
            for (const Accelerator& accelerator : inventory.accelerators) {
                if (accelerator.domain == domain.id) {
                    available = accelerator.availableBytes;
                }
            }
        }
        const std::uint64_t there = domain.id == hostDomain ? alreadyThere : 0;
        if (available && bytes - there > *available) {
            return fail(ErrorCode::Unsupported,
                        std::format("the plan keeps {} in the memory of {}{}, which has {} available", planBytes(bytes - there), domain.name,
                                    there != 0 ? std::format(" beside the {} already read", planBytes(there)) : std::string{}, planBytes(*available)));
        }
        if (available) {
            *available += there; // what the plan keeps there is given against what there was before the weights were read
        }
        plan.domains.push_back({.domain = domain.id, .name = domain.name, .bytes = bytes, .availableBytes = available});
    }

    if (executor.holdsItsTensors) {
        // A card has its own links. An adapter that draws from host memory is reached by copies
        // within host memory.
        const bool ownDomain = executor.domain != hostDomain;
        const std::string there = std::format("accelerator {}", *executor.accelerator);
        const auto find = [&](const std::map<std::size_t, Link>& byAccelerator) -> const Link* {
            if (!ownDomain) {
                return links.hostToHost ? &*links.hostToHost : nullptr;
            }
            const auto found = byAccelerator.find(*executor.accelerator);
            return found == byAccelerator.end() ? nullptr : &found->second;
        };
        const auto transfer = [&](const Link* link, std::string_view from, std::string_view to,
                                  std::uint64_t bytes) -> Result<void> {
            if (bytes == 0) {
                return {};
            }
            const auto measure = link == nullptr ? std::nullopt : nearestMeasure(*link, bytes);
            if (!measure) {
                return fail(ErrorCode::Unsupported,
                            std::format("the plan moves {} from {} to {} at each step, and that link was not measured",
                                        planBytes(bytes), from, to));
            }
            plan.transfersPerStep.push_back({.from = std::string{from}, .to = std::string{to}, .bytes = bytes, .reliedOn = *measure});
            return {};
        };
        if (auto up = transfer(find(links.toAccelerator), "host", there, held(program.placedBytesPerStep)); !up) {
            return std::unexpected(up.error());
        }
        if (auto down = transfer(find(links.fromAccelerator), there, "host", held(program.fetchedBytesPerStep)); !down) {
            return std::unexpected(down.error());
        }
    }
    return plan;
}

// ---------------------------------------------------------------------------------------------
// Choice by measurement
// ---------------------------------------------------------------------------------------------

/// A plan that could run, and what a step took when it was tried. Or why it cannot run.
struct Candidate {
    std::string label{};                 ///< "AVX2", "Vulkan on accelerator 0": how the choice names it.
    std::optional<ExecutionPlan> plan{}; ///< Absent: the plan was refused.
    std::optional<LinkMeasure> step{};   ///< The measured time of a whole step. Absent: not measured.
    std::string reason{};                ///< Why there is no plan or no measure.
};

/// The candidate whose measured step has the lowest median. A candidate that has no plan, or whose
/// step was not measured, is never chosen: an estimate does not stand in for the measure of the
/// whole step (ADR-012). Fails with Unsupported, and every reason, when none can be chosen.
[[nodiscard]] Result<std::size_t> chooseByMeasure(std::span<const Candidate> candidates) {
    std::optional<std::size_t> best;
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        const Candidate& candidate = candidates[i];
        if (!candidate.plan || !candidate.step || !(candidate.step->medianSeconds > 0.0)) {
            continue;
        }
        if (!best || candidate.step->medianSeconds < candidates[*best].step->medianSeconds) {
            best = i;
        }
    }
    if (!best) {
        std::string reasons;
        for (const Candidate& candidate : candidates) {
            reasons += std::format("{}{}: {}", reasons.empty() ? "" : "; ", candidate.label,
                                   candidate.reason.empty() ? std::string_view{"not measured"} : std::string_view{candidate.reason});
        }
        return fail(ErrorCode::Unsupported, std::format("no plan can be chosen ({})", reasons.empty() ? "no candidate" : reasons));
    }
    return *best;
}

} // namespace worldbolt::compute
