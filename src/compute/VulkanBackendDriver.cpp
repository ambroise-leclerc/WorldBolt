// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.compute.vulkan.backend
// Role: the Vulkan backend where it calls Vulkan. An adapter is opened once; a tensor is one
//       buffer; an operation records one kernel in the batch of commands that is being prepared,
//       and the batch is handed to the adapter when a result is fetched. Vulkan's types do not
//       leave this file. The kernels are the shaders under shaders/, compiled when the project is
//       built.

module;

#define VK_NO_PROTOTYPES
#include <vulkan/vulkan_core.h>

#include <cstring>
#include <dlfcn.h>
#include <unistd.h>

module worldbolt.compute.vulkan.backend;

import std;
import worldbolt.core;
import worldbolt.events;
import worldbolt.compute.inventory;
import worldbolt.compute.tensor;
import worldbolt.compute.backend;
import worldbolt.compute.half;

#include "VulkanSession.hpp"

namespace worldbolt::compute {

namespace {

// The functions of a device this backend calls. All of them are in Vulkan 1.0.
#define WORLDBOLT_DEVICE_FUNCTIONS(X)                                                                                  \
    X(DestroyDevice) X(GetDeviceQueue) X(DeviceWaitIdle)                                                               \
    X(CreateCommandPool) X(DestroyCommandPool) X(AllocateCommandBuffers) X(BeginCommandBuffer) X(EndCommandBuffer)     \
    X(CreateFence) X(DestroyFence) X(ResetFences) X(WaitForFences) X(QueueSubmit)                                      \
    X(CreateBuffer) X(DestroyBuffer) X(GetBufferMemoryRequirements) X(AllocateMemory) X(FreeMemory)                    \
    X(BindBufferMemory) X(MapMemory) X(InvalidateMappedMemoryRanges) X(FlushMappedMemoryRanges)                                                   \
    X(CreateShaderModule) X(DestroyShaderModule) X(CreateDescriptorSetLayout) X(DestroyDescriptorSetLayout)            \
    X(CreatePipelineLayout) X(DestroyPipelineLayout) X(CreateComputePipelines) X(DestroyPipeline)                      \
    X(CreateDescriptorPool) X(DestroyDescriptorPool) X(ResetDescriptorPool) X(AllocateDescriptorSets)                  \
    X(UpdateDescriptorSets)                                                                                            \
    X(CmdCopyBuffer) X(CmdFillBuffer) X(CmdBindPipeline) X(CmdBindDescriptorSets) X(CmdPushConstants) X(CmdDispatch)                    \
    X(CmdPipelineBarrier) X(CmdDispatchBase)                                                                                              \
    X(CreateQueryPool) X(DestroyQueryPool) X(CmdResetQueryPool) X(CmdWriteTimestamp) X(GetQueryPoolResults)            \
    X(CreateImage) X(DestroyImage) X(GetImageMemoryRequirements) X(BindImageMemory) X(CmdCopyBufferToImage)            \
    X(GetImageSubresourceLayout)

struct Api {
#define X(name) PFN_vk##name name{nullptr};
    WORLDBOLT_DEVICE_FUNCTIONS(X)
#undef X
};

enum Kernel : std::size_t {
    LinearKernel,
    GeluKernel,
    AddKernel,
    CopyColumnsKernel,
    MeanOfRowsKernel,
    RepeatRowKernel,
    ClampKernel,
    TileKernel,
    FillKernel,
    ShapeKernel,
    NormaliseRowsKernel,
    AttentionScoresKernel,
    SoftmaxRowsKernel,
    AttentionSumKernel,
    TurnPairsKernel,
    BiasScoresKernel,
    kernelCount
};

// The kernels, as the 32-bit words the build compiled from shaders/*.comp.
const std::uint32_t linearWords[] = {
#include "linear.spv.inc"
};
const std::uint32_t linearHalfWords[] = {
#include "linear_half.spv.inc"
};
const std::uint32_t geluWords[] = {
#include "gelu.spv.inc"
};
const std::uint32_t geluHalfWords[] = {
#include "gelu_half.spv.inc"
};
const std::uint32_t addWords[] = {
#include "add.spv.inc"
};
const std::uint32_t addHalfWords[] = {
#include "add_half.spv.inc"
};
const std::uint32_t copyColumnsWords[] = {
#include "copy_columns.spv.inc"
};
const std::uint32_t copyColumnsHalfWords[] = {
#include "copy_columns_half.spv.inc"
};
const std::uint32_t meanOfRowsWords[] = {
#include "mean_of_rows.spv.inc"
};
const std::uint32_t meanOfRowsHalfWords[] = {
#include "mean_of_rows_half.spv.inc"
};
const std::uint32_t repeatRowWords[] = {
#include "repeat_row.spv.inc"
};
const std::uint32_t repeatRowHalfWords[] = {
#include "repeat_row_half.spv.inc"
};
const std::uint32_t clampWords[] = {
#include "clamp.spv.inc"
};
const std::uint32_t clampHalfWords[] = {
#include "clamp_half.spv.inc"
};
const std::uint32_t tileWords[] = {
#include "tile.spv.inc"
};
const std::uint32_t tileHalfWords[] = {
#include "tile_half.spv.inc"
};
const std::uint32_t fillWords[] = {
#include "fill.spv.inc"
};
const std::uint32_t shapeWords[] = {
#include "shape.spv.inc"
};
const std::uint32_t normaliseRowsWords[] = {
#include "normalise_rows.spv.inc"
};
const std::uint32_t normaliseRowsHalfWords[] = {
#include "normalise_rows_half.spv.inc"
};
const std::uint32_t attentionScoresWords[] = {
#include "attention_scores.spv.inc"
};
const std::uint32_t attentionScoresHalfWords[] = {
#include "attention_scores_half.spv.inc"
};
const std::uint32_t softmaxRowsWords[] = {
#include "softmax_rows.spv.inc"
};
const std::uint32_t softmaxRowsHalfWords[] = {
#include "softmax_rows_half.spv.inc"
};
const std::uint32_t attentionSumWords[] = {
#include "attention_sum.spv.inc"
};
const std::uint32_t attentionSumHalfWords[] = {
#include "attention_sum_half.spv.inc"
};

const std::uint32_t turnPairsWords[] = {
#include "turn_pairs.spv.inc"
};
const std::uint32_t turnPairsHalfWords[] = {
#include "turn_pairs_half.spv.inc"
};
const std::uint32_t biasScoresWords[] = {
#include "bias_scores.spv.inc"
};
const std::uint32_t biasScoresHalfWords[] = {
#include "bias_scores_half.spv.inc"
};

/// The names the kernels have in what the backend publishes, in the order of `Kernel`.
constexpr std::array<std::string_view, kernelCount> kernelNames{"linear",         "gelu",             "add",          "copy_columns", "mean_of_rows",
                                                                "repeat_row",     "clamp",            "tile",         "fill",         "shape",
                                                                "normalise_rows", "attention_scores", "softmax_rows", "attention_sum",
                                                                "turn_pairs",     "bias_scores"};

/// A kernel for tensors of 32-bit floats, or of 16-bit ones. Those that write a scene and read no tensor are the same.
[[nodiscard]] std::span<const std::uint32_t> wordsOf(std::size_t kernel, bool half) {
    using Words = std::span<const std::uint32_t>;
    switch (kernel) {
    case LinearKernel: return half ? Words{linearHalfWords} : Words{linearWords};
    case GeluKernel: return half ? Words{geluHalfWords} : Words{geluWords};
    case AddKernel: return half ? Words{addHalfWords} : Words{addWords};
    case CopyColumnsKernel: return half ? Words{copyColumnsHalfWords} : Words{copyColumnsWords};
    case MeanOfRowsKernel: return half ? Words{meanOfRowsHalfWords} : Words{meanOfRowsWords};
    case RepeatRowKernel: return half ? Words{repeatRowHalfWords} : Words{repeatRowWords};
    case TileKernel: return half ? Words{tileHalfWords} : Words{tileWords};
    case FillKernel: return fillWords;
    case ShapeKernel: return shapeWords;
    case NormaliseRowsKernel: return half ? Words{normaliseRowsHalfWords} : Words{normaliseRowsWords};
    case AttentionScoresKernel: return half ? Words{attentionScoresHalfWords} : Words{attentionScoresWords};
    case SoftmaxRowsKernel: return half ? Words{softmaxRowsHalfWords} : Words{softmaxRowsWords};
    case TurnPairsKernel: return half ? Words{turnPairsHalfWords} : Words{turnPairsWords};
    case BiasScoresKernel: return half ? Words{biasScoresHalfWords} : Words{biasScoresWords};
    case AttentionSumKernel: return half ? Words{attentionSumHalfWords} : Words{attentionSumWords};
    default: return half ? Words{clampHalfWords} : Words{clampWords};
    }
}

/// The parameters every kernel declares, in the layout the shaders give them.
struct Parameters {
    std::uint32_t count{0};
    std::uint32_t stride{0};
    std::uint32_t a{0};
    std::uint32_t b{0};
    std::uint32_t c{0};
    float low{0.0F};
    float high{0.0F};
    std::uint32_t d{0}; ///< This one and those below are read by the kernels that draw only.
    std::uint32_t e{0};
    std::uint32_t f{0};
    std::uint32_t g{0};
    float p0{0.0F};
    float p1{0.0F};
    float p2{0.0F};
    float p3{0.0F};
    float p4{0.0F};
    float p5{0.0F};
};

constexpr std::uint32_t bindingsPerKernel = 4;       ///< The most buffers a kernel is given.
constexpr std::uint32_t piecesPerBatch = 64;         ///< The parts of a batch that are timed: the next ones are not.
constexpr std::uint64_t workBeforeYielding = VulkanBackend::workBeforeYielding;
constexpr std::uint32_t kernelsPerBatch = 256;       ///< A batch with this many kernels is handed over before the next.
constexpr std::uint32_t invocationsPerGroup = 64;    ///< local_size_x of every kernel.
constexpr std::uint32_t widestRowOfGroups = 16384;
constexpr std::uint64_t stagedBeforeHandover = 64ULL << 20; ///< Host memory a batch may keep for what it places.
constexpr std::uint64_t patience = 30'000'000'000ULL;       ///< Nanoseconds a batch is waited for.
/// The products of rows of a head, multiplied by its columns, from which an attention is handed to the adapter at once.
constexpr std::uint64_t largeAttention = VulkanBackend::largeAttention;

enum class Memory : std::uint8_t { OnAdapter, Staging, Readback };

class Buffer;

/// An image of the adapter that another program can import, and where it stands.
struct Target {
    VkImage image{VK_NULL_HANDLE};
    VkDeviceMemory backing{VK_NULL_HANDLE};
    int descriptor{-1};
    std::uint32_t width{0};
    std::uint32_t height{0};
    std::uint64_t modifier{0};
    std::uint32_t offset{0};
    std::uint32_t rowBytes{0};
    std::uint64_t ticket{0};
    std::uint64_t reserved{0}; ///< What the driver took for it.
    bool out{false}; ///< Handed over and not released: it must not be drawn again.
};

} // namespace

class VulkanBackend::Device : public std::enable_shared_from_this<VulkanBackend::Device> {
public:
    Device() = default;
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    ~Device() {
        if (device == VK_NULL_HANDLE) {
            return;
        }
        if (api.DeviceWaitIdle != nullptr) {
            api.DeviceWaitIdle(device);
        }
        for (const Target& target : targets) {
            if (target.descriptor >= 0) {
                ::close(target.descriptor);
            }
            if (target.image != VK_NULL_HANDLE && api.DestroyImage != nullptr) {
                api.DestroyImage(device, target.image, nullptr);
            }
            if (target.backing != VK_NULL_HANDLE && api.FreeMemory != nullptr) {
                api.FreeMemory(device, target.backing, nullptr);
            }
            publish({.kind = EventKind::Released, .domain = domain.value, .bytes = target.reserved});
        }
        for (const VkPipeline pipeline : pipelines) {
            if (pipeline != VK_NULL_HANDLE && api.DestroyPipeline != nullptr) {
                api.DestroyPipeline(device, pipeline, nullptr);
            }
        }
        if (times != VK_NULL_HANDLE && api.DestroyQueryPool != nullptr) {
            api.DestroyQueryPool(device, times, nullptr);
        }
        if (api.DestroyDescriptorPool != nullptr) {
            api.DestroyDescriptorPool(device, descriptors, nullptr);
        }
        if (api.DestroyPipelineLayout != nullptr) {
            api.DestroyPipelineLayout(device, layout, nullptr);
        }
        if (api.DestroyDescriptorSetLayout != nullptr) {
            api.DestroyDescriptorSetLayout(device, setLayout, nullptr);
        }
        if (api.DestroyFence != nullptr) {
            api.DestroyFence(device, fence, nullptr);
        }
        if (proof != VK_NULL_HANDLE) {
            api.DestroyBuffer(device, proof, nullptr);
            api.FreeMemory(device, proofBacking, nullptr); // unmaps
        }
        if (api.DestroyCommandPool != nullptr) {
            api.DestroyCommandPool(device, pool, nullptr);
        }
        if (api.DestroyDevice != nullptr) {
            api.DestroyDevice(device, nullptr);
        }
    }

    [[nodiscard]] Result<std::shared_ptr<Buffer>> allocate(std::uint64_t bytes, Memory kind);
    [[nodiscard]] Result<std::shared_ptr<const Buffer>> own(const Tensor& tensor, std::string_view what) const { return own(tensor, what, precision); }
    [[nodiscard]] Result<std::shared_ptr<const Buffer>> own(const Tensor& tensor, std::string_view what, ElementType kept) const;
    [[nodiscard]] Result<std::uint64_t> bytesOf(std::span<const std::size_t> shape) const { return bytesOf(shape, precision); }
    [[nodiscard]] Result<std::uint64_t> bytesOf(std::span<const std::size_t> shape, ElementType kept) const;
    [[nodiscard]] Result<void> begin();
    [[nodiscard]] Result<void> handOver();
    [[nodiscard]] Result<void> prepareProof();
    [[nodiscard]] bool proven() const;
    /// Some of the groups of a kernel: the first of them, and how many.
    struct Part {
        std::uint32_t x{0};
        std::uint32_t y{0};
        std::uint32_t across{0};
        std::uint32_t down{0};

        /// The elements it computes of a kernel over `count` of them, `stride` in a row: the last groups may hold fewer.
        [[nodiscard]] std::uint64_t elements(std::uint64_t count, std::uint64_t stride) const noexcept {
            std::uint64_t sum = 0;
            for (std::uint64_t line = y; line < std::uint64_t{y} + down; ++line) {
                const std::uint64_t first = line * stride + std::uint64_t{x} * invocationsPerGroup;
                sum += std::min(count, first + std::uint64_t{across} * invocationsPerGroup) - std::min(count, first);
            }
            return sum;
        }
    };
    [[nodiscard]] static std::uint64_t workOfAnElement(Kernel kernel, const Parameters& parameters) noexcept;
    [[nodiscard]] Result<void> run(Kernel kernel, std::initializer_list<const Buffer*> bound, Parameters parameters);
    [[nodiscard]] Result<void> record(Kernel kernel, std::initializer_list<const Buffer*> bound, const Parameters& parameters, const Part& part);
    void separate();
    void markStart();
    void markEnd(bool last);
    void sayParts(bool done);
    /// The part that is open, if one is, ends unsaid.
    void dropOpen() {
        if (openPart && !recording) {
            tookBefore = 0.0; // in a batch, its piece without an end says so
        }
        openPart.reset();
    }
    /// While it lasts, what is recorded is not of the part that is open: a window may ask for a drawing, from a thread of
    /// its own, while a model asks for a part of a prediction. Taken and let go under the mutex.
    class PartAside {
    public:
        explicit PartAside(Device& device) : device_{device} {
            if (device_.openPart) {
                if (device_.recording) {
                    device_.markEnd(false);
                }
                device_.partAside = std::exchange(device_.openPart, std::nullopt);
            }
        }
        PartAside(const PartAside&) = delete;
        PartAside& operator=(const PartAside&) = delete;
        ~PartAside() {
            if (device_.partAside) {
                device_.openPart = std::exchange(device_.partAside, std::nullopt);
                if (device_.recording) {
                    device_.markStart();
                }
            }
        }

    private:
        Device& device_;
    };
    [[nodiscard]] Result<Tensor> produce(Kernel kernel, std::initializer_list<std::shared_ptr<const Buffer>> operands,
                                         std::vector<std::size_t> shape, Parameters parameters);
    [[nodiscard]] Result<Tensor> produce(Kernel kernel, std::initializer_list<std::shared_ptr<const Buffer>> operands,
                                         std::vector<std::size_t> shape, Parameters parameters, ElementType kept);
    [[nodiscard]] std::vector<std::uint64_t> exportableModifiers() const;
    [[nodiscard]] Result<void> checkScene(std::span<const Tile> tiles, std::span<const Shape> shapes, std::uint32_t width,
                                          std::uint32_t height) const;
    [[nodiscard]] Result<std::shared_ptr<Buffer>> draw(std::span<const Tile> tiles, std::span<const Shape> shapes, std::uint32_t width,
                                                       std::uint32_t height, std::uint32_t background);
    [[nodiscard]] Result<Target*> targetFor(std::uint32_t width, std::uint32_t height, std::uint64_t modifier);

    std::unique_ptr<Session> session; ///< The loader and the instance: closed after the device.
    Api api;
    VkPhysicalDevice physical{VK_NULL_HANDLE};
    std::uint32_t queueFamily{0};
    bool yields{false};         ///< What it computes is handed over in short parts.
    std::uint64_t workInBatch{0}; ///< Multiplications recorded in the batch, or as much, when it yields.
    PFN_vkGetMemoryFdKHR getMemoryFd{nullptr}; ///< Of an extension: absent when the driver cannot export.
    std::string exportRefusal;                  ///< Why images cannot be handed over. Empty: they can.
    bool foreignQueue{false};                   ///< The driver knows queues that are not Vulkan's.
    std::vector<Target> targets;                ///< Under the mutex.
    std::uint64_t nextTicket{1};
    VkDevice device{VK_NULL_HANDLE};
    VkQueue queue{VK_NULL_HANDLE};
    VkCommandPool pool{VK_NULL_HANDLE};
    VkCommandBuffer commands{VK_NULL_HANDLE};
    VkFence fence{VK_NULL_HANDLE};
    VkDescriptorSetLayout setLayout{VK_NULL_HANDLE};
    VkPipelineLayout layout{VK_NULL_HANDLE};
    VkDescriptorPool descriptors{VK_NULL_HANDLE};
    std::array<VkPipeline, kernelCount> pipelines{};
    VkPhysicalDeviceMemoryProperties memory{};
    std::string description;
    DomainId domain{};
    ElementType precision{ElementType::Float32}; ///< What its tensors are held in.
    std::shared_ptr<EventStream> events;                ///< Where what the adapter does is published. Null: nowhere.
    std::uint32_t executor{0};                          ///< The number of this adapter's name in the stream.
    std::array<std::uint32_t, kernelCount> kernelName{}; ///< The numbers of the kernels' names.

    /// Says what was done, when someone gave a stream to say it in.
    void publish(Event event) const {
        if (events) {
            event.executor = executor;
            events->publish(event);
        }
    }
    std::uint64_t largestBuffer{0};
    std::uint32_t widestRow{0};
    std::uint32_t mostRows{0};

    // What follows is the batch being prepared, and is touched under the mutex only.
    std::mutex mutex;
    bool recording{false};
    std::uint32_t kernelsRecorded{0};
    std::uint64_t stagedBytes{0};
    /// When the last batch was submitted, and when the adapter was done with it, on the clock of the machine.
    std::chrono::steady_clock::time_point submittedAt{};
    std::chrono::steady_clock::time_point doneAt{};
    /// A piece of a part between two times the adapter writes, the first at `2 * piece` in `times`.
    struct Piece {
        std::uint32_t part{0}; ///< The number of the part's name in the stream.
        bool ended{false};     ///< Its second time was asked for.
        bool last{false};      ///< The part ends with it: what it took is then known.
    };
    VkQueryPool times{VK_NULL_HANDLE};  ///< Null: this queue keeps no time.
    double nanosecondsPerTick{0.0};
    std::uint64_t ticksKept{0};         ///< The bits of a time that count.
    std::vector<Piece> pieces;          ///< Of the batch, in their order.
    std::optional<std::uint32_t> openPart;
    std::optional<std::uint32_t> partAside; ///< The one that is open again once a drawing is done.
    double tookBefore{0.0};             ///< Nanoseconds of the pieces, in the batches before, of the part this batch starts in.
    std::vector<std::shared_ptr<const HeldElements>> inBatch; ///< The buffers the batch refers to, kept until it is done.
    std::vector<std::shared_ptr<bool>> writtenInBatch;        ///< `Buffer::undone` of those it writes.
    // What tells a batch that was done from one the driver only says was done: the last thing a batch does is to write its number here.
    VkBuffer proof{VK_NULL_HANDLE};
    VkDeviceMemory proofBacking{VK_NULL_HANDLE};
    const void* proofSeen{nullptr}; ///< Where the processor reads it.
    bool proofCoherent{true};
    std::uint32_t batchNumber{0};
    bool forgetNext{false}; ///< `forgetNextBatch` was asked.
    Activity activity;
};

namespace {

/// One buffer of the adapter and the memory behind it.
class Buffer final : public HeldElements {
public:
    explicit Buffer(std::shared_ptr<VulkanBackend::Device> device) : owner{std::move(device)} {}
    ~Buffer() override {
        if (buffer != VK_NULL_HANDLE) {
            owner->api.DestroyBuffer(owner->device, buffer, nullptr);
        }
        if (backing != VK_NULL_HANDLE) {
            owner->api.FreeMemory(owner->device, backing, nullptr); // unmaps
        }
        if (reserved != 0) {
            owner->publish({.kind = EventKind::Released, .domain = inDomain, .bytes = reserved});
        }
    }

    [[nodiscard]] const void* holder() const noexcept override { return owner.get(); }

    std::shared_ptr<VulkanBackend::Device> owner; ///< A buffer keeps its adapter open.
    VkBuffer buffer{VK_NULL_HANDLE};
    VkDeviceMemory backing{VK_NULL_HANDLE};
    std::uint64_t bytes{0};
    void* mapped{nullptr};
    bool coherent{true}; ///< False: what the adapter wrote must be asked for before it is read.
    std::uint64_t reserved{0};  ///< What the driver took for it, once it was published as taken.
    std::uint32_t inDomain{0};  ///< The memory domain it was taken in.
    /// True: a batch that writes it was not done, and what it holds is nothing. Under the mutex of the adapter.
    std::shared_ptr<bool> undone = std::make_shared<bool>(false);
};

} // namespace

Result<std::shared_ptr<Buffer>> VulkanBackend::Device::allocate(std::uint64_t bytes, Memory kind) {
    auto result = std::make_shared<Buffer>(shared_from_this());
    VkBufferCreateInfo bufferInfo{};
    bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bufferInfo.size = bytes;
    bufferInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (api.CreateBuffer(device, &bufferInfo, nullptr, &result->buffer) != VK_SUCCESS) {
        return fail(ErrorCode::Io, std::format("the adapter refused a buffer of {} bytes", bytes));
    }
    VkMemoryRequirements needed{};
    api.GetBufferMemoryRequirements(device, result->buffer, &needed);
    static constexpr VkMemoryPropertyFlags visible = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
    static constexpr VkMemoryPropertyFlags coherent = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    static constexpr VkMemoryPropertyFlags cached = VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    // What is read back comes through memory the processor caches when the adapter has some
    // (hazard H-12): the preferences are tried in order.
    static constexpr std::array<VkMemoryPropertyFlags, 2> onAdapter{VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0};
    static constexpr std::array<VkMemoryPropertyFlags, 1> staging{visible | coherent};
    static constexpr std::array<VkMemoryPropertyFlags, 3> readback{visible | cached | coherent, visible | cached, visible | coherent};
    const std::span<const VkMemoryPropertyFlags> preferences =
        kind == Memory::Staging ? std::span<const VkMemoryPropertyFlags>{staging}
        : kind == Memory::Readback ? std::span<const VkMemoryPropertyFlags>{readback}
                                   : std::span<const VkMemoryPropertyFlags>{onAdapter};
    std::optional<std::uint32_t> type;
    for (const VkMemoryPropertyFlags wanted : preferences) {
        if (!type) {
            type = memoryType(memory, needed.memoryTypeBits, wanted);
        }
    }
    if (!type) {
        return fail(ErrorCode::Unsupported, "the adapter has no memory of the kind this backend needs");
    }
    VkMemoryAllocateInfo allocation{};
    allocation.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    allocation.allocationSize = needed.size;
    allocation.memoryTypeIndex = *type;
    if (api.AllocateMemory(device, &allocation, nullptr, &result->backing) != VK_SUCCESS ||
        api.BindBufferMemory(device, result->buffer, result->backing, 0) != VK_SUCCESS) {
        return fail(ErrorCode::Io, std::format("the adapter refused {} bytes of memory", needed.size));
    }
    result->bytes = bytes;
    result->coherent = (memory.memoryTypes[*type].propertyFlags & coherent) != 0;
    // Memory of the adapter is in its domain; memory shared with the adapter, through which bytes
    // go to it and come back, is the host's.
    result->inDomain = kind == Memory::OnAdapter ? domain.value : hostDomain.value;
    result->reserved = needed.size;
    publish({.kind = EventKind::Reserved, .domain = result->inDomain, .bytes = needed.size});
    if (kind != Memory::OnAdapter &&
        api.MapMemory(device, result->backing, 0, VK_WHOLE_SIZE, 0, &result->mapped) != VK_SUCCESS) {
        return fail(ErrorCode::Io, "memory shared with the adapter could not be mapped");
    }
    return result;
}

/// The buffer of a tensor this adapter holds.
Result<std::shared_ptr<const Buffer>> VulkanBackend::Device::own(const Tensor& tensor, std::string_view what, ElementType kept) const {
    const auto& held = tensor.heldElements();
    if (held == nullptr) {
        return fail(ErrorCode::InvalidArgument,
                    std::format("{} is in host memory: it must be placed on the adapter before the adapter computes on it", what));
    }
    if (held->holder() != this) {
        return fail(ErrorCode::InvalidArgument, std::format("another executor holds {}", what));
    }
    if (tensor.elementType() != kept) {
        return fail(ErrorCode::InvalidArgument, std::format("{} does not hold {} elements", what, toString(kept)));
    }
    auto buffer = std::static_pointer_cast<const Buffer>(held);
    if (*buffer->undone) {
        return fail(ErrorCode::Io, std::format("{} was never computed: the adapter did not do the batch of commands it was in", what));
    }
    return buffer;
}

/// The bytes of a tensor of this shape whose elements are `kept`, when one buffer of the adapter can hold it.
Result<std::uint64_t> VulkanBackend::Device::bytesOf(std::span<const std::size_t> shape, ElementType kept) const {
    std::uint64_t count = 1;
    for (const std::size_t extent : shape) {
        if (extent == 0) {
            return fail(ErrorCode::InvalidArgument, "a dimension of a tensor cannot be 0");
        }
        if (count > largestBuffer / extent) {
            return fail(ErrorCode::Unsupported,
                        std::format("this adapter lets one tensor hold at most {} bytes", largestBuffer));
        }
        count *= extent;
    }
    if (count > largestBuffer / elementSize(kept)) {
        return fail(ErrorCode::Unsupported, std::format("this adapter lets one tensor hold at most {} bytes", largestBuffer));
    }
    return count * elementSize(kept);
}

Result<void> VulkanBackend::Device::begin() {
    if (recording) {
        return {};
    }
    VkCommandBufferBeginInfo beginInfo{};
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (api.BeginCommandBuffer(commands, &beginInfo) != VK_SUCCESS) {
        return fail(ErrorCode::Io, "the adapter refused to start a batch of commands");
    }
    recording = true;
    if (openPart) {
        markStart(); // the part goes on in this batch
    }
    return {};
}

/// Asks the adapter for the time at which what was recorded so far is done. The batch is being recorded.
void VulkanBackend::Device::markStart() {
    if (pieces.size() == piecesPerBatch) {
        openPart.reset(); // not said, rather than said without a piece
        if (!pieces.back().last) {
            pieces.back().ended = false; // a piece of that same part, set aside before: what it took goes to no other
        }
        return;
    }
    const auto first = static_cast<std::uint32_t>(2 * pieces.size());
    api.CmdResetQueryPool(commands, times, first, 2);
    api.CmdWriteTimestamp(commands, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, times, first);
    // What follows waits for the time to be written, and not only, as it does already, for what came before.
    api.CmdPipelineBarrier(commands, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr,
                           0, nullptr);
    pieces.push_back({.part = *openPart});
}

/// Asks for the time at which the piece of the open part is done.
void VulkanBackend::Device::markEnd(bool last) {
    api.CmdWriteTimestamp(commands, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, times, static_cast<std::uint32_t>(2 * pieces.size() - 1));
    pieces.back().ended = true;
    pieces.back().last = last;
}

/// Once the batch is done, says what the parts that ended in it took.
void VulkanBackend::Device::sayParts(bool done) {
    for (std::size_t piece = 0; piece < pieces.size(); ++piece) {
        const Piece& of = pieces[piece];
        if (!of.ended) {
            tookBefore = 0.0; // another part was started before this one ended: it is not said
            continue;
        }
        std::array<std::uint64_t, 2> written{};
        const bool read = done && api.GetQueryPoolResults(device, times, static_cast<std::uint32_t>(2 * piece), 2, sizeof(written), written.data(), sizeof(std::uint64_t),
                                                          VK_QUERY_RESULT_64_BIT) == VK_SUCCESS;
        if (!read) {
            if (!of.last) {
                openPart.reset(); // a part that lost a piece is not said
                partAside.reset();
            }
            tookBefore = 0.0;
            continue;
        }
        const double took = static_cast<double>((written[1] - written[0]) & ticksKept) * nanosecondsPerTick;
        if (of.last) {
            publish({.kind = EventKind::Part, .what = of.part, .took = std::chrono::nanoseconds{static_cast<std::int64_t>(std::llround(tookBefore + took))}});
            tookBefore = 0.0;
        } else {
            tookBefore += took;
        }
    }
    pieces.clear();
}

/// The few bytes in which every batch writes its number last. Taken once, before anything is published.
Result<void> VulkanBackend::Device::prepareProof() {
    auto taken = allocate(sizeof(std::uint32_t), Memory::Readback);
    if (!taken) {
        return std::unexpected(taken.error());
    }
    // Kept by the adapter itself: a buffer keeps its adapter open, and would never let this one close.
    Buffer& buffer = **taken;
    proof = std::exchange(buffer.buffer, VK_NULL_HANDLE);
    proofBacking = std::exchange(buffer.backing, VK_NULL_HANDLE);
    proofSeen = buffer.mapped;
    proofCoherent = buffer.coherent;
    buffer.reserved = 0;
    // What memory holds when it is taken is not known, and could be the number of the first batch: no batch has the number 0.
    std::memset(buffer.mapped, 0, sizeof(std::uint32_t));
    if (!proofCoherent) {
        VkMappedMemoryRange range{};
        range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        range.memory = proofBacking;
        range.size = VK_WHOLE_SIZE;
        if (api.FlushMappedMemoryRanges(device, 1, &range) != VK_SUCCESS) {
            return fail(ErrorCode::Io, "the adapter refused the memory in which a batch says that it is done");
        }
    }
    return {};
}

/// Whether the adapter wrote the number of the last batch.
bool VulkanBackend::Device::proven() const {
    if (!proofCoherent) {
        VkMappedMemoryRange range{};
        range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        range.memory = proofBacking;
        range.size = VK_WHOLE_SIZE;
        if (api.InvalidateMappedMemoryRanges(device, 1, &range) != VK_SUCCESS) {
            return false;
        }
    }
    return *static_cast<const volatile std::uint32_t*>(proofSeen) == batchNumber;
}

/// Hands the batch to the adapter and waits until it is done. The buffers it referred to are
/// released whatever happens. A driver that resets a card can say that a batch is done which it
/// dropped: a batch is done when its last command, which writes its number, was.
Result<void> VulkanBackend::Device::handOver() {
    if (!recording) {
        return {};
    }
    recording = false;
    if (openPart) {
        markEnd(false); // it goes on in the next batch
    }
    separate();
    batchNumber = batchNumber == std::numeric_limits<std::uint32_t>::max() ? 1 : batchNumber + 1;
    api.CmdFillBuffer(commands, proof, 0, sizeof(std::uint32_t), batchNumber);
    VkMemoryBarrier toTheHost{};
    toTheHost.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    toTheHost.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    toTheHost.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    api.CmdPipelineBarrier(commands, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &toTheHost, 0, nullptr, 0, nullptr);
    const auto handedAt = std::chrono::steady_clock::now();
    VkSubmitInfo submission{};
    submission.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submission.commandBufferCount = std::exchange(forgetNext, false) ? 0 : 1;
    submission.pCommandBuffers = &commands;
    const bool submitted = api.EndCommandBuffer(commands) == VK_SUCCESS && api.ResetFences(device, 1, &fence) == VK_SUCCESS &&
                           api.QueueSubmit(queue, 1, &submission, fence) == VK_SUCCESS;
    submittedAt = std::chrono::steady_clock::now();
    const bool saidDone = submitted && api.WaitForFences(device, 1, &fence, VK_TRUE, patience) == VK_SUCCESS;
    if (!saidDone) {
        api.DeviceWaitIdle(device); // nothing of the batch may still run when its buffers go
    }
    const bool done = saidDone && proven();
    doneAt = std::chrono::steady_clock::now();
    const auto waited = doneAt - handedAt;
    api.ResetDescriptorPool(device, descriptors, 0);
    publish({.kind = EventKind::Batch,
             .count = kernelsRecorded,
             .took = std::chrono::duration_cast<std::chrono::nanoseconds>(waited)});
    sayParts(done);
    kernelsRecorded = 0;
    workInBatch = 0;
    stagedBytes = 0;
    inBatch.clear();
    for (const std::shared_ptr<bool>& undone : writtenInBatch) {
        *undone = *undone || !done;
    }
    writtenInBatch.clear();
    ++activity.submissions;
    if (!saidDone) {
        return fail(ErrorCode::Io, "the adapter did not complete a batch of commands");
    }
    if (!done) {
        return fail(ErrorCode::Io, "the driver said that a batch of commands was done, and the adapter did not do it to its end: it may have been reset");
    }
    return {};
}

/// What one command wrote is visible to the next, whether it copies or computes.
void VulkanBackend::Device::separate() {
    VkMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask =
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    const VkPipelineStageFlags stages = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
    api.CmdPipelineBarrier(commands, stages, stages, 0, 1, &barrier, 0, nullptr, 0, nullptr);
}

/// About how many multiplications an element of the result of a kernel takes: what tells a long kernel from a short one.
std::uint64_t VulkanBackend::Device::workOfAnElement(Kernel kernel, const Parameters& parameters) noexcept {
    switch (kernel) {
    case LinearKernel: return std::max(1U, parameters.a);
    case AttentionScoresKernel: return std::max(1U, parameters.a / parameters.c);
    case SoftmaxRowsKernel: return std::max(1U, parameters.a);
    case AttentionSumKernel: return std::max(1U, parameters.b);
    default: return 1;
    }
}

/// Records one kernel over `parameters.count` elements. `bound` are its buffers in the order of
/// their bindings; the last one is written.
Result<void> VulkanBackend::Device::run(Kernel kernel, std::initializer_list<const Buffer*> bound, Parameters parameters) {
    const std::uint32_t groups = (parameters.count + invocationsPerGroup - 1) / invocationsPerGroup;
    const std::uint32_t across = std::min(groups, widestRow);
    const std::uint32_t down = (groups + across - 1) / across;
    if (down > mostRows) {
        return fail(ErrorCode::Unsupported, std::format("this adapter cannot compute {} elements in one kernel", parameters.count));
    }
    parameters.stride = across * invocationsPerGroup;
    if (!yields) {
        return record(kernel, bound, parameters, {.across = across, .down = down});
    }
    // Rows of groups at a time when a row is short, a piece of one row otherwise: a part is never more than a batch may hold,
    // unless one group is.
    const std::uint64_t ofAGroup = invocationsPerGroup * workOfAnElement(kernel, parameters);
    const auto mostGroups = static_cast<std::uint32_t>(std::clamp<std::uint64_t>(workBeforeYielding / ofAGroup, 1, across * std::uint64_t{down}));
    const std::uint32_t wide = std::min(mostGroups, across);
    const std::uint32_t tall = mostGroups / wide;
    for (std::uint32_t y = 0; y < down; y += tall) {
        for (std::uint32_t x = 0; x < across; x += wide) {
            const Part part{.x = x, .y = y, .across = std::min(wide, across - x), .down = std::min(tall, down - y)};
            const std::uint64_t work = ofAGroup * part.across * part.down;
            if (workInBatch != 0 && workInBatch + work > workBeforeYielding) {
                if (auto handed = handOver(); !handed) {
                    return handed;
                }
            }
            if (auto recorded = record(kernel, bound, parameters, part); !recorded) {
                return recorded;
            }
            workInBatch += work;
        }
    }
    return {};
}

/// Records some of the groups of a kernel, or all of them.
Result<void> VulkanBackend::Device::record(Kernel kernel, std::initializer_list<const Buffer*> bound, const Parameters& parameters, const Part& part) {
    if (kernelsRecorded == kernelsPerBatch) {
        if (auto handed = handOver(); !handed) {
            return handed;
        }
    }
    if (auto started = begin(); !started) {
        return started;
    }
    VkDescriptorSet set = VK_NULL_HANDLE;
    VkDescriptorSetAllocateInfo setInfo{};
    setInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    setInfo.descriptorPool = descriptors;
    setInfo.descriptorSetCount = 1;
    setInfo.pSetLayouts = &setLayout;
    if (api.AllocateDescriptorSets(device, &setInfo, &set) != VK_SUCCESS) {
        return fail(ErrorCode::Io, "the adapter refused the bindings of a kernel");
    }
    std::array<VkDescriptorBufferInfo, bindingsPerKernel> buffers{};
    std::array<VkWriteDescriptorSet, bindingsPerKernel> writes{};
    std::uint32_t binding = 0;
    for (const Buffer* buffer : bound) {
        buffers[binding] = {.buffer = buffer->buffer, .offset = 0, .range = VK_WHOLE_SIZE};
        writes[binding].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[binding].dstSet = set;
        writes[binding].dstBinding = binding;
        writes[binding].descriptorCount = 1;
        writes[binding].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[binding].pBufferInfo = &buffers[binding];
        ++binding;
    }
    api.UpdateDescriptorSets(device, binding, writes.data(), 0, nullptr);
    api.CmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines[kernel]);
    api.CmdBindDescriptorSets(commands, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
    api.CmdPushConstants(commands, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Parameters), &parameters);
    if (yields) {
        api.CmdDispatchBase(commands, part.x, part.y, 0, part.across, part.down, 1);
    } else {
        api.CmdDispatch(commands, part.across, part.down, 1);
    }
    separate();
    writtenInBatch.push_back((*(bound.end() - 1))->undone);
    ++kernelsRecorded;
    ++activity.dispatches;
    // What draws is told apart from what computes: a card that only shows a session computes nothing of it.
    const bool draws = kernel == TileKernel || kernel == FillKernel || kernel == ShapeKernel;
    publish({.kind = draws ? EventKind::Drawn : EventKind::Kernel, .what = kernelName[kernel], .count = part.elements(parameters.count, parameters.stride)});
    return {};
}

/// A new tensor of `shape` computed by one kernel from `operands`, bound in their order before it.
Result<Tensor> VulkanBackend::Device::produce(Kernel kernel, std::initializer_list<std::shared_ptr<const Buffer>> operands,
                                              std::vector<std::size_t> shape, Parameters parameters) {
    return produce(kernel, operands, std::move(shape), parameters, precision);
}

/// The same, whose elements are `kept` whatever the backend holds its tensors in: what only the next kernel reads.
Result<Tensor> VulkanBackend::Device::produce(Kernel kernel, std::initializer_list<std::shared_ptr<const Buffer>> operands,
                                              std::vector<std::size_t> shape, Parameters parameters, ElementType kept) {
    const auto bytes = bytesOf(shape, kept);
    if (!bytes) {
        return std::unexpected(bytes.error());
    }
    auto output = allocate(*bytes, Memory::OnAdapter);
    if (!output) {
        return std::unexpected(output.error());
    }
    const Buffer* result = output->get();
    const auto recorded = [&]() -> Result<void> {
        const auto operand = [&](std::size_t i) { return (operands.begin() + i)->get(); };
        switch (operands.size()) {
        case 1: return run(kernel, {operand(0), result}, parameters);
        case 2: return run(kernel, {operand(0), operand(1), result}, parameters);
        default: return run(kernel, {operand(0), operand(1), operand(2), result}, parameters);
        }
    }();
    if (!recorded) {
        return std::unexpected(recorded.error());
    }
    for (const auto& operand : operands) {
        inBatch.push_back(operand);
    }
    inBatch.push_back(*output);
    return Tensor::held(std::move(shape), kept, domain, std::move(*output));
}

Result<std::shared_ptr<const VulkanBackend>> VulkanBackend::create(std::size_t adapterIndex, DomainId domain,
                                                                   std::shared_ptr<EventStream> events, ElementType precision, Pace pace) {
    auto opened = openSession();
    if (!opened) {
        return std::unexpected(opened.error());
    }
    auto d = std::make_shared<Device>();
    d->session = std::move(*opened);
    d->domain = domain;
    d->precision = precision;
    d->yields = pace == Pace::Yielding;
    const Session& session = *d->session;
    if (adapterIndex >= session.devices.size()) {
        return fail(ErrorCode::InvalidArgument,
                    std::format("there is no adapter {} among the {} Vulkan shows", adapterIndex, session.devices.size()));
    }
    const VkPhysicalDevice physical = session.devices[adapterIndex];
    const auto properties2 = session.function<PFN_vkGetPhysicalDeviceProperties2>("vkGetPhysicalDeviceProperties2");
    const auto deviceExtensions =
        session.function<PFN_vkEnumerateDeviceExtensionProperties>("vkEnumerateDeviceExtensionProperties");
    const auto queueFamilies =
        session.function<PFN_vkGetPhysicalDeviceQueueFamilyProperties>("vkGetPhysicalDeviceQueueFamilyProperties");
    const auto memoryProperties =
        session.function<PFN_vkGetPhysicalDeviceMemoryProperties>("vkGetPhysicalDeviceMemoryProperties");
    const auto createDevice = session.function<PFN_vkCreateDevice>("vkCreateDevice");
    const auto deviceProc = session.function<PFN_vkGetDeviceProcAddr>("vkGetDeviceProcAddr");
    if (properties2 == nullptr || deviceExtensions == nullptr || queueFamilies == nullptr || memoryProperties == nullptr ||
        createDevice == nullptr || deviceProc == nullptr) {
        return fail(ErrorCode::Unsupported, "the Vulkan loader lacks a function this backend needs");
    }

    // The adapter and its driver, as every result will name them.
    std::uint32_t extensionCount = 0;
    deviceExtensions(physical, nullptr, &extensionCount, nullptr);
    std::vector<VkExtensionProperties> extensions(extensionCount);
    if (extensionCount != 0) {
        deviceExtensions(physical, nullptr, &extensionCount, extensions.data());
        extensions.resize(extensionCount);
    }
    VkPhysicalDeviceProperties2 properties{};
    properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    VkPhysicalDeviceDriverProperties driver{};
    driver.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
    const bool hasDriver = has(extensions, VK_KHR_DRIVER_PROPERTIES_EXTENSION_NAME);
    if (hasDriver) {
        properties.pNext = &driver;
    }
    properties2(physical, &properties);
    d->description = properties.properties.deviceName;
    if (hasDriver) {
        d->description += std::format(" ({} {})", driver.driverName, driver.driverInfo);
    }
    if (properties.properties.apiVersion < VK_API_VERSION_1_1) {
        return fail(ErrorCode::Unsupported, std::format("{} is older than Vulkan 1.1, which the kernels are compiled for", d->description));
    }
    const VkPhysicalDeviceLimits& limits = properties.properties.limits;
    d->largestBuffer = std::min<std::uint64_t>(limits.maxStorageBufferRange, 0xFFFF'FFFCULL) & ~std::uint64_t{3};
    d->widestRow = std::min(widestRowOfGroups, limits.maxComputeWorkGroupCount[0]);
    d->mostRows = limits.maxComputeWorkGroupCount[1];
    if (limits.maxComputeWorkGroupSize[0] < invocationsPerGroup || limits.maxComputeWorkGroupInvocations < invocationsPerGroup ||
        limits.maxPushConstantsSize < sizeof(Parameters) || d->widestRow == 0 || d->mostRows == 0) {
        return fail(ErrorCode::Unsupported, std::format("{} does not accept the kernels of this backend", d->description));
    }

    std::uint32_t familyCount = 0;
    queueFamilies(physical, &familyCount, nullptr);
    std::vector<VkQueueFamilyProperties> families(familyCount);
    queueFamilies(physical, &familyCount, families.data());
    const auto family = std::ranges::find_if(families, [](const VkQueueFamilyProperties& f) {
        return f.queueCount > 0 && (f.queueFlags & VK_QUEUE_COMPUTE_BIT) != 0;
    });
    if (family == families.end()) {
        return fail(ErrorCode::Unsupported, std::format("{} has no queue that computes", d->description));
    }
    const auto familyIndex = static_cast<std::uint32_t>(family - families.begin());
    const std::uint32_t bitsOfTime = family->timestampValidBits;

    const float priority = 1.0F;
    VkDeviceQueueCreateInfo queueInfo{};
    queueInfo.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queueInfo.queueFamilyIndex = familyIndex;
    queueInfo.queueCount = 1;
    queueInfo.pQueuePriorities = &priority;
    // Handing an image to another program needs four extensions of the driver. Without them the
    // backend computes as before and says why it cannot show what it computed without a copy.
    std::vector<const char*> enabled;
    for (const char* name : {VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME, VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME,
                             VK_KHR_IMAGE_FORMAT_LIST_EXTENSION_NAME, VK_EXT_IMAGE_DRM_FORMAT_MODIFIER_EXTENSION_NAME}) {
        if (has(extensions, name)) {
            enabled.push_back(name);
        } else if (d->exportRefusal.empty()) {
            d->exportRefusal = std::format("the driver of {} lacks {}, which handing over an image needs", d->description, name);
        }
    }
    if (!d->exportRefusal.empty()) {
        enabled.clear();
    } else if (has(extensions, VK_EXT_QUEUE_FAMILY_FOREIGN_EXTENSION_NAME)) {
        enabled.push_back(VK_EXT_QUEUE_FAMILY_FOREIGN_EXTENSION_NAME);
        d->foreignQueue = true;
    }
    // 16-bit floats, in a buffer and in a sum, are two features an adapter may lack: it is asked, and nothing stands in for them.
    VkPhysicalDevice16BitStorageFeatures halfStored{};
    halfStored.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
    VkPhysicalDeviceShaderFloat16Int8Features halfSummed{};
    halfSummed.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
    halfSummed.pNext = &halfStored;
    if (precision == ElementType::Float16) {
        const auto features2 = session.function<PFN_vkGetPhysicalDeviceFeatures2>("vkGetPhysicalDeviceFeatures2");
        if (features2 != nullptr && has(extensions, VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME)) {
            VkPhysicalDeviceFeatures2 features{};
            features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            features.pNext = &halfSummed;
            features2(physical, &features);
        }
        if (halfSummed.shaderFloat16 != VK_TRUE || halfStored.storageBuffer16BitAccess != VK_TRUE) {
            return fail(ErrorCode::Unsupported, std::format("{} does not say that it computes in 16-bit floats and reads them from a buffer", d->description));
        }
        enabled.push_back(VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME);
        // Only what the kernels use is asked for.
        halfSummed.shaderInt8 = VK_FALSE;
        halfStored.uniformAndStorageBuffer16BitAccess = VK_FALSE;
        halfStored.storagePushConstant16 = VK_FALSE;
        halfStored.storageInputOutput16 = VK_FALSE;
    }
    VkDeviceCreateInfo deviceInfo{};
    deviceInfo.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    deviceInfo.pNext = precision == ElementType::Float16 ? &halfSummed : nullptr;
    deviceInfo.queueCreateInfoCount = 1;
    deviceInfo.pQueueCreateInfos = &queueInfo;
    deviceInfo.enabledExtensionCount = static_cast<std::uint32_t>(enabled.size());
    deviceInfo.ppEnabledExtensionNames = enabled.data();
    if (createDevice(physical, &deviceInfo, nullptr, &d->device) != VK_SUCCESS) {
        return fail(ErrorCode::Unsupported, std::format("{} could not be opened", d->description));
    }
    d->physical = physical;
    d->queueFamily = familyIndex;
    bool complete = true;
#define X(name)                                                                                                        \
    d->api.name = reinterpret_cast<PFN_vk##name>(deviceProc(d->device, "vk" #name));                                   \
    complete = complete && d->api.name != nullptr;
    WORLDBOLT_DEVICE_FUNCTIONS(X)
#undef X
    if (!complete) {
        return fail(ErrorCode::Unsupported, std::format("the driver of {} lacks a function this backend needs", d->description));
    }
    if (d->exportRefusal.empty()) {
        d->getMemoryFd = reinterpret_cast<PFN_vkGetMemoryFdKHR>(deviceProc(d->device, "vkGetMemoryFdKHR"));
        if (d->getMemoryFd == nullptr) {
            d->exportRefusal = std::format("the driver of {} does not give the function that exports memory", d->description);
        }
    }
    const Api& api = d->api;
    api.GetDeviceQueue(d->device, familyIndex, 0, &d->queue);
    memoryProperties(physical, &d->memory);

    VkCommandPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    poolInfo.queueFamilyIndex = familyIndex;
    VkCommandBufferAllocateInfo commandInfo{};
    commandInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    commandInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    commandInfo.commandBufferCount = 1;
    VkFenceCreateInfo fenceInfo{};
    fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (api.CreateCommandPool(d->device, &poolInfo, nullptr, &d->pool) != VK_SUCCESS) {
        return fail(ErrorCode::Io, "the adapter refused a command pool");
    }
    commandInfo.commandPool = d->pool;
    if (api.AllocateCommandBuffers(d->device, &commandInfo, &d->commands) != VK_SUCCESS ||
        api.CreateFence(d->device, &fenceInfo, nullptr, &d->fence) != VK_SUCCESS) {
        return fail(ErrorCode::Io, "the adapter refused a command buffer or a fence");
    }

    // The time of a part, on the clock of the adapter: without one, the backend computes as before and says that it times nothing.
    if (bitsOfTime != 0 && limits.timestampPeriod > 0.0F) {
        VkQueryPoolCreateInfo timesInfo{};
        timesInfo.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        timesInfo.queryType = VK_QUERY_TYPE_TIMESTAMP;
        timesInfo.queryCount = 2 * piecesPerBatch;
        if (api.CreateQueryPool(d->device, &timesInfo, nullptr, &d->times) != VK_SUCCESS) {
            d->times = VK_NULL_HANDLE;
        }
        d->nanosecondsPerTick = static_cast<double>(limits.timestampPeriod);
        d->ticksKept = bitsOfTime >= 64 ? ~std::uint64_t{0} : (std::uint64_t{1} << bitsOfTime) - 1;
    }

    // One layout for every kernel: up to four buffers and the same parameters.
    std::array<VkDescriptorSetLayoutBinding, bindingsPerKernel> bindings{};
    for (std::uint32_t i = 0; i < bindingsPerKernel; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo setLayoutInfo{};
    setLayoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    setLayoutInfo.bindingCount = bindingsPerKernel;
    setLayoutInfo.pBindings = bindings.data();
    const VkPushConstantRange parametersRange{.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = sizeof(Parameters)};
    VkPipelineLayoutCreateInfo layoutInfo{};
    layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layoutInfo.setLayoutCount = 1;
    layoutInfo.pSetLayouts = &d->setLayout;
    layoutInfo.pushConstantRangeCount = 1;
    layoutInfo.pPushConstantRanges = &parametersRange;
    const VkDescriptorPoolSize poolSize{.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                        .descriptorCount = kernelsPerBatch * bindingsPerKernel};
    VkDescriptorPoolCreateInfo descriptorPoolInfo{};
    descriptorPoolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    descriptorPoolInfo.maxSets = kernelsPerBatch;
    descriptorPoolInfo.poolSizeCount = 1;
    descriptorPoolInfo.pPoolSizes = &poolSize;
    if (api.CreateDescriptorSetLayout(d->device, &setLayoutInfo, nullptr, &d->setLayout) != VK_SUCCESS ||
        api.CreatePipelineLayout(d->device, &layoutInfo, nullptr, &d->layout) != VK_SUCCESS ||
        api.CreateDescriptorPool(d->device, &descriptorPoolInfo, nullptr, &d->descriptors) != VK_SUCCESS) {
        return fail(ErrorCode::Io, "the adapter refused the layout of the kernels");
    }
    for (std::size_t kernel = 0; kernel < kernelCount; ++kernel) {
        const std::span<const std::uint32_t> words = wordsOf(kernel, precision == ElementType::Float16);
        VkShaderModuleCreateInfo moduleInfo{};
        moduleInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        moduleInfo.codeSize = words.size_bytes();
        moduleInfo.pCode = words.data();
        VkShaderModule code = VK_NULL_HANDLE;
        if (api.CreateShaderModule(d->device, &moduleInfo, nullptr, &code) != VK_SUCCESS) {
            return fail(ErrorCode::Unsupported, std::format("the driver of {} refused a kernel", d->description));
        }
        VkComputePipelineCreateInfo pipelineInfo{};
        pipelineInfo.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        pipelineInfo.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        pipelineInfo.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        pipelineInfo.stage.module = code;
        pipelineInfo.stage.pName = "main";
        pipelineInfo.layout = d->layout;
        pipelineInfo.flags = d->yields ? VK_PIPELINE_CREATE_DISPATCH_BASE_BIT : 0; // its kernels start elsewhere than at the first group
        const VkResult built = api.CreateComputePipelines(d->device, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &d->pipelines[kernel]);
        api.DestroyShaderModule(d->device, code, nullptr);
        if (built != VK_SUCCESS) {
            return fail(ErrorCode::Unsupported, std::format("the driver of {} could not build a kernel", d->description));
        }
    }
    if (auto ready = d->prepareProof(); !ready) {
        return std::unexpected(ready.error());
    }
    std::shared_ptr<const VulkanBackend> backend{new VulkanBackend{d}};
    if (events) {
        // From here on: nothing was taken or moved while the adapter was being opened.
        const std::lock_guard lock{d->mutex};
        d->executor = events->name(backend->device());
        if (d->domain != hostDomain) {
            events->describeDomain(d->domain.value, std::format("memory of {}", d->description));
        }
        for (std::size_t kernel = 0; kernel < kernelCount; ++kernel) {
            d->kernelName[kernel] = events->name(kernelNames[kernel]);
        }
        d->events = std::move(events);
    }
    return backend;
}

VulkanBackend::VulkanBackend(std::shared_ptr<Device> device) : device_{std::move(device)} {}

bool VulkanBackend::yields() const noexcept { return device_->yields; }

void VulkanBackend::forgetNextBatch() const {
    const std::lock_guard lock{device_->mutex};
    device_->forgetNext = true;
}

VulkanBackend::~VulkanBackend() {
    // A batch that was never fetched refers to buffers that keep the adapter open: it is settled
    // here so that the adapter closes when its last tensor goes.
    const std::lock_guard lock{device_->mutex};
    static_cast<void>(device_->handOver());
    device_->inBatch.clear();
}

DomainId VulkanBackend::domain() const noexcept { return device_->domain; }
ElementType VulkanBackend::precision() const noexcept { return device_->precision; }

bool VulkanBackend::timesParts() const noexcept { return device_->events != nullptr && device_->times != VK_NULL_HANDLE; }

void VulkanBackend::startPart(std::string_view name) const {
    if (!timesParts()) {
        return;
    }
    Device& d = *device_;
    const std::uint32_t part = d.events->name(name);
    const std::lock_guard lock{d.mutex};
    d.dropOpen();
    // A batch that cannot be started is refused again to the next operation, which says so.
    if (d.begin()) {
        d.openPart = part;
        d.markStart();
    }
}

void VulkanBackend::endPart() const {
    if (!timesParts()) {
        return;
    }
    Device& d = *device_;
    const std::lock_guard lock{d.mutex};
    if (!d.openPart) {
        return;
    }
    if (!d.begin()) {
        d.tookBefore = 0.0;
    } else if (d.openPart) {
        d.markEnd(true);
    }
    d.openPart.reset();
}

void VulkanBackend::dropPart() const {
    if (!timesParts()) {
        return;
    }
    const std::lock_guard lock{device_->mutex};
    device_->dropOpen();
}

std::string VulkanBackend::device() const { return device_->description; }
std::uint64_t VulkanBackend::largestTensorBytes() const noexcept { return device_->largestBuffer; }

VulkanBackend::Activity VulkanBackend::activity() const {
    const std::lock_guard lock{device_->mutex};
    return device_->activity;
}

Result<Tensor> VulkanBackend::place(Tensor tensor) const {
    Device& d = *device_;
    if (const auto& held = tensor.heldElements(); held != nullptr) {
        if (held->holder() == &d) {
            return tensor; // already where this backend computes
        }
        return fail(ErrorCode::InvalidArgument, "another executor holds this tensor: fetch it through its own backend first");
    }
    const auto values = tensor.floats();
    if (!values) {
        return std::unexpected(values.error());
    }
    const std::lock_guard lock{d.mutex};
    const auto bytes = d.bytesOf(tensor.shape());
    if (!bytes) {
        return std::unexpected(bytes.error());
    }
    auto staging = d.allocate(*bytes, Memory::Staging);
    auto target = d.allocate(*bytes, Memory::OnAdapter);
    if (!staging || !target) {
        return std::unexpected(!staging ? staging.error() : target.error());
    }
    if (d.precision == ElementType::Float16) {
        // Rounded here to the nearest half: what crosses the link is what the adapter holds.
        std::ranges::transform(*values, static_cast<std::uint16_t*>((*staging)->mapped), narrowToHalf);
    } else {
        std::memcpy((*staging)->mapped, values->data(), static_cast<std::size_t>(*bytes));
    }
    if (auto started = d.begin(); !started) {
        return std::unexpected(started.error());
    }
    const VkBufferCopy region{.srcOffset = 0, .dstOffset = 0, .size = *bytes};
    d.api.CmdCopyBuffer(d.commands, (*staging)->buffer, (*target)->buffer, 1, &region);
    d.separate();
    d.writtenInBatch.push_back((*target)->undone);
    d.inBatch.push_back(*staging);
    d.inBatch.push_back(*target);
    d.stagedBytes += *bytes;
    d.activity.bytesPlaced += *bytes;
    d.publish({.kind = EventKind::Placed, .domain = d.domain.value, .bytes = *bytes});
    auto placed = Tensor::held({tensor.shape().begin(), tensor.shape().end()}, d.precision, d.domain, std::move(*target));
    if (d.stagedBytes > stagedBeforeHandover) {
        if (auto handed = d.handOver(); !handed) {
            return std::unexpected(handed.error());
        }
    }
    return placed;
}

Result<Tensor> VulkanBackend::fetch(Tensor tensor) const {
    FetchTook unasked;
    return fetchTimed(std::move(tensor), unasked);
}

Result<Tensor> VulkanBackend::fetchTimed(Tensor tensor, FetchTook& took) const {
    const auto asked = std::chrono::steady_clock::now();
    took = {};
    Device& d = *device_;
    if (tensor.heldElements() == nullptr) {
        return tensor; // the program can read it already
    }
    const std::lock_guard lock{d.mutex};
    const auto source = d.own(tensor, "the tensor to fetch");
    if (!source) {
        return std::unexpected(source.error());
    }
    auto readback = d.allocate((*source)->bytes, Memory::Readback);
    if (!readback) {
        return std::unexpected(readback.error());
    }
    if (auto started = d.begin(); !started) {
        return std::unexpected(started.error());
    }
    const VkBufferCopy region{.srcOffset = 0, .dstOffset = 0, .size = (*source)->bytes};
    d.api.CmdCopyBuffer(d.commands, (*source)->buffer, (*readback)->buffer, 1, &region);
    if (auto handed = d.handOver(); !handed) {
        return std::unexpected(handed.error());
    }
    if (!(*readback)->coherent) {
        VkMappedMemoryRange range{};
        range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        range.memory = (*readback)->backing;
        range.size = VK_WHOLE_SIZE;
        if (d.api.InvalidateMappedMemoryRanges(d.device, 1, &range) != VK_SUCCESS) {
            return fail(ErrorCode::Io, "what the adapter computed could not be read back");
        }
    }
    auto result = Tensor::create({tensor.shape().begin(), tensor.shape().end()});
    if (!result) {
        return result;
    }
    if (d.precision == ElementType::Float16) {
        std::ranges::transform(std::span{static_cast<const std::uint16_t*>((*readback)->mapped), result->elementCount()}, result->floats()->begin(), widenFromHalf);
    } else {
        std::memcpy(result->floats()->data(), (*readback)->mapped, static_cast<std::size_t>((*source)->bytes));
    }
    const auto in = [](std::chrono::steady_clock::duration span) { return std::chrono::duration_cast<std::chrono::nanoseconds>(span); };
    took = {.known = true,
            .handingOver = in(d.submittedAt - asked),
            .waiting = in(d.doneAt - d.submittedAt),
            .bringingBack = in(std::chrono::steady_clock::now() - d.doneAt)};
    d.activity.bytesFetched += (*source)->bytes;
    d.publish({.kind = EventKind::Fetched, .domain = d.domain.value, .bytes = (*source)->bytes});
    return result;
}

Result<Tensor> VulkanBackend::linear(const Tensor& input, const Tensor& weight, const Tensor& bias) const {
    Device& d = *device_;
    const std::lock_guard lock{d.mutex};
    const auto x = d.own(input, "the input of a linear layer");
    const auto w = d.own(weight, "the weight of a linear layer");
    const auto b = d.own(bias, "the bias of a linear layer");
    if (!x || !w || !b) {
        return std::unexpected(!x ? x.error() : !w ? w.error() : b.error());
    }
    if (input.rank() != 2 || weight.rank() != 2 || bias.rank() != 1) {
        return fail(ErrorCode::ShapeMismatch, "a linear layer takes a matrix, a matrix of weights and a vector of biases");
    }
    const std::size_t rows = input.shape()[0];
    const std::size_t in = input.shape()[1];
    const std::size_t out = weight.shape()[0];
    if (weight.shape()[1] != in || bias.shape()[0] != out) {
        return fail(ErrorCode::ShapeMismatch,
                    std::format("a linear layer of weight {}x{} and bias {} cannot take {} features", out, weight.shape()[1],
                                bias.shape()[0], in));
    }
    const auto bytes = d.bytesOf(std::array{rows, out});
    if (!bytes) {
        return std::unexpected(bytes.error());
    }
    return d.produce(LinearKernel, {*x, *w, *b}, {rows, out},
                     {.count = static_cast<std::uint32_t>(rows * out),
                      .a = static_cast<std::uint32_t>(in),
                      .b = static_cast<std::uint32_t>(out)});
}

Result<Tensor> VulkanBackend::gelu(const Tensor& input) const {
    Device& d = *device_;
    const std::lock_guard lock{d.mutex};
    const auto x = d.own(input, "the operand of an activation");
    if (!x) {
        return std::unexpected(x.error());
    }
    return d.produce(GeluKernel, {*x}, {input.shape().begin(), input.shape().end()},
                     {.count = static_cast<std::uint32_t>(input.elementCount())});
}

Result<Tensor> VulkanBackend::add(const Tensor& first, const Tensor& second) const {
    Device& d = *device_;
    const std::lock_guard lock{d.mutex};
    const auto a = d.own(first, "the first term of a sum");
    const auto b = d.own(second, "the second term of a sum");
    if (!a || !b) {
        return std::unexpected(!a ? a.error() : b.error());
    }
    if (!std::ranges::equal(first.shape(), second.shape())) {
        return fail(ErrorCode::ShapeMismatch, "two tensors of different shapes cannot be added");
    }
    return d.produce(AddKernel, {*a, *b}, {first.shape().begin(), first.shape().end()},
                     {.count = static_cast<std::uint32_t>(first.elementCount())});
}

Result<Tensor> VulkanBackend::concatenateColumns(std::span<const Tensor* const> parts) const {
    Device& d = *device_;
    const std::lock_guard lock{d.mutex};
    if (parts.empty()) {
        return fail(ErrorCode::InvalidArgument, "there is nothing to concatenate");
    }
    std::vector<std::shared_ptr<const Buffer>> buffers;
    std::size_t columns = 0;
    for (const Tensor* part : parts) {
        auto buffer = d.own(*part, "a part of a concatenation");
        if (!buffer) {
            return std::unexpected(buffer.error());
        }
        if (part->rank() != 2) {
            return fail(ErrorCode::ShapeMismatch, "a part of a concatenation must have 2 dimensions");
        }
        if (part->shape()[0] != parts.front()->shape()[0]) {
            return fail(ErrorCode::ShapeMismatch, "matrices with different numbers of rows cannot be put side by side");
        }
        columns += part->shape()[1];
        buffers.push_back(std::move(*buffer));
    }
    const std::size_t rows = parts.front()->shape()[0];
    const auto bytes = d.bytesOf(std::array{rows, columns});
    if (!bytes) {
        return std::unexpected(bytes.error());
    }
    auto output = d.allocate(*bytes, Memory::OnAdapter);
    if (!output) {
        return std::unexpected(output.error());
    }
    std::size_t offset = 0;
    for (std::size_t i = 0; i < parts.size(); ++i) {
        const std::size_t width = parts[i]->shape()[1];
        const auto recorded = d.run(CopyColumnsKernel, {buffers[i].get(), output->get()},
                                    {.count = static_cast<std::uint32_t>(rows * width),
                                     .a = static_cast<std::uint32_t>(width),
                                     .b = static_cast<std::uint32_t>(columns),
                                     .c = static_cast<std::uint32_t>(offset)});
        if (!recorded) {
            return std::unexpected(recorded.error());
        }
        // Kept from here: a batch handed over between two parts must not release them.
        d.inBatch.push_back(buffers[i]);
        d.inBatch.push_back(*output);
        offset += width;
    }
    return Tensor::held({rows, columns}, d.precision, d.domain, std::move(*output));
}

Result<Tensor> VulkanBackend::meanOfRows(const Tensor& input) const {
    Device& d = *device_;
    const std::lock_guard lock{d.mutex};
    const auto x = d.own(input, "the operand of a mean of rows");
    if (!x) {
        return std::unexpected(x.error());
    }
    if (input.rank() != 2) {
        return fail(ErrorCode::ShapeMismatch, "the operand of a mean of rows must have 2 dimensions");
    }
    const std::size_t rows = input.shape()[0];
    const std::size_t columns = input.shape()[1];
    return d.produce(MeanOfRowsKernel, {*x}, {1, columns},
                     {.count = static_cast<std::uint32_t>(columns),
                      .a = static_cast<std::uint32_t>(rows),
                      .b = static_cast<std::uint32_t>(columns)});
}

Result<Tensor> VulkanBackend::normaliseRows(const Tensor& input, const Tensor& weight, const Tensor& bias, float epsilon) const {
    Device& d = *device_;
    const std::lock_guard lock{d.mutex};
    const auto x = d.own(input, "the operand of a normalisation of rows");
    const auto w = d.own(weight, "the weight of a normalisation of rows");
    const auto b = d.own(bias, "the bias of a normalisation of rows");
    if (!x || !w || !b) {
        return std::unexpected(!x ? x.error() : !w ? w.error() : b.error());
    }
    if (input.rank() != 2 || weight.rank() != 1 || bias.rank() != 1) {
        return fail(ErrorCode::ShapeMismatch, "a normalisation of rows takes a matrix, a vector of weights and a vector of biases");
    }
    const std::size_t rows = input.shape()[0];
    const std::size_t columns = input.shape()[1];
    if (columns == 0 || weight.shape()[0] != columns || bias.shape()[0] != columns) {
        return fail(ErrorCode::ShapeMismatch, std::format("a normalisation of weight {} and bias {} cannot take rows of {} elements", weight.shape()[0],
                                                          bias.shape()[0], columns));
    }
    if (!(epsilon >= 0.0F)) {
        return fail(ErrorCode::InvalidArgument, "what is added to the variance of a row is not negative");
    }
    // One invocation for each row: the mean and the variance of a row are computed once.
    return d.produce(NormaliseRowsKernel, {*x, *w, *b}, {rows, columns},
                     {.count = static_cast<std::uint32_t>(rows), .a = static_cast<std::uint32_t>(columns), .low = epsilon});
}

Result<Tensor> VulkanBackend::turnPairs(const Tensor& input, const Tensor& cosines, const Tensor& sines) const {
    Device& d = *device_;
    const std::lock_guard lock{d.mutex};
    const auto x = d.own(input, "the rows whose pairs are turned");
    const auto c = d.own(cosines, "the cosines pairs are turned by");
    const auto s = d.own(sines, "the sines pairs are turned by");
    if (!x || !c || !s) {
        return std::unexpected(!x ? x.error() : !c ? c.error() : s.error());
    }
    if (auto fits = pairsFit(input, cosines, sines); !fits) {
        return std::unexpected(fits.error());
    }
    return d.produce(TurnPairsKernel, {*x, *c, *s}, {input.shape().begin(), input.shape().end()},
                     {.count = static_cast<std::uint32_t>(input.elementCount()),
                      .a = static_cast<std::uint32_t>(input.shape()[1]),
                      .b = static_cast<std::uint32_t>(cosines.shape()[1])});
}

Result<Tensor> VulkanBackend::attention(const Tensor& queries, const Tensor& keys, const Tensor& values, std::size_t heads) const {
    return attended(queries, keys, values, heads, nullptr);
}

Result<Tensor> VulkanBackend::biasedAttention(const Tensor& queries, const Tensor& keys, const Tensor& values, const Tensor& bias) const {
    if (auto fits = biasFits(queries, keys, bias); !fits) {
        return std::unexpected(fits.error());
    }
    return attended(queries, keys, values, bias.shape()[0], &bias);
}

Result<Tensor> VulkanBackend::attended(const Tensor& queries, const Tensor& keys, const Tensor& values, std::size_t heads, const Tensor* bias) const {
    Device& d = *device_;
    const std::lock_guard lock{d.mutex};
    const auto q = d.own(queries, "the queries of an attention");
    const auto k = d.own(keys, "the keys of an attention");
    const auto v = d.own(values, "the values of an attention");
    if (!q || !k || !v) {
        return std::unexpected(!q ? q.error() : !k ? k.error() : v.error());
    }
    std::shared_ptr<const Buffer> added;
    if (bias != nullptr) {
        auto b = d.own(*bias, "the bias of an attention");
        if (!b) {
            return std::unexpected(b.error());
        }
        added = std::move(*b);
    }
    if (queries.rank() != 2 || keys.rank() != 2 || values.rank() != 2) {
        return fail(ErrorCode::ShapeMismatch, "an attention takes three matrices: queries, keys and values");
    }
    const std::size_t asking = queries.shape()[0];
    const std::size_t asked = keys.shape()[0];
    const std::size_t columns = queries.shape()[1];
    if (heads == 0 || columns == 0 || columns % heads != 0) {
        return fail(ErrorCode::InvalidArgument, std::format("{} columns cannot be shared out to {} heads", columns, heads));
    }
    if (keys.shape()[1] != columns || values.shape()[1] != columns || values.shape()[0] != asked || asked == 0) {
        return fail(ErrorCode::ShapeMismatch, std::format("an attention of queries {}x{}, keys {}x{} and values {}x{} cannot be computed", asking, columns, asked,
                                                          keys.shape()[1], values.shape()[0], values.shape()[1]));
    }
    const std::size_t rows = heads * asking;
    if (rows * asked > std::numeric_limits<std::uint32_t>::max() || asking * columns > std::numeric_limits<std::uint32_t>::max()) {
        return fail(ErrorCode::Unsupported, std::format("an attention of {} heads, {} queries and {} keys is more than one kernel computes", heads, asking, asked));
    }
    // Three kernels, each on what the one before left on the adapter: the products of each head, their softmax row by
    // row, and the values added with those weights. Nothing comes back to host memory between them. The products are
    // kept in 32-bit floats at any precision: one beyond a 16-bit float would be infinite before the softmax.
    const auto scores = d.produce(AttentionScoresKernel, {*q, *k}, {rows, asked},
                                  {.count = static_cast<std::uint32_t>(rows * asked),
                                   .a = static_cast<std::uint32_t>(columns),
                                   .b = static_cast<std::uint32_t>(asked),
                                   .c = static_cast<std::uint32_t>(heads),
                                   .low = static_cast<float>(1.0 / std::sqrt(static_cast<double>(columns / heads))),
                                   .d = static_cast<std::uint32_t>(asking)},
                                  ElementType::Float32);
    if (!scores) {
        return scores;
    }
    const auto scored = d.own(*scores, "the products of an attention", ElementType::Float32);
    if (!scored) {
        return std::unexpected(scored.error());
    }
    if (added != nullptr) {
        // Added where the products are: no second table of them is kept.
        if (auto moved = d.run(BiasScoresKernel, {added.get(), scored->get()}, {.count = static_cast<std::uint32_t>(rows * asked)}); !moved) {
            return std::unexpected(moved.error());
        }
        d.inBatch.push_back(added);
        d.inBatch.push_back(*scored);
    }
    const auto weights = d.produce(SoftmaxRowsKernel, {*scored}, {rows, asked}, {.count = static_cast<std::uint32_t>(rows), .a = static_cast<std::uint32_t>(asked)});
    if (!weights) {
        return weights;
    }
    const auto weighted = d.own(*weights, "the weights of an attention");
    if (!weighted) {
        return std::unexpected(weighted.error());
    }
    auto attended = d.produce(AttentionSumKernel, {*weighted, *v}, {asking, columns},
                              {.count = static_cast<std::uint32_t>(asking * columns),
                               .a = static_cast<std::uint32_t>(columns),
                               .b = static_cast<std::uint32_t>(asked),
                               .c = static_cast<std::uint32_t>(heads),
                               .d = static_cast<std::uint32_t>(asking)});
    if (!attended) {
        return attended;
    }
    // A large attention is handed to the adapter at once, with what was asked before it: a batch is waited for a
    // limited time, and the blocks of a model, each with such an attention, would else be one batch; and what the
    // three kernels left between them is given back as soon as it is done.
    if (static_cast<std::uint64_t>(rows) * asked * (columns / heads) >= largeAttention) {
        if (const auto handed = d.handOver(); !handed) {
            return std::unexpected(handed.error());
        }
    }
    return attended;
}

Result<Tensor> VulkanBackend::repeatRow(const Tensor& row, std::size_t rows) const {
    Device& d = *device_;
    const std::lock_guard lock{d.mutex};
    const auto x = d.own(row, "the row to repeat");
    if (!x) {
        return std::unexpected(x.error());
    }
    if (row.rank() != 2 || row.shape()[0] != 1) {
        return fail(ErrorCode::ShapeMismatch, "only a matrix of one row can be repeated");
    }
    const std::size_t columns = row.shape()[1];
    const auto bytes = d.bytesOf(std::array{rows, columns});
    if (!bytes) {
        return std::unexpected(bytes.error());
    }
    return d.produce(RepeatRowKernel, {*x}, {rows, columns},
                     {.count = static_cast<std::uint32_t>(rows * columns), .a = static_cast<std::uint32_t>(columns)});
}

Result<Tensor> VulkanBackend::clamp(const Tensor& input, float low, float high) const {
    Device& d = *device_;
    const std::lock_guard lock{d.mutex};
    if (!(low <= high)) {
        return fail(ErrorCode::InvalidArgument, "the bounds of a clamp are not ordered");
    }
    const auto x = d.own(input, "the operand of a clamp");
    if (!x) {
        return std::unexpected(x.error());
    }
    return d.produce(ClampKernel, {*x}, {input.shape().begin(), input.shape().end()},
                     {.count = static_cast<std::uint32_t>(input.elementCount()), .low = low, .high = high});
}

// ---------------------------------------------------------------------------------------------
// Showing a tensor (ADR-017)
// ---------------------------------------------------------------------------------------------

/// The modifiers in which the adapter can hand over an image of four bytes a pixel that it
/// wrote by a copy: those of one plane that the driver says it exports as a DMA-BUF.
std::vector<std::uint64_t> VulkanBackend::Device::exportableModifiers() const {
    const auto formatProperties = session->function<PFN_vkGetPhysicalDeviceFormatProperties2>("vkGetPhysicalDeviceFormatProperties2");
    const auto imageProperties =
        session->function<PFN_vkGetPhysicalDeviceImageFormatProperties2>("vkGetPhysicalDeviceImageFormatProperties2");
    std::vector<std::uint64_t> modifiers;
    if (formatProperties == nullptr || imageProperties == nullptr || !exportRefusal.empty()) {
        return modifiers;
    }
    VkDrmFormatModifierPropertiesListEXT list{};
    list.sType = VK_STRUCTURE_TYPE_DRM_FORMAT_MODIFIER_PROPERTIES_LIST_EXT;
    VkFormatProperties2 properties{};
    properties.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2;
    properties.pNext = &list;
    formatProperties(physical, VK_FORMAT_B8G8R8A8_UNORM, &properties);
    std::vector<VkDrmFormatModifierPropertiesEXT> entries(list.drmFormatModifierCount);
    list.pDrmFormatModifierProperties = entries.data();
    formatProperties(physical, VK_FORMAT_B8G8R8A8_UNORM, &properties);
    for (const VkDrmFormatModifierPropertiesEXT& entry : entries) {
        if (entry.drmFormatModifierPlaneCount != 1 || (entry.drmFormatModifierTilingFeatures & VK_FORMAT_FEATURE_TRANSFER_DST_BIT) == 0) {
            continue;
        }
        VkPhysicalDeviceImageDrmFormatModifierInfoEXT modifierInfo{};
        modifierInfo.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_DRM_FORMAT_MODIFIER_INFO_EXT;
        modifierInfo.drmFormatModifier = entry.drmFormatModifier;
        modifierInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VkPhysicalDeviceExternalImageFormatInfo external{};
        external.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO;
        external.pNext = &modifierInfo;
        external.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
        VkPhysicalDeviceImageFormatInfo2 info{};
        info.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2;
        info.pNext = &external;
        info.format = VK_FORMAT_B8G8R8A8_UNORM;
        info.type = VK_IMAGE_TYPE_2D;
        info.tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT;
        info.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        VkExternalImageFormatProperties externalProperties{};
        externalProperties.sType = VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES;
        VkImageFormatProperties2 imageFormat{};
        imageFormat.sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2;
        imageFormat.pNext = &externalProperties;
        if (imageProperties(physical, &info, &imageFormat) == VK_SUCCESS &&
            (externalProperties.externalMemoryProperties.externalMemoryFeatures & VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT) != 0) {
            modifiers.push_back(entry.drmFormatModifier);
        }
    }
    return modifiers;
}

/// Whether a scene can be drawn: its size, and for each tile its rectangle, its tensors and how
/// they hold their images.
Result<void> VulkanBackend::Device::checkScene(std::span<const Tile> tiles, std::span<const Shape> shapes, std::uint32_t width,
                                               std::uint32_t height) const {
    for (const Shape& shape : shapes) {
        const bool finite = std::isfinite(shape.x0) && std::isfinite(shape.y0) && std::isfinite(shape.x1) && std::isfinite(shape.y1) &&
                            std::isfinite(shape.radius) && std::isfinite(shape.outline);
        if (!finite || shape.radius < 0.0F || shape.outline < 0.0F) {
            return fail(ErrorCode::InvalidArgument, "a shape of a scene has a position or a size that is not a number, or is negative");
        }
        if (shape.kind == Shape::Kind::Box && (shape.x1 < shape.x0 || shape.y1 < shape.y0)) {
            return fail(ErrorCode::InvalidArgument, "a box of a scene has its right before its left, or its bottom above its top");
        }
    }
    if (width == 0 || height == 0 || width > 16384 || height > 16384 ||
        static_cast<std::uint64_t>(width) * height * 4 > largestBuffer) {
        return fail(ErrorCode::InvalidArgument, std::format("an image of {}x{} cannot be drawn", width, height));
    }
    const auto holds = [](const Tensor& tensor, const ImageLayout& held) {
        const bool byPatch = held.patch > 1;
        if (byPatch && (held.patch > 0xFFFF || held.columns % held.patch != 0 || held.rows % held.patch != 0)) {
            return false;
        }
        return tensor.elementCount() == static_cast<std::size_t>(held.columns) * held.rows;
    };
    for (const Tile& tile : tiles) {
        if (tile.shown == nullptr) {
            return fail(ErrorCode::InvalidArgument, "a tile of a scene shows nothing");
        }
        if (auto held = own(*tile.shown, "the tensor a tile shows"); !held) {
            return std::unexpected(held.error());
        }
        // The kernel multiplies a side of the rectangle by a side of the image in 32 bits.
        if (tile.layout.columns == 0 || tile.layout.rows == 0 || tile.layout.columns > 65536 || tile.layout.rows > 65536) {
            return fail(ErrorCode::InvalidArgument,
                        std::format("an image of {}x{} cannot be shown", tile.layout.columns, tile.layout.rows));
        }
        if (!holds(*tile.shown, tile.layout)) {
            return fail(ErrorCode::ShapeMismatch, std::format("a tensor of {} elements does not hold an image of {}x{} in patches of {}",
                                                              tile.shown->elementCount(), tile.layout.columns, tile.layout.rows,
                                                              tile.layout.patch));
        }
        if (tile.minus != nullptr) {
            if (auto held = own(*tile.minus, "the tensor a tile takes away"); !held) {
                return std::unexpected(held.error());
            }
            const ImageLayout other{.columns = tile.layout.columns, .rows = tile.layout.rows, .patch = tile.minusPatch};
            if (!holds(*tile.minus, other)) {
                return fail(ErrorCode::ShapeMismatch, "the two images of a difference do not have the same size");
            }
        }
        if (tile.width == 0 || tile.height == 0 || tile.x >= width || tile.y >= height || tile.width > width - tile.x ||
            tile.height > height - tile.y) {
            return fail(ErrorCode::InvalidArgument, std::format("a tile of {}x{} at {},{} is not inside a scene of {}x{}", tile.width,
                                                                tile.height, tile.x, tile.y, width, height));
        }
    }
    return {};
}

/// Records the kernels that draw a scene of `width` x `height` pixels, its ground first and then
/// its tiles in their order, and gives the buffer the pixels will be in once the batch is done.
/// The scene was checked.
Result<std::shared_ptr<Buffer>> VulkanBackend::Device::draw(std::span<const Tile> tiles, std::span<const Shape> shapes, std::uint32_t width,
                                                            std::uint32_t height, std::uint32_t background) {
    auto pixels = allocate(static_cast<std::uint64_t>(width) * height * 4, Memory::OnAdapter);
    if (!pixels) {
        return pixels;
    }
    if (auto filled = run(FillKernel, {pixels->get()}, {.count = width * height, .a = background}); !filled) {
        return std::unexpected(filled.error());
    }
    inBatch.push_back(*pixels);
    for (const Tile& tile : tiles) {
        const auto shown = own(*tile.shown, "the tensor a tile shows");
        const auto minus = tile.minus != nullptr ? own(*tile.minus, "the tensor a tile takes away") : shown;
        if (!shown || !minus) {
            return std::unexpected(!shown ? shown.error() : minus.error());
        }
        const auto recorded = run(TileKernel, {shown->get(), minus->get(), pixels->get()},
                                  {.count = tile.width * tile.height,
                                   .a = width,
                                   .b = tile.x,
                                   .c = tile.y,
                                   .low = tile.gain,
                                   .high = tile.minus != nullptr ? 1.0F : 0.0F,
                                   .d = tile.width,
                                   .e = tile.layout.columns,
                                   .f = tile.layout.rows,
                                   .g = tile.layout.patch | (tile.minusPatch << 16)});
        if (!recorded) {
            return std::unexpected(recorded.error());
        }
        inBatch.push_back(*shown);
        inBatch.push_back(*minus);
    }
    for (const Shape& shape : shapes) {
        // The pixels a shape may touch: what it covers and one pixel around, for its soft edge,
        // and no further than the scene. A shape that is all outside draws nothing.
        const bool box = shape.kind == Shape::Kind::Box;
        const float reach = (box ? 0.0F : shape.radius) + 1.0F;
        const auto inside = [](float value, std::uint32_t most) {
            return static_cast<std::uint32_t>(std::clamp(value, 0.0F, static_cast<float>(most)));
        };
        const std::uint32_t left = inside(std::floor(std::min(shape.x0, shape.x1) - reach), width);
        const std::uint32_t top = inside(std::floor(std::min(shape.y0, shape.y1) - reach), height);
        const std::uint32_t right = inside(std::ceil(std::max(shape.x0, shape.x1) + reach), width);
        const std::uint32_t bottom = inside(std::ceil(std::max(shape.y0, shape.y1) + reach), height);
        if (right <= left || bottom <= top || (shape.colour >> 24) == 0) {
            continue;
        }
        const auto recorded = run(ShapeKernel, {pixels->get()},
                                  {.count = (right - left) * (bottom - top),
                                   .a = width,
                                   .b = left,
                                   .c = top,
                                   .d = right - left,
                                   .e = box ? 0U : 1U,
                                   .f = shape.colour,
                                   .p0 = shape.x0,
                                   .p1 = shape.y0,
                                   .p2 = shape.x1,
                                   .p3 = shape.y1,
                                   .p4 = shape.radius,
                                   .p5 = box ? shape.outline : 0.0F});
        if (!recorded) {
            return std::unexpected(recorded.error());
        }
    }
    return pixels;
}

/// An image of that size and modifier that is not out: one that came back, or a new one.
Result<Target*> VulkanBackend::Device::targetFor(std::uint32_t width, std::uint32_t height, std::uint64_t modifier) {
    for (Target& target : targets) {
        if (!target.out && target.width == width && target.height == height && target.modifier == modifier) {
            return &target;
        }
    }
    // An image of another size that came back makes room for one of this size.
    const auto spare = std::ranges::find_if(targets, [](const Target& target) { return !target.out; });
    if (spare != targets.end()) {
        ::close(spare->descriptor);
        api.DestroyImage(device, spare->image, nullptr);
        api.FreeMemory(device, spare->backing, nullptr);
        publish({.kind = EventKind::Released, .domain = domain.value, .bytes = spare->reserved});
        targets.erase(spare);
    }
    if (targets.size() >= maxExportedImages) {
        return fail(ErrorCode::NotReady, std::format("{} images are out and none was released", targets.size()));
    }
    Target target{.width = width, .height = height, .modifier = modifier};
    VkImageDrmFormatModifierListCreateInfoEXT modifierList{};
    modifierList.sType = VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_LIST_CREATE_INFO_EXT;
    modifierList.drmFormatModifierCount = 1;
    modifierList.pDrmFormatModifiers = &modifier;
    VkExternalMemoryImageCreateInfo external{};
    external.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO;
    external.pNext = &modifierList;
    external.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    VkImageCreateInfo imageInfo{};
    imageInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    imageInfo.pNext = &external;
    imageInfo.imageType = VK_IMAGE_TYPE_2D;
    imageInfo.format = VK_FORMAT_B8G8R8A8_UNORM;
    imageInfo.extent = {.width = width, .height = height, .depth = 1};
    imageInfo.mipLevels = 1;
    imageInfo.arrayLayers = 1;
    imageInfo.samples = VK_SAMPLE_COUNT_1_BIT;
    imageInfo.tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT;
    imageInfo.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    imageInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    const auto abandon = [&](std::string_view why) -> Result<Target*> {
        if (target.descriptor >= 0) {
            ::close(target.descriptor);
        }
        if (target.image != VK_NULL_HANDLE) {
            api.DestroyImage(device, target.image, nullptr);
        }
        if (target.backing != VK_NULL_HANDLE) {
            api.FreeMemory(device, target.backing, nullptr);
        }
        return fail(ErrorCode::Io, std::string{why});
    };
    if (api.CreateImage(device, &imageInfo, nullptr, &target.image) != VK_SUCCESS) {
        target.image = VK_NULL_HANDLE;
        return abandon("the adapter refused an image that can be handed over");
    }
    VkMemoryRequirements needed{};
    api.GetImageMemoryRequirements(device, target.image, &needed);
    const auto type = memoryType(memory, needed.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
                          .or_else([&] { return memoryType(memory, needed.memoryTypeBits, 0); });
    VkMemoryDedicatedAllocateInfo dedicated{};
    dedicated.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO;
    dedicated.image = target.image;
    VkExportMemoryAllocateInfo exported{};
    exported.sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO;
    exported.pNext = &dedicated;
    exported.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    VkMemoryAllocateInfo allocation{};
    allocation.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    allocation.pNext = &exported;
    allocation.allocationSize = needed.size;
    allocation.memoryTypeIndex = type.value_or(0);
    if (!type || api.AllocateMemory(device, &allocation, nullptr, &target.backing) != VK_SUCCESS) {
        target.backing = VK_NULL_HANDLE;
        return abandon("the adapter refused the memory of an image that can be handed over");
    }
    VkMemoryGetFdInfoKHR descriptorInfo{};
    descriptorInfo.sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR;
    descriptorInfo.memory = target.backing;
    descriptorInfo.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    if (api.BindImageMemory(device, target.image, target.backing, 0) != VK_SUCCESS ||
        getMemoryFd(device, &descriptorInfo, &target.descriptor) != VK_SUCCESS || target.descriptor < 0) {
        target.descriptor = -1;
        return abandon("the image could not be exported as a DMA-BUF");
    }
    const VkImageSubresource plane{.aspectMask = VK_IMAGE_ASPECT_MEMORY_PLANE_0_BIT_EXT, .mipLevel = 0, .arrayLayer = 0};
    VkSubresourceLayout layoutOfPlane{};
    api.GetImageSubresourceLayout(device, target.image, &plane, &layoutOfPlane);
    target.offset = static_cast<std::uint32_t>(layoutOfPlane.offset);
    target.rowBytes = static_cast<std::uint32_t>(layoutOfPlane.rowPitch);
    target.reserved = needed.size;
    publish({.kind = EventKind::Reserved, .domain = domain.value, .bytes = needed.size});
    targets.push_back(target);
    return &targets.back();
}

Result<std::vector<VulkanBackend::ImageFormat>> VulkanBackend::exportFormats() const {
    const std::lock_guard lock{device_->mutex};
    if (!device_->exportRefusal.empty()) {
        return fail(ErrorCode::Unsupported, device_->exportRefusal);
    }
    std::vector<ImageFormat> formats;
    for (const std::uint64_t modifier : device_->exportableModifiers()) {
        formats.push_back({.fourcc = fourccArgb8888, .modifier = modifier});
        formats.push_back({.fourcc = fourccXrgb8888, .modifier = modifier});
    }
    if (formats.empty()) {
        return fail(ErrorCode::Unsupported, std::format("{} exports no image of four bytes a pixel", device_->description));
    }
    return formats;
}

namespace {

/// A scene of one tile: the matrix, row by row, over the whole image.
VulkanBackend::Tile wholeImage(const Tensor& matrix, std::uint32_t width, std::uint32_t height) {
    const bool isMatrix = matrix.rank() == 2;
    return {.shown = &matrix,
            .layout = {.columns = isMatrix ? static_cast<std::uint32_t>(std::min<std::size_t>(matrix.shape()[1], 0xFFFFFFFFU)) : 0,
                       .rows = isMatrix ? static_cast<std::uint32_t>(std::min<std::size_t>(matrix.shape()[0], 0xFFFFFFFFU)) : 0},
            .width = width,
            .height = height};
}

} // namespace

Result<VulkanBackend::ExportedImage> VulkanBackend::exportImage(const Tensor& matrix, std::uint32_t width, std::uint32_t height,
                                                                ImageFormat format) const {
    if (matrix.rank() != 2) {
        return fail(ErrorCode::ShapeMismatch, "only a matrix can be shown as an image");
    }
    const std::array<Tile, 1> tiles{wholeImage(matrix, width, height)};
    return exportScene(tiles, width, height, format);
}

Result<std::vector<std::uint8_t>> VulkanBackend::drawToHost(const Tensor& matrix, std::uint32_t width, std::uint32_t height) const {
    if (matrix.rank() != 2) {
        return fail(ErrorCode::ShapeMismatch, "only a matrix can be shown as an image");
    }
    const std::array<Tile, 1> tiles{wholeImage(matrix, width, height)};
    return drawSceneToHost(tiles, width, height);
}

Result<VulkanBackend::ExportedImage> VulkanBackend::exportScene(std::span<const Tile> tiles, std::uint32_t width, std::uint32_t height,
                                                                ImageFormat format, std::uint32_t background) const {
    return exportDrawing({.tiles = tiles, .shapes = {}, .background = background}, width, height, format);
}

Result<std::vector<std::uint8_t>> VulkanBackend::drawSceneToHost(std::span<const Tile> tiles, std::uint32_t width, std::uint32_t height,
                                                                 std::uint32_t background) const {
    return drawDrawingToHost({.tiles = tiles, .shapes = {}, .background = background}, width, height);
}

Result<VulkanBackend::ExportedImage> VulkanBackend::exportDrawing(const Drawing& drawing, std::uint32_t width, std::uint32_t height,
                                                                  ImageFormat format) const {
    const std::span<const Tile> tiles = drawing.tiles;
    const std::uint32_t background = drawing.background;
    Device& d = *device_;
    const std::lock_guard lock{d.mutex};
    if (!d.exportRefusal.empty()) {
        return fail(ErrorCode::Unsupported, d.exportRefusal);
    }
    if ((format.fourcc != fourccArgb8888 && format.fourcc != fourccXrgb8888) ||
        !std::ranges::contains(d.exportableModifiers(), format.modifier)) {
        return fail(ErrorCode::Unsupported, std::format("{} does not export images of modifier {:#x}", d.description, format.modifier));
    }
    if (auto checked = d.checkScene(tiles, drawing.shapes, width, height); !checked) {
        return std::unexpected(checked.error());
    }
    // The image first: when none is free nothing was asked of the adapter.
    const auto target = d.targetFor(width, height, format.modifier);
    if (!target) {
        return std::unexpected(target.error());
    }
    Target& image = **target;
    const Device::PartAside aside{d};
    const auto pixels = d.draw(tiles, drawing.shapes, width, height, background);
    if (!pixels) {
        return std::unexpected(pixels.error());
    }
    if (auto started = d.begin(); !started) {
        return std::unexpected(started.error());
    }
    // What the image held is not kept: it is written whole. Once written it goes to whoever
    // imports it, which is not a queue of this device.
    VkImageMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = image.image;
    barrier.subresourceRange = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .baseMipLevel = 0, .levelCount = 1, .baseArrayLayer = 0, .layerCount = 1};
    d.api.CmdPipelineBarrier(d.commands, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &barrier);
    VkBufferImageCopy region{};
    region.imageSubresource = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .mipLevel = 0, .baseArrayLayer = 0, .layerCount = 1};
    region.imageExtent = {.width = width, .height = height, .depth = 1};
    d.api.CmdCopyBufferToImage(d.commands, (*pixels)->buffer, image.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = 0;
    barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    barrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    barrier.srcQueueFamilyIndex = d.foreignQueue ? d.queueFamily : VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = d.foreignQueue ? VK_QUEUE_FAMILY_FOREIGN_EXT : VK_QUEUE_FAMILY_IGNORED;
    d.api.CmdPipelineBarrier(d.commands, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 0, nullptr,
                             1, &barrier);
    if (auto handed = d.handOver(); !handed) {
        return std::unexpected(handed.error());
    }
    image.out = true;
    image.ticket = d.nextTicket++;
    ++d.activity.imagesExported;
    d.publish({.kind = EventKind::HandedOver, .domain = d.domain.value, .count = 1});
    return ExportedImage{.width = width,
                         .height = height,
                         .format = format,
                         .descriptor = image.descriptor,
                         .offset = image.offset,
                         .rowBytes = image.rowBytes,
                         .ticket = image.ticket};
}

void VulkanBackend::releaseImage(std::uint64_t ticket) const {
    const std::lock_guard lock{device_->mutex};
    for (Target& target : device_->targets) {
        if (target.out && target.ticket == ticket) {
            target.out = false;
        }
    }
}

Result<std::vector<std::uint8_t>> VulkanBackend::drawDrawingToHost(const Drawing& drawing, std::uint32_t width, std::uint32_t height) const {
    Device& d = *device_;
    const std::lock_guard lock{d.mutex};
    if (auto checked = d.checkScene(drawing.tiles, drawing.shapes, width, height); !checked) {
        return std::unexpected(checked.error());
    }
    const Device::PartAside aside{d};
    const auto pixels = d.draw(drawing.tiles, drawing.shapes, width, height, drawing.background);
    if (!pixels) {
        return std::unexpected(pixels.error());
    }
    auto readback = d.allocate((*pixels)->bytes, Memory::Readback);
    if (!readback) {
        return std::unexpected(readback.error());
    }
    const VkBufferCopy region{.srcOffset = 0, .dstOffset = 0, .size = (*pixels)->bytes};
    d.api.CmdCopyBuffer(d.commands, (*pixels)->buffer, (*readback)->buffer, 1, &region);
    if (auto handed = d.handOver(); !handed) {
        return std::unexpected(handed.error());
    }
    if (!(*readback)->coherent) {
        VkMappedMemoryRange range{};
        range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        range.memory = (*readback)->backing;
        range.size = VK_WHOLE_SIZE;
        if (d.api.InvalidateMappedMemoryRanges(d.device, 1, &range) != VK_SUCCESS) {
            return fail(ErrorCode::Io, "what the adapter drew could not be read back");
        }
    }
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>((*pixels)->bytes));
    std::memcpy(bytes.data(), (*readback)->mapped, bytes.size());
    d.activity.bytesFetched += bytes.size();
    d.publish({.kind = EventKind::Fetched, .domain = d.domain.value, .bytes = bytes.size()});
    return bytes;
}

} // namespace worldbolt::compute
