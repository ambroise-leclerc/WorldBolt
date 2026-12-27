// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.compute.vulkan.backend
// Role: a backend that computes on an adapter a Vulkan driver shows (ADR-006): the one backend for
//       graphics processors. Its tensors are buffers the adapter holds; the weights of a model are
//       placed there once, and the operations of a step are handed to the adapter together, when
//       a result is fetched. It is not the definition of anything: its results are compared with
//       the reference backend's within stated tolerances. The functions that call Vulkan are in
//       VulkanBackendDriver.cpp when the build has the Vulkan headers and a shader compiler, in
//       VulkanBackendAbsent.cpp otherwise.

export module worldbolt.compute.vulkan.backend;

import std;
import worldbolt.core;
import worldbolt.events;
import worldbolt.compute.inventory;
import worldbolt.compute.tensor;
import worldbolt.compute.backend;

export namespace worldbolt::compute {

class VulkanBackend final : public Backend {
public:
    /// The tolerance of the linear layer against the reference backend: an output may differ from
    /// the reference's by this fraction of the sum of the magnitudes of the terms it adds up
    /// (each product of an input and a weight, and the bias).
    static constexpr double linearTolerance = 2e-6;
    /// The tolerance of the mean of rows: an output may differ from the reference's by this
    /// fraction of the mean of the magnitudes of the values of its column.
    static constexpr double meanTolerance = 2e-6;
    /// The tolerance of the Gaussian error linear unit, whose error function is approximated on
    /// the adapter: an output may differ from the reference's by this much times the larger of 1
    /// and the magnitude of its operand.
    static constexpr double geluTolerance = 2e-6;
    /// The tolerance of the normalisation of rows: an output may differ from the reference's by
    /// this much times the larger of 1 and the magnitude of the reference's output. It holds for
    /// rows whose deviation, with what is added to their variance, is a thousandth of their
    /// largest magnitude at least: a row nearly without variance is divided by nearly nothing.
    /// A row whose sum or whose squares are more than a 32-bit float holds, and a row whose squares
    /// are less than it holds, are normalised all the same, from their elements divided by the
    /// largest magnitude among them.
    static constexpr double normaliseTolerance = 5e-6;
    /// The tolerance of attention: an output may differ from the reference's by this fraction of
    /// the largest magnitude among the values of its column that it weighs. It holds for products
    /// of magnitude up to 30 before their softmax: the exponential of the adapter is a 32-bit
    /// float's. Products of numbers too large for a 32-bit float to multiply are computed from
    /// rows divided by their largest magnitude, so that two of opposite signs cancel as they
    /// should. A product that is itself too large for a 32-bit float is taken as larger than any
    /// that is not; several such in a row share the weight, where the reference, which computes
    /// in 64-bit floats, gives it to the largest: no tolerance holds there, and no result is not
    /// a number.
    static constexpr double attentionTolerance = 2e-6;
    /// The tolerance of turned pairs: a fraction of the magnitudes of the two products of an element.
    static constexpr double turnTolerance = 4e-7;
    /// The multiplications of the first kernel of an attention (heads times queries times keys
    /// times the columns of a head) from which it is handed to the adapter at once.
    static constexpr std::uint64_t largeAttention = 1ULL << 26;
    /// The multiplications, about, of the longest part a yielding backend hands over: chosen on a measure, in a window that
    /// draws on the same card (software design, "A card that is shared").
    static constexpr std::uint64_t workBeforeYielding = 1ULL << 26;

    // In 16-bit floats, against the half-precision backend, which rounds what each operation gives
    // and sums as the reference does. Below `halfFloor`, the smallest normal half, a product or a
    // result may be taken for 0: it is added to each tolerance, once for each term of a sum.
    static constexpr double halfFloor = 6.2e-5;
    /// The linear layer: this fraction of the sum of the magnitudes of its terms, however many. A
    /// run of 64 products is sixteen sums and a product in 16-bit floats, each off by 2 to the
    /// power of -10 at most whichever way the adapter rounds; the runs are added in 32-bit floats.
    static constexpr double halfLinearTolerance = 0.02;
    /// What is computed in 32-bit floats and rounded once: the mean, the sum of two tensors, the
    /// activation and the normalisation, as a fraction of the larger of 1 and the magnitude.
    static constexpr double halfRoundingTolerance = 1.1e-3;
    /// Attention, as a fraction of the largest magnitude among the values it weighs, for rows whose
    /// products add up to magnitudes of 10 at most once divided by the root of their columns.
    static constexpr double halfAttentionTolerance = 0.02;
    // Sums of two tensors, concatenations, repetitions and clamps are expected to be the
    // reference's, except that Vulkan lets a driver give 0 for a value too small to be a normal
    // 32-bit float.

    /// What the backend has asked of the adapter since it was created.
    struct Activity {
        std::uint64_t submissions{0};  ///< Batches of commands handed to the adapter.
        std::uint64_t dispatches{0};   ///< Kernels run.
        std::uint64_t bytesPlaced{0};  ///< Bytes moved from host memory to the adapter.
        std::uint64_t bytesFetched{0}; ///< Bytes moved from the adapter to host memory.
        std::uint64_t imagesExported{0}; ///< Images drawn on the adapter and handed over without a copy.
    };

    // -----------------------------------------------------------------------------------------
    // Showing a tensor (ADR-017). A trial: what a window needs to show a matrix that is on the
    // adapter without bringing it back to host memory.
    // -----------------------------------------------------------------------------------------

    /// A format of image the adapter can hand to another program: a DRM fourcc and its modifier.
    struct ImageFormat {
        std::uint32_t fourcc{0};
        std::uint64_t modifier{0};
        bool operator==(const ImageFormat&) const = default;
    };

    /// An image drawn on the adapter, as another program can import it: a DMA-BUF. The descriptor
    /// stays this backend's; the image is not drawn again until `releaseImage(ticket)`.
    struct ExportedImage {
        std::uint32_t width{0};
        std::uint32_t height{0};
        ImageFormat format{};
        int descriptor{-1};
        std::uint32_t offset{0};
        std::uint32_t rowBytes{0};
        std::uint64_t ticket{0};
    };

    /// The DRM fourcc of four bytes a pixel in the order blue, green, red, alpha.
    static constexpr std::uint32_t fourccArgb8888 = 0x34325241;
    /// The same with the fourth byte ignored.
    static constexpr std::uint32_t fourccXrgb8888 = 0x34325258;
    /// The most images that can be handed over and not yet released.
    static constexpr std::size_t maxExportedImages = 8;

    /// The formats in which this adapter can hand over an image it drew. Fails with Unsupported,
    /// and the reason, when its driver cannot export images at all.
    [[nodiscard]] Result<std::vector<ImageFormat>> exportFormats() const;

    /// Draws a matrix of intensities in [0, 1] that this backend holds as a grey image of
    /// `width` x `height`, on the adapter, and hands it over. The matrix keeps its proportions,
    /// its elements drawn square, as large as the image lets it be and in the middle of it; what
    /// it does not cover is black. Every operation asked so far is
    /// done first, and the image is complete when this returns. Fails with Unsupported when the
    /// format is not one of `exportFormats()`, and with NotReady when `maxExportedImages` images
    /// are out and none was released.
    [[nodiscard]] Result<ExportedImage> exportImage(const Tensor& matrix, std::uint32_t width, std::uint32_t height,
                                                    ImageFormat format) const;

    /// How a tensor holds an image of `columns` by `rows` pixels: row by row (`patch` 0 or 1), or
    /// one row of the tensor for each square of `patch` by `patch` pixels, the squares in the
    /// order of the rows of the image, which is how a model that works on patches holds a frame.
    struct ImageLayout {
        std::uint32_t columns{0};
        std::uint32_t rows{0};
        std::uint32_t patch{0};
    };

    /// A rectangle of a scene and the image drawn in it. The image keeps its proportions, as
    /// large as the rectangle lets it be and in the middle of it. With `minus`, an image of the
    /// same size held with its own `minusPatch`, what is drawn is the distance between the two,
    /// pixel by pixel. Either way the value is multiplied by `gain` before it becomes a grey.
    struct Tile {
        const Tensor* shown{nullptr};
        ImageLayout layout{};
        const Tensor* minus{nullptr};
        std::uint32_t minusPatch{0};
        float gain{1.0F};
        std::uint32_t x{0};
        std::uint32_t y{0};
        std::uint32_t width{0};
        std::uint32_t height{0};
    };

    /// Opaque black: blue, green, red, alpha in the four bytes of a little-endian word.
    static constexpr std::uint32_t black = 0xFF000000U;

    /// Draws a scene of `width` x `height` on the adapter, from tensors this backend holds, and
    /// hands it over: `background` everywhere, then each tile in its rectangle, in their order.
    /// No byte comes back to host memory. The refusals are those of `exportImage`, and a tile
    /// outside the scene, without a tensor, or whose tensor does not hold the image it says.
    [[nodiscard]] Result<ExportedImage> exportScene(std::span<const Tile> tiles, std::uint32_t width, std::uint32_t height,
                                                    ImageFormat format, std::uint32_t background = black) const;

    /// The same scene as pixels in host memory, four bytes each, row by row.
    [[nodiscard]] Result<std::vector<std::uint8_t>> drawSceneToHost(std::span<const Tile> tiles, std::uint32_t width, std::uint32_t height,
                                                                    std::uint32_t background = black) const;

    /// A shape drawn over the images of a scene: a box, filled or as its outline, or a line.
    /// Positions are in pixels of the scene and need not be whole: an edge is softened over one
    /// pixel. `colour` is blue, green, red in its three low bytes and the opacity in the high
    /// one: a translucent shape lets what is under it show.
    struct Shape {
        enum class Kind : std::uint8_t { Box, Line };
        Kind kind{Kind::Box};
        float x0{0.0F}; ///< A box: its left. A line: where it starts.
        float y0{0.0F}; ///< A box: its top.
        float x1{0.0F}; ///< A box: its right. A line: where it ends.
        float y1{0.0F}; ///< A box: its bottom.
        float radius{0.0F};  ///< A box: the radius of its corners. A line: half its width.
        float outline{0.0F}; ///< A box: the thickness of its outline, inwards from its edge. 0: it is filled.
        std::uint32_t colour{0xFFFFFFFFU};
    };

    /// What a scene is made of: its ground, its images, then its shapes over them, each in its order.
    struct Drawing {
        std::span<const Tile> tiles{};
        std::span<const Shape> shapes{};
        std::uint32_t background{black};
    };

    /// Draws a scene with its shapes on the adapter and hands it over. The refusals are those of
    /// `exportScene`, and a shape whose position or size is not a number or is negative. A shape,
    /// or the part of it, that is outside the scene is not drawn.
    [[nodiscard]] Result<ExportedImage> exportDrawing(const Drawing& drawing, std::uint32_t width, std::uint32_t height, ImageFormat format) const;

    /// The same scene as pixels in host memory, four bytes each, row by row.
    [[nodiscard]] Result<std::vector<std::uint8_t>> drawDrawingToHost(const Drawing& drawing, std::uint32_t width, std::uint32_t height) const;

    /// Says that whoever imported an image no longer reads it: it may be drawn again.
    void releaseImage(std::uint64_t ticket) const;

    /// The same image as pixels in host memory, four bytes each (blue, green, red, alpha), row by
    /// row: what is shown when the adapter's images cannot be imported. It costs a transfer.
    [[nodiscard]] Result<std::vector<std::uint8_t>> drawToHost(const Tensor& matrix, std::uint32_t width, std::uint32_t height) const;

    /// Opens the adapter at `adapterIndex` in the order of enumerateVulkanAdapters, which holds
    /// for this run of the program only. `domain` is the memory domain the inventory gives the
    /// accelerator this adapter is a view of.
    ///
    /// Fails with Unsupported, and the reason, when this build cannot compute with Vulkan, when
    /// no loader can be opened, or when the adapter has no queue that computes or no memory this
    /// backend can use; and with InvalidArgument when there is no such adapter.
    ///
    /// With `Float16` its tensors are held in 16-bit floats on the adapter: rounded to the nearest
    /// when they are placed, before they cross, and given back as the 32-bit floats of the same
    /// values. Fails with Unsupported when the adapter does not say that it computes in them.
    ///
    /// With `Pace::Yielding` what it computes is handed to the adapter in short parts, and a kernel that is long is cut: a
    /// card runs what it is given to its end, so that a window drawn on it, or another model, waits for a whole kernel
    /// otherwise. The parts compute the same elements the same way: the results are the same to the last bit.
    enum class Pace : std::uint8_t { Whole, Yielding };
    [[nodiscard]] static Result<std::shared_ptr<const VulkanBackend>> create(std::size_t adapterIndex, DomainId domain,
                                                                             std::shared_ptr<EventStream> events = nullptr,
                                                                             ElementType precision = ElementType::Float32, Pace pace = Pace::Whole);

    /// Whether it computes in short parts, and leaves the adapter to others between them.
    [[nodiscard]] bool yields() const noexcept;

    /// For scenarios, which cannot reset a card: the next batch is handed over empty, so that its driver says it is done and
    /// nothing of it was. Everything asked in it must then be refused, there and wherever it is used.
    void forgetNextBatch() const;

    ~VulkanBackend() override;

    [[nodiscard]] std::string_view name() const noexcept override { return "Vulkan"; }
    /// What its tensors are held in, and what the products of a sum are made in.
    [[nodiscard]] ElementType precision() const noexcept override;
    [[nodiscard]] DomainId domain() const noexcept override;
    /// "AMD Radeon ... (radv Mesa 26.2.4)": the adapter and the driver that computes.
    [[nodiscard]] std::string device() const override;
    /// Its kernels are recorded, handed over together and waited for once.
    [[nodiscard]] bool computesAtOnce() const noexcept override { return false; }
    /// With a stream to say it in, and a queue that keeps time, which the driver says it does or not.
    [[nodiscard]] bool timesParts() const noexcept override;
    /// The adapter writes the time at which everything asked before the part is done, and the time
    /// at which the part is. A part cut by the end of a batch is said once, its pieces added.
    void startPart(std::string_view name) const override;
    void endPart() const override;
    void dropPart() const override;

    /// Copies the values to the adapter. The copy is made with the next batch of commands.
    [[nodiscard]] Result<Tensor> place(Tensor tensor) const override;
    /// Hands the adapter every operation asked so far, waits for it, and copies the values back.
    [[nodiscard]] Result<Tensor> fetch(Tensor tensor) const override;
    [[nodiscard]] Result<Tensor> fetchTimed(Tensor tensor, FetchTook& took) const override;

    [[nodiscard]] Result<Tensor> linear(const Tensor& input, const Tensor& weight, const Tensor& bias) const override;
    [[nodiscard]] Result<Tensor> gelu(const Tensor& input) const override;
    [[nodiscard]] Result<Tensor> add(const Tensor& first, const Tensor& second) const override;
    [[nodiscard]] Result<Tensor> concatenateColumns(std::span<const Tensor* const> parts) const override;
    [[nodiscard]] Result<Tensor> meanOfRows(const Tensor& input) const override;
    [[nodiscard]] Result<Tensor> repeatRow(const Tensor& row, std::size_t rows) const override;
    [[nodiscard]] Result<Tensor> clamp(const Tensor& input, float low, float high) const override;
    /// One kernel, an invocation for each row.
    [[nodiscard]] Result<Tensor> normaliseRows(const Tensor& input, const Tensor& weight, const Tensor& bias, float epsilon) const override;
    /// One kernel, an invocation for each element.
    [[nodiscard]] Result<Tensor> turnPairs(const Tensor& input, const Tensor& cosines, const Tensor& sines) const override;
    /// Three kernels, each on what the one before left on the adapter: the products of each head,
    /// their softmax row by row, and the values added with those weights. An attention of
    /// `largeAttention` multiplications or more is handed to the adapter at once, with what was
    /// asked before it, and waited for: the blocks of a model are then not one batch.
    [[nodiscard]] Result<Tensor> attention(const Tensor& queries, const Tensor& keys, const Tensor& values, std::size_t heads) const override;
    /// The same, with a kernel more between the first and the second, which adds the bias to the products where they are.
    [[nodiscard]] Result<Tensor> biasedAttention(const Tensor& queries, const Tensor& keys, const Tensor& values, const Tensor& bias) const override;

    [[nodiscard]] Activity activity() const;
    /// The largest tensor, in bytes, the adapter lets this backend hold in one buffer.
    [[nodiscard]] std::uint64_t largestTensorBytes() const noexcept;

    /// The adapter as this backend uses it. Defined with the functions that call Vulkan.
    class Device;

private:
    explicit VulkanBackend(std::shared_ptr<Device> device);
    [[nodiscard]] Result<Tensor> attended(const Tensor& queries, const Tensor& keys, const Tensor& values, std::size_t heads, const Tensor* bias) const;

    std::shared_ptr<Device> device_;
};

} // namespace worldbolt::compute
