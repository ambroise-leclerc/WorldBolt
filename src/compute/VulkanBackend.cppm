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
    // Sums of two tensors, concatenations, repetitions and clamps are expected to be the
    // reference's, except that Vulkan lets a driver give 0 for a value too small to be a normal
    // 32-bit float.

    /// What the backend has asked of the adapter since it was created.
    struct Activity {
        std::uint64_t submissions{0};  ///< Batches of commands handed to the adapter.
        std::uint64_t dispatches{0};   ///< Kernels run.
        std::uint64_t bytesPlaced{0};  ///< Bytes moved from host memory to the adapter.
        std::uint64_t bytesFetched{0}; ///< Bytes moved from the adapter to host memory.
    };

    /// Opens the adapter at `adapterIndex` in the order of enumerateVulkanAdapters, which holds
    /// for this run of the program only. `domain` is the memory domain the inventory gives the
    /// accelerator this adapter is a view of.
    ///
    /// Fails with Unsupported, and the reason, when this build cannot compute with Vulkan, when
    /// no loader can be opened, or when the adapter has no queue that computes or no memory this
    /// backend can use; and with InvalidArgument when there is no such adapter.
    [[nodiscard]] static Result<std::shared_ptr<const VulkanBackend>> create(std::size_t adapterIndex, DomainId domain);

    ~VulkanBackend() override;

    [[nodiscard]] std::string_view name() const noexcept override { return "Vulkan"; }
    [[nodiscard]] ElementType precision() const noexcept override { return ElementType::Float32; }
    [[nodiscard]] DomainId domain() const noexcept override;
    /// "AMD Radeon ... (radv Mesa 26.2.4)": the adapter and the driver that computes.
    [[nodiscard]] std::string device() const override;

    /// Copies the values to the adapter. The copy is made with the next batch of commands.
    [[nodiscard]] Result<Tensor> place(Tensor tensor) const override;
    /// Hands the adapter every operation asked so far, waits for it, and copies the values back.
    [[nodiscard]] Result<Tensor> fetch(Tensor tensor) const override;

    [[nodiscard]] Result<Tensor> linear(const Tensor& input, const Tensor& weight, const Tensor& bias) const override;
    [[nodiscard]] Result<Tensor> gelu(const Tensor& input) const override;
    [[nodiscard]] Result<Tensor> add(const Tensor& first, const Tensor& second) const override;
    [[nodiscard]] Result<Tensor> concatenateColumns(std::span<const Tensor* const> parts) const override;
    [[nodiscard]] Result<Tensor> meanOfRows(const Tensor& input) const override;
    [[nodiscard]] Result<Tensor> repeatRow(const Tensor& row, std::size_t rows) const override;
    [[nodiscard]] Result<Tensor> clamp(const Tensor& input, float low, float high) const override;

    [[nodiscard]] Activity activity() const;
    /// The largest tensor, in bytes, the adapter lets this backend hold in one buffer.
    [[nodiscard]] std::uint64_t largestTensorBytes() const noexcept;

    /// The adapter as this backend uses it. Defined with the functions that call Vulkan.
    class Device;

private:
    explicit VulkanBackend(std::shared_ptr<Device> device);

    std::shared_ptr<Device> device_;
};

} // namespace worldbolt::compute
