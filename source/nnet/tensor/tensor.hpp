#pragma once

#include "utils/concepts.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <Eigen/Core>
#include <initializer_list>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace nnet {

using Shape = std::vector<std::size_t>;
using Strides = std::vector<std::ptrdiff_t>;

/**
 * Axis slice specification matching Python/NumPy semantics: [start:stop:step].
 * Negative start/stop indices count from the end of the axis; negative step reverses traversal.
 */
struct Slice {
    std::optional<std::ptrdiff_t> start{};
    std::optional<std::ptrdiff_t> stop{};
    std::ptrdiff_t step{1};
};

/**
 * Non-narrowing dimension specifier for view/reshape initializer lists, accepting both
 * unsigned sizes (std::size_t) and signed values (including -1 for inferred dimensions).
 */
struct ReshapeDim {
    std::ptrdiff_t value{0};

    template <std::signed_integral I>
        requires(!std::same_as<I, bool>)
    constexpr ReshapeDim(I v) noexcept : value(static_cast<std::ptrdiff_t>(v)) {}

    template <std::unsigned_integral U>
        requires(!std::same_as<U, bool>)
    constexpr ReshapeDim(U v) : value(checkedUnsignedToDim(v)) {}

  private:
    template <std::unsigned_integral U> [[nodiscard]] static constexpr std::ptrdiff_t checkedUnsignedToDim(U v) {
        if (v > static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max())) {
            throw std::overflow_error("Reshape dimension exceeds maximum signed index");
        }
        return static_cast<std::ptrdiff_t>(v);
    }
};

namespace tensor::details {

[[nodiscard]] inline std::size_t checkedProduct(std::span<std::size_t const> dims) {
    constexpr auto maxSigned = static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());
    bool hasZero = false;
    std::size_t total = 1;
    for (std::size_t d : dims) {
        if (d > maxSigned) {
            throw std::overflow_error("Tensor dimension exceeds maximum signed index");
        }
        if (d == 0) {
            hasZero = true;
        } else if (!hasZero) {
            if (total > maxSigned / d) {
                throw std::overflow_error("Tensor element count overflow");
            }
            total *= d;
        }
    }
    return hasZero ? 0U : total;
}

[[nodiscard]] inline Strides computeRowMajorStrides(std::span<std::size_t const> shape) {
    constexpr auto maxSigned = static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());
    Strides strides(shape.size(), 1);
    std::size_t stride = 1;
    for (std::size_t k = shape.size(); k > 0; --k) {
        const std::size_t idx = k - 1;
        strides[idx] = static_cast<std::ptrdiff_t>(stride);
        const std::size_t dim = shape[idx];
        if (dim > maxSigned) {
            throw std::overflow_error("Tensor dimension exceeds maximum signed index");
        }
        const std::size_t factor = (dim == 0) ? 1U : dim;
        if (stride > maxSigned / factor) {
            throw std::overflow_error("Tensor stride overflow");
        }
        stride *= factor;
    }
    return strides;
}

[[nodiscard]] inline std::size_t normalizeAxis(std::ptrdiff_t axis, std::size_t rank) {
    if (rank == 0) {
        throw std::out_of_range("Axis indexing is invalid on a 0-D scalar tensor");
    }
    const auto sRank = static_cast<std::ptrdiff_t>(rank);
    const std::ptrdiff_t resolved = (axis < 0) ? (axis + sRank) : axis;
    if (resolved < 0 || resolved >= sRank) {
        throw std::out_of_range("Axis " + std::to_string(axis) + " out of range for rank " + std::to_string(rank));
    }
    return static_cast<std::size_t>(resolved);
}

[[nodiscard]] inline std::size_t normalizeInsertAxis(std::ptrdiff_t axis, std::size_t rank) {
    const auto sRankPlusOne = static_cast<std::ptrdiff_t>(rank + 1);
    const std::ptrdiff_t resolved = (axis < 0) ? (axis + sRankPlusOne) : axis;
    if (resolved < 0 || resolved >= sRankPlusOne) {
        throw std::out_of_range("Insert axis " + std::to_string(axis) + " out of range for rank " +
                                std::to_string(rank));
    }
    return static_cast<std::size_t>(resolved);
}

[[nodiscard]] inline Shape resolveReshapeSpec(std::span<std::ptrdiff_t const> spec, std::size_t currentNumel) {
    Shape resolved;
    resolved.reserve(spec.size());
    std::optional<std::size_t> inferIdx;
    std::size_t knownProduct = 1;
    bool hasZero = false;
    constexpr auto maxSigned = static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());

    for (std::size_t i = 0; i < spec.size(); ++i) {
        const std::ptrdiff_t d = spec[i];
        if (d == -1) {
            if (inferIdx.has_value()) {
                throw std::invalid_argument("reshape/view allows at most one inferred (-1) dimension");
            }
            inferIdx = i;
            resolved.push_back(0);
        } else if (d < -1) {
            throw std::invalid_argument("reshape/view dimension must be >= -1");
        } else {
            const auto ud = static_cast<std::size_t>(d);
            resolved.push_back(ud);
            if (ud == 0) {
                hasZero = true;
            } else if (!hasZero) {
                if (knownProduct > maxSigned / ud) {
                    throw std::overflow_error("reshape/view target shape overflow");
                }
                knownProduct *= ud;
            }
        }
    }

    if (inferIdx.has_value()) {
        if (hasZero) {
            throw std::invalid_argument("Cannot infer -1 dimension when another reshape dimension is 0");
        }
        if (currentNumel % knownProduct != 0) {
            throw std::invalid_argument("Target shape is incompatible with tensor element count");
        }
        resolved[*inferIdx] = currentNumel / knownProduct;
    }

    if (checkedProduct(resolved) != currentNumel) {
        throw std::invalid_argument("Target shape element count does not match tensor element count");
    }
    return resolved;
}

/**
 * Computes zero-copy strides for viewing (oldShape, oldStrides) as newShape by merging
 * contiguous chunks of non-singleton dimensions (matching PyTorch's computeStride semantics).
 * Returns std::nullopt if a copy is required.
 */
[[nodiscard]] inline std::optional<Strides> tryComputeViewStrides(Shape const& oldShape, Strides const& oldStrides,
                                                                  Shape const& newShape, std::size_t numel) {
    if (numel == 0) {
        return computeRowMajorStrides(newShape);
    }
    if (newShape.empty()) {
        return Strides{};
    }

    // Collect merged contiguous chunks (chunkSize, innerStride) from right to left.
    struct Chunk {
        std::size_t size;
        std::ptrdiff_t stride;
    };
    std::vector<Chunk> chunks;
    for (std::size_t k = oldShape.size(); k > 0; --k) {
        const std::size_t i = k - 1;
        if (oldShape[i] == 1) {
            continue;
        }
        if (!chunks.empty() &&
            oldStrides[i] == chunks.back().stride * static_cast<std::ptrdiff_t>(chunks.back().size)) {
            chunks.back().size *= oldShape[i];
        } else {
            chunks.push_back(Chunk{oldShape[i], oldStrides[i]});
        }
    }

    Strides newStrides(newShape.size(), 1);
    std::size_t chunkIdx = 0;
    std::size_t chunkRem = chunks.empty() ? 1U : chunks[0].size;
    std::ptrdiff_t curStride = chunks.empty() ? 1 : chunks[0].stride;

    for (std::size_t k = newShape.size(); k > 0; --k) {
        const std::size_t i = k - 1;
        const std::size_t dim = newShape[i];
        if (dim == 1) {
            newStrides[i] = curStride;
            continue;
        }
        if (chunkIdx >= chunks.size()) {
            return std::nullopt;
        }
        if (chunkRem % dim != 0) {
            return std::nullopt;
        }
        newStrides[i] = curStride;
        chunkRem /= dim;
        curStride *= static_cast<std::ptrdiff_t>(dim);
        if (chunkRem == 1) {
            ++chunkIdx;
            if (chunkIdx < chunks.size()) {
                chunkRem = chunks[chunkIdx].size;
                curStride = chunks[chunkIdx].stride;
            }
        }
    }

    return newStrides;
}

/// Advances an N-D row-major coordinate odometer and updates a linear strided offset in O(1) amortized time.
inline bool advanceCoord(std::vector<std::size_t>& coord, Shape const& shape, Strides const& strides,
                         std::ptrdiff_t& linearOffset) noexcept {
    for (std::size_t k = shape.size(); k > 0; --k) {
        const std::size_t ax = k - 1;
        ++coord[ax];
        linearOffset += strides[ax];
        if (coord[ax] < shape[ax]) {
            return true;
        }
        linearOffset -= static_cast<std::ptrdiff_t>(shape[ax]) * strides[ax];
        coord[ax] = 0;
    }
    return false;
}

/// Advances an N-D row-major coordinate odometer and updates two strided offsets simultaneously.
inline bool advanceCoord2(std::vector<std::size_t>& coord, Shape const& shape, Strides const& stridesA,
                          std::ptrdiff_t& offsetA, Strides const& stridesB, std::ptrdiff_t& offsetB) noexcept {
    for (std::size_t k = shape.size(); k > 0; --k) {
        const std::size_t ax = k - 1;
        ++coord[ax];
        offsetA += stridesA[ax];
        offsetB += stridesB[ax];
        if (coord[ax] < shape[ax]) {
            return true;
        }
        const auto sDim = static_cast<std::ptrdiff_t>(shape[ax]);
        offsetA -= sDim * stridesA[ax];
        offsetB -= sDim * stridesB[ax];
        coord[ax] = 0;
    }
    return false;
}

} // namespace tensor::details

/**
 * Computes the NumPy-broadcasted shape of two shapes (right-aligned).
 * Dimensions match if equal or either is 1; throws std::invalid_argument otherwise.
 */
[[nodiscard]] inline Shape broadcastShapes(Shape const& a, Shape const& b) {
    const std::size_t outRank = std::max(a.size(), b.size());
    Shape out(outRank, 1);
    for (std::size_t k = 0; k < outRank; ++k) {
        const std::size_t da = (k < a.size()) ? a[a.size() - 1 - k] : 1U;
        const std::size_t db = (k < b.size()) ? b[b.size() - 1 - k] : 1U;
        if (da == db) {
            out[outRank - 1 - k] = da;
        } else if (da == 1) {
            out[outRank - 1 - k] = db;
        } else if (db == 1) {
            out[outRank - 1 - k] = da;
        } else {
            throw std::invalid_argument("Incompatible tensor shapes for broadcasting: " + std::to_string(da) + " vs " +
                                        std::to_string(db));
        }
    }
    (void)tensor::details::checkedProduct(out);
    return out;
}

/**
 * Shared contiguous flat buffer backing one or more Tensor views.
 */
template <FloatingScalar NumericType> class TensorStorage {
  public:
    TensorStorage() = default;
    explicit TensorStorage(std::size_t count, NumericType value = NumericType{0}) : mData(count, value) {}
    explicit TensorStorage(std::vector<NumericType> data) : mData(std::move(data)) {}

    [[nodiscard]] std::size_t size() const noexcept { return mData.size(); }
    [[nodiscard]] bool empty() const noexcept { return mData.empty(); }
    [[nodiscard]] NumericType* data() noexcept { return mData.data(); }
    [[nodiscard]] NumericType const* data() const noexcept { return mData.data(); }
    [[nodiscard]] NumericType& operator[](std::size_t index) noexcept { return mData[index]; }
    [[nodiscard]] NumericType const& operator[](std::size_t index) const noexcept { return mData[index]; }

  private:
    std::vector<NumericType> mData;
};

/**
 * Arbitrary-rank (0-D through N-D) row-major floating-point tensor with shared storage,
 * signed strides, offset, and zero-copy view/reshape/permute/slice/broadcast semantics.
 */
template <FloatingScalar NumericType = double> class Tensor {
  public:
    using ScalarType = NumericType;
    using StorageType = TensorStorage<NumericType>;
    using EigenMatrixType = Eigen::Matrix<NumericType, Eigen::Dynamic, Eigen::Dynamic>;
    using EigenVectorType = Eigen::Matrix<NumericType, Eigen::Dynamic, 1>;
    using EigenRowMajorMatrix = Eigen::Matrix<NumericType, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

    /// Default constructor creates an empty 1-D tensor of shape {0}.
    Tensor() : mShape{0U}, mStrides{1}, mOffset(0U), mNumel(0U), mStorage(std::make_shared<StorageType>()) {}

    /// Constructs a zero-initialized (or fill-value-initialized) contiguous tensor of `shape`.
    explicit Tensor(Shape shape, NumericType fillValue = NumericType{0})
        : mShape(std::move(shape)), mStrides(tensor::details::computeRowMajorStrides(mShape)), mOffset(0U),
          mNumel(tensor::details::checkedProduct(mShape)), mStorage(std::make_shared<StorageType>(mNumel, fillValue)) {}

    /// Constructs a view directly over an existing shared storage buffer.
    Tensor(std::shared_ptr<StorageType> storage, Shape shape, Strides strides, std::size_t offset)
        : mShape(std::move(shape)), mStrides(std::move(strides)), mOffset(offset),
          mNumel(tensor::details::checkedProduct(mShape)), mStorage(std::move(storage)) {
        if (!mStorage) {
            throw std::invalid_argument("Tensor storage pointer cannot be null");
        }
        if (mShape.size() != mStrides.size()) {
            throw std::invalid_argument("Tensor shape and strides must have equal rank");
        }
        validateBounds();
    }

    // --- Factories ---

    [[nodiscard]] static Tensor zeros(Shape shape) { return Tensor(std::move(shape), NumericType{0}); }
    [[nodiscard]] static Tensor ones(Shape shape) { return Tensor(std::move(shape), NumericType{1}); }
    [[nodiscard]] static Tensor full(Shape shape, NumericType value) { return Tensor(std::move(shape), value); }

    /// Constructs a 0-D scalar tensor (rank 0, numel 1).
    [[nodiscard]] static Tensor scalar(NumericType value) { return Tensor(Shape{}, value); }

    /// Constructs a contiguous tensor from a flat row-major vector and target shape.
    [[nodiscard]] static Tensor fromVector(std::vector<NumericType> data, Shape shape) {
        const std::size_t expected = tensor::details::checkedProduct(shape);
        if (data.size() != expected) {
            throw std::invalid_argument("Tensor::fromVector data size (" + std::to_string(data.size()) +
                                        ") does not match shape element count (" + std::to_string(expected) + ")");
        }
        auto strides = tensor::details::computeRowMajorStrides(shape);
        auto storage = std::make_shared<StorageType>(std::move(data));
        return Tensor(std::move(storage), std::move(shape), std::move(strides), 0U);
    }

    /// Constructs a 1-D tensor from an initializer list.
    [[nodiscard]] static Tensor fromList(std::initializer_list<NumericType> values) {
        return fromVector(std::vector<NumericType>(values), Shape{values.size()});
    }

    /// Constructs a 1-D tensor containing [start, start + step, ...) strictly before stop.
    [[nodiscard]] static Tensor arange(NumericType start, NumericType stop, NumericType step = NumericType{1}) {
        if (!std::isfinite(start) || !std::isfinite(stop) || !std::isfinite(step) || step == NumericType{0}) {
            throw std::invalid_argument("Tensor::arange requires finite start, stop, and non-zero step");
        }
        std::vector<NumericType> vals;
        if ((step > NumericType{0} && start < stop) || (step < NumericType{0} && start > stop)) {
            const double countD =
                std::ceil((static_cast<double>(stop) - static_cast<double>(start)) / static_cast<double>(step));
            if (!std::isfinite(countD) || countD > static_cast<double>(std::numeric_limits<std::ptrdiff_t>::max())) {
                throw std::overflow_error("Tensor::arange size overflow");
            }
            if (countD > 0.0) {
                const auto count = static_cast<std::size_t>(countD);
                vals.reserve(count);
                for (std::size_t i = 0; i < count; ++i) {
                    const NumericType v = start + static_cast<NumericType>(i) * step;
                    if ((step > NumericType{0} && v < stop) || (step < NumericType{0} && v > stop)) {
                        vals.push_back(v);
                    }
                }
            }
        }
        const std::size_t n = vals.size();
        return fromVector(std::move(vals), Shape{n});
    }

    /// Constructs a 1-D tensor of `steps` evenly spaced points over [start, end].
    [[nodiscard]] static Tensor linspace(NumericType start, NumericType end, std::size_t steps) {
        if (!std::isfinite(start) || !std::isfinite(end)) {
            throw std::invalid_argument("Tensor::linspace requires finite endpoints");
        }
        std::vector<NumericType> vals(steps);
        if (steps == 1) {
            vals[0] = start;
        } else if (steps > 1) {
            const NumericType denom = static_cast<NumericType>(steps - 1);
            vals.front() = start;
            for (std::size_t i = 1; i + 1 < steps; ++i) {
                const NumericType t = static_cast<NumericType>(i) / denom;
                vals[i] = (NumericType{1} - t) * start + t * end;
            }
            vals.back() = end;
        }
        return fromVector(std::move(vals), Shape{steps});
    }

    /// Constructs a 2-D identity matrix of shape [rows, cols].
    [[nodiscard]] static Tensor eye(std::size_t rows, std::size_t cols) {
        Tensor out(Shape{rows, cols}, NumericType{0});
        const std::size_t diag = std::min(rows, cols);
        for (std::size_t i = 0; i < diag; ++i) {
            out.at(i, i) = NumericType{1};
        }
        return out;
    }

    [[nodiscard]] static Tensor eye(std::size_t n) { return eye(n, n); }

    template <RandomEngineLike Engine>
    [[nodiscard]] static Tensor randUniform(Shape shape, NumericType low, NumericType high, Engine& rng) {
        if (!std::isfinite(low) || !std::isfinite(high) || low > high) {
            throw std::invalid_argument("Tensor::randUniform requires finite low <= high");
        }
        const std::size_t n = tensor::details::checkedProduct(shape);
        std::uniform_real_distribution<NumericType> dist(low, high);
        std::vector<NumericType> vals(n);
        for (std::size_t i = 0; i < n; ++i) {
            vals[i] = dist(rng);
        }
        return fromVector(std::move(vals), std::move(shape));
    }

    template <RandomEngineLike Engine>
    [[nodiscard]] static Tensor randNormal(Shape shape, NumericType mean, NumericType stddev, Engine& rng) {
        if (!std::isfinite(mean) || !std::isfinite(stddev) || stddev < NumericType{0}) {
            throw std::invalid_argument("Tensor::randNormal requires finite mean and non-negative stddev");
        }
        const std::size_t n = tensor::details::checkedProduct(shape);
        std::normal_distribution<NumericType> dist(mean, stddev);
        std::vector<NumericType> vals(n);
        for (std::size_t i = 0; i < n; ++i) {
            vals[i] = dist(rng);
        }
        return fromVector(std::move(vals), std::move(shape));
    }

    /// Converts an Eigen vector (ColsAtCompileTime == 1 -> 1-D) or matrix (2-D) into a row-major Tensor.
    template <typename Derived>
        requires std::same_as<typename Derived::Scalar, NumericType>
    [[nodiscard]] static Tensor fromEigen(Eigen::MatrixBase<Derived> const& mat) {
        const auto rows = static_cast<std::size_t>(mat.rows());
        const auto cols = static_cast<std::size_t>(mat.cols());
        std::vector<NumericType> vals(rows * cols);
        std::size_t idx = 0;
        for (Eigen::Index r = 0; r < mat.rows(); ++r) {
            for (Eigen::Index c = 0; c < mat.cols(); ++c) {
                vals[idx++] = mat(r, c);
            }
        }
        if constexpr (Derived::ColsAtCompileTime == 1) {
            return fromVector(std::move(vals), Shape{rows});
        } else {
            return fromVector(std::move(vals), Shape{rows, cols});
        }
    }

    // --- Metadata & Accessors ---

    [[nodiscard]] std::size_t rank() const noexcept { return mShape.size(); }
    [[nodiscard]] std::size_t numel() const noexcept { return mNumel; }
    [[nodiscard]] bool empty() const noexcept { return mNumel == 0; }
    [[nodiscard]] Shape const& shape() const noexcept { return mShape; }
    [[nodiscard]] Strides const& strides() const noexcept { return mStrides; }
    [[nodiscard]] std::size_t offset() const noexcept { return mOffset; }
    [[nodiscard]] std::shared_ptr<StorageType> const& storage() const noexcept { return mStorage; }
    [[nodiscard]] std::shared_ptr<StorageType const> constStorage() const noexcept { return mStorage; }

    [[nodiscard]] std::size_t size(std::ptrdiff_t axis) const {
        return mShape[tensor::details::normalizeAxis(axis, mShape.size())];
    }

    [[nodiscard]] std::ptrdiff_t stride(std::ptrdiff_t axis) const {
        return mStrides[tensor::details::normalizeAxis(axis, mShape.size())];
    }

    /// Returns true if elements are laid out strictly in C (row-major) contiguous order starting at data().
    [[nodiscard]] bool isContiguous() const noexcept {
        if (mNumel == 0 || mShape.empty()) {
            return true;
        }
        std::ptrdiff_t expectedStride = 1;
        for (std::size_t k = mShape.size(); k > 0; --k) {
            const std::size_t i = k - 1;
            if (mShape[i] == 1) {
                continue;
            }
            if (mStrides[i] != expectedStride) {
                return false;
            }
            expectedStride *= static_cast<std::ptrdiff_t>(mShape[i]);
        }
        return true;
    }

    /// Pointer to the first logical element (storage->data() + offset). Only valid as flat array if isContiguous().
    [[nodiscard]] NumericType* data() noexcept { return mStorage->empty() ? nullptr : (mStorage->data() + mOffset); }
    [[nodiscard]] NumericType const* data() const noexcept {
        return mStorage->empty() ? nullptr : (mStorage->data() + mOffset);
    }

    /// Returns true if two tensor objects share the same underlying TensorStorage instance.
    [[nodiscard]] bool sharesStorageWith(Tensor const& other) const noexcept {
        return mStorage.get() == other.mStorage.get();
    }

    // --- Element Access ---

    [[nodiscard]] std::size_t flatIndex(std::span<std::size_t const> indices) const {
        if (indices.size() != mShape.size()) {
            throw std::out_of_range("Tensor index rank (" + std::to_string(indices.size()) +
                                    ") does not match tensor rank (" + std::to_string(mShape.size()) + ")");
        }
        auto pos = static_cast<std::ptrdiff_t>(mOffset);
        for (std::size_t i = 0; i < mShape.size(); ++i) {
            if (indices[i] >= mShape[i]) {
                throw std::out_of_range("Tensor index " + std::to_string(indices[i]) + " out of bounds for axis " +
                                        std::to_string(i) + " of size " + std::to_string(mShape[i]));
            }
            pos += static_cast<std::ptrdiff_t>(indices[i]) * mStrides[i];
        }
        return static_cast<std::size_t>(pos);
    }

    [[nodiscard]] NumericType& at(std::span<std::size_t const> indices) { return (*mStorage)[flatIndex(indices)]; }
    [[nodiscard]] NumericType const& at(std::span<std::size_t const> indices) const {
        return (*mStorage)[flatIndex(indices)];
    }

    template <std::convertible_to<std::size_t>... Indices> [[nodiscard]] NumericType& at(Indices... indices) {
        const std::array<std::size_t, sizeof...(Indices)> idx{static_cast<std::size_t>(indices)...};
        return at(std::span<std::size_t const>(idx));
    }

    template <std::convertible_to<std::size_t>... Indices>
    [[nodiscard]] NumericType const& at(Indices... indices) const {
        const std::array<std::size_t, sizeof...(Indices)> idx{static_cast<std::size_t>(indices)...};
        return at(std::span<std::size_t const>(idx));
    }

    /// Extracts the unique scalar value from a 0-D or single-element tensor.
    [[nodiscard]] NumericType item() const {
        if (mNumel != 1) {
            throw std::invalid_argument("Tensor::item() requires exactly 1 element, got " + std::to_string(mNumel));
        }
        return (*mStorage)[mOffset];
    }

    // --- Materialization & Eigen Interop ---

    /// Deep-copies logical elements into a freshly allocated C-contiguous tensor with offset 0.
    [[nodiscard]] Tensor clone() const {
        std::vector<NumericType> out(mNumel);
        if (mNumel == 0) {
            return fromVector(std::move(out), mShape);
        }
        if (isContiguous()) {
            std::copy_n(data(), mNumel, out.data());
            return fromVector(std::move(out), mShape);
        }
        if (mShape.empty()) {
            out[0] = (*mStorage)[mOffset];
            return fromVector(std::move(out), mShape);
        }
        std::vector<std::size_t> coord(mShape.size(), 0);
        auto srcOff = static_cast<std::ptrdiff_t>(mOffset);
        NumericType const* base = mStorage->data();
        for (std::size_t i = 0; i < mNumel; ++i) {
            out[i] = base[srcOff];
            (void)tensor::details::advanceCoord(coord, mShape, mStrides, srcOff);
        }
        return fromVector(std::move(out), mShape);
    }

    /// Returns `*this` (zero-copy) if already C-contiguous; otherwise returns a contiguous clone.
    [[nodiscard]] Tensor contiguous() const { return isContiguous() ? *this : clone(); }

    [[nodiscard]] EigenMatrixType toEigenMatrix() const {
        if (mShape.size() != 2) {
            throw std::invalid_argument("Tensor::toEigenMatrix() requires a 2-D tensor");
        }
        const auto rows = static_cast<Eigen::Index>(mShape[0]);
        const auto cols = static_cast<Eigen::Index>(mShape[1]);
        EigenMatrixType out(rows, cols);
        for (std::size_t r = 0; r < mShape[0]; ++r) {
            for (std::size_t c = 0; c < mShape[1]; ++c) {
                out(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c)) = at(r, c);
            }
        }
        return out;
    }

    [[nodiscard]] EigenVectorType toEigenVector() const {
        if (mShape.size() != 1) {
            throw std::invalid_argument("Tensor::toEigenVector() requires a 1-D tensor");
        }
        const auto len = static_cast<Eigen::Index>(mShape[0]);
        EigenVectorType out(len);
        for (std::size_t i = 0; i < mShape[0]; ++i) {
            out(static_cast<Eigen::Index>(i)) = at(i);
        }
        return out;
    }

    // --- Zero-Copy Views & Shape Transformations ---

    /// Zero-copy reshape; throws std::runtime_error if current strides are incompatible with newShape.
    [[nodiscard]] Tensor view(std::span<std::size_t const> newShape) const {
        if (tensor::details::checkedProduct(newShape) != mNumel) {
            throw std::invalid_argument("Tensor::view element count mismatch");
        }
        Shape target(newShape.begin(), newShape.end());
        auto newStrides = tensor::details::tryComputeViewStrides(mShape, mStrides, target, mNumel);
        if (!newStrides.has_value()) {
            throw std::runtime_error(
                "Tensor::view requires a stride-compatible layout; call contiguous() or reshape()");
        }
        return Tensor(mStorage, std::move(target), std::move(*newStrides), mOffset);
    }

    [[nodiscard]] Tensor view(std::initializer_list<ReshapeDim> spec) const {
        std::vector<std::ptrdiff_t> vec;
        vec.reserve(spec.size());
        for (ReshapeDim d : spec) {
            vec.push_back(d.value);
        }
        const Shape target = tensor::details::resolveReshapeSpec(vec, mNumel);
        return view(std::span<std::size_t const>(target));
    }

    /// Zero-copy view when stride-compatible, otherwise materializes a contiguous copy first.
    [[nodiscard]] Tensor reshape(std::span<std::size_t const> newShape) const {
        if (tensor::details::checkedProduct(newShape) != mNumel) {
            throw std::invalid_argument("Tensor::reshape element count mismatch");
        }
        Shape target(newShape.begin(), newShape.end());
        auto newStrides = tensor::details::tryComputeViewStrides(mShape, mStrides, target, mNumel);
        if (newStrides.has_value()) {
            return Tensor(mStorage, std::move(target), std::move(*newStrides), mOffset);
        }
        return clone().view(std::span<std::size_t const>(target));
    }

    [[nodiscard]] Tensor reshape(std::initializer_list<ReshapeDim> spec) const {
        std::vector<std::ptrdiff_t> vec;
        vec.reserve(spec.size());
        for (ReshapeDim d : spec) {
            vec.push_back(d.value);
        }
        const Shape target = tensor::details::resolveReshapeSpec(vec, mNumel);
        return reshape(std::span<std::size_t const>(target));
    }

    /// Flattens axes [startAxis..endAxis] (inclusive) into a single dimension.
    [[nodiscard]] Tensor flatten(std::ptrdiff_t startAxis = 0, std::ptrdiff_t endAxis = -1) const {
        if (mShape.empty()) {
            const std::size_t s = tensor::details::normalizeAxis(startAxis, 1U);
            const std::size_t e = tensor::details::normalizeAxis(endAxis, 1U);
            if (s > e) {
                throw std::invalid_argument("Tensor::flatten requires startAxis <= endAxis");
            }
            return reshape(Shape{1U});
        }
        const std::size_t s = tensor::details::normalizeAxis(startAxis, mShape.size());
        const std::size_t e = tensor::details::normalizeAxis(endAxis, mShape.size());
        if (s > e) {
            throw std::invalid_argument("Tensor::flatten requires startAxis <= endAxis");
        }
        Shape outShape;
        outShape.reserve(mShape.size() - (e - s));
        for (std::size_t i = 0; i < s; ++i) {
            outShape.push_back(mShape[i]);
        }
        const std::size_t flatDim =
            tensor::details::checkedProduct(std::span<std::size_t const>(mShape).subspan(s, e - s + 1));
        outShape.push_back(flatDim);
        for (std::size_t i = e + 1; i < mShape.size(); ++i) {
            outShape.push_back(mShape[i]);
        }
        return reshape(outShape);
    }

    /// Zero-copy axis permutation.
    [[nodiscard]] Tensor permute(std::span<std::size_t const> axes) const {
        if (axes.size() != mShape.size()) {
            throw std::invalid_argument("Tensor::permute requires axes length equal to tensor rank");
        }
        std::vector<bool> seen(mShape.size(), false);
        Shape newShape(mShape.size());
        Strides newStrides(mShape.size());
        for (std::size_t i = 0; i < axes.size(); ++i) {
            const std::size_t ax = axes[i];
            if (ax >= mShape.size() || seen[ax]) {
                throw std::invalid_argument("Tensor::permute requires a valid permutation of 0..rank-1");
            }
            seen[ax] = true;
            newShape[i] = mShape[ax];
            newStrides[i] = mStrides[ax];
        }
        return Tensor(mStorage, std::move(newShape), std::move(newStrides), mOffset);
    }

    [[nodiscard]] Tensor permute(std::initializer_list<std::size_t> axes) const {
        const std::vector<std::size_t> vec(axes);
        return permute(std::span<std::size_t const>(vec));
    }

    /// Zero-copy swap of two axes.
    [[nodiscard]] Tensor transpose(std::ptrdiff_t axis0, std::ptrdiff_t axis1) const {
        const std::size_t a0 = tensor::details::normalizeAxis(axis0, mShape.size());
        const std::size_t a1 = tensor::details::normalizeAxis(axis1, mShape.size());
        Shape newShape = mShape;
        Strides newStrides = mStrides;
        std::swap(newShape[a0], newShape[a1]);
        std::swap(newStrides[a0], newStrides[a1]);
        return Tensor(mStorage, std::move(newShape), std::move(newStrides), mOffset);
    }

    /// Shorthand for swapping the last two matrix axes (-2, -1).
    [[nodiscard]] Tensor matrixTranspose() const {
        if (mShape.size() < 2) {
            throw std::invalid_argument("Tensor::matrixTranspose requires rank >= 2");
        }
        return transpose(-2, -1);
    }

    /// Zero-copy removal of all size-1 axes.
    [[nodiscard]] Tensor squeeze() const {
        Shape newShape;
        Strides newStrides;
        for (std::size_t i = 0; i < mShape.size(); ++i) {
            if (mShape[i] != 1) {
                newShape.push_back(mShape[i]);
                newStrides.push_back(mStrides[i]);
            }
        }
        return Tensor(mStorage, std::move(newShape), std::move(newStrides), mOffset);
    }

    /// Zero-copy removal of a single size-1 axis; throws if shape[axis] != 1.
    [[nodiscard]] Tensor squeeze(std::ptrdiff_t axis) const {
        const std::size_t ax = tensor::details::normalizeAxis(axis, mShape.size());
        if (mShape[ax] != 1) {
            throw std::invalid_argument("Tensor::squeeze axis " + std::to_string(axis) + " has size " +
                                        std::to_string(mShape[ax]) + " != 1");
        }
        Shape newShape;
        Strides newStrides;
        newShape.reserve(mShape.size() - 1);
        newStrides.reserve(mStrides.size() - 1);
        for (std::size_t i = 0; i < mShape.size(); ++i) {
            if (i != ax) {
                newShape.push_back(mShape[i]);
                newStrides.push_back(mStrides[i]);
            }
        }
        return Tensor(mStorage, std::move(newShape), std::move(newStrides), mOffset);
    }

    /// Zero-copy insertion of a size-1 axis at `axis` in [-(rank+1), rank].
    [[nodiscard]] Tensor unsqueeze(std::ptrdiff_t axis) const {
        const std::size_t ax = tensor::details::normalizeInsertAxis(axis, mShape.size());
        Shape newShape = mShape;
        Strides newStrides = mStrides;
        const std::ptrdiff_t insertedStride =
            (mNumel > 0 && ax < mShape.size())
                ? (static_cast<std::ptrdiff_t>(std::max<std::size_t>(mShape[ax], 1U)) * mStrides[ax])
                : 1;
        newShape.insert(newShape.begin() + static_cast<std::ptrdiff_t>(ax), 1U);
        newStrides.insert(newStrides.begin() + static_cast<std::ptrdiff_t>(ax), insertedStride);
        return Tensor(mStorage, std::move(newShape), std::move(newStrides), mOffset);
    }

    /// Zero-copy Python/NumPy-style slicing along leading axes (omitted trailing axes kept full).
    [[nodiscard]] Tensor slice(std::span<Slice const> slices) const {
        if (slices.size() > mShape.size()) {
            throw std::invalid_argument("Tensor::slice received more slices than tensor rank");
        }
        Shape newShape = mShape;
        Strides newStrides = mStrides;
        auto newOffset = static_cast<std::ptrdiff_t>(mOffset);
        bool anyEmpty = (mNumel == 0);

        for (std::size_t ax = 0; ax < slices.size(); ++ax) {
            const Slice sl = slices[ax];
            if (sl.step == 0) {
                throw std::invalid_argument("Tensor::slice step cannot be zero");
            }
            const auto dim = static_cast<std::ptrdiff_t>(mShape[ax]);
            std::ptrdiff_t s = 0;
            std::ptrdiff_t len = 0;
            if (sl.step > 0) {
                s = sl.start.value_or(0);
                if (s < 0) {
                    s += dim;
                }
                s = std::clamp<std::ptrdiff_t>(s, 0, dim);

                std::ptrdiff_t e = sl.stop.value_or(dim);
                if (e < 0) {
                    e += dim;
                }
                e = std::clamp<std::ptrdiff_t>(e, 0, dim);

                if (e > s) {
                    len = 1 + (e - s - 1) / sl.step;
                }
            } else {
                s = sl.start.value_or(dim - 1);
                if (s < 0) {
                    s += dim;
                }
                s = std::clamp<std::ptrdiff_t>(s, -1, dim - 1);

                std::ptrdiff_t e = -1;
                if (sl.stop.has_value()) {
                    e = *sl.stop;
                    if (e < 0) {
                        e += dim;
                    }
                    e = std::clamp<std::ptrdiff_t>(e, -1, dim - 1);
                }

                if (s > e) {
                    const std::size_t absStep = static_cast<std::size_t>(-(sl.step + 1)) + 1U;
                    const auto span = static_cast<std::size_t>(s - e - 1);
                    len = static_cast<std::ptrdiff_t>(1U + (span / absStep));
                }
            }

            newShape[ax] = static_cast<std::size_t>(len);
            if (len == 0) {
                anyEmpty = true;
            } else if (!anyEmpty) {
                newOffset += s * mStrides[ax];
            }
            newStrides[ax] = (len <= 1) ? mStrides[ax] : (mStrides[ax] * sl.step);
        }

        const std::size_t finalOffset = anyEmpty ? mOffset : static_cast<std::size_t>(newOffset);
        return Tensor(mStorage, std::move(newShape), std::move(newStrides), finalOffset);
    }

    [[nodiscard]] Tensor slice(std::initializer_list<Slice> slices) const {
        const std::vector<Slice> vec(slices);
        return slice(std::span<Slice const>(vec));
    }

    /// Zero-copy indexing of a single position along an axis (reduces rank by 1).
    [[nodiscard]] Tensor select(std::ptrdiff_t axis, std::ptrdiff_t index) const {
        const std::size_t ax = tensor::details::normalizeAxis(axis, mShape.size());
        const auto dim = static_cast<std::ptrdiff_t>(mShape[ax]);
        const std::ptrdiff_t resolved = (index < 0) ? (index + dim) : index;
        if (resolved < 0 || resolved >= dim) {
            throw std::out_of_range("Tensor::select index out of range");
        }
        Shape newShape;
        Strides newStrides;
        newShape.reserve(mShape.size() - 1);
        newStrides.reserve(mStrides.size() - 1);
        for (std::size_t i = 0; i < mShape.size(); ++i) {
            if (i != ax) {
                newShape.push_back(mShape[i]);
                newStrides.push_back(mStrides[i]);
            }
        }
        const std::size_t newOffset =
            (mNumel == 0) ? mOffset
                          : static_cast<std::size_t>(static_cast<std::ptrdiff_t>(mOffset) + resolved * mStrides[ax]);
        return Tensor(mStorage, std::move(newShape), std::move(newStrides), newOffset);
    }

    /// Zero-copy NumPy-style broadcast to `targetShape` using stride-0 expansion on size-1 / prepended axes.
    [[nodiscard]] Tensor broadcastTo(Shape const& targetShape) const {
        if (targetShape.size() < mShape.size()) {
            throw std::invalid_argument("Cannot broadcast tensor to lower rank");
        }
        (void)tensor::details::checkedProduct(targetShape);
        const std::size_t pad = targetShape.size() - mShape.size();
        Strides newStrides(targetShape.size(), 0);
        for (std::size_t i = 0; i < mShape.size(); ++i) {
            const std::size_t srcDim = mShape[i];
            const std::size_t dstDim = targetShape[pad + i];
            if (srcDim == dstDim) {
                newStrides[pad + i] = mStrides[i];
            } else if (srcDim == 1) {
                newStrides[pad + i] = 0;
            } else {
                throw std::invalid_argument("Cannot broadcast dimension " + std::to_string(srcDim) + " to " +
                                            std::to_string(dstDim));
            }
        }
        return Tensor(mStorage, targetShape, std::move(newStrides), mOffset);
    }

    // --- Comparison ---

    [[nodiscard]] bool operator==(Tensor const& other) const {
        if (mShape != other.mShape) {
            return false;
        }
        if (mNumel == 0) {
            return true;
        }
        if (isContiguous() && other.isContiguous()) {
            return std::equal(data(), data() + mNumel, other.data());
        }
        if (mShape.empty()) {
            return item() == other.item();
        }
        std::vector<std::size_t> coord(mShape.size(), 0);
        auto offA = static_cast<std::ptrdiff_t>(mOffset);
        auto offB = static_cast<std::ptrdiff_t>(other.mOffset);
        NumericType const* ptrA = mStorage->data();
        NumericType const* ptrB = other.mStorage->data();
        for (std::size_t i = 0; i < mNumel; ++i) {
            if (ptrA[offA] != ptrB[offB]) {
                return false;
            }
            (void)tensor::details::advanceCoord2(coord, mShape, mStrides, offA, other.mStrides, offB);
        }
        return true;
    }

  private:
    void validateBounds() const {
        if (mOffset > static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max())) {
            throw std::overflow_error("Tensor offset exceeds maximum signed index");
        }
        if (mNumel == 0) {
            if (mOffset > mStorage->size()) {
                throw std::out_of_range("Tensor offset exceeds storage size");
            }
            return;
        }
        std::size_t minIdx = mOffset;
        std::size_t maxIdx = mOffset;
        for (std::size_t i = 0; i < mShape.size(); ++i) {
            if (mShape[i] <= 1) {
                continue;
            }
            const std::size_t span = mShape[i] - 1;
            const std::ptrdiff_t stride = mStrides[i];
            if (stride > 0) {
                const auto posStride = static_cast<std::size_t>(stride);
                if (posStride > (std::numeric_limits<std::size_t>::max() - maxIdx) / span) {
                    throw std::overflow_error("Tensor view max index overflow");
                }
                maxIdx += span * posStride;
            } else if (stride < 0) {
                const std::size_t negStride = static_cast<std::size_t>(-(stride + 1)) + 1U;
                if (negStride > minIdx / span) {
                    throw std::out_of_range("Tensor view indexes outside underlying storage bounds");
                }
                minIdx -= span * negStride;
            }
        }
        if (maxIdx >= mStorage->size()) {
            throw std::out_of_range("Tensor view indexes outside underlying storage bounds");
        }
    }

    Shape mShape;
    Strides mStrides;
    std::size_t mOffset{0U};
    std::size_t mNumel{0U};
    std::shared_ptr<StorageType> mStorage;
};

template <FloatingScalar NumericType>
[[nodiscard]] bool allClose(Tensor<NumericType> const& a, Tensor<NumericType> const& b,
                            NumericType rtol = static_cast<NumericType>(1e-5),
                            NumericType atol = static_cast<NumericType>(1e-8)) {
    if (!std::isfinite(rtol) || !std::isfinite(atol) || rtol < NumericType{0} || atol < NumericType{0}) {
        throw std::invalid_argument("allClose requires finite non-negative rtol and atol");
    }
    if (a.shape() != b.shape()) {
        return false;
    }
    if (a.empty()) {
        return true;
    }
    auto closeScalar = [rtol, atol](NumericType va, NumericType vb) {
        if (!std::isfinite(va) || !std::isfinite(vb)) {
            return false;
        }
        return std::abs(va - vb) <= atol + rtol * std::abs(vb);
    };
    if (a.isContiguous() && b.isContiguous()) {
        NumericType const* pa = a.data();
        NumericType const* pb = b.data();
        for (std::size_t i = 0; i < a.numel(); ++i) {
            if (!closeScalar(pa[i], pb[i])) {
                return false;
            }
        }
        return true;
    }
    if (a.rank() == 0) {
        return closeScalar(a.item(), b.item());
    }
    std::vector<std::size_t> coord(a.rank(), 0);
    auto offA = static_cast<std::ptrdiff_t>(a.offset());
    auto offB = static_cast<std::ptrdiff_t>(b.offset());
    NumericType const* ptrA = a.constStorage()->data();
    NumericType const* ptrB = b.constStorage()->data();
    for (std::size_t i = 0; i < a.numel(); ++i) {
        if (!closeScalar(ptrA[offA], ptrB[offB])) {
            return false;
        }
        (void)tensor::details::advanceCoord2(coord, a.shape(), a.strides(), offA, b.strides(), offB);
    }
    return true;
}

} // namespace nnet
