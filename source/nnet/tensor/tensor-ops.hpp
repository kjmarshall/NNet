#pragma once

#include "tensor/tensor.hpp"
#include "utils/concepts.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <Eigen/Core>
#include <initializer_list>
#include <limits>
#include <numbers>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace nnet {

/**
 * Row-major integer index tensor returned by index reductions such as argmax.
 */
struct IndexTensor {
    Shape shape;
    std::vector<std::size_t> values;

    [[nodiscard]] std::size_t rank() const noexcept { return shape.size(); }
    [[nodiscard]] std::size_t numel() const noexcept { return values.size(); }
    [[nodiscard]] bool empty() const noexcept { return values.empty(); }

    [[nodiscard]] std::size_t item() const {
        if (values.size() != 1) {
            throw std::invalid_argument("IndexTensor::item() requires exactly 1 element");
        }
        return values[0];
    }

    [[nodiscard]] std::size_t at(std::span<std::size_t const> indices) const {
        if (indices.size() != shape.size()) {
            throw std::out_of_range("IndexTensor index rank mismatch");
        }
        (void)tensor::details::checkedProduct(shape);
        std::size_t pos = 0;
        std::size_t stride = 1;
        for (std::size_t k = shape.size(); k > 0; --k) {
            const std::size_t i = k - 1;
            if (indices[i] >= shape[i]) {
                throw std::out_of_range("IndexTensor index out of bounds");
            }
            pos += indices[i] * stride;
            stride *= shape[i];
        }
        if (pos >= values.size()) {
            throw std::out_of_range("IndexTensor storage size does not match shape");
        }
        return values[pos];
    }

    template <std::convertible_to<std::size_t>... Indices> [[nodiscard]] std::size_t at(Indices... indices) const {
        const std::array<std::size_t, sizeof...(Indices)> idx{static_cast<std::size_t>(indices)...};
        return at(std::span<std::size_t const>(idx));
    }

    [[nodiscard]] bool operator==(IndexTensor const& other) const noexcept = default;
};

namespace tensor::details {

template <FloatingScalar T, typename Fn> [[nodiscard]] Tensor<T> applyUnary(Tensor<T> const& x, Fn&& fn) {
    const std::size_t n = x.numel();
    std::vector<T> out(n);
    if (n == 0) {
        return Tensor<T>::fromVector(std::move(out), x.shape());
    }
    if (x.isContiguous()) {
        T const* src = x.data();
        for (std::size_t i = 0; i < n; ++i) {
            out[i] = fn(src[i]);
        }
        return Tensor<T>::fromVector(std::move(out), x.shape());
    }
    std::vector<std::size_t> coord(x.rank(), 0);
    auto srcOff = static_cast<std::ptrdiff_t>(x.offset());
    T const* base = x.constStorage()->data();
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = fn(base[srcOff]);
        (void)advanceCoord(coord, x.shape(), x.strides(), srcOff);
    }
    return Tensor<T>::fromVector(std::move(out), x.shape());
}

template <FloatingScalar T, typename Fn>
[[nodiscard]] Tensor<T> applyBinary(Tensor<T> const& a, Tensor<T> const& b, Fn&& fn) {
    const Shape outShape = broadcastShapes(a.shape(), b.shape());
    const std::size_t n = checkedProduct(outShape);
    std::vector<T> out(n);
    if (n == 0) {
        return Tensor<T>::fromVector(std::move(out), outShape);
    }
    if (a.shape() == b.shape() && a.isContiguous() && b.isContiguous()) {
        T const* pa = a.data();
        T const* pb = b.data();
        for (std::size_t i = 0; i < n; ++i) {
            out[i] = fn(pa[i], pb[i]);
        }
        return Tensor<T>::fromVector(std::move(out), outShape);
    }
    const Tensor<T> aView = a.broadcastTo(outShape);
    const Tensor<T> bView = b.broadcastTo(outShape);
    if (outShape.empty()) {
        out[0] = fn(aView.item(), bView.item());
        return Tensor<T>::fromVector(std::move(out), outShape);
    }
    std::vector<std::size_t> coord(outShape.size(), 0);
    auto offA = static_cast<std::ptrdiff_t>(aView.offset());
    auto offB = static_cast<std::ptrdiff_t>(bView.offset());
    T const* ptrA = aView.constStorage()->data();
    T const* ptrB = bView.constStorage()->data();
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = fn(ptrA[offA], ptrB[offB]);
        (void)advanceCoord2(coord, outShape, aView.strides(), offA, bView.strides(), offB);
    }
    return Tensor<T>::fromVector(std::move(out), outShape);
}

[[nodiscard]] inline Shape reducedShape(Shape const& shape, std::size_t axis, bool keepdim) {
    Shape out;
    out.reserve(keepdim ? shape.size() : (shape.size() - 1));
    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (i == axis) {
            if (keepdim) {
                out.push_back(1U);
            }
        } else {
            out.push_back(shape[i]);
        }
    }
    return out;
}

/**
 * Helper executing a slice reduction along `axis` over every outer coordinate combination.
 * Invokes `reduceSlice(basePtr, startOffset, axisLen, axisStride)` -> ResultType.
 */
template <FloatingScalar T, typename ResultType, typename SliceFn>
[[nodiscard]] std::vector<ResultType> reduceAlongAxisValues(Tensor<T> const& x, std::size_t axis,
                                                            SliceFn&& reduceSlice) {
    const std::size_t axisLen = x.shape()[axis];
    const std::ptrdiff_t axisStride = x.strides()[axis];

    Shape outerShape;
    Strides outerStrides;
    outerShape.reserve(x.rank() - 1);
    outerStrides.reserve(x.rank() - 1);
    for (std::size_t i = 0; i < x.rank(); ++i) {
        if (i != axis) {
            outerShape.push_back(x.shape()[i]);
            outerStrides.push_back(x.strides()[i]);
        }
    }

    const std::size_t outerCount = checkedProduct(outerShape);
    std::vector<ResultType> out(outerCount);
    if (outerCount == 0) {
        return out;
    }

    T const* base = x.constStorage()->data();
    if (outerShape.empty()) {
        out[0] = reduceSlice(base, static_cast<std::ptrdiff_t>(x.offset()), axisLen, axisStride);
        return out;
    }

    std::vector<std::size_t> coord(outerShape.size(), 0);
    auto off = static_cast<std::ptrdiff_t>(x.offset());
    for (std::size_t idx = 0; idx < outerCount; ++idx) {
        out[idx] = reduceSlice(base, off, axisLen, axisStride);
        (void)advanceCoord(coord, outerShape, outerStrides, off);
    }
    return out;
}

template <FloatingScalar T>
void gemm2D(T const* aBase, std::ptrdiff_t aOffset, std::ptrdiff_t aRowStride, std::ptrdiff_t aColStride,
            T const* bBase, std::ptrdiff_t bOffset, std::ptrdiff_t bRowStride, std::ptrdiff_t bColStride, T* cOut,
            std::size_t m, std::size_t k, std::size_t n) {
    using RowMajorMat = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    using ColMajorMat = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>;

    const auto iM = static_cast<Eigen::Index>(m);
    const auto iK = static_cast<Eigen::Index>(k);
    const auto iN = static_cast<Eigen::Index>(n);
    Eigen::Map<RowMajorMat> cMap(cOut, iM, iN);

    if (k == 0) {
        cMap.setZero();
        return;
    }

    const bool aRowContig = (m <= 1 || aRowStride == static_cast<std::ptrdiff_t>(k)) && (k <= 1 || aColStride == 1);
    const bool aColContig = (m <= 1 || aRowStride == 1) && (k <= 1 || aColStride == static_cast<std::ptrdiff_t>(m));
    const bool bRowContig = (k <= 1 || bRowStride == static_cast<std::ptrdiff_t>(n)) && (n <= 1 || bColStride == 1);
    const bool bColContig = (k <= 1 || bRowStride == 1) && (n <= 1 || bColStride == static_cast<std::ptrdiff_t>(k));

    auto pack2D = [](T const* base, std::ptrdiff_t off, std::ptrdiff_t rs, std::ptrdiff_t cs, std::size_t rows,
                     std::size_t cols) {
        RowMajorMat mat(static_cast<Eigen::Index>(rows), static_cast<Eigen::Index>(cols));
        for (std::size_t r = 0; r < rows; ++r) {
            const std::ptrdiff_t rowBase = off + static_cast<std::ptrdiff_t>(r) * rs;
            for (std::size_t c = 0; c < cols; ++c) {
                mat(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c)) =
                    base[rowBase + static_cast<std::ptrdiff_t>(c) * cs];
            }
        }
        return mat;
    };

    T const* aPtr = aBase + aOffset;
    T const* bPtr = bBase + bOffset;

    if (aRowContig && bRowContig) {
        cMap.noalias() = Eigen::Map<RowMajorMat const>(aPtr, iM, iK) * Eigen::Map<RowMajorMat const>(bPtr, iK, iN);
    } else if (aRowContig && bColContig) {
        cMap.noalias() = Eigen::Map<RowMajorMat const>(aPtr, iM, iK) * Eigen::Map<ColMajorMat const>(bPtr, iK, iN);
    } else if (aColContig && bRowContig) {
        cMap.noalias() = Eigen::Map<ColMajorMat const>(aPtr, iM, iK) * Eigen::Map<RowMajorMat const>(bPtr, iK, iN);
    } else if (aColContig && bColContig) {
        cMap.noalias() = Eigen::Map<ColMajorMat const>(aPtr, iM, iK) * Eigen::Map<ColMajorMat const>(bPtr, iK, iN);
    } else if (aRowContig) {
        const RowMajorMat bPacked = pack2D(bBase, bOffset, bRowStride, bColStride, k, n);
        cMap.noalias() = Eigen::Map<RowMajorMat const>(aPtr, iM, iK) * bPacked;
    } else if (bRowContig) {
        const RowMajorMat aPacked = pack2D(aBase, aOffset, aRowStride, aColStride, m, k);
        cMap.noalias() = aPacked * Eigen::Map<RowMajorMat const>(bPtr, iK, iN);
    } else {
        const RowMajorMat aPacked = pack2D(aBase, aOffset, aRowStride, aColStride, m, k);
        const RowMajorMat bPacked = pack2D(bBase, bOffset, bRowStride, bColStride, k, n);
        cMap.noalias() = aPacked * bPacked;
    }
}

template <FloatingScalar T> [[nodiscard]] inline T sigmoidScalar(T v) noexcept {
    if (v >= T{0}) {
        return T{1} / (T{1} + std::exp(-v));
    }
    const T ev = std::exp(v);
    return ev / (T{1} + ev);
}

template <FloatingScalar T> [[nodiscard]] inline T nanPropagatingMax(T a, T b) noexcept {
    return (std::isnan(a) || std::isnan(b)) ? std::numeric_limits<T>::quiet_NaN() : std::max(a, b);
}

template <FloatingScalar T> [[nodiscard]] inline T nanPropagatingMin(T a, T b) noexcept {
    return (std::isnan(a) || std::isnan(b)) ? std::numeric_limits<T>::quiet_NaN() : std::min(a, b);
}

template <FloatingScalar T, typename EigenOp, typename ScalarOp>
[[nodiscard]] Tensor<T> applyContiguousOrBroadcastBinary(Tensor<T> const& a, Tensor<T> const& b, EigenOp&& eigenOp,
                                                         ScalarOp&& scalarOp) {
    if (a.shape() == b.shape() && a.isContiguous() && b.isContiguous() && !a.empty()) {
        Tensor<T> out(a.shape());
        const auto n = static_cast<Eigen::Index>(a.numel());
        Eigen::Map<Eigen::Array<T, Eigen::Dynamic, 1>>(out.data(), n) =
            eigenOp(Eigen::Map<Eigen::Array<T, Eigen::Dynamic, 1> const>(a.data(), n),
                    Eigen::Map<Eigen::Array<T, Eigen::Dynamic, 1> const>(b.data(), n));
        return out;
    }
    return applyBinary(a, b, std::forward<ScalarOp>(scalarOp));
}

template <FloatingScalar T> struct SliceMoments {
    T scaledVar{0};
    int scaleExp{0};
    bool isExactZero{false};
    bool isNonFinite{false};
};

/// Exponent-scaled two-pass variance helper preventing intermediate squaring overflow.
template <FloatingScalar T>
[[nodiscard]] SliceMoments<T> computeSliceMoments(T const* base, std::ptrdiff_t off, std::size_t n,
                                                  std::ptrdiff_t stride, bool unbiased) {
    T minVal = base[off];
    T maxVal = minVal;
    if (!std::isfinite(minVal)) {
        return SliceMoments<T>{.isNonFinite = true};
    }
    for (std::size_t i = 1; i < n; ++i) {
        const T v = base[off + static_cast<std::ptrdiff_t>(i) * stride];
        if (!std::isfinite(v)) {
            return SliceMoments<T>{.isNonFinite = true};
        }
        minVal = std::min(minVal, v);
        maxVal = std::max(maxVal, v);
    }
    if (minVal == maxVal) {
        return SliceMoments<T>{.isExactZero = true};
    }

    const T maxAbs = std::max(std::abs(minVal), std::abs(maxVal));
    int exp = 0;
    (void)std::frexp(maxAbs, &exp);
    const int scaleExp = exp - 1;

    T scaledSum{0};
    for (std::size_t i = 0; i < n; ++i) {
        scaledSum += std::ldexp(base[off + static_cast<std::ptrdiff_t>(i) * stride], -scaleExp);
    }
    const T scaledMean = scaledSum / static_cast<T>(n);

    T scaledSqSum{0};
    for (std::size_t i = 0; i < n; ++i) {
        const T d = std::ldexp(base[off + static_cast<std::ptrdiff_t>(i) * stride], -scaleExp) - scaledMean;
        scaledSqSum += d * d;
    }
    const T denom = static_cast<T>(unbiased ? (n - 1) : n);
    return SliceMoments<T>{.scaledVar = scaledSqSum / denom, .scaleExp = scaleExp};
}

template <FloatingScalar T> [[nodiscard]] inline T momentsToVar(SliceMoments<T> const& m) noexcept {
    if (m.isNonFinite) {
        return std::numeric_limits<T>::quiet_NaN();
    }
    if (m.isExactZero) {
        return T{0};
    }
    return std::ldexp(m.scaledVar, 2 * m.scaleExp);
}

template <FloatingScalar T> [[nodiscard]] inline T momentsToStdDev(SliceMoments<T> const& m) noexcept {
    if (m.isNonFinite) {
        return std::numeric_limits<T>::quiet_NaN();
    }
    if (m.isExactZero) {
        return T{0};
    }
    return std::ldexp(std::sqrt(m.scaledVar), m.scaleExp);
}

} // namespace tensor::details

// ============================================================================
// Elementwise Unary Operations
// ============================================================================

template <FloatingScalar T> [[nodiscard]] Tensor<T> neg(Tensor<T> const& x) {
    return tensor::details::applyUnary(x, [](T v) { return -v; });
}

template <FloatingScalar T> [[nodiscard]] Tensor<T> operator-(Tensor<T> const& x) { return neg(x); }

template <FloatingScalar T> [[nodiscard]] Tensor<T> abs(Tensor<T> const& x) {
    return tensor::details::applyUnary(x, [](T v) { return std::abs(v); });
}

template <FloatingScalar T> [[nodiscard]] Tensor<T> exp(Tensor<T> const& x) {
    return tensor::details::applyUnary(x, [](T v) { return std::exp(v); });
}

template <FloatingScalar T> [[nodiscard]] Tensor<T> log(Tensor<T> const& x) {
    return tensor::details::applyUnary(x, [](T v) { return std::log(v); });
}

template <FloatingScalar T> [[nodiscard]] Tensor<T> sqrt(Tensor<T> const& x) {
    return tensor::details::applyUnary(x, [](T v) { return std::sqrt(v); });
}

template <FloatingScalar T> [[nodiscard]] Tensor<T> square(Tensor<T> const& x) {
    return tensor::details::applyUnary(x, [](T v) { return v * v; });
}

template <FloatingScalar T> [[nodiscard]] Tensor<T> sin(Tensor<T> const& x) {
    return tensor::details::applyUnary(x, [](T v) { return std::sin(v); });
}

template <FloatingScalar T> [[nodiscard]] Tensor<T> cos(Tensor<T> const& x) {
    return tensor::details::applyUnary(x, [](T v) { return std::cos(v); });
}

template <FloatingScalar T> [[nodiscard]] Tensor<T> tanh(Tensor<T> const& x) {
    return tensor::details::applyUnary(x, [](T v) { return std::tanh(v); });
}

template <FloatingScalar T> [[nodiscard]] Tensor<T> sigmoid(Tensor<T> const& x) {
    return tensor::details::applyUnary(x, [](T v) { return tensor::details::sigmoidScalar(v); });
}

template <FloatingScalar T> [[nodiscard]] Tensor<T> relu(Tensor<T> const& x) {
    return tensor::details::applyUnary(x, [](T v) { return v > T{0} ? v : T{0}; });
}

template <FloatingScalar T> [[nodiscard]] Tensor<T> silu(Tensor<T> const& x) {
    return tensor::details::applyUnary(x, [](T v) { return v * tensor::details::sigmoidScalar(v); });
}

template <FloatingScalar T> [[nodiscard]] Tensor<T> gelu(Tensor<T> const& x) {
    constexpr T invSqrt2 = T{1} / std::numbers::sqrt2_v<T>;
    return tensor::details::applyUnary(x,
                                       [](T v) { return static_cast<T>(0.5) * v * (T{1} + std::erf(v * invSqrt2)); });
}

template <FloatingScalar T> [[nodiscard]] Tensor<T> clamp(Tensor<T> const& x, T minVal, T maxVal) {
    if (minVal > maxVal) {
        throw std::invalid_argument("clamp requires minVal <= maxVal");
    }
    return tensor::details::applyUnary(x, [minVal, maxVal](T v) { return std::clamp(v, minVal, maxVal); });
}

// ============================================================================
// Broadcasted Elementwise Binary & Scalar Operations
// ============================================================================

template <FloatingScalar T> [[nodiscard]] Tensor<T> add(Tensor<T> const& a, Tensor<T> const& b) {
    return tensor::details::applyContiguousOrBroadcastBinary(
        a, b, [](auto const& x, auto const& y) { return x + y; }, [](T x, T y) { return x + y; });
}

template <FloatingScalar T> [[nodiscard]] Tensor<T> sub(Tensor<T> const& a, Tensor<T> const& b) {
    return tensor::details::applyContiguousOrBroadcastBinary(
        a, b, [](auto const& x, auto const& y) { return x - y; }, [](T x, T y) { return x - y; });
}

template <FloatingScalar T> [[nodiscard]] Tensor<T> mul(Tensor<T> const& a, Tensor<T> const& b) {
    return tensor::details::applyContiguousOrBroadcastBinary(
        a, b, [](auto const& x, auto const& y) { return x * y; }, [](T x, T y) { return x * y; });
}

template <FloatingScalar T> [[nodiscard]] Tensor<T> div(Tensor<T> const& a, Tensor<T> const& b) {
    return tensor::details::applyContiguousOrBroadcastBinary(
        a, b, [](auto const& x, auto const& y) { return x / y; }, [](T x, T y) { return x / y; });
}

template <FloatingScalar T> [[nodiscard]] Tensor<T> maximum(Tensor<T> const& a, Tensor<T> const& b) {
    return tensor::details::applyBinary(a, b, [](T x, T y) { return std::max(x, y); });
}

template <FloatingScalar T> [[nodiscard]] Tensor<T> minimum(Tensor<T> const& a, Tensor<T> const& b) {
    return tensor::details::applyBinary(a, b, [](T x, T y) { return std::min(x, y); });
}

template <FloatingScalar T> [[nodiscard]] Tensor<T> pow(Tensor<T> const& a, Tensor<T> const& b) {
    return tensor::details::applyBinary(a, b, [](T x, T y) { return std::pow(x, y); });
}

template <FloatingScalar T> [[nodiscard]] Tensor<T> pow(Tensor<T> const& x, T exponent) {
    return tensor::details::applyUnary(x, [exponent](T v) { return std::pow(v, exponent); });
}

template <FloatingScalar T> [[nodiscard]] Tensor<T> operator+(Tensor<T> const& a, Tensor<T> const& b) {
    return add(a, b);
}
template <FloatingScalar T> [[nodiscard]] Tensor<T> operator-(Tensor<T> const& a, Tensor<T> const& b) {
    return sub(a, b);
}
template <FloatingScalar T> [[nodiscard]] Tensor<T> operator*(Tensor<T> const& a, Tensor<T> const& b) {
    return mul(a, b);
}
template <FloatingScalar T> [[nodiscard]] Tensor<T> operator/(Tensor<T> const& a, Tensor<T> const& b) {
    return div(a, b);
}

template <FloatingScalar T> [[nodiscard]] Tensor<T> operator+(Tensor<T> const& x, T s) {
    return tensor::details::applyUnary(x, [s](T v) { return v + s; });
}
template <FloatingScalar T> [[nodiscard]] Tensor<T> operator+(T s, Tensor<T> const& x) { return x + s; }

template <FloatingScalar T> [[nodiscard]] Tensor<T> operator-(Tensor<T> const& x, T s) {
    return tensor::details::applyUnary(x, [s](T v) { return v - s; });
}
template <FloatingScalar T> [[nodiscard]] Tensor<T> operator-(T s, Tensor<T> const& x) {
    return tensor::details::applyUnary(x, [s](T v) { return s - v; });
}

template <FloatingScalar T> [[nodiscard]] Tensor<T> operator*(Tensor<T> const& x, T s) {
    return tensor::details::applyUnary(x, [s](T v) { return v * s; });
}
template <FloatingScalar T> [[nodiscard]] Tensor<T> operator*(T s, Tensor<T> const& x) { return x * s; }

template <FloatingScalar T> [[nodiscard]] Tensor<T> operator/(Tensor<T> const& x, T s) {
    return tensor::details::applyUnary(x, [s](T v) { return v / s; });
}
template <FloatingScalar T> [[nodiscard]] Tensor<T> operator/(T s, Tensor<T> const& x) {
    return tensor::details::applyUnary(x, [s](T v) { return s / v; });
}

// ============================================================================
// Arbitrary-Axis & Full-Tensor Reductions
// ============================================================================

template <FloatingScalar T> [[nodiscard]] Tensor<T> sum(Tensor<T> const& x) {
    if (x.empty()) {
        return Tensor<T>::scalar(T{0});
    }
    const auto cx = x.contiguous();
    const T total =
        Eigen::Map<Eigen::Array<T, Eigen::Dynamic, 1> const>(cx.data(), static_cast<Eigen::Index>(cx.numel())).sum();
    return Tensor<T>::scalar(total);
}

template <FloatingScalar T> [[nodiscard]] Tensor<T> sum(Tensor<T> const& x, std::ptrdiff_t axis, bool keepdim = false) {
    const std::size_t ax = tensor::details::normalizeAxis(axis, x.rank());
    const Shape outShape = tensor::details::reducedShape(x.shape(), ax, keepdim);
    auto vals = tensor::details::reduceAlongAxisValues<T, T>(
        x, ax, [](T const* base, std::ptrdiff_t off, std::size_t len, std::ptrdiff_t stride) {
            T acc{0};
            for (std::size_t i = 0; i < len; ++i) {
                acc += base[off + static_cast<std::ptrdiff_t>(i) * stride];
            }
            return acc;
        });
    return Tensor<T>::fromVector(std::move(vals), outShape);
}

template <FloatingScalar T>
[[nodiscard]] Tensor<T> sum(Tensor<T> const& x, std::span<std::ptrdiff_t const> axes, bool keepdim = false) {
    if (axes.empty()) {
        return x.clone();
    }
    std::vector<std::size_t> normAxes;
    normAxes.reserve(axes.size());
    std::vector<bool> seen(x.rank(), false);
    for (std::ptrdiff_t a : axes) {
        const std::size_t na = tensor::details::normalizeAxis(a, x.rank());
        if (seen[na]) {
            throw std::invalid_argument("sum received duplicate reduction axis");
        }
        seen[na] = true;
        normAxes.push_back(na);
    }
    // Reduce from highest axis to lowest so remaining axis indices remain stable.
    std::ranges::sort(normAxes, std::greater<>{});
    Tensor<T> cur = x;
    for (std::size_t na : normAxes) {
        cur = sum(cur, static_cast<std::ptrdiff_t>(na), keepdim);
    }
    return cur;
}

template <FloatingScalar T>
[[nodiscard]] Tensor<T> sum(Tensor<T> const& x, std::initializer_list<std::ptrdiff_t> axes, bool keepdim = false) {
    const std::vector<std::ptrdiff_t> vec(axes);
    return sum(x, std::span<std::ptrdiff_t const>(vec), keepdim);
}

template <FloatingScalar T> [[nodiscard]] Tensor<T> mean(Tensor<T> const& x) {
    if (x.empty()) {
        throw std::invalid_argument("mean requires a non-empty tensor");
    }
    return Tensor<T>::scalar(sum(x).item() / static_cast<T>(x.numel()));
}

template <FloatingScalar T>
[[nodiscard]] Tensor<T> mean(Tensor<T> const& x, std::ptrdiff_t axis, bool keepdim = false) {
    const std::size_t ax = tensor::details::normalizeAxis(axis, x.rank());
    const std::size_t len = x.shape()[ax];
    if (len == 0) {
        throw std::invalid_argument("mean cannot reduce over a zero-length axis");
    }
    return sum(x, axis, keepdim) / static_cast<T>(len);
}

template <FloatingScalar T>
[[nodiscard]] Tensor<T> mean(Tensor<T> const& x, std::span<std::ptrdiff_t const> axes, bool keepdim = false) {
    if (axes.empty()) {
        return x.clone();
    }
    Shape reducedDims;
    reducedDims.reserve(axes.size());
    std::vector<bool> seen(x.rank(), false);
    for (std::ptrdiff_t a : axes) {
        const std::size_t na = tensor::details::normalizeAxis(a, x.rank());
        if (seen[na]) {
            throw std::invalid_argument("mean received duplicate reduction axis");
        }
        seen[na] = true;
        if (x.shape()[na] == 0) {
            throw std::invalid_argument("mean cannot reduce over a zero-length axis");
        }
        reducedDims.push_back(x.shape()[na]);
    }
    const std::size_t denom = tensor::details::checkedProduct(reducedDims);
    return sum(x, axes, keepdim) / static_cast<T>(denom);
}

template <FloatingScalar T>
[[nodiscard]] Tensor<T> mean(Tensor<T> const& x, std::initializer_list<std::ptrdiff_t> axes, bool keepdim = false) {
    const std::vector<std::ptrdiff_t> vec(axes);
    return mean(x, std::span<std::ptrdiff_t const>(vec), keepdim);
}

template <FloatingScalar T> [[nodiscard]] Tensor<T> max(Tensor<T> const& x) {
    if (x.empty()) {
        throw std::invalid_argument("max requires a non-empty tensor");
    }
    const auto cx = x.contiguous();
    T const* ptr = cx.data();
    T best = ptr[0];
    for (std::size_t i = 1; i < cx.numel(); ++i) {
        best = tensor::details::nanPropagatingMax(best, ptr[i]);
    }
    return Tensor<T>::scalar(best);
}

template <FloatingScalar T> [[nodiscard]] Tensor<T> max(Tensor<T> const& x, std::ptrdiff_t axis, bool keepdim = false) {
    const std::size_t ax = tensor::details::normalizeAxis(axis, x.rank());
    if (x.shape()[ax] == 0) {
        throw std::invalid_argument("max cannot reduce over a zero-length axis");
    }
    const Shape outShape = tensor::details::reducedShape(x.shape(), ax, keepdim);
    auto vals = tensor::details::reduceAlongAxisValues<T, T>(
        x, ax, [](T const* base, std::ptrdiff_t off, std::size_t len, std::ptrdiff_t stride) {
            T best = base[off];
            for (std::size_t i = 1; i < len; ++i) {
                best = tensor::details::nanPropagatingMax(best, base[off + static_cast<std::ptrdiff_t>(i) * stride]);
            }
            return best;
        });
    return Tensor<T>::fromVector(std::move(vals), outShape);
}

template <FloatingScalar T> [[nodiscard]] Tensor<T> min(Tensor<T> const& x) {
    if (x.empty()) {
        throw std::invalid_argument("min requires a non-empty tensor");
    }
    const auto cx = x.contiguous();
    T const* ptr = cx.data();
    T best = ptr[0];
    for (std::size_t i = 1; i < cx.numel(); ++i) {
        best = tensor::details::nanPropagatingMin(best, ptr[i]);
    }
    return Tensor<T>::scalar(best);
}

template <FloatingScalar T> [[nodiscard]] Tensor<T> min(Tensor<T> const& x, std::ptrdiff_t axis, bool keepdim = false) {
    const std::size_t ax = tensor::details::normalizeAxis(axis, x.rank());
    if (x.shape()[ax] == 0) {
        throw std::invalid_argument("min cannot reduce over a zero-length axis");
    }
    const Shape outShape = tensor::details::reducedShape(x.shape(), ax, keepdim);
    auto vals = tensor::details::reduceAlongAxisValues<T, T>(
        x, ax, [](T const* base, std::ptrdiff_t off, std::size_t len, std::ptrdiff_t stride) {
            T best = base[off];
            for (std::size_t i = 1; i < len; ++i) {
                best = tensor::details::nanPropagatingMin(best, base[off + static_cast<std::ptrdiff_t>(i) * stride]);
            }
            return best;
        });
    return Tensor<T>::fromVector(std::move(vals), outShape);
}

template <FloatingScalar T, std::same_as<bool> BoolType = bool>
[[nodiscard]] Tensor<T> var(Tensor<T> const& x, BoolType unbiased = false) {
    if (x.empty() || (unbiased && x.numel() < 2)) {
        throw std::invalid_argument("var requires sufficient elements for requested degrees of freedom");
    }
    const auto cx = x.contiguous();
    const auto m = tensor::details::computeSliceMoments(cx.data(), 0, cx.numel(), 1, unbiased);
    return Tensor<T>::scalar(tensor::details::momentsToVar(m));
}

template <FloatingScalar T, std::integral AxisInt>
    requires(!std::same_as<AxisInt, bool>)
[[nodiscard]] Tensor<T> var(Tensor<T> const& x, AxisInt axis, bool unbiased = false, bool keepdim = false) {
    const std::size_t ax = tensor::details::normalizeAxis(static_cast<std::ptrdiff_t>(axis), x.rank());
    const std::size_t len = x.shape()[ax];
    if (len == 0 || (unbiased && len < 2)) {
        throw std::invalid_argument("var requires sufficient axis length for requested degrees of freedom");
    }
    const Shape outShape = tensor::details::reducedShape(x.shape(), ax, keepdim);
    auto vals = tensor::details::reduceAlongAxisValues<T, T>(
        x, ax, [unbiased](T const* base, std::ptrdiff_t off, std::size_t n, std::ptrdiff_t stride) {
            return tensor::details::momentsToVar(tensor::details::computeSliceMoments(base, off, n, stride, unbiased));
        });
    return Tensor<T>::fromVector(std::move(vals), outShape);
}

template <FloatingScalar T, std::same_as<bool> BoolType = bool>
[[nodiscard]] Tensor<T> stdDev(Tensor<T> const& x, BoolType unbiased = false) {
    if (x.empty() || (unbiased && x.numel() < 2)) {
        throw std::invalid_argument("stdDev requires sufficient elements for requested degrees of freedom");
    }
    const auto cx = x.contiguous();
    const auto m = tensor::details::computeSliceMoments(cx.data(), 0, cx.numel(), 1, unbiased);
    return Tensor<T>::scalar(tensor::details::momentsToStdDev(m));
}

template <FloatingScalar T, std::integral AxisInt>
    requires(!std::same_as<AxisInt, bool>)
[[nodiscard]] Tensor<T> stdDev(Tensor<T> const& x, AxisInt axis, bool unbiased = false, bool keepdim = false) {
    const std::size_t ax = tensor::details::normalizeAxis(static_cast<std::ptrdiff_t>(axis), x.rank());
    const std::size_t len = x.shape()[ax];
    if (len == 0 || (unbiased && len < 2)) {
        throw std::invalid_argument("stdDev requires sufficient axis length for requested degrees of freedom");
    }
    const Shape outShape = tensor::details::reducedShape(x.shape(), ax, keepdim);
    auto vals = tensor::details::reduceAlongAxisValues<T, T>(
        x, ax, [unbiased](T const* base, std::ptrdiff_t off, std::size_t n, std::ptrdiff_t stride) {
            return tensor::details::momentsToStdDev(
                tensor::details::computeSliceMoments(base, off, n, stride, unbiased));
        });
    return Tensor<T>::fromVector(std::move(vals), outShape);
}

template <FloatingScalar T>
[[nodiscard]] IndexTensor argmax(Tensor<T> const& x, std::ptrdiff_t axis, bool keepdim = false) {
    const std::size_t ax = tensor::details::normalizeAxis(axis, x.rank());
    if (x.shape()[ax] == 0) {
        throw std::invalid_argument("argmax cannot reduce over a zero-length axis");
    }
    const Shape outShape = tensor::details::reducedShape(x.shape(), ax, keepdim);
    auto vals = tensor::details::reduceAlongAxisValues<T, std::size_t>(
        x, ax, [](T const* base, std::ptrdiff_t off, std::size_t len, std::ptrdiff_t stride) {
            std::size_t bestIdx = 0;
            T bestVal = base[off];
            for (std::size_t i = 1; i < len; ++i) {
                const T v = base[off + static_cast<std::ptrdiff_t>(i) * stride];
                if (v > bestVal) {
                    bestVal = v;
                    bestIdx = i;
                }
            }
            return bestIdx;
        });
    return IndexTensor{outShape, std::move(vals)};
}

// ============================================================================
// Axis-Generalized Softmax & LogSoftmax
// ============================================================================

template <FloatingScalar T> [[nodiscard]] Tensor<T> logSoftmax(Tensor<T> const& x, std::ptrdiff_t axis = -1) {
    const std::size_t ax = tensor::details::normalizeAxis(axis, x.rank());
    const std::size_t axisLen = x.shape()[ax];
    if (axisLen == 0) {
        throw std::invalid_argument("logSoftmax cannot operate on a zero-length axis");
    }
    Tensor<T> out(x.shape());
    if (out.empty()) {
        return out;
    }

    Shape outerShape;
    Strides srcOuterStrides;
    Strides dstOuterStrides;
    outerShape.reserve(x.rank() - 1);
    srcOuterStrides.reserve(x.rank() - 1);
    dstOuterStrides.reserve(x.rank() - 1);
    for (std::size_t i = 0; i < x.rank(); ++i) {
        if (i != ax) {
            outerShape.push_back(x.shape()[i]);
            srcOuterStrides.push_back(x.strides()[i]);
            dstOuterStrides.push_back(out.strides()[i]);
        }
    }

    const std::ptrdiff_t srcAxisStride = x.strides()[ax];
    const std::ptrdiff_t dstAxisStride = out.strides()[ax];
    T const* srcBase = x.constStorage()->data();
    T* dstBase = out.data();

    auto processSlice = [&](std::ptrdiff_t srcOff, std::ptrdiff_t dstOff) {
        T maxVal = srcBase[srcOff];
        for (std::size_t i = 1; i < axisLen; ++i) {
            maxVal = std::max(maxVal, srcBase[srcOff + static_cast<std::ptrdiff_t>(i) * srcAxisStride]);
        }
        T sumExp{0};
        for (std::size_t i = 0; i < axisLen; ++i) {
            sumExp += std::exp(srcBase[srcOff + static_cast<std::ptrdiff_t>(i) * srcAxisStride] - maxVal);
        }
        const T lse = maxVal + std::log(sumExp);
        for (std::size_t i = 0; i < axisLen; ++i) {
            const auto si = static_cast<std::ptrdiff_t>(i);
            dstBase[dstOff + si * dstAxisStride] = srcBase[srcOff + si * srcAxisStride] - lse;
        }
    };

    const std::size_t outerCount = tensor::details::checkedProduct(outerShape);
    if (outerShape.empty()) {
        processSlice(static_cast<std::ptrdiff_t>(x.offset()), 0);
        return out;
    }
    std::vector<std::size_t> coord(outerShape.size(), 0);
    auto srcOff = static_cast<std::ptrdiff_t>(x.offset());
    std::ptrdiff_t dstOff = 0;
    for (std::size_t idx = 0; idx < outerCount; ++idx) {
        processSlice(srcOff, dstOff);
        (void)tensor::details::advanceCoord2(coord, outerShape, srcOuterStrides, srcOff, dstOuterStrides, dstOff);
    }
    return out;
}

template <FloatingScalar T> [[nodiscard]] Tensor<T> softmax(Tensor<T> const& x, std::ptrdiff_t axis = -1) {
    return exp(logSoftmax(x, axis));
}

// ============================================================================
// Batched Matrix Multiplication (Eigen BLAS/SIMD Backed)
// ============================================================================

template <FloatingScalar T> [[nodiscard]] Tensor<T> matmul(Tensor<T> const& a, Tensor<T> const& b) {
    if (a.rank() == 0 || b.rank() == 0) {
        throw std::invalid_argument("matmul does not accept 0-D scalar tensors");
    }

    // Fast path: 1D @ 1D dot product -> 0-D scalar.
    if (a.rank() == 1 && b.rank() == 1) {
        if (a.shape()[0] != b.shape()[0]) {
            throw std::invalid_argument("matmul 1-D dot dimension mismatch");
        }
        if (a.empty()) {
            return Tensor<T>::scalar(T{0});
        }
        const auto ca = a.contiguous();
        const auto cb = b.contiguous();
        const auto n = static_cast<Eigen::Index>(ca.numel());
        const T dotVal = Eigen::Map<Eigen::Matrix<T, Eigen::Dynamic, 1> const>(ca.data(), n)
                             .dot(Eigen::Map<Eigen::Matrix<T, Eigen::Dynamic, 1> const>(cb.data(), n));
        return Tensor<T>::scalar(dotVal);
    }

    // Fast path: 2D @ 2D matrix multiplication -> 2D.
    if (a.rank() == 2 && b.rank() == 2) {
        const std::size_t m = a.shape()[0];
        const std::size_t k = a.shape()[1];
        if (b.shape()[0] != k) {
            throw std::invalid_argument("matmul inner dimension mismatch: " + std::to_string(k) + " vs " +
                                        std::to_string(b.shape()[0]));
        }
        const std::size_t n = b.shape()[1];
        Tensor<T> out(Shape{m, n}, T{0});
        if (!out.empty() && k > 0) {
            tensor::details::gemm2D(a.constStorage()->data(), static_cast<std::ptrdiff_t>(a.offset()), a.strides()[0],
                                    a.strides()[1], b.constStorage()->data(), static_cast<std::ptrdiff_t>(b.offset()),
                                    b.strides()[0], b.strides()[1], out.data(), m, k, n);
        }
        return out;
    }

    // General N-D batched matmul with 1-D promotion and batch broadcasting.
    const bool squeezeLeft = (a.rank() == 1);
    const bool squeezeRight = (b.rank() == 1);
    const Tensor<T> aPromoted = squeezeLeft ? a.unsqueeze(0) : a;
    const Tensor<T> bPromoted = squeezeRight ? b.unsqueeze(-1) : b;

    const std::size_t aRank = aPromoted.rank();
    const std::size_t bRank = bPromoted.rank();
    const std::size_t m = aPromoted.shape()[aRank - 2];
    const std::size_t k = aPromoted.shape()[aRank - 1];
    if (bPromoted.shape()[bRank - 2] != k) {
        throw std::invalid_argument("matmul inner dimension mismatch: " + std::to_string(k) + " vs " +
                                    std::to_string(bPromoted.shape()[bRank - 2]));
    }
    const std::size_t n = bPromoted.shape()[bRank - 1];

    Shape aBatch(aPromoted.shape().begin(), aPromoted.shape().end() - 2);
    Shape bBatch(bPromoted.shape().begin(), bPromoted.shape().end() - 2);
    const Shape batchShape = broadcastShapes(aBatch, bBatch);

    Shape aTarget = batchShape;
    aTarget.push_back(m);
    aTarget.push_back(k);
    Shape bTarget = batchShape;
    bTarget.push_back(k);
    bTarget.push_back(n);

    const Tensor<T> aView = aPromoted.broadcastTo(aTarget);
    const Tensor<T> bView = bPromoted.broadcastTo(bTarget);

    Shape outShape = batchShape;
    outShape.push_back(m);
    outShape.push_back(n);
    Tensor<T> out(outShape, T{0});

    const std::size_t batchCount = tensor::details::checkedProduct(batchShape);
    if (!out.empty() && batchCount > 0 && k > 0) {
        const std::size_t outRank = outShape.size();
        const std::ptrdiff_t aRs = aView.strides()[outRank - 2];
        const std::ptrdiff_t aCs = aView.strides()[outRank - 1];
        const std::ptrdiff_t bRs = bView.strides()[outRank - 2];
        const std::ptrdiff_t bCs = bView.strides()[outRank - 1];
        const std::size_t matStrideOut = m * n;

        if (batchShape.empty()) {
            tensor::details::gemm2D(aView.constStorage()->data(), static_cast<std::ptrdiff_t>(aView.offset()), aRs, aCs,
                                    bView.constStorage()->data(), static_cast<std::ptrdiff_t>(bView.offset()), bRs, bCs,
                                    out.data(), m, k, n);
        } else {
            Strides aBatchStrides(aView.strides().begin(), aView.strides().end() - 2);
            Strides bBatchStrides(bView.strides().begin(), bView.strides().end() - 2);
            std::vector<std::size_t> coord(batchShape.size(), 0);
            auto offA = static_cast<std::ptrdiff_t>(aView.offset());
            auto offB = static_cast<std::ptrdiff_t>(bView.offset());
            T const* baseA = aView.constStorage()->data();
            T const* baseB = bView.constStorage()->data();
            T* outBase = out.data();

            for (std::size_t batchIdx = 0; batchIdx < batchCount; ++batchIdx) {
                tensor::details::gemm2D(baseA, offA, aRs, aCs, baseB, offB, bRs, bCs, outBase + batchIdx * matStrideOut,
                                        m, k, n);
                (void)tensor::details::advanceCoord2(coord, batchShape, aBatchStrides, offA, bBatchStrides, offB);
            }
        }
    }

    if (squeezeRight) {
        out = out.squeeze(-1);
    }
    if (squeezeLeft) {
        out = out.squeeze(squeezeRight ? -1 : -2);
    }
    return out;
}

// ============================================================================
// Concatenation & Stacking
// ============================================================================

template <FloatingScalar T>
[[nodiscard]] Tensor<T> concat(std::span<Tensor<T> const> tensors, std::ptrdiff_t axis = 0) {
    if (tensors.empty()) {
        throw std::invalid_argument("concat requires at least one tensor");
    }
    const std::size_t r = tensors.front().rank();
    const std::size_t ax = tensor::details::normalizeAxis(axis, r);
    Shape outShape = tensors.front().shape();
    outShape[ax] = 0;

    for (Tensor<T> const& t : tensors) {
        if (t.rank() != r) {
            throw std::invalid_argument("concat requires all tensors to have identical rank");
        }
        for (std::size_t i = 0; i < r; ++i) {
            if (i != ax && t.shape()[i] != outShape[i]) {
                throw std::invalid_argument("concat shape mismatch on non-concat axis " + std::to_string(i));
            }
        }
        if (t.shape()[ax] > static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max()) - outShape[ax]) {
            throw std::overflow_error("concat axis dimension overflow");
        }
        outShape[ax] += t.shape()[ax];
    }

    Tensor<T> out(outShape);
    if (out.empty()) {
        return out;
    }

    // Outer = product of dims before ax; inner = product of dims after ax.
    std::size_t outerCount = 1;
    for (std::size_t i = 0; i < ax; ++i) {
        outerCount *= outShape[i];
    }
    std::size_t innerCount = 1;
    for (std::size_t i = ax + 1; i < r; ++i) {
        innerCount *= outShape[i];
    }

    T* dst = out.data();
    const std::size_t dstBlockStride = outShape[ax] * innerCount;
    std::size_t axisOffset = 0;
    for (Tensor<T> const& t : tensors) {
        const std::size_t tAxisDim = t.shape()[ax];
        if (tAxisDim == 0) {
            continue;
        }
        const auto ct = t.contiguous();
        T const* src = ct.data();
        const std::size_t srcChunk = tAxisDim * innerCount;
        for (std::size_t o = 0; o < outerCount; ++o) {
            std::copy_n(src + o * srcChunk, srcChunk, dst + o * dstBlockStride + axisOffset * innerCount);
        }
        axisOffset += tAxisDim;
    }
    return out;
}

template <FloatingScalar T>
[[nodiscard]] Tensor<T> concat(std::initializer_list<Tensor<T>> tensors, std::ptrdiff_t axis = 0) {
    const std::vector<Tensor<T>> vec(tensors);
    return concat(std::span<Tensor<T> const>(vec), axis);
}

template <FloatingScalar T> [[nodiscard]] Tensor<T> stack(std::span<Tensor<T> const> tensors, std::ptrdiff_t axis = 0) {
    if (tensors.empty()) {
        throw std::invalid_argument("stack requires at least one tensor");
    }
    const Shape& refShape = tensors.front().shape();
    const std::size_t ax = tensor::details::normalizeInsertAxis(axis, refShape.size());
    std::vector<Tensor<T>> expanded;
    expanded.reserve(tensors.size());
    for (Tensor<T> const& t : tensors) {
        if (t.shape() != refShape) {
            throw std::invalid_argument("stack requires all tensors to have identical shape");
        }
        expanded.push_back(t.unsqueeze(static_cast<std::ptrdiff_t>(ax)));
    }
    return concat(std::span<Tensor<T> const>(expanded), static_cast<std::ptrdiff_t>(ax));
}

template <FloatingScalar T>
[[nodiscard]] Tensor<T> stack(std::initializer_list<Tensor<T>> tensors, std::ptrdiff_t axis = 0) {
    const std::vector<Tensor<T>> vec(tensors);
    return stack(std::span<Tensor<T> const>(vec), axis);
}

} // namespace nnet
