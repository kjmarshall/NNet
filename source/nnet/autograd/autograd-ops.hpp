#pragma once

#include "autograd/variable.hpp"
#include "tensor/einsum.hpp"
#include "tensor/im2col.hpp"
#include "tensor/tensor-ops.hpp"
#include "tensor/tensor.hpp"
#include "utils/concepts.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <numbers>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace nnet::autograd {

// Forward declarations for mutually recursive higher-order VJPs.
template <FloatingScalar T> [[nodiscard]] Variable<T> add(Variable<T> const& a, Variable<T> const& b);
template <FloatingScalar T> [[nodiscard]] Variable<T> sub(Variable<T> const& a, Variable<T> const& b);
template <FloatingScalar T> [[nodiscard]] Variable<T> mul(Variable<T> const& a, Variable<T> const& b);
template <FloatingScalar T> [[nodiscard]] Variable<T> div(Variable<T> const& a, Variable<T> const& b);
template <FloatingScalar T> [[nodiscard]] Variable<T> neg(Variable<T> const& x);
template <FloatingScalar T> [[nodiscard]] Variable<T> exp(Variable<T> const& x);
template <FloatingScalar T> [[nodiscard]] Variable<T> log(Variable<T> const& x);
template <FloatingScalar T> [[nodiscard]] Variable<T> sqrt(Variable<T> const& x);
template <FloatingScalar T> [[nodiscard]] Variable<T> square(Variable<T> const& x);
template <FloatingScalar T> [[nodiscard]] Variable<T> pow(Variable<T> const& x, T exponent);
template <FloatingScalar T> [[nodiscard]] Variable<T> pow(Variable<T> const& a, Variable<T> const& b);
template <FloatingScalar T> [[nodiscard]] Variable<T> sin(Variable<T> const& x);
template <FloatingScalar T> [[nodiscard]] Variable<T> cos(Variable<T> const& x);
template <FloatingScalar T> [[nodiscard]] Variable<T> tanh(Variable<T> const& x);
template <FloatingScalar T> [[nodiscard]] Variable<T> sigmoid(Variable<T> const& x);
template <FloatingScalar T> [[nodiscard]] Variable<T> erf(Variable<T> const& x);
template <FloatingScalar T> [[nodiscard]] Variable<T> softmax(Variable<T> const& x, std::ptrdiff_t axis = -1);
template <FloatingScalar T> [[nodiscard]] Variable<T> logSoftmax(Variable<T> const& x, std::ptrdiff_t axis = -1);
template <FloatingScalar T> [[nodiscard]] Variable<T> sum(Variable<T> const& x);
template <FloatingScalar T>
[[nodiscard]] Variable<T> sum(Variable<T> const& x, std::ptrdiff_t axis, bool keepdim = false);
template <FloatingScalar T>
[[nodiscard]] Variable<T> sum(Variable<T> const& x, std::span<std::ptrdiff_t const> axes, bool keepdim = false);
template <FloatingScalar T> [[nodiscard]] Variable<T> mean(Variable<T> const& x);
template <FloatingScalar T>
[[nodiscard]] Variable<T> mean(Variable<T> const& x, std::ptrdiff_t axis, bool keepdim = false);
template <FloatingScalar T> [[nodiscard]] Variable<T> reshape(Variable<T> const& x, std::span<std::size_t const> shape);
template <FloatingScalar T> [[nodiscard]] Variable<T> permute(Variable<T> const& x, std::span<std::size_t const> axes);
template <FloatingScalar T>
[[nodiscard]] Variable<T> transpose(Variable<T> const& x, std::ptrdiff_t axis0, std::ptrdiff_t axis1);
template <FloatingScalar T> [[nodiscard]] Variable<T> matrixTranspose(Variable<T> const& x);
template <FloatingScalar T> [[nodiscard]] Variable<T> squeeze(Variable<T> const& x, std::ptrdiff_t axis);
template <FloatingScalar T> [[nodiscard]] Variable<T> unsqueeze(Variable<T> const& x, std::ptrdiff_t axis);
template <FloatingScalar T> [[nodiscard]] Variable<T> broadcastTo(Variable<T> const& x, Shape const& targetShape);
template <FloatingScalar T> [[nodiscard]] Variable<T> slice(Variable<T> const& x, std::span<Slice const> slices);
template <FloatingScalar T>
[[nodiscard]] Variable<T> select(Variable<T> const& x, std::ptrdiff_t axis, std::ptrdiff_t index);
template <FloatingScalar T> [[nodiscard]] Variable<T> matmul(Variable<T> const& a, Variable<T> const& b);
template <FloatingScalar T> [[nodiscard]] Variable<T> im2col(Variable<T> const& input, Conv2DParams const& params);
template <FloatingScalar T>
[[nodiscard]] Variable<T> col2im(Variable<T> const& cols, std::size_t inH, std::size_t inW, Conv2DParams const& params);
template <FloatingScalar T> [[nodiscard]] Variable<T> reduceToShape(Variable<T> const& grad, Shape const& targetShape);

template <FloatingScalar T> [[nodiscard]] Variable<T> operator+(Variable<T> const& a, Variable<T> const& b) {
    return add(a, b);
}
template <FloatingScalar T> [[nodiscard]] Variable<T> operator-(Variable<T> const& a, Variable<T> const& b) {
    return sub(a, b);
}
template <FloatingScalar T> [[nodiscard]] Variable<T> operator*(Variable<T> const& a, Variable<T> const& b) {
    return mul(a, b);
}
template <FloatingScalar T> [[nodiscard]] Variable<T> operator/(Variable<T> const& a, Variable<T> const& b) {
    return div(a, b);
}
template <FloatingScalar T> [[nodiscard]] Variable<T> operator-(Variable<T> const& x) { return neg(x); }

template <FloatingScalar T> [[nodiscard]] Variable<T> operator+(Variable<T> const& x, T s) {
    return add(x, Variable<T>::scalar(s));
}
template <FloatingScalar T> [[nodiscard]] Variable<T> operator+(T s, Variable<T> const& x) {
    return add(Variable<T>::scalar(s), x);
}
template <FloatingScalar T> [[nodiscard]] Variable<T> operator-(Variable<T> const& x, T s) {
    return sub(x, Variable<T>::scalar(s));
}
template <FloatingScalar T> [[nodiscard]] Variable<T> operator-(T s, Variable<T> const& x) {
    return sub(Variable<T>::scalar(s), x);
}
template <FloatingScalar T> [[nodiscard]] Variable<T> operator*(Variable<T> const& x, T s) {
    return mul(x, Variable<T>::scalar(s));
}
template <FloatingScalar T> [[nodiscard]] Variable<T> operator*(T s, Variable<T> const& x) {
    return mul(Variable<T>::scalar(s), x);
}
template <FloatingScalar T> [[nodiscard]] Variable<T> operator/(Variable<T> const& x, T s) {
    return div(x, Variable<T>::scalar(s));
}
template <FloatingScalar T> [[nodiscard]] Variable<T> operator/(T s, Variable<T> const& x) {
    return div(Variable<T>::scalar(s), x);
}

namespace details {

/// Copies all elements from `src` into a non-overlapping mutable view `dstView` (same shape).
template <FloatingScalar T> void copyIntoView(Tensor<T> const& src, Tensor<T>& dstView) {
    if (src.shape() != dstView.shape()) {
        throw std::invalid_argument("copyIntoView shape mismatch");
    }
    if (src.empty()) {
        return;
    }
    if (src.rank() == 0) {
        (*dstView.storage())[dstView.offset()] = src.item();
        return;
    }
    std::vector<std::size_t> coord(src.rank(), 0);
    auto offSrc = static_cast<std::ptrdiff_t>(src.offset());
    auto offDst = static_cast<std::ptrdiff_t>(dstView.offset());
    T const* srcBase = src.constStorage()->data();
    T* dstBase = dstView.storage()->data();
    for (std::size_t i = 0; i < src.numel(); ++i) {
        dstBase[offDst] = srcBase[offSrc];
        (void)nnet::tensor::details::advanceCoord2(coord, src.shape(), src.strides(), offSrc, dstView.strides(),
                                                   offDst);
    }
}

/// Evaluates a predicate over two tensors broadcasted to `outShape`, returning a flat 0/1 mask and anyTrue flag.
template <FloatingScalar T, typename Pred>
[[nodiscard]] std::pair<std::shared_ptr<std::vector<std::uint8_t> const>, bool>
buildBinaryPredicateMask(Tensor<T> const& a, Tensor<T> const& b, Shape const& outShape, Pred&& pred) {
    const Tensor<T> aView = a.broadcastTo(outShape);
    const Tensor<T> bView = b.broadcastTo(outShape);
    const std::size_t n = aView.numel();
    auto mask = std::make_shared<std::vector<std::uint8_t>>(n, 0U);
    bool anyTrue = false;
    if (n == 0) {
        return {std::move(mask), false};
    }
    if (outShape.empty()) {
        const bool flag = pred(aView.item(), bView.item());
        (*mask)[0] = flag ? 1U : 0U;
        return {std::move(mask), flag};
    }
    std::vector<std::size_t> coord(outShape.size(), 0);
    auto offA = static_cast<std::ptrdiff_t>(aView.offset());
    auto offB = static_cast<std::ptrdiff_t>(bView.offset());
    T const* baseA = aView.constStorage()->data();
    T const* baseB = bView.constStorage()->data();
    for (std::size_t i = 0; i < n; ++i) {
        if (pred(baseA[offA], baseB[offB])) {
            (*mask)[i] = 1U;
            anyTrue = true;
        }
        (void)nnet::tensor::details::advanceCoord2(coord, outShape, aView.strides(), offA, bView.strides(), offB);
    }
    return {std::move(mask), anyTrue};
}

/**
 * Higher-order differentiable elementwise branch selection (double-where safe: never multiplies by 0,
 * so unselected inf/NaN entries cannot contaminate selected gradients).
 */
template <FloatingScalar T>
[[nodiscard]] Variable<T> selectWhere(std::shared_ptr<std::vector<std::uint8_t> const> cond, Shape const& shape,
                                      Variable<T> const& onTrue, Variable<T> const& onFalse) {
    const Tensor<T> trueView = onTrue.data().broadcastTo(shape);
    const Tensor<T> falseView = onFalse.data().broadcastTo(shape);
    const std::size_t n = trueView.numel();
    if (cond->size() != n) {
        throw std::invalid_argument("selectWhere condition mask size does not match shape numel");
    }

    Tensor<T> outData(shape, T{0});
    if (n > 0) {
        if (shape.empty()) {
            outData.data()[0] = ((*cond)[0] != 0U) ? trueView.item() : falseView.item();
        } else {
            std::vector<std::size_t> coord(shape.size(), 0);
            auto offT = static_cast<std::ptrdiff_t>(trueView.offset());
            auto offF = static_cast<std::ptrdiff_t>(falseView.offset());
            T const* baseT = trueView.constStorage()->data();
            T const* baseF = falseView.constStorage()->data();
            T* outPtr = outData.data();
            for (std::size_t i = 0; i < n; ++i) {
                outPtr[i] = ((*cond)[i] != 0U) ? baseT[offT] : baseF[offF];
                (void)nnet::tensor::details::advanceCoord2(coord, shape, trueView.strides(), offT, falseView.strides(),
                                                           offF);
            }
        }
    }

    const Shape trueShape = onTrue.shape();
    const Shape falseShape = onFalse.shape();
    const bool trueReq = onTrue.requiresGrad();
    const bool falseReq = onFalse.requiresGrad();
    return applyCustomOp<T>(
        "SelectWhere", {onTrue, onFalse}, std::move(outData),
        [cond = std::move(cond), shape, trueShape, falseShape, trueReq,
         falseReq](Variable<T> const& gradOut) -> std::vector<Variable<T>> {
            Variable<T> gradTrue;
            Variable<T> gradFalse;
            if (trueReq) {
                gradTrue = reduceToShape(selectWhere(cond, shape, gradOut, Variable<T>::zeros(shape)), trueShape);
            }
            if (falseReq) {
                gradFalse = reduceToShape(selectWhere(cond, shape, Variable<T>::zeros(shape), gradOut), falseShape);
            }
            return {std::move(gradTrue), std::move(gradFalse)};
        });
}

/// Differentiable adjoint of `slice(x, slices)`: embeds `gradOut` into a zero tensor of `targetShape`.
template <FloatingScalar T>
[[nodiscard]] Variable<T> sliceScatter(Variable<T> const& src, Shape const& targetShape,
                                       std::vector<Slice> const& slices) {
    Tensor<T> outData = Tensor<T>::zeros(targetShape);
    Tensor<T> dstView = outData.slice(std::span<Slice const>(slices));
    copyIntoView(src.data(), dstView);
    return applyCustomOp<T>("SliceScatter", {src}, std::move(outData),
                            [slices](Variable<T> const& gradOut) -> std::vector<Variable<T>> {
                                return {slice(gradOut, std::span<Slice const>(slices))};
                            });
}

/// Differentiable adjoint of `select(x, axis, index)`.
template <FloatingScalar T>
[[nodiscard]] Variable<T> selectScatter(Variable<T> const& src, Shape const& targetShape, std::ptrdiff_t axis,
                                        std::ptrdiff_t index) {
    Tensor<T> outData = Tensor<T>::zeros(targetShape);
    Tensor<T> dstView = outData.select(axis, index);
    copyIntoView(src.data(), dstView);
    return applyCustomOp<T>("SelectScatter", {src}, std::move(outData),
                            [axis, index](Variable<T> const& gradOut) -> std::vector<Variable<T>> {
                                return {select(gradOut, axis, index)};
                            });
}

/// Forward declaration for mutually dual diagonal extraction / scattering used by differentiable einsum.
template <FloatingScalar T>
[[nodiscard]] Variable<T> scatterDiagonalVar(Variable<T> const& diagGrad, Shape const& targetShape,
                                             std::vector<nnet::tensor::details::EinsumLabel> const& expandedLabels);

template <FloatingScalar T>
[[nodiscard]] std::pair<Variable<T>, std::vector<nnet::tensor::details::EinsumLabel>>
collapseDiagonalVar(Variable<T> const& x, std::vector<nnet::tensor::details::EinsumLabel> const& expandedLabels) {
    auto [diagData, uniqueLbls] = nnet::tensor::details::collapseDuplicateLabels(x.data(), expandedLabels);
    if (uniqueLbls.size() == expandedLabels.size()) {
        return {isGradEnabled() ? x : x.detach(), std::move(uniqueLbls)};
    }
    const Shape origShape = x.shape();
    Variable<T> node =
        applyCustomOp<T>("CollapseDiagonal", {x}, std::move(diagData),
                         [origShape, expandedLabels](Variable<T> const& gradOut) -> std::vector<Variable<T>> {
                             return {scatterDiagonalVar(gradOut, origShape, expandedLabels)};
                         });
    return {std::move(node), std::move(uniqueLbls)};
}

template <FloatingScalar T>
[[nodiscard]] Variable<T> scatterDiagonalVar(Variable<T> const& diagGrad, Shape const& targetShape,
                                             std::vector<nnet::tensor::details::EinsumLabel> const& expandedLabels) {
    Tensor<T> outData = Tensor<T>::zeros(targetShape);
    auto [diagView, uniqueLbls] = nnet::tensor::details::collapseDuplicateLabels(outData, expandedLabels);
    (void)uniqueLbls;
    copyIntoView(diagGrad.data(), diagView);
    return applyCustomOp<T>("ScatterDiagonal", {diagGrad}, std::move(outData),
                            [expandedLabels](Variable<T> const& gradOut) -> std::vector<Variable<T>> {
                                return {collapseDiagonalVar(gradOut, expandedLabels).first};
                            });
}

/// Differentiable general contraction on unique-label Variables (VJP expressed via recursive calls to itself).
template <FloatingScalar T>
[[nodiscard]] Variable<T>
contractLabeledVariables(std::vector<Variable<T>> const& workVars,
                         std::vector<std::vector<nnet::tensor::details::EinsumLabel>> const& workLabels,
                         std::vector<nnet::tensor::details::EinsumLabel> const& outLabels,
                         std::map<nnet::tensor::details::EinsumLabel, std::size_t> const& labelDims) {
    using EinsumLabel = nnet::tensor::details::EinsumLabel;

    std::vector<Tensor<T>> workData;
    workData.reserve(workVars.size());
    for (auto const& v : workVars) {
        workData.push_back(v.data());
    }

    Tensor<T> outData =
        nnet::tensor::details::contractLabeledTensors(std::move(workData), workLabels, outLabels, labelDims);

    return applyCustomOp<T>(
        "EinsumContract", workVars, std::move(outData),
        [workVars, workLabels, outLabels, labelDims](Variable<T> const& gradOut) -> std::vector<Variable<T>> {
            std::vector<Variable<T>> grads(workVars.size());
            for (std::size_t k = 0; k < workVars.size(); ++k) {
                if (!workVars[k].requiresGrad()) {
                    continue;
                }
                std::vector<Variable<T>> adjVars;
                std::vector<std::vector<EinsumLabel>> adjLabels;
                adjVars.reserve(workVars.size());
                adjLabels.reserve(workVars.size());
                adjVars.push_back(gradOut);
                adjLabels.push_back(outLabels);
                for (std::size_t j = 0; j < workVars.size(); ++j) {
                    if (j != k) {
                        adjVars.push_back(workVars[j]);
                        adjLabels.push_back(workLabels[j]);
                    }
                }

                // Partition workLabels[k] into labels present in adjoint inputs vs summed-out-only labels.
                std::vector<EinsumLabel> presentTarget;
                std::vector<EinsumLabel> missingTarget;
                for (EinsumLabel lbl : workLabels[k]) {
                    bool found = false;
                    for (auto const& al : adjLabels) {
                        if (std::ranges::find(al, lbl) != al.end()) {
                            found = true;
                            break;
                        }
                    }
                    if (found) {
                        presentTarget.push_back(lbl);
                    } else {
                        missingTarget.push_back(lbl);
                    }
                }

                Variable<T> gk = contractLabeledVariables(adjVars, adjLabels, presentTarget, labelDims);
                if (!missingTarget.empty()) {
                    std::vector<EinsumLabel> curLabels = presentTarget;
                    for (EinsumLabel ml : missingTarget) {
                        gk = unsqueeze(gk, static_cast<std::ptrdiff_t>(curLabels.size()));
                        curLabels.push_back(ml);
                    }
                    // Permute curLabels to match workLabels[k] order, then broadcast singleton missing dims.
                    std::vector<std::size_t> perm;
                    perm.reserve(workLabels[k].size());
                    for (EinsumLabel tgt : workLabels[k]) {
                        const auto it = std::ranges::find(curLabels, tgt);
                        perm.push_back(static_cast<std::size_t>(it - curLabels.begin()));
                    }
                    gk = permute(gk, std::span<std::size_t const>(perm));
                    gk = broadcastTo(gk, workVars[k].shape());
                }
                grads[k] = std::move(gk);
            }
            return grads;
        });
}

/// Shared implementation for elementwise maximum / minimum with tie splitting and explicit NaN propagation.
template <FloatingScalar T, bool IsMax>
[[nodiscard]] Variable<T> binaryExtremum(Variable<T> const& a, Variable<T> const& b) {
    Tensor<T> outData = IsMax ? nnet::maximum(a.data(), b.data()) : nnet::minimum(a.data(), b.data());
    if (!isGradEnabled() || (!a.requiresGrad() && !b.requiresGrad())) {
        return Variable<T>::constant(std::move(outData));
    }
    const Shape aShape = a.shape();
    const Shape bShape = b.shape();
    const bool aReq = a.requiresGrad();
    const bool bReq = b.requiresGrad();
    Tensor<T> maskA = nnet::tensor::details::applyBinary(a.data(), b.data(), [](T x, T y) {
        if (std::isnan(x) || std::isnan(y)) {
            return std::numeric_limits<T>::quiet_NaN();
        }
        if constexpr (IsMax) {
            return (x > y) ? T{1} : ((x < y) ? T{0} : static_cast<T>(0.5));
        } else {
            return (x < y) ? T{1} : ((x > y) ? T{0} : static_cast<T>(0.5));
        }
    });
    Tensor<T> maskB = nnet::sub(Tensor<T>::ones(maskA.shape()), maskA);
    return applyCustomOp<T>(
        IsMax ? "Maximum" : "Minimum", {a, b}, std::move(outData),
        [maskA = std::move(maskA), maskB = std::move(maskB), aShape, bShape, aReq,
         bReq](Variable<T> const& gradOut) -> std::vector<Variable<T>> {
            return {aReq ? reduceToShape(mul(gradOut, Variable<T>::constant(maskA)), aShape) : Variable<T>{},
                    bReq ? reduceToShape(mul(gradOut, Variable<T>::constant(maskB)), bShape) : Variable<T>{}};
        });
}

/// Shared implementation for full-tensor max / min reductions with tie splitting and NaN propagation.
template <FloatingScalar T, bool IsMax> [[nodiscard]] Variable<T> extremumAll(Variable<T> const& x) {
    Tensor<T> outData = IsMax ? nnet::max(x.data()) : nnet::min(x.data());
    if (!isGradEnabled() || !x.requiresGrad()) {
        return Variable<T>::constant(std::move(outData));
    }
    const T extVal = outData.item();
    Tensor<T> mask;
    if (std::isnan(extVal)) {
        mask = nnet::tensor::details::applyUnary(
            x.data(), [](T v) { return std::isnan(v) ? std::numeric_limits<T>::quiet_NaN() : T{0}; });
    } else {
        mask = nnet::tensor::details::applyUnary(x.data(), [extVal](T v) { return (v == extVal) ? T{1} : T{0}; });
        const T tieCount = nnet::sum(mask).item();
        if (tieCount > T{0}) {
            mask = nnet::div(mask, Tensor<T>::scalar(tieCount));
        }
    }
    return applyCustomOp<T>(IsMax ? "MaxAll" : "MinAll", {x}, std::move(outData),
                            [mask = std::move(mask)](Variable<T> const& gradOut) -> std::vector<Variable<T>> {
                                return {mul(broadcastTo(gradOut, mask.shape()), Variable<T>::constant(mask))};
                            });
}

/// Shared implementation for axis max / min reductions with tie splitting and per-slice NaN propagation.
template <FloatingScalar T, bool IsMax>
[[nodiscard]] Variable<T> extremumAxis(Variable<T> const& x, std::ptrdiff_t axis, bool keepdim) {
    const std::size_t normAx = nnet::tensor::details::normalizeAxis(axis, x.rank());
    Tensor<T> outData = IsMax ? nnet::max(x.data(), axis, keepdim) : nnet::min(x.data(), axis, keepdim);
    if (!isGradEnabled() || !x.requiresGrad()) {
        return Variable<T>::constant(std::move(outData));
    }
    const Tensor<T> extKeep = keepdim ? outData : outData.unsqueeze(static_cast<std::ptrdiff_t>(normAx));
    const Tensor<T> hits = nnet::tensor::details::applyBinary(
        x.data(), extKeep, [](T v, T m) { return (!std::isnan(m) && v == m) ? T{1} : T{0}; });
    const Tensor<T> tieCounts = nnet::sum(hits, static_cast<std::ptrdiff_t>(normAx), /*keepdim=*/true);
    const Tensor<T> normMask =
        nnet::tensor::details::applyBinary(hits, tieCounts, [](T h, T c) { return (c > T{0}) ? (h / c) : T{0}; });
    const Tensor<T> nanMask = nnet::tensor::details::applyBinary(x.data(), extKeep, [](T v, T m) {
        return (std::isnan(m) && std::isnan(v)) ? std::numeric_limits<T>::quiet_NaN() : T{0};
    });
    Tensor<T> mask = nnet::add(normMask, nanMask);
    return applyCustomOp<T>(
        IsMax ? "MaxAxis" : "MinAxis", {x}, std::move(outData),
        [mask = std::move(mask), normAx, keepdim](Variable<T> const& gradOut) -> std::vector<Variable<T>> {
            Variable<T> g = keepdim ? gradOut : unsqueeze(gradOut, static_cast<std::ptrdiff_t>(normAx));
            return {mul(broadcastTo(g, mask.shape()), Variable<T>::constant(mask))};
        });
}

} // namespace details

// ============================================================================
// Broadcast Reduction (Adjoint of Broadcasting)
// ============================================================================

/// Differentiably sums out broadcasted leading and singleton axes so `grad` matches `targetShape`.
template <FloatingScalar T> [[nodiscard]] Variable<T> reduceToShape(Variable<T> const& grad, Shape const& targetShape) {
    if (grad.shape() == targetShape) {
        return isGradEnabled() ? grad : grad.detach();
    }
    if (grad.rank() < targetShape.size()) {
        throw std::invalid_argument("reduceToShape: gradient rank is smaller than targetShape rank");
    }

    Variable<T> cur = grad;
    const std::size_t leadDims = cur.rank() - targetShape.size();
    if (leadDims > 0) {
        std::vector<std::ptrdiff_t> leadAxes(leadDims);
        for (std::size_t i = 0; i < leadDims; ++i) {
            leadAxes[i] = static_cast<std::ptrdiff_t>(i);
        }
        cur = sum(cur, std::span<std::ptrdiff_t const>(leadAxes), /*keepdim=*/false);
    }

    std::vector<std::ptrdiff_t> keepAxes;
    for (std::size_t i = 0; i < targetShape.size(); ++i) {
        if (targetShape[i] == 1 && cur.shape()[i] != 1) {
            keepAxes.push_back(static_cast<std::ptrdiff_t>(i));
        } else if (cur.shape()[i] != targetShape[i]) {
            throw std::invalid_argument("reduceToShape: incompatible gradient and target shapes");
        }
    }
    if (!keepAxes.empty()) {
        cur = sum(cur, std::span<std::ptrdiff_t const>(keepAxes), /*keepdim=*/true);
    }
    return cur;
}

// ============================================================================
// Elementwise Binary Operations (Broadcasted, Higher-Order Differentiable)
// ============================================================================

template <FloatingScalar T> [[nodiscard]] Variable<T> add(Variable<T> const& a, Variable<T> const& b) {
    Tensor<T> outData = nnet::add(a.data(), b.data());
    const Shape aShape = a.shape();
    const Shape bShape = b.shape();
    const bool aReq = a.requiresGrad();
    const bool bReq = b.requiresGrad();
    return applyCustomOp<T>("Add", {a, b}, std::move(outData),
                            [aShape, bShape, aReq, bReq](Variable<T> const& gradOut) -> std::vector<Variable<T>> {
                                return {aReq ? reduceToShape(gradOut, aShape) : Variable<T>{},
                                        bReq ? reduceToShape(gradOut, bShape) : Variable<T>{}};
                            });
}

template <FloatingScalar T> [[nodiscard]] Variable<T> sub(Variable<T> const& a, Variable<T> const& b) {
    Tensor<T> outData = nnet::sub(a.data(), b.data());
    const Shape aShape = a.shape();
    const Shape bShape = b.shape();
    const bool aReq = a.requiresGrad();
    const bool bReq = b.requiresGrad();
    return applyCustomOp<T>("Sub", {a, b}, std::move(outData),
                            [aShape, bShape, aReq, bReq](Variable<T> const& gradOut) -> std::vector<Variable<T>> {
                                return {aReq ? reduceToShape(gradOut, aShape) : Variable<T>{},
                                        bReq ? reduceToShape(neg(gradOut), bShape) : Variable<T>{}};
                            });
}

template <FloatingScalar T> [[nodiscard]] Variable<T> mul(Variable<T> const& a, Variable<T> const& b) {
    Tensor<T> outData = nnet::mul(a.data(), b.data());
    const Shape aShape = a.shape();
    const Shape bShape = b.shape();
    const bool aReq = a.requiresGrad();
    const bool bReq = b.requiresGrad();
    return applyCustomOp<T>("Mul", {a, b}, std::move(outData),
                            [a, b, aShape, bShape, aReq, bReq](Variable<T> const& gradOut) -> std::vector<Variable<T>> {
                                return {aReq ? reduceToShape(mul(gradOut, b), aShape) : Variable<T>{},
                                        bReq ? reduceToShape(mul(gradOut, a), bShape) : Variable<T>{}};
                            });
}

template <FloatingScalar T> [[nodiscard]] Variable<T> div(Variable<T> const& a, Variable<T> const& b) {
    Tensor<T> outData = nnet::div(a.data(), b.data());
    const Shape aShape = a.shape();
    const Shape bShape = b.shape();
    const bool aReq = a.requiresGrad();
    const bool bReq = b.requiresGrad();
    return applyCustomOp<T>("Div", {a, b}, std::move(outData),
                            [a, b, aShape, bShape, aReq, bReq](Variable<T> const& gradOut) -> std::vector<Variable<T>> {
                                Variable<T> gradA;
                                Variable<T> gradB;
                                if (aReq) {
                                    gradA = reduceToShape(div(gradOut, b), aShape);
                                }
                                if (bReq) {
                                    gradB = reduceToShape(neg(div(mul(gradOut, a), square(b))), bShape);
                                }
                                return {std::move(gradA), std::move(gradB)};
                            });
}

template <FloatingScalar T> [[nodiscard]] Variable<T> maximum(Variable<T> const& a, Variable<T> const& b) {
    return details::binaryExtremum<T, true>(a, b);
}

template <FloatingScalar T> [[nodiscard]] Variable<T> minimum(Variable<T> const& a, Variable<T> const& b) {
    return details::binaryExtremum<T, false>(a, b);
}

template <FloatingScalar T> [[nodiscard]] Variable<T> pow(Variable<T> const& x, T exponent) {
    Tensor<T> outData = nnet::pow(x.data(), exponent);
    return applyCustomOp<T>("PowScalar", {x}, std::move(outData),
                            [x, exponent](Variable<T> const& gradOut) -> std::vector<Variable<T>> {
                                if (exponent == T{0}) {
                                    return {Variable<T>::zeros(x.shape())};
                                }
                                if (exponent == T{1}) {
                                    return {gradOut};
                                }
                                if (exponent == T{2}) {
                                    return {mul(gradOut, mul(x, Variable<T>::scalar(T{2})))};
                                }
                                return {mul(gradOut, mul(Variable<T>::scalar(exponent), pow(x, exponent - T{1})))};
                            });
}

template <FloatingScalar T> [[nodiscard]] Variable<T> pow(Variable<T> const& a, Variable<T> const& b) {
    Tensor<T> outData = nnet::pow(a.data(), b.data());
    if (!isGradEnabled() || (!a.requiresGrad() && !b.requiresGrad())) {
        return Variable<T>::constant(std::move(outData));
    }
    const Shape aShape = a.shape();
    const Shape bShape = b.shape();
    const Shape outShape = outData.shape();
    const bool aReq = a.requiresGrad();
    const bool bReq = b.requiresGrad();
    Tensor<T> savedOut = outData;
    return applyCustomOp<T>(
        "Pow", {a, b}, std::move(outData),
        [a, b, aShape, bShape, outShape, aReq, bReq,
         savedOut = std::move(savedOut)](Variable<T> const& gradOut) -> std::vector<Variable<T>> {
            Variable<T> gradA;
            Variable<T> gradB;
            if (aReq) {
                auto [bZeroMask, anyBZero] = details::buildBinaryPredicateMask(
                    a.data(), b.data(), outShape, [](T /*av*/, T bv) { return bv == T{0}; });
                if (!anyBZero) {
                    gradA = reduceToShape(mul(gradOut, mul(b, pow(a, sub(b, Variable<T>::scalar(T{1}))))), aShape);
                } else {
                    const Variable<T> onesVar = Variable<T>::ones(outShape);
                    const Variable<T> aSafe = details::selectWhere(bZeroMask, outShape, onesVar, a);
                    const Variable<T> bSafe = details::selectWhere(bZeroMask, outShape, onesVar, b);
                    const Variable<T> rawGradA = mul(b, pow(aSafe, sub(bSafe, Variable<T>::scalar(T{1}))));
                    const Variable<T> safeGradA =
                        details::selectWhere(bZeroMask, outShape, Variable<T>::zeros(outShape), rawGradA);
                    gradA = reduceToShape(mul(gradOut, safeGradA), aShape);
                }
            }
            if (bReq) {
                const Variable<T> yVar = isGradEnabled() ? pow(a, b) : Variable<T>::constant(savedOut);
                auto [zeroMask, anyZeroBasePosExp] = details::buildBinaryPredicateMask(
                    a.data(), b.data(), outShape, [](T av, T bv) { return av == T{0} && bv > T{0}; });
                if (!anyZeroBasePosExp) {
                    gradB = reduceToShape(mul(gradOut, mul(yVar, log(a))), bShape);
                } else {
                    const Variable<T> aSafe = details::selectWhere(zeroMask, outShape, Variable<T>::ones(outShape), a);
                    const Variable<T> rawGradB = mul(yVar, log(aSafe));
                    const Variable<T> safeGradB =
                        details::selectWhere(zeroMask, outShape, Variable<T>::zeros(outShape), rawGradB);
                    gradB = reduceToShape(mul(gradOut, safeGradB), bShape);
                }
            }
            return {std::move(gradA), std::move(gradB)};
        });
}

// ============================================================================
// Elementwise Unary Math & Activations (Zero Reference Cycles, Higher-Order Safe)
// ============================================================================

template <FloatingScalar T> [[nodiscard]] Variable<T> neg(Variable<T> const& x) {
    Tensor<T> outData = nnet::neg(x.data());
    return applyCustomOp<T>("Neg", {x}, std::move(outData),
                            [](Variable<T> const& gradOut) -> std::vector<Variable<T>> { return {neg(gradOut)}; });
}

template <FloatingScalar T> [[nodiscard]] Variable<T> abs(Variable<T> const& x) {
    Tensor<T> outData = nnet::abs(x.data());
    if (!isGradEnabled() || !x.requiresGrad()) {
        return Variable<T>::constant(std::move(outData));
    }
    Tensor<T> signMask = nnet::tensor::details::applyUnary(x.data(), [](T v) {
        if (std::isnan(v)) {
            return std::numeric_limits<T>::quiet_NaN();
        }
        return (v > T{0}) ? T{1} : ((v < T{0}) ? T{-1} : T{0});
    });
    return applyCustomOp<T>("Abs", {x}, std::move(outData),
                            [signMask = std::move(signMask)](Variable<T> const& gradOut) -> std::vector<Variable<T>> {
                                return {mul(gradOut, Variable<T>::constant(signMask))};
                            });
}

template <FloatingScalar T> [[nodiscard]] Variable<T> exp(Variable<T> const& x) {
    Tensor<T> outData = nnet::exp(x.data());
    if (!isGradEnabled() || !x.requiresGrad()) {
        return Variable<T>::constant(std::move(outData));
    }
    Tensor<T> savedOut = outData;
    return applyCustomOp<T>(
        "Exp", {x}, std::move(outData),
        [x, savedOut = std::move(savedOut)](Variable<T> const& gradOut) -> std::vector<Variable<T>> {
            const Variable<T> y = isGradEnabled() ? exp(x) : Variable<T>::constant(savedOut);
            return {mul(gradOut, y)};
        });
}

template <FloatingScalar T> [[nodiscard]] Variable<T> log(Variable<T> const& x) {
    Tensor<T> outData = nnet::log(x.data());
    return applyCustomOp<T>("Log", {x}, std::move(outData),
                            [x](Variable<T> const& gradOut) -> std::vector<Variable<T>> { return {div(gradOut, x)}; });
}

template <FloatingScalar T> [[nodiscard]] Variable<T> sqrt(Variable<T> const& x) {
    Tensor<T> outData = nnet::sqrt(x.data());
    if (!isGradEnabled() || !x.requiresGrad()) {
        return Variable<T>::constant(std::move(outData));
    }
    Tensor<T> savedOut = outData;
    return applyCustomOp<T>(
        "Sqrt", {x}, std::move(outData),
        [x, savedOut = std::move(savedOut)](Variable<T> const& gradOut) -> std::vector<Variable<T>> {
            const Variable<T> y = isGradEnabled() ? sqrt(x) : Variable<T>::constant(savedOut);
            return {div(gradOut, mul(Variable<T>::scalar(T{2}), y))};
        });
}

template <FloatingScalar T> [[nodiscard]] Variable<T> square(Variable<T> const& x) {
    Tensor<T> outData = nnet::square(x.data());
    return applyCustomOp<T>("Square", {x}, std::move(outData),
                            [x](Variable<T> const& gradOut) -> std::vector<Variable<T>> {
                                return {mul(gradOut, mul(Variable<T>::scalar(T{2}), x))};
                            });
}

template <FloatingScalar T> [[nodiscard]] Variable<T> sin(Variable<T> const& x) {
    Tensor<T> outData = nnet::sin(x.data());
    return applyCustomOp<T>(
        "Sin", {x}, std::move(outData),
        [x](Variable<T> const& gradOut) -> std::vector<Variable<T>> { return {mul(gradOut, cos(x))}; });
}

template <FloatingScalar T> [[nodiscard]] Variable<T> cos(Variable<T> const& x) {
    Tensor<T> outData = nnet::cos(x.data());
    return applyCustomOp<T>(
        "Cos", {x}, std::move(outData),
        [x](Variable<T> const& gradOut) -> std::vector<Variable<T>> { return {mul(gradOut, neg(sin(x)))}; });
}

template <FloatingScalar T> [[nodiscard]] Variable<T> tanh(Variable<T> const& x) {
    Tensor<T> outData = nnet::tanh(x.data());
    if (!isGradEnabled() || !x.requiresGrad()) {
        return Variable<T>::constant(std::move(outData));
    }
    Tensor<T> savedOut = outData;
    return applyCustomOp<T>(
        "Tanh", {x}, std::move(outData),
        [x, savedOut = std::move(savedOut)](Variable<T> const& gradOut) -> std::vector<Variable<T>> {
            const Variable<T> y = isGradEnabled() ? tanh(x) : Variable<T>::constant(savedOut);
            return {mul(gradOut, sub(Variable<T>::scalar(T{1}), square(y)))};
        });
}

template <FloatingScalar T> [[nodiscard]] Variable<T> sigmoid(Variable<T> const& x) {
    Tensor<T> outData = nnet::sigmoid(x.data());
    if (!isGradEnabled() || !x.requiresGrad()) {
        return Variable<T>::constant(std::move(outData));
    }
    Tensor<T> savedOut = outData;
    return applyCustomOp<T>(
        "Sigmoid", {x}, std::move(outData),
        [x, savedOut = std::move(savedOut)](Variable<T> const& gradOut) -> std::vector<Variable<T>> {
            const Variable<T> y = isGradEnabled() ? sigmoid(x) : Variable<T>::constant(savedOut);
            return {mul(gradOut, mul(y, sub(Variable<T>::scalar(T{1}), y)))};
        });
}

template <FloatingScalar T> [[nodiscard]] Variable<T> erf(Variable<T> const& x) {
    Tensor<T> outData = nnet::tensor::details::applyUnary(x.data(), [](T v) { return std::erf(v); });
    return applyCustomOp<T>("Erf", {x}, std::move(outData),
                            [x](Variable<T> const& gradOut) -> std::vector<Variable<T>> {
                                constexpr T twoOverSqrtPi = static_cast<T>(2.0) * std::numbers::inv_sqrtpi_v<T>;
                                return {mul(gradOut, mul(Variable<T>::scalar(twoOverSqrtPi), exp(neg(square(x)))))};
                            });
}

template <FloatingScalar T> [[nodiscard]] Variable<T> relu(Variable<T> const& x) {
    Tensor<T> outData = nnet::relu(x.data());
    if (!isGradEnabled() || !x.requiresGrad()) {
        return Variable<T>::constant(std::move(outData));
    }
    Tensor<T> mask = nnet::tensor::details::applyUnary(x.data(), [](T v) {
        if (std::isnan(v)) {
            return std::numeric_limits<T>::quiet_NaN();
        }
        return (v > T{0}) ? T{1} : T{0};
    });
    return applyCustomOp<T>("ReLU", {x}, std::move(outData),
                            [mask = std::move(mask)](Variable<T> const& gradOut) -> std::vector<Variable<T>> {
                                return {mul(gradOut, Variable<T>::constant(mask))};
                            });
}

template <FloatingScalar T> [[nodiscard]] Variable<T> silu(Variable<T> const& x) {
    Tensor<T> outData = nnet::silu(x.data());
    return applyCustomOp<T>(
        "SiLU", {x}, std::move(outData), [x](Variable<T> const& gradOut) -> std::vector<Variable<T>> {
            const Variable<T> sig = sigmoid(x);
            const Variable<T> dSilu =
                mul(sig, add(Variable<T>::scalar(T{1}), mul(x, sub(Variable<T>::scalar(T{1}), sig))));
            return {mul(gradOut, dSilu)};
        });
}

template <FloatingScalar T> [[nodiscard]] Variable<T> gelu(Variable<T> const& x) {
    Tensor<T> outData = nnet::gelu(x.data());
    return applyCustomOp<T>(
        "GELU", {x}, std::move(outData), [x](Variable<T> const& gradOut) -> std::vector<Variable<T>> {
            constexpr T invSqrt2 = T{1} / std::numbers::sqrt2_v<T>;
            constexpr T invSqrt2Pi = std::numbers::inv_sqrtpi_v<T> * invSqrt2;
            const Variable<T> cdf = mul(Variable<T>::scalar(static_cast<T>(0.5)),
                                        add(Variable<T>::scalar(T{1}), erf(mul(x, Variable<T>::scalar(invSqrt2)))));
            const Variable<T> pdf =
                mul(Variable<T>::scalar(invSqrt2Pi), exp(mul(Variable<T>::scalar(static_cast<T>(-0.5)), square(x))));
            return {mul(gradOut, add(cdf, mul(x, pdf)))};
        });
}

template <FloatingScalar T> [[nodiscard]] Variable<T> clamp(Variable<T> const& x, T minVal, T maxVal) {
    Tensor<T> outData = nnet::clamp(x.data(), minVal, maxVal);
    if (!isGradEnabled() || !x.requiresGrad()) {
        return Variable<T>::constant(std::move(outData));
    }
    Tensor<T> mask = nnet::tensor::details::applyUnary(x.data(), [minVal, maxVal](T v) {
        if (std::isnan(v)) {
            return std::numeric_limits<T>::quiet_NaN();
        }
        return (v >= minVal && v <= maxVal) ? T{1} : T{0};
    });
    return applyCustomOp<T>("Clamp", {x}, std::move(outData),
                            [mask = std::move(mask)](Variable<T> const& gradOut) -> std::vector<Variable<T>> {
                                return {mul(gradOut, Variable<T>::constant(mask))};
                            });
}

// ============================================================================
// Views, Reshapes, Slicing, Concatenation & Stacking
// ============================================================================

template <FloatingScalar T>
[[nodiscard]] Variable<T> reshape(Variable<T> const& x, std::span<std::size_t const> newShape) {
    Tensor<T> outData = x.data().reshape(newShape);
    const Shape origShape = x.shape();
    return applyCustomOp<T>("Reshape", {x}, std::move(outData),
                            [origShape](Variable<T> const& gradOut) -> std::vector<Variable<T>> {
                                return {reshape(gradOut, std::span<std::size_t const>(origShape))};
                            });
}

template <FloatingScalar T>
[[nodiscard]] Variable<T> reshape(Variable<T> const& x, std::initializer_list<ReshapeDim> spec) {
    std::vector<std::ptrdiff_t> vec;
    vec.reserve(spec.size());
    for (ReshapeDim d : spec) {
        vec.push_back(d.value);
    }
    const Shape target = nnet::tensor::details::resolveReshapeSpec(vec, x.numel());
    return reshape(x, std::span<std::size_t const>(target));
}

template <FloatingScalar T>
[[nodiscard]] Variable<T> view(Variable<T> const& x, std::span<std::size_t const> newShape) {
    Tensor<T> outData = x.data().view(newShape);
    const Shape origShape = x.shape();
    return applyCustomOp<T>("View", {x}, std::move(outData),
                            [origShape](Variable<T> const& gradOut) -> std::vector<Variable<T>> {
                                return {reshape(gradOut, std::span<std::size_t const>(origShape))};
                            });
}

template <FloatingScalar T>
[[nodiscard]] Variable<T> view(Variable<T> const& x, std::initializer_list<ReshapeDim> spec) {
    std::vector<std::ptrdiff_t> vec;
    vec.reserve(spec.size());
    for (ReshapeDim d : spec) {
        vec.push_back(d.value);
    }
    const Shape target = nnet::tensor::details::resolveReshapeSpec(vec, x.numel());
    return view(x, std::span<std::size_t const>(target));
}

template <FloatingScalar T>
[[nodiscard]] Variable<T> flatten(Variable<T> const& x, std::ptrdiff_t startAxis = 0, std::ptrdiff_t endAxis = -1) {
    Tensor<T> outData = x.data().flatten(startAxis, endAxis);
    const Shape origShape = x.shape();
    return applyCustomOp<T>("Flatten", {x}, std::move(outData),
                            [origShape](Variable<T> const& gradOut) -> std::vector<Variable<T>> {
                                return {reshape(gradOut, std::span<std::size_t const>(origShape))};
                            });
}

template <FloatingScalar T> [[nodiscard]] Variable<T> permute(Variable<T> const& x, std::span<std::size_t const> axes) {
    Tensor<T> outData = x.data().permute(axes);
    if (!isGradEnabled() || !x.requiresGrad()) {
        return Variable<T>::constant(std::move(outData));
    }
    std::vector<std::size_t> invAxes(axes.size());
    for (std::size_t i = 0; i < axes.size(); ++i) {
        invAxes[axes[i]] = i;
    }
    return applyCustomOp<T>("Permute", {x}, std::move(outData),
                            [invAxes = std::move(invAxes)](Variable<T> const& gradOut) -> std::vector<Variable<T>> {
                                return {permute(gradOut, std::span<std::size_t const>(invAxes))};
                            });
}

template <FloatingScalar T>
[[nodiscard]] Variable<T> permute(Variable<T> const& x, std::initializer_list<std::size_t> axes) {
    const std::vector<std::size_t> vec(axes);
    return permute(x, std::span<std::size_t const>(vec));
}

template <FloatingScalar T>
[[nodiscard]] Variable<T> transpose(Variable<T> const& x, std::ptrdiff_t axis0, std::ptrdiff_t axis1) {
    Tensor<T> outData = x.data().transpose(axis0, axis1);
    return applyCustomOp<T>("Transpose", {x}, std::move(outData),
                            [axis0, axis1](Variable<T> const& gradOut) -> std::vector<Variable<T>> {
                                return {transpose(gradOut, axis0, axis1)};
                            });
}

template <FloatingScalar T> [[nodiscard]] Variable<T> matrixTranspose(Variable<T> const& x) {
    if (x.rank() < 2) {
        throw std::invalid_argument("autograd::matrixTranspose requires rank >= 2");
    }
    return transpose(x, -2, -1);
}

template <FloatingScalar T> [[nodiscard]] Variable<T> squeeze(Variable<T> const& x) {
    Tensor<T> outData = x.data().squeeze();
    const Shape origShape = x.shape();
    return applyCustomOp<T>("SqueezeAll", {x}, std::move(outData),
                            [origShape](Variable<T> const& gradOut) -> std::vector<Variable<T>> {
                                return {reshape(gradOut, std::span<std::size_t const>(origShape))};
                            });
}

template <FloatingScalar T> [[nodiscard]] Variable<T> squeeze(Variable<T> const& x, std::ptrdiff_t axis) {
    Tensor<T> outData = x.data().squeeze(axis);
    const std::size_t normAx = nnet::tensor::details::normalizeAxis(axis, x.rank());
    return applyCustomOp<T>("Squeeze", {x}, std::move(outData),
                            [normAx](Variable<T> const& gradOut) -> std::vector<Variable<T>> {
                                return {unsqueeze(gradOut, static_cast<std::ptrdiff_t>(normAx))};
                            });
}

template <FloatingScalar T> [[nodiscard]] Variable<T> unsqueeze(Variable<T> const& x, std::ptrdiff_t axis) {
    Tensor<T> outData = x.data().unsqueeze(axis);
    const std::size_t normAx = nnet::tensor::details::normalizeInsertAxis(axis, x.rank());
    return applyCustomOp<T>("Unsqueeze", {x}, std::move(outData),
                            [normAx](Variable<T> const& gradOut) -> std::vector<Variable<T>> {
                                return {squeeze(gradOut, static_cast<std::ptrdiff_t>(normAx))};
                            });
}

template <FloatingScalar T> [[nodiscard]] Variable<T> broadcastTo(Variable<T> const& x, Shape const& targetShape) {
    Tensor<T> outData = x.data().broadcastTo(targetShape);
    const Shape origShape = x.shape();
    return applyCustomOp<T>("BroadcastTo", {x}, std::move(outData),
                            [origShape](Variable<T> const& gradOut) -> std::vector<Variable<T>> {
                                return {reduceToShape(gradOut, origShape)};
                            });
}

template <FloatingScalar T> [[nodiscard]] Variable<T> slice(Variable<T> const& x, std::span<Slice const> slices) {
    Tensor<T> outData = x.data().slice(slices);
    if (!isGradEnabled() || !x.requiresGrad()) {
        return Variable<T>::constant(std::move(outData));
    }
    const Shape origShape = x.shape();
    std::vector<Slice> savedSlices(slices.begin(), slices.end());
    return applyCustomOp<T>(
        "Slice", {x}, std::move(outData),
        [origShape, savedSlices = std::move(savedSlices)](Variable<T> const& gradOut) -> std::vector<Variable<T>> {
            return {details::sliceScatter(gradOut, origShape, savedSlices)};
        });
}

template <FloatingScalar T> [[nodiscard]] Variable<T> slice(Variable<T> const& x, std::initializer_list<Slice> slices) {
    const std::vector<Slice> vec(slices);
    return slice(x, std::span<Slice const>(vec));
}

template <FloatingScalar T>
[[nodiscard]] Variable<T> select(Variable<T> const& x, std::ptrdiff_t axis, std::ptrdiff_t index) {
    Tensor<T> outData = x.data().select(axis, index);
    const Shape origShape = x.shape();
    return applyCustomOp<T>("Select", {x}, std::move(outData),
                            [origShape, axis, index](Variable<T> const& gradOut) -> std::vector<Variable<T>> {
                                return {details::selectScatter(gradOut, origShape, axis, index)};
                            });
}

template <FloatingScalar T>
[[nodiscard]] Variable<T> concat(std::span<Variable<T> const> vars, std::ptrdiff_t axis = 0) {
    if (vars.empty()) {
        throw std::invalid_argument("autograd::concat requires at least one Variable");
    }
    std::vector<Tensor<T>> tensors;
    tensors.reserve(vars.size());
    bool anyReqGrad = false;
    for (auto const& v : vars) {
        tensors.push_back(v.data());
        anyReqGrad = anyReqGrad || v.requiresGrad();
    }
    Tensor<T> outData = nnet::concat(std::span<Tensor<T> const>(tensors), axis);
    if (!isGradEnabled() || !anyReqGrad) {
        return Variable<T>::constant(std::move(outData));
    }

    const std::size_t normAx = nnet::tensor::details::normalizeAxis(axis, vars.front().rank());
    std::vector<Variable<T>> inputs(vars.begin(), vars.end());
    std::vector<std::size_t> sizes;
    std::vector<bool> reqFlags;
    sizes.reserve(vars.size());
    reqFlags.reserve(vars.size());
    for (auto const& v : vars) {
        sizes.push_back(v.shape()[normAx]);
        reqFlags.push_back(v.requiresGrad());
    }
    return applyCustomOp<T>("Concat", std::move(inputs), std::move(outData),
                            [normAx, sizes = std::move(sizes),
                             reqFlags = std::move(reqFlags)](Variable<T> const& gradOut) -> std::vector<Variable<T>> {
                                std::vector<Variable<T>> grads;
                                grads.reserve(sizes.size());
                                std::ptrdiff_t pos = 0;
                                for (std::size_t i = 0; i < sizes.size(); ++i) {
                                    const std::size_t len = sizes[i];
                                    if (reqFlags[i]) {
                                        std::vector<Slice> sl(normAx + 1);
                                        sl[normAx] = Slice{pos, pos + static_cast<std::ptrdiff_t>(len), 1};
                                        grads.push_back(slice(gradOut, std::span<Slice const>(sl)));
                                    } else {
                                        grads.emplace_back();
                                    }
                                    pos += static_cast<std::ptrdiff_t>(len);
                                }
                                return grads;
                            });
}

template <FloatingScalar T>
[[nodiscard]] Variable<T> concat(std::vector<Variable<T>> const& vars, std::ptrdiff_t axis = 0) {
    return concat(std::span<Variable<T> const>(vars), axis);
}

template <FloatingScalar T>
[[nodiscard]] Variable<T> concat(std::initializer_list<Variable<T>> vars, std::ptrdiff_t axis = 0) {
    const std::vector<Variable<T>> vec(vars);
    return concat(std::span<Variable<T> const>(vec), axis);
}

template <FloatingScalar T>
[[nodiscard]] Variable<T> stack(std::span<Variable<T> const> vars, std::ptrdiff_t axis = 0) {
    if (vars.empty()) {
        throw std::invalid_argument("autograd::stack requires at least one Variable");
    }
    const Shape& refShape = vars.front().shape();
    const std::size_t normAx = nnet::tensor::details::normalizeInsertAxis(axis, refShape.size());
    std::vector<Variable<T>> expanded;
    expanded.reserve(vars.size());
    for (auto const& v : vars) {
        if (v.shape() != refShape) {
            throw std::invalid_argument("autograd::stack requires all Variables to have identical shape");
        }
        expanded.push_back(unsqueeze(v, static_cast<std::ptrdiff_t>(normAx)));
    }
    return concat(std::span<Variable<T> const>(expanded), static_cast<std::ptrdiff_t>(normAx));
}

template <FloatingScalar T>
[[nodiscard]] Variable<T> stack(std::vector<Variable<T>> const& vars, std::ptrdiff_t axis = 0) {
    return stack(std::span<Variable<T> const>(vars), axis);
}

template <FloatingScalar T>
[[nodiscard]] Variable<T> stack(std::initializer_list<Variable<T>> vars, std::ptrdiff_t axis = 0) {
    const std::vector<Variable<T>> vec(vars);
    return stack(std::span<Variable<T> const>(vec), axis);
}

// ============================================================================
// Arbitrary-Axis & Full-Tensor Reductions
// ============================================================================

template <FloatingScalar T> [[nodiscard]] Variable<T> sum(Variable<T> const& x) {
    Tensor<T> outData = nnet::sum(x.data());
    const Shape origShape = x.shape();
    return applyCustomOp<T>("SumAll", {x}, std::move(outData),
                            [origShape](Variable<T> const& gradOut) -> std::vector<Variable<T>> {
                                return {broadcastTo(gradOut, origShape)};
                            });
}

template <FloatingScalar T> [[nodiscard]] Variable<T> sum(Variable<T> const& x, std::ptrdiff_t axis, bool keepdim) {
    Tensor<T> outData = nnet::sum(x.data(), axis, keepdim);
    const Shape origShape = x.shape();
    const std::size_t normAx = nnet::tensor::details::normalizeAxis(axis, x.rank());
    return applyCustomOp<T>("SumAxis", {x}, std::move(outData),
                            [origShape, normAx, keepdim](Variable<T> const& gradOut) -> std::vector<Variable<T>> {
                                Variable<T> g =
                                    keepdim ? gradOut : unsqueeze(gradOut, static_cast<std::ptrdiff_t>(normAx));
                                return {broadcastTo(g, origShape)};
                            });
}

template <FloatingScalar T>
[[nodiscard]] Variable<T> sum(Variable<T> const& x, std::span<std::ptrdiff_t const> axes, bool keepdim) {
    (void)x.data();
    if (axes.empty()) {
        return isGradEnabled() ? x : x.detach();
    }
    std::vector<std::size_t> normAxes;
    normAxes.reserve(axes.size());
    std::vector<bool> seen(x.rank(), false);
    for (std::ptrdiff_t a : axes) {
        const std::size_t na = nnet::tensor::details::normalizeAxis(a, x.rank());
        if (seen[na]) {
            throw std::invalid_argument("autograd::sum received duplicate reduction axis");
        }
        seen[na] = true;
        normAxes.push_back(na);
    }
    std::ranges::sort(normAxes, std::greater<>{});
    Variable<T> cur = x;
    for (std::size_t na : normAxes) {
        cur = sum(cur, static_cast<std::ptrdiff_t>(na), keepdim);
    }
    return cur;
}

template <FloatingScalar T>
[[nodiscard]] Variable<T> sum(Variable<T> const& x, std::initializer_list<std::ptrdiff_t> axes, bool keepdim = false) {
    const std::vector<std::ptrdiff_t> vec(axes);
    return sum(x, std::span<std::ptrdiff_t const>(vec), keepdim);
}

template <FloatingScalar T> [[nodiscard]] Variable<T> mean(Variable<T> const& x) {
    if (x.empty()) {
        throw std::invalid_argument("autograd::mean requires a non-empty tensor");
    }
    return div(sum(x), Variable<T>::scalar(static_cast<T>(x.numel())));
}

template <FloatingScalar T> [[nodiscard]] Variable<T> mean(Variable<T> const& x, std::ptrdiff_t axis, bool keepdim) {
    const std::size_t ax = nnet::tensor::details::normalizeAxis(axis, x.rank());
    const std::size_t len = x.shape()[ax];
    if (len == 0) {
        throw std::invalid_argument("autograd::mean cannot reduce over a zero-length axis");
    }
    return div(sum(x, axis, keepdim), Variable<T>::scalar(static_cast<T>(len)));
}

template <FloatingScalar T>
[[nodiscard]] Variable<T> mean(Variable<T> const& x, std::span<std::ptrdiff_t const> axes, bool keepdim = false) {
    (void)x.data();
    if (axes.empty()) {
        return isGradEnabled() ? x : x.detach();
    }
    Shape reducedDims;
    reducedDims.reserve(axes.size());
    std::vector<bool> seen(x.rank(), false);
    for (std::ptrdiff_t a : axes) {
        const std::size_t na = nnet::tensor::details::normalizeAxis(a, x.rank());
        if (seen[na]) {
            throw std::invalid_argument("autograd::mean received duplicate reduction axis");
        }
        seen[na] = true;
        if (x.shape()[na] == 0) {
            throw std::invalid_argument("autograd::mean cannot reduce over a zero-length axis");
        }
        reducedDims.push_back(x.shape()[na]);
    }
    const std::size_t denom = nnet::tensor::details::checkedProduct(reducedDims);
    return div(sum(x, axes, keepdim), Variable<T>::scalar(static_cast<T>(denom)));
}

template <FloatingScalar T>
[[nodiscard]] Variable<T> mean(Variable<T> const& x, std::initializer_list<std::ptrdiff_t> axes, bool keepdim = false) {
    const std::vector<std::ptrdiff_t> vec(axes);
    return mean(x, std::span<std::ptrdiff_t const>(vec), keepdim);
}

template <FloatingScalar T> [[nodiscard]] Variable<T> max(Variable<T> const& x) {
    return details::extremumAll<T, true>(x);
}

template <FloatingScalar T>
[[nodiscard]] Variable<T> max(Variable<T> const& x, std::ptrdiff_t axis, bool keepdim = false) {
    return details::extremumAxis<T, true>(x, axis, keepdim);
}

template <FloatingScalar T> [[nodiscard]] Variable<T> min(Variable<T> const& x) {
    return details::extremumAll<T, false>(x);
}

template <FloatingScalar T>
[[nodiscard]] Variable<T> min(Variable<T> const& x, std::ptrdiff_t axis, bool keepdim = false) {
    return details::extremumAxis<T, false>(x, axis, keepdim);
}

template <FloatingScalar T, std::same_as<bool> BoolType = bool>
[[nodiscard]] Variable<T> var(Variable<T> const& x, BoolType unbiased = false) {
    Tensor<T> outData = nnet::var(x.data(), unbiased);
    const T denom = static_cast<T>(unbiased ? (x.numel() - 1) : x.numel());
    return applyCustomOp<T>(
        "VarAll", {x}, std::move(outData), [x, denom](Variable<T> const& gradOut) -> std::vector<Variable<T>> {
            const Variable<T> centered = sub(x, mean(x));
            return {mul(mul(broadcastTo(gradOut, x.shape()), Variable<T>::scalar(T{2} / denom)), centered)};
        });
}

template <FloatingScalar T, std::integral AxisInt>
    requires(!std::same_as<AxisInt, bool>)
[[nodiscard]] Variable<T> var(Variable<T> const& x, AxisInt axis, bool unbiased = false, bool keepdim = false) {
    const auto sAxis = static_cast<std::ptrdiff_t>(axis);
    const std::size_t normAx = nnet::tensor::details::normalizeAxis(sAxis, x.rank());
    Tensor<T> outData = nnet::var(x.data(), sAxis, unbiased, keepdim);
    const std::size_t len = x.shape()[normAx];
    const T denom = static_cast<T>(unbiased ? (len - 1) : len);
    return applyCustomOp<T>(
        "VarAxis", {x}, std::move(outData),
        [x, normAx, denom, keepdim](Variable<T> const& gradOut) -> std::vector<Variable<T>> {
            const Variable<T> g = keepdim ? gradOut : unsqueeze(gradOut, static_cast<std::ptrdiff_t>(normAx));
            const Variable<T> centered = sub(x, mean(x, static_cast<std::ptrdiff_t>(normAx), /*keepdim=*/true));
            return {mul(mul(broadcastTo(g, x.shape()), Variable<T>::scalar(T{2} / denom)), centered)};
        });
}

template <FloatingScalar T, std::same_as<bool> BoolType = bool>
[[nodiscard]] Variable<T> stdDev(Variable<T> const& x, BoolType unbiased = false) {
    return sqrt(var(x, unbiased));
}

template <FloatingScalar T, std::integral AxisInt>
    requires(!std::same_as<AxisInt, bool>)
[[nodiscard]] Variable<T> stdDev(Variable<T> const& x, AxisInt axis, bool unbiased = false, bool keepdim = false) {
    return sqrt(var(x, axis, unbiased, keepdim));
}

// ============================================================================
// Axis-Generalized Softmax & LogSoftmax
// ============================================================================

template <FloatingScalar T> [[nodiscard]] Variable<T> softmax(Variable<T> const& x, std::ptrdiff_t axis) {
    const std::size_t normAx = nnet::tensor::details::normalizeAxis(axis, x.rank());
    Tensor<T> outData = nnet::softmax(x.data(), axis);
    if (!isGradEnabled() || !x.requiresGrad()) {
        return Variable<T>::constant(std::move(outData));
    }
    Tensor<T> savedOut = outData;
    return applyCustomOp<T>(
        "Softmax", {x}, std::move(outData),
        [x, normAx, savedOut = std::move(savedOut)](Variable<T> const& gradOut) -> std::vector<Variable<T>> {
            const Variable<T> y =
                isGradEnabled() ? softmax(x, static_cast<std::ptrdiff_t>(normAx)) : Variable<T>::constant(savedOut);
            const Variable<T> dot = sum(mul(gradOut, y), static_cast<std::ptrdiff_t>(normAx), /*keepdim=*/true);
            return {mul(y, sub(gradOut, dot))};
        });
}

template <FloatingScalar T> [[nodiscard]] Variable<T> logSoftmax(Variable<T> const& x, std::ptrdiff_t axis) {
    const std::size_t normAx = nnet::tensor::details::normalizeAxis(axis, x.rank());
    Tensor<T> outData = nnet::logSoftmax(x.data(), axis);
    if (!isGradEnabled() || !x.requiresGrad()) {
        return Variable<T>::constant(std::move(outData));
    }
    Tensor<T> savedProbs = nnet::exp(outData);
    return applyCustomOp<T>(
        "LogSoftmax", {x}, std::move(outData),
        [x, normAx, savedProbs = std::move(savedProbs)](Variable<T> const& gradOut) -> std::vector<Variable<T>> {
            const Variable<T> probs =
                isGradEnabled() ? softmax(x, static_cast<std::ptrdiff_t>(normAx)) : Variable<T>::constant(savedProbs);
            const Variable<T> sumGrad = sum(gradOut, static_cast<std::ptrdiff_t>(normAx), /*keepdim=*/true);
            return {sub(gradOut, mul(probs, sumGrad))};
        });
}

// ============================================================================
// Batched Matrix Multiplication
// ============================================================================

template <FloatingScalar T> [[nodiscard]] Variable<T> matmul(Variable<T> const& a, Variable<T> const& b) {
    if (a.rank() == 0 || b.rank() == 0) {
        throw std::invalid_argument("autograd::matmul does not accept 0-D scalar Variables");
    }

    // 1D @ 1D dot product -> 0-D scalar.
    if (a.rank() == 1 && b.rank() == 1) {
        Tensor<T> outData = nnet::matmul(a.data(), b.data());
        const bool aReq = a.requiresGrad();
        const bool bReq = b.requiresGrad();
        return applyCustomOp<T>("MatmulDot", {a, b}, std::move(outData),
                                [a, b, aReq, bReq](Variable<T> const& gradOut) -> std::vector<Variable<T>> {
                                    return {aReq ? mul(gradOut, b) : Variable<T>{},
                                            bReq ? mul(gradOut, a) : Variable<T>{}};
                                });
    }

    // Handle 1D promotion cleanly via differentiable unsqueeze/squeeze so general batched VJP applies uniformly.
    if (a.rank() == 1) {
        return squeeze(matmul(unsqueeze(a, 0), b), -2);
    }
    if (b.rank() == 1) {
        return squeeze(matmul(a, unsqueeze(b, -1)), -1);
    }

    // General >= 2D batched matmul with broadcast batch dims.
    Tensor<T> outData = nnet::matmul(a.data(), b.data());
    const Shape aShape = a.shape();
    const Shape bShape = b.shape();
    const bool aReq = a.requiresGrad();
    const bool bReq = b.requiresGrad();
    return applyCustomOp<T>("Matmul", {a, b}, std::move(outData),
                            [a, b, aShape, bShape, aReq, bReq](Variable<T> const& gradOut) -> std::vector<Variable<T>> {
                                Variable<T> gradA;
                                Variable<T> gradB;
                                if (aReq) {
                                    gradA = reduceToShape(matmul(gradOut, matrixTranspose(b)), aShape);
                                }
                                if (bReq) {
                                    gradB = reduceToShape(matmul(matrixTranspose(a), gradOut), bShape);
                                }
                                return {std::move(gradA), std::move(gradB)};
                            });
}

// ============================================================================
// General Differentiable Einstein Summation (Arbitrary Rank & Order)
// ============================================================================

template <FloatingScalar T>
[[nodiscard]] Variable<T> einsum(std::string_view equation, std::span<Variable<T> const> operands) {
    using namespace nnet::tensor::details;

    std::vector<Shape> shapes;
    shapes.reserve(operands.size());
    for (auto const& op : operands) {
        shapes.push_back(op.shape());
    }
    const EinsumPlan plan = buildEinsumPlan(equation, shapes);

    std::vector<Variable<T>> workVars;
    std::vector<std::vector<EinsumLabel>> workLabels;
    workVars.reserve(operands.size());
    workLabels.reserve(operands.size());

    for (std::size_t idx = 0; idx < operands.size(); ++idx) {
        auto const& opPlan = plan.operands[idx];
        Variable<T> cur = operands[idx];
        if (opPlan.hasEllipsis) {
            for (std::size_t p = 0; p < opPlan.padEll; ++p) {
                cur = unsqueeze(cur, static_cast<std::ptrdiff_t>(opPlan.preRank));
            }
            if (cur.shape() != opPlan.expandedShape) {
                cur = broadcastTo(cur, opPlan.expandedShape);
            }
        }
        auto [diagVar, uniqueLbls] = details::collapseDiagonalVar(cur, opPlan.expandedLabels);
        workVars.push_back(std::move(diagVar));
        workLabels.push_back(std::move(uniqueLbls));
    }

    return details::contractLabeledVariables(workVars, workLabels, plan.outLabels, plan.labelDims);
}

template <FloatingScalar T>
[[nodiscard]] Variable<T> einsum(std::string_view equation, std::vector<Variable<T>> const& operands) {
    return einsum(equation, std::span<Variable<T> const>(operands));
}

template <FloatingScalar T, typename... Rest>
    requires(std::same_as<std::remove_cvref_t<Rest>, Variable<T>> && ...)
[[nodiscard]] Variable<T> einsum(std::string_view equation, Variable<T> const& first, Rest const&... rest) {
    const std::array<Variable<T>, 1 + sizeof...(Rest)> ops{first, rest...};
    return einsum(equation, std::span<Variable<T> const>(ops));
}

// ============================================================================
// Differentiable Spatial Unfolding & Adjoint (im2col <-> col2im)
// ============================================================================

template <FloatingScalar T> [[nodiscard]] Variable<T> im2col(Variable<T> const& input, Conv2DParams const& params) {
    Tensor<T> outData = nnet::im2col(input.data(), params);
    const std::size_t inH = input.shape()[2];
    const std::size_t inW = input.shape()[3];
    return applyCustomOp<T>("Im2Col", {input}, std::move(outData),
                            [inH, inW, params](Variable<T> const& gradOut) -> std::vector<Variable<T>> {
                                return {col2im(gradOut, inH, inW, params)};
                            });
}

template <FloatingScalar T>
[[nodiscard]] Variable<T> col2im(Variable<T> const& cols, std::size_t inH, std::size_t inW,
                                 Conv2DParams const& params) {
    Tensor<T> outData = nnet::col2im(cols.data(), inH, inW, params);
    return applyCustomOp<T>(
        "Col2Im", {cols}, std::move(outData),
        [params](Variable<T> const& gradOut) -> std::vector<Variable<T>> { return {im2col(gradOut, params)}; });
}

} // namespace nnet::autograd
