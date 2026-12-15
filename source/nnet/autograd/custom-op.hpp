#pragma once

#include "autograd/autograd-ops.hpp"
#include "autograd/variable.hpp"
#include "tensor/tensor-ops.hpp"
#include "tensor/tensor.hpp"
#include "utils/concepts.hpp"

#include <cmath>
#include <cstddef>
#include <Eigen/LU>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace nnet::autograd {

/**
 * Registers a custom differentiable operation with a user-supplied VJP closure onto the autograd DAG.
 *
 * `vjpFn` receives the upstream sensitivity `Variable<T> const& gradOut` (matching `forwardOutput.shape()`)
 * and must return a `std::vector<Variable<T>>` with one gradient per entry in `inputs`
 * (an undefined `Variable<T>{}` may be returned for inputs with `!requiresGrad()`).
 *
 * When `isGradEnabled()` is false or no input requires gradients, returns a constant Variable with
 * zero graph allocation overhead.
 */
template <FloatingScalar T, typename VjpFn>
[[nodiscard]] Variable<T> applyCustomOp(std::string name, std::vector<Variable<T>> inputs, Tensor<T> forwardOutput,
                                        VjpFn&& vjpFn) {
    bool anyReqGrad = false;
    for (auto const& inp : inputs) {
        if (!inp.defined()) {
            throw std::invalid_argument("applyCustomOp '" + name + "' received an undefined input Variable");
        }
        anyReqGrad = anyReqGrad || inp.requiresGrad();
    }
    if (!isGradEnabled() || !anyReqGrad) {
        return Variable<T>::constant(std::move(forwardOutput));
    }
    auto fn = std::make_shared<GradFn<T>>(GradFn<T>{
        .name = std::move(name),
        .inputs = std::move(inputs),
        .backwardFn = std::forward<VjpFn>(vjpFn),
    });
    return Variable<T>::makeNode(std::move(forwardOutput), std::move(fn));
}

/**
 * Fused numerically stable LogSoftMax + Cross-Entropy loss along `axis`, averaged over all
 * remaining batch/spatial dimensions:
 *   L = -(1 / N_outer) * sum(targets * logSoftmax(logits, axis))
 *
 * Works for both one-hot and general soft targets of the same shape as `logits`.
 * Supports higher-order differentiation when `createGraph = true`.
 */
template <FloatingScalar T>
[[nodiscard]] Variable<T> logSoftmaxCrossEntropy(Variable<T> const& logits, Variable<T> const& targets,
                                                 std::ptrdiff_t axis = -1) {
    if (logits.shape() != targets.shape()) {
        throw std::invalid_argument("logSoftmaxCrossEntropy requires logits and targets to have identical shape");
    }
    const std::size_t normAx = nnet::tensor::details::normalizeAxis(axis, logits.rank());
    const std::size_t classDim = logits.shape()[normAx];
    if (classDim == 0 || logits.empty()) {
        throw std::invalid_argument("logSoftmaxCrossEntropy requires non-empty logits and targets");
    }
    const std::size_t outerCount = logits.numel() / classDim;
    const T invOuter = T{1} / static_cast<T>(outerCount);

    const Tensor<T> logProbs = nnet::logSoftmax(logits.data(), axis);
    const Tensor<T> probs = nnet::exp(logProbs);
    const T lossVal = -invOuter * nnet::sum(nnet::mul(targets.data(), logProbs)).item();
    Tensor<T> outData = Tensor<T>::scalar(lossVal);

    const bool logitsReq = logits.requiresGrad();
    const bool targetsReq = targets.requiresGrad();
    return applyCustomOp<T>(
        "FusedLogSoftmaxCrossEntropy", {logits, targets}, std::move(outData),
        [logits, targets, normAx, invOuter, logitsReq, targetsReq, probs,
         logProbs](Variable<T> const& gradOut) -> std::vector<Variable<T>> {
            const Variable<T> scale = mul(gradOut, Variable<T>::scalar(invOuter));
            Variable<T> gradLogits;
            Variable<T> gradTargets;
            if (logitsReq) {
                const Variable<T> pVar = isGradEnabled() ? softmax(logits, static_cast<std::ptrdiff_t>(normAx))
                                                         : Variable<T>::constant(probs);
                const Variable<T> targetSum = sum(targets, static_cast<std::ptrdiff_t>(normAx), /*keepdim=*/true);
                gradLogits = mul(scale, sub(mul(pVar, targetSum), targets));
            }
            if (targetsReq) {
                const Variable<T> lpVar = isGradEnabled() ? logSoftmax(logits, static_cast<std::ptrdiff_t>(normAx))
                                                          : Variable<T>::constant(logProbs);
                gradTargets = neg(mul(scale, lpVar));
            }
            return {std::move(gradLogits), std::move(gradTargets)};
        });
}

namespace details {

template <FloatingScalar T> [[nodiscard]] Tensor<T> solveDenseBatched(Tensor<T> const& a, Tensor<T> const& b) {
    if (a.rank() < 2) {
        throw std::invalid_argument("linearSolve requires A with rank >= 2 ([..., N, N])");
    }
    const std::size_t n = a.shape()[a.rank() - 2];
    if (a.shape()[a.rank() - 1] != n) {
        throw std::invalid_argument("linearSolve requires square matrix A ([..., N, N])");
    }
    if (b.rank() < 1) {
        throw std::invalid_argument("linearSolve requires b with rank >= 1");
    }

    const bool squeezeRhs = (b.rank() == 1);
    const Tensor<T> bMat = squeezeRhs ? b.unsqueeze(-1) : b;
    if (bMat.shape()[bMat.rank() - 2] != n) {
        throw std::invalid_argument("linearSolve row dimension mismatch between A and b");
    }
    const std::size_t k = bMat.shape()[bMat.rank() - 1];

    Shape aBatch(a.shape().begin(), a.shape().end() - 2);
    Shape bBatch(bMat.shape().begin(), bMat.shape().end() - 2);
    const Shape batchShape = broadcastShapes(aBatch, bBatch);

    Shape aTarget = batchShape;
    aTarget.push_back(n);
    aTarget.push_back(n);
    Shape bTarget = batchShape;
    bTarget.push_back(n);
    bTarget.push_back(k);

    const Tensor<T> aView = a.broadcastTo(aTarget);
    const Tensor<T> bView = bMat.broadcastTo(bTarget);

    Shape outShape = batchShape;
    outShape.push_back(n);
    outShape.push_back(k);
    Tensor<T> out(outShape, T{0});

    const std::size_t batchCount = nnet::tensor::details::checkedProduct(batchShape);
    if (!out.empty() && batchCount > 0 && n > 0) {
        using RowMajorMat = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
        using EigenMat = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>;

        const std::size_t outRank = outShape.size();
        const std::ptrdiff_t aRs = aView.strides()[outRank - 2];
        const std::ptrdiff_t aCs = aView.strides()[outRank - 1];
        const std::ptrdiff_t bRs = bView.strides()[outRank - 2];
        const std::ptrdiff_t bCs = bView.strides()[outRank - 1];
        const std::size_t outMatStride = n * k;

        auto solveOne = [&](T const* aBase, std::ptrdiff_t aOff, T const* bBase, std::ptrdiff_t bOff, T* xOut) {
            EigenMat aMat(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n));
            for (std::size_t r = 0; r < n; ++r) {
                const std::ptrdiff_t rowBase = aOff + static_cast<std::ptrdiff_t>(r) * aRs;
                for (std::size_t c = 0; c < n; ++c) {
                    aMat(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c)) =
                        aBase[rowBase + static_cast<std::ptrdiff_t>(c) * aCs];
                }
            }
            EigenMat bE(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(k));
            for (std::size_t r = 0; r < n; ++r) {
                const std::ptrdiff_t rowBase = bOff + static_cast<std::ptrdiff_t>(r) * bRs;
                for (std::size_t c = 0; c < k; ++c) {
                    bE(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c)) =
                        bBase[rowBase + static_cast<std::ptrdiff_t>(c) * bCs];
                }
            }
            if (!aMat.allFinite() || !bE.allFinite()) {
                throw std::runtime_error("linearSolve encountered non-finite input entries");
            }
            const Eigen::PartialPivLU<EigenMat> lu(aMat);
            const EigenMat xE = lu.solve(bE);
            if (!xE.allFinite()) {
                throw std::runtime_error("linearSolve encountered singular or numerically ill-conditioned matrix A");
            }
            Eigen::Map<RowMajorMat>(xOut, static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(k)) = xE;
        };

        if (batchShape.empty()) {
            solveOne(aView.constStorage()->data(), static_cast<std::ptrdiff_t>(aView.offset()),
                     bView.constStorage()->data(), static_cast<std::ptrdiff_t>(bView.offset()), out.data());
        } else {
            Strides aBatchStrides(aView.strides().begin(), aView.strides().end() - 2);
            Strides bBatchStrides(bView.strides().begin(), bView.strides().end() - 2);
            std::vector<std::size_t> coord(batchShape.size(), 0);
            auto offA = static_cast<std::ptrdiff_t>(aView.offset());
            auto offB = static_cast<std::ptrdiff_t>(bView.offset());
            T const* baseA = aView.constStorage()->data();
            T const* baseB = bView.constStorage()->data();
            T* outBase = out.data();

            for (std::size_t bi = 0; bi < batchCount; ++bi) {
                solveOne(baseA, offA, baseB, offB, outBase + bi * outMatStride);
                (void)nnet::tensor::details::advanceCoord2(coord, batchShape, aBatchStrides, offA, bBatchStrides, offB);
            }
        }
    }

    return squeezeRhs ? out.squeeze(-1) : out;
}

} // namespace details

/**
 * Differentiable dense linear system solver: finds x satisfying A x = b using Eigen PartialPivLU,
 * with exact implicit adjoint differentiation (does NOT differentiate through LU steps):
 *   A^T lambda = gradX
 *   gradB = lambda
 *   gradA = -lambda x^T
 *
 * Supports A of shape [..., N, N] and b of shape [N] or [..., N, K] with batch broadcasting.
 * Because the VJP invokes differentiable linearSolve and matmul, higher-order derivatives
 * (createGraph = true) work automatically.
 */
template <FloatingScalar T> [[nodiscard]] Variable<T> linearSolve(Variable<T> const& a, Variable<T> const& b) {
    if (b.rank() == 1) {
        return squeeze(linearSolve(a, unsqueeze(b, -1)), -1);
    }

    Tensor<T> xData = details::solveDenseBatched(a.data(), b.data());
    Tensor<T> savedX = xData;
    const Shape aShape = a.shape();
    const Shape bShape = b.shape();
    const bool aReq = a.requiresGrad();
    const bool bReq = b.requiresGrad();

    return applyCustomOp<T>("LinearSolveAdjoint", {a, b}, std::move(xData),
                            [a, b, aShape, bShape, aReq, bReq,
                             savedX = std::move(savedX)](Variable<T> const& gradX) -> std::vector<Variable<T>> {
                                const Variable<T> lambda = linearSolve(matrixTranspose(a), gradX);
                                Variable<T> gradA;
                                Variable<T> gradB;
                                if (bReq) {
                                    gradB = reduceToShape(lambda, bShape);
                                }
                                if (aReq) {
                                    const Variable<T> xVar =
                                        isGradEnabled() ? linearSolve(a, b) : Variable<T>::constant(savedX);
                                    gradA = reduceToShape(neg(matmul(lambda, matrixTranspose(xVar))), aShape);
                                }
                                return {std::move(gradA), std::move(gradB)};
                            });
}

} // namespace nnet::autograd
