#pragma once

#include "layers/parameter-view.hpp"
#include "networks/neural-network.hpp"
#include "utils/concepts.hpp"
#include "utils/numeric-traits.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace nnet {

namespace details {

template <FloatingScalar NumericType>
[[nodiscard]] NumericType computeParamGradNorm(std::vector<ParameterView<NumericType>> const& params) {
    NumericType maxAbs{0};
    for (auto const& param : params) {
        if (param.grad.size() == 0) {
            continue;
        }
        if (!param.grad.allFinite()) {
            for (Eigen::Index i = 0; i < param.grad.size(); ++i) {
                if (std::isnan(param.grad(i))) {
                    return std::numeric_limits<NumericType>::quiet_NaN();
                }
            }
            return std::numeric_limits<NumericType>::infinity();
        }
        const NumericType localMax = param.grad.cwiseAbs().maxCoeff();
        if (localMax > maxAbs) {
            maxAbs = localMax;
        }
    }

    if (maxAbs == NumericType{0}) {
        return NumericType{0};
    }

    // Overflow-safe scaled Frobenius norm across all parameter tensors.
    NumericType scaledSumSq{0};
    for (auto const& param : params) {
        if (param.grad.size() == 0) {
            continue;
        }
        scaledSumSq += (param.grad.array() / maxAbs).square().sum();
    }
    return maxAbs * std::sqrt(scaledSumSq);
}

} // namespace details

/**
 * Computes the global L2 norm across all trainable parameter gradients of a network
 * without modifying any gradients. Uses scaling to avoid intermediate overflow.
 */
template <NumericTraitsLike NumericTraitsType>
[[nodiscard]] typename NumericTraitsType::NumericType computeGradNorm(NeuralNetwork<NumericTraitsType>& network) {
    const auto params = network.namedParameters();
    return details::computeParamGradNorm(params);
}

/**
 * Clips parameter gradients in place by global L2 norm.
 * If the total L2 norm exceeds maxNorm, every gradient tensor is rescaled by the same
 * factor (maxNorm / totalNorm), preserving gradient direction while bounding step size.
 * Smaller norms are left untouched. Returns the pre-clipping global L2 norm.
 */
template <NumericTraitsLike NumericTraitsType>
typename NumericTraitsType::NumericType clipGradNorm(NeuralNetwork<NumericTraitsType>& network,
                                                     typename NumericTraitsType::NumericType maxNorm) {
    using NumericType = typename NumericTraitsType::NumericType;
    if (!std::isfinite(maxNorm) || maxNorm <= NumericType{0}) {
        throw std::invalid_argument("clipGradNorm requires finite positive maxNorm");
    }

    auto params = network.namedParameters();
    const NumericType totalNorm = details::computeParamGradNorm(params);
    if (std::isfinite(totalNorm) && totalNorm > maxNorm) {
        const NumericType scale = maxNorm / totalNorm;
        for (auto& param : params) {
            param.grad *= scale;
        }
    }
    return totalNorm;
}

/**
 * Clamps every entry of every trainable parameter gradient in place to [-maxAbs, maxAbs].
 */
template <NumericTraitsLike NumericTraitsType>
void clipGradValue(NeuralNetwork<NumericTraitsType>& network, typename NumericTraitsType::NumericType maxAbs) {
    using NumericType = typename NumericTraitsType::NumericType;
    if (!std::isfinite(maxAbs) || maxAbs <= NumericType{0}) {
        throw std::invalid_argument("clipGradValue requires finite positive maxAbs");
    }

    for (auto& param : network.namedParameters()) {
        param.grad = param.grad.cwiseMax(-maxAbs).cwiseMin(maxAbs);
    }
}

} // namespace nnet
