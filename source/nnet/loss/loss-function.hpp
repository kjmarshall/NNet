#pragma once

#include "utils/concepts.hpp"
#include "utils/numeric-traits.hpp"

#include <stdexcept>
#include <type_traits>

namespace nnet {

namespace details {

template <FloatingScalar NumericType> [[nodiscard]] constexpr NumericType probabilityEpsilon() noexcept {
    return std::is_same_v<NumericType, float> ? static_cast<NumericType>(1e-6F) : static_cast<NumericType>(1e-12);
}

template <typename MatrixType> void validateLossShapes(MatrixType const& output, MatrixType const& target) {
    if (output.rows() == 0 || output.cols() == 0) {
        throw std::invalid_argument("Loss inputs must be non-empty");
    }
    if (output.rows() != target.rows() || output.cols() != target.cols()) {
        throw std::invalid_argument("Loss output and target shapes must match");
    }
}

} // namespace details

/**
 * Mean squared error over a batch:
 *   L(Y, T) = (1 / (2 * B)) * ||Y - T||_F^2
 *   dL/dY   = (1 / B) * (Y - T)
 */
template <NumericTraitsLike NumericTraitsType> struct MSELoss {
    using NumericType = typename NumericTraitsType::NumericType;
    using MatrixXType = typename NumericTraitsType::MatrixXType;

    [[nodiscard]] NumericType loss(MatrixXType const& output, MatrixXType const& target) const {
        details::validateLossShapes(output, target);
        const NumericType invBatch = NumericType{1} / static_cast<NumericType>(output.cols());
        return NumericType{0.5} * invBatch * (output - target).squaredNorm();
    }

    [[nodiscard]] MatrixXType gradLoss(MatrixXType const& output, MatrixXType const& target) const {
        details::validateLossShapes(output, target);
        const NumericType invBatch = NumericType{1} / static_cast<NumericType>(output.cols());
        return invBatch * (output - target);
    }
};

/**
 * Binary cross-entropy over probabilities in (0, 1), clamped away from 0 and 1 for numerical safety:
 *   L(Y, T) = -(1 / B) * sum(T * log(p) + (1 - T) * log(1 - p))
 *   dL/dY   =  (1 / B) * (p - T) / (p * (1 - p))
 */
template <NumericTraitsLike NumericTraitsType> struct BinaryCrossEntropyLoss {
    using NumericType = typename NumericTraitsType::NumericType;
    using MatrixXType = typename NumericTraitsType::MatrixXType;

    [[nodiscard]] NumericType loss(MatrixXType const& output, MatrixXType const& target) const {
        details::validateLossShapes(output, target);
        const NumericType eps = details::probabilityEpsilon<NumericType>();
        const NumericType invBatch = NumericType{1} / static_cast<NumericType>(output.cols());
        auto p = output.array().cwiseMax(eps).cwiseMin(NumericType{1} - eps);
        auto t = target.array();
        return -invBatch * (t * p.log() + (NumericType{1} - t) * (NumericType{1} - p).log()).sum();
    }

    [[nodiscard]] MatrixXType gradLoss(MatrixXType const& output, MatrixXType const& target) const {
        details::validateLossShapes(output, target);
        const NumericType eps = details::probabilityEpsilon<NumericType>();
        const NumericType invBatch = NumericType{1} / static_cast<NumericType>(output.cols());
        auto p = output.array().cwiseMax(eps).cwiseMin(NumericType{1} - eps);
        auto t = target.array();
        return (invBatch * (p - t) / (p * (NumericType{1} - p))).matrix();
    }
};

/**
 * Categorical cross-entropy over probabilities (e.g. SoftMax output):
 *   L(Y, T) = -(1 / B) * sum(T * log(clamp(Y, eps, 1)))
 *   dL/dY   = -(1 / B) * (T / clamp(Y, eps, 1))
 */
template <NumericTraitsLike NumericTraitsType> struct CrossEntropyLoss {
    using NumericType = typename NumericTraitsType::NumericType;
    using MatrixXType = typename NumericTraitsType::MatrixXType;

    [[nodiscard]] NumericType loss(MatrixXType const& output, MatrixXType const& target) const {
        details::validateLossShapes(output, target);
        const NumericType eps = details::probabilityEpsilon<NumericType>();
        const NumericType invBatch = NumericType{1} / static_cast<NumericType>(output.cols());
        auto p = output.array().cwiseMax(eps);
        return -invBatch * (target.array() * p.log()).sum();
    }

    [[nodiscard]] MatrixXType gradLoss(MatrixXType const& output, MatrixXType const& target) const {
        details::validateLossShapes(output, target);
        const NumericType eps = details::probabilityEpsilon<NumericType>();
        const NumericType invBatch = NumericType{1} / static_cast<NumericType>(output.cols());
        auto p = output.array().cwiseMax(eps);
        return (-invBatch * (target.array() / p)).matrix();
    }
};

/**
 * Negative log-likelihood loss over log-probabilities (e.g. LogSoftMax output):
 *   L(Y, T) = -(1 / B) * sum(T * Y)
 *   dL/dY   = -(1 / B) * T
 */
template <NumericTraitsLike NumericTraitsType> struct LogCrossEntropyLoss {
    using NumericType = typename NumericTraitsType::NumericType;
    using MatrixXType = typename NumericTraitsType::MatrixXType;

    [[nodiscard]] NumericType loss(MatrixXType const& output, MatrixXType const& target) const {
        details::validateLossShapes(output, target);
        const NumericType invBatch = NumericType{1} / static_cast<NumericType>(output.cols());
        return -invBatch * (target.array() * output.array()).sum();
    }

    [[nodiscard]] MatrixXType gradLoss(MatrixXType const& output, MatrixXType const& target) const {
        details::validateLossShapes(output, target);
        const NumericType invBatch = NumericType{1} / static_cast<NumericType>(output.cols());
        return -invBatch * target;
    }
};

static_assert(LossPolicy<MSELoss<DoubleTraits>, DoubleTraits>);
static_assert(LossPolicy<BinaryCrossEntropyLoss<DoubleTraits>, DoubleTraits>);
static_assert(LossPolicy<CrossEntropyLoss<DoubleTraits>, DoubleTraits>);
static_assert(LossPolicy<LogCrossEntropyLoss<DoubleTraits>, DoubleTraits>);

static_assert(LossPolicy<MSELoss<FloatTraits>, FloatTraits>);
static_assert(LossPolicy<BinaryCrossEntropyLoss<FloatTraits>, FloatTraits>);
static_assert(LossPolicy<CrossEntropyLoss<FloatTraits>, FloatTraits>);
static_assert(LossPolicy<LogCrossEntropyLoss<FloatTraits>, FloatTraits>);

template <NumericTraitsLike NumericTraitsType, template <typename> class LossFun>
    requires LossPolicy<LossFun<NumericTraitsType>, NumericTraitsType>
class LossFunction {
  public:
    using LossFunType = LossFun<NumericTraitsType>;
    using NumericType = typename NumericTraitsType::NumericType;
    using MatrixXType = typename NumericTraitsType::MatrixXType;

    explicit LossFunction(LossFunType lossFun = LossFunType{}) : mLossFun(std::move(lossFun)) {}

    [[nodiscard]] NumericType loss(MatrixXType const& output, MatrixXType const& target) const {
        return mLossFun.loss(output, target);
    }

    [[nodiscard]] MatrixXType gradLoss(MatrixXType const& output, MatrixXType const& target) const {
        return mLossFun.gradLoss(output, target);
    }

  private:
    LossFunType mLossFun;
};

} // namespace nnet
