#pragma once

#include "utils/concepts.hpp"

#include <cmath>
#include <concepts>
#include <cstddef>
#include <Eigen/Core>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace nnet {

namespace details {

template <typename DerivedPred, typename DerivedTarget>
void validateMetricInputs(Eigen::MatrixBase<DerivedPred> const& predictions,
                          Eigen::MatrixBase<DerivedTarget> const& targets, char const* fnName) {
    if (predictions.rows() == 0 || predictions.cols() == 0) {
        throw std::invalid_argument(std::string(fnName) + " requires non-empty matrices");
    }
    if (predictions.rows() != targets.rows() || predictions.cols() != targets.cols()) {
        throw std::invalid_argument(std::string(fnName) + " requires predictions and targets to have identical shapes");
    }
    if (!predictions.allFinite() || !targets.allFinite()) {
        throw std::invalid_argument(std::string(fnName) + " requires finite predictions and targets");
    }
}

} // namespace details

/**
 * Packs a span of (input, target) vector pairs into contiguous column-major Eigen matrices
 * of shapes (inputDim x numSamples) and (targetDim x numSamples).
 */
template <FloatingScalar NumericType>
[[nodiscard]] std::pair<Eigen::Matrix<NumericType, Eigen::Dynamic, Eigen::Dynamic>,
                        Eigen::Matrix<NumericType, Eigen::Dynamic, Eigen::Dynamic>>
packDataset(
    std::span<
        std::pair<Eigen::Matrix<NumericType, Eigen::Dynamic, 1>, Eigen::Matrix<NumericType, Eigen::Dynamic, 1>> const>
        dataset) {
    using MatrixXType = Eigen::Matrix<NumericType, Eigen::Dynamic, Eigen::Dynamic>;
    if (dataset.empty()) {
        throw std::invalid_argument("packDataset requires a non-empty dataset");
    }
    const Eigen::Index inputDim = dataset.front().first.size();
    const Eigen::Index targetDim = dataset.front().second.size();
    if (inputDim == 0 || targetDim == 0) {
        throw std::invalid_argument("packDataset requires non-empty sample vectors");
    }

    const auto numSamples = static_cast<Eigen::Index>(dataset.size());
    MatrixXType inputs(inputDim, numSamples);
    MatrixXType targets(targetDim, numSamples);
    for (Eigen::Index col = 0; col < numSamples; ++col) {
        auto const& [x, y] = dataset[static_cast<std::size_t>(col)];
        if (x.size() != inputDim || y.size() != targetDim) {
            throw std::invalid_argument("packDataset encountered inconsistent sample dimensions");
        }
        inputs.col(col) = x;
        targets.col(col) = y;
    }
    return {std::move(inputs), std::move(targets)};
}

/**
 * Convenience overload of packDataset accepting std::vector directly.
 */
template <FloatingScalar NumericType>
[[nodiscard]] std::pair<Eigen::Matrix<NumericType, Eigen::Dynamic, Eigen::Dynamic>,
                        Eigen::Matrix<NumericType, Eigen::Dynamic, Eigen::Dynamic>>
packDataset(std::vector<std::pair<Eigen::Matrix<NumericType, Eigen::Dynamic, 1>,
                                  Eigen::Matrix<NumericType, Eigen::Dynamic, 1>>> const& dataset) {
    using PairType =
        std::pair<Eigen::Matrix<NumericType, Eigen::Dynamic, 1>, Eigen::Matrix<NumericType, Eigen::Dynamic, 1>>;
    return packDataset(std::span<PairType const>(dataset));
}

/**
 * Computes classification accuracy in [0, 1] over column-batched predictions and targets.
 * - For rows >= 2 (multiclass): compares per-column argmax indices (works with probabilities,
 *   log-probabilities, or raw logits against one-hot or class-score targets).
 * - For rows == 1 (binary): compares thresholded predictions and targets against binaryThreshold.
 */
template <typename DerivedPred, typename DerivedTarget>
    requires FloatingScalar<typename DerivedPred::Scalar> &&
             std::same_as<typename DerivedPred::Scalar, typename DerivedTarget::Scalar>
[[nodiscard]] typename DerivedPred::Scalar
accuracy(Eigen::MatrixBase<DerivedPred> const& predictions, Eigen::MatrixBase<DerivedTarget> const& targets,
         typename DerivedPred::Scalar binaryThreshold = typename DerivedPred::Scalar{0.5}) {
    using NumericType = typename DerivedPred::Scalar;
    details::validateMetricInputs(predictions, targets, "accuracy");
    if (!std::isfinite(binaryThreshold)) {
        throw std::invalid_argument("accuracy requires a finite binaryThreshold");
    }

    const Eigen::Index numSamples = predictions.cols();
    std::size_t correct = 0;
    if (predictions.rows() == 1) {
        for (Eigen::Index col = 0; col < numSamples; ++col) {
            const bool predPos = predictions(0, col) >= binaryThreshold;
            const bool truePos = targets(0, col) >= binaryThreshold;
            if (predPos == truePos) {
                ++correct;
            }
        }
    } else {
        for (Eigen::Index col = 0; col < numSamples; ++col) {
            Eigen::Index predCls = 0;
            Eigen::Index trueCls = 0;
            predictions.col(col).maxCoeff(&predCls);
            targets.col(col).maxCoeff(&trueCls);
            if (predCls == trueCls) {
                ++correct;
            }
        }
    }
    return static_cast<NumericType>(correct) / static_cast<NumericType>(numSamples);
}

/**
 * Computes the confusion matrix C where entry C(trueClass, predClass) counts samples
 * with ground-truth class trueClass predicted as predClass.
 * - For rows >= 2 (multiclass): returns (rows x rows) matrix via per-column argmax.
 * - For rows == 1 (binary): returns (2 x 2) matrix with class 0 (< threshold) and class 1 (>= threshold).
 */
template <typename DerivedPred, typename DerivedTarget>
    requires FloatingScalar<typename DerivedPred::Scalar> &&
             std::same_as<typename DerivedPred::Scalar, typename DerivedTarget::Scalar>
[[nodiscard]] Eigen::Matrix<std::size_t, Eigen::Dynamic, Eigen::Dynamic>
confusionMatrix(Eigen::MatrixBase<DerivedPred> const& predictions, Eigen::MatrixBase<DerivedTarget> const& targets,
                typename DerivedPred::Scalar binaryThreshold = typename DerivedPred::Scalar{0.5}) {
    details::validateMetricInputs(predictions, targets, "confusionMatrix");
    if (!std::isfinite(binaryThreshold)) {
        throw std::invalid_argument("confusionMatrix requires a finite binaryThreshold");
    }

    using CountMatrix = Eigen::Matrix<std::size_t, Eigen::Dynamic, Eigen::Dynamic>;
    const Eigen::Index numSamples = predictions.cols();
    if (predictions.rows() == 1) {
        CountMatrix cm = CountMatrix::Zero(2, 2);
        for (Eigen::Index col = 0; col < numSamples; ++col) {
            const Eigen::Index predCls = (predictions(0, col) >= binaryThreshold) ? 1 : 0;
            const Eigen::Index trueCls = (targets(0, col) >= binaryThreshold) ? 1 : 0;
            ++cm(trueCls, predCls);
        }
        return cm;
    }

    const Eigen::Index numClasses = predictions.rows();
    CountMatrix cm = CountMatrix::Zero(numClasses, numClasses);
    for (Eigen::Index col = 0; col < numSamples; ++col) {
        Eigen::Index predCls = 0;
        Eigen::Index trueCls = 0;
        predictions.col(col).maxCoeff(&predCls);
        targets.col(col).maxCoeff(&trueCls);
        ++cm(trueCls, predCls);
    }
    return cm;
}

/**
 * Computes the coefficient of determination R^2 = 1 - SS_res / SS_tot.
 * For multi-output matrices (rows > 1), centers each output dimension by its sample mean
 * (variance-weighted R^2). Returns 1.0 for exact predictions on constant targets and 0.0
 * for non-zero error on constant targets.
 */
template <typename DerivedPred, typename DerivedTarget>
    requires FloatingScalar<typename DerivedPred::Scalar> &&
             std::same_as<typename DerivedPred::Scalar, typename DerivedTarget::Scalar>
[[nodiscard]] typename DerivedPred::Scalar r2Score(Eigen::MatrixBase<DerivedPred> const& predictions,
                                                   Eigen::MatrixBase<DerivedTarget> const& targets) {
    using NumericType = typename DerivedPred::Scalar;
    details::validateMetricInputs(predictions, targets, "r2Score");
    const NumericType ssRes = (targets - predictions).squaredNorm();
    const Eigen::Matrix<NumericType, Eigen::Dynamic, 1> rowMeans = targets.rowwise().mean();
    const NumericType ssTot = (targets.colwise() - rowMeans).squaredNorm();
    if (ssTot == NumericType{0}) {
        return (ssRes == NumericType{0}) ? NumericType{1} : NumericType{0};
    }
    return NumericType{1} - (ssRes / ssTot);
}

/**
 * Mean Absolute Error across all output entries and batch samples.
 */
template <typename DerivedPred, typename DerivedTarget>
    requires FloatingScalar<typename DerivedPred::Scalar> &&
             std::same_as<typename DerivedPred::Scalar, typename DerivedTarget::Scalar>
[[nodiscard]] typename DerivedPred::Scalar mae(Eigen::MatrixBase<DerivedPred> const& predictions,
                                               Eigen::MatrixBase<DerivedTarget> const& targets) {
    details::validateMetricInputs(predictions, targets, "mae");
    return (predictions - targets).cwiseAbs().mean();
}

/**
 * Root Mean Squared Error across all output entries and batch samples.
 */
template <typename DerivedPred, typename DerivedTarget>
    requires FloatingScalar<typename DerivedPred::Scalar> &&
             std::same_as<typename DerivedPred::Scalar, typename DerivedTarget::Scalar>
[[nodiscard]] typename DerivedPred::Scalar rmse(Eigen::MatrixBase<DerivedPred> const& predictions,
                                                Eigen::MatrixBase<DerivedTarget> const& targets) {
    details::validateMetricInputs(predictions, targets, "rmse");
    return std::sqrt((predictions - targets).array().square().mean());
}

} // namespace nnet
