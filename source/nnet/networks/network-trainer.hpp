#pragma once

#include "loss/loss-function.hpp"
#include "networks/neural-network.hpp"
#include "optimizers/base-optimizer.hpp"
#include "utils/concepts.hpp"
#include "utils/numeric-traits.hpp"

#include <algorithm>
#include <cstddef>
#include <functional>
#include <numeric>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace nnet {

/**
 * Orchestrates batched, single-sample (online), and epoch-based training.
 * Decoupled from file I/O, data handlers, and console rendering.
 */
template <NumericTraitsLike NumericTraitsType, template <typename> class LossFun>
    requires LossPolicy<LossFun<NumericTraitsType>, NumericTraitsType>
class NetworkTrainer {
  public:
    using NumericType = typename NumericTraitsType::NumericType;
    using VectorXType = typename NumericTraitsType::VectorXType;
    using MatrixXType = typename NumericTraitsType::MatrixXType;
    using NetworkType = NeuralNetwork<NumericTraitsType>;
    using OptimizerType = BaseOptimizer<NumericTraitsType>;
    using LossFnType = LossFunction<NumericTraitsType, LossFun>;
    using SamplePair = std::pair<VectorXType, VectorXType>;
    using BatchCallback = std::function<void(std::size_t batchIndex, std::size_t numBatches, NumericType batchLoss)>;
    using PostBackwardHook = std::function<void(NetworkType&)>;

    explicit NetworkTrainer(NetworkType& network, OptimizerType& optimizer,
                            LossFun<NumericTraitsType> lossFun = LossFun<NumericTraitsType>{})
        : mNetwork(network), mOptimizer(optimizer), mLossFn(std::move(lossFun)) {}

    NetworkTrainer(NetworkTrainer const&) = delete;
    NetworkTrainer(NetworkTrainer&&) = delete;
    NetworkTrainer& operator=(NetworkTrainer const&) = delete;
    NetworkTrainer& operator=(NetworkTrainer&&) = delete;
    ~NetworkTrainer() = default;

    [[nodiscard]] NetworkType& network() noexcept { return mNetwork; }
    [[nodiscard]] NetworkType const& network() const noexcept { return mNetwork; }
    [[nodiscard]] OptimizerType& optimizer() noexcept { return mOptimizer; }
    [[nodiscard]] OptimizerType const& optimizer() const noexcept { return mOptimizer; }
    [[nodiscard]] LossFnType const& lossFunction() const noexcept { return mLossFn; }

    /// Registers an optional hook invoked after backward() and before the optimizer step
    /// (e.g. gradient clipping via clipGradNorm or clipGradValue).
    void setPostBackwardHook(PostBackwardHook hook) { mPostBackwardHook = std::move(hook); }
    void clearPostBackwardHook() noexcept { mPostBackwardHook = {}; }

    /// Stateless evaluation over a batch without modifying layer caches or optimizer state.
    [[nodiscard]] NumericType evaluateLoss(MatrixXType const& inputs, MatrixXType const& targets) const {
        const MatrixXType outputs = mNetwork.predict(inputs);
        return mLossFn.loss(outputs, targets);
    }

    /// Executes one full forward + loss + backward + optimizer update step on a batch
    /// (suitable for both minibatch training and incremental online learning).
    NumericType trainBatch(MatrixXType const& inputs, MatrixXType const& targets) {
        mOptimizer.zeroGrad(mNetwork);
        auto scope = mOptimizer.beginStep(mNetwork);
        const MatrixXType outputs = mNetwork.forward(inputs);
        const NumericType batchLoss = mLossFn.loss(outputs, targets);
        const MatrixXType grad = mLossFn.gradLoss(outputs, targets);
        (void)mNetwork.backward(grad);
        if (mPostBackwardHook) {
            mPostBackwardHook(mNetwork);
        }
        scope.commit();
        mOptimizer.zeroGrad(mNetwork);
        return batchLoss;
    }

    /// Online single-sample training step.
    NumericType trainSample(VectorXType const& input, VectorXType const& target) {
        MatrixXType batchIn(input.size(), 1);
        batchIn.col(0) = input;
        MatrixXType batchTarget(target.size(), 1);
        batchTarget.col(0) = target;
        return trainBatch(batchIn, batchTarget);
    }

    /// Trains one shuffled epoch over (input, target) pairs, packing each minibatch into
    /// contiguous Eigen matrices and returning the exact sample-weighted mean epoch loss.
    /// When dropLast is true, drops any trailing partial batch (< batchSize) so layers like
    /// BatchNorm1d never receive a singleton batch.
    template <RandomEngineLike Engine>
    NumericType trainEpoch(std::span<SamplePair const> dataset, std::size_t batchSize, Engine& rng,
                           BatchCallback const& onBatch = {}, bool dropLast = false) {
        if (dataset.empty()) {
            throw std::invalid_argument("NetworkTrainer::trainEpoch requires a non-empty dataset");
        }
        if (batchSize == 0) {
            throw std::invalid_argument("NetworkTrainer::trainEpoch requires batchSize > 0");
        }

        const std::size_t numSamples = dataset.size();
        if (dropLast && numSamples < batchSize) {
            throw std::invalid_argument(
                "NetworkTrainer::trainEpoch with dropLast requires dataset.size() >= batchSize");
        }
        const Eigen::Index inputDim = dataset.front().first.size();
        const Eigen::Index targetDim = dataset.front().second.size();
        if (inputDim == 0 || targetDim == 0) {
            throw std::invalid_argument("NetworkTrainer::trainEpoch requires non-empty sample vectors");
        }
        for (auto const& [x, y] : dataset) {
            if (x.size() != inputDim || y.size() != targetDim) {
                throw std::invalid_argument("Inconsistent sample dimensions in dataset");
            }
        }

        const std::size_t numBatches =
            dropLast ? (numSamples / batchSize) : (std::size_t{1} + ((numSamples - 1) / batchSize));
        const std::size_t processedSamples = dropLast ? (numBatches * batchSize) : numSamples;

        std::vector<std::size_t> indices(numSamples);
        std::iota(indices.begin(), indices.end(), std::size_t{0});
        std::shuffle(indices.begin(), indices.end(), rng);

        NumericType totalWeightedLoss{0};
        for (std::size_t batchIdx = 0; batchIdx < numBatches; ++batchIdx) {
            const std::size_t start = batchIdx * batchSize;
            const auto currentBatchSize = static_cast<Eigen::Index>(std::min(batchSize, numSamples - start));

            MatrixXType batchInputs(inputDim, currentBatchSize);
            MatrixXType batchTargets(targetDim, currentBatchSize);
            for (Eigen::Index col = 0; col < currentBatchSize; ++col) {
                auto const& [x, y] = dataset[indices[start + static_cast<std::size_t>(col)]];
                batchInputs.col(col) = x;
                batchTargets.col(col) = y;
            }

            const NumericType batchLoss = trainBatch(batchInputs, batchTargets);
            totalWeightedLoss += batchLoss * static_cast<NumericType>(currentBatchSize);
            if (onBatch) {
                onBatch(batchIdx, numBatches, batchLoss);
            }
        }

        return totalWeightedLoss / static_cast<NumericType>(processedSamples);
    }

  private:
    NetworkType& mNetwork;
    OptimizerType& mOptimizer;
    LossFnType mLossFn;
    PostBackwardHook mPostBackwardHook;
};

} // namespace nnet
