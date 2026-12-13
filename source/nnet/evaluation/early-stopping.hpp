#pragma once

#include "networks/neural-network.hpp"
#include "optimizers/base-optimizer.hpp"
#include "serialization/checkpoint.hpp"
#include "utils/concepts.hpp"
#include "utils/numeric-traits.hpp"

#include <cmath>
#include <cstddef>
#include <filesystem>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace nnet {

/**
 * Monitors validation loss across training epochs, retains the best weights in memory
 * (and optionally writes the best model/checkpoint to disk), and signals when training
 * should halt after `patience` consecutive non-improving evaluations.
 */
template <NumericTraitsLike NumericTraitsType = DoubleTraits> class EarlyStopping {
  public:
    using NumericType = typename NumericTraitsType::NumericType;
    using MatrixXType = typename NumericTraitsType::MatrixXType;
    using NetworkType = NeuralNetwork<NumericTraitsType>;
    using OptimizerType = BaseOptimizer<NumericTraitsType>;

    explicit EarlyStopping(std::size_t patience, NumericType minDelta = NumericType{0},
                           std::optional<std::filesystem::path> checkpointPath = std::nullopt)
        : mPatience(patience), mMinDelta(minDelta), mCheckpointPath(std::move(checkpointPath)) {
        if (mPatience == 0) {
            throw std::invalid_argument("EarlyStopping requires patience > 0");
        }
        if (!std::isfinite(mMinDelta) || mMinDelta < NumericType{0}) {
            throw std::invalid_argument("EarlyStopping requires finite non-negative minDelta");
        }
    }

    [[nodiscard]] std::size_t patience() const noexcept { return mPatience; }
    [[nodiscard]] NumericType minDelta() const noexcept { return mMinDelta; }
    [[nodiscard]] bool shouldStop() const noexcept { return mShouldStop; }
    [[nodiscard]] bool hasBest() const noexcept { return mHasBest; }
    [[nodiscard]] NumericType bestLoss() const noexcept { return mBestLoss; }
    [[nodiscard]] std::size_t bestStep() const noexcept { return mBestStep; }
    [[nodiscard]] std::size_t steps() const noexcept { return mSteps; }
    [[nodiscard]] std::size_t badEpochs() const noexcept { return mBadEpochs; }
    [[nodiscard]] std::optional<std::filesystem::path> const& checkpointPath() const noexcept {
        return mCheckpointPath;
    }

    void reset() noexcept {
        mHasBest = false;
        mShouldStop = false;
        mBestLoss = std::numeric_limits<NumericType>::infinity();
        mBestStep = 0;
        mSteps = 0;
        mBadEpochs = 0;
        mHasWeightSnapshot = false;
        mBestWeights.clear();
        mBestBuffers.clear();
    }

    /// Evaluates validation loss without capturing network weights. Returns true if stopping triggers.
    bool step(NumericType valLoss) {
        validateLoss(valLoss);
        const std::size_t nextStep = mSteps + 1;
        const bool improved = isImprovement(valLoss);
        commitStepState(valLoss, nextStep, improved);
        return mShouldStop;
    }

    /// Evaluates validation loss, snapshotting best network weights in memory (and saving model
    /// to checkpointPath if configured) whenever validation loss improves.
    bool step(NumericType valLoss, NetworkType const& network) {
        validateLoss(valLoss);
        const std::size_t nextStep = mSteps + 1;
        const bool improved = isImprovement(valLoss);
        if (improved) {
            auto snapshot = snapshotWeights(network);
            auto bufSnapshot = snapshotBuffers(network);
            if (mCheckpointPath.has_value()) {
                saveModel(network, *mCheckpointPath, {{"best_val_loss", std::to_string(valLoss)}});
            }
            mBestWeights = std::move(snapshot);
            mBestBuffers = std::move(bufSnapshot);
            mHasWeightSnapshot = true;
        }
        commitStepState(valLoss, nextStep, improved);
        return mShouldStop;
    }

    /// Evaluates validation loss, snapshotting best network weights in memory and saving a full
    /// model + optimizer checkpoint to checkpointPath (if configured) on improvement.
    bool step(NumericType valLoss, NetworkType const& network, OptimizerType const& optimizer) {
        validateLoss(valLoss);
        const std::size_t nextStep = mSteps + 1;
        const bool improved = isImprovement(valLoss);
        if (improved) {
            auto snapshot = snapshotWeights(network);
            auto bufSnapshot = snapshotBuffers(network);
            if (mCheckpointPath.has_value()) {
                saveCheckpoint(network, optimizer, *mCheckpointPath, {{"best_val_loss", std::to_string(valLoss)}});
            }
            mBestWeights = std::move(snapshot);
            mBestBuffers = std::move(bufSnapshot);
            mHasWeightSnapshot = true;
        }
        commitStepState(valLoss, nextStep, improved);
        return mShouldStop;
    }

    /// Evaluates validation loss, snapshotting best network weights in memory and saving a full
    /// model + optimizer + scheduler checkpoint to checkpointPath (if configured) on improvement.
    bool step(NumericType valLoss, NetworkType const& network, OptimizerType const& optimizer,
              BaseLRScheduler<NumericTraitsType> const& scheduler) {
        validateLoss(valLoss);
        const std::size_t nextStep = mSteps + 1;
        const bool improved = isImprovement(valLoss);
        if (improved) {
            auto snapshot = snapshotWeights(network);
            auto bufSnapshot = snapshotBuffers(network);
            if (mCheckpointPath.has_value()) {
                saveCheckpoint(network, optimizer, scheduler, *mCheckpointPath,
                               {{"best_val_loss", std::to_string(valLoss)}});
            }
            mBestWeights = std::move(snapshot);
            mBestBuffers = std::move(bufSnapshot);
            mHasWeightSnapshot = true;
        }
        commitStepState(valLoss, nextStep, improved);
        return mShouldStop;
    }

    /// Restores the best captured weights and non-trainable buffers into `network` with strong exception safety.
    void restoreBestWeights(NetworkType& network) const {
        if (mHasWeightSnapshot) {
            auto params = network.namedParameters();
            auto buffers = network.namedBuffers();
            if (params.size() != mBestWeights.size()) {
                throw std::invalid_argument("EarlyStopping::restoreBestWeights parameter count mismatch");
            }
            if (buffers.size() != mBestBuffers.size()) {
                throw std::invalid_argument("EarlyStopping::restoreBestWeights buffer count mismatch");
            }
            for (std::size_t i = 0; i < params.size(); ++i) {
                if (params[i].name != mBestWeights[i].first ||
                    params[i].value.rows() != mBestWeights[i].second.rows() ||
                    params[i].value.cols() != mBestWeights[i].second.cols()) {
                    throw std::invalid_argument("EarlyStopping::restoreBestWeights parameter mismatch for " +
                                                params[i].name);
                }
            }
            for (std::size_t i = 0; i < buffers.size(); ++i) {
                if (buffers[i].name != mBestBuffers[i].first ||
                    buffers[i].value.rows() != mBestBuffers[i].second.rows() ||
                    buffers[i].value.cols() != mBestBuffers[i].second.cols()) {
                    throw std::invalid_argument("EarlyStopping::restoreBestWeights buffer mismatch for " +
                                                buffers[i].name);
                }
            }
            for (std::size_t i = 0; i < params.size(); ++i) {
                params[i].value = mBestWeights[i].second;
            }
            for (std::size_t i = 0; i < buffers.size(); ++i) {
                buffers[i].value = mBestBuffers[i].second;
            }
            return;
        }
        if (mHasBest && mCheckpointPath.has_value()) {
            (void)loadModelWeights(network, *mCheckpointPath);
            return;
        }
        throw std::logic_error("EarlyStopping has no recorded best weights to restore");
    }

  private:
    static void validateLoss(NumericType valLoss) {
        if (!std::isfinite(valLoss)) {
            throw std::invalid_argument("EarlyStopping::step requires a finite validation loss");
        }
    }

    [[nodiscard]] bool isImprovement(NumericType valLoss) const noexcept {
        return !mHasBest || (valLoss < mBestLoss - mMinDelta);
    }

    void commitStepState(NumericType valLoss, std::size_t nextStep, bool improved) noexcept {
        mSteps = nextStep;
        if (improved) {
            mHasBest = true;
            mBestLoss = valLoss;
            mBestStep = nextStep;
            mBadEpochs = 0;
            mShouldStop = false;
        } else {
            ++mBadEpochs;
            if (mBadEpochs >= mPatience) {
                mShouldStop = true;
            }
        }
    }

    [[nodiscard]] static std::vector<std::pair<std::string, MatrixXType>> snapshotWeights(NetworkType const& network) {
        const auto params = network.namedConstParameters();
        std::vector<std::pair<std::string, MatrixXType>> snapshot;
        snapshot.reserve(params.size());
        for (auto const& param : params) {
            snapshot.emplace_back(param.name, MatrixXType(param.value));
        }
        return snapshot;
    }

    [[nodiscard]] static std::vector<std::pair<std::string, MatrixXType>> snapshotBuffers(NetworkType const& network) {
        const auto buffers = network.namedConstBuffers();
        std::vector<std::pair<std::string, MatrixXType>> snapshot;
        snapshot.reserve(buffers.size());
        for (auto const& buffer : buffers) {
            snapshot.emplace_back(buffer.name, MatrixXType(buffer.value));
        }
        return snapshot;
    }

    std::size_t mPatience{1};
    NumericType mMinDelta{NumericType{0}};
    std::optional<std::filesystem::path> mCheckpointPath;
    bool mHasBest{false};
    bool mShouldStop{false};
    NumericType mBestLoss{std::numeric_limits<NumericType>::infinity()};
    std::size_t mBestStep{0};
    std::size_t mSteps{0};
    std::size_t mBadEpochs{0};
    bool mHasWeightSnapshot{false};
    std::vector<std::pair<std::string, MatrixXType>> mBestWeights;
    std::vector<std::pair<std::string, MatrixXType>> mBestBuffers;
};

} // namespace nnet
