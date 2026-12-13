#pragma once

#include "networks/neural-network.hpp"
#include "utils/concepts.hpp"
#include "utils/numeric-traits.hpp"

#include <cmath>
#include <cstdint>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace nnet {

namespace details {

template <FloatingScalar T> void validatePositiveFinite(T value, char const* name) {
    if (!std::isfinite(value) || value <= T{0}) {
        throw std::invalid_argument(std::string(name) + " must be finite and positive");
    }
}

template <FloatingScalar T> void validateNonNegativeFinite(T value, char const* name) {
    if (!std::isfinite(value) || value < T{0}) {
        throw std::invalid_argument(std::string(name) + " must be finite and non-negative");
    }
}

template <FloatingScalar T> void validateUnitInterval(T value, char const* name) {
    if (!std::isfinite(value) || value < T{0} || value >= T{1}) {
        throw std::invalid_argument(std::string(name) + " must be in [0, 1)");
    }
}

} // namespace details

/**
 * Polymorphic optimizer interface decoupled from layer ownership.
 * Owns common step count and learning-rate contract (so schedulers operate
 * polymorphically on BaseOptimizer&) and queries parameters on each step via
 * NeuralNetwork::namedParameters().
 */
template <NumericTraitsLike NumericTraitsType = DoubleTraits> class BaseOptimizer {
  public:
    using NumericType = typename NumericTraitsType::NumericType;
    using MatrixXType = typename NumericTraitsType::MatrixXType;
    using NetworkType = NeuralNetwork<NumericTraitsType>;
    using StateDict = std::unordered_map<std::string, MatrixXType>;

    /**
     * RAII guard ensuring lookahead optimizers (e.g. Nesterov) restore original
     * weights if an exception interrupts forward/backward before commit().
     */
    class StepScope {
      public:
        StepScope(BaseOptimizer& optimizer, NetworkType& network) : mOptimizer(&optimizer), mNetwork(&network) {
            mOptimizer->applyInterimUpdate(*mNetwork);
        }

        StepScope(StepScope const&) = delete;
        StepScope& operator=(StepScope const&) = delete;
        StepScope(StepScope&& other) noexcept
            : mOptimizer(other.mOptimizer), mNetwork(other.mNetwork), mActive(other.mActive) {
            other.mActive = false;
        }
        StepScope& operator=(StepScope&&) = delete;

        ~StepScope() noexcept {
            if (mActive && mOptimizer != nullptr && mNetwork != nullptr) {
                try {
                    mOptimizer->revertInterimUpdate(*mNetwork);
                } catch (...) { // NOLINT(bugprone-empty-catch)
                    // Destructors must never propagate exceptions.
                }
            }
        }

        void commit() {
            if (mActive && mOptimizer != nullptr && mNetwork != nullptr) {
                mOptimizer->applyWeightUpdate(*mNetwork);
                mActive = false;
            }
        }

      private:
        BaseOptimizer* mOptimizer{nullptr};
        NetworkType* mNetwork{nullptr};
        bool mActive{true};
    };

    explicit BaseOptimizer(NumericType learningRate = NumericType{0.01}) : mLearningRate(learningRate) {
        details::validatePositiveFinite(mLearningRate, "learningRate");
    }

    BaseOptimizer(BaseOptimizer const&) = delete;
    BaseOptimizer(BaseOptimizer&&) noexcept = default;
    BaseOptimizer& operator=(BaseOptimizer const&) = delete;
    BaseOptimizer& operator=(BaseOptimizer&&) noexcept = default;
    virtual ~BaseOptimizer() = default;

    [[nodiscard]] virtual std::string typeName() const = 0;

    [[nodiscard]] NumericType learningRate() const noexcept { return mLearningRate; }
    virtual void setLearningRate(NumericType lr) {
        details::validatePositiveFinite(lr, "learningRate");
        mLearningRate = lr;
    }

    [[nodiscard]] std::uint64_t stepCount() const noexcept { return mStep; }

    virtual void zeroGrad(NetworkType& network) { network.zeroGrad(); }

    /// Begins an exception-safe optimization step (applies interim lookahead if applicable).
    [[nodiscard]] StepScope beginStep(NetworkType& network) { return StepScope(*this, network); }

    /// Direct weight update using already-accumulated gradients on network.
    void step(NetworkType& network) { applyWeightUpdate(network); }

    virtual void applyInterimUpdate(NetworkType& /*network*/) {}
    virtual void revertInterimUpdate(NetworkType& /*network*/) {}
    virtual void applyWeightUpdate(NetworkType& network) = 0;

    /// Export optimizer internal buffers for training checkpoints.
    [[nodiscard]] virtual StateDict stateDict() const { return {}; }

    /// Export optimizer type, learning rate, hyperparameters, and step count.
    [[nodiscard]] virtual nlohmann::json metadata() const {
        return nlohmann::json{
            {"type", typeName()},
            {"step", mStep},
            {"learning_rate", mLearningRate},
        };
    }

    /// Restore optimizer internal buffers and step count with strong exception safety.
    virtual void loadStateDict(StateDict const& /*state*/, nlohmann::json const& meta) {
        auto [newStep, newLr] = parseBaseMetadata(meta);
        mStep = newStep;
        mLearningRate = newLr;
    }

  protected:
    void incrementStep() noexcept { ++mStep; }
    void setStepCount(std::uint64_t step) noexcept { mStep = step; }
    void setLearningRateUnchecked(NumericType lr) noexcept { mLearningRate = lr; }

    [[nodiscard]] std::pair<std::uint64_t, NumericType> parseBaseMetadata(nlohmann::json const& meta) const {
        if (!meta.is_object() || !meta.contains("type") || meta.at("type").get<std::string>() != typeName()) {
            throw std::invalid_argument("Optimizer checkpoint type mismatch: expected " + typeName());
        }
        const auto newStep = meta.value("step", std::uint64_t{0});
        const auto newLr = meta.contains("learning_rate") ? meta.at("learning_rate").get<NumericType>() : mLearningRate;
        details::validatePositiveFinite(newLr, "learningRate");
        return {newStep, newLr};
    }

    static MatrixXType& getOrZeroBuffer(StateDict& buffers, std::string const& key, Eigen::Index rows,
                                        Eigen::Index cols) {
        auto it = buffers.find(key);
        if (it == buffers.end() || it->second.rows() != rows || it->second.cols() != cols) {
            it = buffers.insert_or_assign(key, MatrixXType::Zero(rows, cols)).first;
        }
        return it->second;
    }

  private:
    NumericType mLearningRate;
    std::uint64_t mStep{0};
};

} // namespace nnet
