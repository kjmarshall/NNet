#pragma once

#include "networks/neural-network.hpp"
#include "utils/concepts.hpp"
#include "utils/numeric-traits.hpp"

#include <cstdint>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace nnet {

/**
 * Polymorphic optimizer interface decoupled from layer ownership.
 * Parameters are queried on each step via NeuralNetwork::namedParameters(),
 * eliminating stale layer-pointer bugs and enabling clean state-dict checkpointing
 * for resumable and online training.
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
                } catch (...) {
                    // Never propagate exceptions from destructors.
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

    BaseOptimizer() = default;
    BaseOptimizer(BaseOptimizer const&) = delete;
    BaseOptimizer(BaseOptimizer&&) noexcept = default;
    BaseOptimizer& operator=(BaseOptimizer const&) = delete;
    BaseOptimizer& operator=(BaseOptimizer&&) noexcept = default;
    virtual ~BaseOptimizer() = default;

    [[nodiscard]] virtual std::string typeName() const = 0;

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

    /// Export optimizer type, hyperparameters, and step count.
    [[nodiscard]] virtual nlohmann::json metadata() const {
        return nlohmann::json{
            {"type", typeName()},
            {"step", mStep},
        };
    }

    /// Restore optimizer internal buffers and step count from a checkpoint.
    virtual void loadStateDict(StateDict const& /*state*/, nlohmann::json const& meta) {
        validateMetadataType(meta);
        mStep = meta.value("step", std::uint64_t{0});
    }

  protected:
    void incrementStep() noexcept { ++mStep; }
    void setStepCount(std::uint64_t step) noexcept { mStep = step; }

    void validateMetadataType(nlohmann::json const& meta) const {
        if (!meta.contains("type") || meta.at("type").get<std::string>() != typeName()) {
            throw std::invalid_argument("Optimizer checkpoint type mismatch: expected " + typeName());
        }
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
    std::uint64_t mStep{0};
};

} // namespace nnet
