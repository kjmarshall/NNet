#pragma once

#include "layers/base-layer.hpp"
#include "utils/concepts.hpp"
#include "utils/numeric-traits.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iostream>
#include <nlohmann/json.hpp>
#include <random>
#include <stdexcept>
#include <string>

namespace nnet {

/**
 * Inverted Dropout layer (Srivastava et al., 2014):
 *   - Training (forward / backward): independently zeroes activations with probability dropProb
 *     and scales surviving activations by 1 / (1 - dropProb) so E[y] = x.
 *   - Inference (predict): deterministic identity pass (no global train/eval flag required).
 */
template <NumericTraitsLike NumericTraitsType> class DropoutLayer final : public BaseLayer<NumericTraitsType> {
  public:
    using BaseLayerType = BaseLayer<NumericTraitsType>;
    using NumericType = typename BaseLayerType::NumericType;
    using MatrixXType = typename BaseLayerType::MatrixXType;
    using RandomEngineType = std::mt19937;

    explicit DropoutLayer(std::size_t numFeatures, NumericType dropProb = NumericType{0.5})
        : BaseLayerType(numFeatures, numFeatures, LayerType::REGULARIZATION), mDropProb(dropProb),
          mUniformDist(NumericType{0}, NumericType{1}) {
        validateDropProb();
        std::random_device rdev;
        std::array<std::seed_seq::result_type, RandomEngineType::state_size> data{};
        std::ranges::generate(data, std::ref(rdev));
        std::seed_seq seedSeq(data.begin(), data.end());
        mRng.seed(seedSeq);
    }

    DropoutLayer(std::size_t numFeatures, NumericType dropProb, std::uint64_t seed)
        : BaseLayerType(numFeatures, numFeatures, LayerType::REGULARIZATION), mDropProb(dropProb),
          mUniformDist(NumericType{0}, NumericType{1}) {
        validateDropProb();
        reseed(seed);
    }

    [[nodiscard]] std::string typeName() const override { return "dropout"; }
    [[nodiscard]] NumericType dropProb() const noexcept { return mDropProb; }
    [[nodiscard]] MatrixXType const& lastMask() const noexcept { return mMask; }

    void reseed(std::uint64_t seed) {
        const auto lo = static_cast<std::uint32_t>(seed & 0xFFFFFFFFULL);
        const auto hi = static_cast<std::uint32_t>((seed >> 32U) & 0xFFFFFFFFULL);
        std::seed_seq seedSeq{lo, hi};
        mRng.seed(seedSeq);
    }

    [[nodiscard]] nlohmann::json config() const override {
        return nlohmann::json{
            {"type", typeName()},
            {"num_features", this->numInputs()},
            {"drop_prob", mDropProb},
        };
    }

    [[nodiscard]] MatrixXType predict(MatrixXType const& input) const override {
        validateInput(input);
        return input;
    }

    [[nodiscard]] MatrixXType forward(MatrixXType const& input) override {
        validateInput(input);
        if (mDropProb == NumericType{0}) {
            mMask = MatrixXType::Ones(input.rows(), input.cols());
            return input;
        }
        const NumericType keepProb = NumericType{1} - mDropProb;
        const NumericType scale = NumericType{1} / keepProb;
        mMask.resize(input.rows(), input.cols());
        for (Eigen::Index col = 0; col < input.cols(); ++col) {
            for (Eigen::Index row = 0; row < input.rows(); ++row) {
                mMask(row, col) = (mUniformDist(mRng) < keepProb) ? scale : NumericType{0};
            }
        }
        return input.cwiseProduct(mMask);
    }

    [[nodiscard]] MatrixXType backward(MatrixXType const& upstreamDelta) override {
        if (mMask.size() == 0) {
            throw std::logic_error("DropoutLayer::backward called before forward");
        }
        if (upstreamDelta.rows() != mMask.rows() || upstreamDelta.cols() != mMask.cols()) {
            throw std::invalid_argument("DropoutLayer::backward upstream gradient shape mismatch");
        }
        return upstreamDelta.cwiseProduct(mMask);
    }

    void printLayerInfo(std::ostream& os = std::cout) const override {
        os << "Layer Type: " << this->layerType() << " (" << typeName() << ")\n";
        os << "Features: " << this->numInputs() << " (drop_prob=" << mDropProb << ")\n";
    }

    [[nodiscard]] bool equalTo(BaseLayerType const& other) const override {
        auto const* drop = dynamic_cast<DropoutLayer const*>(&other);
        if (drop == nullptr) {
            return false;
        }
        return mDropProb == drop->mDropProb;
    }

  private:
    void validateDropProb() const {
        if (!std::isfinite(mDropProb) || mDropProb < NumericType{0} || mDropProb >= NumericType{1}) {
            throw std::invalid_argument("DropoutLayer requires dropProb in [0, 1)");
        }
    }

    void validateInput(MatrixXType const& input) const {
        if (input.rows() != static_cast<Eigen::Index>(this->numInputs()) || input.cols() == 0) {
            throw std::invalid_argument("DropoutLayer input shape mismatch");
        }
    }

    NumericType mDropProb;
    RandomEngineType mRng;
    std::uniform_real_distribution<NumericType> mUniformDist;
    MatrixXType mMask;
};

} // namespace nnet
