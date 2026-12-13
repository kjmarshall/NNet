#pragma once

#include "layers/base-layer.hpp"
#include "utils/concepts.hpp"
#include "utils/numeric-traits.hpp"

#include <cstddef>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

namespace nnet {

/**
 * Dense affine layer computing Y = W * X + b for column-batched input X (in x B).
 * Weights have shape (numOutputs x numInputs) and biases have shape (numOutputs),
 * matching standard PyTorch / Safetensors layout.
 */
template <NumericTraitsLike NumericTraitsType> class FullyConnectedLayer final : public BaseLayer<NumericTraitsType> {
  public:
    using BaseLayerType = BaseLayer<NumericTraitsType>;
    using NumericType = typename BaseLayerType::NumericType;
    using VectorXType = typename BaseLayerType::VectorXType;
    using MatrixXType = typename BaseLayerType::MatrixXType;

    explicit FullyConnectedLayer(std::size_t numInputs, std::size_t numOutputs, LayerType layerType = LayerType::HIDDEN)
        : BaseLayerType(numInputs, numOutputs, layerType),
          mWeights(MatrixXType::Zero(static_cast<Eigen::Index>(numOutputs), static_cast<Eigen::Index>(numInputs))),
          mWeightGrad(MatrixXType::Zero(static_cast<Eigen::Index>(numOutputs), static_cast<Eigen::Index>(numInputs))),
          mBias(VectorXType::Zero(static_cast<Eigen::Index>(numOutputs))),
          mBiasGrad(VectorXType::Zero(static_cast<Eigen::Index>(numOutputs))) {}

    [[nodiscard]] std::string typeName() const override { return "fully_connected"; }

    [[nodiscard]] nlohmann::json config() const override {
        return nlohmann::json{
            {"type", typeName()},
            {"num_inputs", this->numInputs()},
            {"num_outputs", this->numOutputs()},
            {"layer_type", std::string(toString(this->layerType()))},
        };
    }

    [[nodiscard]] MatrixXType& weights() noexcept { return mWeights; }
    [[nodiscard]] MatrixXType const& weights() const noexcept { return mWeights; }
    [[nodiscard]] MatrixXType& weightGrad() noexcept { return mWeightGrad; }
    [[nodiscard]] MatrixXType const& weightGrad() const noexcept { return mWeightGrad; }

    [[nodiscard]] VectorXType& bias() noexcept { return mBias; }
    [[nodiscard]] VectorXType const& bias() const noexcept { return mBias; }
    [[nodiscard]] VectorXType& biasGrad() noexcept { return mBiasGrad; }
    [[nodiscard]] VectorXType const& biasGrad() const noexcept { return mBiasGrad; }

    [[nodiscard]] MatrixXType predict(MatrixXType const& input) const override {
        validateInput(input);
        return (mWeights * input).colwise() + mBias;
    }

    [[nodiscard]] MatrixXType forward(MatrixXType const& input) override {
        validateInput(input);
        mCachedInput = input;
        return (mWeights * mCachedInput).colwise() + mBias;
    }

    [[nodiscard]] MatrixXType backward(MatrixXType const& upstreamDelta) override {
        if (mCachedInput.size() == 0) {
            throw std::logic_error("FullyConnectedLayer::backward called before forward");
        }
        if (upstreamDelta.rows() != static_cast<Eigen::Index>(this->numOutputs()) ||
            upstreamDelta.cols() != mCachedInput.cols()) {
            throw std::invalid_argument("FullyConnectedLayer::backward upstream gradient shape mismatch");
        }
        mWeightGrad.noalias() += upstreamDelta * mCachedInput.transpose();
        mBiasGrad.noalias() += upstreamDelta.rowwise().sum();
        return mWeights.transpose() * upstreamDelta;
    }

    [[nodiscard]] std::vector<ParameterView<NumericType>> parameters() override {
        using MapType = typename ParameterView<NumericType>::MapType;
        std::vector<ParameterView<NumericType>> views;
        views.reserve(2);
        views.push_back(ParameterView<NumericType>{
            .name = "weight",
            .value = MapType(mWeights.data(), mWeights.rows(), mWeights.cols()),
            .grad = MapType(mWeightGrad.data(), mWeightGrad.rows(), mWeightGrad.cols()),
            .shape = {this->numOutputs(), this->numInputs()},
            .kind = ParamKind::WEIGHT,
            .fanIn = this->numInputs(),
            .fanOut = this->numOutputs(),
        });
        views.push_back(ParameterView<NumericType>{
            .name = "bias",
            .value = MapType(mBias.data(), mBias.rows(), 1),
            .grad = MapType(mBiasGrad.data(), mBiasGrad.rows(), 1),
            .shape = {this->numOutputs()},
            .kind = ParamKind::BIAS,
            .fanIn = this->numInputs(),
            .fanOut = this->numOutputs(),
        });
        return views;
    }

    [[nodiscard]] std::vector<ConstParameterView<NumericType>> constParameters() const override {
        using ConstMapType = typename ConstParameterView<NumericType>::ConstMapType;
        std::vector<ConstParameterView<NumericType>> views;
        views.reserve(2);
        views.push_back(ConstParameterView<NumericType>{
            .name = "weight",
            .value = ConstMapType(mWeights.data(), mWeights.rows(), mWeights.cols()),
            .shape = {this->numOutputs(), this->numInputs()},
            .kind = ParamKind::WEIGHT,
        });
        views.push_back(ConstParameterView<NumericType>{
            .name = "bias",
            .value = ConstMapType(mBias.data(), mBias.rows(), 1),
            .shape = {this->numOutputs()},
            .kind = ParamKind::BIAS,
        });
        return views;
    }

    void printLayerInfo(std::ostream& os = std::cout) const override {
        os << "Layer Type: " << this->layerType() << " (" << typeName() << ")\n";
        os << "Inputs, Outputs: " << this->numInputs() << ", " << this->numOutputs() << '\n';
        os << "Weight Matrix <rows=#outputs, cols=#inputs>: " << mWeights.rows() << ", " << mWeights.cols() << '\n';
        os << "Bias Vector <rows=#outputs>: " << mBias.rows() << '\n';
    }

    [[nodiscard]] bool equalTo(BaseLayerType const& other) const override {
        auto const* fc = dynamic_cast<FullyConnectedLayer const*>(&other);
        if (fc == nullptr) {
            return false;
        }
        return mWeights == fc->mWeights && mBias == fc->mBias;
    }

  private:
    void validateInput(MatrixXType const& input) const {
        if (input.rows() != static_cast<Eigen::Index>(this->numInputs()) || input.cols() == 0) {
            throw std::invalid_argument("FullyConnectedLayer input shape mismatch");
        }
    }

    MatrixXType mWeights;
    MatrixXType mWeightGrad;
    VectorXType mBias;
    VectorXType mBiasGrad;
    MatrixXType mCachedInput;
};

} // namespace nnet
