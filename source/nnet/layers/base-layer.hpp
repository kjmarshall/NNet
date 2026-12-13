#pragma once

#include "layers/parameter-view.hpp"
#include "utils/concepts.hpp"
#include "utils/numeric-traits.hpp"

#include <cstddef>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace nnet {

enum class LayerType : unsigned char {
    INPUT,
    HIDDEN,
    ACTIVATION,
    NORMALIZATION,
    REGULARIZATION,
    RESIDUAL,
    OUTPUT,
    UNKNOWN
};

[[nodiscard]] inline std::string_view toString(LayerType layerType) noexcept {
    switch (layerType) {
    case LayerType::INPUT:
        return "input";
    case LayerType::HIDDEN:
        return "hidden";
    case LayerType::ACTIVATION:
        return "activation";
    case LayerType::NORMALIZATION:
        return "normalization";
    case LayerType::REGULARIZATION:
        return "regularization";
    case LayerType::RESIDUAL:
        return "residual";
    case LayerType::OUTPUT:
        return "output";
    case LayerType::UNKNOWN:
        return "unknown";
    }
    return "unknown";
}

[[nodiscard]] inline LayerType layerTypeFromString(std::string_view name) {
    if (name == "input") {
        return LayerType::INPUT;
    }
    if (name == "hidden") {
        return LayerType::HIDDEN;
    }
    if (name == "activation") {
        return LayerType::ACTIVATION;
    }
    if (name == "normalization") {
        return LayerType::NORMALIZATION;
    }
    if (name == "regularization") {
        return LayerType::REGULARIZATION;
    }
    if (name == "residual") {
        return LayerType::RESIDUAL;
    }
    if (name == "output") {
        return LayerType::OUTPUT;
    }
    if (name == "unknown") {
        return LayerType::UNKNOWN;
    }
    throw std::invalid_argument("Unknown LayerType: " + std::string(name));
}

inline std::ostream& operator<<(std::ostream& os, LayerType layerType) {
    os << toString(layerType);
    return os;
}

/**
 * Polymorphic layer interface operating on column-major batches of shape
 * (numFeatures x batchSize).
 */
template <NumericTraitsLike NumericTraitsType> class BaseLayer {
  public:
    using BaseLayerType = BaseLayer<NumericTraitsType>;
    using NumericType = typename NumericTraitsType::NumericType;
    using VectorXType = typename NumericTraitsType::VectorXType;
    using MatrixXType = typename NumericTraitsType::MatrixXType;

    BaseLayer(std::size_t numInputs, std::size_t numOutputs, LayerType layerType)
        : mNumInputs(numInputs), mNumOutputs(numOutputs), mLayerType(layerType) {
        if (mNumInputs == 0 || mNumOutputs == 0) {
            throw std::invalid_argument("Layer input and output dimensions must be positive");
        }
    }

    BaseLayer(BaseLayer const&) = delete;
    BaseLayer(BaseLayer&&) = delete;
    BaseLayer& operator=(BaseLayer const&) = delete;
    BaseLayer& operator=(BaseLayer&&) = delete;
    virtual ~BaseLayer() = default;

    [[nodiscard]] std::size_t numInputs() const noexcept { return mNumInputs; }
    [[nodiscard]] std::size_t numOutputs() const noexcept { return mNumOutputs; }
    [[nodiscard]] LayerType layerType() const noexcept { return mLayerType; }

    [[nodiscard]] virtual std::string typeName() const = 0;
    [[nodiscard]] virtual nlohmann::json config() const = 0;

    /// Stateless batched inference: input shape (numInputs x batchSize) -> (numOutputs x batchSize).
    [[nodiscard]] virtual MatrixXType predict(MatrixXType const& input) const = 0;

    /// Stateful batched forward pass caching quantities required by backward().
    [[nodiscard]] virtual MatrixXType forward(MatrixXType const& input) = 0;

    /// Backpropagates upstream gradient (numOutputs x batchSize) -> (numInputs x batchSize)
    /// and accumulates gradients for any trainable parameters.
    [[nodiscard]] virtual MatrixXType backward(MatrixXType const& upstreamDelta) = 0;

    [[nodiscard]] virtual std::vector<ParameterView<NumericType>> parameters() { return {}; }
    [[nodiscard]] virtual std::vector<ConstParameterView<NumericType>> constParameters() const { return {}; }

    /// Non-trainable persistent state buffers (e.g. BatchNorm1d running statistics).
    [[nodiscard]] virtual std::vector<BufferView<NumericType>> buffers() { return {}; }
    [[nodiscard]] virtual std::vector<ConstBufferView<NumericType>> constBuffers() const { return {}; }

    [[nodiscard]] bool isTrainable() const { return !constParameters().empty(); }

    virtual void zeroGrad() {
        for (auto& param : parameters()) {
            param.grad.setZero();
        }
    }

    virtual void printLayerInfo(std::ostream& os = std::cout) const = 0;

    [[nodiscard]] virtual bool equalTo(BaseLayerType const& other) const = 0;

    [[nodiscard]] bool operator==(BaseLayerType const& other) const {
        return mNumInputs == other.mNumInputs && mNumOutputs == other.mNumOutputs && mLayerType == other.mLayerType &&
               this->equalTo(other);
    }

  private:
    std::size_t mNumInputs;
    std::size_t mNumOutputs;
    LayerType mLayerType;
};

} // namespace nnet
