#pragma once

#include "layers/base-layer.hpp"
#include "utils/concepts.hpp"
#include "utils/numeric-traits.hpp"

#include <cstddef>
#include <iostream>
#include <memory>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace nnet {

/**
 * Sequential feedforward neural network owning a stack of polymorphic BaseLayer
 * instances. Depends strictly on the BaseLayer abstraction (DIP); concrete layer
 * reconstruction from JSON lives in serialization/layer-factory.hpp.
 */
template <NumericTraitsLike Traits = DoubleTraits> class NeuralNetwork {
  public:
    using NumericTraitsType = Traits;
    using NumericType = typename NumericTraitsType::NumericType;
    using VectorXType = typename NumericTraitsType::VectorXType;
    using MatrixXType = typename NumericTraitsType::MatrixXType;
    using BaseLayerType = BaseLayer<NumericTraitsType>;
    using BaseLayerPtrType = std::unique_ptr<BaseLayerType>;

    NeuralNetwork() = default;
    NeuralNetwork(NeuralNetwork const&) = delete;
    NeuralNetwork(NeuralNetwork&&) noexcept = default;
    NeuralNetwork& operator=(NeuralNetwork const&) = delete;
    NeuralNetwork& operator=(NeuralNetwork&&) noexcept = default;
    ~NeuralNetwork() = default;

    [[nodiscard]] auto begin() noexcept { return mLayers.begin(); }
    [[nodiscard]] auto begin() const noexcept { return mLayers.begin(); }
    [[nodiscard]] auto end() noexcept { return mLayers.end(); }
    [[nodiscard]] auto end() const noexcept { return mLayers.end(); }
    [[nodiscard]] auto rbegin() noexcept { return mLayers.rbegin(); }
    [[nodiscard]] auto rbegin() const noexcept { return mLayers.rbegin(); }
    [[nodiscard]] auto rend() noexcept { return mLayers.rend(); }
    [[nodiscard]] auto rend() const noexcept { return mLayers.rend(); }

    [[nodiscard]] bool empty() const noexcept { return mLayers.empty(); }
    [[nodiscard]] std::size_t numLayers() const noexcept { return mLayers.size(); }

    [[nodiscard]] BaseLayerType& layer(std::size_t index) { return *mLayers.at(index); }
    [[nodiscard]] BaseLayerType const& layer(std::size_t index) const { return *mLayers.at(index); }

    [[nodiscard]] std::size_t numInputs() const {
        if (mLayers.empty()) {
            throw std::logic_error("Cannot query numInputs on an empty NeuralNetwork");
        }
        return mLayers.front()->numInputs();
    }

    [[nodiscard]] std::size_t numOutputs() const {
        if (mLayers.empty()) {
            throw std::logic_error("Cannot query numOutputs on an empty NeuralNetwork");
        }
        return mLayers.back()->numOutputs();
    }

    void addLayer(BaseLayerPtrType layerPtr) {
        if (layerPtr == nullptr) {
            throw std::invalid_argument("NeuralNetwork::addLayer received a null layer");
        }
        if (!mLayers.empty()) {
            const std::size_t expectedInputs = mLayers.back()->numOutputs();
            if (layerPtr->numInputs() != expectedInputs) {
                throw std::invalid_argument("Layer input dimension mismatch: got " +
                                            std::to_string(layerPtr->numInputs()) + ", expected " +
                                            std::to_string(expectedInputs));
            }
        }
        mLayers.emplace_back(std::move(layerPtr));
    }

    template <typename LayerT, typename... Args> LayerT& emplaceLayer(Args&&... args) {
        auto layerPtr = std::make_unique<LayerT>(std::forward<Args>(args)...);
        auto* rawPtr = layerPtr.get();
        addLayer(std::move(layerPtr));
        return *rawPtr;
    }

    template <WeightInitializer<NumericTraitsType> InitType> void initialize(InitType& initializer) {
        for (auto& layerPtr : mLayers) {
            for (auto& param : layerPtr->parameters()) {
                if (param.kind == ParamKind::WEIGHT) {
                    MatrixXType weights(param.value.rows(), param.value.cols());
                    initializer.initWeightMat(weights, param.fanIn, param.fanOut);
                    param.value = weights;
                } else if (param.kind == ParamKind::BIAS) {
                    param.value.setZero();
                }
            }
        }
    }

    /// Stateless batched inference: input shape (numInputs x batchSize).
    [[nodiscard]] MatrixXType predictBatch(MatrixXType const& inputs) const {
        if (mLayers.empty()) {
            throw std::logic_error("Cannot run predict on an empty NeuralNetwork");
        }
        MatrixXType activations = inputs;
        for (auto const& layerPtr : mLayers) {
            activations = layerPtr->predict(activations);
        }
        return activations;
    }

    /// Stateless inference accepting either a column vector (returns VectorXType)
    /// or a matrix / Eigen expression batch (returns MatrixXType) without ambiguity.
    template <typename Derived> [[nodiscard]] auto predict(Eigen::MatrixBase<Derived> const& inputs) const {
        if constexpr (Derived::ColsAtCompileTime == 1) {
            MatrixXType batch(inputs.rows(), 1);
            batch.col(0) = inputs;
            VectorXType out = predictBatch(batch).col(0);
            return out;
        } else {
            return predictBatch(MatrixXType(inputs));
        }
    }

    /// Stateful batched forward pass (caches layer inputs/outputs for backward).
    [[nodiscard]] MatrixXType forward(MatrixXType const& inputs) {
        if (mLayers.empty()) {
            throw std::logic_error("Cannot run forward on an empty NeuralNetwork");
        }
        MatrixXType activations = inputs;
        for (auto& layerPtr : mLayers) {
            activations = layerPtr->forward(activations);
        }
        return activations;
    }

    /// Backpropagates upstream loss gradient through all layers in reverse order,
    /// accumulating parameter gradients and returning dL/d(network_input).
    MatrixXType backward(MatrixXType const& gradLoss) {
        if (mLayers.empty()) {
            throw std::logic_error("Cannot run backward on an empty NeuralNetwork");
        }
        MatrixXType delta = gradLoss;
        for (auto it = mLayers.rbegin(); it != mLayers.rend(); ++it) {
            delta = (*it)->backward(delta);
        }
        return delta;
    }

    void zeroGrad() {
        for (auto& layerPtr : mLayers) {
            layerPtr->zeroGrad();
        }
    }

    /// Returns mutable parameter views with canonical names ("layer.<idx>.<param>").
    [[nodiscard]] std::vector<ParameterView<NumericType>> namedParameters() {
        std::vector<ParameterView<NumericType>> result;
        for (std::size_t i = 0; i < mLayers.size(); ++i) {
            for (auto& param : mLayers[i]->parameters()) {
                param.name = "layer." + std::to_string(i) + "." + param.name;
                result.push_back(std::move(param));
            }
        }
        return result;
    }

    /// Returns const parameter views with canonical names ("layer.<idx>.<param>").
    [[nodiscard]] std::vector<ConstParameterView<NumericType>> namedConstParameters() const {
        std::vector<ConstParameterView<NumericType>> result;
        for (std::size_t i = 0; i < mLayers.size(); ++i) {
            for (auto& param : mLayers[i]->constParameters()) {
                param.name = "layer." + std::to_string(i) + "." + param.name;
                result.push_back(std::move(param));
            }
        }
        return result;
    }

    /// Returns mutable non-trainable state buffer views with canonical names ("layer.<idx>.<buffer>").
    [[nodiscard]] std::vector<BufferView<NumericType>> namedBuffers() {
        std::vector<BufferView<NumericType>> result;
        for (std::size_t i = 0; i < mLayers.size(); ++i) {
            for (auto& buffer : mLayers[i]->buffers()) {
                buffer.name = "layer." + std::to_string(i) + "." + buffer.name;
                result.push_back(std::move(buffer));
            }
        }
        return result;
    }

    /// Returns const non-trainable state buffer views with canonical names ("layer.<idx>.<buffer>").
    [[nodiscard]] std::vector<ConstBufferView<NumericType>> namedConstBuffers() const {
        std::vector<ConstBufferView<NumericType>> result;
        for (std::size_t i = 0; i < mLayers.size(); ++i) {
            for (auto& buffer : mLayers[i]->constBuffers()) {
                buffer.name = "layer." + std::to_string(i) + "." + buffer.name;
                result.push_back(std::move(buffer));
            }
        }
        return result;
    }

    [[nodiscard]] nlohmann::json architectureConfig() const {
        nlohmann::json layers = nlohmann::json::array();
        for (auto const& layerPtr : mLayers) {
            layers.push_back(layerPtr->config());
        }
        return layers;
    }

    void printNetworkInfo(std::ostream& os = std::cout) const {
        for (std::size_t i = 0; i < mLayers.size(); ++i) {
            os << "--- Layer " << i << " ---\n";
            mLayers[i]->printLayerInfo(os);
        }
    }

    [[nodiscard]] bool operator==(NeuralNetwork const& other) const {
        if (mLayers.size() != other.mLayers.size()) {
            return false;
        }
        for (std::size_t i = 0; i < mLayers.size(); ++i) {
            if (!(*mLayers[i] == *other.mLayers[i])) {
                return false;
            }
        }
        return true;
    }

  private:
    std::vector<BaseLayerPtrType> mLayers;
};

} // namespace nnet
