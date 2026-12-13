#pragma once

#include "layers/activation-layer.hpp"
#include "layers/base-layer.hpp"
#include "layers/fully-connected-layer.hpp"
#include "utils/concepts.hpp"
#include "utils/numeric-traits.hpp"

#include <cstddef>
#include <functional>
#include <iostream>
#include <memory>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace nnet {

/**
 * Sequential feedforward neural network owning a stack of polymorphic layers.
 * Supports stateless batched/single-sample inference (predict), stateful
 * forward/backward training passes, uniform parameter iteration, and
 * declarative architecture serialization.
 */
template <NumericTraitsLike NumericTraitsType_ = DoubleTraits> class NeuralNetwork {
  public:
    using NumericTraitsType = NumericTraitsType_;
    using NumericType = typename NumericTraitsType::NumericType;
    using VectorXType = typename NumericTraitsType::VectorXType;
    using MatrixXType = typename NumericTraitsType::MatrixXType;
    using BaseLayerType = BaseLayer<NumericTraitsType>;
    using BaseLayerPtrType = std::unique_ptr<BaseLayerType>;
    using CustomLayerFactory = std::function<BaseLayerPtrType(nlohmann::json const&)>;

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

    [[nodiscard]] nlohmann::json architectureConfig() const {
        nlohmann::json layers = nlohmann::json::array();
        for (auto const& layerPtr : mLayers) {
            layers.push_back(layerPtr->config());
        }
        return layers;
    }

    [[nodiscard]] static NeuralNetwork fromArchitectureConfig(nlohmann::json const& layersJson,
                                                              CustomLayerFactory const& customFactory = {}) {
        if (!layersJson.is_array()) {
            throw std::invalid_argument("Architecture config must be a JSON array of layers");
        }
        NeuralNetwork network;
        for (auto const& layerCfg : layersJson) {
            network.addLayer(createLayerFromConfig(layerCfg, customFactory));
        }
        return network;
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
    [[nodiscard]] static BaseLayerPtrType createLayerFromConfig(nlohmann::json const& cfg,
                                                                CustomLayerFactory const& customFactory) {
        const auto type = cfg.at("type").get<std::string>();
        if (type == "fully_connected") {
            const auto numIn = cfg.at("num_inputs").get<std::size_t>();
            const auto numOut = cfg.at("num_outputs").get<std::size_t>();
            const auto layerType = cfg.contains("layer_type")
                                       ? layerTypeFromString(cfg.at("layer_type").get<std::string>())
                                       : LayerType::HIDDEN;
            return std::make_unique<FullyConnectedLayer<NumericTraitsType>>(numIn, numOut, layerType);
        }
        if (type == "activation") {
            const auto actName = cfg.at("activation").get<std::string>();
            const auto numFeatures = cfg.at("num_features").get<std::size_t>();
            const auto params = cfg.contains("params") ? cfg.at("params") : nlohmann::json::object();

            if (actName == "identity") {
                return std::make_unique<ActivationLayer<NumericTraitsType, IdentityActivation>>(numFeatures);
            }
            if (actName == "logistic") {
                return std::make_unique<ActivationLayer<NumericTraitsType, LogisticActivation>>(numFeatures);
            }
            if (actName == "tanh") {
                return std::make_unique<ActivationLayer<NumericTraitsType, TanHActivation>>(numFeatures);
            }
            if (actName == "arctan") {
                return std::make_unique<ActivationLayer<NumericTraitsType, ArcTanActivation>>(numFeatures);
            }
            if (actName == "relu") {
                return std::make_unique<ActivationLayer<NumericTraitsType, ReLUActivation>>(numFeatures);
            }
            if (actName == "leaky_relu") {
                const auto alpha = params.value("alpha", NumericType{0.01});
                return std::make_unique<ActivationLayer<NumericTraitsType, LeakyReLUActivation>>(
                    numFeatures, LeakyReLUActivation<NumericTraitsType>(alpha));
            }
            if (actName == "prelu") {
                const auto alpha = params.value("alpha", NumericType{0.25});
                return std::make_unique<ActivationLayer<NumericTraitsType, PReLUActivation>>(
                    numFeatures, PReLUActivation<NumericTraitsType>(alpha));
            }
            if (actName == "elu") {
                const auto alpha = params.value("alpha", NumericType{1.0});
                return std::make_unique<ActivationLayer<NumericTraitsType, ELUActivation>>(
                    numFeatures, ELUActivation<NumericTraitsType>(alpha));
            }
            if (actName == "gelu") {
                return std::make_unique<ActivationLayer<NumericTraitsType, GELUActivation>>(numFeatures);
            }
            if (actName == "softmax") {
                return std::make_unique<ActivationLayer<NumericTraitsType, SoftMaxActivation>>(numFeatures);
            }
            if (actName == "log_softmax") {
                return std::make_unique<ActivationLayer<NumericTraitsType, LogSoftMaxActivation>>(numFeatures);
            }
            throw std::invalid_argument("Unsupported activation type in config: " + actName);
        }
        if (customFactory) {
            return customFactory(cfg);
        }
        throw std::invalid_argument("Unsupported layer type in config: " + type);
    }

    std::vector<BaseLayerPtrType> mLayers;
};

} // namespace nnet
