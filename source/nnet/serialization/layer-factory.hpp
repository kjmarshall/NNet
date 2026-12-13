#pragma once

#include "layers/activation-layer.hpp"
#include "layers/base-layer.hpp"
#include "layers/dropout-layer.hpp"
#include "layers/fully-connected-layer.hpp"
#include "layers/normalization-layer.hpp"
#include "layers/residual-block.hpp"
#include "networks/neural-network.hpp"
#include "utils/concepts.hpp"
#include "utils/numeric-traits.hpp"

#include <functional>
#include <memory>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace nnet {

/**
 * Extensible Open/Closed factory reconstructing polymorphic layers and networks
 * from declarative JSON configs without coupling NeuralNetwork to concrete layers.
 */
template <NumericTraitsLike Traits = DoubleTraits> class LayerFactory {
  public:
    using NumericTraitsType = Traits;
    using NumericType = typename Traits::NumericType;
    using BaseLayerPtr = std::unique_ptr<BaseLayer<Traits>>;
    using LayerCreator = std::function<BaseLayerPtr(nlohmann::json const&)>;
    using CompositeLayerCreator = std::function<BaseLayerPtr(nlohmann::json const&, LayerFactory const&)>;
    using ActivationCreator = std::function<BaseLayerPtr(std::size_t numFeatures, nlohmann::json const& params)>;

    void registerLayer(std::string typeName, LayerCreator creator) {
        mLayerCreators.insert_or_assign(
            std::move(typeName),
            [fn = std::move(creator)](nlohmann::json const& cfg, LayerFactory const&) { return fn(cfg); });
    }

    void registerCompositeLayer(std::string typeName, CompositeLayerCreator creator) {
        mLayerCreators.insert_or_assign(std::move(typeName), std::move(creator));
    }

    void registerActivation(std::string activationName, ActivationCreator creator) {
        mActivationCreators.insert_or_assign(std::move(activationName), std::move(creator));
    }

    [[nodiscard]] BaseLayerPtr createLayer(nlohmann::json const& cfg) const {
        if (!cfg.is_object() || !cfg.contains("type")) {
            throw std::invalid_argument("Layer config must be a JSON object with a 'type' field");
        }
        const auto type = cfg.at("type").get<std::string>();
        if (type == "activation") {
            const auto actName = cfg.at("activation").get<std::string>();
            const auto numFeatures = cfg.at("num_features").get<std::size_t>();
            const auto params = cfg.contains("params") ? cfg.at("params") : nlohmann::json::object();
            auto const it = mActivationCreators.find(actName);
            if (it == mActivationCreators.end()) {
                throw std::invalid_argument("Unsupported activation type in config: " + actName);
            }
            return it->second(numFeatures, params);
        }

        auto const it = mLayerCreators.find(type);
        if (it == mLayerCreators.end()) {
            throw std::invalid_argument("Unsupported layer type in config: " + type);
        }
        return it->second(cfg, *this);
    }

    [[nodiscard]] NeuralNetwork<Traits> createNetwork(nlohmann::json const& layersJson) const {
        if (!layersJson.is_array()) {
            throw std::invalid_argument("Architecture config must be a JSON array of layers");
        }
        NeuralNetwork<Traits> network;
        for (auto const& layerCfg : layersJson) {
            network.addLayer(createLayer(layerCfg));
        }
        return network;
    }

    [[nodiscard]] static LayerFactory makeDefault() {
        LayerFactory factory;
        factory.registerLayer("fully_connected", [](nlohmann::json const& cfg) -> BaseLayerPtr {
            const auto numIn = cfg.at("num_inputs").get<std::size_t>();
            const auto numOut = cfg.at("num_outputs").get<std::size_t>();
            const auto layerType = cfg.contains("layer_type")
                                       ? layerTypeFromString(cfg.at("layer_type").get<std::string>())
                                       : LayerType::HIDDEN;
            return std::make_unique<FullyConnectedLayer<Traits>>(numIn, numOut, layerType);
        });

        factory.registerLayer("layer_norm", [](nlohmann::json const& cfg) -> BaseLayerPtr {
            const auto numFeatures = cfg.at("num_features").get<std::size_t>();
            const auto eps = cfg.value("eps", NumericType{1e-5});
            return std::make_unique<LayerNormLayer<Traits>>(numFeatures, eps);
        });

        factory.registerLayer("batch_norm_1d", [](nlohmann::json const& cfg) -> BaseLayerPtr {
            const auto numFeatures = cfg.at("num_features").get<std::size_t>();
            const auto eps = cfg.value("eps", NumericType{1e-5});
            const auto momentum = cfg.value("momentum", NumericType{0.1});
            return std::make_unique<BatchNorm1dLayer<Traits>>(numFeatures, eps, momentum);
        });

        factory.registerLayer("dropout", [](nlohmann::json const& cfg) -> BaseLayerPtr {
            const auto numFeatures = cfg.at("num_features").get<std::size_t>();
            const auto dropProb = cfg.value("drop_prob", NumericType{0.5});
            return std::make_unique<DropoutLayer<Traits>>(numFeatures, dropProb);
        });

        factory.registerCompositeLayer(
            "residual_block", [](nlohmann::json const& cfg, LayerFactory const& self) -> BaseLayerPtr {
                if (!cfg.contains("layers") || !cfg.at("layers").is_array()) {
                    throw std::invalid_argument("residual_block config requires a JSON array 'layers'");
                }
                std::vector<BaseLayerPtr> innerLayers;
                for (auto const& childCfg : cfg.at("layers")) {
                    innerLayers.push_back(self.createLayer(childCfg));
                }
                const auto layerType = cfg.contains("layer_type")
                                           ? layerTypeFromString(cfg.at("layer_type").get<std::string>())
                                           : LayerType::RESIDUAL;
                if (cfg.contains("shortcut") && !cfg.at("shortcut").is_null()) {
                    auto shortcut = self.createLayer(cfg.at("shortcut"));
                    return std::make_unique<ResidualBlock<Traits>>(std::move(innerLayers), std::move(shortcut),
                                                                   layerType);
                }
                return std::make_unique<ResidualBlock<Traits>>(std::move(innerLayers), /*useProjectionShortcut=*/false,
                                                               layerType);
            });

        factory.registerActivation("identity", [](std::size_t n, nlohmann::json const&) -> BaseLayerPtr {
            return std::make_unique<ActivationLayer<Traits, IdentityActivation>>(n);
        });
        factory.registerActivation("logistic", [](std::size_t n, nlohmann::json const&) -> BaseLayerPtr {
            return std::make_unique<ActivationLayer<Traits, LogisticActivation>>(n);
        });
        factory.registerActivation("tanh", [](std::size_t n, nlohmann::json const&) -> BaseLayerPtr {
            return std::make_unique<ActivationLayer<Traits, TanHActivation>>(n);
        });
        factory.registerActivation("arctan", [](std::size_t n, nlohmann::json const&) -> BaseLayerPtr {
            return std::make_unique<ActivationLayer<Traits, ArcTanActivation>>(n);
        });
        factory.registerActivation("relu", [](std::size_t n, nlohmann::json const&) -> BaseLayerPtr {
            return std::make_unique<ActivationLayer<Traits, ReLUActivation>>(n);
        });
        factory.registerActivation("leaky_relu", [](std::size_t n, nlohmann::json const& params) -> BaseLayerPtr {
            const auto alpha = params.value("alpha", NumericType{0.01});
            return std::make_unique<ActivationLayer<Traits, LeakyReLUActivation>>(n,
                                                                                  LeakyReLUActivation<Traits>(alpha));
        });
        factory.registerActivation("prelu", [](std::size_t n, nlohmann::json const& params) -> BaseLayerPtr {
            const auto alpha = params.value("alpha", NumericType{0.25});
            return std::make_unique<ActivationLayer<Traits, PReLUActivation>>(n, PReLUActivation<Traits>(alpha));
        });
        factory.registerActivation("elu", [](std::size_t n, nlohmann::json const& params) -> BaseLayerPtr {
            const auto alpha = params.value("alpha", NumericType{1.0});
            return std::make_unique<ActivationLayer<Traits, ELUActivation>>(n, ELUActivation<Traits>(alpha));
        });
        factory.registerActivation("gelu", [](std::size_t n, nlohmann::json const&) -> BaseLayerPtr {
            return std::make_unique<ActivationLayer<Traits, GELUActivation>>(n);
        });
        factory.registerActivation("silu", [](std::size_t n, nlohmann::json const&) -> BaseLayerPtr {
            return std::make_unique<ActivationLayer<Traits, SiLUActivation>>(n);
        });
        factory.registerActivation("sin", [](std::size_t n, nlohmann::json const& params) -> BaseLayerPtr {
            const auto omega0 = params.value("omega0", NumericType{1.0});
            return std::make_unique<ActivationLayer<Traits, SinActivation>>(n, SinActivation<Traits>(omega0));
        });
        factory.registerActivation("softmax", [](std::size_t n, nlohmann::json const&) -> BaseLayerPtr {
            return std::make_unique<ActivationLayer<Traits, SoftMaxActivation>>(n);
        });
        factory.registerActivation("log_softmax", [](std::size_t n, nlohmann::json const&) -> BaseLayerPtr {
            return std::make_unique<ActivationLayer<Traits, LogSoftMaxActivation>>(n);
        });

        return factory;
    }

  private:
    std::unordered_map<std::string, CompositeLayerCreator> mLayerCreators;
    std::unordered_map<std::string, ActivationCreator> mActivationCreators;
};

} // namespace nnet
