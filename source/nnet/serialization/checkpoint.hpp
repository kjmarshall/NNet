#pragma once

#include "networks/neural-network.hpp"
#include "optimizers/base-optimizer.hpp"
#include "serialization/safetensors.hpp"
#include "utils/concepts.hpp"
#include "utils/numeric-traits.hpp"

#include <filesystem>
#include <map>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>

namespace nnet {

namespace details {

constexpr char const* META_FORMAT_VERSION = "nnet.format_version";
constexpr char const* META_DTYPE = "nnet.dtype";
constexpr char const* META_ARCHITECTURE = "nnet.architecture";
constexpr char const* META_OPTIMIZER = "nnet.optimizer";
constexpr char const* OPT_PREFIX = "opt.";

template <NumericTraitsLike NumericTraitsType>
void applyModelTensors(NeuralNetwork<NumericTraitsType>& network, safetensors::SafetensorsFile const& file,
                       std::string const& prefix = "") {
    using NumericType = typename NumericTraitsType::NumericType;
    for (auto& param : network.namedParameters()) {
        const std::string key = prefix + param.name;
        auto const it = file.tensors.find(key);
        if (it == file.tensors.end()) {
            throw std::runtime_error("Checkpoint missing required model parameter tensor: " + key);
        }
        auto mat = safetensors::unpackMatrix<NumericType>(it->second, param.value.rows(), param.value.cols());
        param.value = mat;
    }
}

} // namespace details

/**
 * Saves a model's declarative architecture and named parameter tensors into a single
 * Safetensors file (compatible with Hugging Face safetensors / Python / PyTorch).
 */
template <NumericTraitsLike NumericTraitsType>
void saveModel(NeuralNetwork<NumericTraitsType> const& network, std::filesystem::path const& path,
               std::map<std::string, std::string> extraMetadata = {}) {
    using NumericType = typename NumericTraitsType::NumericType;
    safetensors::SafetensorsFile file;
    file.metadata = std::move(extraMetadata);
    file.metadata[details::META_FORMAT_VERSION] = "1";
    file.metadata[details::META_DTYPE] = std::string(safetensors::dtypeToString(safetensors::dtypeOf<NumericType>()));
    file.metadata[details::META_ARCHITECTURE] = network.architectureConfig().dump();

    for (auto const& param : network.namedConstParameters()) {
        file.tensors.emplace(param.name, safetensors::packMatrix<NumericType>(param.value, param.shape));
    }
    safetensors::writeSafetensors(path, file);
}

/**
 * Loads model weights from a Safetensors file into an existing network with matching topology.
 */
template <NumericTraitsLike NumericTraitsType>
std::map<std::string, std::string> loadModelWeights(NeuralNetwork<NumericTraitsType>& network,
                                                    std::filesystem::path const& path) {
    const auto file = safetensors::readSafetensors(path);
    details::applyModelTensors(network, file);
    return file.metadata;
}

/**
 * Reconstructs a NeuralNetwork's architecture and weights from a Safetensors file.
 */
template <NumericTraitsLike NumericTraitsType = DoubleTraits>
[[nodiscard]] NeuralNetwork<NumericTraitsType>
loadModel(std::filesystem::path const& path,
          typename NeuralNetwork<NumericTraitsType>::CustomLayerFactory const& customFactory = {}) {
    const auto file = safetensors::readSafetensors(path);
    auto const archIt = file.metadata.find(details::META_ARCHITECTURE);
    if (archIt == file.metadata.end()) {
        throw std::runtime_error("Safetensors file does not contain '" + std::string(details::META_ARCHITECTURE) +
                                 "' metadata");
    }
    const auto archJson = nlohmann::json::parse(archIt->second);
    auto network = NeuralNetwork<NumericTraitsType>::fromArchitectureConfig(archJson, customFactory);
    details::applyModelTensors(network, file);
    return network;
}

/**
 * Saves a full training checkpoint (model architecture + model weights + optimizer state buffers
 * and step counter) into one Safetensors file for seamless resume and online learning.
 */
template <NumericTraitsLike NumericTraitsType>
void saveCheckpoint(NeuralNetwork<NumericTraitsType> const& network, BaseOptimizer<NumericTraitsType> const& optimizer,
                    std::filesystem::path const& path, std::map<std::string, std::string> extraMetadata = {}) {
    using NumericType = typename NumericTraitsType::NumericType;
    safetensors::SafetensorsFile file;
    file.metadata = std::move(extraMetadata);
    file.metadata[details::META_FORMAT_VERSION] = "1";
    file.metadata[details::META_DTYPE] = std::string(safetensors::dtypeToString(safetensors::dtypeOf<NumericType>()));
    file.metadata[details::META_ARCHITECTURE] = network.architectureConfig().dump();
    file.metadata[details::META_OPTIMIZER] = optimizer.metadata().dump();

    for (auto const& param : network.namedConstParameters()) {
        file.tensors.emplace(param.name, safetensors::packMatrix<NumericType>(param.value, param.shape));
    }

    for (auto const& [stateName, stateMat] : optimizer.stateDict()) {
        file.tensors.emplace(std::string(details::OPT_PREFIX) + stateName,
                             safetensors::packMatrix<NumericType>(stateMat));
    }

    safetensors::writeSafetensors(path, file);
}

/**
 * Restores model weights and optimizer state from a training checkpoint into an existing
 * network and optimizer. Returns the stored metadata map (e.g. epoch, loss, custom tags).
 */
template <NumericTraitsLike NumericTraitsType>
std::map<std::string, std::string> loadCheckpoint(NeuralNetwork<NumericTraitsType>& network,
                                                  BaseOptimizer<NumericTraitsType>& optimizer,
                                                  std::filesystem::path const& path) {
    using NumericType = typename NumericTraitsType::NumericType;
    const auto file = safetensors::readSafetensors(path);
    details::applyModelTensors(network, file);

    auto const optIt = file.metadata.find(details::META_OPTIMIZER);
    if (optIt == file.metadata.end()) {
        throw std::runtime_error("Checkpoint does not contain optimizer metadata");
    }
    const auto optMeta = nlohmann::json::parse(optIt->second);

    typename BaseOptimizer<NumericTraitsType>::StateDict optState;
    const std::string prefix(details::OPT_PREFIX);
    for (auto const& [key, record] : file.tensors) {
        if (key.starts_with(prefix)) {
            optState.emplace(key.substr(prefix.size()), safetensors::unpackMatrix<NumericType>(record));
        }
    }
    optimizer.loadStateDict(optState, optMeta);
    return file.metadata;
}

/**
 * Reconstructs a NeuralNetwork from a training checkpoint and restores optimizer state.
 */
template <NumericTraitsLike NumericTraitsType = DoubleTraits>
[[nodiscard]] NeuralNetwork<NumericTraitsType>
loadCheckpointModel(std::filesystem::path const& path, BaseOptimizer<NumericTraitsType>& optimizer,
                    typename NeuralNetwork<NumericTraitsType>::CustomLayerFactory const& customFactory = {}) {
    auto network = loadModel<NumericTraitsType>(path, customFactory);
    (void)loadCheckpoint(network, optimizer, path);
    return network;
}

} // namespace nnet
