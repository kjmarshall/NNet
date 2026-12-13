#pragma once

#include "networks/neural-network.hpp"
#include "optimizers/base-optimizer.hpp"
#include "optimizers/lr-scheduler.hpp"
#include "serialization/layer-factory.hpp"
#include "serialization/safetensors.hpp"
#include "utils/concepts.hpp"
#include "utils/numeric-traits.hpp"

#include <filesystem>
#include <map>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace nnet {

namespace details {

constexpr char const* META_FORMAT_VERSION = "nnet.format_version";
constexpr char const* SUPPORTED_FORMAT_VERSION = "1";
constexpr char const* META_DTYPE = "nnet.dtype";
constexpr char const* META_ARCHITECTURE = "nnet.architecture";
constexpr char const* META_OPTIMIZER = "nnet.optimizer";
constexpr char const* META_SCHEDULER = "nnet.scheduler";
constexpr char const* OPT_PREFIX = "opt.";

inline void validateFormatVersion(safetensors::SafetensorsFile const& file) {
    auto const verIt = file.metadata.find(META_FORMAT_VERSION);
    if (verIt != file.metadata.end() && verIt->second != SUPPORTED_FORMAT_VERSION) {
        throw std::runtime_error("Unsupported checkpoint format version: " + verIt->second);
    }
}

template <NumericTraitsLike NumericTraitsType> struct UnpackedModelState {
    using MatrixXType = typename NumericTraitsType::MatrixXType;
    std::vector<MatrixXType> params;
    std::vector<MatrixXType> buffers;
};

template <NumericTraitsLike NumericTraitsType>
[[nodiscard]] UnpackedModelState<NumericTraitsType> unpackModelTensors(NeuralNetwork<NumericTraitsType> const& network,
                                                                       safetensors::SafetensorsFile const& file,
                                                                       std::string const& prefix = "") {
    using NumericType = typename NumericTraitsType::NumericType;

    const auto params = network.namedConstParameters();
    const auto buffers = network.namedConstBuffers();
    UnpackedModelState<NumericTraitsType> unpacked;
    unpacked.params.reserve(params.size());
    unpacked.buffers.reserve(buffers.size());

    for (auto const& param : params) {
        const std::string key = prefix + param.name;
        auto const it = file.tensors.find(key);
        if (it == file.tensors.end()) {
            throw std::runtime_error("Checkpoint missing required model parameter tensor: " + key);
        }
        unpacked.params.push_back(
            safetensors::unpackMatrix<NumericType>(it->second, param.value.rows(), param.value.cols()));
    }

    for (auto const& buffer : buffers) {
        const std::string key = prefix + buffer.name;
        auto const it = file.tensors.find(key);
        if (it == file.tensors.end()) {
            throw std::runtime_error("Checkpoint missing required model state buffer tensor: " + key);
        }
        unpacked.buffers.push_back(
            safetensors::unpackMatrix<NumericType>(it->second, buffer.value.rows(), buffer.value.cols()));
    }

    return unpacked;
}

template <NumericTraitsLike NumericTraitsType>
void commitModelTensors(NeuralNetwork<NumericTraitsType>& network,
                        UnpackedModelState<NumericTraitsType> const& unpacked) {
    auto params = network.namedParameters();
    for (std::size_t i = 0; i < params.size(); ++i) {
        params[i].value = unpacked.params[i];
    }
    auto buffers = network.namedBuffers();
    for (std::size_t i = 0; i < buffers.size(); ++i) {
        buffers[i].value = unpacked.buffers[i];
    }
}

template <NumericTraitsLike NumericTraitsType>
[[nodiscard]] NeuralNetwork<NumericTraitsType> buildModelFromFile(safetensors::SafetensorsFile const& file,
                                                                  LayerFactory<NumericTraitsType> const& factory) {
    validateFormatVersion(file);
    auto const archIt = file.metadata.find(META_ARCHITECTURE);
    if (archIt == file.metadata.end()) {
        throw std::runtime_error("Safetensors file does not contain '" + std::string(META_ARCHITECTURE) + "' metadata");
    }
    const auto archJson = nlohmann::json::parse(archIt->second);
    auto network = factory.createNetwork(archJson);
    const auto unpacked = unpackModelTensors(network, file);
    commitModelTensors(network, unpacked);
    return network;
}

template <NumericTraitsLike NumericTraitsType>
void applyCheckpointFromFile(NeuralNetwork<NumericTraitsType>& network, BaseOptimizer<NumericTraitsType>& optimizer,
                             safetensors::SafetensorsFile const& file,
                             BaseLRScheduler<NumericTraitsType>* scheduler = nullptr) {
    using NumericType = typename NumericTraitsType::NumericType;
    validateFormatVersion(file);

    // Stage 1: Validate and unpack all model weights, optimizer state, and optional scheduler metadata
    // before mutating any object (strong exception safety).
    const auto unpackedWeights = unpackModelTensors(network, file);

    auto const optIt = file.metadata.find(META_OPTIMIZER);
    if (optIt == file.metadata.end()) {
        throw std::runtime_error("Checkpoint does not contain optimizer metadata");
    }
    const auto optMeta = nlohmann::json::parse(optIt->second);

    nlohmann::json schedMeta;
    if (scheduler != nullptr) {
        auto const schedIt = file.metadata.find(META_SCHEDULER);
        if (schedIt == file.metadata.end()) {
            throw std::runtime_error("Checkpoint does not contain scheduler metadata");
        }
        schedMeta = nlohmann::json::parse(schedIt->second);
        scheduler->validateMetadata(schedMeta);
    }

    typename BaseOptimizer<NumericTraitsType>::StateDict optState;
    const std::string prefix(OPT_PREFIX);
    for (auto const& [key, record] : file.tensors) {
        if (key.starts_with(prefix)) {
            optState.emplace(key.substr(prefix.size()), safetensors::unpackMatrix<NumericType>(record));
        }
    }

    // Stage 2: Load optimizer first (strongly exception-safe), then commit scheduler and model weights.
    optimizer.loadStateDict(optState, optMeta);
    if (scheduler != nullptr) {
        scheduler->loadMetadata(schedMeta);
    }
    commitModelTensors(network, unpackedWeights);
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
    file.metadata[details::META_FORMAT_VERSION] = details::SUPPORTED_FORMAT_VERSION;
    file.metadata[details::META_DTYPE] = std::string(safetensors::dtypeToString(safetensors::dtypeOf<NumericType>()));
    file.metadata[details::META_ARCHITECTURE] = network.architectureConfig().dump();

    for (auto const& param : network.namedConstParameters()) {
        file.tensors.emplace(param.name, safetensors::packMatrix<NumericType>(param.value, param.shape));
    }
    for (auto const& buffer : network.namedConstBuffers()) {
        file.tensors.emplace(buffer.name, safetensors::packMatrix<NumericType>(buffer.value, buffer.shape));
    }
    safetensors::writeSafetensors(path, file);
}

/**
 * Loads model weights from a Safetensors file into an existing network with matching topology.
 * Strongly exception-safe: leaves network untouched if any tensor is missing or mismatched.
 */
template <NumericTraitsLike NumericTraitsType>
std::map<std::string, std::string> loadModelWeights(NeuralNetwork<NumericTraitsType>& network,
                                                    std::filesystem::path const& path) {
    const auto file = safetensors::readSafetensors(path);
    details::validateFormatVersion(file);
    const auto unpacked = details::unpackModelTensors(network, file);
    details::commitModelTensors(network, unpacked);
    return file.metadata;
}

/**
 * Reconstructs a NeuralNetwork's architecture and weights from a Safetensors file.
 */
template <NumericTraitsLike NumericTraitsType = DoubleTraits>
[[nodiscard]] NeuralNetwork<NumericTraitsType>
loadModel(std::filesystem::path const& path,
          LayerFactory<NumericTraitsType> const& factory = LayerFactory<NumericTraitsType>::makeDefault()) {
    const auto file = safetensors::readSafetensors(path);
    return details::buildModelFromFile(file, factory);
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
    file.metadata[details::META_FORMAT_VERSION] = details::SUPPORTED_FORMAT_VERSION;
    file.metadata[details::META_DTYPE] = std::string(safetensors::dtypeToString(safetensors::dtypeOf<NumericType>()));
    file.metadata[details::META_ARCHITECTURE] = network.architectureConfig().dump();
    file.metadata[details::META_OPTIMIZER] = optimizer.metadata().dump();

    for (auto const& param : network.namedConstParameters()) {
        file.tensors.emplace(param.name, safetensors::packMatrix<NumericType>(param.value, param.shape));
    }
    for (auto const& buffer : network.namedConstBuffers()) {
        file.tensors.emplace(buffer.name, safetensors::packMatrix<NumericType>(buffer.value, buffer.shape));
    }

    for (auto const& [stateName, stateMat] : optimizer.stateDict()) {
        file.tensors.emplace(std::string(details::OPT_PREFIX) + stateName,
                             safetensors::packMatrix<NumericType>(stateMat));
    }

    safetensors::writeSafetensors(path, file);
}

/**
 * Saves a full training checkpoint including learning-rate scheduler metadata
 * into a single Safetensors file.
 */
template <NumericTraitsLike NumericTraitsType>
void saveCheckpoint(NeuralNetwork<NumericTraitsType> const& network, BaseOptimizer<NumericTraitsType> const& optimizer,
                    BaseLRScheduler<NumericTraitsType> const& scheduler, std::filesystem::path const& path,
                    std::map<std::string, std::string> extraMetadata = {}) {
    if (&scheduler.optimizer() != &optimizer) {
        throw std::invalid_argument("saveCheckpoint scheduler must be bound to the supplied optimizer");
    }
    extraMetadata[details::META_SCHEDULER] = scheduler.metadata().dump();
    saveCheckpoint(network, optimizer, path, std::move(extraMetadata));
}

/**
 * Restores model weights and optimizer state from a training checkpoint into an existing
 * network and optimizer. Strongly exception-safe: leaves both network and optimizer
 * untouched if validation or unpacking fails.
 */
template <NumericTraitsLike NumericTraitsType>
std::map<std::string, std::string> loadCheckpoint(NeuralNetwork<NumericTraitsType>& network,
                                                  BaseOptimizer<NumericTraitsType>& optimizer,
                                                  std::filesystem::path const& path) {
    const auto file = safetensors::readSafetensors(path);
    details::applyCheckpointFromFile(network, optimizer, file);
    return file.metadata;
}

/**
 * Restores model weights, optimizer state, and learning-rate scheduler state from a
 * training checkpoint. Strongly exception-safe across all three objects.
 */
template <NumericTraitsLike NumericTraitsType>
std::map<std::string, std::string>
loadCheckpoint(NeuralNetwork<NumericTraitsType>& network, BaseOptimizer<NumericTraitsType>& optimizer,
               BaseLRScheduler<NumericTraitsType>& scheduler, std::filesystem::path const& path) {
    if (&scheduler.optimizer() != &optimizer) {
        throw std::invalid_argument("loadCheckpoint scheduler must be bound to the supplied optimizer");
    }
    const auto file = safetensors::readSafetensors(path);
    details::applyCheckpointFromFile(network, optimizer, file, &scheduler);
    return file.metadata;
}

/**
 * Reconstructs a NeuralNetwork from a training checkpoint and restores optimizer state
 * in a single file read.
 */
template <NumericTraitsLike NumericTraitsType = DoubleTraits>
[[nodiscard]] NeuralNetwork<NumericTraitsType>
loadCheckpointModel(std::filesystem::path const& path, BaseOptimizer<NumericTraitsType>& optimizer,
                    LayerFactory<NumericTraitsType> const& factory = LayerFactory<NumericTraitsType>::makeDefault()) {
    const auto file = safetensors::readSafetensors(path);
    auto network = details::buildModelFromFile(file, factory);
    details::applyCheckpointFromFile(network, optimizer, file);
    return network;
}

/**
 * Reconstructs a NeuralNetwork from a training checkpoint and restores both optimizer
 * and learning-rate scheduler state in a single file read.
 */
template <NumericTraitsLike NumericTraitsType = DoubleTraits>
[[nodiscard]] NeuralNetwork<NumericTraitsType>
loadCheckpointModel(std::filesystem::path const& path, BaseOptimizer<NumericTraitsType>& optimizer,
                    BaseLRScheduler<NumericTraitsType>& scheduler,
                    LayerFactory<NumericTraitsType> const& factory = LayerFactory<NumericTraitsType>::makeDefault()) {
    if (&scheduler.optimizer() != &optimizer) {
        throw std::invalid_argument("loadCheckpointModel scheduler must be bound to the supplied optimizer");
    }
    const auto file = safetensors::readSafetensors(path);
    auto network = details::buildModelFromFile(file, factory);
    details::applyCheckpointFromFile(network, optimizer, file, &scheduler);
    return network;
}

} // namespace nnet
