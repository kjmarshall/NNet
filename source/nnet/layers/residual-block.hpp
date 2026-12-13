#pragma once

#include "layers/base-layer.hpp"
#include "layers/fully-connected-layer.hpp"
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
 * Residual block computing y = shortcut(x) + F(x), where F(x) is an owned sequential
 * stack of polymorphic BaseLayer instances and shortcut(x) is either identity (when
 * input and output dimensions match and no projection is requested) or a learnable
 * projection layer (automatically a FullyConnectedLayer when dimensions differ).
 *
 * Exposes all inner block and shortcut parameters/buffers recursively with canonical
 * prefixes ("block.<idx>.<name>" and "shortcut.<name>").
 */
template <NumericTraitsLike NumericTraitsType> class ResidualBlock final : public BaseLayer<NumericTraitsType> {
  public:
    using BaseLayerType = BaseLayer<NumericTraitsType>;
    using BaseLayerPtr = std::unique_ptr<BaseLayerType>;
    using NumericType = typename BaseLayerType::NumericType;
    using MatrixXType = typename BaseLayerType::MatrixXType;

    explicit ResidualBlock(std::vector<BaseLayerPtr> blockLayers, BaseLayerPtr shortcut = nullptr,
                           LayerType layerType = LayerType::RESIDUAL)
        : BaseLayerType(validateAndExtractInputs(blockLayers), validateAndExtractOutputs(blockLayers), layerType),
          mBlockLayers(std::move(blockLayers)), mShortcut(std::move(shortcut)) {
        if (mShortcut != nullptr) {
            if (mShortcut->numInputs() != this->numInputs() || mShortcut->numOutputs() != this->numOutputs()) {
                throw std::invalid_argument("ResidualBlock shortcut dimensions must match block input/output dims");
            }
        } else if (this->numInputs() != this->numOutputs()) {
            mShortcut = std::make_unique<FullyConnectedLayer<NumericTraitsType>>(this->numInputs(), this->numOutputs(),
                                                                                 LayerType::HIDDEN);
        }
    }

    ResidualBlock(std::vector<BaseLayerPtr> blockLayers, bool useProjectionShortcut,
                  LayerType layerType = LayerType::RESIDUAL)
        : BaseLayerType(validateAndExtractInputs(blockLayers), validateAndExtractOutputs(blockLayers), layerType),
          mBlockLayers(std::move(blockLayers)) {
        if (useProjectionShortcut) {
            mShortcut = std::make_unique<FullyConnectedLayer<NumericTraitsType>>(this->numInputs(), this->numOutputs(),
                                                                                 LayerType::HIDDEN);
        } else if (this->numInputs() != this->numOutputs()) {
            throw std::invalid_argument(
                "ResidualBlock with mismatched input/output dimensions requires a projection shortcut");
        }
    }

    [[nodiscard]] std::string typeName() const override { return "residual_block"; }

    [[nodiscard]] std::size_t numBlockLayers() const noexcept { return mBlockLayers.size(); }
    [[nodiscard]] BaseLayerType& blockLayer(std::size_t index) { return *mBlockLayers.at(index); }
    [[nodiscard]] BaseLayerType const& blockLayer(std::size_t index) const { return *mBlockLayers.at(index); }

    [[nodiscard]] bool hasShortcut() const noexcept { return mShortcut != nullptr; }
    [[nodiscard]] BaseLayerType* shortcut() noexcept { return mShortcut.get(); }
    [[nodiscard]] BaseLayerType const* shortcut() const noexcept { return mShortcut.get(); }

    [[nodiscard]] nlohmann::json config() const override {
        nlohmann::json layersJson = nlohmann::json::array();
        for (auto const& layerPtr : mBlockLayers) {
            layersJson.push_back(layerPtr->config());
        }
        return nlohmann::json{
            {"type", typeName()},
            {"num_inputs", this->numInputs()},
            {"num_outputs", this->numOutputs()},
            {"layer_type", std::string(toString(this->layerType()))},
            {"layers", std::move(layersJson)},
            {"shortcut", (mShortcut != nullptr) ? mShortcut->config() : nlohmann::json(nullptr)},
        };
    }

    [[nodiscard]] MatrixXType predict(MatrixXType const& input) const override {
        validateInput(input);
        MatrixXType fx = input;
        for (auto const& layerPtr : mBlockLayers) {
            fx = layerPtr->predict(fx);
        }
        if (mShortcut != nullptr) {
            return mShortcut->predict(input) + fx;
        }
        return input + fx;
    }

    [[nodiscard]] MatrixXType forward(MatrixXType const& input) override {
        validateInput(input);
        MatrixXType fx = input;
        for (auto& layerPtr : mBlockLayers) {
            fx = layerPtr->forward(fx);
        }
        MatrixXType out = (mShortcut != nullptr) ? (mShortcut->forward(input) + fx) : (input + fx);
        mCachedBatchSize = input.cols();
        mHasForward = true;
        return out;
    }

    [[nodiscard]] MatrixXType backward(MatrixXType const& upstreamDelta) override {
        if (!mHasForward) {
            throw std::logic_error("ResidualBlock::backward called before forward");
        }
        if (upstreamDelta.rows() != static_cast<Eigen::Index>(this->numOutputs()) ||
            upstreamDelta.cols() != mCachedBatchSize) {
            throw std::invalid_argument("ResidualBlock::backward upstream gradient shape mismatch");
        }

        MatrixXType dFx = upstreamDelta;
        for (auto it = mBlockLayers.rbegin(); it != mBlockLayers.rend(); ++it) {
            dFx = (*it)->backward(dFx);
        }
        if (mShortcut != nullptr) {
            return mShortcut->backward(upstreamDelta) + dFx;
        }
        return upstreamDelta + dFx;
    }

    [[nodiscard]] std::vector<ParameterView<NumericType>> parameters() override {
        std::vector<ParameterView<NumericType>> result;
        for (std::size_t i = 0; i < mBlockLayers.size(); ++i) {
            const std::string prefix = "block." + std::to_string(i) + ".";
            for (auto& param : mBlockLayers[i]->parameters()) {
                param.name = prefix + param.name;
                result.push_back(std::move(param));
            }
        }
        if (mShortcut != nullptr) {
            for (auto& param : mShortcut->parameters()) {
                param.name = "shortcut." + param.name;
                result.push_back(std::move(param));
            }
        }
        return result;
    }

    [[nodiscard]] std::vector<ConstParameterView<NumericType>> constParameters() const override {
        std::vector<ConstParameterView<NumericType>> result;
        for (std::size_t i = 0; i < mBlockLayers.size(); ++i) {
            const std::string prefix = "block." + std::to_string(i) + ".";
            for (auto& param : mBlockLayers[i]->constParameters()) {
                param.name = prefix + param.name;
                result.push_back(std::move(param));
            }
        }
        if (mShortcut != nullptr) {
            for (auto& param : mShortcut->constParameters()) {
                param.name = "shortcut." + param.name;
                result.push_back(std::move(param));
            }
        }
        return result;
    }

    [[nodiscard]] std::vector<BufferView<NumericType>> buffers() override {
        std::vector<BufferView<NumericType>> result;
        for (std::size_t i = 0; i < mBlockLayers.size(); ++i) {
            const std::string prefix = "block." + std::to_string(i) + ".";
            for (auto& buffer : mBlockLayers[i]->buffers()) {
                buffer.name = prefix + buffer.name;
                result.push_back(std::move(buffer));
            }
        }
        if (mShortcut != nullptr) {
            for (auto& buffer : mShortcut->buffers()) {
                buffer.name = "shortcut." + buffer.name;
                result.push_back(std::move(buffer));
            }
        }
        return result;
    }

    [[nodiscard]] std::vector<ConstBufferView<NumericType>> constBuffers() const override {
        std::vector<ConstBufferView<NumericType>> result;
        for (std::size_t i = 0; i < mBlockLayers.size(); ++i) {
            const std::string prefix = "block." + std::to_string(i) + ".";
            for (auto& buffer : mBlockLayers[i]->constBuffers()) {
                buffer.name = prefix + buffer.name;
                result.push_back(std::move(buffer));
            }
        }
        if (mShortcut != nullptr) {
            for (auto& buffer : mShortcut->constBuffers()) {
                buffer.name = "shortcut." + buffer.name;
                result.push_back(std::move(buffer));
            }
        }
        return result;
    }

    void printLayerInfo(std::ostream& os = std::cout) const override {
        os << "Layer Type: " << this->layerType() << " (" << typeName() << ")\n";
        os << "Inputs, Outputs: " << this->numInputs() << ", " << this->numOutputs()
           << " | Inner layers: " << mBlockLayers.size()
           << " | Shortcut: " << ((mShortcut != nullptr) ? mShortcut->typeName() : std::string("identity")) << '\n';
    }

    [[nodiscard]] bool equalTo(BaseLayerType const& other) const override {
        auto const* rb = dynamic_cast<ResidualBlock const*>(&other);
        if (rb == nullptr || mBlockLayers.size() != rb->mBlockLayers.size()) {
            return false;
        }
        if ((mShortcut == nullptr) != (rb->mShortcut == nullptr)) {
            return false;
        }
        for (std::size_t i = 0; i < mBlockLayers.size(); ++i) {
            if (!(*mBlockLayers[i] == *rb->mBlockLayers[i])) {
                return false;
            }
        }
        if (mShortcut != nullptr && !(*mShortcut == *rb->mShortcut)) {
            return false;
        }
        return true;
    }

  private:
    static void validateBlockLayers(std::vector<BaseLayerPtr> const& blockLayers) {
        if (blockLayers.empty()) {
            throw std::invalid_argument("ResidualBlock requires at least one inner layer");
        }
        for (std::size_t i = 0; i < blockLayers.size(); ++i) {
            if (blockLayers[i] == nullptr) {
                throw std::invalid_argument("ResidualBlock received a null inner layer");
            }
            if (i > 0 && blockLayers[i]->numInputs() != blockLayers[i - 1]->numOutputs()) {
                throw std::invalid_argument("ResidualBlock inner layer dimension mismatch at index " +
                                            std::to_string(i));
            }
        }
    }

    static std::size_t validateAndExtractInputs(std::vector<BaseLayerPtr> const& blockLayers) {
        validateBlockLayers(blockLayers);
        return blockLayers.front()->numInputs();
    }

    static std::size_t validateAndExtractOutputs(std::vector<BaseLayerPtr> const& blockLayers) {
        validateBlockLayers(blockLayers);
        return blockLayers.back()->numOutputs();
    }

    void validateInput(MatrixXType const& input) const {
        if (input.rows() != static_cast<Eigen::Index>(this->numInputs()) || input.cols() == 0) {
            throw std::invalid_argument("ResidualBlock input shape mismatch");
        }
    }

    std::vector<BaseLayerPtr> mBlockLayers;
    BaseLayerPtr mShortcut;
    Eigen::Index mCachedBatchSize{0};
    bool mHasForward{false};
};

} // namespace nnet
