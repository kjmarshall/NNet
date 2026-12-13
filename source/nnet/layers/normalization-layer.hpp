#pragma once

#include "layers/base-layer.hpp"
#include "utils/concepts.hpp"
#include "utils/numeric-traits.hpp"

#include <cmath>
#include <cstddef>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

namespace nnet {

/**
 * Per-sample feature normalization (Ba, Kiros, Hinton, 2016):
 *   x_hat_{ib} = (x_{ib} - mu_b) / sqrt(sigma_b^2 + eps),
 *   y_{ib}     = gamma_i * x_hat_{ib} + beta_i.
 *
 * Works identically for any batch size (including batchSize == 1 online learning),
 * requires no running statistics, and tags gamma/beta as ParamKind::NORM_PARAM
 * so weight decay and random weight initializers leave them intact.
 */
template <NumericTraitsLike NumericTraitsType> class LayerNormLayer final : public BaseLayer<NumericTraitsType> {
  public:
    using BaseLayerType = BaseLayer<NumericTraitsType>;
    using NumericType = typename BaseLayerType::NumericType;
    using VectorXType = typename BaseLayerType::VectorXType;
    using MatrixXType = typename BaseLayerType::MatrixXType;
    using RowArrayXType = typename NumericTraitsType::RowArrayXType;

    explicit LayerNormLayer(std::size_t numFeatures, NumericType eps = NumericType{1e-5})
        : BaseLayerType(numFeatures, numFeatures, LayerType::NORMALIZATION), mEps(eps),
          mGamma(VectorXType::Ones(static_cast<Eigen::Index>(numFeatures))),
          mGammaGrad(VectorXType::Zero(static_cast<Eigen::Index>(numFeatures))),
          mBeta(VectorXType::Zero(static_cast<Eigen::Index>(numFeatures))),
          mBetaGrad(VectorXType::Zero(static_cast<Eigen::Index>(numFeatures))) {
        if (!std::isfinite(mEps) || mEps <= NumericType{0}) {
            throw std::invalid_argument("LayerNormLayer requires finite positive eps");
        }
    }

    [[nodiscard]] std::string typeName() const override { return "layer_norm"; }
    [[nodiscard]] NumericType eps() const noexcept { return mEps; }

    [[nodiscard]] VectorXType& gamma() noexcept { return mGamma; }
    [[nodiscard]] VectorXType const& gamma() const noexcept { return mGamma; }
    [[nodiscard]] VectorXType& gammaGrad() noexcept { return mGammaGrad; }
    [[nodiscard]] VectorXType const& gammaGrad() const noexcept { return mGammaGrad; }

    [[nodiscard]] VectorXType& beta() noexcept { return mBeta; }
    [[nodiscard]] VectorXType const& beta() const noexcept { return mBeta; }
    [[nodiscard]] VectorXType& betaGrad() noexcept { return mBetaGrad; }
    [[nodiscard]] VectorXType const& betaGrad() const noexcept { return mBetaGrad; }

    [[nodiscard]] nlohmann::json config() const override {
        return nlohmann::json{
            {"type", typeName()},
            {"num_features", this->numInputs()},
            {"eps", mEps},
        };
    }

    [[nodiscard]] MatrixXType predict(MatrixXType const& input) const override {
        validateInput(input);
        const auto mean = input.colwise().mean();
        const MatrixXType centered = input.rowwise() - mean;
        const RowArrayXType invStd = (centered.array().square().colwise().mean() + mEps).rsqrt();
        const auto normalized = centered.array().rowwise() * invStd;
        return ((normalized.colwise() * mGamma.array()).colwise() + mBeta.array()).matrix();
    }

    [[nodiscard]] MatrixXType forward(MatrixXType const& input) override {
        validateInput(input);
        const auto mean = input.colwise().mean();
        const MatrixXType centered = input.rowwise() - mean;
        mCachedInvStd = (centered.array().square().colwise().mean() + mEps).rsqrt();
        mCachedNormalized = (centered.array().rowwise() * mCachedInvStd).matrix();
        return ((mCachedNormalized.array().colwise() * mGamma.array()).colwise() + mBeta.array()).matrix();
    }

    [[nodiscard]] MatrixXType backward(MatrixXType const& upstreamDelta) override {
        if (mCachedNormalized.size() == 0) {
            throw std::logic_error("LayerNormLayer::backward called before forward");
        }
        if (upstreamDelta.rows() != static_cast<Eigen::Index>(this->numOutputs()) ||
            upstreamDelta.cols() != mCachedNormalized.cols()) {
            throw std::invalid_argument("LayerNormLayer::backward upstream gradient shape mismatch");
        }

        mGammaGrad.noalias() += (upstreamDelta.array() * mCachedNormalized.array()).rowwise().sum().matrix();
        mBetaGrad.noalias() += upstreamDelta.rowwise().sum();

        const auto dHat = upstreamDelta.array().colwise() * mGamma.array();
        const auto meanDHat = dHat.colwise().mean();
        const auto meanDHatXHat = (dHat * mCachedNormalized.array()).colwise().mean();
        const auto dX = (dHat.rowwise() - meanDHat - (mCachedNormalized.array().rowwise() * meanDHatXHat)).rowwise() *
                        mCachedInvStd;
        return dX.matrix();
    }

    [[nodiscard]] std::vector<ParameterView<NumericType>> parameters() override {
        using MapType = typename ParameterView<NumericType>::MapType;
        std::vector<ParameterView<NumericType>> views;
        views.reserve(2);
        views.push_back(ParameterView<NumericType>{
            .name = "gamma",
            .value = MapType(mGamma.data(), mGamma.rows(), 1),
            .grad = MapType(mGammaGrad.data(), mGammaGrad.rows(), 1),
            .shape = {this->numOutputs()},
            .kind = ParamKind::NORM_PARAM,
            .fanIn = 0,
            .fanOut = 0,
        });
        views.push_back(ParameterView<NumericType>{
            .name = "beta",
            .value = MapType(mBeta.data(), mBeta.rows(), 1),
            .grad = MapType(mBetaGrad.data(), mBetaGrad.rows(), 1),
            .shape = {this->numOutputs()},
            .kind = ParamKind::NORM_PARAM,
            .fanIn = 0,
            .fanOut = 0,
        });
        return views;
    }

    [[nodiscard]] std::vector<ConstParameterView<NumericType>> constParameters() const override {
        using ConstMapType = typename ConstParameterView<NumericType>::ConstMapType;
        std::vector<ConstParameterView<NumericType>> views;
        views.reserve(2);
        views.push_back(ConstParameterView<NumericType>{
            .name = "gamma",
            .value = ConstMapType(mGamma.data(), mGamma.rows(), 1),
            .shape = {this->numOutputs()},
            .kind = ParamKind::NORM_PARAM,
        });
        views.push_back(ConstParameterView<NumericType>{
            .name = "beta",
            .value = ConstMapType(mBeta.data(), mBeta.rows(), 1),
            .shape = {this->numOutputs()},
            .kind = ParamKind::NORM_PARAM,
        });
        return views;
    }

    void printLayerInfo(std::ostream& os = std::cout) const override {
        os << "Layer Type: " << this->layerType() << " (" << typeName() << ")\n";
        os << "Features: " << this->numInputs() << " (eps=" << mEps << ")\n";
    }

    [[nodiscard]] bool equalTo(BaseLayerType const& other) const override {
        auto const* ln = dynamic_cast<LayerNormLayer const*>(&other);
        if (ln == nullptr) {
            return false;
        }
        return mEps == ln->mEps && mGamma == ln->mGamma && mBeta == ln->mBeta;
    }

  private:
    void validateInput(MatrixXType const& input) const {
        if (input.rows() != static_cast<Eigen::Index>(this->numInputs()) || input.cols() == 0) {
            throw std::invalid_argument("LayerNormLayer input shape mismatch");
        }
    }

    NumericType mEps;
    VectorXType mGamma;
    VectorXType mGammaGrad;
    VectorXType mBeta;
    VectorXType mBetaGrad;
    MatrixXType mCachedNormalized;
    RowArrayXType mCachedInvStd;
};

/**
 * Per-feature 1D Batch Normalization (Ioffe & Szegedy, 2015):
 *   - Training (forward): normalizes each feature using batch mean and biased batch variance
 *     (requires batchSize >= 2) and updates exponential moving average running_mean and
 *     Bessel-corrected running_var buffers.
 *   - Inference (predict): statelessly normalizes using running_mean and running_var
 *     (valid for any batchSize >= 1, with no global train/eval toggle needed).
 *
 * Exposes gamma/beta as ParamKind::NORM_PARAM and running_mean/running_var via buffers().
 */
template <NumericTraitsLike NumericTraitsType> class BatchNorm1dLayer final : public BaseLayer<NumericTraitsType> {
  public:
    using BaseLayerType = BaseLayer<NumericTraitsType>;
    using NumericType = typename BaseLayerType::NumericType;
    using VectorXType = typename BaseLayerType::VectorXType;
    using MatrixXType = typename BaseLayerType::MatrixXType;
    using ArrayXType = typename NumericTraitsType::ArrayXType;

    explicit BatchNorm1dLayer(std::size_t numFeatures, NumericType eps = NumericType{1e-5},
                              NumericType momentum = NumericType{0.1})
        : BaseLayerType(numFeatures, numFeatures, LayerType::NORMALIZATION), mEps(eps), mMomentum(momentum),
          mGamma(VectorXType::Ones(static_cast<Eigen::Index>(numFeatures))),
          mGammaGrad(VectorXType::Zero(static_cast<Eigen::Index>(numFeatures))),
          mBeta(VectorXType::Zero(static_cast<Eigen::Index>(numFeatures))),
          mBetaGrad(VectorXType::Zero(static_cast<Eigen::Index>(numFeatures))),
          mRunningMean(VectorXType::Zero(static_cast<Eigen::Index>(numFeatures))),
          mRunningVar(VectorXType::Ones(static_cast<Eigen::Index>(numFeatures))) {
        if (!std::isfinite(mEps) || mEps <= NumericType{0}) {
            throw std::invalid_argument("BatchNorm1dLayer requires finite positive eps");
        }
        if (!std::isfinite(mMomentum) || mMomentum <= NumericType{0} || mMomentum > NumericType{1}) {
            throw std::invalid_argument("BatchNorm1dLayer requires momentum in (0, 1]");
        }
    }

    [[nodiscard]] std::string typeName() const override { return "batch_norm_1d"; }
    [[nodiscard]] NumericType eps() const noexcept { return mEps; }
    [[nodiscard]] NumericType momentum() const noexcept { return mMomentum; }

    [[nodiscard]] VectorXType& gamma() noexcept { return mGamma; }
    [[nodiscard]] VectorXType const& gamma() const noexcept { return mGamma; }
    [[nodiscard]] VectorXType& gammaGrad() noexcept { return mGammaGrad; }
    [[nodiscard]] VectorXType const& gammaGrad() const noexcept { return mGammaGrad; }

    [[nodiscard]] VectorXType& beta() noexcept { return mBeta; }
    [[nodiscard]] VectorXType const& beta() const noexcept { return mBeta; }
    [[nodiscard]] VectorXType& betaGrad() noexcept { return mBetaGrad; }
    [[nodiscard]] VectorXType const& betaGrad() const noexcept { return mBetaGrad; }

    [[nodiscard]] VectorXType& runningMean() noexcept { return mRunningMean; }
    [[nodiscard]] VectorXType const& runningMean() const noexcept { return mRunningMean; }
    [[nodiscard]] VectorXType& runningVar() noexcept { return mRunningVar; }
    [[nodiscard]] VectorXType const& runningVar() const noexcept { return mRunningVar; }

    void resetRunningStats() noexcept {
        mRunningMean.setZero();
        mRunningVar.setOnes();
    }

    [[nodiscard]] nlohmann::json config() const override {
        return nlohmann::json{
            {"type", typeName()},
            {"num_features", this->numInputs()},
            {"eps", mEps},
            {"momentum", mMomentum},
        };
    }

    [[nodiscard]] MatrixXType predict(MatrixXType const& input) const override {
        validateInput(input, 1);
        if ((mRunningVar.array() + mEps <= NumericType{0}).any()) {
            throw std::domain_error("BatchNorm1dLayer running_var + eps must be strictly positive");
        }
        const ArrayXType invStd = (mRunningVar.array() + mEps).rsqrt();
        const auto normalized = (input.array().colwise() - mRunningMean.array()).colwise() * invStd;
        return ((normalized.colwise() * mGamma.array()).colwise() + mBeta.array()).matrix();
    }

    [[nodiscard]] MatrixXType forward(MatrixXType const& input) override {
        validateInput(input, 2);
        const Eigen::Index batchSize = input.cols();
        const VectorXType batchMean = input.rowwise().mean();
        const MatrixXType centered = input.colwise() - batchMean;
        const VectorXType batchVar = centered.array().square().rowwise().mean().matrix();
        mCachedInvStd = (batchVar.array() + mEps).rsqrt();
        mCachedNormalized = (centered.array().colwise() * mCachedInvStd).matrix();

        const NumericType unbiasedScale = static_cast<NumericType>(batchSize) / static_cast<NumericType>(batchSize - 1);
        mRunningMean = ((NumericType{1} - mMomentum) * mRunningMean) + (mMomentum * batchMean);
        mRunningVar = ((NumericType{1} - mMomentum) * mRunningVar) + (mMomentum * unbiasedScale * batchVar);

        return ((mCachedNormalized.array().colwise() * mGamma.array()).colwise() + mBeta.array()).matrix();
    }

    [[nodiscard]] MatrixXType backward(MatrixXType const& upstreamDelta) override {
        if (mCachedNormalized.size() == 0) {
            throw std::logic_error("BatchNorm1dLayer::backward called before forward");
        }
        if (upstreamDelta.rows() != static_cast<Eigen::Index>(this->numOutputs()) ||
            upstreamDelta.cols() != mCachedNormalized.cols()) {
            throw std::invalid_argument("BatchNorm1dLayer::backward upstream gradient shape mismatch");
        }

        mGammaGrad.noalias() += (upstreamDelta.array() * mCachedNormalized.array()).rowwise().sum().matrix();
        mBetaGrad.noalias() += upstreamDelta.rowwise().sum();

        const auto dHat = upstreamDelta.array().colwise() * mGamma.array();
        const auto meanDHat = dHat.rowwise().mean();
        const auto meanDHatXHat = (dHat * mCachedNormalized.array()).rowwise().mean();
        const auto dX = (dHat.colwise() - meanDHat - (mCachedNormalized.array().colwise() * meanDHatXHat)).colwise() *
                        mCachedInvStd;
        return dX.matrix();
    }

    [[nodiscard]] std::vector<ParameterView<NumericType>> parameters() override {
        using MapType = typename ParameterView<NumericType>::MapType;
        std::vector<ParameterView<NumericType>> views;
        views.reserve(2);
        views.push_back(ParameterView<NumericType>{
            .name = "gamma",
            .value = MapType(mGamma.data(), mGamma.rows(), 1),
            .grad = MapType(mGammaGrad.data(), mGammaGrad.rows(), 1),
            .shape = {this->numOutputs()},
            .kind = ParamKind::NORM_PARAM,
            .fanIn = 0,
            .fanOut = 0,
        });
        views.push_back(ParameterView<NumericType>{
            .name = "beta",
            .value = MapType(mBeta.data(), mBeta.rows(), 1),
            .grad = MapType(mBetaGrad.data(), mBetaGrad.rows(), 1),
            .shape = {this->numOutputs()},
            .kind = ParamKind::NORM_PARAM,
            .fanIn = 0,
            .fanOut = 0,
        });
        return views;
    }

    [[nodiscard]] std::vector<ConstParameterView<NumericType>> constParameters() const override {
        using ConstMapType = typename ConstParameterView<NumericType>::ConstMapType;
        std::vector<ConstParameterView<NumericType>> views;
        views.reserve(2);
        views.push_back(ConstParameterView<NumericType>{
            .name = "gamma",
            .value = ConstMapType(mGamma.data(), mGamma.rows(), 1),
            .shape = {this->numOutputs()},
            .kind = ParamKind::NORM_PARAM,
        });
        views.push_back(ConstParameterView<NumericType>{
            .name = "beta",
            .value = ConstMapType(mBeta.data(), mBeta.rows(), 1),
            .shape = {this->numOutputs()},
            .kind = ParamKind::NORM_PARAM,
        });
        return views;
    }

    [[nodiscard]] std::vector<BufferView<NumericType>> buffers() override {
        using MapType = typename BufferView<NumericType>::MapType;
        std::vector<BufferView<NumericType>> views;
        views.reserve(2);
        views.push_back(BufferView<NumericType>{
            .name = "running_mean",
            .value = MapType(mRunningMean.data(), mRunningMean.rows(), 1),
            .shape = {this->numOutputs()},
        });
        views.push_back(BufferView<NumericType>{
            .name = "running_var",
            .value = MapType(mRunningVar.data(), mRunningVar.rows(), 1),
            .shape = {this->numOutputs()},
        });
        return views;
    }

    [[nodiscard]] std::vector<ConstBufferView<NumericType>> constBuffers() const override {
        using ConstMapType = typename ConstBufferView<NumericType>::ConstMapType;
        std::vector<ConstBufferView<NumericType>> views;
        views.reserve(2);
        views.push_back(ConstBufferView<NumericType>{
            .name = "running_mean",
            .value = ConstMapType(mRunningMean.data(), mRunningMean.rows(), 1),
            .shape = {this->numOutputs()},
        });
        views.push_back(ConstBufferView<NumericType>{
            .name = "running_var",
            .value = ConstMapType(mRunningVar.data(), mRunningVar.rows(), 1),
            .shape = {this->numOutputs()},
        });
        return views;
    }

    void printLayerInfo(std::ostream& os = std::cout) const override {
        os << "Layer Type: " << this->layerType() << " (" << typeName() << ")\n";
        os << "Features: " << this->numInputs() << " (eps=" << mEps << ", momentum=" << mMomentum << ")\n";
    }

    [[nodiscard]] bool equalTo(BaseLayerType const& other) const override {
        auto const* bn = dynamic_cast<BatchNorm1dLayer const*>(&other);
        if (bn == nullptr) {
            return false;
        }
        return mEps == bn->mEps && mMomentum == bn->mMomentum && mGamma == bn->mGamma && mBeta == bn->mBeta &&
               mRunningMean == bn->mRunningMean && mRunningVar == bn->mRunningVar;
    }

  private:
    void validateInput(MatrixXType const& input, Eigen::Index minBatch) const {
        if (input.rows() != static_cast<Eigen::Index>(this->numInputs()) || input.cols() < minBatch) {
            throw std::invalid_argument(
                "BatchNorm1dLayer input shape mismatch (requires batchSize >= " + std::to_string(minBatch) + ")");
        }
    }

    NumericType mEps;
    NumericType mMomentum;
    VectorXType mGamma;
    VectorXType mGammaGrad;
    VectorXType mBeta;
    VectorXType mBetaGrad;
    VectorXType mRunningMean;
    VectorXType mRunningVar;
    MatrixXType mCachedNormalized;
    ArrayXType mCachedInvStd;
};

} // namespace nnet
