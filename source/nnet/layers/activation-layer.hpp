#pragma once

#include "layers/base-layer.hpp"
#include "utils/concepts.hpp"
#include "utils/numeric-traits.hpp"

#include <cmath>
#include <cstddef>
#include <iostream>
#include <nlohmann/json.hpp>
#include <numbers>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace nnet {

template <typename Act, typename Traits>
concept HasTrainableActivationParameters =
    requires(Act& act, Act const& cAct, typename Traits::MatrixXType const& x, typename Traits::MatrixXType const& y,
             typename Traits::MatrixXType const& upstreamDelta) {
        { act.backwardAccumulate(x, y, upstreamDelta) } -> std::same_as<typename Traits::MatrixXType>;
        { act.parameters() } -> std::same_as<std::vector<ParameterView<typename Traits::NumericType>>>;
        { cAct.constParameters() } -> std::same_as<std::vector<ConstParameterView<typename Traits::NumericType>>>;
    };

template <NumericTraitsLike NumericTraitsType> struct IdentityActivation {
    using NumericType = typename NumericTraitsType::NumericType;
    using MatrixXType = typename NumericTraitsType::MatrixXType;

    [[nodiscard]] static constexpr std::string_view typeName() noexcept { return "identity"; }

    [[nodiscard]] MatrixXType forward(MatrixXType const& input) const { return input; }

    [[nodiscard]] MatrixXType backward(MatrixXType const& /*input*/, MatrixXType const& /*output*/,
                                       MatrixXType const& upstreamDelta) const {
        return upstreamDelta;
    }

    [[nodiscard]] nlohmann::json toConfig() const { return nlohmann::json::object(); }

    [[nodiscard]] bool operator==(IdentityActivation const&) const noexcept = default;
};

template <NumericTraitsLike NumericTraitsType> struct LogisticActivation {
    using NumericType = typename NumericTraitsType::NumericType;
    using MatrixXType = typename NumericTraitsType::MatrixXType;

    [[nodiscard]] static constexpr std::string_view typeName() noexcept { return "logistic"; }

    [[nodiscard]] MatrixXType forward(MatrixXType const& input) const {
        auto arr = input.array();
        auto pos = NumericType{1} / (NumericType{1} + (-arr.cwiseMax(NumericType{0})).exp());
        auto expNeg = arr.cwiseMin(NumericType{0}).exp();
        auto neg = expNeg / (NumericType{1} + expNeg);
        return (arr >= NumericType{0}).select(pos, neg).matrix();
    }

    [[nodiscard]] MatrixXType backward(MatrixXType const& /*input*/, MatrixXType const& output,
                                       MatrixXType const& upstreamDelta) const {
        return (upstreamDelta.array() * output.array() * (NumericType{1} - output.array())).matrix();
    }

    [[nodiscard]] nlohmann::json toConfig() const { return nlohmann::json::object(); }

    [[nodiscard]] bool operator==(LogisticActivation const&) const noexcept = default;
};

template <NumericTraitsLike NumericTraitsType> struct TanHActivation {
    using NumericType = typename NumericTraitsType::NumericType;
    using MatrixXType = typename NumericTraitsType::MatrixXType;

    [[nodiscard]] static constexpr std::string_view typeName() noexcept { return "tanh"; }

    [[nodiscard]] MatrixXType forward(MatrixXType const& input) const { return input.array().tanh().matrix(); }

    [[nodiscard]] MatrixXType backward(MatrixXType const& /*input*/, MatrixXType const& output,
                                       MatrixXType const& upstreamDelta) const {
        return (upstreamDelta.array() * (NumericType{1} - output.array().square())).matrix();
    }

    [[nodiscard]] nlohmann::json toConfig() const { return nlohmann::json::object(); }

    [[nodiscard]] bool operator==(TanHActivation const&) const noexcept = default;
};

template <NumericTraitsLike NumericTraitsType> struct ArcTanActivation {
    using NumericType = typename NumericTraitsType::NumericType;
    using MatrixXType = typename NumericTraitsType::MatrixXType;

    [[nodiscard]] static constexpr std::string_view typeName() noexcept { return "arctan"; }

    [[nodiscard]] MatrixXType forward(MatrixXType const& input) const { return input.array().atan().matrix(); }

    [[nodiscard]] MatrixXType backward(MatrixXType const& input, MatrixXType const& /*output*/,
                                       MatrixXType const& upstreamDelta) const {
        return (upstreamDelta.array() / (input.array().square() + NumericType{1})).matrix();
    }

    [[nodiscard]] nlohmann::json toConfig() const { return nlohmann::json::object(); }

    [[nodiscard]] bool operator==(ArcTanActivation const&) const noexcept = default;
};

template <NumericTraitsLike NumericTraitsType> struct ReLUActivation {
    using NumericType = typename NumericTraitsType::NumericType;
    using MatrixXType = typename NumericTraitsType::MatrixXType;

    [[nodiscard]] static constexpr std::string_view typeName() noexcept { return "relu"; }

    [[nodiscard]] MatrixXType forward(MatrixXType const& input) const { return input.cwiseMax(NumericType{0}); }

    [[nodiscard]] MatrixXType backward(MatrixXType const& input, MatrixXType const& /*output*/,
                                       MatrixXType const& upstreamDelta) const {
        return (input.array() > NumericType{0}).select(upstreamDelta, NumericType{0});
    }

    [[nodiscard]] nlohmann::json toConfig() const { return nlohmann::json::object(); }

    [[nodiscard]] bool operator==(ReLUActivation const&) const noexcept = default;
};

template <NumericTraitsLike NumericTraitsType> struct LeakyReLUActivation {
    using NumericType = typename NumericTraitsType::NumericType;
    using MatrixXType = typename NumericTraitsType::MatrixXType;

    explicit LeakyReLUActivation(NumericType alpha = NumericType{0.01}) : mAlpha(alpha) {
        if (!std::isfinite(mAlpha) || mAlpha < NumericType{0}) {
            throw std::invalid_argument("LeakyReLU alpha must be finite and non-negative, got " +
                                        std::to_string(mAlpha));
        }
    }

    [[nodiscard]] static constexpr std::string_view typeName() noexcept { return "leaky_relu"; }

    [[nodiscard]] NumericType alpha() const noexcept { return mAlpha; }

    [[nodiscard]] MatrixXType forward(MatrixXType const& input) const {
        return (input.array() > NumericType{0}).select(input, mAlpha * input);
    }

    [[nodiscard]] MatrixXType backward(MatrixXType const& input, MatrixXType const& /*output*/,
                                       MatrixXType const& upstreamDelta) const {
        return (input.array() > NumericType{0}).select(upstreamDelta, mAlpha * upstreamDelta);
    }

    [[nodiscard]] nlohmann::json toConfig() const { return nlohmann::json{{"alpha", mAlpha}}; }

    [[nodiscard]] bool operator==(LeakyReLUActivation const&) const noexcept = default;

  private:
    NumericType mAlpha{NumericType{0.01}};
};

/**
 * Genuine trainable Parametric ReLU with a learnable shared negative slope alpha.
 */
template <NumericTraitsLike NumericTraitsType> struct PReLUActivation {
    using NumericType = typename NumericTraitsType::NumericType;
    using VectorXType = typename NumericTraitsType::VectorXType;
    using MatrixXType = typename NumericTraitsType::MatrixXType;

    explicit PReLUActivation(NumericType initialAlpha = NumericType{0.25})
        : mAlpha(VectorXType::Constant(1, initialAlpha)), mAlphaGrad(VectorXType::Zero(1)) {
        if (!std::isfinite(initialAlpha)) {
            throw std::invalid_argument("PReLU alpha must be finite");
        }
    }

    [[nodiscard]] static constexpr std::string_view typeName() noexcept { return "prelu"; }

    [[nodiscard]] NumericType alpha() const noexcept { return mAlpha(0); }
    [[nodiscard]] NumericType alphaGrad() const noexcept { return mAlphaGrad(0); }
    void setAlpha(NumericType value) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument("PReLU alpha must be finite");
        }
        mAlpha(0) = value;
    }

    [[nodiscard]] MatrixXType forward(MatrixXType const& input) const {
        const NumericType slope = mAlpha(0);
        return (input.array() > NumericType{0}).select(input, slope * input);
    }

    [[nodiscard]] MatrixXType backward(MatrixXType const& input, MatrixXType const& /*output*/,
                                       MatrixXType const& upstreamDelta) const {
        const NumericType slope = mAlpha(0);
        return (input.array() > NumericType{0}).select(upstreamDelta, slope * upstreamDelta);
    }

    [[nodiscard]] MatrixXType backwardAccumulate(MatrixXType const& input, MatrixXType const& output,
                                                 MatrixXType const& upstreamDelta) {
        mAlphaGrad(0) +=
            (input.array() <= NumericType{0}).select(upstreamDelta.array() * input.array(), NumericType{0}).sum();
        return backward(input, output, upstreamDelta);
    }

    [[nodiscard]] std::vector<ParameterView<NumericType>> parameters() {
        using MapType = typename ParameterView<NumericType>::MapType;
        return {ParameterView<NumericType>{
            .name = "alpha",
            .value = MapType(mAlpha.data(), 1, 1),
            .grad = MapType(mAlphaGrad.data(), 1, 1),
            .shape = {1},
            .kind = ParamKind::ACTIVATION_PARAM,
            .fanIn = 0,
            .fanOut = 0,
        }};
    }

    [[nodiscard]] std::vector<ConstParameterView<NumericType>> constParameters() const {
        using ConstMapType = typename ConstParameterView<NumericType>::ConstMapType;
        return {ConstParameterView<NumericType>{
            .name = "alpha",
            .value = ConstMapType(mAlpha.data(), 1, 1),
            .shape = {1},
            .kind = ParamKind::ACTIVATION_PARAM,
        }};
    }

    [[nodiscard]] nlohmann::json toConfig() const { return nlohmann::json{{"alpha", mAlpha(0)}}; }

    [[nodiscard]] bool operator==(PReLUActivation const& other) const noexcept { return mAlpha == other.mAlpha; }

  private:
    VectorXType mAlpha;
    VectorXType mAlphaGrad;
};

template <NumericTraitsLike NumericTraitsType> struct ELUActivation {
    using NumericType = typename NumericTraitsType::NumericType;
    using MatrixXType = typename NumericTraitsType::MatrixXType;

    explicit ELUActivation(NumericType alpha = NumericType{1.0}) : mAlpha(alpha) {
        if (!std::isfinite(mAlpha) || mAlpha < NumericType{0}) {
            throw std::invalid_argument("ELU alpha must be finite and non-negative, got " + std::to_string(mAlpha));
        }
    }

    [[nodiscard]] static constexpr std::string_view typeName() noexcept { return "elu"; }

    [[nodiscard]] NumericType alpha() const noexcept { return mAlpha; }

    [[nodiscard]] MatrixXType forward(MatrixXType const& input) const {
        auto arr = input.array();
        auto neg = mAlpha * (arr.cwiseMin(NumericType{0}).exp() - NumericType{1});
        return (arr > NumericType{0}).select(arr, neg).matrix();
    }

    [[nodiscard]] MatrixXType backward(MatrixXType const& input, MatrixXType const& output,
                                       MatrixXType const& upstreamDelta) const {
        return (input.array() > NumericType{0})
            .select(upstreamDelta.array(), upstreamDelta.array() * (output.array() + mAlpha))
            .matrix();
    }

    [[nodiscard]] nlohmann::json toConfig() const { return nlohmann::json{{"alpha", mAlpha}}; }

    [[nodiscard]] bool operator==(ELUActivation const&) const noexcept = default;

  private:
    NumericType mAlpha{NumericType{1.0}};
};

template <NumericTraitsLike NumericTraitsType> struct GELUActivation {
    using NumericType = typename NumericTraitsType::NumericType;
    using MatrixXType = typename NumericTraitsType::MatrixXType;

    [[nodiscard]] static constexpr std::string_view typeName() noexcept { return "gelu"; }

    [[nodiscard]] MatrixXType forward(MatrixXType const& input) const {
        return input.unaryExpr([](NumericType x) {
            constexpr NumericType invSqrt2 = NumericType{1} / std::numbers::sqrt2_v<NumericType>;
            return NumericType{0.5} * x * (NumericType{1} + std::erf(x * invSqrt2));
        });
    }

    [[nodiscard]] MatrixXType backward(MatrixXType const& input, MatrixXType const& /*output*/,
                                       MatrixXType const& upstreamDelta) const {
        MatrixXType deriv = input.unaryExpr([](NumericType x) {
            constexpr NumericType invSqrt2 = NumericType{1} / std::numbers::sqrt2_v<NumericType>;
            constexpr NumericType invSqrt2Pi = std::numbers::inv_sqrtpi_v<NumericType> * invSqrt2;
            const NumericType cdf = NumericType{0.5} * (NumericType{1} + std::erf(x * invSqrt2));
            const NumericType pdf = invSqrt2Pi * std::exp(NumericType{-0.5} * x * x);
            return cdf + x * pdf;
        });
        return upstreamDelta.cwiseProduct(deriv);
    }

    [[nodiscard]] nlohmann::json toConfig() const { return nlohmann::json::object(); }

    [[nodiscard]] bool operator==(GELUActivation const&) const noexcept = default;
};

/**
 * SiLU / Swish activation: f(x) = x * sigmoid(x).
 * Uses overflow- and cancellation-safe sigmoid evaluation across all finite inputs.
 */
template <NumericTraitsLike NumericTraitsType> struct SiLUActivation {
    using NumericType = typename NumericTraitsType::NumericType;
    using MatrixXType = typename NumericTraitsType::MatrixXType;

    [[nodiscard]] static constexpr std::string_view typeName() noexcept { return "silu"; }

    [[nodiscard]] MatrixXType forward(MatrixXType const& input) const {
        auto arr = input.array();
        auto pos = NumericType{1} / (NumericType{1} + (-arr.cwiseMax(NumericType{0})).exp());
        auto expNeg = arr.cwiseMin(NumericType{0}).exp();
        auto neg = expNeg / (NumericType{1} + expNeg);
        auto sig = (arr >= NumericType{0}).select(pos, neg);
        return (arr * sig).matrix();
    }

    [[nodiscard]] MatrixXType backward(MatrixXType const& input, MatrixXType const& /*output*/,
                                       MatrixXType const& upstreamDelta) const {
        auto arr = input.array();
        auto expPos = (-arr.cwiseMax(NumericType{0})).exp();
        auto expNeg = arr.cwiseMin(NumericType{0}).exp();
        auto sig = (arr >= NumericType{0})
                       .select(NumericType{1} / (NumericType{1} + expPos), expNeg / (NumericType{1} + expNeg));
        auto oneMinusSig = (arr >= NumericType{0})
                               .select(expPos / (NumericType{1} + expPos), NumericType{1} / (NumericType{1} + expNeg));
        auto deriv = sig * (NumericType{1} + arr * oneMinusSig);
        return (upstreamDelta.array() * deriv).matrix();
    }

    [[nodiscard]] nlohmann::json toConfig() const { return nlohmann::json::object(); }

    [[nodiscard]] bool operator==(SiLUActivation const&) const noexcept = default;
};

/**
 * Periodic sinusoidal activation for SIREN (Sitzmann et al., NeurIPS 2020):
 *   f(x) = sin(omega0 * x),  f'(x) = omega0 * cos(omega0 * x).
 */
template <NumericTraitsLike NumericTraitsType> struct SinActivation {
    using NumericType = typename NumericTraitsType::NumericType;
    using MatrixXType = typename NumericTraitsType::MatrixXType;

    explicit SinActivation(NumericType omega0 = NumericType{1.0}) : mOmega0(omega0) {
        if (!std::isfinite(mOmega0) || mOmega0 <= NumericType{0}) {
            throw std::invalid_argument("SinActivation omega0 must be finite and positive, got " +
                                        std::to_string(mOmega0));
        }
    }

    [[nodiscard]] static constexpr std::string_view typeName() noexcept { return "sin"; }

    [[nodiscard]] NumericType omega0() const noexcept { return mOmega0; }

    [[nodiscard]] MatrixXType forward(MatrixXType const& input) const {
        return (mOmega0 * input.array()).sin().matrix();
    }

    [[nodiscard]] MatrixXType backward(MatrixXType const& input, MatrixXType const& /*output*/,
                                       MatrixXType const& upstreamDelta) const {
        return (upstreamDelta.array() * mOmega0 * (mOmega0 * input.array()).cos()).matrix();
    }

    [[nodiscard]] nlohmann::json toConfig() const { return nlohmann::json{{"omega0", mOmega0}}; }

    [[nodiscard]] bool operator==(SinActivation const&) const noexcept = default;

  private:
    NumericType mOmega0{NumericType{1.0}};
};

template <NumericTraitsLike NumericTraitsType> struct SoftMaxActivation {
    using NumericType = typename NumericTraitsType::NumericType;
    using MatrixXType = typename NumericTraitsType::MatrixXType;

    [[nodiscard]] static constexpr std::string_view typeName() noexcept { return "softmax"; }

    [[nodiscard]] MatrixXType forward(MatrixXType const& input) const {
        auto shifted = input.rowwise() - input.colwise().maxCoeff();
        auto exps = shifted.array().exp();
        return (exps.rowwise() / exps.colwise().sum()).matrix();
    }

    /// O(d * B) vector-Jacobian product: y * (delta - dot(y, delta)) per column.
    [[nodiscard]] MatrixXType backward(MatrixXType const& /*input*/, MatrixXType const& output,
                                       MatrixXType const& upstreamDelta) const {
        auto yArr = output.array();
        auto dArr = upstreamDelta.array();
        auto dots = (yArr * dArr).colwise().sum();
        return (yArr * (dArr.rowwise() - dots)).matrix();
    }

    [[nodiscard]] nlohmann::json toConfig() const { return nlohmann::json::object(); }

    [[nodiscard]] bool operator==(SoftMaxActivation const&) const noexcept = default;
};

template <NumericTraitsLike NumericTraitsType> struct LogSoftMaxActivation {
    using NumericType = typename NumericTraitsType::NumericType;
    using MatrixXType = typename NumericTraitsType::MatrixXType;

    [[nodiscard]] static constexpr std::string_view typeName() noexcept { return "log_softmax"; }

    [[nodiscard]] MatrixXType forward(MatrixXType const& input) const {
        auto shifted = input.rowwise() - input.colwise().maxCoeff();
        auto logSumExp = shifted.array().exp().colwise().sum().log();
        return (shifted.array().rowwise() - logSumExp).matrix();
    }

    /// Exact general VJP: delta - exp(y) * sum(delta) per column.
    [[nodiscard]] MatrixXType backward(MatrixXType const& /*input*/, MatrixXType const& output,
                                       MatrixXType const& upstreamDelta) const {
        auto probs = output.array().exp();
        auto sumDelta = upstreamDelta.array().colwise().sum();
        return (upstreamDelta.array() - probs.rowwise() * sumDelta).matrix();
    }

    [[nodiscard]] nlohmann::json toConfig() const { return nlohmann::json::object(); }

    [[nodiscard]] bool operator==(LogSoftMaxActivation const&) const noexcept = default;
};

static_assert(ActivationPolicy<IdentityActivation<DoubleTraits>, DoubleTraits>);
static_assert(ActivationPolicy<LogisticActivation<DoubleTraits>, DoubleTraits>);
static_assert(ActivationPolicy<TanHActivation<DoubleTraits>, DoubleTraits>);
static_assert(ActivationPolicy<ArcTanActivation<DoubleTraits>, DoubleTraits>);
static_assert(ActivationPolicy<ReLUActivation<DoubleTraits>, DoubleTraits>);
static_assert(ActivationPolicy<LeakyReLUActivation<DoubleTraits>, DoubleTraits>);
static_assert(ActivationPolicy<PReLUActivation<DoubleTraits>, DoubleTraits>);
static_assert(HasTrainableActivationParameters<PReLUActivation<DoubleTraits>, DoubleTraits>);
static_assert(ActivationPolicy<ELUActivation<DoubleTraits>, DoubleTraits>);
static_assert(ActivationPolicy<GELUActivation<DoubleTraits>, DoubleTraits>);
static_assert(ActivationPolicy<SiLUActivation<DoubleTraits>, DoubleTraits>);
static_assert(ActivationPolicy<SinActivation<DoubleTraits>, DoubleTraits>);
static_assert(ActivationPolicy<SoftMaxActivation<DoubleTraits>, DoubleTraits>);
static_assert(ActivationPolicy<LogSoftMaxActivation<DoubleTraits>, DoubleTraits>);

static_assert(ActivationPolicy<IdentityActivation<FloatTraits>, FloatTraits>);
static_assert(ActivationPolicy<ReLUActivation<FloatTraits>, FloatTraits>);
static_assert(ActivationPolicy<SiLUActivation<FloatTraits>, FloatTraits>);
static_assert(ActivationPolicy<SinActivation<FloatTraits>, FloatTraits>);
static_assert(ActivationPolicy<SoftMaxActivation<FloatTraits>, FloatTraits>);
static_assert(ActivationPolicy<LogSoftMaxActivation<FloatTraits>, FloatTraits>);

template <NumericTraitsLike NumericTraitsType, template <typename> class ActFun>
    requires ActivationPolicy<ActFun<NumericTraitsType>, NumericTraitsType>
class ActivationLayer final : public BaseLayer<NumericTraitsType> {
  public:
    using ActFunType = ActFun<NumericTraitsType>;
    using ActivationLayerType = ActivationLayer<NumericTraitsType, ActFun>;
    using BaseLayerType = BaseLayer<NumericTraitsType>;
    using NumericType = typename BaseLayerType::NumericType;
    using MatrixXType = typename BaseLayerType::MatrixXType;

    explicit ActivationLayer(std::size_t numFeatures, ActFunType actFun = ActFunType{})
        : BaseLayerType(numFeatures, numFeatures, LayerType::ACTIVATION), mActFun(std::move(actFun)) {}

    [[nodiscard]] std::string typeName() const override { return "activation:" + std::string(ActFunType::typeName()); }

    [[nodiscard]] nlohmann::json config() const override {
        nlohmann::json cfg{
            {"type", "activation"},
            {"activation", std::string(ActFunType::typeName())},
            {"num_features", this->numInputs()},
        };
        const auto paramsCfg = mActFun.toConfig();
        if (paramsCfg.is_object() && !paramsCfg.empty()) {
            cfg["params"] = paramsCfg;
        }
        return cfg;
    }

    [[nodiscard]] ActFunType& activation() noexcept { return mActFun; }
    [[nodiscard]] ActFunType const& activation() const noexcept { return mActFun; }

    [[nodiscard]] MatrixXType predict(MatrixXType const& input) const override {
        validateInput(input);
        return mActFun.forward(input);
    }

    [[nodiscard]] MatrixXType forward(MatrixXType const& input) override {
        validateInput(input);
        mCachedInput = input;
        mCachedOutput = mActFun.forward(mCachedInput);
        return mCachedOutput;
    }

    [[nodiscard]] MatrixXType backward(MatrixXType const& upstreamDelta) override {
        if (mCachedInput.size() == 0) {
            throw std::logic_error("ActivationLayer::backward called before forward");
        }
        if (upstreamDelta.rows() != static_cast<Eigen::Index>(this->numOutputs()) ||
            upstreamDelta.cols() != mCachedInput.cols()) {
            throw std::invalid_argument("ActivationLayer::backward upstream gradient shape mismatch");
        }
        if constexpr (HasTrainableActivationParameters<ActFunType, NumericTraitsType>) {
            return mActFun.backwardAccumulate(mCachedInput, mCachedOutput, upstreamDelta);
        } else {
            return mActFun.backward(mCachedInput, mCachedOutput, upstreamDelta);
        }
    }

    [[nodiscard]] std::vector<ParameterView<NumericType>> parameters() override {
        if constexpr (HasTrainableActivationParameters<ActFunType, NumericTraitsType>) {
            return mActFun.parameters();
        } else {
            return {};
        }
    }

    [[nodiscard]] std::vector<ConstParameterView<NumericType>> constParameters() const override {
        if constexpr (HasTrainableActivationParameters<ActFunType, NumericTraitsType>) {
            return mActFun.constParameters();
        } else {
            return {};
        }
    }

    void printLayerInfo(std::ostream& os = std::cout) const override {
        os << "Layer Type: " << this->layerType() << " (" << ActFunType::typeName() << ")\n";
        os << "Features: " << this->numInputs() << '\n';
    }

    [[nodiscard]] bool equalTo(BaseLayerType const& other) const override {
        auto const* actLayer = dynamic_cast<ActivationLayerType const*>(&other);
        if (actLayer == nullptr) {
            return false;
        }
        return mActFun == actLayer->mActFun;
    }

  private:
    void validateInput(MatrixXType const& input) const {
        if (input.rows() != static_cast<Eigen::Index>(this->numInputs()) || input.cols() == 0) {
            throw std::invalid_argument("ActivationLayer input shape mismatch");
        }
    }

    ActFunType mActFun;
    MatrixXType mCachedInput;
    MatrixXType mCachedOutput;
};

} // namespace nnet
