#pragma once

#include "optimizers/base-optimizer.hpp"
#include "utils/concepts.hpp"

#include <cmath>
#include <cstdint>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>

namespace nnet {

namespace details {

template <FloatingScalar T> void validatePositiveFinite(T value, char const* name) {
    if (!std::isfinite(value) || value <= T{0}) {
        throw std::invalid_argument(std::string(name) + " must be finite and positive");
    }
}

template <FloatingScalar T> void validateNonNegativeFinite(T value, char const* name) {
    if (!std::isfinite(value) || value < T{0}) {
        throw std::invalid_argument(std::string(name) + " must be finite and non-negative");
    }
}

template <FloatingScalar T> void validateUnitInterval(T value, char const* name) {
    if (!std::isfinite(value) || value < T{0} || value >= T{1}) {
        throw std::invalid_argument(std::string(name) + " must be in [0, 1)");
    }
}

} // namespace details

/**
 * Stochastic Gradient Descent with optional L2 weight decay (applied to WEIGHT params only).
 */
template <NumericTraitsLike NumericTraitsType = DoubleTraits>
class SGDOptimizer final : public BaseOptimizer<NumericTraitsType> {
  public:
    using Base = BaseOptimizer<NumericTraitsType>;
    using NumericType = typename Base::NumericType;
    using MatrixXType = typename Base::MatrixXType;
    using NetworkType = typename Base::NetworkType;
    using StateDict = typename Base::StateDict;

    explicit SGDOptimizer(NumericType learningRate = NumericType{0.01}, NumericType weightDecay = NumericType{0})
        : mLearningRate(learningRate), mWeightDecay(weightDecay) {
        details::validatePositiveFinite(mLearningRate, "learningRate");
        details::validateNonNegativeFinite(mWeightDecay, "weightDecay");
    }

    [[nodiscard]] std::string typeName() const override { return "sgd"; }
    [[nodiscard]] NumericType learningRate() const noexcept { return mLearningRate; }
    void setLearningRate(NumericType lr) {
        details::validatePositiveFinite(lr, "learningRate");
        mLearningRate = lr;
    }
    [[nodiscard]] NumericType weightDecay() const noexcept { return mWeightDecay; }

    void applyWeightUpdate(NetworkType& network) override {
        this->incrementStep();
        for (auto& param : network.namedParameters()) {
            if (mWeightDecay > NumericType{0} && param.kind == ParamKind::WEIGHT) {
                param.value -= mLearningRate * (param.grad + mWeightDecay * param.value);
            } else {
                param.value -= mLearningRate * param.grad;
            }
        }
    }

    [[nodiscard]] nlohmann::json metadata() const override {
        auto meta = Base::metadata();
        meta["learning_rate"] = mLearningRate;
        meta["weight_decay"] = mWeightDecay;
        return meta;
    }

    void loadStateDict(StateDict const& state, nlohmann::json const& meta) override {
        Base::loadStateDict(state, meta);
        if (meta.contains("learning_rate")) {
            setLearningRate(meta.at("learning_rate").get<NumericType>());
        }
        if (meta.contains("weight_decay")) {
            mWeightDecay = meta.at("weight_decay").get<NumericType>();
            details::validateNonNegativeFinite(mWeightDecay, "weightDecay");
        }
    }

  private:
    NumericType mLearningRate;
    NumericType mWeightDecay;
};

/**
 * Polyak momentum SGD:
 *   v_{t+1} = mu * v_t - lr * g_t
 *   theta_{t+1} = theta_t + v_{t+1}
 */
template <NumericTraitsLike NumericTraitsType = DoubleTraits>
class MomentumOptimizer final : public BaseOptimizer<NumericTraitsType> {
  public:
    using Base = BaseOptimizer<NumericTraitsType>;
    using NumericType = typename Base::NumericType;
    using MatrixXType = typename Base::MatrixXType;
    using NetworkType = typename Base::NetworkType;
    using StateDict = typename Base::StateDict;

    explicit MomentumOptimizer(NumericType learningRate = NumericType{0.01}, NumericType momentum = NumericType{0.9},
                               NumericType weightDecay = NumericType{0})
        : mLearningRate(learningRate), mMomentum(momentum), mWeightDecay(weightDecay) {
        details::validatePositiveFinite(mLearningRate, "learningRate");
        details::validateUnitInterval(mMomentum, "momentum");
        details::validateNonNegativeFinite(mWeightDecay, "weightDecay");
    }

    [[nodiscard]] std::string typeName() const override { return "momentum"; }
    [[nodiscard]] NumericType learningRate() const noexcept { return mLearningRate; }
    void setLearningRate(NumericType lr) {
        details::validatePositiveFinite(lr, "learningRate");
        mLearningRate = lr;
    }
    [[nodiscard]] NumericType momentum() const noexcept { return mMomentum; }
    void setMomentum(NumericType mu) {
        details::validateUnitInterval(mu, "momentum");
        mMomentum = mu;
    }

    void applyWeightUpdate(NetworkType& network) override {
        this->incrementStep();
        for (auto& param : network.namedParameters()) {
            auto& v = Base::getOrZeroBuffer(mVelocities, "v." + param.name, param.value.rows(), param.value.cols());
            MatrixXType effGrad = param.grad;
            if (mWeightDecay > NumericType{0} && param.kind == ParamKind::WEIGHT) {
                effGrad.noalias() += mWeightDecay * param.value;
            }
            v = mMomentum * v - mLearningRate * effGrad;
            param.value += v;
        }
    }

    [[nodiscard]] StateDict stateDict() const override { return mVelocities; }

    [[nodiscard]] nlohmann::json metadata() const override {
        auto meta = Base::metadata();
        meta["learning_rate"] = mLearningRate;
        meta["momentum"] = mMomentum;
        meta["weight_decay"] = mWeightDecay;
        return meta;
    }

    void loadStateDict(StateDict const& state, nlohmann::json const& meta) override {
        Base::loadStateDict(state, meta);
        if (meta.contains("learning_rate")) {
            setLearningRate(meta.at("learning_rate").get<NumericType>());
        }
        if (meta.contains("momentum")) {
            setMomentum(meta.at("momentum").get<NumericType>());
        }
        if (meta.contains("weight_decay")) {
            mWeightDecay = meta.at("weight_decay").get<NumericType>();
            details::validateNonNegativeFinite(mWeightDecay, "weightDecay");
        }
        mVelocities = state;
    }

  private:
    NumericType mLearningRate;
    NumericType mMomentum;
    NumericType mWeightDecay;
    StateDict mVelocities;
};

/**
 * Sutskever / Goodfellow Nesterov accelerated gradient:
 *   Interim:  theta_tilde = theta_t + mu * v_t
 *   Gradient: g_t = grad L(theta_tilde)
 *   Update:   v_{t+1} = mu * v_t - lr * g_t
 *             theta_{t+1} = theta_tilde - lr * g_t = theta_t + v_{t+1}
 */
template <NumericTraitsLike NumericTraitsType = DoubleTraits>
class NesterovMomentumOptimizer final : public BaseOptimizer<NumericTraitsType> {
  public:
    using Base = BaseOptimizer<NumericTraitsType>;
    using NumericType = typename Base::NumericType;
    using MatrixXType = typename Base::MatrixXType;
    using NetworkType = typename Base::NetworkType;
    using StateDict = typename Base::StateDict;

    explicit NesterovMomentumOptimizer(NumericType learningRate = NumericType{0.01},
                                       NumericType momentum = NumericType{0.9},
                                       NumericType weightDecay = NumericType{0})
        : mLearningRate(learningRate), mMomentum(momentum), mWeightDecay(weightDecay) {
        details::validatePositiveFinite(mLearningRate, "learningRate");
        details::validateUnitInterval(mMomentum, "momentum");
        details::validateNonNegativeFinite(mWeightDecay, "weightDecay");
    }

    [[nodiscard]] std::string typeName() const override { return "nesterov_momentum"; }
    [[nodiscard]] NumericType learningRate() const noexcept { return mLearningRate; }
    void setLearningRate(NumericType lr) {
        details::validatePositiveFinite(lr, "learningRate");
        mLearningRate = lr;
    }
    [[nodiscard]] NumericType momentum() const noexcept { return mMomentum; }
    void setMomentum(NumericType mu) {
        details::validateUnitInterval(mu, "momentum");
        mMomentum = mu;
    }

    void applyInterimUpdate(NetworkType& network) override {
        for (auto& param : network.namedParameters()) {
            auto const it = mVelocities.find("v." + param.name);
            if (it != mVelocities.end() && it->second.rows() == param.value.rows() &&
                it->second.cols() == param.value.cols()) {
                param.value += mMomentum * it->second;
            }
        }
        mInterimApplied = true;
    }

    void revertInterimUpdate(NetworkType& network) override {
        if (!mInterimApplied) {
            return;
        }
        for (auto& param : network.namedParameters()) {
            auto const it = mVelocities.find("v." + param.name);
            if (it != mVelocities.end() && it->second.rows() == param.value.rows() &&
                it->second.cols() == param.value.cols()) {
                param.value -= mMomentum * it->second;
            }
        }
        mInterimApplied = false;
    }

    void applyWeightUpdate(NetworkType& network) override {
        this->incrementStep();
        for (auto& param : network.namedParameters()) {
            auto& v = Base::getOrZeroBuffer(mVelocities, "v." + param.name, param.value.rows(), param.value.cols());
            MatrixXType effGrad = param.grad;
            if (mWeightDecay > NumericType{0} && param.kind == ParamKind::WEIGHT) {
                effGrad.noalias() += mWeightDecay * param.value;
            }
            v = mMomentum * v - mLearningRate * effGrad;
            if (mInterimApplied) {
                param.value -= mLearningRate * effGrad;
            } else {
                param.value += v;
            }
        }
        mInterimApplied = false;
    }

    [[nodiscard]] StateDict stateDict() const override { return mVelocities; }

    [[nodiscard]] nlohmann::json metadata() const override {
        auto meta = Base::metadata();
        meta["learning_rate"] = mLearningRate;
        meta["momentum"] = mMomentum;
        meta["weight_decay"] = mWeightDecay;
        return meta;
    }

    void loadStateDict(StateDict const& state, nlohmann::json const& meta) override {
        Base::loadStateDict(state, meta);
        if (meta.contains("learning_rate")) {
            setLearningRate(meta.at("learning_rate").get<NumericType>());
        }
        if (meta.contains("momentum")) {
            setMomentum(meta.at("momentum").get<NumericType>());
        }
        if (meta.contains("weight_decay")) {
            mWeightDecay = meta.at("weight_decay").get<NumericType>();
            details::validateNonNegativeFinite(mWeightDecay, "weightDecay");
        }
        mVelocities = state;
        mInterimApplied = false;
    }

  private:
    NumericType mLearningRate;
    NumericType mMomentum;
    NumericType mWeightDecay;
    StateDict mVelocities;
    bool mInterimApplied{false};
};

/**
 * AdaGrad optimizer:
 *   r_{t+1} = r_t + g_t^2
 *   theta_{t+1} = theta_t - (lr / (eps + sqrt(r_{t+1}))) * g_t
 */
template <NumericTraitsLike NumericTraitsType = DoubleTraits>
class AdaGradOptimizer final : public BaseOptimizer<NumericTraitsType> {
  public:
    using Base = BaseOptimizer<NumericTraitsType>;
    using NumericType = typename Base::NumericType;
    using MatrixXType = typename Base::MatrixXType;
    using NetworkType = typename Base::NetworkType;
    using StateDict = typename Base::StateDict;

    explicit AdaGradOptimizer(NumericType learningRate = NumericType{0.01}, NumericType eps = NumericType{1e-8})
        : mLearningRate(learningRate), mEps(eps) {
        details::validatePositiveFinite(mLearningRate, "learningRate");
        details::validatePositiveFinite(mEps, "eps");
    }

    [[nodiscard]] std::string typeName() const override { return "adagrad"; }
    [[nodiscard]] NumericType learningRate() const noexcept { return mLearningRate; }
    void setLearningRate(NumericType lr) {
        details::validatePositiveFinite(lr, "learningRate");
        mLearningRate = lr;
    }

    void applyWeightUpdate(NetworkType& network) override {
        this->incrementStep();
        for (auto& param : network.namedParameters()) {
            auto& r = Base::getOrZeroBuffer(mAccumulators, "r." + param.name, param.value.rows(), param.value.cols());
            r.array() += param.grad.array().square();
            param.value.array() -= (mLearningRate / (mEps + r.array().sqrt())) * param.grad.array();
        }
    }

    [[nodiscard]] StateDict stateDict() const override { return mAccumulators; }

    [[nodiscard]] nlohmann::json metadata() const override {
        auto meta = Base::metadata();
        meta["learning_rate"] = mLearningRate;
        meta["eps"] = mEps;
        return meta;
    }

    void loadStateDict(StateDict const& state, nlohmann::json const& meta) override {
        Base::loadStateDict(state, meta);
        if (meta.contains("learning_rate")) {
            setLearningRate(meta.at("learning_rate").get<NumericType>());
        }
        if (meta.contains("eps")) {
            mEps = meta.at("eps").get<NumericType>();
            details::validatePositiveFinite(mEps, "eps");
        }
        mAccumulators = state;
    }

  private:
    NumericType mLearningRate;
    NumericType mEps;
    StateDict mAccumulators;
};

/**
 * RMSProp optimizer:
 *   r_{t+1} = rho * r_t + (1 - rho) * g_t^2
 *   theta_{t+1} = theta_t - (lr / (eps + sqrt(r_{t+1}))) * g_t
 */
template <NumericTraitsLike NumericTraitsType = DoubleTraits>
class RMSPropOptimizer final : public BaseOptimizer<NumericTraitsType> {
  public:
    using Base = BaseOptimizer<NumericTraitsType>;
    using NumericType = typename Base::NumericType;
    using MatrixXType = typename Base::MatrixXType;
    using NetworkType = typename Base::NetworkType;
    using StateDict = typename Base::StateDict;

    explicit RMSPropOptimizer(NumericType learningRate = NumericType{0.001}, NumericType decayRate = NumericType{0.9},
                              NumericType eps = NumericType{1e-8})
        : mLearningRate(learningRate), mDecayRate(decayRate), mEps(eps) {
        details::validatePositiveFinite(mLearningRate, "learningRate");
        details::validateUnitInterval(mDecayRate, "decayRate");
        details::validatePositiveFinite(mEps, "eps");
    }

    [[nodiscard]] std::string typeName() const override { return "rmsprop"; }
    [[nodiscard]] NumericType learningRate() const noexcept { return mLearningRate; }
    void setLearningRate(NumericType lr) {
        details::validatePositiveFinite(lr, "learningRate");
        mLearningRate = lr;
    }
    [[nodiscard]] NumericType decayRate() const noexcept { return mDecayRate; }
    void setDecayRate(NumericType rho) {
        details::validateUnitInterval(rho, "decayRate");
        mDecayRate = rho;
    }

    void applyWeightUpdate(NetworkType& network) override {
        this->incrementStep();
        for (auto& param : network.namedParameters()) {
            auto& r = Base::getOrZeroBuffer(mAccumulators, "r." + param.name, param.value.rows(), param.value.cols());
            r.array() = mDecayRate * r.array() + (NumericType{1} - mDecayRate) * param.grad.array().square();
            param.value.array() -= (mLearningRate / (mEps + r.array().sqrt())) * param.grad.array();
        }
    }

    [[nodiscard]] StateDict stateDict() const override { return mAccumulators; }

    [[nodiscard]] nlohmann::json metadata() const override {
        auto meta = Base::metadata();
        meta["learning_rate"] = mLearningRate;
        meta["decay_rate"] = mDecayRate;
        meta["eps"] = mEps;
        return meta;
    }

    void loadStateDict(StateDict const& state, nlohmann::json const& meta) override {
        Base::loadStateDict(state, meta);
        if (meta.contains("learning_rate")) {
            setLearningRate(meta.at("learning_rate").get<NumericType>());
        }
        if (meta.contains("decay_rate")) {
            setDecayRate(meta.at("decay_rate").get<NumericType>());
        }
        if (meta.contains("eps")) {
            mEps = meta.at("eps").get<NumericType>();
            details::validatePositiveFinite(mEps, "eps");
        }
        mAccumulators = state;
    }

  private:
    NumericType mLearningRate;
    NumericType mDecayRate;
    NumericType mEps;
    StateDict mAccumulators;
};

/**
 * RMSProp with Nesterov momentum (Goodfellow et al., Algorithm 8.6).
 */
template <NumericTraitsLike NumericTraitsType = DoubleTraits>
class RMSPropNestMomOptimizer final : public BaseOptimizer<NumericTraitsType> {
  public:
    using Base = BaseOptimizer<NumericTraitsType>;
    using NumericType = typename Base::NumericType;
    using MatrixXType = typename Base::MatrixXType;
    using NetworkType = typename Base::NetworkType;
    using StateDict = typename Base::StateDict;

    explicit RMSPropNestMomOptimizer(NumericType learningRate = NumericType{0.001},
                                     NumericType momentum = NumericType{0.9}, NumericType decayRate = NumericType{0.9},
                                     NumericType eps = NumericType{1e-8})
        : mLearningRate(learningRate), mMomentum(momentum), mDecayRate(decayRate), mEps(eps) {
        details::validatePositiveFinite(mLearningRate, "learningRate");
        details::validateUnitInterval(mMomentum, "momentum");
        details::validateUnitInterval(mDecayRate, "decayRate");
        details::validatePositiveFinite(mEps, "eps");
    }

    [[nodiscard]] std::string typeName() const override { return "rmsprop_nesterov"; }
    [[nodiscard]] NumericType learningRate() const noexcept { return mLearningRate; }
    void setLearningRate(NumericType lr) {
        details::validatePositiveFinite(lr, "learningRate");
        mLearningRate = lr;
    }
    [[nodiscard]] NumericType momentum() const noexcept { return mMomentum; }
    [[nodiscard]] NumericType decayRate() const noexcept { return mDecayRate; }

    void applyInterimUpdate(NetworkType& network) override {
        for (auto& param : network.namedParameters()) {
            auto const it = mState.find("v." + param.name);
            if (it != mState.end() && it->second.rows() == param.value.rows() &&
                it->second.cols() == param.value.cols()) {
                param.value += mMomentum * it->second;
            }
        }
        mInterimApplied = true;
    }

    void revertInterimUpdate(NetworkType& network) override {
        if (!mInterimApplied) {
            return;
        }
        for (auto& param : network.namedParameters()) {
            auto const it = mState.find("v." + param.name);
            if (it != mState.end() && it->second.rows() == param.value.rows() &&
                it->second.cols() == param.value.cols()) {
                param.value -= mMomentum * it->second;
            }
        }
        mInterimApplied = false;
    }

    void applyWeightUpdate(NetworkType& network) override {
        this->incrementStep();
        for (auto& param : network.namedParameters()) {
            auto& v = Base::getOrZeroBuffer(mState, "v." + param.name, param.value.rows(), param.value.cols());
            auto& r = Base::getOrZeroBuffer(mState, "r." + param.name, param.value.rows(), param.value.cols());
            r.array() = mDecayRate * r.array() + (NumericType{1} - mDecayRate) * param.grad.array().square();
            MatrixXType stepDelta = ((mLearningRate / (mEps + r.array().sqrt())) * param.grad.array()).matrix();
            v = mMomentum * v - stepDelta;
            if (mInterimApplied) {
                param.value -= stepDelta;
            } else {
                param.value += v;
            }
        }
        mInterimApplied = false;
    }

    [[nodiscard]] StateDict stateDict() const override { return mState; }

    [[nodiscard]] nlohmann::json metadata() const override {
        auto meta = Base::metadata();
        meta["learning_rate"] = mLearningRate;
        meta["momentum"] = mMomentum;
        meta["decay_rate"] = mDecayRate;
        meta["eps"] = mEps;
        return meta;
    }

    void loadStateDict(StateDict const& state, nlohmann::json const& meta) override {
        Base::loadStateDict(state, meta);
        if (meta.contains("learning_rate")) {
            setLearningRate(meta.at("learning_rate").get<NumericType>());
        }
        if (meta.contains("momentum")) {
            mMomentum = meta.at("momentum").get<NumericType>();
            details::validateUnitInterval(mMomentum, "momentum");
        }
        if (meta.contains("decay_rate")) {
            mDecayRate = meta.at("decay_rate").get<NumericType>();
            details::validateUnitInterval(mDecayRate, "decayRate");
        }
        if (meta.contains("eps")) {
            mEps = meta.at("eps").get<NumericType>();
            details::validatePositiveFinite(mEps, "eps");
        }
        mState = state;
        mInterimApplied = false;
    }

  private:
    NumericType mLearningRate;
    NumericType mMomentum;
    NumericType mDecayRate;
    NumericType mEps;
    StateDict mState;
    bool mInterimApplied{false};
};

/**
 * Adam / AdamW optimizer with bias correction and decoupled weight decay
 * (Kingma & Ba 2015; Loshchilov & Hutter 2019).
 */
template <NumericTraitsLike NumericTraitsType = DoubleTraits>
class AdamOptimizer final : public BaseOptimizer<NumericTraitsType> {
  public:
    using Base = BaseOptimizer<NumericTraitsType>;
    using NumericType = typename Base::NumericType;
    using MatrixXType = typename Base::MatrixXType;
    using NetworkType = typename Base::NetworkType;
    using StateDict = typename Base::StateDict;

    explicit AdamOptimizer(NumericType learningRate = NumericType{0.001}, NumericType beta1 = NumericType{0.9},
                           NumericType beta2 = NumericType{0.999}, NumericType eps = NumericType{1e-8},
                           NumericType weightDecay = NumericType{0})
        : mLearningRate(learningRate), mBeta1(beta1), mBeta2(beta2), mEps(eps), mWeightDecay(weightDecay) {
        details::validatePositiveFinite(mLearningRate, "learningRate");
        details::validateUnitInterval(mBeta1, "beta1");
        details::validateUnitInterval(mBeta2, "beta2");
        details::validatePositiveFinite(mEps, "eps");
        details::validateNonNegativeFinite(mWeightDecay, "weightDecay");
    }

    [[nodiscard]] std::string typeName() const override { return "adam"; }
    [[nodiscard]] NumericType learningRate() const noexcept { return mLearningRate; }
    void setLearningRate(NumericType lr) {
        details::validatePositiveFinite(lr, "learningRate");
        mLearningRate = lr;
    }

    void applyWeightUpdate(NetworkType& network) override {
        this->incrementStep();
        const auto stepF = static_cast<NumericType>(this->stepCount());
        const NumericType biasCorr1 = NumericType{1} - std::pow(mBeta1, stepF);
        const NumericType biasCorr2 = NumericType{1} - std::pow(mBeta2, stepF);

        for (auto& param : network.namedParameters()) {
            auto& m = Base::getOrZeroBuffer(mState, "m." + param.name, param.value.rows(), param.value.cols());
            auto& v = Base::getOrZeroBuffer(mState, "v." + param.name, param.value.rows(), param.value.cols());

            if (mWeightDecay > NumericType{0} && param.kind == ParamKind::WEIGHT) {
                param.value *= (NumericType{1} - mLearningRate * mWeightDecay);
            }

            m.array() = mBeta1 * m.array() + (NumericType{1} - mBeta1) * param.grad.array();
            v.array() = mBeta2 * v.array() + (NumericType{1} - mBeta2) * param.grad.array().square();

            auto mHat = m.array() / biasCorr1;
            auto vHat = v.array() / biasCorr2;
            param.value.array() -= mLearningRate * mHat / (vHat.sqrt() + mEps);
        }
    }

    [[nodiscard]] StateDict stateDict() const override { return mState; }

    [[nodiscard]] nlohmann::json metadata() const override {
        auto meta = Base::metadata();
        meta["learning_rate"] = mLearningRate;
        meta["beta1"] = mBeta1;
        meta["beta2"] = mBeta2;
        meta["eps"] = mEps;
        meta["weight_decay"] = mWeightDecay;
        return meta;
    }

    void loadStateDict(StateDict const& state, nlohmann::json const& meta) override {
        Base::loadStateDict(state, meta);
        if (meta.contains("learning_rate")) {
            setLearningRate(meta.at("learning_rate").get<NumericType>());
        }
        if (meta.contains("beta1")) {
            mBeta1 = meta.at("beta1").get<NumericType>();
            details::validateUnitInterval(mBeta1, "beta1");
        }
        if (meta.contains("beta2")) {
            mBeta2 = meta.at("beta2").get<NumericType>();
            details::validateUnitInterval(mBeta2, "beta2");
        }
        if (meta.contains("eps")) {
            mEps = meta.at("eps").get<NumericType>();
            details::validatePositiveFinite(mEps, "eps");
        }
        if (meta.contains("weight_decay")) {
            mWeightDecay = meta.at("weight_decay").get<NumericType>();
            details::validateNonNegativeFinite(mWeightDecay, "weightDecay");
        }
        mState = state;
    }

  private:
    NumericType mLearningRate;
    NumericType mBeta1;
    NumericType mBeta2;
    NumericType mEps;
    NumericType mWeightDecay;
    StateDict mState;
};

} // namespace nnet
