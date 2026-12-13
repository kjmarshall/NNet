#pragma once

#include "optimizers/base-optimizer.hpp"
#include "utils/concepts.hpp"

#include <cmath>
#include <cstdint>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>

namespace nnet {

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
        : Base(learningRate), mWeightDecay(weightDecay) {
        details::validateNonNegativeFinite(mWeightDecay, "weightDecay");
    }

    [[nodiscard]] std::string typeName() const override { return "sgd"; }
    [[nodiscard]] NumericType weightDecay() const noexcept { return mWeightDecay; }

    void applyWeightUpdate(NetworkType& network) override {
        this->incrementStep();
        const NumericType lr = this->learningRate();
        for (auto& param : network.namedParameters()) {
            if (mWeightDecay > NumericType{0} && param.kind == ParamKind::WEIGHT) {
                param.value -= lr * (param.grad + (mWeightDecay * param.value));
            } else {
                param.value -= lr * param.grad;
            }
        }
    }

    [[nodiscard]] nlohmann::json metadata() const override {
        auto meta = Base::metadata();
        meta["weight_decay"] = mWeightDecay;
        return meta;
    }

    void loadStateDict(StateDict const& /*state*/, nlohmann::json const& meta) override {
        auto [newStep, newLr] = this->parseBaseMetadata(meta);
        const NumericType newWd =
            meta.contains("weight_decay") ? meta.at("weight_decay").get<NumericType>() : mWeightDecay;
        details::validateNonNegativeFinite(newWd, "weightDecay");

        this->setStepCount(newStep);
        this->setLearningRateUnchecked(newLr);
        mWeightDecay = newWd;
    }

  private:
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
        : Base(learningRate), mMomentum(momentum), mWeightDecay(weightDecay) {
        details::validateUnitInterval(mMomentum, "momentum");
        details::validateNonNegativeFinite(mWeightDecay, "weightDecay");
    }

    [[nodiscard]] std::string typeName() const override { return "momentum"; }
    [[nodiscard]] NumericType momentum() const noexcept { return mMomentum; }
    void setMomentum(NumericType mu) {
        details::validateUnitInterval(mu, "momentum");
        mMomentum = mu;
    }

    void applyWeightUpdate(NetworkType& network) override {
        this->incrementStep();
        const NumericType lr = this->learningRate();
        for (auto& param : network.namedParameters()) {
            auto& v = Base::getOrZeroBuffer(mVelocities, "v." + param.name, param.value.rows(), param.value.cols());
            MatrixXType effGrad = param.grad;
            if (mWeightDecay > NumericType{0} && param.kind == ParamKind::WEIGHT) {
                effGrad.noalias() += mWeightDecay * param.value;
            }
            v = (mMomentum * v) - (lr * effGrad);
            param.value += v;
        }
    }

    [[nodiscard]] StateDict stateDict() const override { return mVelocities; }

    [[nodiscard]] nlohmann::json metadata() const override {
        auto meta = Base::metadata();
        meta["momentum"] = mMomentum;
        meta["weight_decay"] = mWeightDecay;
        return meta;
    }

    void loadStateDict(StateDict const& state, nlohmann::json const& meta) override {
        auto [newStep, newLr] = this->parseBaseMetadata(meta);
        const NumericType newMu = meta.contains("momentum") ? meta.at("momentum").get<NumericType>() : mMomentum;
        const NumericType newWd =
            meta.contains("weight_decay") ? meta.at("weight_decay").get<NumericType>() : mWeightDecay;
        details::validateUnitInterval(newMu, "momentum");
        details::validateNonNegativeFinite(newWd, "weightDecay");

        this->setStepCount(newStep);
        this->setLearningRateUnchecked(newLr);
        mMomentum = newMu;
        mWeightDecay = newWd;
        mVelocities = state;
    }

  private:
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
        : Base(learningRate), mMomentum(momentum), mWeightDecay(weightDecay) {
        details::validateUnitInterval(mMomentum, "momentum");
        details::validateNonNegativeFinite(mWeightDecay, "weightDecay");
    }

    [[nodiscard]] std::string typeName() const override { return "nesterov_momentum"; }
    [[nodiscard]] NumericType momentum() const noexcept { return mMomentum; }
    void setMomentum(NumericType mu) {
        details::validateUnitInterval(mu, "momentum");
        mMomentum = mu;
    }

    void applyInterimUpdate(NetworkType& network) override {
        if (mInterimApplied) {
            throw std::logic_error("NesterovMomentumOptimizer::applyInterimUpdate called while interim is active");
        }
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
        const NumericType lr = this->learningRate();
        for (auto& param : network.namedParameters()) {
            auto& v = Base::getOrZeroBuffer(mVelocities, "v." + param.name, param.value.rows(), param.value.cols());
            MatrixXType effGrad = param.grad;
            if (mWeightDecay > NumericType{0} && param.kind == ParamKind::WEIGHT) {
                effGrad.noalias() += mWeightDecay * param.value;
            }
            v = (mMomentum * v) - (lr * effGrad);
            if (mInterimApplied) {
                param.value -= lr * effGrad;
            } else {
                param.value += v;
            }
        }
        mInterimApplied = false;
    }

    [[nodiscard]] StateDict stateDict() const override { return mVelocities; }

    [[nodiscard]] nlohmann::json metadata() const override {
        auto meta = Base::metadata();
        meta["momentum"] = mMomentum;
        meta["weight_decay"] = mWeightDecay;
        return meta;
    }

    void loadStateDict(StateDict const& state, nlohmann::json const& meta) override {
        auto [newStep, newLr] = this->parseBaseMetadata(meta);
        const NumericType newMu = meta.contains("momentum") ? meta.at("momentum").get<NumericType>() : mMomentum;
        const NumericType newWd =
            meta.contains("weight_decay") ? meta.at("weight_decay").get<NumericType>() : mWeightDecay;
        details::validateUnitInterval(newMu, "momentum");
        details::validateNonNegativeFinite(newWd, "weightDecay");

        this->setStepCount(newStep);
        this->setLearningRateUnchecked(newLr);
        mMomentum = newMu;
        mWeightDecay = newWd;
        mVelocities = state;
        mInterimApplied = false;
    }

  private:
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
        : Base(learningRate), mEps(eps) {
        details::validatePositiveFinite(mEps, "eps");
    }

    [[nodiscard]] std::string typeName() const override { return "adagrad"; }

    void applyWeightUpdate(NetworkType& network) override {
        this->incrementStep();
        const NumericType lr = this->learningRate();
        for (auto& param : network.namedParameters()) {
            auto& r = Base::getOrZeroBuffer(mAccumulators, "r." + param.name, param.value.rows(), param.value.cols());
            r.array() += param.grad.array().square();
            param.value.array() -= (lr / (mEps + r.array().sqrt())) * param.grad.array();
        }
    }

    [[nodiscard]] StateDict stateDict() const override { return mAccumulators; }

    [[nodiscard]] nlohmann::json metadata() const override {
        auto meta = Base::metadata();
        meta["eps"] = mEps;
        return meta;
    }

    void loadStateDict(StateDict const& state, nlohmann::json const& meta) override {
        auto [newStep, newLr] = this->parseBaseMetadata(meta);
        const NumericType newEps = meta.contains("eps") ? meta.at("eps").get<NumericType>() : mEps;
        details::validatePositiveFinite(newEps, "eps");

        this->setStepCount(newStep);
        this->setLearningRateUnchecked(newLr);
        mEps = newEps;
        mAccumulators = state;
    }

  private:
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
        : Base(learningRate), mDecayRate(decayRate), mEps(eps) {
        details::validateUnitInterval(mDecayRate, "decayRate");
        details::validatePositiveFinite(mEps, "eps");
    }

    [[nodiscard]] std::string typeName() const override { return "rmsprop"; }
    [[nodiscard]] NumericType decayRate() const noexcept { return mDecayRate; }
    void setDecayRate(NumericType rho) {
        details::validateUnitInterval(rho, "decayRate");
        mDecayRate = rho;
    }

    void applyWeightUpdate(NetworkType& network) override {
        this->incrementStep();
        const NumericType lr = this->learningRate();
        for (auto& param : network.namedParameters()) {
            auto& r = Base::getOrZeroBuffer(mAccumulators, "r." + param.name, param.value.rows(), param.value.cols());
            r.array() = (mDecayRate * r.array()) + ((NumericType{1} - mDecayRate) * param.grad.array().square());
            param.value.array() -= (lr / (mEps + r.array().sqrt())) * param.grad.array();
        }
    }

    [[nodiscard]] StateDict stateDict() const override { return mAccumulators; }

    [[nodiscard]] nlohmann::json metadata() const override {
        auto meta = Base::metadata();
        meta["decay_rate"] = mDecayRate;
        meta["eps"] = mEps;
        return meta;
    }

    void loadStateDict(StateDict const& state, nlohmann::json const& meta) override {
        auto [newStep, newLr] = this->parseBaseMetadata(meta);
        const NumericType newDecay =
            meta.contains("decay_rate") ? meta.at("decay_rate").get<NumericType>() : mDecayRate;
        const NumericType newEps = meta.contains("eps") ? meta.at("eps").get<NumericType>() : mEps;
        details::validateUnitInterval(newDecay, "decayRate");
        details::validatePositiveFinite(newEps, "eps");

        this->setStepCount(newStep);
        this->setLearningRateUnchecked(newLr);
        mDecayRate = newDecay;
        mEps = newEps;
        mAccumulators = state;
    }

  private:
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
        : Base(learningRate), mMomentum(momentum), mDecayRate(decayRate), mEps(eps) {
        details::validateUnitInterval(mMomentum, "momentum");
        details::validateUnitInterval(mDecayRate, "decayRate");
        details::validatePositiveFinite(mEps, "eps");
    }

    [[nodiscard]] std::string typeName() const override { return "rmsprop_nesterov"; }
    [[nodiscard]] NumericType momentum() const noexcept { return mMomentum; }
    [[nodiscard]] NumericType decayRate() const noexcept { return mDecayRate; }

    void applyInterimUpdate(NetworkType& network) override {
        if (mInterimApplied) {
            throw std::logic_error("RMSPropNestMomOptimizer::applyInterimUpdate called while interim is active");
        }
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
        const NumericType lr = this->learningRate();
        for (auto& param : network.namedParameters()) {
            auto& v = Base::getOrZeroBuffer(mState, "v." + param.name, param.value.rows(), param.value.cols());
            auto& r = Base::getOrZeroBuffer(mState, "r." + param.name, param.value.rows(), param.value.cols());
            r.array() = (mDecayRate * r.array()) + ((NumericType{1} - mDecayRate) * param.grad.array().square());
            MatrixXType stepDelta = ((lr / (mEps + r.array().sqrt())) * param.grad.array()).matrix();
            v = (mMomentum * v) - stepDelta;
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
        meta["momentum"] = mMomentum;
        meta["decay_rate"] = mDecayRate;
        meta["eps"] = mEps;
        return meta;
    }

    void loadStateDict(StateDict const& state, nlohmann::json const& meta) override {
        auto [newStep, newLr] = this->parseBaseMetadata(meta);
        const NumericType newMu = meta.contains("momentum") ? meta.at("momentum").get<NumericType>() : mMomentum;
        const NumericType newDecay =
            meta.contains("decay_rate") ? meta.at("decay_rate").get<NumericType>() : mDecayRate;
        const NumericType newEps = meta.contains("eps") ? meta.at("eps").get<NumericType>() : mEps;
        details::validateUnitInterval(newMu, "momentum");
        details::validateUnitInterval(newDecay, "decayRate");
        details::validatePositiveFinite(newEps, "eps");

        this->setStepCount(newStep);
        this->setLearningRateUnchecked(newLr);
        mMomentum = newMu;
        mDecayRate = newDecay;
        mEps = newEps;
        mState = state;
        mInterimApplied = false;
    }

  private:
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
        : Base(learningRate), mBeta1(beta1), mBeta2(beta2), mEps(eps), mWeightDecay(weightDecay) {
        details::validateUnitInterval(mBeta1, "beta1");
        details::validateUnitInterval(mBeta2, "beta2");
        details::validatePositiveFinite(mEps, "eps");
        details::validateNonNegativeFinite(mWeightDecay, "weightDecay");
    }

    [[nodiscard]] std::string typeName() const override { return "adam"; }

    void applyWeightUpdate(NetworkType& network) override {
        this->incrementStep();
        const NumericType lr = this->learningRate();
        const auto stepF = static_cast<NumericType>(this->stepCount());
        const NumericType biasCorr1 = NumericType{1} - std::pow(mBeta1, stepF);
        const NumericType biasCorr2 = NumericType{1} - std::pow(mBeta2, stepF);

        for (auto& param : network.namedParameters()) {
            auto& m = Base::getOrZeroBuffer(mState, "m." + param.name, param.value.rows(), param.value.cols());
            auto& v = Base::getOrZeroBuffer(mState, "v." + param.name, param.value.rows(), param.value.cols());

            if (mWeightDecay > NumericType{0} && param.kind == ParamKind::WEIGHT) {
                param.value *= (NumericType{1} - (lr * mWeightDecay));
            }

            m.array() = (mBeta1 * m.array()) + ((NumericType{1} - mBeta1) * param.grad.array());
            v.array() = (mBeta2 * v.array()) + ((NumericType{1} - mBeta2) * param.grad.array().square());

            auto mHat = m.array() / biasCorr1;
            auto vHat = v.array() / biasCorr2;
            param.value.array() -= lr * mHat / (vHat.sqrt() + mEps);
        }
    }

    [[nodiscard]] StateDict stateDict() const override { return mState; }

    [[nodiscard]] nlohmann::json metadata() const override {
        auto meta = Base::metadata();
        meta["beta1"] = mBeta1;
        meta["beta2"] = mBeta2;
        meta["eps"] = mEps;
        meta["weight_decay"] = mWeightDecay;
        return meta;
    }

    void loadStateDict(StateDict const& state, nlohmann::json const& meta) override {
        auto [newStep, newLr] = this->parseBaseMetadata(meta);
        const NumericType newBeta1 = meta.contains("beta1") ? meta.at("beta1").get<NumericType>() : mBeta1;
        const NumericType newBeta2 = meta.contains("beta2") ? meta.at("beta2").get<NumericType>() : mBeta2;
        const NumericType newEps = meta.contains("eps") ? meta.at("eps").get<NumericType>() : mEps;
        const NumericType newWd =
            meta.contains("weight_decay") ? meta.at("weight_decay").get<NumericType>() : mWeightDecay;
        details::validateUnitInterval(newBeta1, "beta1");
        details::validateUnitInterval(newBeta2, "beta2");
        details::validatePositiveFinite(newEps, "eps");
        details::validateNonNegativeFinite(newWd, "weightDecay");

        this->setStepCount(newStep);
        this->setLearningRateUnchecked(newLr);
        mBeta1 = newBeta1;
        mBeta2 = newBeta2;
        mEps = newEps;
        mWeightDecay = newWd;
        mState = state;
    }

  private:
    NumericType mBeta1;
    NumericType mBeta2;
    NumericType mEps;
    NumericType mWeightDecay;
    StateDict mState;
};

} // namespace nnet
