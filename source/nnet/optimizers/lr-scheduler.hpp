#pragma once

#include "optimizers/base-optimizer.hpp"
#include "utils/concepts.hpp"
#include "utils/numeric-traits.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <nlohmann/json.hpp>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace nnet {

namespace details {

template <FloatingScalar NumericType> [[nodiscard]] NumericType clampPositiveLr(NumericType lr) noexcept {
    constexpr NumericType minPositive = std::numeric_limits<NumericType>::min();
    return (lr < minPositive) ? minPositive : lr;
}

template <FloatingScalar NumericType> [[nodiscard]] NumericType defaultPlateauMinLr(NumericType baseLr) noexcept {
    return clampPositiveLr(std::min(NumericType{1e-7}, baseLr * NumericType{1e-4}));
}

} // namespace details

/**
 * Polymorphic base interface for learning-rate schedulers operating on a BaseOptimizer.
 * Exposes common step counter, base/current LR inspection, and JSON metadata checkpointing.
 */
template <NumericTraitsLike NumericTraitsType = DoubleTraits> class BaseLRScheduler {
  public:
    using NumericType = typename NumericTraitsType::NumericType;
    using OptimizerType = BaseOptimizer<NumericTraitsType>;

    explicit BaseLRScheduler(OptimizerType& optimizer) : mOptimizer(&optimizer), mBaseLr(optimizer.learningRate()) {
        details::validatePositiveFinite(mBaseLr, "baseLearningRate");
    }

    BaseLRScheduler(BaseLRScheduler const&) = delete;
    BaseLRScheduler(BaseLRScheduler&&) noexcept = default;
    BaseLRScheduler& operator=(BaseLRScheduler const&) = delete;
    BaseLRScheduler& operator=(BaseLRScheduler&&) noexcept = default;
    virtual ~BaseLRScheduler() = default;

    [[nodiscard]] virtual std::string typeName() const = 0;

    [[nodiscard]] OptimizerType& optimizer() noexcept { return *mOptimizer; }
    [[nodiscard]] OptimizerType const& optimizer() const noexcept { return *mOptimizer; }
    [[nodiscard]] NumericType baseLearningRate() const noexcept { return mBaseLr; }
    [[nodiscard]] NumericType currentLearningRate() const noexcept { return mOptimizer->learningRate(); }
    [[nodiscard]] std::uint64_t lastStep() const noexcept { return mLastStep; }

    [[nodiscard]] virtual nlohmann::json metadata() const {
        return nlohmann::json{
            {"type", typeName()},
            {"last_step", mLastStep},
            {"base_lr", mBaseLr},
            {"current_lr", currentLearningRate()},
        };
    }

    /// Validates checkpoint metadata without mutating scheduler or optimizer state.
    virtual void validateMetadata(nlohmann::json const& meta) const { (void)parseBaseMetadata(meta); }

    /// Restores scheduler and optimizer LR state with strong exception safety.
    virtual void loadMetadata(nlohmann::json const& meta) {
        const auto parsed = parseBaseMetadata(meta);
        mOptimizer->setLearningRate(parsed.currentLr);
        mBaseLr = parsed.baseLr;
        mLastStep = parsed.lastStep;
    }

  protected:
    struct BaseMetadata {
        std::uint64_t lastStep{0};
        NumericType baseLr{NumericType{0}};
        NumericType currentLr{NumericType{0}};
    };

    void applyLearningRate(NumericType lr) { mOptimizer->setLearningRate(lr); }
    void setBaseLearningRate(NumericType lr) noexcept { mBaseLr = lr; }
    void setLastStep(std::uint64_t step) noexcept { mLastStep = step; }

    [[nodiscard]] BaseMetadata parseBaseMetadata(nlohmann::json const& meta) const {
        if (!meta.is_object() || !meta.contains("type") || !meta.at("type").is_string() ||
            meta.at("type").get<std::string>() != typeName()) {
            throw std::invalid_argument("Scheduler checkpoint type mismatch: expected " + typeName());
        }
        if (!meta.contains("last_step") || !meta.at("last_step").is_number_unsigned()) {
            throw std::invalid_argument("Scheduler checkpoint missing unsigned 'last_step'");
        }
        if (!meta.contains("base_lr") || !meta.at("base_lr").is_number()) {
            throw std::invalid_argument("Scheduler checkpoint missing numeric 'base_lr'");
        }
        if (!meta.contains("current_lr") || !meta.at("current_lr").is_number()) {
            throw std::invalid_argument("Scheduler checkpoint missing numeric 'current_lr'");
        }

        BaseMetadata parsed;
        parsed.lastStep = meta.at("last_step").get<std::uint64_t>();
        parsed.baseLr = meta.at("base_lr").get<NumericType>();
        parsed.currentLr = meta.at("current_lr").get<NumericType>();
        details::validatePositiveFinite(parsed.baseLr, "base_lr");
        details::validatePositiveFinite(parsed.currentLr, "current_lr");
        return parsed;
    }

  private:
    OptimizerType* mOptimizer{nullptr};
    NumericType mBaseLr{NumericType{0.01}};
    std::uint64_t mLastStep{0};
};

/**
 * Interface for step-driven (epoch or iteration) learning-rate schedulers that advance via step().
 */
template <NumericTraitsLike NumericTraitsType = DoubleTraits>
class BaseStepScheduler : public BaseLRScheduler<NumericTraitsType> {
  public:
    using BaseType = BaseLRScheduler<NumericTraitsType>;
    using NumericType = typename BaseType::NumericType;
    using OptimizerType = typename BaseType::OptimizerType;

    using BaseType::BaseType;

    [[nodiscard]] virtual NumericType computeLearningRate(std::uint64_t stepIndex) const = 0;

    /// Advances the schedule by one step/epoch and updates the bound optimizer's learning rate.
    virtual NumericType step() {
        const std::uint64_t nextStep = this->lastStep() + 1;
        const NumericType lr = computeLearningRate(nextStep);
        this->applyLearningRate(lr);
        this->setLastStep(nextStep);
        return lr;
    }
};

/**
 * Decays learning rate by gamma every stepSize steps:
 *   lr(t) = base_lr * gamma^floor(t / stepSize).
 */
template <NumericTraitsLike NumericTraitsType = DoubleTraits>
class StepLR final : public BaseStepScheduler<NumericTraitsType> {
  public:
    using BaseType = BaseStepScheduler<NumericTraitsType>;
    using NumericType = typename BaseType::NumericType;
    using OptimizerType = typename BaseType::OptimizerType;

    StepLR(OptimizerType& optimizer, std::uint64_t stepSize, NumericType gamma = NumericType{0.1})
        : BaseType(optimizer), mStepSize(stepSize), mGamma(gamma) {
        validateParams(mStepSize, mGamma);
    }

    [[nodiscard]] std::string typeName() const override { return "step_lr"; }
    [[nodiscard]] std::uint64_t stepSize() const noexcept { return mStepSize; }
    [[nodiscard]] NumericType gamma() const noexcept { return mGamma; }

    [[nodiscard]] NumericType computeLearningRate(std::uint64_t stepIndex) const override {
        const std::uint64_t decays = stepIndex / mStepSize;
        const NumericType lr = this->baseLearningRate() * std::pow(mGamma, static_cast<NumericType>(decays));
        return details::clampPositiveLr(lr);
    }

    [[nodiscard]] nlohmann::json metadata() const override {
        auto meta = BaseType::metadata();
        meta["step_size"] = mStepSize;
        meta["gamma"] = mGamma;
        return meta;
    }

    void validateMetadata(nlohmann::json const& meta) const override { (void)parseMetadata(meta); }

    void loadMetadata(nlohmann::json const& meta) override {
        const auto parsed = parseMetadata(meta);
        const std::uint64_t decays = parsed.base.lastStep / parsed.stepSize;
        const NumericType expectedLr =
            details::clampPositiveLr(parsed.base.baseLr * std::pow(parsed.gamma, static_cast<NumericType>(decays)));
        this->applyLearningRate(expectedLr);
        this->setBaseLearningRate(parsed.base.baseLr);
        this->setLastStep(parsed.base.lastStep);
        mStepSize = parsed.stepSize;
        mGamma = parsed.gamma;
    }

  private:
    struct ParsedMeta {
        typename BaseType::BaseMetadata base;
        std::uint64_t stepSize{1};
        NumericType gamma{NumericType{0.1}};
    };

    static void validateParams(std::uint64_t stepSize, NumericType gamma) {
        if (stepSize == 0) {
            throw std::invalid_argument("StepLR requires stepSize > 0");
        }
        details::validatePositiveFinite(gamma, "gamma");
    }

    [[nodiscard]] ParsedMeta parseMetadata(nlohmann::json const& meta) const {
        ParsedMeta parsed;
        parsed.base = this->parseBaseMetadata(meta);
        if (!meta.contains("step_size") || !meta.at("step_size").is_number_unsigned()) {
            throw std::invalid_argument("StepLR checkpoint missing unsigned 'step_size'");
        }
        if (!meta.contains("gamma") || !meta.at("gamma").is_number()) {
            throw std::invalid_argument("StepLR checkpoint missing numeric 'gamma'");
        }
        parsed.stepSize = meta.at("step_size").get<std::uint64_t>();
        parsed.gamma = meta.at("gamma").get<NumericType>();
        validateParams(parsed.stepSize, parsed.gamma);
        return parsed;
    }

    std::uint64_t mStepSize;
    NumericType mGamma;
};

/**
 * Exponential learning-rate decay:
 *   lr(t) = base_lr * gamma^t.
 */
template <NumericTraitsLike NumericTraitsType = DoubleTraits>
class ExponentialLR final : public BaseStepScheduler<NumericTraitsType> {
  public:
    using BaseType = BaseStepScheduler<NumericTraitsType>;
    using NumericType = typename BaseType::NumericType;
    using OptimizerType = typename BaseType::OptimizerType;

    ExponentialLR(OptimizerType& optimizer, NumericType gamma) : BaseType(optimizer), mGamma(gamma) {
        details::validatePositiveFinite(mGamma, "gamma");
    }

    [[nodiscard]] std::string typeName() const override { return "exponential_lr"; }
    [[nodiscard]] NumericType gamma() const noexcept { return mGamma; }

    [[nodiscard]] NumericType computeLearningRate(std::uint64_t stepIndex) const override {
        const NumericType lr = this->baseLearningRate() * std::pow(mGamma, static_cast<NumericType>(stepIndex));
        return details::clampPositiveLr(lr);
    }

    [[nodiscard]] nlohmann::json metadata() const override {
        auto meta = BaseType::metadata();
        meta["gamma"] = mGamma;
        return meta;
    }

    void validateMetadata(nlohmann::json const& meta) const override { (void)parseMetadata(meta); }

    void loadMetadata(nlohmann::json const& meta) override {
        const auto parsed = parseMetadata(meta);
        const NumericType expectedLr = details::clampPositiveLr(
            parsed.base.baseLr * std::pow(parsed.gamma, static_cast<NumericType>(parsed.base.lastStep)));
        this->applyLearningRate(expectedLr);
        this->setBaseLearningRate(parsed.base.baseLr);
        this->setLastStep(parsed.base.lastStep);
        mGamma = parsed.gamma;
    }

  private:
    struct ParsedMeta {
        typename BaseType::BaseMetadata base;
        NumericType gamma{NumericType{0.99}};
    };

    [[nodiscard]] ParsedMeta parseMetadata(nlohmann::json const& meta) const {
        ParsedMeta parsed;
        parsed.base = this->parseBaseMetadata(meta);
        if (!meta.contains("gamma") || !meta.at("gamma").is_number()) {
            throw std::invalid_argument("ExponentialLR checkpoint missing numeric 'gamma'");
        }
        parsed.gamma = meta.at("gamma").get<NumericType>();
        details::validatePositiveFinite(parsed.gamma, "gamma");
        return parsed;
    }

    NumericType mGamma;
};

/**
 * Cosine annealing schedule (without restarts; clamps at etaMin for t >= tMax):
 *   lr(t) = eta_min + 0.5 * (base_lr - eta_min) * (1 + cos(pi * min(t, T) / T)).
 */
template <NumericTraitsLike NumericTraitsType = DoubleTraits>
class CosineAnnealingLR final : public BaseStepScheduler<NumericTraitsType> {
  public:
    using BaseType = BaseStepScheduler<NumericTraitsType>;
    using NumericType = typename BaseType::NumericType;
    using OptimizerType = typename BaseType::OptimizerType;

    CosineAnnealingLR(OptimizerType& optimizer, std::uint64_t tMax, NumericType etaMin)
        : BaseType(optimizer), mTMax(tMax), mEtaMin(etaMin) {
        validateParams(mTMax, mEtaMin, this->baseLearningRate());
    }

    CosineAnnealingLR(OptimizerType& optimizer, std::uint64_t tMax)
        : CosineAnnealingLR(optimizer, tMax, details::clampPositiveLr(optimizer.learningRate() * NumericType{1e-4})) {}

    [[nodiscard]] std::string typeName() const override { return "cosine_annealing_lr"; }
    [[nodiscard]] std::uint64_t tMax() const noexcept { return mTMax; }
    [[nodiscard]] NumericType etaMin() const noexcept { return mEtaMin; }

    [[nodiscard]] NumericType computeLearningRate(std::uint64_t stepIndex) const override {
        return evalCosine(stepIndex, mTMax, this->baseLearningRate(), mEtaMin);
    }

    [[nodiscard]] nlohmann::json metadata() const override {
        auto meta = BaseType::metadata();
        meta["t_max"] = mTMax;
        meta["eta_min"] = mEtaMin;
        return meta;
    }

    void validateMetadata(nlohmann::json const& meta) const override { (void)parseMetadata(meta); }

    void loadMetadata(nlohmann::json const& meta) override {
        const auto parsed = parseMetadata(meta);
        const NumericType expectedLr = evalCosine(parsed.base.lastStep, parsed.tMax, parsed.base.baseLr, parsed.etaMin);
        this->applyLearningRate(expectedLr);
        this->setBaseLearningRate(parsed.base.baseLr);
        this->setLastStep(parsed.base.lastStep);
        mTMax = parsed.tMax;
        mEtaMin = parsed.etaMin;
    }

  private:
    struct ParsedMeta {
        typename BaseType::BaseMetadata base;
        std::uint64_t tMax{1};
        NumericType etaMin{NumericType{1e-6}};
    };

    static void validateParams(std::uint64_t tMax, NumericType etaMin, NumericType baseLr) {
        if (tMax == 0) {
            throw std::invalid_argument("CosineAnnealingLR requires tMax > 0");
        }
        details::validatePositiveFinite(etaMin, "etaMin");
        if (etaMin > baseLr) {
            throw std::invalid_argument("CosineAnnealingLR requires etaMin <= baseLearningRate");
        }
    }

    [[nodiscard]] static NumericType evalCosine(std::uint64_t stepIndex, std::uint64_t tMax, NumericType baseLr,
                                                NumericType etaMin) noexcept {
        const std::uint64_t clamped = std::min(stepIndex, tMax);
        const NumericType progress = static_cast<NumericType>(clamped) / static_cast<NumericType>(tMax);
        const NumericType cosine = std::cos(std::numbers::pi_v<NumericType> * progress);
        const NumericType lr = etaMin + (NumericType{0.5} * (baseLr - etaMin) * (NumericType{1} + cosine));
        return std::max(lr, etaMin);
    }

    [[nodiscard]] ParsedMeta parseMetadata(nlohmann::json const& meta) const {
        ParsedMeta parsed;
        parsed.base = this->parseBaseMetadata(meta);
        if (!meta.contains("t_max") || !meta.at("t_max").is_number_unsigned()) {
            throw std::invalid_argument("CosineAnnealingLR checkpoint missing unsigned 't_max'");
        }
        if (!meta.contains("eta_min") || !meta.at("eta_min").is_number()) {
            throw std::invalid_argument("CosineAnnealingLR checkpoint missing numeric 'eta_min'");
        }
        parsed.tMax = meta.at("t_max").get<std::uint64_t>();
        parsed.etaMin = meta.at("eta_min").get<NumericType>();
        validateParams(parsed.tMax, parsed.etaMin, parsed.base.baseLr);
        return parsed;
    }

    std::uint64_t mTMax;
    NumericType mEtaMin;
};

/**
 * Composable linear warmup combinator:
 *   - For 0 <= t <= warmupSteps: linearly ramps learning rate from (startFactor * base_lr) to base_lr.
 *     At construction (t = 0), immediately applies the initial warmup LR when warmupSteps > 0.
 *   - For t > warmupSteps: delegates each step() to an optional inner BaseStepScheduler
 *     (or holds base_lr if no inner scheduler is supplied).
 */
template <NumericTraitsLike NumericTraitsType = DoubleTraits>
class WarmupScheduler final : public BaseStepScheduler<NumericTraitsType> {
  public:
    using BaseType = BaseStepScheduler<NumericTraitsType>;
    using NumericType = typename BaseType::NumericType;
    using OptimizerType = typename BaseType::OptimizerType;
    using InnerSchedulerPtr = std::unique_ptr<BaseStepScheduler<NumericTraitsType>>;

    WarmupScheduler(OptimizerType& optimizer, std::uint64_t warmupSteps, InnerSchedulerPtr afterWarmup = nullptr,
                    NumericType startFactor = NumericType{1e-3})
        : BaseType(optimizer), mWarmupSteps(warmupSteps), mStartFactor(startFactor),
          mAfterWarmup(std::move(afterWarmup)) {
        validateStartFactor(mStartFactor);
        if (mAfterWarmup != nullptr && &mAfterWarmup->optimizer() != &optimizer) {
            throw std::invalid_argument("WarmupScheduler inner scheduler must bind to the same optimizer");
        }
        if (mWarmupSteps > 0) {
            this->applyLearningRate(computeWarmupLr(0, mWarmupSteps, this->baseLearningRate(), mStartFactor));
        }
    }

    [[nodiscard]] std::string typeName() const override { return "warmup"; }
    [[nodiscard]] std::uint64_t warmupSteps() const noexcept { return mWarmupSteps; }
    [[nodiscard]] NumericType startFactor() const noexcept { return mStartFactor; }
    [[nodiscard]] BaseStepScheduler<NumericTraitsType> const* afterWarmup() const noexcept {
        return mAfterWarmup.get();
    }

    [[nodiscard]] NumericType computeLearningRate(std::uint64_t stepIndex) const override {
        if (mWarmupSteps > 0 && stepIndex <= mWarmupSteps) {
            return computeWarmupLr(stepIndex, mWarmupSteps, this->baseLearningRate(), mStartFactor);
        }
        if (mAfterWarmup != nullptr) {
            return mAfterWarmup->computeLearningRate(stepIndex - mWarmupSteps);
        }
        return this->baseLearningRate();
    }

    NumericType step() override {
        const std::uint64_t nextStep = this->lastStep() + 1;
        if (nextStep > mWarmupSteps && mAfterWarmup != nullptr) {
            const NumericType lr = mAfterWarmup->step();
            this->setLastStep(nextStep);
            return lr;
        }
        const NumericType lr = computeLearningRate(nextStep);
        this->applyLearningRate(lr);
        this->setLastStep(nextStep);
        return lr;
    }

    [[nodiscard]] nlohmann::json metadata() const override {
        auto meta = BaseType::metadata();
        meta["warmup_steps"] = mWarmupSteps;
        meta["start_factor"] = mStartFactor;
        meta["after_warmup"] = (mAfterWarmup != nullptr) ? mAfterWarmup->metadata() : nlohmann::json(nullptr);
        return meta;
    }

    void validateMetadata(nlohmann::json const& meta) const override { (void)parseMetadata(meta); }

    void loadMetadata(nlohmann::json const& meta) override {
        const auto parsed = parseMetadata(meta);
        if (mAfterWarmup != nullptr) {
            mAfterWarmup->loadMetadata(meta.at("after_warmup"));
        }
        this->setBaseLearningRate(parsed.base.baseLr);
        this->setLastStep(parsed.base.lastStep);
        mWarmupSteps = parsed.warmupSteps;
        mStartFactor = parsed.startFactor;
        this->applyLearningRate(computeLearningRate(parsed.base.lastStep));
    }

  private:
    struct ParsedMeta {
        typename BaseType::BaseMetadata base;
        std::uint64_t warmupSteps{0};
        NumericType startFactor{NumericType{1e-3}};
    };

    static void validateStartFactor(NumericType startFactor) {
        if (!std::isfinite(startFactor) || startFactor <= NumericType{0} || startFactor > NumericType{1}) {
            throw std::invalid_argument("WarmupScheduler requires startFactor in (0, 1]");
        }
    }

    [[nodiscard]] static NumericType computeWarmupLr(std::uint64_t stepIndex, std::uint64_t warmupSteps,
                                                     NumericType baseLr, NumericType startFactor) noexcept {
        if (warmupSteps == 0) {
            return baseLr;
        }
        const NumericType alpha =
            static_cast<NumericType>(std::min(stepIndex, warmupSteps)) / static_cast<NumericType>(warmupSteps);
        const NumericType factor = startFactor + ((NumericType{1} - startFactor) * alpha);
        return details::clampPositiveLr(baseLr * factor);
    }

    [[nodiscard]] ParsedMeta parseMetadata(nlohmann::json const& meta) const {
        ParsedMeta parsed;
        parsed.base = this->parseBaseMetadata(meta);
        if (!meta.contains("warmup_steps") || !meta.at("warmup_steps").is_number_unsigned()) {
            throw std::invalid_argument("WarmupScheduler checkpoint missing unsigned 'warmup_steps'");
        }
        if (!meta.contains("start_factor") || !meta.at("start_factor").is_number()) {
            throw std::invalid_argument("WarmupScheduler checkpoint missing numeric 'start_factor'");
        }
        parsed.warmupSteps = meta.at("warmup_steps").get<std::uint64_t>();
        parsed.startFactor = meta.at("start_factor").get<NumericType>();
        validateStartFactor(parsed.startFactor);

        const bool hasInnerJson = meta.contains("after_warmup") && !meta.at("after_warmup").is_null();
        if (hasInnerJson != (mAfterWarmup != nullptr)) {
            throw std::invalid_argument("WarmupScheduler checkpoint inner scheduler presence mismatch");
        }
        if (mAfterWarmup != nullptr) {
            auto const& innerMeta = meta.at("after_warmup");
            mAfterWarmup->validateMetadata(innerMeta);
            const std::uint64_t expectedInnerStep =
                (parsed.base.lastStep > parsed.warmupSteps) ? (parsed.base.lastStep - parsed.warmupSteps) : 0U;
            if (innerMeta.at("last_step").get<std::uint64_t>() != expectedInnerStep) {
                throw std::invalid_argument(
                    "WarmupScheduler checkpoint inner 'last_step' is inconsistent with outer step");
            }
        }
        return parsed;
    }

    std::uint64_t mWarmupSteps{0};
    NumericType mStartFactor{NumericType{1e-3}};
    InnerSchedulerPtr mAfterWarmup;
};

/**
 * Metric-driven scheduler that multiplies learning rate by factor when a monitored
 * validation loss fails to improve by at least minDelta for more than patience steps.
 */
template <NumericTraitsLike NumericTraitsType = DoubleTraits>
class ReduceLROnPlateau final : public BaseLRScheduler<NumericTraitsType> {
  public:
    using BaseType = BaseLRScheduler<NumericTraitsType>;
    using NumericType = typename BaseType::NumericType;
    using OptimizerType = typename BaseType::OptimizerType;

    explicit ReduceLROnPlateau(OptimizerType& optimizer, NumericType factor = NumericType{0.1},
                               std::uint64_t patience = 10, NumericType minDelta = NumericType{1e-4},
                               std::optional<NumericType> minLr = std::nullopt, std::uint64_t cooldown = 0)
        : BaseType(optimizer), mFactor(factor), mPatience(patience), mMinDelta(minDelta),
          mMinLr(minLr.value_or(details::defaultPlateauMinLr(optimizer.learningRate()))), mCooldown(cooldown) {
        validateParams(mFactor, mMinDelta, mMinLr);
    }

    [[nodiscard]] std::string typeName() const override { return "reduce_lr_on_plateau"; }
    [[nodiscard]] NumericType factor() const noexcept { return mFactor; }
    [[nodiscard]] std::uint64_t patience() const noexcept { return mPatience; }
    [[nodiscard]] NumericType minDelta() const noexcept { return mMinDelta; }
    [[nodiscard]] NumericType minLr() const noexcept { return mMinLr; }
    [[nodiscard]] std::uint64_t cooldown() const noexcept { return mCooldown; }
    [[nodiscard]] bool hasBestMetric() const noexcept { return mHasBest; }
    [[nodiscard]] NumericType bestMetric() const noexcept { return mBestMetric; }
    [[nodiscard]] std::uint64_t badSteps() const noexcept { return mBadSteps; }
    [[nodiscard]] std::uint64_t cooldownRemaining() const noexcept { return mCooldownCounter; }

    /// Records the latest monitored metric (lower is better) and decays LR on plateau.
    NumericType step(NumericType metric) {
        if (!std::isfinite(metric)) {
            throw std::invalid_argument("ReduceLROnPlateau::step requires a finite metric");
        }
        this->setLastStep(this->lastStep() + 1);

        if (!mHasBest || metric < mBestMetric - mMinDelta) {
            mBestMetric = metric;
            mHasBest = true;
            mBadSteps = 0;
            return this->currentLearningRate();
        }

        if (mCooldownCounter > 0) {
            --mCooldownCounter;
            return this->currentLearningRate();
        }

        ++mBadSteps;
        if (mBadSteps > mPatience) {
            const NumericType currentLr = this->currentLearningRate();
            if (currentLr > mMinLr) {
                const NumericType nextLr = std::max(details::clampPositiveLr(currentLr * mFactor), mMinLr);
                this->applyLearningRate(nextLr);
            }
            mBadSteps = 0;
            mCooldownCounter = mCooldown;
        }
        return this->currentLearningRate();
    }

    [[nodiscard]] nlohmann::json metadata() const override {
        auto meta = BaseType::metadata();
        meta["factor"] = mFactor;
        meta["patience"] = mPatience;
        meta["min_delta"] = mMinDelta;
        meta["min_lr"] = mMinLr;
        meta["cooldown"] = mCooldown;
        meta["has_best"] = mHasBest;
        meta["best_metric"] = mHasBest ? mBestMetric : NumericType{0};
        meta["bad_steps"] = mBadSteps;
        meta["cooldown_counter"] = mCooldownCounter;
        return meta;
    }

    void validateMetadata(nlohmann::json const& meta) const override { (void)parseMetadata(meta); }

    void loadMetadata(nlohmann::json const& meta) override {
        const auto parsed = parseMetadata(meta);
        this->applyLearningRate(parsed.base.currentLr);
        this->setBaseLearningRate(parsed.base.baseLr);
        this->setLastStep(parsed.base.lastStep);
        mFactor = parsed.factor;
        mPatience = parsed.patience;
        mMinDelta = parsed.minDelta;
        mMinLr = parsed.minLr;
        mCooldown = parsed.cooldown;
        mHasBest = parsed.hasBest;
        mBestMetric = parsed.bestMetric;
        mBadSteps = parsed.badSteps;
        mCooldownCounter = parsed.cooldownCounter;
    }

  private:
    struct ParsedMeta {
        typename BaseType::BaseMetadata base;
        NumericType factor{NumericType{0.1}};
        std::uint64_t patience{10};
        NumericType minDelta{NumericType{1e-4}};
        NumericType minLr{NumericType{1e-7}};
        std::uint64_t cooldown{0};
        bool hasBest{false};
        NumericType bestMetric{NumericType{0}};
        std::uint64_t badSteps{0};
        std::uint64_t cooldownCounter{0};
    };

    static void validateParams(NumericType factor, NumericType minDelta, NumericType minLr) {
        if (!std::isfinite(factor) || factor <= NumericType{0} || factor >= NumericType{1}) {
            throw std::invalid_argument("ReduceLROnPlateau requires factor in (0, 1)");
        }
        details::validateNonNegativeFinite(minDelta, "minDelta");
        details::validatePositiveFinite(minLr, "minLr");
    }

    [[nodiscard]] ParsedMeta parseMetadata(nlohmann::json const& meta) const {
        ParsedMeta parsed;
        parsed.base = this->parseBaseMetadata(meta);
        if (!meta.contains("factor") || !meta.at("factor").is_number()) {
            throw std::invalid_argument("ReduceLROnPlateau checkpoint missing numeric 'factor'");
        }
        if (!meta.contains("patience") || !meta.at("patience").is_number_unsigned()) {
            throw std::invalid_argument("ReduceLROnPlateau checkpoint missing unsigned 'patience'");
        }
        if (!meta.contains("min_delta") || !meta.at("min_delta").is_number()) {
            throw std::invalid_argument("ReduceLROnPlateau checkpoint missing numeric 'min_delta'");
        }
        if (!meta.contains("min_lr") || !meta.at("min_lr").is_number()) {
            throw std::invalid_argument("ReduceLROnPlateau checkpoint missing numeric 'min_lr'");
        }
        if (!meta.contains("cooldown") || !meta.at("cooldown").is_number_unsigned()) {
            throw std::invalid_argument("ReduceLROnPlateau checkpoint missing unsigned 'cooldown'");
        }
        if (!meta.contains("has_best") || !meta.at("has_best").is_boolean()) {
            throw std::invalid_argument("ReduceLROnPlateau checkpoint missing boolean 'has_best'");
        }
        if (!meta.contains("best_metric") || !meta.at("best_metric").is_number()) {
            throw std::invalid_argument("ReduceLROnPlateau checkpoint missing numeric 'best_metric'");
        }
        if (!meta.contains("bad_steps") || !meta.at("bad_steps").is_number_unsigned()) {
            throw std::invalid_argument("ReduceLROnPlateau checkpoint missing unsigned 'bad_steps'");
        }
        if (!meta.contains("cooldown_counter") || !meta.at("cooldown_counter").is_number_unsigned()) {
            throw std::invalid_argument("ReduceLROnPlateau checkpoint missing unsigned 'cooldown_counter'");
        }

        parsed.factor = meta.at("factor").get<NumericType>();
        parsed.patience = meta.at("patience").get<std::uint64_t>();
        parsed.minDelta = meta.at("min_delta").get<NumericType>();
        parsed.minLr = meta.at("min_lr").get<NumericType>();
        parsed.cooldown = meta.at("cooldown").get<std::uint64_t>();
        parsed.hasBest = meta.at("has_best").get<bool>();
        parsed.bestMetric = meta.at("best_metric").get<NumericType>();
        parsed.badSteps = meta.at("bad_steps").get<std::uint64_t>();
        parsed.cooldownCounter = meta.at("cooldown_counter").get<std::uint64_t>();

        validateParams(parsed.factor, parsed.minDelta, parsed.minLr);
        if (!std::isfinite(parsed.bestMetric)) {
            throw std::invalid_argument("ReduceLROnPlateau checkpoint 'best_metric' must be finite");
        }
        return parsed;
    }

    NumericType mFactor;
    std::uint64_t mPatience;
    NumericType mMinDelta;
    NumericType mMinLr;
    std::uint64_t mCooldown;
    bool mHasBest{false};
    NumericType mBestMetric{NumericType{0}};
    std::uint64_t mBadSteps{0};
    std::uint64_t mCooldownCounter{0};
};

} // namespace nnet
