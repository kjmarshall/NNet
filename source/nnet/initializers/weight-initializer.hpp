#pragma once

#include "initializers/base-initializer.hpp"
#include "utils/concepts.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace nnet {

/**
 * Gaussian weight initializer: W ~ N(mean, stdDev^2).
 */
template <NumericTraitsLike NumericTraitsType>
class GaussInitializer final : public BaseInitializer<NumericTraitsType> {
  public:
    using BaseInitializerType = BaseInitializer<NumericTraitsType>;
    using NumericType = typename BaseInitializerType::NumericType;
    using MatrixXType = typename BaseInitializerType::MatrixXType;

    explicit GaussInitializer(NumericType mean = NumericType{0}, NumericType stdDev = NumericType{1})
        : BaseInitializerType(), mMean(mean), mStdDev(stdDev) {
        validateStdDev();
    }

    explicit GaussInitializer(std::uint64_t seed, NumericType mean = NumericType{0},
                              NumericType stdDev = NumericType{1})
        : BaseInitializerType(seed), mMean(mean), mStdDev(stdDev) {
        validateStdDev();
    }

    void initWeightMat(MatrixXType& weightMat, std::size_t /*fanIn*/, std::size_t /*fanOut*/) override {
        for (Eigen::Index col = 0; col < weightMat.cols(); ++col) {
            for (Eigen::Index row = 0; row < weightMat.rows(); ++row) {
                weightMat(row, col) = this->randNormal(mMean, mStdDev);
            }
        }
    }

  private:
    void validateStdDev() const {
        if (!std::isfinite(mMean) || !std::isfinite(mStdDev) || mStdDev < NumericType{0}) {
            throw std::invalid_argument("GaussInitializer requires finite mean and non-negative stdDev");
        }
    }

    NumericType mMean;
    NumericType mStdDev;
};

/**
 * Glorot / Xavier normal initializer (Glorot & Bengio, 2010):
 *   W ~ N(0, sqrt(2 / (fanIn + fanOut))^2).
 */
template <NumericTraitsLike NumericTraitsType>
class GlorotInitializer final : public BaseInitializer<NumericTraitsType> {
  public:
    using BaseInitializerType = BaseInitializer<NumericTraitsType>;
    using NumericType = typename BaseInitializerType::NumericType;
    using MatrixXType = typename BaseInitializerType::MatrixXType;

    GlorotInitializer() = default;
    explicit GlorotInitializer(std::uint64_t seed) : BaseInitializerType(seed) {}

    void initWeightMat(MatrixXType& weightMat, std::size_t fanIn, std::size_t fanOut) override {
        if (fanIn + fanOut == 0) {
            throw std::invalid_argument("GlorotInitializer requires fanIn + fanOut > 0");
        }
        const NumericType stdDev = std::sqrt(NumericType{2} / static_cast<NumericType>(fanIn + fanOut));
        for (Eigen::Index col = 0; col < weightMat.cols(); ++col) {
            for (Eigen::Index row = 0; row < weightMat.rows(); ++row) {
                weightMat(row, col) = this->randNormal(NumericType{0}, stdDev);
            }
        }
    }
};

/**
 * He / Kaiming normal initializer (He et al., 2015):
 *   W ~ N(0, sqrt(2 / fanIn)^2).
 */
template <NumericTraitsLike NumericTraitsType> class HeInitializer final : public BaseInitializer<NumericTraitsType> {
  public:
    using BaseInitializerType = BaseInitializer<NumericTraitsType>;
    using NumericType = typename BaseInitializerType::NumericType;
    using MatrixXType = typename BaseInitializerType::MatrixXType;

    HeInitializer() = default;
    explicit HeInitializer(std::uint64_t seed) : BaseInitializerType(seed) {}

    void initWeightMat(MatrixXType& weightMat, std::size_t fanIn, std::size_t /*fanOut*/) override {
        if (fanIn == 0) {
            throw std::invalid_argument("HeInitializer requires fanIn > 0");
        }
        const NumericType stdDev = std::sqrt(NumericType{2} / static_cast<NumericType>(fanIn));
        for (Eigen::Index col = 0; col < weightMat.cols(); ++col) {
            for (Eigen::Index row = 0; row < weightMat.rows(); ++row) {
                weightMat(row, col) = this->randNormal(NumericType{0}, stdDev);
            }
        }
    }
};

/**
 * Zero weight initializer (primarily useful for deterministic unit testing).
 */
template <NumericTraitsLike NumericTraitsType> class ZeroInitializer final : public BaseInitializer<NumericTraitsType> {
  public:
    using BaseInitializerType = BaseInitializer<NumericTraitsType>;
    using MatrixXType = typename BaseInitializerType::MatrixXType;

    ZeroInitializer() = default;

    void initWeightMat(MatrixXType& weightMat, std::size_t /*fanIn*/, std::size_t /*fanOut*/) override {
        weightMat.setZero();
    }
};

static_assert(WeightInitializer<GaussInitializer<DoubleTraits>, DoubleTraits>);
static_assert(WeightInitializer<GlorotInitializer<DoubleTraits>, DoubleTraits>);
static_assert(WeightInitializer<HeInitializer<DoubleTraits>, DoubleTraits>);
static_assert(WeightInitializer<ZeroInitializer<DoubleTraits>, DoubleTraits>);

static_assert(WeightInitializer<GlorotInitializer<FloatTraits>, FloatTraits>);
static_assert(WeightInitializer<HeInitializer<FloatTraits>, FloatTraits>);

} // namespace nnet
