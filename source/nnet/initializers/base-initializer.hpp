#pragma once

#include "utils/concepts.hpp"
#include "utils/numeric-traits.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <random>
#include <stdexcept>

namespace nnet {

/**
 * Base class for random weight initializers with both entropy-seeded and
 * deterministic seed construction.
 */
template <NumericTraitsLike NumericTraitsType> class BaseInitializer {
  public:
    using NumericType = typename NumericTraitsType::NumericType;
    using VectorXType = typename NumericTraitsType::VectorXType;
    using MatrixXType = typename NumericTraitsType::MatrixXType;
    using RandomEngineType = std::mt19937;

    BaseInitializer()
        : mRandUniformDist(NumericType{0}, NumericType{1}), mRandNormalDist(NumericType{0}, NumericType{1}) {
        std::random_device rdev;
        std::array<std::seed_seq::result_type, RandomEngineType::state_size> data{};
        std::ranges::generate(data, std::ref(rdev));
        std::seed_seq seedSeq(data.begin(), data.end());
        mRandGen.seed(seedSeq);
    }

    explicit BaseInitializer(std::uint64_t seed)
        : mRandUniformDist(NumericType{0}, NumericType{1}), mRandNormalDist(NumericType{0}, NumericType{1}) {
        const auto lo = static_cast<std::uint32_t>(seed & 0xFFFFFFFFULL);
        const auto hi = static_cast<std::uint32_t>((seed >> 32U) & 0xFFFFFFFFULL);
        std::seed_seq seedSeq{lo, hi};
        mRandGen.seed(seedSeq);
    }

    BaseInitializer(BaseInitializer const&) = default;
    BaseInitializer(BaseInitializer&&) noexcept = default;
    BaseInitializer& operator=(BaseInitializer const&) = default;
    BaseInitializer& operator=(BaseInitializer&&) noexcept = default;
    virtual ~BaseInitializer() = default;

    [[nodiscard]] RandomEngineType& randomEngine() noexcept { return mRandGen; }

    [[nodiscard]] NumericType random() { return mRandUniformDist(mRandGen); }

    [[nodiscard]] NumericType randUniform(NumericType low, NumericType high) {
        if (!std::isfinite(low) || !std::isfinite(high) || low > high) {
            throw std::invalid_argument("randUniform requires finite bounds with low <= high");
        }
        return low + ((high - low) * random());
    }

    [[nodiscard]] NumericType randBernoulli(NumericType probability) {
        return (random() < probability) ? NumericType{1} : NumericType{0};
    }

    [[nodiscard]] int randomInt(int hiExclusive) { return randomInt(0, hiExclusive); }

    [[nodiscard]] int randomInt(int lowInclusive, int hiExclusive) {
        if (lowInclusive >= hiExclusive) {
            throw std::invalid_argument("randomInt requires lowInclusive < hiExclusive");
        }
        std::uniform_int_distribution<int> dist(lowInclusive, hiExclusive - 1);
        return dist(mRandGen);
    }

    [[nodiscard]] NumericType randNormal() { return mRandNormalDist(mRandGen); }

    [[nodiscard]] NumericType randNormal(NumericType mean, NumericType stdDev) {
        return (stdDev * randNormal()) + mean;
    }

    virtual void initWeightMat(MatrixXType& weightMat, std::size_t fanIn, std::size_t fanOut) = 0;

  private:
    RandomEngineType mRandGen;
    std::uniform_real_distribution<NumericType> mRandUniformDist;
    std::normal_distribution<NumericType> mRandNormalDist;
};

} // namespace nnet
