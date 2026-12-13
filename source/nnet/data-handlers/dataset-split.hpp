#pragma once

#include "utils/concepts.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

namespace nnet {

struct IndexSplit {
    std::vector<std::size_t> trainIndices;
    std::vector<std::size_t> validationIndices;
};

template <typename SampleType> struct DatasetSplit {
    std::vector<SampleType> train;
    std::vector<SampleType> validation;
};

/**
 * Generates a deterministic, disjoint train/validation index partition using the supplied RNG.
 * Guarantees both partitions are non-empty whenever numSamples >= 2.
 */
template <RandomEngineLike Engine>
[[nodiscard]] IndexSplit trainValidationSplitIndices(std::size_t numSamples, double validationFraction, Engine& rng) {
    if (numSamples < 2) {
        throw std::invalid_argument("trainValidationSplit requires at least 2 samples");
    }
    if (!std::isfinite(validationFraction) || validationFraction <= 0.0 || validationFraction >= 1.0) {
        throw std::invalid_argument("trainValidationSplit requires validationFraction in (0, 1)");
    }

    const auto rawValCount =
        static_cast<std::size_t>(std::llround(validationFraction * static_cast<double>(numSamples)));
    const std::size_t valCount = std::clamp(rawValCount, std::size_t{1}, numSamples - 1);
    const std::size_t trainCount = numSamples - valCount;

    std::vector<std::size_t> shuffled(numSamples);
    std::iota(shuffled.begin(), shuffled.end(), std::size_t{0});
    std::shuffle(shuffled.begin(), shuffled.end(), rng);

    IndexSplit split;
    split.trainIndices.assign(shuffled.begin(), shuffled.begin() + static_cast<std::ptrdiff_t>(trainCount));
    split.validationIndices.assign(shuffled.begin() + static_cast<std::ptrdiff_t>(trainCount), shuffled.end());
    return split;
}

/**
 * Splits a contiguous span of samples deterministically into disjoint train and validation sets.
 */
template <typename SampleType, RandomEngineLike Engine>
[[nodiscard]] DatasetSplit<SampleType> trainValidationSplit(std::span<SampleType const> dataset,
                                                            double validationFraction, Engine& rng) {
    const auto idxSplit = trainValidationSplitIndices(dataset.size(), validationFraction, rng);
    DatasetSplit<SampleType> split;
    split.train.reserve(idxSplit.trainIndices.size());
    split.validation.reserve(idxSplit.validationIndices.size());
    for (const std::size_t idx : idxSplit.trainIndices) {
        split.train.push_back(dataset[idx]);
    }
    for (const std::size_t idx : idxSplit.validationIndices) {
        split.validation.push_back(dataset[idx]);
    }
    return split;
}

/**
 * Convenience overload accepting std::vector directly (preserving template argument deduction).
 */
template <typename SampleType, RandomEngineLike Engine>
[[nodiscard]] DatasetSplit<SampleType> trainValidationSplit(std::vector<SampleType> const& dataset,
                                                            double validationFraction, Engine& rng) {
    return trainValidationSplit(std::span<SampleType const>(dataset), validationFraction, rng);
}

} // namespace nnet
