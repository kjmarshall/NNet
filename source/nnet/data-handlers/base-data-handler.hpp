#pragma once

#include "utils/concepts.hpp"

#include <algorithm>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

namespace nnet {

/**
 * Base container for paired (input, target) training and testing datasets.
 */
template <typename InputDataType, typename TargetDataType> class BaseDataHandler {
  public:
    using DataPairType = std::pair<InputDataType, TargetDataType>;
    using VectorInputDataType = std::vector<InputDataType>;
    using VectorTargetDataType = std::vector<TargetDataType>;
    using VectorDataPairType = std::vector<DataPairType>;

    BaseDataHandler() = default;
    BaseDataHandler(BaseDataHandler const&) = default;
    BaseDataHandler(BaseDataHandler&&) noexcept = default;
    BaseDataHandler& operator=(BaseDataHandler const&) = default;
    BaseDataHandler& operator=(BaseDataHandler&&) noexcept = default;
    virtual ~BaseDataHandler() = default;

    [[nodiscard]] VectorDataPairType& trainingData() noexcept { return mTrainingData; }
    [[nodiscard]] VectorDataPairType const& trainingData() const noexcept { return mTrainingData; }
    [[nodiscard]] VectorDataPairType& testingData() noexcept { return mTestingData; }
    [[nodiscard]] VectorDataPairType const& testingData() const noexcept { return mTestingData; }

    [[nodiscard]] static InputDataType const& getInput(DataPairType const& dataPair) noexcept { return dataPair.first; }
    [[nodiscard]] static TargetDataType const& getTarget(DataPairType const& dataPair) noexcept {
        return dataPair.second;
    }

    virtual void loadData(std::string const& /*trainingDataPath*/, std::string const& /*testingDataPath*/,
                          char /*delimiter*/) {}

    void printData(std::ostream& os = std::cout) const {
        auto dataPrinter = [&](VectorDataPairType const& data, std::string const& title) {
            os << title << '\n';
            os << "#Input, Output\n";
            for (auto const& dataPair : data) {
                os << getInput(dataPair).transpose() << " | " << getTarget(dataPair).transpose() << '\n';
            }
        };
        dataPrinter(mTrainingData, "#Training Data: size = " + std::to_string(mTrainingData.size()));
        dataPrinter(mTestingData, "#Testing Data: size = " + std::to_string(mTestingData.size()));
    }

    template <RandomEngineLike Engine> void shuffleTrainingData(Engine& rng) {
        std::shuffle(mTrainingData.begin(), mTrainingData.end(), rng);
    }

  private:
    VectorDataPairType mTrainingData;
    VectorDataPairType mTestingData;
};

} // namespace nnet
