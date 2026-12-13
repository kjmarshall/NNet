#pragma once

#include "data-handlers/base-data-handler.hpp"
#include "utils/concepts.hpp"
#include "utils/numeric-traits.hpp"
#include "utils/utility-functions.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace nnet {

/**
 * Loads delimited tabular regression files into (inputVector, targetVector) pairs.
 * Supports arbitrary input and target dimensions and optional test split loading.
 */
template <NumericTraitsLike NumericTraitsType = DoubleTraits>
class RegressionDataHandler final
    : public BaseDataHandler<typename NumericTraitsType::VectorXType, typename NumericTraitsType::VectorXType> {
  public:
    using NumericType = typename NumericTraitsType::NumericType;
    using VectorXType = typename NumericTraitsType::VectorXType;
    using Base = BaseDataHandler<VectorXType, VectorXType>;
    using VectorDataPairType = typename Base::VectorDataPairType;

    explicit RegressionDataHandler(std::size_t inputDim = 1, std::size_t targetDim = 1)
        : mInputDim(inputDim), mTargetDim(targetDim) {
        if (mInputDim == 0 || mTargetDim == 0) {
            throw std::invalid_argument("RegressionDataHandler requires positive inputDim and targetDim");
        }
    }

    void loadData(std::string const& trainingDataPath, std::string const& testingDataPath = "",
                  char delimiter = ' ') override {
        loadData(trainingDataPath, testingDataPath, delimiter, /*skipHeader=*/false);
    }

    void loadData(std::string const& trainingDataPath, std::string const& testingDataPath, char delimiter,
                  bool skipHeader) {
        VectorDataPairType parsedTrain;
        loadDataFile(trainingDataPath, delimiter, skipHeader, parsedTrain);

        VectorDataPairType parsedTest;
        if (!testingDataPath.empty()) {
            loadDataFile(testingDataPath, delimiter, skipHeader, parsedTest);
        }

        this->trainingData().swap(parsedTrain);
        this->testingData().swap(parsedTest);
    }

  private:
    [[nodiscard]] static NumericType parseStrictNumber(std::string const& token, std::size_t lineNumber,
                                                       std::string const& dataFilePath) {
        if (token.empty()) {
            throw std::runtime_error("Missing numeric token at line " + std::to_string(lineNumber) + " in " +
                                     dataFilePath);
        }
        std::size_t consumed = 0;
        double value = 0.0;
        try {
            value = std::stod(token, &consumed);
        } catch (std::invalid_argument const&) {
            throw std::runtime_error("Invalid numeric token '" + token + "' at line " + std::to_string(lineNumber) +
                                     " in " + dataFilePath);
        } catch (std::out_of_range const&) {
            throw std::runtime_error("Out-of-range numeric token '" + token + "' at line " +
                                     std::to_string(lineNumber) + " in " + dataFilePath);
        }
        const auto casted = static_cast<NumericType>(value);
        if (consumed != token.size() || !std::isfinite(value) || !std::isfinite(casted)) {
            throw std::runtime_error("Invalid numeric token '" + token + "' at line " + std::to_string(lineNumber) +
                                     " in " + dataFilePath);
        }
        return casted;
    }
    void loadDataFile(std::string const& dataFilePath, char delimiter, bool skipHeader,
                      VectorDataPairType& dataVec) const {
        std::ifstream ifs(dataFilePath);
        if (!ifs.is_open()) {
            throw std::runtime_error("Unable to open regression data file: " + dataFilePath);
        }

        std::string line;
        std::size_t lineNumber = 0;
        bool headerSkipped = !skipHeader;
        const std::size_t expectedCols = mInputDim + mTargetDim;
        while (std::getline(ifs, line)) {
            ++lineNumber;
            const std::string trimmed = utils::trim(line);
            if (trimmed.empty() || trimmed.front() == '#') {
                continue;
            }
            if (!headerSkipped) {
                headerSkipped = true;
                continue;
            }

            std::vector<std::string> tokens;
            const bool collapseEmpty = (delimiter == ' ');
            for (auto const& raw : utils::split(trimmed, delimiter)) {
                const std::string tok = utils::trim(raw);
                if (!collapseEmpty || !tok.empty()) {
                    tokens.push_back(tok);
                }
            }
            if (tokens.size() != expectedCols) {
                throw std::runtime_error("Malformed row at line " + std::to_string(lineNumber) + " in " + dataFilePath +
                                         ": expected " + std::to_string(expectedCols) + " columns, got " +
                                         std::to_string(tokens.size()));
            }

            VectorXType input(static_cast<Eigen::Index>(mInputDim));
            for (std::size_t i = 0; i < mInputDim; ++i) {
                input(static_cast<Eigen::Index>(i)) = parseStrictNumber(tokens[i], lineNumber, dataFilePath);
            }
            VectorXType target(static_cast<Eigen::Index>(mTargetDim));
            for (std::size_t i = 0; i < mTargetDim; ++i) {
                target(static_cast<Eigen::Index>(i)) =
                    parseStrictNumber(tokens[mInputDim + i], lineNumber, dataFilePath);
            }
            dataVec.emplace_back(std::move(input), std::move(target));
        }
    }

    std::size_t mInputDim;
    std::size_t mTargetDim;
};

/**
 * Loads MNIST IDX3 image files and IDX1 label files with endian-safe binary parsing,
 * bounds validation, and default [0, 1] pixel normalization.
 */
template <NumericTraitsLike NumericTraitsType = DoubleTraits>
class MNISTDataHandler final
    : public BaseDataHandler<typename NumericTraitsType::VectorXType, typename NumericTraitsType::VectorXType> {
  public:
    using NumericType = typename NumericTraitsType::NumericType;
    using VectorXType = typename NumericTraitsType::VectorXType;
    using Base = BaseDataHandler<VectorXType, VectorXType>;
    using VectorInputDataType = typename Base::VectorInputDataType;
    using VectorTargetDataType = typename Base::VectorTargetDataType;

    MNISTDataHandler() = delete;
    explicit MNISTDataHandler(std::string const& trainingImagesPath, std::string const& trainingLabelsPath,
                              std::string const& testImagesPath, std::string const& testLabelsPath,
                              bool normalizePixels = true) {
        auto trainingImages = readMNISTImages(trainingImagesPath, normalizePixels);
        auto trainingLabels = readMNISTLabels(trainingLabelsPath);
        if (trainingImages.size() != trainingLabels.size()) {
            throw std::runtime_error("MNIST training image count does not match label count");
        }

        auto testImages = readMNISTImages(testImagesPath, normalizePixels);
        auto testLabels = readMNISTLabels(testLabelsPath);
        if (testImages.size() != testLabels.size()) {
            throw std::runtime_error("MNIST test image count does not match label count");
        }

        auto& trainOut = this->trainingData();
        trainOut.reserve(trainingImages.size());
        for (std::size_t i = 0; i < trainingImages.size(); ++i) {
            trainOut.emplace_back(std::move(trainingImages[i]), std::move(trainingLabels[i]));
        }

        auto& testOut = this->testingData();
        testOut.reserve(testImages.size());
        for (std::size_t i = 0; i < testImages.size(); ++i) {
            testOut.emplace_back(std::move(testImages[i]), std::move(testLabels[i]));
        }
    }

    [[nodiscard]] static VectorInputDataType readMNISTImages(std::string const& fullPath, bool normalizePixels = true) {
        std::ifstream file(fullPath, std::ios::binary);
        if (!file.is_open()) {
            throw std::runtime_error("Cannot open MNIST image file: " + fullPath);
        }

        const std::uint32_t magic = readBigEndianU32(file, fullPath);
        if (magic != 2051U) {
            throw std::runtime_error("Invalid MNIST image file magic number in: " + fullPath);
        }
        const std::uint32_t numImages = readBigEndianU32(file, fullPath);
        const std::uint32_t numRows = readBigEndianU32(file, fullPath);
        const std::uint32_t numCols = readBigEndianU32(file, fullPath);
        const std::size_t imageSize = static_cast<std::size_t>(numRows) * static_cast<std::size_t>(numCols);
        if (imageSize == 0) {
            throw std::runtime_error("Invalid zero-size MNIST images in: " + fullPath);
        }

        const NumericType scale = normalizePixels ? (NumericType{1} / NumericType{255}) : NumericType{1};
        std::vector<std::uint8_t> buffer(imageSize);
        VectorInputDataType dataset;
        dataset.reserve(numImages);

        for (std::uint32_t i = 0; i < numImages; ++i) {
            file.read(reinterpret_cast<char*>(buffer.data()), static_cast<std::streamsize>(imageSize));
            if (!file || static_cast<std::size_t>(file.gcount()) != imageSize) {
                throw std::runtime_error("Truncated MNIST image payload in: " + fullPath);
            }
            VectorXType imageData(static_cast<Eigen::Index>(imageSize));
            for (std::size_t j = 0; j < imageSize; ++j) {
                imageData(static_cast<Eigen::Index>(j)) = static_cast<NumericType>(buffer[j]) * scale;
            }
            dataset.emplace_back(std::move(imageData));
        }
        return dataset;
    }

    [[nodiscard]] static VectorTargetDataType readMNISTLabels(std::string const& fullPath,
                                                              std::size_t numClasses = 10) {
        if (numClasses == 0) {
            throw std::invalid_argument("readMNISTLabels requires numClasses > 0");
        }
        std::ifstream file(fullPath, std::ios::binary);
        if (!file.is_open()) {
            throw std::runtime_error("Cannot open MNIST label file: " + fullPath);
        }

        const std::uint32_t magic = readBigEndianU32(file, fullPath);
        if (magic != 2049U) {
            throw std::runtime_error("Invalid MNIST label file magic number in: " + fullPath);
        }
        const std::uint32_t numLabels = readBigEndianU32(file, fullPath);

        VectorTargetDataType dataset;
        dataset.reserve(numLabels);
        for (std::uint32_t i = 0; i < numLabels; ++i) {
            std::uint8_t labelByte = 0;
            file.read(reinterpret_cast<char*>(&labelByte), 1);
            if (!file || file.gcount() != 1) {
                throw std::runtime_error("Truncated MNIST label payload in: " + fullPath);
            }
            if (static_cast<std::size_t>(labelByte) >= numClasses) {
                throw std::runtime_error("MNIST label out of range (" + std::to_string(labelByte) +
                                         ") in: " + fullPath);
            }
            VectorXType oneHot = VectorXType::Zero(static_cast<Eigen::Index>(numClasses));
            oneHot(static_cast<Eigen::Index>(labelByte)) = NumericType{1};
            dataset.emplace_back(std::move(oneHot));
        }
        return dataset;
    }

  private:
    [[nodiscard]] static std::uint32_t readBigEndianU32(std::ifstream& file, std::string const& path) {
        std::array<std::uint8_t, 4> bytes{};
        file.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        if (!file || file.gcount() != static_cast<std::streamsize>(bytes.size())) {
            throw std::runtime_error("Unexpected EOF while reading header of: " + path);
        }
        return (static_cast<std::uint32_t>(bytes[0]) << 24U) | (static_cast<std::uint32_t>(bytes[1]) << 16U) |
               (static_cast<std::uint32_t>(bytes[2]) << 8U) | static_cast<std::uint32_t>(bytes[3]);
    }
};

} // namespace nnet
