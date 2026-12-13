#include "data-handlers/data-handlers.hpp"
#include "utils/numeric-traits.hpp"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Traits = nnet::DoubleTraits;

class TempFileGuard {
  public:
    explicit TempFileGuard(std::string const& filename) : mPath(std::filesystem::temp_directory_path() / filename) {
        std::filesystem::remove(mPath);
    }
    ~TempFileGuard() { std::filesystem::remove(mPath); }
    [[nodiscard]] std::filesystem::path const& path() const noexcept { return mPath; }

  private:
    std::filesystem::path mPath;
};

void writeBigEndianU32(std::ofstream& ofs, std::uint32_t value) {
    std::uint8_t b[4] = {
        static_cast<std::uint8_t>((value >> 24U) & 0xFFU),
        static_cast<std::uint8_t>((value >> 16U) & 0xFFU),
        static_cast<std::uint8_t>((value >> 8U) & 0xFFU),
        static_cast<std::uint8_t>(value & 0xFFU),
    };
    ofs.write(reinterpret_cast<char const*>(b), 4);
}

TEST(DataHandlers, RegressionLoadsTrainAndTestSplitsAndRejectsMalformedRows) {
    TempFileGuard trainFile("nnet_test_reg_train.csv");
    TempFileGuard testFile("nnet_test_reg_test.csv");

    {
        std::ofstream ofs(trainFile.path());
        ofs << "# header comment\n";
        ofs << "1.0, 2.0, 3.5\n\n";
        ofs << "-0.5, 4.0, 1.25\n";
    }
    {
        std::ofstream ofs(testFile.path());
        ofs << "0.0, 1.0, 2.0\n";
    }

    nnet::RegressionDataHandler<Traits> handler(2, 1);
    handler.loadData(trainFile.path().string(), testFile.path().string(), ',');

    ASSERT_EQ(handler.trainingData().size(), 2U);
    ASSERT_EQ(handler.testingData().size(), 1U);
    EXPECT_DOUBLE_EQ(handler.trainingData()[0].first(0), 1.0);
    EXPECT_DOUBLE_EQ(handler.trainingData()[0].first(1), 2.0);
    EXPECT_DOUBLE_EQ(handler.trainingData()[0].second(0), 3.5);
    EXPECT_DOUBLE_EQ(handler.testingData()[0].second(0), 2.0);

    // Malformed row with missing column must throw without clobbering previously loaded data.
    TempFileGuard badFile("nnet_test_reg_bad.csv");
    {
        std::ofstream ofs(badFile.path());
        ofs << "1.0, 2.0\n";
    }
    EXPECT_THROW(handler.loadData(badFile.path().string(), "", ','), std::runtime_error);
    EXPECT_EQ(handler.trainingData().size(), 2U);

    // Trailing garbage in numeric token must be rejected strictly.
    TempFileGuard trailingFile("nnet_test_reg_trailing.csv");
    {
        std::ofstream ofs(trailingFile.path());
        ofs << "1.0abc, 2.0, 3.0\n";
    }
    EXPECT_THROW(handler.loadData(trailingFile.path().string(), "", ','), std::runtime_error);
    EXPECT_EQ(handler.trainingData().size(), 2U);
}

TEST(DataHandlers, MNISTParsesBigEndianIDXAndNormalizesPixels) {
    TempFileGuard trainImg("nnet_test_mnist_train_img.idx3");
    TempFileGuard trainLbl("nnet_test_mnist_train_lbl.idx1");
    TempFileGuard testImg("nnet_test_mnist_test_img.idx3");
    TempFileGuard testLbl("nnet_test_mnist_test_lbl.idx1");

    auto writeImages = [](std::filesystem::path const& path, std::vector<std::vector<std::uint8_t>> const& imgs) {
        std::ofstream ofs(path, std::ios::binary);
        writeBigEndianU32(ofs, 2051U);
        writeBigEndianU32(ofs, static_cast<std::uint32_t>(imgs.size()));
        writeBigEndianU32(ofs, 2U);
        writeBigEndianU32(ofs, 2U);
        for (auto const& img : imgs) {
            ofs.write(reinterpret_cast<char const*>(img.data()), static_cast<std::streamsize>(img.size()));
        }
    };

    auto writeLabels = [](std::filesystem::path const& path, std::vector<std::uint8_t> const& lbls) {
        std::ofstream ofs(path, std::ios::binary);
        writeBigEndianU32(ofs, 2049U);
        writeBigEndianU32(ofs, static_cast<std::uint32_t>(lbls.size()));
        ofs.write(reinterpret_cast<char const*>(lbls.data()), static_cast<std::streamsize>(lbls.size()));
    };

    writeImages(trainImg.path(), {{0U, 128U, 255U, 51U}, {255U, 0U, 0U, 255U}});
    writeLabels(trainLbl.path(), {3U, 9U});
    writeImages(testImg.path(), {{255U, 255U, 0U, 0U}});
    writeLabels(testLbl.path(), {0U});

    nnet::MNISTDataHandler<Traits> handler(trainImg.path().string(), trainLbl.path().string(), testImg.path().string(),
                                           testLbl.path().string(), /*normalizePixels=*/true);

    ASSERT_EQ(handler.trainingData().size(), 2U);
    ASSERT_EQ(handler.testingData().size(), 1U);

    EXPECT_DOUBLE_EQ(handler.trainingData()[0].first(0), 0.0);
    EXPECT_NEAR(handler.trainingData()[0].first(1), 128.0 / 255.0, 1e-12);
    EXPECT_DOUBLE_EQ(handler.trainingData()[0].first(2), 1.0);
    EXPECT_NEAR(handler.trainingData()[0].first(3), 51.0 / 255.0, 1e-12);

    EXPECT_DOUBLE_EQ(handler.trainingData()[0].second(3), 1.0);
    EXPECT_DOUBLE_EQ(handler.trainingData()[0].second.sum(), 1.0);
    EXPECT_DOUBLE_EQ(handler.trainingData()[1].second(9), 1.0);
    EXPECT_DOUBLE_EQ(handler.testingData()[0].second(0), 1.0);

    // Out-of-range label (>= 10) must throw.
    TempFileGuard badLbl("nnet_test_mnist_bad_lbl.idx1");
    writeLabels(badLbl.path(), {12U});
    EXPECT_THROW((void)nnet::MNISTDataHandler<Traits>::readMNISTLabels(badLbl.path().string()), std::runtime_error);
}

} // namespace
