#include "data-handlers/data-handlers.hpp"
#include "data-handlers/dataset-split.hpp"
#include "data-handlers/standard-scaler.hpp"
#include "evaluation/metrics.hpp"
#include "initializers/weight-initializer.hpp"
#include "layers/activation-layer.hpp"
#include "layers/dropout-layer.hpp"
#include "layers/fully-connected-layer.hpp"
#include "layers/normalization-layer.hpp"
#include "loss/loss-function.hpp"
#include "networks/network-trainer.hpp"
#include "networks/neural-network.hpp"
#include "optimizers/lr-scheduler.hpp"
#include "optimizers/optimizers.hpp"
#include "utils/numeric-traits.hpp"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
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

    // Headered CSV with CRLF line endings loads cleanly when skipHeader = true.
    TempFileGuard headerFile("nnet_test_reg_header.csv");
    {
        std::ofstream ofs(headerFile.path(), std::ios::binary);
        ofs << "feat_a,feat_b,target\r\n";
        ofs << "10.0,20.0,30.0\r\n";
        ofs << "40.0,50.0,60.0\r\n";
    }
    handler.loadData(headerFile.path().string(), "", ',', /*skipHeader=*/true);
    ASSERT_EQ(handler.trainingData().size(), 2U);
    EXPECT_TRUE(handler.testingData().empty());
    EXPECT_DOUBLE_EQ(handler.trainingData()[0].first(0), 10.0);
    EXPECT_DOUBLE_EQ(handler.trainingData()[1].second(0), 60.0);

    // NaN / Inf tokens must be rejected without clobbering existing data.
    TempFileGuard nanFile("nnet_test_reg_nan.csv");
    {
        std::ofstream ofs(nanFile.path());
        ofs << "1.0, NaN, 3.0\n";
    }
    EXPECT_THROW(handler.loadData(nanFile.path().string(), "", ','), std::runtime_error);
    EXPECT_EQ(handler.trainingData().size(), 2U);

    // Explicit comma delimiter must NOT silently drop empty fields (consecutive or trailing commas).
    TempFileGuard emptyMidFile("nnet_test_reg_empty_mid.csv");
    {
        std::ofstream ofs(emptyMidFile.path());
        ofs << "1.0,,2.0,3.0\n";
    }
    EXPECT_THROW(handler.loadData(emptyMidFile.path().string(), "", ','), std::runtime_error);

    TempFileGuard emptyExactFile("nnet_test_reg_empty_exact.csv");
    {
        std::ofstream ofs(emptyExactFile.path());
        ofs << "1.0,,3.0\n";
    }
    EXPECT_THROW(handler.loadData(emptyExactFile.path().string(), "", ','), std::runtime_error);

    TempFileGuard trailingCommaFile("nnet_test_reg_trailing_comma.csv");
    {
        std::ofstream ofs(trailingCommaFile.path());
        ofs << "1.0,2.0,3.0,\n";
    }
    EXPECT_THROW(handler.loadData(trailingCommaFile.path().string(), "", ','), std::runtime_error);

    // Non-numeric and out-of-range tokens must throw std::runtime_error with file/line context.
    TempFileGuard nonNumericFile("nnet_test_reg_non_numeric.csv");
    {
        std::ofstream ofs(nonNumericFile.path());
        ofs << "abc, 2.0, 3.0\n";
    }
    try {
        handler.loadData(nonNumericFile.path().string(), "", ',');
        FAIL() << "Expected std::runtime_error for non-numeric token";
    } catch (std::runtime_error const& err) {
        const std::string msg = err.what();
        EXPECT_NE(msg.find("line 1"), std::string::npos);
        EXPECT_NE(msg.find(nonNumericFile.path().filename().string()), std::string::npos);
    }

    TempFileGuard overflowFile("nnet_test_reg_overflow.csv");
    {
        std::ofstream ofs(overflowFile.path());
        ofs << "1e500, 2.0, 3.0\n";
    }
    EXPECT_THROW(handler.loadData(overflowFile.path().string(), "", ','), std::runtime_error);

    // FloatTraits must reject values finite in double that overflow float.
    TempFileGuard floatOverflowFile("nnet_test_reg_float_overflow.csv");
    {
        std::ofstream ofs(floatOverflowFile.path());
        ofs << "1e100, 2.0, 3.0\n";
    }
    nnet::RegressionDataHandler<nnet::FloatTraits> floatHandler(2, 1);
    EXPECT_THROW(floatHandler.loadData(floatOverflowFile.path().string(), "", ','), std::runtime_error);

    // Whitespace-delimited files still collapse multiple spaces cleanly.
    TempFileGuard wsFile("nnet_test_reg_whitespace.txt");
    {
        std::ofstream ofs(wsFile.path());
        ofs << "  1.5    -2.5   4.0  \n";
    }
    handler.loadData(wsFile.path().string(), "", ' ');
    ASSERT_EQ(handler.trainingData().size(), 1U);
    EXPECT_DOUBLE_EQ(handler.trainingData()[0].first(0), 1.5);
    EXPECT_DOUBLE_EQ(handler.trainingData()[0].first(1), -2.5);
    EXPECT_DOUBLE_EQ(handler.trainingData()[0].second(0), 4.0);
}

TEST(DataHandlers, StandardScalerFitTransformInverseConstantAndJsonRoundTrip) {
    using MatrixXd = Traits::MatrixXType;
    using VectorXd = Traits::VectorXType;

    // 3 features x 4 samples: row 0 varies across 1e3 scale, row 1 is constant (zero variance), row 2 small scale.
    MatrixXd train(3, 4);
    train << 1000.0, 2000.0, 3000.0, 4000.0, // mean=2500, std=sqrt(1.25e6)
        7.5, 7.5, 7.5, 7.5,                  // constant -> scale=1.0
        -0.02, 0.0, 0.02, 0.04;              // mean=0.01

    nnet::StandardScaler<Traits> scaler;
    EXPECT_FALSE(scaler.isFitted());
    EXPECT_THROW((void)scaler.transform(train), std::logic_error);

    const MatrixXd scaled = scaler.fitTransform(train);
    EXPECT_TRUE(scaler.isFitted());
    EXPECT_EQ(scaler.numFeatures(), 3U);

    // Non-constant features have mean 0 and unit population std; constant feature maps to 0.
    EXPECT_NEAR(scaled.row(0).mean(), 0.0, 1e-12);
    EXPECT_NEAR(std::sqrt(scaled.row(0).array().square().mean()), 1.0, 1e-12);
    EXPECT_TRUE(scaled.row(1).isZero(1e-12));
    EXPECT_DOUBLE_EQ(scaler.scale()(1), 1.0);
    EXPECT_NEAR(scaled.row(2).mean(), 0.0, 1e-12);
    EXPECT_NEAR(std::sqrt(scaled.row(2).array().square().mean()), 1.0, 1e-12);

    // Inverse transform recovers original values exactly (both matrix and single-vector overloads).
    EXPECT_LT((scaler.inverseTransform(scaled) - train).cwiseAbs().maxCoeff(), 1e-11);
    const VectorXd singleVec = train.col(2);
    const VectorXd singleScaled = scaler.transform(singleVec);
    EXPECT_LT((scaler.inverseTransform(singleScaled) - singleVec).cwiseAbs().maxCoeff(), 1e-11);

    // Dataset pair helpers preserve target/input separation cleanly.
    std::vector<std::pair<VectorXd, VectorXd>> pairs;
    for (Eigen::Index c = 0; c < train.cols(); ++c) {
        VectorXd y(1);
        y << static_cast<double>(c * 10);
        pairs.emplace_back(train.col(c), y);
    }
    nnet::StandardScaler<Traits> inScaler;
    nnet::StandardScaler<Traits> targetScaler;
    inScaler.fitInputs(pairs);
    targetScaler.fitTargets(pairs);
    const auto scaledPairs = targetScaler.transformTargets(inScaler.transformInputs(pairs));
    ASSERT_EQ(scaledPairs.size(), 4U);
    EXPECT_LT((scaledPairs[0].first - scaled.col(0)).cwiseAbs().maxCoeff(), 1e-12);
    EXPECT_NEAR(scaledPairs[0].second(0), -1.3416407864998738, 1e-12);

    // JSON round-trip and validation errors.
    const auto json = scaler.toJson();
    const auto reloaded = nnet::StandardScaler<Traits>::fromJson(json);
    EXPECT_EQ(scaler, reloaded);
    EXPECT_EQ(scaler.transform(train), reloaded.transform(train));

    EXPECT_THROW((nnet::StandardScaler<Traits>(0.0)), std::invalid_argument);
    EXPECT_THROW((void)scaler.transform(MatrixXd::Ones(2, 4)), std::invalid_argument);
    MatrixXd withNan = train;
    withNan(0, 0) = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(scaler.fit(withNan), std::invalid_argument);
    auto badJson = json;
    badJson["scale"][0] = -1.0;
    EXPECT_THROW((void)nnet::StandardScaler<Traits>::fromJson(badJson), std::invalid_argument);
}

TEST(DataHandlers, StandardScalerHandlesExtremeScalesAndFloatConstantFeatures) {
    // DoubleTraits: 1e200 values would overflow naive (x - mean)^2 to Inf.
    // Analytical oracle for [1, 2, 3, 4] * 1e200: mean = 2.5e200, std = sqrt(1.25)*1e200,
    // z-scores = [-3/sqrt(5), -1/sqrt(5), 1/sqrt(5), 3/sqrt(5)].
    using MatrixXd = Traits::MatrixXType;
    MatrixXd extremeDouble(2, 4);
    extremeDouble << 1e200, 2e200, 3e200, 4e200, 1e200, 1e200, 1e200, 1e200;

    nnet::StandardScaler<Traits> doubleScaler;
    const MatrixXd scaledDouble = doubleScaler.fitTransform(extremeDouble);
    ASSERT_TRUE(scaledDouble.allFinite());
    const double invSqrt5 = 1.0 / std::sqrt(5.0);
    EXPECT_NEAR(scaledDouble(0, 0), -3.0 * invSqrt5, 1e-12);
    EXPECT_NEAR(scaledDouble(0, 1), -1.0 * invSqrt5, 1e-12);
    EXPECT_NEAR(scaledDouble(0, 2), 1.0 * invSqrt5, 1e-12);
    EXPECT_NEAR(scaledDouble(0, 3), 3.0 * invSqrt5, 1e-12);
    EXPECT_DOUBLE_EQ(doubleScaler.scale()(1), 1.0);
    EXPECT_DOUBLE_EQ(doubleScaler.mean()(1), 1e200);
    EXPECT_TRUE(scaledDouble.row(1).isZero(0.0));
    const MatrixXd restoredDouble = doubleScaler.inverseTransform(scaledDouble);
    EXPECT_LT(((restoredDouble - extremeDouble).cwiseAbs().array() / 1e200).maxCoeff(), 1e-12);

    // FloatTraits: 1e25f overflows naive float squaring; repeated 1000.1f checks constant-feature stability.
    // Analytical oracle for [1..7] * 1e25f: mean = 4e25f, std = 2e25f, z = [-1.5, -1, -0.5, 0, 0.5, 1, 1.5].
    using MatrixXf = nnet::FloatTraits::MatrixXType;
    MatrixXf extremeFloat(2, 7);
    extremeFloat << 1e25F, 2e25F, 3e25F, 4e25F, 5e25F, 6e25F, 7e25F, 1000.1F, 1000.1F, 1000.1F, 1000.1F, 1000.1F,
        1000.1F, 1000.1F;

    nnet::StandardScaler<nnet::FloatTraits> floatScaler;
    const MatrixXf scaledFloat = floatScaler.fitTransform(extremeFloat);
    ASSERT_TRUE(scaledFloat.allFinite());
    for (Eigen::Index c = 0; c < 7; ++c) {
        const float expectedZ = (static_cast<float>(c) - 3.0F) * 0.5F;
        EXPECT_NEAR(scaledFloat(0, c), expectedZ, 1e-5F);
        EXPECT_FLOAT_EQ(scaledFloat(1, c), 0.0F);
    }
    EXPECT_FLOAT_EQ(floatScaler.mean()(1), 1000.1F);
    EXPECT_FLOAT_EQ(floatScaler.scale()(1), 1.0F);

    // Overflow during transform() must throw std::overflow_error rather than returning Inf.
    MatrixXd tinyScale(1, 2);
    tinyScale << 0.0, 2e-200;
    nnet::StandardScaler<Traits> tinyScaler(1e-300);
    tinyScaler.fit(tinyScale);
    MatrixXd hugeInput(1, 1);
    hugeInput << 1e200;
    EXPECT_THROW((void)tinyScaler.transform(hugeInput), std::overflow_error);
}

TEST(DataHandlers, BinaryClassificationEndToEndWithStandardScalerAndBCE) {
    using MatrixXd = Traits::MatrixXType;
    using VectorXd = Traits::VectorXType;

    // Multi-scale non-linear concentric-ellipse binary classification (features differ by 1000x scale).
    std::mt19937 rng(42U);
    std::uniform_real_distribution<double> dist(-1.5, 1.5);
    std::vector<std::pair<VectorXd, VectorXd>> dataset;
    dataset.reserve(300);
    for (int i = 0; i < 300; ++i) {
        const double u = dist(rng);
        const double v = dist(rng);
        VectorXd x(2);
        x << (1000.0 * u) + 5000.0, (0.001 * v) - 0.5;
        VectorXd y(1);
        y << ((u * u + v * v < 1.0) ? 1.0 : 0.0);
        dataset.emplace_back(x, y);
    }

    const auto split = nnet::trainValidationSplit(dataset, 0.2, rng);
    nnet::StandardScaler<Traits> scaler;
    scaler.fitInputs(split.train);
    const auto trainScaled = scaler.transformInputs(split.train);
    const auto valScaled = scaler.transformInputs(split.validation);
    const auto [valX, valY] = nnet::packDataset(valScaled);

    nnet::NeuralNetwork<Traits> net;
    net.emplaceLayer<nnet::FullyConnectedLayer<Traits>>(2, 24, nnet::LayerType::INPUT);
    net.emplaceLayer<nnet::LayerNormLayer<Traits>>(24);
    net.emplaceLayer<nnet::ActivationLayer<Traits, nnet::SiLUActivation>>(24);
    net.emplaceLayer<nnet::DropoutLayer<Traits>>(24, 0.1, 42ULL);
    net.emplaceLayer<nnet::FullyConnectedLayer<Traits>>(24, 16, nnet::LayerType::HIDDEN);
    net.emplaceLayer<nnet::ActivationLayer<Traits, nnet::SiLUActivation>>(16);
    net.emplaceLayer<nnet::FullyConnectedLayer<Traits>>(16, 1, nnet::LayerType::OUTPUT);
    net.emplaceLayer<nnet::ActivationLayer<Traits, nnet::LogisticActivation>>(1);

    nnet::HeInitializer<Traits> init(42ULL);
    net.initialize(init);

    nnet::AdamOptimizer<Traits> opt(0.01, 0.9, 0.999, 1e-8, 1e-4);
    constexpr std::size_t epochs = 60;
    nnet::CosineAnnealingLR<Traits> sched(opt, epochs, 1e-4);
    nnet::NetworkTrainer<Traits, nnet::BinaryCrossEntropyLoss> trainer(net, opt);

    for (std::size_t epoch = 0; epoch < epochs; ++epoch) {
        (void)trainer.trainEpoch(trainScaled, 32, rng);
        (void)sched.step();
    }

    const MatrixXd valPred = net.predict(valX);
    const double valAcc = nnet::accuracy(valPred, valY);
    const auto cm = nnet::confusionMatrix(valPred, valY);
    EXPECT_GT(valAcc, 0.90) << "Binary val accuracy = " << valAcc << "\nConfusion:\n" << cm;
    EXPECT_EQ(cm.rows(), 2);
    EXPECT_EQ(cm.cols(), 2);
    EXPECT_EQ(cm.sum(), valScaled.size());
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
