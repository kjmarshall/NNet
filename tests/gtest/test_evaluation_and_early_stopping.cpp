#include "data-handlers/dataset-split.hpp"
#include "evaluation/early-stopping.hpp"
#include "evaluation/metrics.hpp"
#include "initializers/weight-initializer.hpp"
#include "layers/activation-layer.hpp"
#include "layers/fully-connected-layer.hpp"
#include "loss/loss-function.hpp"
#include "networks/network-trainer.hpp"
#include "networks/neural-network.hpp"
#include "optimizers/grad-clipping.hpp"
#include "optimizers/lr-scheduler.hpp"
#include "optimizers/optimizers.hpp"
#include "serialization/checkpoint.hpp"
#include "utils/numeric-traits.hpp"

#include <cmath>
#include <filesystem>
#include <gtest/gtest.h>
#include <limits>
#include <memory>
#include <numbers>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using Traits = nnet::DoubleTraits;
using MatrixXd = Traits::MatrixXType;
using VectorXd = Traits::VectorXType;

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

TEST(EvaluationMetrics, AccuracyAndConfusionMatrixMulticlassAndBinary) {
    // 3 classes, 5 samples: true = [0, 1, 2, 1, 0], pred = [0, 2, 2, 1, 1] -> 3/5 correct.
    MatrixXd targets(3, 5);
    targets << 1.0, 0.0, 0.0, 0.0, 1.0, //
        0.0, 1.0, 0.0, 1.0, 0.0,        //
        0.0, 0.0, 1.0, 0.0, 0.0;
    MatrixXd preds(3, 5);
    preds << 0.8, 0.1, 0.05, 0.1, 0.2, //
        0.1, 0.2, 0.15, 0.7, 0.6,      //
        0.1, 0.7, 0.80, 0.2, 0.2;

    EXPECT_DOUBLE_EQ(nnet::accuracy(preds, targets), 0.6);

    const auto cm = nnet::confusionMatrix(preds, targets);
    ASSERT_EQ(cm.rows(), 3);
    ASSERT_EQ(cm.cols(), 3);
    EXPECT_EQ(cm(0, 0), 1U);
    EXPECT_EQ(cm(0, 1), 1U);
    EXPECT_EQ(cm(0, 2), 0U);
    EXPECT_EQ(cm(1, 0), 0U);
    EXPECT_EQ(cm(1, 1), 1U);
    EXPECT_EQ(cm(1, 2), 1U);
    EXPECT_EQ(cm(2, 0), 0U);
    EXPECT_EQ(cm(2, 1), 0U);
    EXPECT_EQ(cm(2, 2), 1U);
    EXPECT_EQ(cm.sum(), 5U);
    EXPECT_DOUBLE_EQ(static_cast<double>(cm.trace()) / static_cast<double>(cm.sum()), nnet::accuracy(preds, targets));

    // Binary classification (rows == 1).
    MatrixXd binTargets(1, 4);
    binTargets << 0.0, 1.0, 1.0, 0.0;
    MatrixXd binPreds(1, 4);
    binPreds << 0.2, 0.8, 0.4, 0.6; // TN, TP, FN, FP -> 2/4 = 0.5
    EXPECT_DOUBLE_EQ(nnet::accuracy(binPreds, binTargets), 0.5);
    const auto binCm = nnet::confusionMatrix(binPreds, binTargets);
    ASSERT_EQ(binCm.rows(), 2);
    ASSERT_EQ(binCm.cols(), 2);
    EXPECT_EQ(binCm(0, 0), 1U); // TN
    EXPECT_EQ(binCm(0, 1), 1U); // FP
    EXPECT_EQ(binCm(1, 0), 1U); // FN
    EXPECT_EQ(binCm(1, 1), 1U); // TP

    // Custom threshold = 0.35 -> pred classes [0, 1, 1, 1] => 3/4 correct.
    EXPECT_DOUBLE_EQ(nnet::accuracy(binPreds, binTargets, 0.35), 0.75);
}

TEST(EvaluationMetrics, RegressionR2MaeRmseAndValidation) {
    MatrixXd targets(1, 4);
    targets << 1.0, 2.0, 3.0, 4.0; // mean = 2.5, ssTot = 2.25 + 0.25 + 0.25 + 2.25 = 5.0
    MatrixXd preds(1, 4);
    preds << 1.5, 1.5, 3.5, 3.5; // residual = [-0.5, 0.5, -0.5, 0.5], ssRes = 1.0

    EXPECT_NEAR(nnet::r2Score(preds, targets), 1.0 - (1.0 / 5.0), 1e-15);
    EXPECT_NEAR(nnet::mae(preds, targets), 0.5, 1e-15);
    EXPECT_NEAR(nnet::rmse(preds, targets), 0.5, 1e-15);
    EXPECT_DOUBLE_EQ(nnet::r2Score(targets, targets), 1.0);

    // Constant target edge cases: exact prediction -> 1.0, imperfect -> 0.0 (no NaN/Inf).
    const MatrixXd constTarget = MatrixXd::Constant(1, 4, 3.0);
    EXPECT_DOUBLE_EQ(nnet::r2Score(constTarget, constTarget), 1.0);
    EXPECT_DOUBLE_EQ(nnet::r2Score(preds, constTarget), 0.0);

    // Invalid inputs throw.
    EXPECT_THROW((void)nnet::r2Score(MatrixXd::Ones(1, 3), targets), std::invalid_argument);
    MatrixXd badPreds = preds;
    badPreds(0, 0) = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW((void)nnet::r2Score(badPreds, targets), std::invalid_argument);
    EXPECT_THROW((void)nnet::accuracy(badPreds, targets), std::invalid_argument);
}

TEST(DatasetSplit, DeterministicDisjointPartitionAndPackDataset) {
    std::vector<std::pair<VectorXd, VectorXd>> dataset;
    dataset.reserve(25);
    for (int i = 0; i < 25; ++i) {
        VectorXd x(2);
        x << static_cast<double>(i), static_cast<double>(2 * i);
        VectorXd y(1);
        y << static_cast<double>(i * i);
        dataset.emplace_back(x, y);
    }

    std::mt19937 rngA(12345U);
    std::mt19937 rngB(12345U);
    const auto splitA = nnet::trainValidationSplit(dataset, 0.2, rngA);
    const auto splitB = nnet::trainValidationSplit(dataset, 0.2, rngB);

    ASSERT_EQ(splitA.train.size(), 20U);
    ASSERT_EQ(splitA.validation.size(), 5U);
    EXPECT_EQ(splitA.train, splitB.train);
    EXPECT_EQ(splitA.validation, splitB.validation);

    // Verify disjoint complete coverage.
    std::set<int> seenIds;
    for (auto const& [x, y] : splitA.train) {
        seenIds.insert(static_cast<int>(x(0)));
    }
    for (auto const& [x, y] : splitA.validation) {
        seenIds.insert(static_cast<int>(x(0)));
    }
    EXPECT_EQ(seenIds.size(), dataset.size());

    // Pack into contiguous Eigen matrices.
    const auto [xMat, yMat] = nnet::packDataset(splitA.validation);
    EXPECT_EQ(xMat.rows(), 2);
    EXPECT_EQ(xMat.cols(), 5);
    EXPECT_EQ(yMat.rows(), 1);
    EXPECT_EQ(yMat.cols(), 5);
    for (Eigen::Index c = 0; c < 5; ++c) {
        EXPECT_EQ(xMat.col(c), splitA.validation[static_cast<std::size_t>(c)].first);
        EXPECT_EQ(yMat.col(c), splitA.validation[static_cast<std::size_t>(c)].second);
    }

    EXPECT_THROW((void)nnet::trainValidationSplitIndices(1, 0.2, rngA), std::invalid_argument);
    EXPECT_THROW((void)nnet::trainValidationSplitIndices(10, 0.0, rngA), std::invalid_argument);
    EXPECT_THROW((void)nnet::trainValidationSplitIndices(10, 1.0, rngA), std::invalid_argument);
}

TEST(EarlyStopping, TriggerRestoreBestWeightsAndBestCheckpointFile) {
    TempFileGuard tmp("nnet_test_early_stopping_best.safetensors");

    nnet::NeuralNetwork<Traits> net;
    auto& fc = net.emplaceLayer<nnet::FullyConnectedLayer<Traits>>(2, 1, nnet::LayerType::OUTPUT);
    nnet::AdamOptimizer<Traits> opt(0.01);
    nnet::StepLR<Traits> sched(opt, 5, 0.5);

    nnet::EarlyStopping<Traits> es(/*patience=*/2, /*minDelta=*/0.05, tmp.path());

    // Epoch 1: loss 1.0 (best #1)
    fc.weights() << 1.0, 2.0;
    fc.bias() << 0.5;
    EXPECT_FALSE(es.step(1.0, net, opt, sched));
    EXPECT_EQ(es.bestStep(), 1U);
    EXPECT_DOUBLE_EQ(es.bestLoss(), 1.0);

    // Epoch 2: loss 0.8 (improves by 0.2 > 0.05 -> best #2)
    fc.weights() << 3.0, 4.0;
    fc.bias() << -0.5;
    const MatrixXd bestW = fc.weights();
    const VectorXd bestB = fc.bias();
    EXPECT_FALSE(es.step(0.8, net, opt, sched));
    EXPECT_EQ(es.bestStep(), 2U);
    EXPECT_DOUBLE_EQ(es.bestLoss(), 0.8);
    EXPECT_EQ(es.badEpochs(), 0U);

    // Epoch 3: loss 0.78 (improvement 0.02 < minDelta=0.05 -> bad #1)
    fc.weights() << 9.0, 9.0;
    fc.bias() << 9.0;
    EXPECT_FALSE(es.step(0.78, net, opt, sched));
    EXPECT_EQ(es.badEpochs(), 1U);

    // Epoch 4: loss 0.85 -> bad #2 == patience => trigger stop!
    fc.weights() << -99.0, -99.0;
    fc.bias() << -99.0;
    EXPECT_TRUE(es.step(0.85, net, opt, sched));
    EXPECT_TRUE(es.shouldStop());
    EXPECT_EQ(es.bestStep(), 2U);

    // In-memory restore recovers epoch 2 weights exactly.
    es.restoreBestWeights(net);
    EXPECT_EQ(fc.weights(), bestW);
    EXPECT_EQ(fc.bias(), bestB);

    // Disk checkpoint saved at epoch 2 also recovers exact epoch 2 weights + metadata.
    nnet::AdamOptimizer<Traits> loadedOpt(0.5);
    nnet::StepLR<Traits> loadedSched(loadedOpt, 10, 0.9);
    const auto loadedNet = nnet::loadCheckpointModel<Traits>(tmp.path(), loadedOpt, loadedSched);
    EXPECT_EQ(loadedNet, net);

    // Restoring into a mismatched topology throws without mutating.
    nnet::NeuralNetwork<Traits> wrongNet;
    auto& wrongFc = wrongNet.emplaceLayer<nnet::FullyConnectedLayer<Traits>>(3, 1, nnet::LayerType::OUTPUT);
    wrongFc.weights() << 7.0, 8.0, 9.0;
    const MatrixXd origWrongW = wrongFc.weights();
    EXPECT_THROW(es.restoreBestWeights(wrongNet), std::invalid_argument);
    EXPECT_EQ(wrongFc.weights(), origWrongW);

    // Fresh EarlyStopping with no recorded weights throws on restore.
    nnet::EarlyStopping<Traits> freshEs(2);
    EXPECT_THROW(freshEs.restoreBestWeights(net), std::logic_error);
    EXPECT_THROW((nnet::EarlyStopping<Traits>(0)), std::invalid_argument);
    EXPECT_THROW((nnet::EarlyStopping<Traits>(2, -0.1)), std::invalid_argument);
    EXPECT_THROW((void)freshEs.step(std::numeric_limits<double>::infinity()), std::invalid_argument);
}

TEST(ScientificML, SirenConvergesOnHighFrequency2DFieldWithSchedulersAndClipping) {
    // High-frequency 2D field on [-1, 1]^2.
    std::vector<std::pair<VectorXd, VectorXd>> dataset;
    constexpr int gridN = 15;
    dataset.reserve(static_cast<std::size_t>(gridN * gridN));
    for (int ix = 0; ix < gridN; ++ix) {
        const double xVal = -1.0 + 2.0 * static_cast<double>(ix) / (gridN - 1);
        for (int iy = 0; iy < gridN; ++iy) {
            const double yVal = -1.0 + 2.0 * static_cast<double>(iy) / (gridN - 1);
            VectorXd x(2);
            x << xVal, yVal;
            VectorXd y(1);
            y << std::sin(3.0 * xVal) * std::cos(3.0 * yVal) + 0.5 * std::sin(5.0 * (xVal - yVal));
            dataset.emplace_back(x, y);
        }
    }

    std::mt19937 rng(2026U);
    const auto split = nnet::trainValidationSplit(dataset, 0.2, rng);
    const auto [valX, valY] = nnet::packDataset(split.validation);

    constexpr double omega0 = 10.0;
    nnet::NeuralNetwork<Traits> net;
    net.emplaceLayer<nnet::FullyConnectedLayer<Traits>>(2, 32, nnet::LayerType::INPUT);
    net.emplaceLayer<nnet::ActivationLayer<Traits, nnet::SinActivation>>(32, nnet::SinActivation<Traits>(omega0));
    net.emplaceLayer<nnet::FullyConnectedLayer<Traits>>(32, 32, nnet::LayerType::HIDDEN);
    net.emplaceLayer<nnet::ActivationLayer<Traits, nnet::SinActivation>>(32, nnet::SinActivation<Traits>(omega0));
    net.emplaceLayer<nnet::FullyConnectedLayer<Traits>>(32, 1, nnet::LayerType::OUTPUT);

    nnet::SirenInitializer<Traits> init(42ULL, omega0);
    net.initialize(init);

    nnet::AdamOptimizer<Traits> opt(5e-3);
    constexpr std::size_t totalEpochs = 150;
    nnet::WarmupScheduler<Traits> sched(
        opt, 10, std::make_unique<nnet::CosineAnnealingLR<Traits>>(opt, totalEpochs - 10, 1e-5), 0.1);
    nnet::NetworkTrainer<Traits, nnet::MSELoss> trainer(net, opt);
    trainer.setPostBackwardHook([](nnet::NeuralNetwork<Traits>& n) { (void)nnet::clipGradNorm(n, 5.0); });

    nnet::EarlyStopping<Traits> earlyStopping(/*patience=*/40, /*minDelta=*/1e-6);

    for (std::size_t epoch = 1; epoch <= totalEpochs; ++epoch) {
        (void)trainer.trainEpoch(split.train, 32, rng);
        (void)sched.step();
        const double valLoss = trainer.evaluateLoss(valX, valY);
        if (earlyStopping.step(valLoss, net)) {
            break;
        }
    }

    earlyStopping.restoreBestWeights(net);
    const MatrixXd valPred = net.predict(valX);
    const double valR2 = nnet::r2Score(valPred, valY);
    const double valRmse = nnet::rmse(valPred, valY);
    EXPECT_GT(valR2, 0.95) << "SIREN validation R^2 = " << valR2 << ", RMSE = " << valRmse;
}

} // namespace
