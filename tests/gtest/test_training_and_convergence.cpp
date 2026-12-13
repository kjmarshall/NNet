#include "initializers/weight-initializer.hpp"
#include "layers/activation-layer.hpp"
#include "layers/fully-connected-layer.hpp"
#include "loss/loss-function.hpp"
#include "networks/network-trainer.hpp"
#include "networks/neural-network.hpp"
#include "optimizers/optimizers.hpp"
#include "utils/numeric-traits.hpp"
#include "utils/progress-bar.hpp"

#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace {

using Traits = nnet::DoubleTraits;
using MatrixXd = Traits::MatrixXType;
using VectorXd = Traits::VectorXType;

TEST(Training, LinearRegressionConvergesDeterministically) {
    // True function: y = 2.5 * x0 - 1.3 * x1 + 0.7
    std::mt19937 rng(2026U);
    std::uniform_real_distribution<double> dist(-2.0, 2.0);
    std::vector<std::pair<VectorXd, VectorXd>> dataset;
    dataset.reserve(128);
    for (int i = 0; i < 128; ++i) {
        VectorXd x(2);
        x << dist(rng), dist(rng);
        VectorXd y(1);
        y << 2.5 * x(0) - 1.3 * x(1) + 0.7;
        dataset.emplace_back(x, y);
    }

    nnet::NeuralNetwork<Traits> net;
    auto& fc = net.emplaceLayer<nnet::FullyConnectedLayer<Traits>>(2, 1, nnet::LayerType::OUTPUT);
    nnet::GlorotInitializer<Traits> init(101ULL);
    net.initialize(init);

    nnet::AdamOptimizer<Traits> opt(0.05);
    nnet::NetworkTrainer<Traits, nnet::MSELoss> trainer(net, opt);

    double finalLoss = 1.0;
    for (int epoch = 0; epoch < 120; ++epoch) {
        finalLoss = trainer.trainEpoch(dataset, 16, rng);
    }

    EXPECT_LT(finalLoss, 1e-6);
    EXPECT_NEAR(fc.weights()(0, 0), 2.5, 1e-2);
    EXPECT_NEAR(fc.weights()(0, 1), -1.3, 1e-2);
    EXPECT_NEAR(fc.bias()(0), 0.7, 1e-2);
}

TEST(Training, XORNonLinearClassificationConverges) {
    MatrixXd inputs(2, 4);
    inputs << 0.0, 0.0, 1.0, 1.0, //
        0.0, 1.0, 0.0, 1.0;
    MatrixXd targets(1, 4);
    targets << 0.0, 1.0, 1.0, 0.0;

    nnet::NeuralNetwork<Traits> net;
    net.emplaceLayer<nnet::FullyConnectedLayer<Traits>>(2, 8, nnet::LayerType::INPUT);
    net.emplaceLayer<nnet::ActivationLayer<Traits, nnet::TanHActivation>>(8);
    net.emplaceLayer<nnet::FullyConnectedLayer<Traits>>(8, 1, nnet::LayerType::OUTPUT);
    net.emplaceLayer<nnet::ActivationLayer<Traits, nnet::LogisticActivation>>(1);

    nnet::GlorotInitializer<Traits> init(42ULL);
    net.initialize(init);

    nnet::AdamOptimizer<Traits> opt(0.05);
    nnet::NetworkTrainer<Traits, nnet::BinaryCrossEntropyLoss> trainer(net, opt);

    double loss = 1.0;
    for (int step = 0; step < 500; ++step) {
        loss = trainer.trainBatch(inputs, targets);
    }

    EXPECT_LT(loss, 0.02);
    const MatrixXd preds = net.predict(inputs);
    for (Eigen::Index i = 0; i < 4; ++i) {
        const double predictedClass = preds(0, i) > 0.5 ? 1.0 : 0.0;
        EXPECT_DOUBLE_EQ(predictedClass, targets(0, i));
    }
}

TEST(Training, MulticlassReLULogSoftMaxConverges) {
    // 3 linearly-separated Gaussian clusters in R^2
    std::mt19937 rng(77U);
    std::normal_distribution<double> noise(0.0, 0.25);
    const double centers[3][2] = {{-2.0, -1.5}, {2.0, -1.5}, {0.0, 2.2}};

    std::vector<std::pair<VectorXd, VectorXd>> dataset;
    dataset.reserve(150);
    for (int cls = 0; cls < 3; ++cls) {
        for (int i = 0; i < 50; ++i) {
            VectorXd x(2);
            x << centers[cls][0] + noise(rng), centers[cls][1] + noise(rng);
            VectorXd y = VectorXd::Zero(3);
            y(cls) = 1.0;
            dataset.emplace_back(x, y);
        }
    }

    nnet::NeuralNetwork<Traits> net;
    net.emplaceLayer<nnet::FullyConnectedLayer<Traits>>(2, 16, nnet::LayerType::INPUT);
    net.emplaceLayer<nnet::ActivationLayer<Traits, nnet::ReLUActivation>>(16);
    net.emplaceLayer<nnet::FullyConnectedLayer<Traits>>(16, 3, nnet::LayerType::OUTPUT);
    net.emplaceLayer<nnet::ActivationLayer<Traits, nnet::LogSoftMaxActivation>>(3);

    nnet::HeInitializer<Traits> init(314ULL);
    net.initialize(init);

    nnet::AdamOptimizer<Traits> opt(0.02);
    nnet::NetworkTrainer<Traits, nnet::LogCrossEntropyLoss> trainer(net, opt);

    for (int epoch = 0; epoch < 40; ++epoch) {
        (void)trainer.trainEpoch(dataset, 15, rng);
    }

    int correct = 0;
    for (auto const& [x, y] : dataset) {
        const VectorXd pred = net.predict(x);
        Eigen::Index predCls = 0;
        Eigen::Index trueCls = 0;
        pred.maxCoeff(&predCls);
        y.maxCoeff(&trueCls);
        if (predCls == trueCls) {
            ++correct;
        }
    }
    EXPECT_GE(correct, 147); // >= 98% accuracy
}

TEST(Training, TrainablePReLULearnsNegativeSlope) {
    // Target: y = x if x > 0 else 0.4 * x
    MatrixXd x(1, 20);
    MatrixXd y(1, 20);
    for (Eigen::Index i = 0; i < 20; ++i) {
        const double v = -2.0 + 4.0 * static_cast<double>(i) / 19.0;
        x(0, i) = v;
        y(0, i) = (v > 0.0) ? v : 0.4 * v;
    }

    nnet::NeuralNetwork<Traits> net;
    auto& prelu =
        net.emplaceLayer<nnet::ActivationLayer<Traits, nnet::PReLUActivation>>(1, nnet::PReLUActivation<Traits>(0.05));

    nnet::AdamOptimizer<Traits> opt(0.05);
    nnet::NetworkTrainer<Traits, nnet::MSELoss> trainer(net, opt);

    for (int step = 0; step < 200; ++step) {
        (void)trainer.trainBatch(x, y);
    }

    EXPECT_NEAR(prelu.activation().alpha(), 0.4, 1e-3);
}

TEST(Training, ExactSampleWeightedEpochLossAndOnlineSingleSample) {
    // Zero-step learning rate check: verify trainEpoch computes exact unweighted sample mean
    // even when dataset size (10) is not divisible by batchSize (4).
    std::vector<std::pair<VectorXd, VectorXd>> dataset;
    double manualSum = 0.0;
    for (int i = 0; i < 10; ++i) {
        VectorXd x = VectorXd::Constant(1, 1.0);
        VectorXd y = VectorXd::Constant(1, static_cast<double>(i + 1));
        dataset.emplace_back(x, y);
        // Zero weights => prediction = 0 => MSE(0, y) = 0.5 * y^2
        manualSum += 0.5 * static_cast<double>((i + 1) * (i + 1));
    }

    nnet::NeuralNetwork<Traits> net;
    net.emplaceLayer<nnet::FullyConnectedLayer<Traits>>(1, 1, nnet::LayerType::OUTPUT);
    nnet::ZeroInitializer<Traits> zeroInit;
    net.initialize(zeroInit);

    // Tiny lr so weights barely move across the 3 batches.
    nnet::SGDOptimizer<Traits> opt(1e-12);
    nnet::NetworkTrainer<Traits, nnet::MSELoss> trainer(net, opt);

    std::mt19937 rng(1U);
    std::size_t batchesSeen = 0;
    const double epochLoss =
        trainer.trainEpoch(dataset, 4, rng, [&](std::size_t /*idx*/, std::size_t numBatches, double /*loss*/) {
            EXPECT_EQ(numBatches, 3U);
            ++batchesSeen;
        });

    EXPECT_EQ(batchesSeen, 3U);
    EXPECT_NEAR(epochLoss, manualSum / 10.0, 1e-7);

    // dropLast = true drops trailing partial batch (< batchSize) and rejects dataset.size() < batchSize.
    std::size_t droppedBatches = 0;
    (void)trainer.trainEpoch(
        dataset, 4, rng,
        [&](std::size_t /*idx*/, std::size_t numBatches, double /*loss*/) {
            EXPECT_EQ(numBatches, 2U);
            ++droppedBatches;
        },
        /*dropLast=*/true);
    EXPECT_EQ(droppedBatches, 2U);
    EXPECT_THROW((void)trainer.trainEpoch(dataset, 11, rng, {}, /*dropLast=*/true), std::invalid_argument);

    // Huge batchSize must not overflow batch-count arithmetic when dropLast = false.
    std::size_t singleHugeBatch = 0;
    (void)trainer.trainEpoch(dataset, std::numeric_limits<std::size_t>::max(), rng,
                             [&](std::size_t /*idx*/, std::size_t numBatches, double /*loss*/) {
                                 EXPECT_EQ(numBatches, 1U);
                                 ++singleHugeBatch;
                             });
    EXPECT_EQ(singleHugeBatch, 1U);

    // Malformed sample dimensions must be rejected deterministically BEFORE mutating weights, even with dropLast=true.
    auto badDataset = dataset;
    badDataset.back().first = VectorXd::Ones(2);
    std::vector<MatrixXd> weightSnapshot;
    for (auto const& param : net.namedConstParameters()) {
        weightSnapshot.push_back(param.value);
    }
    for (unsigned seed = 0; seed < 5; ++seed) {
        std::mt19937 badRng(seed);
        EXPECT_THROW((void)trainer.trainEpoch(badDataset, 4, badRng, {}, /*dropLast=*/true), std::invalid_argument);
    }
    const auto afterParams = net.namedConstParameters();
    ASSERT_EQ(afterParams.size(), weightSnapshot.size());
    for (std::size_t i = 0; i < weightSnapshot.size(); ++i) {
        EXPECT_EQ(afterParams[i].value, weightSnapshot[i]);
    }

    // Invalid epoch inputs throw instead of infinite-looping.
    EXPECT_THROW((void)trainer.trainEpoch(dataset, 0, rng), std::invalid_argument);
    std::vector<std::pair<VectorXd, VectorXd>> emptyData;
    EXPECT_THROW((void)trainer.trainEpoch(emptyData, 4, rng), std::invalid_argument);

    // Online single-sample training reduces loss on repeated stream samples.
    nnet::SGDOptimizer<Traits> onlineOpt(0.1);
    nnet::NetworkTrainer<Traits, nnet::MSELoss> onlineTrainer(net, onlineOpt);
    const VectorXd xOne = VectorXd::Constant(1, 1.0);
    const VectorXd yFive = VectorXd::Constant(1, 5.0);
    const double loss0 = onlineTrainer.trainSample(xOne, yFive);
    double lossLast = loss0;
    for (int i = 0; i < 30; ++i) {
        lossLast = onlineTrainer.trainSample(xOne, yFive);
    }
    EXPECT_LT(lossLast, 1e-3);
}

TEST(Utils, ProgressBarSafeOnDefaultAndZeroIterations) {
    // Default constructed ProgressBar must destruct cleanly without UB.
    {
        nnet::utils::ProgressBar defaultBar;
        EXPECT_TRUE(defaultBar.isEnded());
        EXPECT_THROW(++defaultBar, std::runtime_error);
    }

    // Zero iterations must not divide by zero.
    {
        std::ostringstream oss;
        nnet::utils::ProgressBar zeroBar(0, "Empty", oss);
        ++zeroBar;
        zeroBar.endProgressBar();
        EXPECT_NE(oss.str().find("100%"), std::string::npos);
    }

    // Normal progress ticks.
    {
        std::ostringstream oss;
        nnet::utils::ProgressBar bar(2, "Running", oss);
        ++bar;
        bar.updateLastPrintedMessage("Halfway");
        ++bar;
        bar.printNewMessage("Done");
        bar.endProgressBar();
        EXPECT_NE(oss.str().find("100%"), std::string::npos);
    }
}

} // namespace
