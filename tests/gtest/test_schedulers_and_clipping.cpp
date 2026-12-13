#include "initializers/weight-initializer.hpp"
#include "layers/activation-layer.hpp"
#include "layers/fully-connected-layer.hpp"
#include "loss/loss-function.hpp"
#include "networks/network-trainer.hpp"
#include "networks/neural-network.hpp"
#include "optimizers/grad-clipping.hpp"
#include "optimizers/lr-scheduler.hpp"
#include "optimizers/optimizers.hpp"
#include "utils/numeric-traits.hpp"

#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <memory>
#include <numbers>
#include <stdexcept>
#include <vector>

namespace {

using Traits = nnet::DoubleTraits;
using MatrixXd = Traits::MatrixXType;

nnet::NeuralNetwork<Traits> makeTwoLayerNet() {
    nnet::NeuralNetwork<Traits> net;
    net.emplaceLayer<nnet::FullyConnectedLayer<Traits>>(2, 3, nnet::LayerType::INPUT);
    net.emplaceLayer<nnet::ActivationLayer<Traits, nnet::PReLUActivation>>(3, nnet::PReLUActivation<Traits>(0.25));
    net.emplaceLayer<nnet::FullyConnectedLayer<Traits>>(3, 1, nnet::LayerType::OUTPUT);
    nnet::GlorotInitializer<Traits> init(77ULL);
    net.initialize(init);
    return net;
}

TEST(LRSchedulers, StepLRTrajectoryMetadataAndValidation) {
    nnet::SGDOptimizer<Traits> opt(0.1);
    nnet::StepLR<Traits> sched(opt, 3, 0.5);

    EXPECT_EQ(sched.typeName(), "step_lr");
    EXPECT_DOUBLE_EQ(opt.learningRate(), 0.1);
    EXPECT_EQ(sched.lastStep(), 0U);

    const std::vector<double> expected = {0.1, 0.1, 0.05, 0.05, 0.05, 0.025, 0.025};
    for (std::size_t i = 0; i < expected.size(); ++i) {
        const double lr = sched.step();
        EXPECT_NEAR(lr, expected[i], 1e-15) << "at step " << (i + 1);
        EXPECT_DOUBLE_EQ(opt.learningRate(), lr);
    }

    // Metadata round-trip parity.
    const auto savedMeta = sched.metadata();
    nnet::SGDOptimizer<Traits> opt2(0.9);
    nnet::StepLR<Traits> sched2(opt2, 10, 0.9);
    sched2.loadMetadata(savedMeta);
    EXPECT_EQ(sched2.lastStep(), sched.lastStep());
    EXPECT_DOUBLE_EQ(opt2.learningRate(), opt.learningRate());
    for (int k = 0; k < 5; ++k) {
        EXPECT_NEAR(sched2.step(), sched.step(), 1e-15);
    }

    EXPECT_THROW((nnet::StepLR<Traits>(opt, 0, 0.5)), std::invalid_argument);
    EXPECT_THROW((nnet::StepLR<Traits>(opt, 2, 0.0)), std::invalid_argument);
    EXPECT_THROW((nnet::StepLR<Traits>(opt, 2, -0.5)), std::invalid_argument);
}

TEST(LRSchedulers, ExponentialLRTrajectoryAndMetadata) {
    nnet::AdamOptimizer<Traits> opt(0.05);
    nnet::ExponentialLR<Traits> sched(opt, 0.9);

    for (std::uint64_t step = 1; step <= 6; ++step) {
        const double lr = sched.step();
        EXPECT_NEAR(lr, 0.05 * std::pow(0.9, static_cast<double>(step)), 1e-15);
    }

    const auto meta = sched.metadata();
    nnet::AdamOptimizer<Traits> opt2(1.0);
    nnet::ExponentialLR<Traits> sched2(opt2, 0.5);
    sched2.loadMetadata(meta);
    EXPECT_NEAR(sched2.step(), sched.step(), 1e-15);

    // Underflow clamping keeps LR strictly positive instead of throwing.
    nnet::SGDOptimizer<Traits> optTiny(1e-10);
    nnet::ExponentialLR<Traits> tinySched(optTiny, 1e-100);
    const double clamped = tinySched.computeLearningRate(10);
    EXPECT_GT(clamped, 0.0);

    EXPECT_THROW((nnet::ExponentialLR<Traits>(opt, 0.0)), std::invalid_argument);
    EXPECT_THROW((nnet::ExponentialLR<Traits>(opt, -0.1)), std::invalid_argument);
}

TEST(LRSchedulers, CosineAnnealingLRTrajectoryClampingAndDefaultEtaMin) {
    constexpr std::uint64_t tMax = 10;
    constexpr double baseLr = 0.01;
    constexpr double etaMin = 0.001;

    nnet::AdamOptimizer<Traits> opt(baseLr);
    nnet::CosineAnnealingLR<Traits> sched(opt, tMax, etaMin);
    EXPECT_DOUBLE_EQ(sched.computeLearningRate(0), baseLr);

    for (std::uint64_t t = 1; t <= tMax; ++t) {
        const double lr = sched.step();
        const double expected =
            etaMin + 0.5 * (baseLr - etaMin) * (1.0 + std::cos(std::numbers::pi * static_cast<double>(t) / tMax));
        EXPECT_NEAR(lr, expected, 1e-15) << "at t = " << t;
    }

    // Halfway exact midpoint and post-tMax clamping at etaMin.
    EXPECT_NEAR(sched.computeLearningRate(5), 0.5 * (baseLr + etaMin), 1e-15);
    EXPECT_DOUBLE_EQ(sched.step(), etaMin);
    EXPECT_DOUBLE_EQ(sched.step(), etaMin);

    // 2-arg constructor works even for very small base LRs.
    nnet::SGDOptimizer<Traits> tinyOpt(1e-9);
    nnet::CosineAnnealingLR<Traits> tinyCos(tinyOpt, 4);
    EXPECT_GT(tinyCos.etaMin(), 0.0);
    EXPECT_LT(tinyCos.etaMin(), 1e-9);
    for (int i = 0; i < 4; ++i) {
        EXPECT_GT(tinyCos.step(), 0.0);
    }

    EXPECT_THROW((nnet::CosineAnnealingLR<Traits>(opt, 0, 1e-4)), std::invalid_argument);
    EXPECT_THROW((nnet::CosineAnnealingLR<Traits>(opt, 10, 0.0)), std::invalid_argument);
    nnet::SGDOptimizer<Traits> optBase(0.01);
    EXPECT_THROW((nnet::CosineAnnealingLR<Traits>(optBase, 10, 0.02)), std::invalid_argument);
}

TEST(LRSchedulers, WarmupPlusCosineCompositionAndCheckpointResumeParity) {
    constexpr double baseLr = 0.01;
    constexpr double etaMin = 1e-4;
    constexpr double startFactor = 0.1;
    constexpr std::uint64_t warmupSteps = 4;
    constexpr std::uint64_t cosineSteps = 6;

    nnet::AdamOptimizer<Traits> refOpt(baseLr);
    nnet::WarmupScheduler<Traits> refSched(
        refOpt, warmupSteps, std::make_unique<nnet::CosineAnnealingLR<Traits>>(refOpt, cosineSteps, etaMin),
        startFactor);

    // Constructor immediately applies the warmed-down initial LR before step 1.
    EXPECT_NEAR(refOpt.learningRate(), baseLr * startFactor, 1e-15);

    std::vector<double> refTrajectory;
    refTrajectory.push_back(refOpt.learningRate());
    for (std::uint64_t step = 1; step <= warmupSteps + cosineSteps + 2; ++step) {
        refTrajectory.push_back(refSched.step());
    }

    // Verify linear warmup steps 0..4 reach exact baseLr at step 4.
    for (std::uint64_t t = 0; t <= warmupSteps; ++t) {
        const double expected = baseLr * (startFactor + (1.0 - startFactor) * static_cast<double>(t) / warmupSteps);
        EXPECT_NEAR(refTrajectory[t], expected, 1e-15);
    }
    EXPECT_NEAR(refTrajectory[warmupSteps], baseLr, 1e-15);

    // Verify cosine phase steps 5..10 match CosineAnnealingLR(1..6).
    for (std::uint64_t k = 1; k <= cosineSteps; ++k) {
        const double expected = etaMin + 0.5 * (baseLr - etaMin) *
                                             (1.0 + std::cos(std::numbers::pi * static_cast<double>(k) / cosineSteps));
        EXPECT_NEAR(refTrajectory[warmupSteps + k], expected, 1e-15);
    }

    // Resume mid-warmup (after step 2) and post-warmup (after step 6) must match refTrajectory identically.
    for (const std::uint64_t splitStep : {std::uint64_t{2}, std::uint64_t{6}}) {
        nnet::AdamOptimizer<Traits> optA(baseLr);
        nnet::WarmupScheduler<Traits> schedA(
            optA, warmupSteps, std::make_unique<nnet::CosineAnnealingLR<Traits>>(optA, cosineSteps, etaMin),
            startFactor);
        for (std::uint64_t s = 0; s < splitStep; ++s) {
            (void)schedA.step();
        }
        const auto savedMeta = schedA.metadata();

        nnet::AdamOptimizer<Traits> optB(0.5);
        nnet::WarmupScheduler<Traits> schedB(optB, 1, std::make_unique<nnet::CosineAnnealingLR<Traits>>(optB, 2, 1e-5),
                                             0.5);
        schedB.loadMetadata(savedMeta);
        EXPECT_NEAR(optB.learningRate(), refTrajectory[splitStep], 1e-15);
        for (std::uint64_t s = splitStep + 1; s < refTrajectory.size(); ++s) {
            EXPECT_NEAR(schedB.step(), refTrajectory[s], 1e-15)
                << "mismatch after splitStep=" << splitStep << " at step=" << s;
        }
    }

    // Validation: inner scheduler bound to a different optimizer must be rejected.
    nnet::SGDOptimizer<Traits> otherOpt(0.01);
    EXPECT_THROW((nnet::WarmupScheduler<Traits>(refOpt, 2, std::make_unique<nnet::StepLR<Traits>>(otherOpt, 2, 0.5))),
                 std::invalid_argument);
    EXPECT_THROW((nnet::WarmupScheduler<Traits>(otherOpt, 2, nullptr, 0.0)), std::invalid_argument);
    EXPECT_THROW((nnet::WarmupScheduler<Traits>(otherOpt, 2, nullptr, 1.5)), std::invalid_argument);
}

TEST(LRSchedulers, ReduceLROnPlateauPatienceCooldownMinLrAndResume) {
    nnet::AdamOptimizer<Traits> opt(0.1);
    nnet::ReduceLROnPlateau<Traits> sched(opt, /*factor=*/0.5, /*patience=*/2, /*minDelta=*/0.01,
                                          /*minLr=*/0.03, /*cooldown=*/1);

    // Step 1: initial best = 1.0
    EXPECT_DOUBLE_EQ(sched.step(1.0), 0.1);
    EXPECT_TRUE(sched.hasBestMetric());
    EXPECT_DOUBLE_EQ(sched.bestMetric(), 1.0);

    // Step 2: improvement by 0.005 < minDelta (0.01) => bad #1
    EXPECT_DOUBLE_EQ(sched.step(0.995), 0.1);
    EXPECT_EQ(sched.badSteps(), 1U);
    // Step 3: bad #2 (still <= patience=2)
    EXPECT_DOUBLE_EQ(sched.step(0.992), 0.1);
    EXPECT_EQ(sched.badSteps(), 2U);
    // Step 4: bad #3 (> patience=2) => decay to 0.05, enter cooldown=1
    EXPECT_NEAR(sched.step(0.995), 0.05, 1e-15);
    EXPECT_EQ(sched.badSteps(), 0U);
    EXPECT_EQ(sched.cooldownRemaining(), 1U);

    // Save metadata mid-cooldown and restore into a fresh scheduler.
    const auto savedMeta = sched.metadata();
    nnet::AdamOptimizer<Traits> opt2(0.9);
    nnet::ReduceLROnPlateau<Traits> sched2(opt2, 0.2, 5, 0.1, 1e-5, 0);
    sched2.loadMetadata(savedMeta);
    EXPECT_NEAR(opt2.learningRate(), 0.05, 1e-15);
    EXPECT_EQ(sched2.cooldownRemaining(), 1U);

    // Step 5: cooldown absorbs one bad step without incrementing badSteps.
    EXPECT_NEAR(sched.step(1.0), 0.05, 1e-15);
    EXPECT_NEAR(sched2.step(1.0), 0.05, 1e-15);
    EXPECT_EQ(sched.badSteps(), 0U);
    EXPECT_EQ(sched2.badSteps(), 0U);

    // Steps 6, 7, 8: 3 bad steps => decay clamped at minLr = 0.03 (0.05 * 0.5 = 0.025 < 0.03).
    EXPECT_NEAR(sched.step(1.0), 0.05, 1e-15);
    EXPECT_NEAR(sched.step(1.0), 0.05, 1e-15);
    EXPECT_NEAR(sched.step(1.0), 0.03, 1e-15);

    EXPECT_NEAR(sched2.step(1.0), 0.05, 1e-15);
    EXPECT_NEAR(sched2.step(1.0), 0.05, 1e-15);
    EXPECT_NEAR(sched2.step(1.0), 0.03, 1e-15);

    // Invalid inputs rejected.
    EXPECT_THROW((void)sched.step(std::numeric_limits<double>::quiet_NaN()), std::invalid_argument);
    EXPECT_THROW((nnet::ReduceLROnPlateau<Traits>(opt, 1.0)), std::invalid_argument);
    EXPECT_THROW((nnet::ReduceLROnPlateau<Traits>(opt, 0.0)), std::invalid_argument);
    EXPECT_THROW((nnet::ReduceLROnPlateau<Traits>(opt, 0.5, 2, -0.1)), std::invalid_argument);
}

TEST(GradClipping, ClipGradNormScalesWhenExceededPreservesDirectionAndAvoidsOverflow) {
    auto net = makeTwoLayerNet();
    net.zeroGrad();

    // Assign known gradients across weights, bias, and PReLU alpha.
    auto& fc0 = dynamic_cast<nnet::FullyConnectedLayer<Traits>&>(net.layer(0));
    auto& fc2 = dynamic_cast<nnet::FullyConnectedLayer<Traits>&>(net.layer(2));
    fc0.weightGrad().setConstant(3.0); // 6 entries -> sumSq = 54
    fc0.biasGrad().setConstant(4.0);   // 3 entries -> sumSq = 48
    fc2.weightGrad().setConstant(0.0);
    fc2.biasGrad()(0) = 2.0; // 1 entry   -> sumSq = 4
    // Total squared norm = 54 + 48 + 4 = 106 -> norm = sqrt(106)
    const double expectedNorm = std::sqrt(106.0);
    EXPECT_NEAR(nnet::computeGradNorm(net), expectedNorm, 1e-12);

    // Threshold above current norm leaves every gradient untouched.
    const MatrixXd origW0 = fc0.weightGrad();
    const Traits::VectorXType origB0 = fc0.biasGrad();
    const double preNormNoClip = nnet::clipGradNorm(net, expectedNorm + 1.0);
    EXPECT_NEAR(preNormNoClip, expectedNorm, 1e-12);
    EXPECT_EQ(fc0.weightGrad(), origW0);
    EXPECT_EQ(fc0.biasGrad(), origB0);

    // Threshold below current norm rescales total L2 norm to exact maxNorm and preserves direction.
    constexpr double maxNorm = 2.5;
    const double preNormClipped = nnet::clipGradNorm(net, maxNorm);
    EXPECT_NEAR(preNormClipped, expectedNorm, 1e-12);
    EXPECT_NEAR(nnet::computeGradNorm(net), maxNorm, 1e-12);
    const double scale = maxNorm / expectedNorm;
    EXPECT_LT((fc0.weightGrad() - origW0 * scale).cwiseAbs().maxCoeff(), 1e-12);
    EXPECT_LT((fc0.biasGrad() - origB0 * scale).cwiseAbs().maxCoeff(), 1e-12);
    EXPECT_NEAR(fc2.biasGrad()(0), 2.0 * scale, 1e-12);

    // Huge gradients (1e200) must not overflow intermediate squaredNorm().
    net.zeroGrad();
    fc0.weightGrad()(0, 0) = 3e200;
    fc0.biasGrad()(0) = 4e200;
    const double hugeNorm = nnet::clipGradNorm(net, 5.0);
    EXPECT_TRUE(std::isfinite(hugeNorm));
    EXPECT_NEAR(hugeNorm, 5e200, 1e188);
    EXPECT_NEAR(nnet::computeGradNorm(net), 5.0, 1e-12);
    EXPECT_NEAR(fc0.weightGrad()(0, 0), 3.0, 1e-12);
    EXPECT_NEAR(fc0.biasGrad()(0), 4.0, 1e-12);

    // Zero gradients return 0 cleanly.
    net.zeroGrad();
    EXPECT_DOUBLE_EQ(nnet::clipGradNorm(net, 1.0), 0.0);

    EXPECT_THROW((void)nnet::clipGradNorm(net, 0.0), std::invalid_argument);
    EXPECT_THROW((void)nnet::clipGradNorm(net, -1.0), std::invalid_argument);
    EXPECT_THROW((void)nnet::clipGradNorm(net, std::numeric_limits<double>::quiet_NaN()), std::invalid_argument);
}

TEST(GradClipping, ClipGradValueAndTrainerPostBackwardHook) {
    auto net = makeTwoLayerNet();
    net.zeroGrad();
    auto& fc0 = dynamic_cast<nnet::FullyConnectedLayer<Traits>&>(net.layer(0));
    fc0.weightGrad() << -10.0, -0.5, //
        0.0, 0.25,                   //
        2.5, 100.0;
    fc0.biasGrad() << -5.0, 0.5, 5.0;

    nnet::clipGradValue(net, 1.5);
    EXPECT_DOUBLE_EQ(fc0.weightGrad()(0, 0), -1.5);
    EXPECT_DOUBLE_EQ(fc0.weightGrad()(0, 1), -0.5);
    EXPECT_DOUBLE_EQ(fc0.weightGrad()(2, 1), 1.5);
    EXPECT_DOUBLE_EQ(fc0.biasGrad()(0), -1.5);
    EXPECT_DOUBLE_EQ(fc0.biasGrad()(1), 0.5);
    EXPECT_DOUBLE_EQ(fc0.biasGrad()(2), 1.5);
    EXPECT_THROW(nnet::clipGradValue(net, 0.0), std::invalid_argument);
    EXPECT_THROW(nnet::clipGradValue(net, -2.0), std::invalid_argument);

    // Verify NetworkTrainer::setPostBackwardHook clips before optimizer step AND reverts Nesterov on exception.
    auto trainNet = makeTwoLayerNet();
    nnet::NesterovMomentumOptimizer<Traits> nag(0.01, 0.9);
    nnet::NetworkTrainer<Traits, nnet::MSELoss> trainer(trainNet, nag);

    double observedPreClipNorm = 0.0;
    double observedPostClipNorm = 0.0;
    trainer.setPostBackwardHook([&](nnet::NeuralNetwork<Traits>& n) {
        observedPreClipNorm = nnet::clipGradNorm(n, 0.1);
        observedPostClipNorm = nnet::computeGradNorm(n);
    });

    MatrixXd x(2, 2);
    x << 10.0, -10.0, //
        10.0, -10.0;
    MatrixXd y(1, 2);
    y << 50.0, -50.0;
    (void)trainer.trainBatch(x, y);
    EXPECT_GT(observedPreClipNorm, 0.1);
    EXPECT_NEAR(observedPostClipNorm, 0.1, 1e-12);

    // If hook throws, Nesterov StepScope must still revert interim lookahead weights.
    const MatrixXd predBeforeThrow = trainNet.predict(x);
    trainer.setPostBackwardHook([](nnet::NeuralNetwork<Traits>&) { throw std::runtime_error("hook failure"); });
    EXPECT_THROW((void)trainer.trainBatch(x, y), std::runtime_error);
    EXPECT_EQ(trainNet.predict(x), predBeforeThrow);
}

} // namespace
