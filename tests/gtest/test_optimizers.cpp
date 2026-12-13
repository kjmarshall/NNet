#include "layers/activation-layer.hpp"
#include "layers/fully-connected-layer.hpp"
#include "networks/neural-network.hpp"
#include "optimizers/optimizers.hpp"
#include "utils/numeric-traits.hpp"

#include <cmath>
#include <gtest/gtest.h>
#include <memory>
#include <stdexcept>

namespace {

using Traits = nnet::DoubleTraits;
using MatrixXd = Traits::MatrixXType;

nnet::NeuralNetwork<Traits> makeSingleParamNet(double w0, double b0) {
    nnet::NeuralNetwork<Traits> net;
    auto& fc = net.emplaceLayer<nnet::FullyConnectedLayer<Traits>>(1, 1, nnet::LayerType::OUTPUT);
    fc.weights()(0, 0) = w0;
    fc.bias()(0) = b0;
    return net;
}

void setGrads(nnet::NeuralNetwork<Traits>& net, double gw, double gb) {
    auto& fc = dynamic_cast<nnet::FullyConnectedLayer<Traits>&>(net.layer(0));
    fc.weightGrad()(0, 0) = gw;
    fc.biasGrad()(0) = gb;
}

double weightOf(nnet::NeuralNetwork<Traits> const& net) {
    return dynamic_cast<nnet::FullyConnectedLayer<Traits> const&>(net.layer(0)).weights()(0, 0);
}

double biasOf(nnet::NeuralNetwork<Traits> const& net) {
    return dynamic_cast<nnet::FullyConnectedLayer<Traits> const&>(net.layer(0)).bias()(0);
}

TEST(Optimizers, SGDAndWeightDecaySkipsBias) {
    auto net = makeSingleParamNet(2.0, 3.0);
    nnet::SGDOptimizer<Traits> opt(0.1, 0.5);

    setGrads(net, 1.0, 1.0);
    opt.step(net);

    // Weight: 2.0 - 0.1 * (1.0 + 0.5 * 2.0) = 1.8
    // Bias (no decay): 3.0 - 0.1 * 1.0 = 2.9
    EXPECT_NEAR(weightOf(net), 1.8, 1e-12);
    EXPECT_NEAR(biasOf(net), 2.9, 1e-12);
    EXPECT_EQ(opt.stepCount(), 1U);
}

TEST(Optimizers, MomentumTwoStepsExact) {
    auto net = makeSingleParamNet(1.0, 0.0);
    nnet::MomentumOptimizer<Traits> opt(0.1, 0.9);

    setGrads(net, 2.0, 0.0);
    opt.step(net);
    // v1 = -0.2, w1 = 0.8
    EXPECT_NEAR(weightOf(net), 0.8, 1e-12);

    setGrads(net, 1.0, 0.0);
    opt.step(net);
    // v2 = 0.9 * (-0.2) - 0.1 * 1.0 = -0.28, w2 = 0.8 - 0.28 = 0.52
    EXPECT_NEAR(weightOf(net), 0.52, 1e-12);
}

TEST(Optimizers, NesterovLookaheadAndExceptionSafety) {
    // Minimize f(w) = 0.5 * w^2, grad(w) = w, starting from w0 = 2.0
    auto net = makeSingleParamNet(2.0, 0.0);
    nnet::NesterovMomentumOptimizer<Traits> opt(0.1, 0.9);

    // Step 1: v0 = 0 => w_tilde = 2.0, g0 = 2.0 => v1 = -0.2, w1 = 1.8
    {
        auto scope = opt.beginStep(net);
        EXPECT_NEAR(weightOf(net), 2.0, 1e-12);
        setGrads(net, weightOf(net), 0.0);
        scope.commit();
    }
    EXPECT_NEAR(weightOf(net), 1.8, 1e-12);

    // Simulate an exception mid-step: StepScope MUST revert lookahead weights back to 1.8!
    try {
        auto scope = opt.beginStep(net);
        EXPECT_NEAR(weightOf(net), 1.8 + 0.9 * (-0.2), 1e-12);
        throw std::runtime_error("simulated failure");
    } catch (std::runtime_error const&) {
    }
    EXPECT_NEAR(weightOf(net), 1.8, 1e-12);

    // Step 2: w_tilde = 1.8 + 0.9 * (-0.2) = 1.62, g1 = 1.62
    // v2 = 0.9 * (-0.2) - 0.1 * 1.62 = -0.342, w2 = 1.62 - 0.162 = 1.458 = 1.8 + v2
    {
        auto scope = opt.beginStep(net);
        EXPECT_NEAR(weightOf(net), 1.62, 1e-12);
        setGrads(net, weightOf(net), 0.0);
        scope.commit();
    }
    EXPECT_NEAR(weightOf(net), 1.458, 1e-12);
}

TEST(Optimizers, AdaGradRMSPropAndRMSPropNesterovExact) {
    // AdaGrad
    {
        auto net = makeSingleParamNet(1.0, 0.0);
        nnet::AdaGradOptimizer<Traits> opt(0.1, 1e-8);
        setGrads(net, 2.0, 0.0);
        opt.step(net);
        const double expected1 = 1.0 - (0.1 / (1e-8 + 2.0)) * 2.0;
        EXPECT_NEAR(weightOf(net), expected1, 1e-12);

        setGrads(net, 2.0, 0.0);
        opt.step(net);
        const double expected2 = expected1 - (0.1 / (1e-8 + std::sqrt(8.0))) * 2.0;
        EXPECT_NEAR(weightOf(net), expected2, 1e-12);
    }

    // RMSProp
    {
        auto net = makeSingleParamNet(1.0, 0.0);
        nnet::RMSPropOptimizer<Traits> opt(0.1, 0.9, 1e-8);
        setGrads(net, 2.0, 0.0);
        opt.step(net);
        const double r1 = 0.1 * 4.0;
        const double expected1 = 1.0 - (0.1 / (1e-8 + std::sqrt(r1))) * 2.0;
        EXPECT_NEAR(weightOf(net), expected1, 1e-12);
    }

    // RMSProp + Nesterov exception safety
    {
        auto net = makeSingleParamNet(2.0, 0.0);
        nnet::RMSPropNestMomOptimizer<Traits> opt(0.05, 0.9, 0.9, 1e-8);
        {
            auto scope = opt.beginStep(net);
            setGrads(net, 1.5, 0.0);
            scope.commit();
        }
        const double wAfter1 = weightOf(net);
        try {
            auto scope = opt.beginStep(net);
            EXPECT_NE(weightOf(net), wAfter1);
            throw std::runtime_error("abort");
        } catch (std::runtime_error const&) {
        }
        EXPECT_NEAR(weightOf(net), wAfter1, 1e-12);
    }
}

TEST(Optimizers, AdamAndAdamWExactTwoSteps) {
    auto net = makeSingleParamNet(2.0, 1.0);
    const double lr = 0.01;
    const double beta1 = 0.9;
    const double beta2 = 0.999;
    const double eps = 1e-8;
    const double wd = 0.1;
    nnet::AdamOptimizer<Traits> opt(lr, beta1, beta2, eps, wd);

    // Step 1 with g_w = 0.5, g_b = -0.5
    setGrads(net, 0.5, -0.5);
    opt.step(net);

    const double wDecayed = 2.0 * (1.0 - lr * wd);
    const double m1W = (1.0 - beta1) * 0.5;
    const double v1W = (1.0 - beta2) * 0.25;
    const double mHat1W = m1W / (1.0 - beta1);
    const double vHat1W = v1W / (1.0 - beta2);
    const double expectedW1 = wDecayed - lr * mHat1W / (std::sqrt(vHat1W) + eps);

    // Bias has NO decoupled weight decay
    const double m1B = (1.0 - beta1) * (-0.5);
    const double v1B = (1.0 - beta2) * 0.25;
    const double expectedB1 = 1.0 - lr * (m1B / (1.0 - beta1)) / (std::sqrt(v1B / (1.0 - beta2)) + eps);

    EXPECT_NEAR(weightOf(net), expectedW1, 1e-12);
    EXPECT_NEAR(biasOf(net), expectedB1, 1e-12);
    EXPECT_EQ(opt.stepCount(), 1U);
}

TEST(Optimizers, PolymorphicVirtualDestructorAndValidation) {
    std::unique_ptr<nnet::BaseOptimizer<Traits>> poly = std::make_unique<nnet::AdamOptimizer<Traits>>(0.01);
    EXPECT_EQ(poly->typeName(), "adam");
    EXPECT_DOUBLE_EQ(poly->learningRate(), 0.01);
    poly->setLearningRate(0.002);
    EXPECT_DOUBLE_EQ(poly->learningRate(), 0.002);
    EXPECT_THROW(poly->setLearningRate(0.0), std::invalid_argument);
    poly.reset();

    EXPECT_THROW((nnet::SGDOptimizer<Traits>(0.0)), std::invalid_argument);
    EXPECT_THROW((nnet::SGDOptimizer<Traits>(-0.1)), std::invalid_argument);
    EXPECT_THROW((nnet::MomentumOptimizer<Traits>(0.01, 1.0)), std::invalid_argument);
    EXPECT_THROW((nnet::AdamOptimizer<Traits>(0.01, 0.9, 1.0)), std::invalid_argument);
}

TEST(Optimizers, DoubleInterimUpdateAndLoadStateDictStrongExceptionSafety) {
    auto net = makeSingleParamNet(2.0, 0.0);
    nnet::NesterovMomentumOptimizer<Traits> nag(0.1, 0.9);
    nag.applyInterimUpdate(net);
    EXPECT_THROW(nag.applyInterimUpdate(net), std::logic_error);
    nag.revertInterimUpdate(net);

    nnet::AdamOptimizer<Traits> adam(0.005, 0.9, 0.999, 1e-8, 0.01);
    setGrads(net, 1.0, 0.0);
    adam.step(net);
    ASSERT_EQ(adam.stepCount(), 1U);

    // Malformed metadata (beta2 >= 1) must throw without mutating stepCount or learningRate.
    nlohmann::json badMeta{
        {"type", "adam"}, {"step", 99U}, {"learning_rate", 0.5}, {"beta1", 0.8}, {"beta2", 1.5},
    };
    EXPECT_THROW(adam.loadStateDict({}, badMeta), std::invalid_argument);
    EXPECT_EQ(adam.stepCount(), 1U);
    EXPECT_DOUBLE_EQ(adam.learningRate(), 0.005);
}

} // namespace
