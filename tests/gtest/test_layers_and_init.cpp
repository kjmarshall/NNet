#include "initializers/weight-initializer.hpp"
#include "layers/activation-layer.hpp"
#include "layers/fully-connected-layer.hpp"
#include "loss/loss-function.hpp"
#include "networks/neural-network.hpp"
#include "utils/numeric-traits.hpp"

#include <cmath>
#include <gtest/gtest.h>
#include <memory>
#include <stdexcept>

namespace {

using Traits = nnet::DoubleTraits;
using MatrixXd = Traits::MatrixXType;

TEST(Layers, FullyConnectedFiniteDiffWeightsBiasAndInput) {
    nnet::FullyConnectedLayer<Traits> fc(4, 3, nnet::LayerType::HIDDEN);
    nnet::GlorotInitializer<Traits> init(1234ULL);
    init.initWeightMat(fc.weights(), 4, 3);
    fc.bias() << 0.25, -0.5, 0.75;

    MatrixXd input(4, 5);
    input << 0.5, -1.2, 0.3, 1.4, -0.7, //
        -0.8, 0.6, 1.1, -0.4, 0.9,      //
        1.3, -0.2, -1.5, 0.8, 0.1,      //
        -0.4, 0.9, 0.2, -1.1, 0.6;

    MatrixXd upstream(3, 5);
    upstream << 0.4, -0.7, 1.2, -0.3, 0.8, //
        -0.9, 0.5, -0.6, 1.1, -0.2,        //
        0.7, 0.3, -1.0, 0.6, 0.9;

    const MatrixXd output = fc.forward(input);
    EXPECT_EQ(output, fc.predict(input));
    const MatrixXd analyticInputGrad = fc.backward(upstream);
    const MatrixXd analyticWeightGrad = fc.weightGrad();
    const Traits::VectorXType analyticBiasGrad = fc.biasGrad();

    constexpr double eps = 1e-6;

    // Input gradient
    for (Eigen::Index r = 0; r < input.rows(); ++r) {
        for (Eigen::Index c = 0; c < input.cols(); ++c) {
            MatrixXd xPlus = input;
            MatrixXd xMinus = input;
            xPlus(r, c) += eps;
            xMinus(r, c) -= eps;
            const double num =
                ((fc.predict(xPlus) - fc.predict(xMinus)).array() * upstream.array()).sum() / (2.0 * eps);
            EXPECT_NEAR(analyticInputGrad(r, c), num, 1e-7);
        }
    }

    // Weight gradient
    for (Eigen::Index r = 0; r < fc.weights().rows(); ++r) {
        for (Eigen::Index c = 0; c < fc.weights().cols(); ++c) {
            const double orig = fc.weights()(r, c);
            fc.weights()(r, c) = orig + eps;
            const double lPlus = (fc.predict(input).array() * upstream.array()).sum();
            fc.weights()(r, c) = orig - eps;
            const double lMinus = (fc.predict(input).array() * upstream.array()).sum();
            fc.weights()(r, c) = orig;
            EXPECT_NEAR(analyticWeightGrad(r, c), (lPlus - lMinus) / (2.0 * eps), 1e-7);
        }
    }

    // Bias gradient
    for (Eigen::Index r = 0; r < fc.bias().rows(); ++r) {
        const double orig = fc.bias()(r);
        fc.bias()(r) = orig + eps;
        const double lPlus = (fc.predict(input).array() * upstream.array()).sum();
        fc.bias()(r) = orig - eps;
        const double lMinus = (fc.predict(input).array() * upstream.array()).sum();
        fc.bias()(r) = orig;
        EXPECT_NEAR(analyticBiasGrad(r), (lPlus - lMinus) / (2.0 * eps), 1e-7);
    }
}

TEST(Layers, DeepNetworkEndToEndFiniteDiffAllParameters) {
    nnet::NeuralNetwork<Traits> net;
    net.emplaceLayer<nnet::FullyConnectedLayer<Traits>>(4, 6, nnet::LayerType::INPUT);
    net.emplaceLayer<nnet::ActivationLayer<Traits, nnet::TanHActivation>>(6);
    net.emplaceLayer<nnet::FullyConnectedLayer<Traits>>(6, 5, nnet::LayerType::HIDDEN);
    net.emplaceLayer<nnet::ActivationLayer<Traits, nnet::PReLUActivation>>(5, nnet::PReLUActivation<Traits>(0.25));
    net.emplaceLayer<nnet::FullyConnectedLayer<Traits>>(5, 3, nnet::LayerType::OUTPUT);
    net.emplaceLayer<nnet::ActivationLayer<Traits, nnet::LogSoftMaxActivation>>(3);

    nnet::GlorotInitializer<Traits> init(99ULL);
    net.initialize(init);

    // Give biases small non-zero values so gradients through every path are exercised.
    for (auto& param : net.namedParameters()) {
        if (param.kind == nnet::ParamKind::BIAS) {
            param.value.setConstant(0.1);
        }
    }

    MatrixXd x(4, 3);
    x << 0.4, -0.7, 1.1, //
        -0.5, 0.8, -0.3, //
        0.9, -0.2, 0.6,  //
        -1.2, 0.5, -0.9;
    MatrixXd target(3, 3);
    target << 1.0, 0.0, 0.0, //
        0.0, 1.0, 0.0,       //
        0.0, 0.0, 1.0;

    nnet::LogCrossEntropyLoss<Traits> lossFn;
    net.zeroGrad();
    const MatrixXd out = net.forward(x);
    const MatrixXd gradOut = lossFn.gradLoss(out, target);
    const MatrixXd analyticInputGrad = net.backward(gradOut);

    constexpr double eps = 1e-6;
    for (auto& param : net.namedParameters()) {
        for (Eigen::Index r = 0; r < param.value.rows(); ++r) {
            for (Eigen::Index c = 0; c < param.value.cols(); ++c) {
                const double orig = param.value(r, c);
                param.value(r, c) = orig + eps;
                const double lPlus = lossFn.loss(net.predict(x), target);
                param.value(r, c) = orig - eps;
                const double lMinus = lossFn.loss(net.predict(x), target);
                param.value(r, c) = orig;
                EXPECT_NEAR(param.grad(r, c), (lPlus - lMinus) / (2.0 * eps), 1e-6)
                    << "Mismatch in parameter " << param.name << " at (" << r << ", " << c << ")";
            }
        }
    }

    for (Eigen::Index r = 0; r < x.rows(); ++r) {
        for (Eigen::Index c = 0; c < x.cols(); ++c) {
            MatrixXd xPlus = x;
            MatrixXd xMinus = x;
            xPlus(r, c) += eps;
            xMinus(r, c) -= eps;
            const double num =
                (lossFn.loss(net.predict(xPlus), target) - lossFn.loss(net.predict(xMinus), target)) / (2.0 * eps);
            EXPECT_NEAR(analyticInputGrad(r, c), num, 1e-6);
        }
    }
}

TEST(Initializers, GlorotAndHeVarianceMatchTheory) {
    constexpr std::size_t fanIn = 300;
    constexpr std::size_t fanOut = 200;

    // Glorot normal: Var(W) = 2 / (fanIn + fanOut) = 0.004
    {
        nnet::GlorotInitializer<Traits> init(42ULL);
        MatrixXd weights(fanOut, fanIn);
        init.initWeightMat(weights, fanIn, fanOut);
        const double mean = weights.mean();
        const double variance = (weights.array() - mean).square().mean();
        const double expectedVar = 2.0 / static_cast<double>(fanIn + fanOut);

        EXPECT_NEAR(mean, 0.0, 0.01);
        EXPECT_NEAR(variance, expectedVar, expectedVar * 0.05);
    }

    // He normal: Var(W) = 2 / fanIn = 2 / 300
    {
        nnet::HeInitializer<Traits> init(42ULL);
        MatrixXd weights(fanOut, fanIn);
        init.initWeightMat(weights, fanIn, fanOut);
        const double mean = weights.mean();
        const double variance = (weights.array() - mean).square().mean();
        const double expectedVar = 2.0 / static_cast<double>(fanIn);

        EXPECT_NEAR(mean, 0.0, 0.01);
        EXPECT_NEAR(variance, expectedVar, expectedVar * 0.05);
    }
}

TEST(Initializers, DeterministicSeedingAndRandomIntBounds) {
    nnet::GlorotInitializer<Traits> initA(777ULL);
    nnet::GlorotInitializer<Traits> initB(777ULL);
    MatrixXd wA(10, 12);
    MatrixXd wB(10, 12);
    initA.initWeightMat(wA, 12, 10);
    initB.initWeightMat(wB, 12, 10);
    EXPECT_EQ(wA, wB);

    nnet::GlorotInitializer<nnet::FloatTraits> floatInit(123ULL);
    for (int i = 0; i < 1000; ++i) {
        const int v = floatInit.randomInt(-3, 5);
        EXPECT_GE(v, -3);
        EXPECT_LT(v, 5);
    }
    EXPECT_THROW((void)floatInit.randomInt(5, 5), std::invalid_argument);
}

TEST(Initializers, SirenInitializerBoundsAutoModeAndDeterminism) {
    constexpr std::size_t fanInFirst = 4;
    constexpr std::size_t fanInHidden = 64;
    constexpr double omega0 = 30.0;
    const double expectedFirstBound = 1.0 / static_cast<double>(fanInFirst);
    const double expectedHiddenBound = std::sqrt(6.0 / static_cast<double>(fanInHidden)) / omega0;

    nnet::SirenInitializer<Traits> autoInit(42ULL, omega0);
    MatrixXd wFirst(200, fanInFirst);
    MatrixXd wHidden(200, fanInHidden);
    autoInit.initWeightMat(wFirst, fanInFirst, 200);
    autoInit.initWeightMat(wHidden, fanInHidden, 200);

    EXPECT_LE(wFirst.cwiseAbs().maxCoeff(), expectedFirstBound);
    EXPECT_GT(wFirst.cwiseAbs().maxCoeff(), 0.8 * expectedFirstBound);
    EXPECT_LE(wHidden.cwiseAbs().maxCoeff(), expectedHiddenBound);
    EXPECT_GT(wHidden.cwiseAbs().maxCoeff(), 0.8 * expectedHiddenBound);

    // Uniform(-b, b) variance is b^2 / 3.
    const double hiddenVar = (wHidden.array() - wHidden.mean()).square().mean();
    const double expectedHiddenVar = (expectedHiddenBound * expectedHiddenBound) / 3.0;
    EXPECT_NEAR(hiddenVar, expectedHiddenVar, expectedHiddenVar * 0.08);

    // Explicit FIRST_LAYER / HIDDEN_LAYER modes and reset().
    nnet::SirenInitializer<Traits> firstOnly(99ULL, omega0, nnet::SirenLayerMode::FIRST_LAYER);
    MatrixXd w1(50, fanInHidden);
    MatrixXd w2(50, fanInHidden);
    firstOnly.initWeightMat(w1, fanInHidden, 50);
    firstOnly.initWeightMat(w2, fanInHidden, 50);
    EXPECT_LE(w1.cwiseAbs().maxCoeff(), 1.0 / static_cast<double>(fanInHidden));
    EXPECT_LE(w2.cwiseAbs().maxCoeff(), 1.0 / static_cast<double>(fanInHidden));

    nnet::SirenInitializer<Traits> hiddenOnly(99ULL, omega0, nnet::SirenLayerMode::HIDDEN_LAYER);
    MatrixXd wh(50, fanInHidden);
    hiddenOnly.initWeightMat(wh, fanInHidden, 50);
    EXPECT_LE(wh.cwiseAbs().maxCoeff(), expectedHiddenBound);

    autoInit.reset();
    MatrixXd wFirstAgain(100, fanInFirst);
    autoInit.initWeightMat(wFirstAgain, fanInFirst, 100);
    EXPECT_GT(wFirstAgain.cwiseAbs().maxCoeff(), expectedHiddenBound);
    EXPECT_LE(wFirstAgain.cwiseAbs().maxCoeff(), expectedFirstBound);

    EXPECT_THROW((nnet::SirenInitializer<Traits>(0.0)), std::invalid_argument);
    EXPECT_THROW((nnet::SirenInitializer<Traits>(30.0, nnet::SirenLayerMode::AUTO, 0.0)), std::invalid_argument);
    EXPECT_THROW(autoInit.initWeightMat(wFirst, 0, 10), std::invalid_argument);
}

TEST(NeuralNetwork, RejectsNullAndMismatchedLayers) {
    nnet::NeuralNetwork<Traits> net;
    EXPECT_THROW(net.addLayer(nullptr), std::invalid_argument);
    EXPECT_THROW((void)net.predict(MatrixXd::Ones(2, 1)), std::logic_error);

    net.emplaceLayer<nnet::FullyConnectedLayer<Traits>>(4, 8, nnet::LayerType::INPUT);
    EXPECT_THROW(net.emplaceLayer<nnet::FullyConnectedLayer<Traits>>(7, 3, nnet::LayerType::OUTPUT),
                 std::invalid_argument);
    EXPECT_EQ(net.numLayers(), 1U);
}

} // namespace
