#include "evaluation/early-stopping.hpp"
#include "evaluation/metrics.hpp"
#include "initializers/weight-initializer.hpp"
#include "layers/activation-layer.hpp"
#include "layers/dropout-layer.hpp"
#include "layers/fully-connected-layer.hpp"
#include "layers/normalization-layer.hpp"
#include "layers/residual-block.hpp"
#include "loss/loss-function.hpp"
#include "networks/network-trainer.hpp"
#include "networks/neural-network.hpp"
#include "optimizers/lr-scheduler.hpp"
#include "optimizers/optimizers.hpp"
#include "serialization/checkpoint.hpp"
#include "serialization/safetensors.hpp"
#include "utils/numeric-traits.hpp"

#include <cmath>
#include <filesystem>
#include <gtest/gtest.h>
#include <limits>
#include <memory>
#include <random>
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

void expectLayerFiniteDiffMatches(nnet::BaseLayer<Traits>& layer, MatrixXd const& input, MatrixXd const& upstream,
                                  double tol = 1e-6) {
    layer.zeroGrad();
    const MatrixXd output = layer.forward(input);
    ASSERT_EQ(output.rows(), upstream.rows());
    ASSERT_EQ(output.cols(), upstream.cols());
    const MatrixXd analyticInputGrad = layer.backward(upstream);

    constexpr double eps = 1e-6;

    // Input gradient check via central finite differences of forward().
    for (Eigen::Index r = 0; r < input.rows(); ++r) {
        for (Eigen::Index c = 0; c < input.cols(); ++c) {
            MatrixXd xPlus = input;
            MatrixXd xMinus = input;
            xPlus(r, c) += eps;
            xMinus(r, c) -= eps;
            const double lPlus = (layer.forward(xPlus).array() * upstream.array()).sum();
            const double lMinus = (layer.forward(xMinus).array() * upstream.array()).sum();
            const double numeric = (lPlus - lMinus) / (2.0 * eps);
            EXPECT_NEAR(analyticInputGrad(r, c), numeric, tol) << "Input grad mismatch at (" << r << ", " << c << ")";
        }
    }

    // Parameter gradient checks across every exposed ParameterView.
    for (auto& param : layer.parameters()) {
        for (Eigen::Index r = 0; r < param.value.rows(); ++r) {
            for (Eigen::Index c = 0; c < param.value.cols(); ++c) {
                const double orig = param.value(r, c);
                param.value(r, c) = orig + eps;
                const double lPlus = (layer.forward(input).array() * upstream.array()).sum();
                param.value(r, c) = orig - eps;
                const double lMinus = (layer.forward(input).array() * upstream.array()).sum();
                param.value(r, c) = orig;
                const double numeric = (lPlus - lMinus) / (2.0 * eps);
                EXPECT_NEAR(param.grad(r, c), numeric, tol)
                    << "Param grad mismatch for " << param.name << " at (" << r << ", " << c << ")";
            }
        }
    }
}

TEST(Normalization, LayerNormFiniteDiffOnlineBatchOneAndWeightDecayExclusion) {
    nnet::LayerNormLayer<Traits> ln(5, 1e-5);
    ln.gamma() << 1.2, 0.7, -0.5, 1.8, 0.9;
    ln.beta() << -0.3, 0.4, 0.1, -0.8, 0.25;

    MatrixXd x(5, 4);
    x << 1.2, -0.5, 2.1, -1.7, //
        -0.8, 1.4, 0.3, 0.9,   //
        2.5, -1.1, -0.6, 1.3,  //
        0.1, 0.7, 1.9, -2.2,   //
        -1.5, 2.3, -0.4, 0.6;
    MatrixXd d(5, 4);
    d << 0.4, -0.9, 1.1, 0.2, //
        -0.7, 0.5, -0.3, 1.4, //
        1.2, -0.6, 0.8, -1.1, //
        -0.5, 1.3, -0.8, 0.7, //
        0.9, -0.2, 0.6, -0.4;

    EXPECT_EQ(ln.predict(x), ln.forward(x));
    expectLayerFiniteDiffMatches(ln, x, d, 1e-6);

    // Online learning (batchSize == 1) works cleanly and passes finite-difference checks.
    const MatrixXd xOne = x.col(0);
    const MatrixXd dOne = d.col(0);
    EXPECT_EQ(ln.predict(xOne), ln.forward(xOne));
    expectLayerFiniteDiffMatches(ln, xOne, dOne, 1e-6);

    // Weight decay and weight initialization must not decay or overwrite gamma / beta.
    nnet::NeuralNetwork<Traits> net;
    auto& lnRef = net.emplaceLayer<nnet::LayerNormLayer<Traits>>(3);
    lnRef.gamma() << 2.0, 3.0, 4.0;
    lnRef.beta() << -1.0, 0.5, 1.5;

    nnet::HeInitializer<Traits> heInit(42ULL);
    net.initialize(heInit);
    EXPECT_DOUBLE_EQ(lnRef.gamma()(0), 2.0);
    EXPECT_DOUBLE_EQ(lnRef.beta()(0), -1.0);

    // With zero gradients and non-zero weight decay, AdamW and SGD must leave gamma/beta untouched.
    net.zeroGrad();
    nnet::AdamOptimizer<Traits> adamW(0.1, 0.9, 0.999, 1e-8, 0.5);
    adamW.step(net);
    EXPECT_DOUBLE_EQ(lnRef.gamma()(0), 2.0);
    EXPECT_DOUBLE_EQ(lnRef.beta()(0), -1.0);

    nnet::SGDOptimizer<Traits> sgd(0.1, 0.5);
    sgd.step(net);
    EXPECT_DOUBLE_EQ(lnRef.gamma()(0), 2.0);
    EXPECT_DOUBLE_EQ(lnRef.beta()(0), -1.0);

    EXPECT_THROW((nnet::LayerNormLayer<Traits>(0)), std::invalid_argument);
    EXPECT_THROW((nnet::LayerNormLayer<Traits>(4, 0.0)), std::invalid_argument);
    EXPECT_THROW((nnet::LayerNormLayer<Traits>(4, -1e-5)), std::invalid_argument);
    nnet::LayerNormLayer<Traits> fresh(3);
    EXPECT_THROW((void)fresh.backward(MatrixXd::Ones(3, 2)), std::logic_error);
}

TEST(Normalization, BatchNorm1dFiniteDiffRunningStatsAndPredictMode) {
    nnet::BatchNorm1dLayer<Traits> bn(4, 1e-5, 0.2);
    bn.gamma() << 1.3, 0.6, -0.9, 1.5;
    bn.beta() << 0.2, -0.4, 0.7, -0.1;

    MatrixXd x(4, 5);
    x << 1.0, 2.0, -1.0, 0.5, 3.5, //
        -2.0, 0.0, 1.5, -0.5, 2.0, //
        0.3, -0.7, 1.2, 2.4, -1.2, //
        4.0, 3.0, 2.0, 5.0, 1.0;
    MatrixXd d(4, 5);
    d << 0.5, -1.2, 0.8, 0.3, -0.4, //
        -0.6, 0.9, -0.2, 1.1, 0.7,  //
        1.3, -0.5, 0.4, -0.9, 0.2,  //
        -0.8, 0.6, -1.0, 0.5, 1.2;

    expectLayerFiniteDiffMatches(bn, x, d, 1e-6);

    // Verify exact running_mean and Bessel-corrected running_var EMA update from clean stats.
    bn.resetRunningStats();
    EXPECT_TRUE(bn.runningMean().isZero());
    EXPECT_EQ(bn.runningVar(), VectorXd::Ones(4));

    const VectorXd batchMean = x.rowwise().mean();
    const MatrixXd centered = x.colwise() - batchMean;
    const VectorXd unbiasedVar = centered.array().square().rowwise().sum().matrix() / 4.0;
    (void)bn.forward(x);
    EXPECT_LT((bn.runningMean() - 0.2 * batchMean).cwiseAbs().maxCoeff(), 1e-14);
    EXPECT_LT((bn.runningVar() - (0.8 * VectorXd::Ones(4) + 0.2 * unbiasedVar)).cwiseAbs().maxCoeff(), 1e-14);

    // Stateless predict uses running stats, does NOT mutate buffers, and supports batchSize == 1.
    const VectorXd meanBeforePredict = bn.runningMean();
    const VectorXd varBeforePredict = bn.runningVar();
    const MatrixXd singleIn = x.col(0);
    const MatrixXd predOut = bn.predict(singleIn);
    const VectorXd expectedPred =
        ((singleIn.col(0) - meanBeforePredict).array() / (varBeforePredict.array() + 1e-5).sqrt() * bn.gamma().array() +
         bn.beta().array())
            .matrix();
    EXPECT_LT((predOut.col(0) - expectedPred).cwiseAbs().maxCoeff(), 1e-13);
    EXPECT_EQ(bn.runningMean(), meanBeforePredict);
    EXPECT_EQ(bn.runningVar(), varBeforePredict);

    // Training forward requires batchSize >= 2; buffers() exposes running_mean and running_var.
    EXPECT_THROW((void)bn.forward(singleIn), std::invalid_argument);
    const auto bufs = bn.constBuffers();
    ASSERT_EQ(bufs.size(), 2U);
    EXPECT_EQ(bufs[0].name, "running_mean");
    EXPECT_EQ(bufs[1].name, "running_var");

    EXPECT_THROW((nnet::BatchNorm1dLayer<Traits>(4, 0.0, 0.1)), std::invalid_argument);
    EXPECT_THROW((nnet::BatchNorm1dLayer<Traits>(4, 1e-5, 0.0)), std::invalid_argument);
    EXPECT_THROW((nnet::BatchNorm1dLayer<Traits>(4, 1e-5, 1.5)), std::invalid_argument);
}

TEST(Regularization, DropoutExpectedValueBackwardMaskAndDeterministicPredict) {
    constexpr double dropProb = 0.4;
    nnet::DropoutLayer<Traits> dropA(500, dropProb, 12345ULL);
    nnet::DropoutLayer<Traits> dropB(500, dropProb, 12345ULL);

    const MatrixXd input = MatrixXd::Constant(500, 200, 2.5);

    // Stateless predict is an exact deterministic identity.
    EXPECT_EQ(dropA.predict(input), input);

    // Training forward is unbiased (E[y] == x), deterministic under identical seed, and scales by 1/(1-p).
    const MatrixXd outA = dropA.forward(input);
    const MatrixXd outB = dropB.forward(input);
    EXPECT_EQ(outA, outB);

    const double empiricalMean = outA.mean();
    EXPECT_NEAR(empiricalMean, 2.5, 0.05);

    std::size_t zeroCount = 0;
    const double expectedScale = 1.0 / (1.0 - dropProb);
    for (Eigen::Index i = 0; i < outA.size(); ++i) {
        const double val = outA(i);
        if (val == 0.0) {
            ++zeroCount;
        } else {
            EXPECT_NEAR(val, 2.5 * expectedScale, 1e-12);
        }
    }
    const double empiricalDropRate = static_cast<double>(zeroCount) / static_cast<double>(outA.size());
    EXPECT_NEAR(empiricalDropRate, dropProb, 0.02);

    // Backward multiplies upstream gradient by the exact cached mask.
    MatrixXd upstream = MatrixXd::Constant(500, 200, -1.7);
    const MatrixXd gradIn = dropA.backward(upstream);
    EXPECT_EQ(gradIn, upstream.cwiseProduct(dropA.lastMask()));

    // dropProb == 0 is identity in both forward and backward.
    nnet::DropoutLayer<Traits> noDrop(4, 0.0, 1ULL);
    const MatrixXd smallIn = MatrixXd::Random(4, 3);
    EXPECT_EQ(noDrop.forward(smallIn), smallIn);
    EXPECT_EQ(noDrop.backward(smallIn), smallIn);

    EXPECT_THROW((nnet::DropoutLayer<Traits>(4, -0.1)), std::invalid_argument);
    EXPECT_THROW((nnet::DropoutLayer<Traits>(4, 1.0)), std::invalid_argument);
    EXPECT_THROW((nnet::DropoutLayer<Traits>(4, std::numeric_limits<double>::quiet_NaN())), std::invalid_argument);
    nnet::DropoutLayer<Traits> uncalled(4, 0.2, 1ULL);
    EXPECT_THROW((void)uncalled.backward(MatrixXd::Ones(4, 2)), std::logic_error);
}

TEST(ResidualBlock, IdentityAndProjectionShortcutFiniteDiffAndNestedBuffers) {
    // 1. Identity shortcut (4 -> 4) with LayerNorm + SiLU inside.
    {
        std::vector<std::unique_ptr<nnet::BaseLayer<Traits>>> inner;
        inner.push_back(std::make_unique<nnet::FullyConnectedLayer<Traits>>(4, 6));
        inner.push_back(std::make_unique<nnet::LayerNormLayer<Traits>>(6));
        inner.push_back(std::make_unique<nnet::ActivationLayer<Traits, nnet::SiLUActivation>>(6));
        inner.push_back(std::make_unique<nnet::FullyConnectedLayer<Traits>>(6, 4));

        nnet::ResidualBlock<Traits> block(std::move(inner));
        EXPECT_FALSE(block.hasShortcut());

        nnet::NeuralNetwork<Traits> dummy;
        nnet::GlorotInitializer<Traits> init(101ULL);
        for (auto& param : block.parameters()) {
            if (param.kind == nnet::ParamKind::WEIGHT) {
                MatrixXd w(param.value.rows(), param.value.cols());
                init.initWeightMat(w, param.fanIn, param.fanOut);
                param.value = w;
            } else if (param.kind == nnet::ParamKind::BIAS) {
                param.value.setConstant(0.1);
            }
        }

        MatrixXd x(4, 3);
        x << 0.4, -0.9, 1.2, //
            -0.6, 0.8, -0.2, //
            1.1, -0.5, 0.7,  //
            -0.3, 1.4, -1.0;
        MatrixXd d(4, 3);
        d << 0.7, -0.4, 1.1, //
            -0.9, 0.5, -0.6, //
            0.3, 1.2, -0.8,  //
            1.0, -0.7, 0.4;

        expectLayerFiniteDiffMatches(block, x, d, 1e-6);
    }

    // 2. Auto projection shortcut (3 -> 5) with BatchNorm1d inside.
    {
        std::vector<std::unique_ptr<nnet::BaseLayer<Traits>>> inner;
        inner.push_back(std::make_unique<nnet::FullyConnectedLayer<Traits>>(3, 6));
        inner.push_back(std::make_unique<nnet::BatchNorm1dLayer<Traits>>(6));
        inner.push_back(std::make_unique<nnet::ActivationLayer<Traits, nnet::TanHActivation>>(6));
        inner.push_back(std::make_unique<nnet::FullyConnectedLayer<Traits>>(6, 5));

        nnet::ResidualBlock<Traits> block(std::move(inner));
        EXPECT_TRUE(block.hasShortcut());
        ASSERT_NE(block.shortcut(), nullptr);
        EXPECT_EQ(block.shortcut()->numInputs(), 3U);
        EXPECT_EQ(block.shortcut()->numOutputs(), 5U);

        nnet::GlorotInitializer<Traits> init(202ULL);
        for (auto& param : block.parameters()) {
            if (param.kind == nnet::ParamKind::WEIGHT) {
                MatrixXd w(param.value.rows(), param.value.cols());
                init.initWeightMat(w, param.fanIn, param.fanOut);
                param.value = w;
            } else if (param.kind == nnet::ParamKind::BIAS) {
                param.value.setConstant(-0.05);
            }
        }

        const auto bufs = block.constBuffers();
        ASSERT_EQ(bufs.size(), 2U);
        EXPECT_EQ(bufs[0].name, "block.1.running_mean");
        EXPECT_EQ(bufs[1].name, "block.1.running_var");

        MatrixXd x(3, 4);
        x << 0.5, -1.1, 0.8, 1.7, //
            -0.9, 0.4, 1.3, -0.6, //
            1.2, -0.3, -0.8, 0.9;
        MatrixXd d(5, 4);
        d << 0.4, -0.8, 1.0, -0.3, //
            -0.5, 0.9, -0.4, 1.2,  //
            1.1, -0.6, 0.7, -0.9,  //
            -0.2, 0.5, -1.1, 0.8,  //
            0.6, -1.0, 0.3, 0.4;

        expectLayerFiniteDiffMatches(block, x, d, 1e-6);
    }

    // Construction validation.
    std::vector<std::unique_ptr<nnet::BaseLayer<Traits>>> empty;
    EXPECT_THROW((nnet::ResidualBlock<Traits>(std::move(empty))), std::invalid_argument);

    std::vector<std::unique_ptr<nnet::BaseLayer<Traits>>> mismatchNoProj;
    mismatchNoProj.push_back(std::make_unique<nnet::FullyConnectedLayer<Traits>>(3, 5));
    EXPECT_THROW((nnet::ResidualBlock<Traits>(std::move(mismatchNoProj), false)), std::invalid_argument);
}

TEST(Safetensors, NormDropoutResidualModelCheckpointAndBufferRoundTrip) {
    TempFileGuard modelTmp("nnet_test_phase41_model.safetensors");
    TempFileGuard ckptTmp("nnet_test_phase41_ckpt.safetensors");

    auto buildNet = []() {
        nnet::NeuralNetwork<Traits> net;
        net.emplaceLayer<nnet::FullyConnectedLayer<Traits>>(4, 6, nnet::LayerType::INPUT);
        net.emplaceLayer<nnet::LayerNormLayer<Traits>>(6, 1e-4);
        net.emplaceLayer<nnet::ActivationLayer<Traits, nnet::SiLUActivation>>(6);
        net.emplaceLayer<nnet::DropoutLayer<Traits>>(6, 0.25, 999ULL);

        std::vector<std::unique_ptr<nnet::BaseLayer<Traits>>> res1;
        res1.push_back(std::make_unique<nnet::FullyConnectedLayer<Traits>>(6, 6));
        res1.push_back(std::make_unique<nnet::BatchNorm1dLayer<Traits>>(6, 1e-5, 0.15));
        res1.push_back(std::make_unique<nnet::ActivationLayer<Traits, nnet::SiLUActivation>>(6));
        res1.push_back(std::make_unique<nnet::FullyConnectedLayer<Traits>>(6, 6));
        net.emplaceLayer<nnet::ResidualBlock<Traits>>(std::move(res1));

        std::vector<std::unique_ptr<nnet::BaseLayer<Traits>>> res2;
        res2.push_back(std::make_unique<nnet::FullyConnectedLayer<Traits>>(6, 4));
        res2.push_back(std::make_unique<nnet::ActivationLayer<Traits, nnet::TanHActivation>>(4));
        net.emplaceLayer<nnet::ResidualBlock<Traits>>(std::move(res2));

        net.emplaceLayer<nnet::FullyConnectedLayer<Traits>>(4, 2, nnet::LayerType::OUTPUT);
        nnet::HeInitializer<Traits> init(2026ULL);
        net.initialize(init);
        return net;
    };

    MatrixXd x(4, 6);
    x << 0.5, -1.2, 0.8, 1.4, -0.3, 0.9, //
        -0.7, 0.6, -1.5, 0.2, 1.1, -0.8, //
        1.3, -0.4, 0.7, -1.1, 0.5, 1.6,  //
        -0.9, 1.1, 0.3, -0.6, -1.4, 0.4;
    MatrixXd y(2, 6);
    y << 0.4, -0.5, 0.8, 0.1, -0.9, 0.6, //
        -0.3, 0.7, -0.2, 0.9, 0.4, -0.8;

    auto net = buildNet();
    nnet::AdamOptimizer<Traits> opt(0.01, 0.9, 0.999, 1e-8, 0.01);
    nnet::CosineAnnealingLR<Traits> sched(opt, 20, 1e-4);
    nnet::NetworkTrainer<Traits, nnet::MSELoss> trainer(net, opt);

    // Run several training steps so BatchNorm1d running buffers move away from (0, 1).
    for (int step = 0; step < 5; ++step) {
        (void)trainer.trainBatch(x, y);
        (void)sched.step();
    }

    const auto buffersBefore = net.namedConstBuffers();
    ASSERT_EQ(buffersBefore.size(), 2U);
    EXPECT_EQ(buffersBefore[0].name, "layer.4.block.1.running_mean");
    EXPECT_EQ(buffersBefore[1].name, "layer.4.block.1.running_var");
    EXPECT_GT(buffersBefore[0].value.norm(), 0.0);

    // 1. Model save/load preserves all configs, parameters, running buffers, and exact predict().
    nnet::saveModel(net, modelTmp.path());
    const auto loadedModel = nnet::loadModel<Traits>(modelTmp.path());
    EXPECT_EQ(net, loadedModel);
    EXPECT_EQ(net.predict(x), loadedModel.predict(x));

    // 2. Full checkpoint save/load preserves model, buffers, optimizer state, and scheduler state.
    nnet::saveCheckpoint(net, opt, sched, ckptTmp.path());
    nnet::AdamOptimizer<Traits> loadedOpt(0.5);
    nnet::CosineAnnealingLR<Traits> loadedSched(loadedOpt, 5, 1e-5);
    const auto loadedCkptNet = nnet::loadCheckpointModel<Traits>(ckptTmp.path(), loadedOpt, loadedSched);
    EXPECT_EQ(net, loadedCkptNet);
    EXPECT_EQ(net.predict(x), loadedCkptNet.predict(x));
    EXPECT_EQ(loadedOpt.stepCount(), opt.stepCount());
    EXPECT_DOUBLE_EQ(loadedOpt.learningRate(), opt.learningRate());
    EXPECT_EQ(loadedSched.lastStep(), sched.lastStep());

    // 3. Strong exception safety when a required buffer tensor is missing from the file.
    auto corruptFile = nnet::safetensors::readSafetensors(modelTmp.path());
    corruptFile.tensors.erase("layer.4.block.1.running_var");
    nnet::safetensors::writeSafetensors(modelTmp.path(), corruptFile);

    auto untouched = buildNet();
    const MatrixXd origPred = untouched.predict(x);
    EXPECT_THROW((void)nnet::loadModelWeights(untouched, modelTmp.path()), std::runtime_error);
    EXPECT_EQ(untouched.predict(x), origPred);

    // 4. EarlyStopping::restoreBestWeights restores BOTH weights and BatchNorm1d running buffers.
    nnet::EarlyStopping<Traits> es(2);
    EXPECT_FALSE(es.step(0.5, net));
    const MatrixXd bestPred = net.predict(x);
    const MatrixXd bestMean(net.namedConstBuffers()[0].value);
    const MatrixXd bestVar(net.namedConstBuffers()[1].value);

    // Further training mutates weights and running buffers.
    for (int step = 0; step < 3; ++step) {
        (void)trainer.trainBatch(x, y);
    }
    EXPECT_NE(net.predict(x), bestPred);
    es.restoreBestWeights(net);
    EXPECT_EQ(net.predict(x), bestPred);
    EXPECT_EQ(MatrixXd(net.namedConstBuffers()[0].value), bestMean);
    EXPECT_EQ(MatrixXd(net.namedConstBuffers()[1].value), bestVar);
}

TEST(ResidualBlock, DeepResNetWithNormAndDropoutConverges) {
    // Non-linear 2D regression target on [-1, 1]^2.
    std::vector<std::pair<VectorXd, VectorXd>> dataset;
    dataset.reserve(256);
    for (int ix = 0; ix < 16; ++ix) {
        const double x0 = -1.0 + (2.0 * static_cast<double>(ix) / 15.0);
        for (int iy = 0; iy < 16; ++iy) {
            const double x1 = -1.0 + (2.0 * static_cast<double>(iy) / 15.0);
            VectorXd x(2);
            x << x0, x1;
            VectorXd y(1);
            y << std::sin(2.0 * x0) + (0.5 * std::cos(2.0 * x1)) + (0.3 * x0 * x1);
            dataset.emplace_back(x, y);
        }
    }

    nnet::NeuralNetwork<Traits> net;
    net.emplaceLayer<nnet::FullyConnectedLayer<Traits>>(2, 24, nnet::LayerType::INPUT);
    net.emplaceLayer<nnet::LayerNormLayer<Traits>>(24);
    net.emplaceLayer<nnet::ActivationLayer<Traits, nnet::SiLUActivation>>(24);

    std::vector<std::unique_ptr<nnet::BaseLayer<Traits>>> res1;
    res1.push_back(std::make_unique<nnet::FullyConnectedLayer<Traits>>(24, 24));
    res1.push_back(std::make_unique<nnet::BatchNorm1dLayer<Traits>>(24));
    res1.push_back(std::make_unique<nnet::ActivationLayer<Traits, nnet::SiLUActivation>>(24));
    res1.push_back(std::make_unique<nnet::DropoutLayer<Traits>>(24, 0.05, 42ULL));
    res1.push_back(std::make_unique<nnet::FullyConnectedLayer<Traits>>(24, 24));
    net.emplaceLayer<nnet::ResidualBlock<Traits>>(std::move(res1));

    net.emplaceLayer<nnet::FullyConnectedLayer<Traits>>(24, 1, nnet::LayerType::OUTPUT);

    nnet::HeInitializer<Traits> init(42ULL);
    net.initialize(init);

    nnet::AdamOptimizer<Traits> opt(0.01, 0.9, 0.999, 1e-8, 1e-4);
    constexpr std::size_t epochs = 100;
    nnet::CosineAnnealingLR<Traits> sched(opt, epochs, 1e-4);
    nnet::NetworkTrainer<Traits, nnet::MSELoss> trainer(net, opt);

    std::mt19937 rng(42U);
    for (std::size_t epoch = 0; epoch < epochs; ++epoch) {
        (void)trainer.trainEpoch(dataset, 32, rng);
        (void)sched.step();
    }

    const auto [allX, allY] = nnet::packDataset(dataset);
    const double r2 = nnet::r2Score(net.predict(allX), allY);
    EXPECT_GT(r2, 0.95) << "Deep ResNet R^2 = " << r2;
}

} // namespace
