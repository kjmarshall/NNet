#include "initializers/weight-initializer.hpp"
#include "layers/activation-layer.hpp"
#include "layers/fully-connected-layer.hpp"
#include "loss/loss-function.hpp"
#include "networks/network-trainer.hpp"
#include "networks/neural-network.hpp"
#include "optimizers/lr-scheduler.hpp"
#include "optimizers/optimizers.hpp"
#include "serialization/checkpoint.hpp"
#include "serialization/safetensors.hpp"
#include "utils/numeric-traits.hpp"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Traits = nnet::DoubleTraits;
using MatrixXd = Traits::MatrixXType;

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

TEST(Safetensors, WireFormatIsSpecCompliantAndRowMajor) {
    TempFileGuard tmp("nnet_test_wire_format.safetensors");

    MatrixXd mat(2, 3);
    mat << 1.0, 2.0, 3.0, //
        4.0, 5.0, 6.0;

    nnet::safetensors::SafetensorsFile file;
    file.metadata["creator"] = "nnet-test";
    file.tensors["weight"] = nnet::safetensors::packMatrix<double>(mat, {2, 3});
    nnet::safetensors::writeSafetensors(tmp.path(), file);

    // Manually parse the raw binary file per the official Safetensors specification.
    std::ifstream ifs(tmp.path(), std::ios::binary);
    ASSERT_TRUE(ifs.is_open());

    std::uint8_t lenBytes[8]{};
    ifs.read(reinterpret_cast<char*>(lenBytes), 8);
    ASSERT_EQ(ifs.gcount(), 8);

    std::uint64_t headerLen = 0;
    for (std::size_t i = 0; i < 8; ++i) {
        headerLen |= static_cast<std::uint64_t>(lenBytes[i]) << (8U * i);
    }
    ASSERT_GT(headerLen, 0U);

    std::string headerStr(headerLen, '\0');
    ifs.read(headerStr.data(), static_cast<std::streamsize>(headerLen));
    ASSERT_EQ(static_cast<std::uint64_t>(ifs.gcount()), headerLen);

    const auto header = nlohmann::json::parse(headerStr);
    EXPECT_EQ(header.at("__metadata__").at("creator"), "nnet-test");
    EXPECT_EQ(header.at("weight").at("dtype"), "F64");
    EXPECT_EQ(header.at("weight").at("shape"), nlohmann::json::array({2, 3}));
    EXPECT_EQ(header.at("weight").at("data_offsets"), nlohmann::json::array({0, 48}));

    // Verify row-major order: 1.0, 2.0, 3.0, 4.0, 5.0, 6.0
    double rawValues[6]{};
    ifs.read(reinterpret_cast<char*>(rawValues), sizeof(rawValues));
    ASSERT_EQ(ifs.gcount(), static_cast<std::streamsize>(sizeof(rawValues)));
    EXPECT_DOUBLE_EQ(rawValues[0], 1.0);
    EXPECT_DOUBLE_EQ(rawValues[1], 2.0);
    EXPECT_DOUBLE_EQ(rawValues[2], 3.0);
    EXPECT_DOUBLE_EQ(rawValues[3], 4.0);
    EXPECT_DOUBLE_EQ(rawValues[4], 5.0);
    EXPECT_DOUBLE_EQ(rawValues[5], 6.0);

    // Round-trip via reader.
    const auto loaded = nnet::safetensors::readSafetensors(tmp.path());
    const MatrixXd unpacked = nnet::safetensors::unpackMatrix<double>(loaded.tensors.at("weight"));
    EXPECT_EQ(mat, unpacked);
}

TEST(Safetensors, ModelRoundTripPreservesArchitectureParametersAndPredictions) {
    TempFileGuard tmp("nnet_test_model_roundtrip.safetensors");

    nnet::NeuralNetwork<Traits> net;
    net.emplaceLayer<nnet::FullyConnectedLayer<Traits>>(4, 8, nnet::LayerType::INPUT);
    net.emplaceLayer<nnet::ActivationLayer<Traits, nnet::LeakyReLUActivation>>(8,
                                                                               nnet::LeakyReLUActivation<Traits>(0.07));
    net.emplaceLayer<nnet::FullyConnectedLayer<Traits>>(8, 6, nnet::LayerType::HIDDEN);
    net.emplaceLayer<nnet::ActivationLayer<Traits, nnet::PReLUActivation>>(6, nnet::PReLUActivation<Traits>(0.31));
    net.emplaceLayer<nnet::FullyConnectedLayer<Traits>>(6, 5, nnet::LayerType::HIDDEN);
    net.emplaceLayer<nnet::ActivationLayer<Traits, nnet::ELUActivation>>(5, nnet::ELUActivation<Traits>(1.4));
    net.emplaceLayer<nnet::FullyConnectedLayer<Traits>>(5, 4, nnet::LayerType::HIDDEN);
    net.emplaceLayer<nnet::ActivationLayer<Traits, nnet::GELUActivation>>(4);
    net.emplaceLayer<nnet::FullyConnectedLayer<Traits>>(4, 4, nnet::LayerType::HIDDEN);
    net.emplaceLayer<nnet::ActivationLayer<Traits, nnet::SiLUActivation>>(4);
    net.emplaceLayer<nnet::FullyConnectedLayer<Traits>>(4, 4, nnet::LayerType::HIDDEN);
    net.emplaceLayer<nnet::ActivationLayer<Traits, nnet::SinActivation>>(4, nnet::SinActivation<Traits>(30.0));
    net.emplaceLayer<nnet::FullyConnectedLayer<Traits>>(4, 3, nnet::LayerType::OUTPUT);
    net.emplaceLayer<nnet::ActivationLayer<Traits, nnet::SoftMaxActivation>>(3);

    nnet::GlorotInitializer<Traits> init(2026ULL);
    net.initialize(init);
    for (auto& param : net.namedParameters()) {
        if (param.kind == nnet::ParamKind::BIAS) {
            param.value.setConstant(0.125);
        }
    }

    nnet::saveModel(net, tmp.path(), {{"tag", "unit-test"}});
    const auto loaded = nnet::loadModel<Traits>(tmp.path());

    EXPECT_EQ(net, loaded);

    MatrixXd x(4, 3);
    x << 0.5, -1.0, 2.0, //
        -0.3, 0.8, -0.7, //
        1.2, -0.4, 0.1,  //
        -0.9, 1.5, -1.1;
    EXPECT_EQ(net.predict(x), loaded.predict(x));
}

TEST(Safetensors, Float32ModelRoundTrip) {
    TempFileGuard tmp("nnet_test_f32_roundtrip.safetensors");

    nnet::NeuralNetwork<nnet::FloatTraits> net;
    net.emplaceLayer<nnet::FullyConnectedLayer<nnet::FloatTraits>>(3, 5, nnet::LayerType::INPUT);
    net.emplaceLayer<nnet::ActivationLayer<nnet::FloatTraits, nnet::ReLUActivation>>(5);
    net.emplaceLayer<nnet::FullyConnectedLayer<nnet::FloatTraits>>(5, 2, nnet::LayerType::OUTPUT);
    nnet::HeInitializer<nnet::FloatTraits> init(55ULL);
    net.initialize(init);

    nnet::saveModel(net, tmp.path());
    const auto loaded = nnet::loadModel<nnet::FloatTraits>(tmp.path());
    EXPECT_EQ(net, loaded);

    // Loading F32 weights into a DoubleTraits network must fail with dtype mismatch.
    EXPECT_THROW((void)nnet::loadModel<nnet::DoubleTraits>(tmp.path()), std::invalid_argument);
}

TEST(Safetensors, StatefulCheckpointResumesAdamIdenticallyToUninterruptedTraining) {
    TempFileGuard tmp("nnet_test_adam_checkpoint.safetensors");

    auto buildNet = []() {
        nnet::NeuralNetwork<Traits> net;
        net.emplaceLayer<nnet::FullyConnectedLayer<Traits>>(3, 6, nnet::LayerType::INPUT);
        net.emplaceLayer<nnet::ActivationLayer<Traits, nnet::TanHActivation>>(6);
        net.emplaceLayer<nnet::FullyConnectedLayer<Traits>>(6, 2, nnet::LayerType::OUTPUT);
        nnet::GlorotInitializer<Traits> init(12345ULL);
        net.initialize(init);
        return net;
    };

    std::vector<MatrixXd> xs;
    std::vector<MatrixXd> ys;
    for (int step = 0; step < 10; ++step) {
        MatrixXd x(3, 4);
        x.setConstant(0.1 * static_cast<double>(step + 1));
        x(0, 1) = -0.5;
        x(2, 3) = 0.7;
        MatrixXd y(2, 4);
        y.setConstant(0.2 * static_cast<double>(step));
        y(1, 0) = -0.3;
        xs.push_back(x);
        ys.push_back(y);
    }

    // Reference: 10 uninterrupted steps with AdamW.
    auto refNet = buildNet();
    nnet::AdamOptimizer<Traits> refOpt(0.01, 0.9, 0.999, 1e-8, 0.01);
    nnet::NetworkTrainer<Traits, nnet::MSELoss> refTrainer(refNet, refOpt);
    for (std::size_t step = 0; step < 10; ++step) {
        (void)refTrainer.trainBatch(xs[step], ys[step]);
    }

    // Checkpointed run: 5 steps -> save -> destroy -> reload -> 5 steps.
    {
        auto splitNet = buildNet();
        nnet::AdamOptimizer<Traits> splitOpt(0.01, 0.9, 0.999, 1e-8, 0.01);
        nnet::NetworkTrainer<Traits, nnet::MSELoss> splitTrainer(splitNet, splitOpt);
        for (std::size_t step = 0; step < 5; ++step) {
            (void)splitTrainer.trainBatch(xs[step], ys[step]);
        }
        nnet::saveCheckpoint(splitNet, splitOpt, tmp.path(), {{"step", "5"}});
    }

    nnet::AdamOptimizer<Traits> resumedOpt(0.01);
    auto resumedNet = nnet::loadCheckpointModel<Traits>(tmp.path(), resumedOpt);
    EXPECT_EQ(resumedOpt.stepCount(), 5U);

    nnet::NetworkTrainer<Traits, nnet::MSELoss> resumedTrainer(resumedNet, resumedOpt);
    for (std::size_t step = 5; step < 10; ++step) {
        (void)resumedTrainer.trainBatch(xs[step], ys[step]);
    }

    EXPECT_EQ(resumedOpt.stepCount(), 10U);
    EXPECT_LT((refNet.predict(xs.back()) - resumedNet.predict(xs.back())).cwiseAbs().maxCoeff(), 1e-14);
}

TEST(Safetensors, StatefulCheckpointResumesNesterovIdenticallyToUninterruptedTraining) {
    TempFileGuard tmp("nnet_test_nesterov_checkpoint.safetensors");

    auto buildNet = []() {
        nnet::NeuralNetwork<Traits> net;
        net.emplaceLayer<nnet::FullyConnectedLayer<Traits>>(2, 5, nnet::LayerType::INPUT);
        net.emplaceLayer<nnet::ActivationLayer<Traits, nnet::ReLUActivation>>(5);
        net.emplaceLayer<nnet::FullyConnectedLayer<Traits>>(5, 1, nnet::LayerType::OUTPUT);
        nnet::HeInitializer<Traits> init(888ULL);
        net.initialize(init);
        return net;
    };

    MatrixXd x(2, 3);
    x << 1.0, -0.5, 0.25, //
        -0.75, 0.5, 1.5;
    MatrixXd y(1, 3);
    y << 0.5, -1.0, 2.0;

    auto refNet = buildNet();
    nnet::NesterovMomentumOptimizer<Traits> refOpt(0.01, 0.9);
    nnet::NetworkTrainer<Traits, nnet::MSELoss> refTrainer(refNet, refOpt);
    for (int step = 0; step < 8; ++step) {
        (void)refTrainer.trainBatch(x, y);
    }

    {
        auto net = buildNet();
        nnet::NesterovMomentumOptimizer<Traits> opt(0.01, 0.9);
        nnet::NetworkTrainer<Traits, nnet::MSELoss> trainer(net, opt);
        for (int step = 0; step < 4; ++step) {
            (void)trainer.trainBatch(x, y);
        }
        nnet::saveCheckpoint(net, opt, tmp.path());
    }

    nnet::NesterovMomentumOptimizer<Traits> resumedOpt(0.01, 0.9);
    auto resumedNet = nnet::loadCheckpointModel<Traits>(tmp.path(), resumedOpt);
    nnet::NetworkTrainer<Traits, nnet::MSELoss> resumedTrainer(resumedNet, resumedOpt);
    for (int step = 4; step < 8; ++step) {
        (void)resumedTrainer.trainBatch(x, y);
    }

    EXPECT_LT((refNet.predict(x) - resumedNet.predict(x)).cwiseAbs().maxCoeff(), 1e-14);

    // Loading a Nesterov checkpoint into an SGD optimizer must throw.
    nnet::SGDOptimizer<Traits> wrongOpt(0.01);
    EXPECT_THROW((void)nnet::loadCheckpoint(resumedNet, wrongOpt, tmp.path()), std::invalid_argument);
}

TEST(Safetensors, RejectsCorruptAndTruncatedFiles) {
    TempFileGuard tmp("nnet_test_corrupt.safetensors");

    // Truncated header prefix (< 8 bytes).
    {
        std::ofstream ofs(tmp.path(), std::ios::binary);
        ofs << "abc";
    }
    EXPECT_THROW((void)nnet::safetensors::readSafetensors(tmp.path()), std::runtime_error);

    // Valid file plus trailing garbage byte.
    {
        nnet::safetensors::SafetensorsFile file;
        file.tensors["a"] = nnet::safetensors::packMatrix<double>(MatrixXd::Ones(1, 1), {1});
        nnet::safetensors::writeSafetensors(tmp.path(), file);
        std::ofstream ofs(tmp.path(), std::ios::binary | std::ios::app);
        ofs.put('\x42');
    }
    EXPECT_THROW((void)nnet::safetensors::readSafetensors(tmp.path()), std::runtime_error);

    // Non-existent path.
    EXPECT_THROW((void)nnet::safetensors::readSafetensors("/nonexistent/nnet_missing_file.safetensors"),
                 std::runtime_error);

    // Negative shape dimension in raw JSON header must be rejected rather than wrapping to SIZE_MAX.
    {
        const std::string badHeader = R"({"w":{"dtype":"F64","shape":[-1,2],"data_offsets":[0,16]}})";
        const std::uint64_t len = badHeader.size();
        std::ofstream ofs(tmp.path(), std::ios::binary);
        for (std::size_t i = 0; i < 8; ++i) {
            ofs.put(static_cast<char>((len >> (8U * i)) & 0xFFU));
        }
        ofs.write(badHeader.data(), static_cast<std::streamsize>(badHeader.size()));
        const std::string zeros(16, '\0');
        ofs.write(zeros.data(), static_cast<std::streamsize>(zeros.size()));
    }
    EXPECT_THROW((void)nnet::safetensors::readSafetensors(tmp.path()), std::runtime_error);
}

TEST(Safetensors, LoadCheckpointIsStronglyExceptionSafeAndChecksVersion) {
    TempFileGuard tmp("nnet_test_strong_safety.safetensors");

    nnet::NeuralNetwork<Traits> savedNet;
    auto& savedFc = savedNet.emplaceLayer<nnet::FullyConnectedLayer<Traits>>(2, 2, nnet::LayerType::OUTPUT);
    savedFc.weights() << 10.0, 20.0, 30.0, 40.0;
    savedFc.bias() << 5.0, 6.0;

    nnet::AdamOptimizer<Traits> savedOpt(0.01);
    nnet::saveCheckpoint(savedNet, savedOpt, tmp.path());

    // Target network starts with distinct weights; loading with a mismatched optimizer must NOT overwrite them.
    nnet::NeuralNetwork<Traits> targetNet;
    auto& targetFc = targetNet.emplaceLayer<nnet::FullyConnectedLayer<Traits>>(2, 2, nnet::LayerType::OUTPUT);
    targetFc.weights() << 1.0, 2.0, 3.0, 4.0;
    targetFc.bias() << -1.0, -2.0;
    const MatrixXd origWeights = targetFc.weights();
    const Traits::VectorXType origBias = targetFc.bias();

    nnet::SGDOptimizer<Traits> wrongOpt(0.01);
    EXPECT_THROW((void)nnet::loadCheckpoint(targetNet, wrongOpt, tmp.path()), std::invalid_argument);
    EXPECT_EQ(targetFc.weights(), origWeights);
    EXPECT_EQ(targetFc.bias(), origBias);

    // Unsupported format version must fail cleanly.
    auto file = nnet::safetensors::readSafetensors(tmp.path());
    file.metadata["nnet.format_version"] = "999";
    nnet::safetensors::writeSafetensors(tmp.path(), file);
    EXPECT_THROW((void)nnet::loadModel<Traits>(tmp.path()), std::runtime_error);
}

TEST(Safetensors, LayerFactorySupportsOpenClosedCustomRegistration) {
    auto factory = nnet::LayerFactory<Traits>::makeDefault();
    factory.registerActivation("custom_alias_relu", [](std::size_t n, nlohmann::json const&) {
        return std::make_unique<nnet::ActivationLayer<Traits, nnet::ReLUActivation>>(n);
    });

    const nlohmann::json arch = nlohmann::json::array({
        nlohmann::json{{"type", "fully_connected"}, {"num_inputs", 2}, {"num_outputs", 3}, {"layer_type", "input"}},
        nlohmann::json{{"type", "activation"}, {"activation", "custom_alias_relu"}, {"num_features", 3}},
    });
    const auto net = factory.createNetwork(arch);
    EXPECT_EQ(net.numLayers(), 2U);
    EXPECT_EQ(net.numInputs(), 2U);
    EXPECT_EQ(net.numOutputs(), 3U);
}

TEST(Safetensors, CheckpointWithSchedulerResumesBitwiseIdenticallyAndIsExceptionSafe) {
    TempFileGuard tmp("nnet_test_scheduler_checkpoint.safetensors");

    auto buildNet = []() {
        nnet::NeuralNetwork<Traits> net;
        net.emplaceLayer<nnet::FullyConnectedLayer<Traits>>(2, 6, nnet::LayerType::INPUT);
        net.emplaceLayer<nnet::ActivationLayer<Traits, nnet::SiLUActivation>>(6);
        net.emplaceLayer<nnet::FullyConnectedLayer<Traits>>(6, 1, nnet::LayerType::OUTPUT);
        nnet::GlorotInitializer<Traits> init(31415ULL);
        net.initialize(init);
        return net;
    };

    MatrixXd x(2, 4);
    x << -1.0, -0.3, 0.4, 1.2, //
        0.8, -0.5, 1.1, -0.9;
    MatrixXd y(1, 4);
    y << 0.2, -0.6, 0.9, -0.1;

    // Reference uninterrupted run: 10 steps with Warmup(3) + CosineAnnealing(7).
    auto refNet = buildNet();
    nnet::AdamOptimizer<Traits> refOpt(0.02);
    nnet::WarmupScheduler<Traits> refSched(refOpt, 3,
                                           std::make_unique<nnet::CosineAnnealingLR<Traits>>(refOpt, 7, 1e-4), 0.1);
    nnet::NetworkTrainer<Traits, nnet::MSELoss> refTrainer(refNet, refOpt);
    for (int step = 0; step < 10; ++step) {
        (void)refTrainer.trainBatch(x, y);
        (void)refSched.step();
    }

    // Interrupted run: checkpoint at step 5 (past warmup, inside cosine decay), then resume.
    {
        auto net = buildNet();
        nnet::AdamOptimizer<Traits> opt(0.02);
        nnet::WarmupScheduler<Traits> sched(opt, 3, std::make_unique<nnet::CosineAnnealingLR<Traits>>(opt, 7, 1e-4),
                                            0.1);
        nnet::NetworkTrainer<Traits, nnet::MSELoss> trainer(net, opt);
        for (int step = 0; step < 5; ++step) {
            (void)trainer.trainBatch(x, y);
            (void)sched.step();
        }
        nnet::saveCheckpoint(net, opt, sched, tmp.path());
    }

    nnet::AdamOptimizer<Traits> resumedOpt(0.02);
    nnet::WarmupScheduler<Traits> resumedSched(
        resumedOpt, 3, std::make_unique<nnet::CosineAnnealingLR<Traits>>(resumedOpt, 7, 1e-4), 0.1);
    auto resumedNet = nnet::loadCheckpointModel<Traits>(tmp.path(), resumedOpt, resumedSched);
    EXPECT_EQ(resumedSched.lastStep(), 5U);
    nnet::NetworkTrainer<Traits, nnet::MSELoss> resumedTrainer(resumedNet, resumedOpt);
    for (int step = 5; step < 10; ++step) {
        (void)resumedTrainer.trainBatch(x, y);
        (void)resumedSched.step();
    }

    EXPECT_DOUBLE_EQ(resumedOpt.learningRate(), refOpt.learningRate());
    EXPECT_EQ(resumedSched.lastStep(), refSched.lastStep());
    EXPECT_LT((refNet.predict(x) - resumedNet.predict(x)).cwiseAbs().maxCoeff(), 1e-14);

    // Loading a Warmup checkpoint into a StepLR scheduler must throw without mutating network, optimizer, or scheduler.
    auto untouchedNet = buildNet();
    const MatrixXd origPred = untouchedNet.predict(x);
    nnet::AdamOptimizer<Traits> untouchedOpt(0.05);
    nnet::StepLR<Traits> wrongSched(untouchedOpt, 2, 0.5);
    EXPECT_THROW((void)nnet::loadCheckpoint(untouchedNet, untouchedOpt, wrongSched, tmp.path()), std::invalid_argument);
    EXPECT_EQ(untouchedNet.predict(x), origPred);
    EXPECT_DOUBLE_EQ(untouchedOpt.learningRate(), 0.05);
    EXPECT_EQ(untouchedOpt.stepCount(), 0U);
    EXPECT_EQ(wrongSched.lastStep(), 0U);

    // Passing a scheduler bound to a different optimizer must throw.
    nnet::AdamOptimizer<Traits> otherOpt(0.02);
    EXPECT_THROW(nnet::saveCheckpoint(resumedNet, otherOpt, resumedSched, tmp.path()), std::invalid_argument);
    EXPECT_THROW((void)nnet::loadCheckpoint(resumedNet, otherOpt, resumedSched, tmp.path()), std::invalid_argument);
}

} // namespace
