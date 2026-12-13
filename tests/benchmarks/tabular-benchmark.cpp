#include "data-handlers/data-handlers.hpp"
#include "data-handlers/dataset-split.hpp"
#include "data-handlers/standard-scaler.hpp"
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
#include "optimizers/grad-clipping.hpp"
#include "optimizers/lr-scheduler.hpp"
#include "optimizers/optimizers.hpp"
#include "serialization/checkpoint.hpp"
#include "utils/numeric-traits.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using Traits = nnet::DoubleTraits;
using MatrixXd = Traits::MatrixXType;
using VectorXd = Traits::VectorXType;
using SamplePair = std::pair<VectorXd, VectorXd>;

std::vector<SamplePair> makeSyntheticRegression(std::mt19937& rng, std::size_t numSamples) {
    // 8 heterogeneous-scale features spanning 1e-3 to 1e4 with non-linear interactions.
    std::uniform_real_distribution<double> uDist(-1.0, 1.0);
    std::normal_distribution<double> noise(0.0, 0.15);
    const std::vector<double> scales = {1e4, 500.0, 10.0, 1.0, 0.1, 0.01, 1e-3, 250.0};
    const std::vector<double> offsets = {5e4, 1200.0, -5.0, 0.0, 0.5, 0.02, -0.004, 100.0};

    std::vector<SamplePair> data;
    data.reserve(numSamples);
    for (std::size_t i = 0; i < numSamples; ++i) {
        VectorXd z(8);
        VectorXd x(8);
        for (Eigen::Index j = 0; j < 8; ++j) {
            z(j) = uDist(rng);
            x(j) = (z(j) * scales[static_cast<std::size_t>(j)]) + offsets[static_cast<std::size_t>(j)];
        }
        VectorXd y(1);
        y << 50.0 + (20.0 * std::sin(2.0 * z(0))) + (15.0 * z(1) * z(2)) - (10.0 * z(3) * z(3)) +
                 (8.0 * std::cos(3.0 * z(4))) + (6.0 * z(5)) - (4.0 * z(6) * z(7)) + noise(rng);
        data.emplace_back(std::move(x), std::move(y));
    }
    return data;
}

std::vector<SamplePair> makeSyntheticBinary(std::mt19937& rng, std::size_t numSamples) {
    // 10 heterogeneous-scale features with quadratic + interaction decision boundary.
    std::normal_distribution<double> nDist(0.0, 1.0);
    const std::vector<double> scales = {500.0, 50.0, 10.0, 1.0, 0.2, 0.05, 0.01, 100.0, 5.0, 0.5};

    std::vector<SamplePair> data;
    data.reserve(numSamples);
    for (std::size_t i = 0; i < numSamples; ++i) {
        VectorXd z(10);
        VectorXd x(10);
        for (Eigen::Index j = 0; j < 10; ++j) {
            z(j) = nDist(rng);
            x(j) = z(j) * scales[static_cast<std::size_t>(j)];
        }
        const double score = (0.7 * z(0) * z(0)) + (0.5 * z(1) * z(1)) - (1.2 * z(2) * z(3)) + (0.8 * z(4)) -
                             (0.6 * z(5)) + (0.4 * z(6) * z(7)) - 1.1;
        VectorXd y(1);
        y << ((score > 0.0) ? 1.0 : 0.0);
        data.emplace_back(std::move(x), std::move(y));
    }
    return data;
}

nnet::NeuralNetwork<Traits> buildTabularResNet(std::size_t inputDim, std::size_t outputDim, std::size_t width,
                                               double dropProb, bool binaryOutput, std::uint64_t seed) {
    nnet::NeuralNetwork<Traits> net;
    net.emplaceLayer<nnet::FullyConnectedLayer<Traits>>(inputDim, width, nnet::LayerType::INPUT);
    net.emplaceLayer<nnet::LayerNormLayer<Traits>>(width);
    net.emplaceLayer<nnet::ActivationLayer<Traits, nnet::SiLUActivation>>(width);

    std::vector<std::unique_ptr<nnet::BaseLayer<Traits>>> resBlock;
    resBlock.push_back(std::make_unique<nnet::FullyConnectedLayer<Traits>>(width, width));
    resBlock.push_back(std::make_unique<nnet::BatchNorm1dLayer<Traits>>(width));
    resBlock.push_back(std::make_unique<nnet::ActivationLayer<Traits, nnet::SiLUActivation>>(width));
    if (dropProb > 0.0) {
        resBlock.push_back(std::make_unique<nnet::DropoutLayer<Traits>>(width, dropProb, seed));
    }
    resBlock.push_back(std::make_unique<nnet::FullyConnectedLayer<Traits>>(width, width));
    net.emplaceLayer<nnet::ResidualBlock<Traits>>(std::move(resBlock));

    net.emplaceLayer<nnet::LayerNormLayer<Traits>>(width);
    net.emplaceLayer<nnet::ActivationLayer<Traits, nnet::SiLUActivation>>(width);
    net.emplaceLayer<nnet::FullyConnectedLayer<Traits>>(width, outputDim, nnet::LayerType::OUTPUT);
    if (binaryOutput) {
        net.emplaceLayer<nnet::ActivationLayer<Traits, nnet::LogisticActivation>>(outputDim);
    }

    nnet::HeInitializer<Traits> init(seed);
    net.initialize(init);
    return net;
}

void runRegression(std::vector<SamplePair> const& rawData, std::size_t width, double dropProb, std::size_t epochs,
                   std::size_t batchSize, double lr, double weightDecay, std::filesystem::path const& modelOutPath) {
    std::mt19937 rng(42U);
    const auto split = nnet::trainValidationSplit(rawData, 0.2, rng);

    nnet::StandardScaler<Traits> inputScaler;
    nnet::StandardScaler<Traits> targetScaler;
    inputScaler.fitInputs(split.train);
    targetScaler.fitTargets(split.train);

    const auto trainScaled = targetScaler.transformTargets(inputScaler.transformInputs(split.train));
    const auto valScaled = targetScaler.transformTargets(inputScaler.transformInputs(split.validation));
    const auto [valXScaled, valYScaled] = nnet::packDataset(valScaled);
    const auto [rawValX, rawValY] = nnet::packDataset(split.validation);
    (void)rawValX;

    const auto inputDim = static_cast<std::size_t>(rawData.front().first.size());
    const auto targetDim = static_cast<std::size_t>(rawData.front().second.size());
    auto net = buildTabularResNet(inputDim, targetDim, width, dropProb, /*binaryOutput=*/false, 42ULL);

    nnet::AdamOptimizer<Traits> opt(lr, 0.9, 0.999, 1e-8, weightDecay);
    const std::size_t warmup = std::min<std::size_t>(10, epochs / 10);
    nnet::WarmupScheduler<Traits> sched(
        opt, warmup,
        std::make_unique<nnet::CosineAnnealingLR<Traits>>(opt, std::max<std::size_t>(1, epochs - warmup), 1e-5), 0.1);
    nnet::NetworkTrainer<Traits, nnet::MSELoss> trainer(net, opt);
    trainer.setPostBackwardHook([](nnet::NeuralNetwork<Traits>& n) { (void)nnet::clipGradNorm(n, 5.0); });

    nnet::EarlyStopping<Traits> earlyStopping(/*patience=*/std::max<std::size_t>(15, epochs / 5), /*minDelta=*/1e-5);

    const bool dropLast = (trainScaled.size() >= batchSize);
    const auto tStart = std::chrono::steady_clock::now();
    for (std::size_t epoch = 1; epoch <= epochs; ++epoch) {
        const double trainLoss = trainer.trainEpoch(trainScaled, batchSize, rng, {}, dropLast);
        const double nextLr = sched.step();
        const double valLoss = trainer.evaluateLoss(valXScaled, valYScaled);
        const bool stop = earlyStopping.step(valLoss, net);
        if (epoch == 1 || epoch % 20 == 0 || epoch == epochs || stop) {
            std::cout << "[regression] Epoch " << epoch << " | train_mse=" << trainLoss << " | val_mse=" << valLoss
                      << " | next_lr=" << nextLr << '\n';
        }
        if (stop) {
            std::cout << "[regression] Early stopping at epoch " << epoch << " (best epoch " << earlyStopping.bestStep()
                      << ")\n";
            break;
        }
    }
    const auto tEnd = std::chrono::steady_clock::now();

    earlyStopping.restoreBestWeights(net);
    const MatrixXd valPredScaled = net.predict(valXScaled);
    const MatrixXd valPredOrig = targetScaler.inverseTransform(valPredScaled);

    std::cout << "[regression] Samples: train=" << split.train.size() << ", val=" << split.validation.size()
              << " | Time: " << std::chrono::duration<double>(tEnd - tStart).count() << " s\n";
    std::cout << "[regression] Validation R^2  = " << nnet::r2Score(valPredOrig, rawValY) << '\n';
    std::cout << "[regression] Validation RMSE = " << nnet::rmse(valPredOrig, rawValY) << '\n';
    std::cout << "[regression] Validation MAE  = " << nnet::mae(valPredOrig, rawValY) << '\n';

    if (!modelOutPath.empty()) {
        nnet::saveModel(
            net, modelOutPath,
            {{"nnet.input_scaler", inputScaler.toJson().dump()}, {"nnet.target_scaler", targetScaler.toJson().dump()}});
        std::cout << "[regression] Saved model + scalers to " << modelOutPath << '\n';
    }
}

void runBinary(std::vector<SamplePair> const& rawData, std::size_t width, double dropProb, std::size_t epochs,
               std::size_t batchSize, double lr, double weightDecay, std::filesystem::path const& modelOutPath) {
    std::mt19937 rng(42U);
    const auto split = nnet::trainValidationSplit(rawData, 0.2, rng);

    nnet::StandardScaler<Traits> inputScaler;
    inputScaler.fitInputs(split.train);
    const auto trainScaled = inputScaler.transformInputs(split.train);
    const auto valScaled = inputScaler.transformInputs(split.validation);
    const auto [valXScaled, valY] = nnet::packDataset(valScaled);

    const auto inputDim = static_cast<std::size_t>(rawData.front().first.size());
    auto net = buildTabularResNet(inputDim, 1, width, dropProb, /*binaryOutput=*/true, 42ULL);

    nnet::AdamOptimizer<Traits> opt(lr, 0.9, 0.999, 1e-8, weightDecay);
    const std::size_t warmup = std::min<std::size_t>(10, epochs / 10);
    nnet::WarmupScheduler<Traits> sched(
        opt, warmup,
        std::make_unique<nnet::CosineAnnealingLR<Traits>>(opt, std::max<std::size_t>(1, epochs - warmup), 1e-5), 0.1);
    nnet::NetworkTrainer<Traits, nnet::BinaryCrossEntropyLoss> trainer(net, opt);
    trainer.setPostBackwardHook([](nnet::NeuralNetwork<Traits>& n) { (void)nnet::clipGradNorm(n, 5.0); });

    nnet::EarlyStopping<Traits> earlyStopping(/*patience=*/std::max<std::size_t>(15, epochs / 5), /*minDelta=*/1e-5);

    const bool dropLast = (trainScaled.size() >= batchSize);
    const auto tStart = std::chrono::steady_clock::now();
    for (std::size_t epoch = 1; epoch <= epochs; ++epoch) {
        const double trainLoss = trainer.trainEpoch(trainScaled, batchSize, rng, {}, dropLast);
        const double nextLr = sched.step();
        const double valLoss = trainer.evaluateLoss(valXScaled, valY);
        const bool stop = earlyStopping.step(valLoss, net);
        if (epoch == 1 || epoch % 20 == 0 || epoch == epochs || stop) {
            std::cout << "[binary] Epoch " << epoch << " | train_bce=" << trainLoss << " | val_bce=" << valLoss
                      << " | next_lr=" << nextLr << '\n';
        }
        if (stop) {
            std::cout << "[binary] Early stopping at epoch " << epoch << " (best epoch " << earlyStopping.bestStep()
                      << ")\n";
            break;
        }
    }
    const auto tEnd = std::chrono::steady_clock::now();

    earlyStopping.restoreBestWeights(net);
    const MatrixXd valPred = net.predict(valXScaled);
    const double valAcc = nnet::accuracy(valPred, valY);
    const auto cm = nnet::confusionMatrix(valPred, valY);
    const auto tn = static_cast<double>(cm(0, 0));
    const auto fp = static_cast<double>(cm(0, 1));
    const auto fn = static_cast<double>(cm(1, 0));
    const auto tp = static_cast<double>(cm(1, 1));
    const double precision = (tp + fp > 0.0) ? (tp / (tp + fp)) : 0.0;
    const double recall = (tp + fn > 0.0) ? (tp / (tp + fn)) : 0.0;
    const double f1 = (precision + recall > 0.0) ? (2.0 * precision * recall / (precision + recall)) : 0.0;
    (void)tn;

    std::cout << "[binary] Samples: train=" << split.train.size() << ", val=" << split.validation.size()
              << " | Time: " << std::chrono::duration<double>(tEnd - tStart).count() << " s\n";
    std::cout << "[binary] Validation Accuracy  = " << (100.0 * valAcc) << "%\n";
    std::cout << "[binary] Validation Precision = " << precision << " | Recall = " << recall << " | F1 = " << f1
              << '\n';
    std::cout << "[binary] Confusion matrix (rows=true, cols=pred):\n" << cm << '\n';

    if (!modelOutPath.empty()) {
        nnet::saveModel(net, modelOutPath, {{"nnet.input_scaler", inputScaler.toJson().dump()}});
        std::cout << "[binary] Saved model + scaler to " << modelOutPath << '\n';
    }
}

} // namespace

int main(int argc, char** argv) {
    std::string task = "both";
    std::string csvPath;
    std::size_t inputDim = 0;
    std::size_t targetDim = 1;
    char delimiter = ',';
    bool skipHeader = false;
    std::size_t width = 64;
    double dropProb = 0.1;
    std::size_t epochs = 100;
    std::size_t batchSize = 32;
    double lr = 3e-3;
    double weightDecay = 1e-4;
    std::filesystem::path modelOutPath;

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        auto requireNext = [&](std::string_view flag) -> std::string {
            if (i + 1 >= argc) {
                throw std::invalid_argument("Missing value for " + std::string(flag));
            }
            return argv[++i];
        };
        if (arg == "--synthetic") {
            csvPath.clear();
        } else if (arg == "--task") {
            task = requireNext(arg);
        } else if (arg == "--csv") {
            csvPath = requireNext(arg);
        } else if (arg == "--inputs") {
            inputDim = std::stoull(requireNext(arg));
        } else if (arg == "--targets") {
            targetDim = std::stoull(requireNext(arg));
        } else if (arg == "--delimiter") {
            const std::string d = requireNext(arg);
            if (d.size() != 1) {
                throw std::invalid_argument("--delimiter expects a single character");
            }
            delimiter = d.front();
        } else if (arg == "--header") {
            skipHeader = true;
        } else if (arg == "--width") {
            width = std::stoull(requireNext(arg));
        } else if (arg == "--dropout") {
            dropProb = std::stod(requireNext(arg));
        } else if (arg == "--epochs") {
            epochs = std::stoull(requireNext(arg));
        } else if (arg == "--batch-size") {
            batchSize = std::stoull(requireNext(arg));
        } else if (arg == "--lr") {
            lr = std::stod(requireNext(arg));
        } else if (arg == "--weight-decay") {
            weightDecay = std::stod(requireNext(arg));
        } else if (arg == "--model-out") {
            modelOutPath = requireNext(arg);
        } else {
            throw std::invalid_argument("Unknown option: " + std::string(arg));
        }
    }

    if (!csvPath.empty()) {
        if (inputDim == 0) {
            throw std::invalid_argument("--inputs <N> is required when using --csv");
        }
        nnet::RegressionDataHandler<Traits> handler(inputDim, targetDim);
        handler.loadData(csvPath, "", delimiter, skipHeader);
        if (task == "regression") {
            runRegression(handler.trainingData(), width, dropProb, epochs, batchSize, lr, weightDecay, modelOutPath);
        } else if (task == "binary") {
            if (targetDim != 1) {
                throw std::invalid_argument("--task binary requires --targets 1");
            }
            runBinary(handler.trainingData(), width, dropProb, epochs, batchSize, lr, weightDecay, modelOutPath);
        } else {
            throw std::invalid_argument("With --csv, specify --task regression or --task binary");
        }
        return 0;
    }

    std::mt19937 genRng(2026U);
    if (task == "regression" || task == "both") {
        runRegression(makeSyntheticRegression(genRng, 1200), width, dropProb, epochs, batchSize, lr, weightDecay,
                      modelOutPath);
    }
    if (task == "binary" || task == "both") {
        runBinary(makeSyntheticBinary(genRng, 1200), width, dropProb, epochs, batchSize, lr, weightDecay, modelOutPath);
    }
    if (task != "regression" && task != "binary" && task != "both") {
        throw std::invalid_argument("Unsupported --task (expected regression, binary, or both): " + task);
    }
    return 0;
}
