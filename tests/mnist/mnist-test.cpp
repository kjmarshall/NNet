#include "data-handlers/data-handlers.hpp"
#include "data-handlers/dataset-split.hpp"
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
#include "utils/progress-bar.hpp"

#include <chrono>
#include <cstddef>
#include <filesystem>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using Traits = nnet::DoubleTraits;
using MatrixXd = Traits::MatrixXType;

std::filesystem::path resolveIdxPath(std::filesystem::path const& dir, std::string_view hyphenName,
                                     std::string_view dotName) {
    const auto hyphenPath = dir / hyphenName;
    if (std::filesystem::exists(hyphenPath)) {
        return hyphenPath;
    }
    return dir / dotName;
}

nnet::NeuralNetwork<Traits> buildModel(std::string_view arch, std::uint64_t seed) {
    nnet::NeuralNetwork<Traits> net;
    if (arch == "mlp") {
        net.emplaceLayer<nnet::FullyConnectedLayer<Traits>>(784, 300, nnet::LayerType::INPUT);
        net.emplaceLayer<nnet::ActivationLayer<Traits, nnet::ReLUActivation>>(300);
        net.emplaceLayer<nnet::FullyConnectedLayer<Traits>>(300, 100, nnet::LayerType::HIDDEN);
        net.emplaceLayer<nnet::ActivationLayer<Traits, nnet::ReLUActivation>>(100);
        net.emplaceLayer<nnet::FullyConnectedLayer<Traits>>(100, 10, nnet::LayerType::OUTPUT);
        net.emplaceLayer<nnet::ActivationLayer<Traits, nnet::LogSoftMaxActivation>>(10);
    } else if (arch == "resnet") {
        net.emplaceLayer<nnet::FullyConnectedLayer<Traits>>(784, 256, nnet::LayerType::INPUT);
        net.emplaceLayer<nnet::LayerNormLayer<Traits>>(256);
        net.emplaceLayer<nnet::ActivationLayer<Traits, nnet::SiLUActivation>>(256);
        net.emplaceLayer<nnet::DropoutLayer<Traits>>(256, 0.2, seed);

        std::vector<std::unique_ptr<nnet::BaseLayer<Traits>>> resBlock;
        resBlock.push_back(std::make_unique<nnet::FullyConnectedLayer<Traits>>(256, 256));
        resBlock.push_back(std::make_unique<nnet::BatchNorm1dLayer<Traits>>(256));
        resBlock.push_back(std::make_unique<nnet::ActivationLayer<Traits, nnet::SiLUActivation>>(256));
        resBlock.push_back(std::make_unique<nnet::DropoutLayer<Traits>>(256, 0.2, seed + 1U));
        resBlock.push_back(std::make_unique<nnet::FullyConnectedLayer<Traits>>(256, 256));
        net.emplaceLayer<nnet::ResidualBlock<Traits>>(std::move(resBlock));

        net.emplaceLayer<nnet::LayerNormLayer<Traits>>(256);
        net.emplaceLayer<nnet::ActivationLayer<Traits, nnet::SiLUActivation>>(256);
        net.emplaceLayer<nnet::FullyConnectedLayer<Traits>>(256, 10, nnet::LayerType::OUTPUT);
        net.emplaceLayer<nnet::ActivationLayer<Traits, nnet::LogSoftMaxActivation>>(10);
    } else {
        throw std::invalid_argument("Unsupported --arch value (expected 'mlp' or 'resnet'): " + std::string(arch));
    }

    nnet::HeInitializer<Traits> initializer(seed);
    net.initialize(initializer);
    return net;
}

} // namespace

int main(int argc, char** argv) {
    std::filesystem::path dataDir = "../tests/data/mnist";
    std::string arch = "resnet";
    std::size_t numEpochs = 15;
    std::size_t batchSize = 64;
    double lr = 1e-3;
    double weightDecay = 1e-4;
    double valFraction = 0.1;
    std::filesystem::path modelPath = "mnist-model.safetensors";
    bool quietProgress = false;

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        auto requireNext = [&](std::string_view flag) -> std::string {
            if (i + 1 >= argc) {
                throw std::invalid_argument("Missing value for " + std::string(flag));
            }
            return argv[++i];
        };
        if (arg == "--arch") {
            arch = requireNext(arg);
        } else if (arg == "--epochs") {
            numEpochs = std::stoull(requireNext(arg));
        } else if (arg == "--batch-size") {
            batchSize = std::stoull(requireNext(arg));
        } else if (arg == "--lr") {
            lr = std::stod(requireNext(arg));
        } else if (arg == "--weight-decay") {
            weightDecay = std::stod(requireNext(arg));
        } else if (arg == "--val-fraction") {
            valFraction = std::stod(requireNext(arg));
        } else if (arg == "--model-out") {
            modelPath = requireNext(arg);
        } else if (arg == "--no-progress") {
            quietProgress = true;
        } else if (!arg.starts_with("--")) {
            dataDir = arg;
        } else {
            throw std::invalid_argument("Unknown option: " + std::string(arg));
        }
    }

    const auto trainImages = resolveIdxPath(dataDir, "train-images-idx3-ubyte", "train-images.idx3-ubyte").string();
    const auto trainLabels = resolveIdxPath(dataDir, "train-labels-idx1-ubyte", "train-labels.idx1-ubyte").string();
    const auto testImages = resolveIdxPath(dataDir, "t10k-images-idx3-ubyte", "t10k-images.idx3-ubyte").string();
    const auto testLabels = resolveIdxPath(dataDir, "t10k-labels-idx1-ubyte", "t10k-labels.idx1-ubyte").string();

    nnet::MNISTDataHandler<Traits> dataHandler(trainImages, trainLabels, testImages, testLabels,
                                               /*normalizePixels=*/true);

    std::mt19937 rng(42U);
    const auto split = nnet::trainValidationSplit(dataHandler.trainingData(), valFraction, rng);
    const auto [valX, valY] = nnet::packDataset(split.validation);
    const auto [testX, testY] = nnet::packDataset(dataHandler.testingData());

    auto net = buildModel(arch, 42ULL);
    net.printNetworkInfo();

    nnet::AdamOptimizer<Traits> optimizer(lr, 0.9, 0.999, 1e-8, weightDecay);
    const std::size_t warmupEpochs = (numEpochs >= 5) ? 2 : 0;
    nnet::WarmupScheduler<Traits> scheduler(optimizer, warmupEpochs,
                                            std::make_unique<nnet::CosineAnnealingLR<Traits>>(
                                                optimizer, std::max<std::size_t>(1, numEpochs - warmupEpochs), 1e-5),
                                            0.1);
    nnet::NetworkTrainer<Traits, nnet::LogCrossEntropyLoss> trainer(net, optimizer);
    trainer.setPostBackwardHook([](nnet::NeuralNetwork<Traits>& n) { (void)nnet::clipGradNorm(n, 5.0); });

    nnet::EarlyStopping<Traits> earlyStopping(/*patience=*/std::max<std::size_t>(5, numEpochs / 3), /*minDelta=*/1e-4);

    const bool dropLast = (split.train.size() >= batchSize);
    const auto tStart = std::chrono::steady_clock::now();
    for (std::size_t epoch = 1; epoch <= numEpochs; ++epoch) {
        double epochLoss = 0.0;
        if (quietProgress) {
            epochLoss = trainer.trainEpoch(split.train, batchSize, rng, {}, dropLast);
        } else {
            const std::size_t numBatches =
                dropLast ? (split.train.size() / batchSize) : ((split.train.size() + batchSize - 1) / batchSize);
            nnet::utils::ProgressBar bar(numBatches, "Epoch " + std::to_string(epoch));
            epochLoss = trainer.trainEpoch(
                split.train, batchSize, rng,
                [&bar](std::size_t batchIdx, std::size_t totalBatches, double /*loss*/) {
                    bar.updateLastPrintedMessage("Training batch " + std::to_string(batchIdx + 1) + "/" +
                                                 std::to_string(totalBatches));
                    ++bar;
                },
                dropLast);
            bar.endProgressBar();
        }
        const double nextLr = scheduler.step();
        const MatrixXd valPred = net.predict(valX);
        const double valLoss = trainer.lossFunction().loss(valPred, valY);
        const double valAcc = nnet::accuracy(valPred, valY);
        std::cout << "Epoch " << epoch << " | train_loss=" << epochLoss << " | val_loss=" << valLoss
                  << " | val_acc=" << (100.0 * valAcc) << "% | next_lr=" << nextLr << '\n';
        if (earlyStopping.step(valLoss, net)) {
            std::cout << "Early stopping triggered at epoch " << epoch << " (best epoch " << earlyStopping.bestStep()
                      << ")\n";
            break;
        }
    }
    const auto tEnd = std::chrono::steady_clock::now();
    const double elapsedSec = std::chrono::duration<double>(tEnd - tStart).count();

    earlyStopping.restoreBestWeights(net);
    const MatrixXd testPred = net.predict(testX);
    const double testAcc = nnet::accuracy(testPred, testY);
    std::cout << "Architecture: " << arch << " | Training time: " << elapsedSec << " s\n";
    std::cout << "Held-out testing accuracy = " << (100.0 * testAcc) << "% ("
              << static_cast<std::size_t>(std::llround(testAcc * static_cast<double>(testY.cols()))) << "/"
              << testY.cols() << ")\n";
    std::cout << "Confusion matrix (rows=true, cols=pred):\n" << nnet::confusionMatrix(testPred, testY) << '\n';

    nnet::saveModel(net, modelPath);
    const auto reloaded = nnet::loadModel<Traits>(modelPath);
    const double reloadedAcc = nnet::accuracy(reloaded.predict(testX), testY);
    std::cout << "Reloaded model testing accuracy = " << (100.0 * reloadedAcc) << "%\n";

    return 0;
}
