#include "data-handlers/data-handlers.hpp"
#include "initializers/weight-initializer.hpp"
#include "layers/activation-layer.hpp"
#include "layers/fully-connected-layer.hpp"
#include "loss/loss-function.hpp"
#include "networks/network-trainer.hpp"
#include "networks/neural-network.hpp"
#include "optimizers/optimizers.hpp"
#include "serialization/checkpoint.hpp"
#include "utils/numeric-traits.hpp"
#include "utils/progress-bar.hpp"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <string>

int main(int argc, char** argv) {
    using Traits = nnet::DoubleTraits;
    using VectorXd = Traits::VectorXType;

    const std::filesystem::path dataDir =
        (argc >= 2) ? std::filesystem::path(argv[1]) : std::filesystem::path("../tests/data/mnist");
    const auto trainImages = (dataDir / "train-images.idx3-ubyte").string();
    const auto trainLabels = (dataDir / "train-labels.idx1-ubyte").string();
    const auto testImages = (dataDir / "t10k-images.idx3-ubyte").string();
    const auto testLabels = (dataDir / "t10k-labels.idx1-ubyte").string();

    nnet::MNISTDataHandler<Traits> dataHandler(trainImages, trainLabels, testImages, testLabels,
                                               /*normalizePixels=*/true);

    nnet::NeuralNetwork<Traits> net;
    net.emplaceLayer<nnet::FullyConnectedLayer<Traits>>(784, 300, nnet::LayerType::INPUT);
    net.emplaceLayer<nnet::ActivationLayer<Traits, nnet::ReLUActivation>>(300);
    net.emplaceLayer<nnet::FullyConnectedLayer<Traits>>(300, 100, nnet::LayerType::HIDDEN);
    net.emplaceLayer<nnet::ActivationLayer<Traits, nnet::ReLUActivation>>(100);
    net.emplaceLayer<nnet::FullyConnectedLayer<Traits>>(100, 10, nnet::LayerType::OUTPUT);
    net.emplaceLayer<nnet::ActivationLayer<Traits, nnet::LogSoftMaxActivation>>(10);

    nnet::HeInitializer<Traits> initializer(42ULL);
    net.initialize(initializer);
    net.printNetworkInfo();

    nnet::AdamOptimizer<Traits> optimizer(0.001);
    nnet::NetworkTrainer<Traits, nnet::LogCrossEntropyLoss> trainer(net, optimizer);

    auto computeAccuracy = [](nnet::NeuralNetwork<Traits> const& model, auto const& data, std::string const& label) {
        std::size_t correct = 0;
        for (auto const& [input, target] : data) {
            const VectorXd pred = model.predict(input);
            Eigen::Index predCls = 0;
            Eigen::Index targetCls = 0;
            pred.maxCoeff(&predCls);
            target.maxCoeff(&targetCls);
            if (predCls == targetCls) {
                ++correct;
            }
        }
        const double pct = 100.0 * static_cast<double>(correct) / static_cast<double>(data.size());
        std::cout << label << pct << "% (" << correct << "/" << data.size() << ")\n";
        return pct;
    };

    std::mt19937 rng(42U);
    constexpr std::size_t numEpochs = 10;
    constexpr std::size_t batchSize = 64;

    for (std::size_t epoch = 1; epoch <= numEpochs; ++epoch) {
        const std::size_t numBatches = (dataHandler.trainingData().size() + batchSize - 1) / batchSize;
        nnet::utils::ProgressBar bar(numBatches, "Epoch " + std::to_string(epoch));
        const double epochLoss =
            trainer.trainEpoch(dataHandler.trainingData(), batchSize, rng,
                               [&bar](std::size_t batchIdx, std::size_t totalBatches, double /*batchLoss*/) {
                                   bar.updateLastPrintedMessage("Training batch " + std::to_string(batchIdx + 1) + "/" +
                                                                std::to_string(totalBatches));
                                   ++bar;
                               });
        bar.endProgressBar();
        std::cout << "Epoch " << epoch << " loss = " << epochLoss << '\n';
        (void)computeAccuracy(net, dataHandler.testingData(), "Testing accuracy = ");
    }

    const std::filesystem::path modelPath = "mnist-model.safetensors";
    nnet::saveModel(net, modelPath);
    const auto reloaded = nnet::loadModel<Traits>(modelPath);
    (void)computeAccuracy(reloaded, dataHandler.testingData(), "Reloaded model testing accuracy = ");

    return 0;
}
