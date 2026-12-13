#include "data-handlers/data-handlers.hpp"
#include "evaluation/metrics.hpp"
#include "initializers/weight-initializer.hpp"
#include "layers/activation-layer.hpp"
#include "layers/fully-connected-layer.hpp"
#include "loss/loss-function.hpp"
#include "networks/network-trainer.hpp"
#include "networks/neural-network.hpp"
#include "optimizers/lr-scheduler.hpp"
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
    using MatrixXd = Traits::MatrixXType;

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
    constexpr std::size_t numEpochs = 10;
    nnet::CosineAnnealingLR<Traits> scheduler(optimizer, numEpochs, 1e-5);
    nnet::NetworkTrainer<Traits, nnet::LogCrossEntropyLoss> trainer(net, optimizer);

    const auto [testX, testY] = nnet::packDataset(dataHandler.testingData());

    auto reportAccuracy = [&](nnet::NeuralNetwork<Traits> const& model, std::string const& label) {
        const MatrixXd preds = model.predict(testX);
        const double acc = nnet::accuracy(preds, testY);
        std::cout << label << (100.0 * acc) << "%\n";
        return acc;
    };

    std::mt19937 rng(42U);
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
        const double nextLr = scheduler.step();
        std::cout << "Epoch " << epoch << " loss = " << epochLoss << " (next lr = " << nextLr << ")\n";
        (void)reportAccuracy(net, "Testing accuracy = ");
    }

    const MatrixXd finalPreds = net.predict(testX);
    std::cout << "Confusion matrix (rows=true, cols=pred):\n" << nnet::confusionMatrix(finalPreds, testY) << '\n';

    const std::filesystem::path modelPath = "mnist-model.safetensors";
    nnet::saveModel(net, modelPath);
    const auto reloaded = nnet::loadModel<Traits>(modelPath);
    (void)reportAccuracy(reloaded, "Reloaded model testing accuracy = ");

    return 0;
}
