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

#include <cmath>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <string_view>

int main(int argc, char** argv) {
    using Traits = nnet::DoubleTraits;
    using VectorXd = Traits::VectorXType;

    nnet::RegressionDataHandler<Traits> dataHandler(1, 1);
    if (argc >= 2 && std::string_view(argv[1]) != "--synthetic") {
        dataHandler.loadData(argv[1], "", ' ');
    } else {
        // Fallback synthetic sin(x) regression dataset so the example runs standalone.
        constexpr int numSamples = 200;
        for (int i = 0; i < numSamples; ++i) {
            const double xVal = -3.141592653589793 + 6.283185307179586 * static_cast<double>(i) / (numSamples - 1);
            VectorXd x(1);
            x << xVal;
            VectorXd y(1);
            y << std::sin(xVal);
            dataHandler.trainingData().emplace_back(x, y);
        }
    }

    nnet::NeuralNetwork<Traits> net;
    net.emplaceLayer<nnet::FullyConnectedLayer<Traits>>(1, 30, nnet::LayerType::INPUT);
    net.emplaceLayer<nnet::ActivationLayer<Traits, nnet::TanHActivation>>(30);
    net.emplaceLayer<nnet::FullyConnectedLayer<Traits>>(30, 20, nnet::LayerType::HIDDEN);
    net.emplaceLayer<nnet::ActivationLayer<Traits, nnet::TanHActivation>>(20);
    net.emplaceLayer<nnet::FullyConnectedLayer<Traits>>(20, 1, nnet::LayerType::OUTPUT);

    nnet::GlorotInitializer<Traits> initializer(42ULL);
    net.initialize(initializer);
    net.printNetworkInfo();

    nnet::AdamOptimizer<Traits> optimizer(0.01);
    nnet::NetworkTrainer<Traits, nnet::MSELoss> trainer(net, optimizer);

    std::mt19937 rng(42U);
    constexpr std::size_t numEpochs = 100;
    constexpr std::size_t batchSize = 32;
    for (std::size_t epoch = 1; epoch <= numEpochs; ++epoch) {
        const double epochLoss = trainer.trainEpoch(dataHandler.trainingData(), batchSize, rng);
        if (epoch == 1 || epoch % 10 == 0) {
            std::cout << "Epoch <" << epoch << ">: loss = " << epochLoss << '\n';
        }
    }

    const std::string checkpointPath = (argc >= 3) ? argv[2] : "regression_checkpoint.safetensors";
    nnet::saveCheckpoint(net, optimizer, checkpointPath, {{"epochs", std::to_string(numEpochs)}});
    std::cout << "Saved Safetensors checkpoint to " << checkpointPath << '\n';

    return 0;
}
