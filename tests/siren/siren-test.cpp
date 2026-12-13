#include "data-handlers/dataset-split.hpp"
#include "evaluation/early-stopping.hpp"
#include "evaluation/metrics.hpp"
#include "initializers/weight-initializer.hpp"
#include "layers/activation-layer.hpp"
#include "layers/fully-connected-layer.hpp"
#include "loss/loss-function.hpp"
#include "networks/network-trainer.hpp"
#include "networks/neural-network.hpp"
#include "optimizers/grad-clipping.hpp"
#include "optimizers/lr-scheduler.hpp"
#include "optimizers/optimizers.hpp"
#include "serialization/checkpoint.hpp"
#include "utils/numeric-traits.hpp"

#include <cmath>
#include <cstddef>
#include <filesystem>
#include <iostream>
#include <memory>
#include <random>
#include <utility>
#include <vector>

int main(int argc, char** argv) {
    using Traits = nnet::DoubleTraits;
    using VectorXd = Traits::VectorXType;
    using MatrixXd = Traits::MatrixXType;

    // Self-contained high-frequency 2D field on [-1, 1]^2 (implicit neural representation benchmark).
    std::vector<std::pair<VectorXd, VectorXd>> dataset;
    constexpr std::size_t gridN = 20;
    dataset.reserve(gridN * gridN);
    for (std::size_t ix = 0; ix < gridN; ++ix) {
        const double xVal = -1.0 + (2.0 * static_cast<double>(ix) / static_cast<double>(gridN - 1));
        for (std::size_t iy = 0; iy < gridN; ++iy) {
            const double yVal = -1.0 + (2.0 * static_cast<double>(iy) / static_cast<double>(gridN - 1));
            VectorXd x(2);
            x << xVal, yVal;
            VectorXd y(1);
            y << (std::sin(4.0 * xVal) * std::cos(4.0 * yVal)) + (0.5 * std::sin(7.0 * (xVal - yVal)));
            dataset.emplace_back(x, y);
        }
    }

    std::mt19937 rng(42U);
    const auto split = nnet::trainValidationSplit(dataset, 0.2, rng);
    const auto [valX, valY] = nnet::packDataset(split.validation);

    constexpr double omega0 = 12.0;
    nnet::NeuralNetwork<Traits> net;
    net.emplaceLayer<nnet::FullyConnectedLayer<Traits>>(2, 48, nnet::LayerType::INPUT);
    net.emplaceLayer<nnet::ActivationLayer<Traits, nnet::SinActivation>>(48, nnet::SinActivation<Traits>(omega0));
    net.emplaceLayer<nnet::FullyConnectedLayer<Traits>>(48, 48, nnet::LayerType::HIDDEN);
    net.emplaceLayer<nnet::ActivationLayer<Traits, nnet::SinActivation>>(48, nnet::SinActivation<Traits>(omega0));
    net.emplaceLayer<nnet::FullyConnectedLayer<Traits>>(48, 1, nnet::LayerType::OUTPUT);

    nnet::SirenInitializer<Traits> initializer(42ULL, omega0);
    net.initialize(initializer);
    net.printNetworkInfo();

    nnet::AdamOptimizer<Traits> optimizer(3e-3);
    constexpr std::size_t numEpochs = 200;
    constexpr std::size_t warmupEpochs = 15;
    nnet::WarmupScheduler<Traits> scheduler(
        optimizer, warmupEpochs,
        std::make_unique<nnet::CosineAnnealingLR<Traits>>(optimizer, numEpochs - warmupEpochs, 1e-5), 0.1);

    nnet::NetworkTrainer<Traits, nnet::MSELoss> trainer(net, optimizer);
    trainer.setPostBackwardHook([](nnet::NeuralNetwork<Traits>& n) { (void)nnet::clipGradNorm(n, 5.0); });

    const std::filesystem::path checkpointPath =
        (argc >= 2) ? std::filesystem::path(argv[1]) : std::filesystem::path("siren_best.safetensors");
    nnet::EarlyStopping<Traits> earlyStopping(/*patience=*/40, /*minDelta=*/1e-6, checkpointPath);

    constexpr std::size_t batchSize = 32;
    for (std::size_t epoch = 1; epoch <= numEpochs; ++epoch) {
        const double trainLoss = trainer.trainEpoch(split.train, batchSize, rng);
        const double nextLr = scheduler.step();
        const double valLoss = trainer.evaluateLoss(valX, valY);
        const bool stop = earlyStopping.step(valLoss, net, optimizer, scheduler);
        if (epoch == 1 || epoch % 25 == 0 || stop) {
            std::cout << "Epoch " << epoch << " | lr=" << nextLr << " | train_loss=" << trainLoss
                      << " | val_loss=" << valLoss << '\n';
        }
        if (stop) {
            std::cout << "Early stopping triggered at epoch " << epoch << " (best epoch " << earlyStopping.bestStep()
                      << ")\n";
            break;
        }
    }

    earlyStopping.restoreBestWeights(net);
    const MatrixXd valPred = net.predict(valX);
    std::cout << "Best validation R^2  = " << nnet::r2Score(valPred, valY) << '\n';
    std::cout << "Best validation RMSE = " << nnet::rmse(valPred, valY) << '\n';
    std::cout << "Best validation MAE  = " << nnet::mae(valPred, valY) << '\n';
    std::cout << "Saved best checkpoint to " << checkpointPath << '\n';

    return 0;
}
