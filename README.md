# NNet

NNet is a modular, modern **C++20** neural network library built on Eigen 3.4, C++20 concepts, and spec-compliant **Safetensors** checkpoints. It pairs compile-time policy polymorphism (numeric traits, activations, loss functions, initializers constrained with C++20 `concepts`) with clean runtime layer composition (`std::unique_ptr<BaseLayer>`), column-batched matrix operations (`features x batch_size`), uniform parameter views (`ParameterView`), and stateful checkpoints for resumable and online training.

## Documentation and Derivations

Mathematical derivations for batched backpropagation, activation vector-Jacobian products, loss gradients, weight initialization variances, and optimization update rules are documented in [docs/nnet-kmarshal.tex](./docs/nnet-kmarshal.tex) (compiled PDF: [docs/nnet-kmarshal.pdf](./docs/nnet-kmarshal.pdf)) using Einstein Summation Notation (ESN). For an ESN primer, see [docs/esn-barr.pdf](./docs/esn-barr.pdf).

## Table of Contents

- [Getting Started](#getting-started)
  - [Building with Nix (Recommended)](#building-with-nix-recommended)
  - [Building with CMake](#building-with-cmake)
- [Architecture & API](#architecture--api)
  - [Numeric Traits & C++20 Concepts](#numeric-traits--c20-concepts)
  - [Layers & Uniform Parameter Views](#layers--uniform-parameter-views)
  - [Activation Layers](#activation-layers)
  - [Loss Functions](#loss-functions)
  - [Initializers](#initializers)
  - [NeuralNetwork](#neuralnetwork)
  - [Optimizers](#optimizers)
  - [Training: Epoch & Online Learning](#training-epoch--online-learning)
  - [Data Handlers](#data-handlers)
- [Checkpointing & Safetensors Interoperability](#checkpointing--safetensors-interoperability)
- [Testing & Numerical Verification](#testing--numerical-verification)
- [Roadmap](#roadmap)

---

## Getting Started

### Building with Nix (Recommended)

NNet ships a Nix flake ([flake.nix](./flake.nix) + [package.nix](./package.nix)) pinning Clang 21 (`clangStdenv`), CMake, Eigen 3.4, `nlohmann/json`, GoogleTest, and `treefmt-nix` (`clang-format` + `nixfmt`) with no git submodules or Boost dependency.

```bash
# Build libraries, examples, and run the full GoogleTest/CTest suite
nix build

# Run all flake checks (build + tests + formatting verification)
nix flake check

# Enter the C++20 development shell
nix develop

# Format all C++ and Nix files
nix fmt

# Run the standalone synthetic regression example
./result/bin/nnet-regression --synthetic
```

### Building with CMake

Outside Nix, you need:
- A C++20 compiler (Clang or GCC)
- CMake >= 3.20
- Eigen >= 3.4
- `nlohmann/json` >= 3.11
- GoogleTest (when `NNET_BUILD_TESTS=ON`, the default)

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

---

## Architecture & API

All library symbols live in `namespace nnet` (with utilities in `nnet::utils` and low-level Safetensors I/O in `nnet::safetensors`). Complete end-to-end usage is shown in [tests/regression/regression-test.cpp](./tests/regression/regression-test.cpp) and [tests/mnist/mnist-test.cpp](./tests/mnist/mnist-test.cpp).

### Numeric Traits & C++20 Concepts

Precision and linear-algebra types are selected via `NumericTraits<T>` ([source/utils/numeric-traits.hpp](./source/utils/numeric-traits.hpp)), constrained by the `FloatingScalar` and `NumericTraitsLike` concepts in [source/utils/concepts.hpp](./source/utils/concepts.hpp):

```cpp
using Traits = nnet::DoubleTraits; // or nnet::FloatTraits / nnet::NumericTraits<double>
```

Compile-time policies are explicitly checked with C++20 concepts (`ActivationPolicy`, `LossPolicy`, `WeightInitializer`, `RandomEngineLike`) and `static_assert`ed on every built-in policy.

### Layers & Uniform Parameter Views

All layers inherit `nnet::BaseLayer<NumericTraitsType>` ([source/nnet/layers/base-layer.hpp](./source/nnet/layers/base-layer.hpp)) and operate on column-major Eigen batches of shape `(numFeatures x batchSize)`:

- `predict(input) const` — stateless batched inference (does not mutate caches).
- `forward(input)` — batched forward pass caching quantities required for backpropagation.
- `backward(upstreamDelta)` — computes input sensitivity and accumulates parameter gradients.
- `parameters()` / `constParameters()` — returns zero-copy `ParameterView` descriptors ([source/nnet/layers/parameter-view.hpp](./source/nnet/layers/parameter-view.hpp)) tagged with `ParamKind` (`WEIGHT`, `BIAS`, `ACTIVATION_PARAM`), so optimizers, initializers, and checkpointing operate uniformly without downcasting layers.

#### Fully Connected Layer

`nnet::FullyConnectedLayer<Traits>` ([source/nnet/layers/fully-connected-layer.hpp](./source/nnet/layers/fully-connected-layer.hpp)) computes $Y = W X + b$ with separate weight matrix $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ and bias vector $b \in \mathbb{R}^{d_{\text{out}}}$ (matching PyTorch's `nn.Linear` layout and ensuring weight decay skips biases).

```cpp
net.emplaceLayer<nnet::FullyConnectedLayer<Traits>>(784, 300, nnet::LayerType::INPUT);
```

### Activation Layers

`nnet::ActivationLayer<Traits, ActFun>` ([source/nnet/layers/activation-layer.hpp](./source/nnet/layers/activation-layer.hpp)) wraps any `ActivationPolicy`-compliant functor. Built-in activations:

| Activation | Class | Notes |
|---|---|---|
| Identity | `IdentityActivation` | $f(x) = x$ |
| Logistic (Sigmoid) | `LogisticActivation` | Overflow-safe piecewise evaluation |
| Hyperbolic Tangent | `TanHActivation` | $\tanh(x)$ |
| ArcTan | `ArcTanActivation` | $\arctan(x)$ |
| ReLU | `ReLUActivation` | Vectorized, exact input-sign backward mask |
| LeakyReLU | `LeakyReLUActivation(alpha)` | Fixed negative slope $\alpha \ge 0$ (default `0.01`) |
| PReLU | `PReLUActivation(alpha)` | **Trainable** negative slope $\alpha$ exposed via `ParameterView` |
| ELU | `ELUActivation(alpha)` | Overflow-safe negative branch, $\alpha \ge 0$ (default `1.0`) |
| GELU | `GELUActivation` | Exact $\frac{1}{2}x(1 + \operatorname{erf}(x/\sqrt{2}))$ and derivative |
| SoftMax | `SoftMaxActivation` | Max-shifted stable forward + $O(d \cdot B)$ VJP |
| LogSoftMax | `LogSoftMaxActivation` | Max-shifted stable forward + general exact VJP |

### Loss Functions

All loss policies ([source/nnet/loss/loss-function.hpp](./source/nnet/loss/loss-function.hpp)) satisfy `LossPolicy` and return the exact mean loss over a batch together with its exact derivative $\partial L / \partial Y$:

- `MSELoss`: $\frac{1}{2B}\|Y - T\|_F^2$
- `BinaryCrossEntropyLoss`: $-\frac{1}{B}\sum [T \log p + (1 - T)\log(1 - p)]$ (clamped away from 0 and 1)
- `CrossEntropyLoss`: $-\frac{1}{B}\sum T \log p$ (clamped away from 0)
- `LogCrossEntropyLoss`: $-\frac{1}{B}\sum T \odot Y$ (for `LogSoftMax` log-probabilities)

### Initializers

Weight initializers ([source/nnet/initializers/weight-initializer.hpp](./source/nnet/initializers/weight-initializer.hpp)) support both entropy-seeded and deterministic `uint64_t` seed construction:

- `GaussInitializer(seed, mean, stdDev)` — $\mathcal{N}(\mu, \sigma^2)$
- `GlorotInitializer(seed)` — Xavier normal, $\mathcal{N}\!\left(0,\, \sqrt{2 / (n_{\text{in}} + n_{\text{out}})}^2\right)$
- `HeInitializer(seed)` — Kaiming normal, $\mathcal{N}\!\left(0,\, \sqrt{2 / n_{\text{in}}}^2\right)$
- `ZeroInitializer` — all zeros (useful for deterministic tests)

Calling `net.initialize(initializer)` initializes `WEIGHT` parameters via the initializer, zeroes `BIAS` vectors, and preserves `ACTIVATION_PARAM` defaults (such as `PReLU`'s initial $\alpha$).

### NeuralNetwork

`nnet::NeuralNetwork<Traits>` ([source/nnet/networks/neural-network.hpp](./source/nnet/networks/neural-network.hpp)) uniquely owns its layers, strictly validates adjacent layer dimensions on `addLayer`/`emplaceLayer`, and supports direct stateless inference without needing a trainer or optimizer:

```cpp
using Traits = nnet::DoubleTraits;

nnet::NeuralNetwork<Traits> net;
net.emplaceLayer<nnet::FullyConnectedLayer<Traits>>(2, 16, nnet::LayerType::INPUT);
net.emplaceLayer<nnet::ActivationLayer<Traits, nnet::ReLUActivation>>(16);
net.emplaceLayer<nnet::FullyConnectedLayer<Traits>>(16, 3, nnet::LayerType::OUTPUT);
net.emplaceLayer<nnet::ActivationLayer<Traits, nnet::LogSoftMaxActivation>>(3);

nnet::HeInitializer<Traits> init(42ULL);
net.initialize(init);

// Stateless inference works on either a single VectorXd or a batched MatrixXd
Traits::VectorXType singlePred = net.predict(sampleVec);
Traits::MatrixXType batchPred  = net.predict(batchMat);
```

### Optimizers

All optimizers inherit `nnet::BaseOptimizer<Traits>` ([source/nnet/optimizers/base-optimizer.hpp](./source/nnet/optimizers/base-optimizer.hpp), [source/nnet/optimizers/optimizers.hpp](./source/nnet/optimizers/optimizers.hpp)), key internal state buffers by canonical parameter name (`"layer.0.weight"`, `"layer.0.bias"`, ...), and support `stateDict()` / `loadStateDict()` for checkpointing:

- `SGDOptimizer(lr, weightDecay)` — SGD with optional L2 weight decay (`WEIGHT` params only)
- `MomentumOptimizer(lr, momentum, weightDecay)` — Polyak momentum
- `NesterovMomentumOptimizer(lr, momentum, weightDecay)` — Sutskever/Goodfellow NAG with RAII `StepScope` rollback on exceptions
- `AdaGradOptimizer(lr, eps)` — Adaptive per-parameter gradient accumulation
- `RMSPropOptimizer(lr, decayRate, eps)` — Exponentially decaying squared-gradient scaling
- `RMSPropNestMomOptimizer(lr, momentum, decayRate, eps)` — RMSProp with exception-safe Nesterov lookahead
- `AdamOptimizer(lr, beta1, beta2, eps, weightDecay)` — Bias-corrected Adam, or **AdamW** with decoupled weight decay when `weightDecay > 0`

### Training: Epoch & Online Learning

`nnet::NetworkTrainer<Traits, LossFun>` ([source/nnet/networks/network-trainer.hpp](./source/nnet/networks/network-trainer.hpp)) is decoupled from data handlers, file I/O, and console output, supporting both epoch loops and incremental online updates:

```cpp
nnet::AdamOptimizer<Traits> opt(0.01);
nnet::NetworkTrainer<Traits, nnet::MSELoss> trainer(net, opt);

// Online / incremental learning on newly arriving batches or single samples
double batchLoss  = trainer.trainBatch(xBatch, yBatch);
double sampleLoss = trainer.trainSample(xVec, yVec);

// Full shuffled epoch with exact sample-weighted mean loss and optional progress callback
std::mt19937 rng(42U);
double epochLoss = trainer.trainEpoch(dataset, /*batchSize=*/32, rng);
```

### Data Handlers

- `RegressionDataHandler<Traits>(inputDim, targetDim)` ([source/nnet/data-handlers/data-handlers.hpp](./source/nnet/data-handlers/data-handlers.hpp)) — loads delimited training and optional testing splits with comment/blank skipping and column-count validation.
- `MNISTDataHandler<Traits>` — endian-safe IDX3/IDX1 binary parser with bounds validation and `[0, 1]` pixel normalization enabled by default.

---

## Checkpointing & Safetensors Interoperability

NNet replaces Boost.Serialization with a spec-compliant **Safetensors** implementation ([source/nnet/serialization/safetensors.hpp](./source/nnet/serialization/safetensors.hpp), [source/nnet/serialization/checkpoint.hpp](./source/nnet/serialization/checkpoint.hpp)) and an extensible `LayerFactory` ([source/nnet/serialization/layer-factory.hpp](./source/nnet/serialization/layer-factory.hpp)) storing an 8-byte little-endian header length, UTF-8 JSON tensor index + `__metadata__`, and contiguous row-major IEEE-754 little-endian tensor bytes (`F32` or `F64`).

1. **Inference Model Checkpoints** (declarative architecture + named weights/biases/activation params):
   ```cpp
   nnet::saveModel(net, "model.safetensors");
   auto loaded = nnet::loadModel<Traits>("model.safetensors");
   auto pred = loaded.predict(x);
   ```

2. **Full Training Checkpoints** (model architecture + weights **plus** optimizer velocities, adaptive moments, and step counter for seamless resumable or online learning):
   ```cpp
   nnet::saveCheckpoint(net, opt, "checkpoint.safetensors", {{"epoch", "10"}});

   nnet::AdamOptimizer<Traits> resumedOpt(0.001);
   auto resumedNet = nnet::loadCheckpointModel<Traits>("checkpoint.safetensors", resumedOpt);
   ```

3. **Python / PyTorch Interoperability:** Saved files follow the standard Safetensors format and PyTorch `[out_features, in_features]` row-major tensor layout, so they can be inspected or loaded directly from Python:
   ```python
   from safetensors import safe_open
   with safe_open("model.safetensors", framework="numpy") as f:
       print(f.metadata())
       w0 = f.get_tensor("layer.0.weight")  # shape: (out_features, in_features)
   ```

---

## Testing & Numerical Verification

The GoogleTest suite under [tests/gtest/](./tests/gtest) runs 38 tests via `ctest` and `nix flake check`:

- [test_activations.cpp](./tests/gtest/test_activations.cpp) — central finite-difference VJP checks for all 11 activations, `PReLU` $\partial L / \partial \alpha$ gradient check, and extreme-value overflow stability.
- [test_losses.cpp](./tests/gtest/test_losses.cpp) — finite-difference gradient checks and boundary-clamping safety for all 4 loss functions.
- [test_layers_and_init.cpp](./tests/gtest/test_layers_and_init.cpp) — `FullyConnectedLayer` and deep multi-layer end-to-end finite-difference checks over all parameters and inputs, plus Glorot/He statistical variance verification.
- [test_optimizers.cpp](./tests/gtest/test_optimizers.cpp) — exact 2-step analytical checks for all 7 optimizers, AdamW bias exclusion, and Nesterov RAII exception rollback.
- [test_training_and_convergence.cpp](./tests/gtest/test_training_and_convergence.cpp) — deterministic linear regression, XOR, 3-class `ReLU` + `LogSoftMax`, trainable `PReLU` slope recovery, exact epoch averaging, online `trainSample`, and `ProgressBar` safety.
- [test_safetensors.cpp](./tests/gtest/test_safetensors.cpp) — raw Safetensors wire-format byte check, `F32`/`F64` round-trips, bitwise-identical mid-training resume for AdamW & Nesterov, and corrupt-file rejection.
- [test_data_handlers.cpp](./tests/gtest/test_data_handlers.cpp) — CSV regression and synthetic MNIST IDX3/IDX1 binary parsing tests.

---

## Roadmap

- Completed in v2.0:
  - ~~Modernize to C++20 concepts, batched Eigen operations, and `ParameterView`~~
  - ~~Reproducible Nix flake (`flake.nix` + `package.nix`) and target-based CMake~~
  - ~~Safetensors model and stateful optimizer checkpointing (resumable / online training)~~
  - ~~Adam / AdamW and bias-excluded weight regularization~~
  - ~~Comprehensive exception handling and numerical finite-difference test suite~~
- Planned:
  - Additional layers: Dropout, LayerNorm, BatchNorm, Conv2D
  - Learning-rate schedulers (cosine annealing, warmup, step decay)
  - Sequence / generative architectures (RNN/LSTM, Autoencoders, Attention)
  - Parallel / GPU backend acceleration (OpenMP / CUDA)
  - Evaluation utilities (confusion matrix, learning-curve export)
