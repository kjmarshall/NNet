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
  - [Learning-Rate Schedulers & Gradient Clipping](#learning-rate-schedulers--gradient-clipping)
  - [Training: Epoch & Online Learning](#training-epoch--online-learning)
  - [Evaluation Metrics, Validation Splits & Early Stopping](#evaluation-metrics-validation-splits--early-stopping)
  - [Data Handlers & Feature Standardization](#data-handlers--feature-standardization)
  - [Arbitrary-Rank Tensor Engine (`Tensor<T>`)](#arbitrary-rank-tensor-engine-tensort)
  - [Dynamic Autograd Engine (`nnet::autograd`)](#dynamic-autograd-engine-nnetautograd)
- [Checkpointing & Safetensors Interoperability](#checkpointing--safetensors-interoperability)
- [Benchmarks](#benchmarks)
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

# Run the standalone synthetic regression, tabular, and SIREN 2D field examples
./result/bin/nnet-regression --synthetic
./result/bin/nnet-tabular --synthetic
./result/bin/nnet-siren /tmp/siren_best.safetensors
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

All library symbols live in `namespace nnet` (with utilities in `nnet::utils` and low-level Safetensors I/O in `nnet::safetensors`). Complete end-to-end usage is shown in [tests/regression/regression-test.cpp](./tests/regression/regression-test.cpp), [tests/mnist/mnist-test.cpp](./tests/mnist/mnist-test.cpp), [tests/benchmarks/tabular-benchmark.cpp](./tests/benchmarks/tabular-benchmark.cpp), and [tests/siren/siren-test.cpp](./tests/siren/siren-test.cpp).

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
- `parameters()` / `constParameters()` — returns zero-copy `ParameterView` descriptors ([source/nnet/layers/parameter-view.hpp](./source/nnet/layers/parameter-view.hpp)) tagged with `ParamKind` (`WEIGHT`, `BIAS`, `ACTIVATION_PARAM`, `NORM_PARAM`), so optimizers, initializers, and checkpointing operate uniformly without downcasting layers.
- `buffers()` / `constBuffers()` — returns zero-copy `BufferView` descriptors for non-trainable persistent state (e.g., `BatchNorm1dLayer` `running_mean` and `running_var`), automatically persisted in Safetensors checkpoints and `EarlyStopping` snapshots.

#### Fully Connected, Normalization, Dropout & Residual Layers

- `nnet::FullyConnectedLayer<Traits>` ([source/nnet/layers/fully-connected-layer.hpp](./source/nnet/layers/fully-connected-layer.hpp)) — computes $Y = W X + b$ with separate weight matrix $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ and bias vector $b \in \mathbb{R}^{d_{\text{out}}}$ (matching PyTorch's `nn.Linear` layout and ensuring weight decay skips biases).
- `nnet::LayerNormLayer<Traits>(numFeatures, eps)` ([source/nnet/layers/normalization-layer.hpp](./source/nnet/layers/normalization-layer.hpp)) — per-sample feature normalization with learnable $\gamma, \beta$ (`ParamKind::NORM_PARAM`, excluded from weight decay). Works at any batch size including `batchSize = 1` online learning.
- `nnet::BatchNorm1dLayer<Traits>(numFeatures, eps, momentum)` ([source/nnet/layers/normalization-layer.hpp](./source/nnet/layers/normalization-layer.hpp)) — per-feature batch normalization updating `running_mean` and Bessel-corrected `running_var` buffers during `forward()` (`batchSize >= 2`) and normalizing with running buffers during stateless `predict()` (`batchSize >= 1`, no global train/eval toggle needed).
- `nnet::DropoutLayer<Traits>(numFeatures, dropProb, seed)` ([source/nnet/layers/dropout-layer.hpp](./source/nnet/layers/dropout-layer.hpp)) — inverted dropout scaling by $1/(1 - p)$ in `forward()`/`backward()` and deterministic identity pass in `predict()`.
- `nnet::ResidualBlock<Traits>(blockLayers, shortcut)` ([source/nnet/layers/residual-block.hpp](./source/nnet/layers/residual-block.hpp)) — wraps an owned sequence $F(x)$ and outputs $\text{shortcut}(x) + F(x)$ with an identity shortcut when dimensions match or an automatic learnable `FullyConnectedLayer` projection shortcut when dimensions differ, exposing nested parameters and buffers recursively (`block.<i>.*`, `shortcut.*`).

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
| SiLU (Swish) | `SiLUActivation` | Smooth $x \cdot \sigma(x)$ with overflow- and cancellation-safe VJP |
| Sin (SIREN) | `SinActivation(omega0)` | Periodic $\sin(\omega_0 x)$ for implicit fields & scientific ML |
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
- `SirenInitializer(seed, omega0, mode, c)` — SIREN uniform initialization: $\mathcal{U}(-1/n_{\text{in}}, 1/n_{\text{in}})$ for the first layer and $\mathcal{U}(-\sqrt{c/n_{\text{in}}}/\omega_0, \sqrt{c/n_{\text{in}}}/\omega_0)$ ($c = 6$) for hidden/output layers (`SirenLayerMode::AUTO` transitions automatically across `net.initialize(...)`)
- `ZeroInitializer` — all zeros (useful for deterministic tests)

Calling `net.initialize(initializer)` initializes `WEIGHT` parameters via the initializer, zeroes `BIAS` vectors, and preserves `ACTIVATION_PARAM` and `NORM_PARAM` defaults (such as `PReLU`'s initial $\alpha$, or a normalization layer's $\gamma = 1$ / $\beta = 0$).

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

### Learning-Rate Schedulers & Gradient Clipping

Composable learning-rate schedulers ([source/nnet/optimizers/lr-scheduler.hpp](./source/nnet/optimizers/lr-scheduler.hpp)) operate polymorphically on `BaseOptimizer<Traits>` and serialize state cleanly via `metadata()` / `loadMetadata()`:

- `StepLR(optimizer, stepSize, gamma)` — decays LR by `gamma` every `stepSize` steps/epochs.
- `ExponentialLR(optimizer, gamma)` — exponential decay $\eta_t = \eta_0 \gamma^t$.
- `CosineAnnealingLR(optimizer, tMax, etaMin)` — cosine decay from $\eta_0$ to $\eta_{\min}$ over `tMax` steps (clamped at $\eta_{\min}$ thereafter).
- `WarmupScheduler(optimizer, warmupSteps, afterWarmup, startFactor)` — linear ramp from `startFactor * baseLr` to `baseLr` over `warmupSteps`, then delegates seamlessly to any wrapped `BaseStepScheduler`.
- `ReduceLROnPlateau(optimizer, factor, patience, minDelta, minLr, cooldown)` — metric-driven decay (`step(valLoss)`) when validation loss stalls.

Gradient clipping ([source/nnet/optimizers/grad-clipping.hpp](./source/nnet/optimizers/grad-clipping.hpp)) operates directly over `network.namedParameters()` and plugs into `NetworkTrainer` via `setPostBackwardHook(...)`:

- `computeGradNorm(network)` — overflow-safe scaled global $\ell_2$ gradient norm.
- `clipGradNorm(network, maxNorm)` — rescales all gradients uniformly when $\|\mathbf{g}\|_2 > \text{maxNorm}$ (preserving direction) and returns the pre-clip norm.
- `clipGradValue(network, maxAbs)` — clamps each gradient entry to $[-\text{maxAbs}, \text{maxAbs}]$.

```cpp
nnet::AdamOptimizer<Traits> opt(3e-3);
nnet::WarmupScheduler<Traits> sched(
    opt, 10, std::make_unique<nnet::CosineAnnealingLR<Traits>>(opt, 90, 1e-5), 0.1);
nnet::NetworkTrainer<Traits, nnet::MSELoss> trainer(net, opt);
trainer.setPostBackwardHook([](nnet::NeuralNetwork<Traits>& n) {
    (void)nnet::clipGradNorm(n, 5.0);
});
```

### Training: Epoch & Online Learning

`nnet::NetworkTrainer<Traits, LossFun>` ([source/nnet/networks/network-trainer.hpp](./source/nnet/networks/network-trainer.hpp)) is decoupled from data handlers, file I/O, and console output, supporting both epoch loops and incremental online updates (plus optional `setPostBackwardHook` for gradient clipping):

```cpp
nnet::AdamOptimizer<Traits> opt(0.01);
nnet::NetworkTrainer<Traits, nnet::MSELoss> trainer(net, opt);

// Online / incremental learning on newly arriving batches or single samples
double batchLoss  = trainer.trainBatch(xBatch, yBatch);
double sampleLoss = trainer.trainSample(xVec, yVec);

// Full shuffled epoch with exact sample-weighted mean loss, optional callback, and dropLast
std::mt19937 rng(42U);
double epochLoss = trainer.trainEpoch(dataset, /*batchSize=*/32, rng, /*onBatch=*/{}, /*dropLast=*/true);
```

### Evaluation Metrics, Validation Splits & Early Stopping

- **Metrics** ([source/nnet/evaluation/metrics.hpp](./source/nnet/evaluation/metrics.hpp)): Eigen-expression-friendly `accuracy`, `confusionMatrix` (rows = true class, cols = predicted class; works for both multiclass and binary), `r2Score`, `mae`, `rmse`, and `packDataset`.
- **Train/Validation Split** ([source/nnet/data-handlers/dataset-split.hpp](./source/nnet/data-handlers/dataset-split.hpp)): Seeded deterministic `trainValidationSplit` and `trainValidationSplitIndices`.
- **Early Stopping** ([source/nnet/evaluation/early-stopping.hpp](./source/nnet/evaluation/early-stopping.hpp)): `EarlyStopping<Traits>(patience, minDelta, checkpointPath)` captures best weights and non-trainable buffers in memory, optionally writes the best Safetensors model or full training checkpoint to disk, and restores best weights and buffers via `restoreBestWeights(net)`.

### Data Handlers & Feature Standardization

- `RegressionDataHandler<Traits>(inputDim, targetDim)` ([source/nnet/data-handlers/data-handlers.hpp](./source/nnet/data-handlers/data-handlers.hpp)) — loads delimited training and optional testing splits with optional header skipping (`skipHeader`), comment/blank skipping, column-count validation, and strict finite-number parsing.
- `MNISTDataHandler<Traits>` — endian-safe IDX3/IDX1 binary parser (works drop-in for MNIST and Fashion-MNIST) with bounds validation and `[0, 1]` pixel normalization enabled by default.
- `StandardScaler<Traits>` ([source/nnet/data-handlers/standard-scaler.hpp](./source/nnet/data-handlers/standard-scaler.hpp)) — per-feature z-score standardization (`fit`, `transform`, `inverseTransform`, `fitInputs`/`transformInputs`/`fitTargets`/`transformTargets`, zero-variance safety, and JSON `toJson()`/`fromJson()` serialization for Safetensors metadata).

### Arbitrary-Rank Tensor Engine (`Tensor<T>`)

Alongside the rank-2 `BaseLayer` stack, NNet provides a row-major, Eigen-backed N-D tensor core (0-D scalars through arbitrary rank) as the foundation for Phase 5 dynamic autograd and scientific-ML / spatial operators:

- **Core container & views** ([source/nnet/tensor/tensor.hpp](./source/nnet/tensor/tensor.hpp)): `nnet::Tensor<T>` backed by shared `TensorStorage<T>` (`std::shared_ptr`) with `shape`, signed `strides`, and `offset`. Supports zero-copy `view`, `reshape` (with `-1` inference), `permute`, `transpose`, `matrixTranspose`, `squeeze`, `unsqueeze`, `slice` (start/stop/step including negative reversal), `select`, NumPy-style `broadcastTo`, `contiguous`, `clone`, and Eigen interop (`fromEigen`, `toEigenMatrix`, `toEigenVector`).
- **Eigen-backed ops** ([source/nnet/tensor/tensor-ops.hpp](./source/nnet/tensor/tensor-ops.hpp)): broadcasted elementwise arithmetic and unary activations (`sigmoid`, `relu`, `silu`, `gelu`, `clamp`, ...), arbitrary-axis and multi-axis reductions (`sum`, `mean`, `max`, `min`, `var`, `stdDev`, `argmax`), axis-generalized numerically stable `softmax` / `logSoftmax`, broadcasted N-D batched `matmul` (zero-copy row- and column-major Eigen GEMM), `concat`, and `stack`.
- **General Einstein summation** ([source/nnet/tensor/einsum.hpp](./source/nnet/tensor/einsum.hpp)): `nnet::einsum(equation, operands...)` supporting explicit (`"bhqd,bhkd->bhqk"`), implicit (`"ij,jk"`), ellipsis broadcasting (`"...ij,...jk->...ik"`), repeated indices (trace/diagonal), and multi-operand contractions lowered to Eigen GEMM (covering multi-head attention as well as higher-order rank 3–6 scientific/geometry contractions).
- **Spatial unfolding & adjoint** ([source/nnet/tensor/im2col.hpp](./source/nnet/tensor/im2col.hpp)): `im2col` / `col2im` for 4-D NCHW tensors `[N, C, H, W]` with configurable kernel, stride, padding, and dilation.
- **Native N-D Safetensors** ([source/nnet/serialization/safetensors.hpp](./source/nnet/serialization/safetensors.hpp)): `nnet::safetensors::packTensor` and `unpackTensor<T>` serialize 0-D through N-D tensors directly in little-endian row-major Safetensors format.

```cpp
auto q = nnet::Tensor<double>::ones({2, 4, 8, 16});
auto k = nnet::Tensor<double>::ones({2, 4, 8, 16});
auto attnScores = nnet::softmax(nnet::einsum("bhqd,bhkd->bhqk", q, k) / 4.0, /*axis=*/-1);
```

### Dynamic Autograd Engine (`nnet::autograd`)

Layered directly on top of `Tensor<T>` (keeping `Tensor<T>` pure numeric), `nnet::autograd` provides a dynamic reverse-mode automatic differentiation DAG supporting arbitrary branching/merging graphs, higher-order derivatives, and custom VJP/adjoint nodes:

- **Graph nodes, custom VJP & reverse pass** ([source/nnet/autograd/variable.hpp](./source/nnet/autograd/variable.hpp)): `autograd::Variable<T>` wraps `Tensor<T>` with reference-semantic graph nodes (`GradFn<T>`), standalone `applyCustomOp` VJP registration, in-place mutation version checking + copy-on-write `mutableData()`, iterative reverse topological sort (`backward()` and non-mutating functional `autograd::grad(...)`), thread-local RAII `NoGradGuard` / `EnableGradGuard`, and cycle-free higher-order differentiation (`createGraph = true`).
- **Differentiable ops** ([source/nnet/autograd/autograd-ops.hpp](./source/nnet/autograd/autograd-ops.hpp)): broadcasted arithmetic (`reduceToShape`), unary math and smooth activations (`sin`, `cos`, `exp`, `log`, `tanh`, `sigmoid`, `erf`, `relu`, `silu`, `gelu`, `clamp`, `pow`), views and structural ops (`reshape`, `view`, `flatten`, `permute`, `transpose`, `slice`, `select`, `squeeze`, `unsqueeze`, `broadcastTo`, `concat`, `stack`), arbitrary/multi-axis reductions (`sum`, `mean`, `max`, `min`, `var`, `stdDev`), axis `softmax` / `logSoftmax`, batched `matmul`, differentiable `einsum`, and dual `im2col` / `col2im`.
- **Built-in fused & implicit adjoints** ([source/nnet/autograd/custom-op.hpp](./source/nnet/autograd/custom-op.hpp)): fused `logSoftmaxCrossEntropy` and implicit dense linear-system adjoint `linearSolve(A, b)` (supporting both first- and second-order differentiation without differentiating through LU factorization steps, with pivot/`rcond` singularity detection).
- **Automated gradient verification** ([source/nnet/autograd/grad-check.hpp](./source/nnet/autograd/grad-check.hpp)): `gradCheck` and second-order `gradGradCheck` central finite-difference harnesses.

```cpp
namespace ag = nnet::autograd;
auto x = ag::Variable<double>::scalar(0.6, /*requiresGrad=*/true);
auto f = ag::sin(2.0 * x) + ag::exp(0.5 * x);
auto df  = ag::grad(f, x, {}, /*createGraph=*/true);
auto d2f = ag::grad(df, x); // exact second derivative via createGraph = true
```

---

## Checkpointing & Safetensors Interoperability

NNet replaces Boost.Serialization with a spec-compliant **Safetensors** implementation ([source/nnet/serialization/safetensors.hpp](./source/nnet/serialization/safetensors.hpp), [source/nnet/serialization/checkpoint.hpp](./source/nnet/serialization/checkpoint.hpp)) and an extensible `LayerFactory` ([source/nnet/serialization/layer-factory.hpp](./source/nnet/serialization/layer-factory.hpp)) storing an 8-byte little-endian header length, UTF-8 JSON tensor index + `__metadata__`, and contiguous row-major IEEE-754 little-endian tensor bytes (`F32` or `F64`).

1. **Inference Model Checkpoints** (declarative architecture + named weights/biases/activation params and non-trainable state buffers such as `BatchNorm1d` running statistics):
   ```cpp
   nnet::saveModel(net, "model.safetensors");
   auto loaded = nnet::loadModel<Traits>("model.safetensors");
   auto pred = loaded.predict(x);
   ```

2. **Full Training Checkpoints** (model architecture + weights **plus** optimizer velocities, adaptive moments, step counter, and optional learning-rate scheduler metadata for seamless resumable or online learning):
   ```cpp
   nnet::saveCheckpoint(net, opt, sched, "checkpoint.safetensors", {{"epoch", "10"}});

   nnet::AdamOptimizer<Traits> resumedOpt(0.001);
   nnet::CosineAnnealingLR<Traits> resumedSched(resumedOpt, 100, 1e-5);
   auto resumedNet = nnet::loadCheckpointModel<Traits>("checkpoint.safetensors", resumedOpt, resumedSched);
   ```

3. **Python / PyTorch Interoperability:** Saved files follow the standard Safetensors format and PyTorch `[out_features, in_features]` row-major tensor layout, so they can be inspected or loaded directly from Python:
   ```python
   from safetensors import safe_open
   with safe_open("model.safetensors", framework="numpy") as f:
       print(f.metadata())
       w0 = f.get_tensor("layer.0.weight")  # shape: (out_features, in_features)
   ```

---

## Benchmarks

End-to-end CPU (`double` precision, single-threaded Clang 21 Release) benchmarks exercising the full v2.0 + Phase 4 stack (`LayerNorm`, `BatchNorm1d`, `Dropout`, `ResidualBlock`, `SiLU`, SIREN `Sin`, `StandardScaler`, `AdamW`, `WarmupScheduler(CosineAnnealingLR)`, `clipGradNorm`, `EarlyStopping`, and Safetensors reload parity):

| Dataset | Task | Architecture & Loss | Held-Out Result |
|---|---|---|---|
| **Fashion-MNIST** (60k train / 10k test) | 10-class vision | ResNet-MLP (`784→256` + `LayerNorm`/`BatchNorm1d`/`Dropout(0.2)`/`SiLU`/`ResidualBlock`, `LogSoftMax` + `LogCrossEntropyLoss`, 15 epochs) | **89.94%** test accuracy (8994/10000; val 90.43%) |
| **Fashion-MNIST** (60k train / 10k test) | 10-class vision | Baseline 3-layer `ReLU` MLP (`784→300→100→10`, `LogSoftMax` + `LogCrossEntropyLoss`, 15 epochs) | **89.72%** test accuracy (8972/10000; val 90.20%) |
| **UCI Breast Cancer Wisconsin** (569 × 30) | Binary classification | Tabular ResNet (`StandardScaler` + `Logistic` + `BinaryCrossEntropyLoss`, `EarlyStopping`) | **98.25%** val accuracy (112/114), **F1 = 0.9737** (0.29 s) |
| **UCI NASA Airfoil Self-Noise** (1,503 × 5) | Physical regression | Tabular ResNet (`StandardScaler` inputs+targets + `MSELoss`, inverse-transformed to dB) | **$R^2 = 0.9434$**, **RMSE = 1.59 dB**, **MAE = 1.13 dB** (4.09 s) |
| **2D High-Frequency Field** (`nnet-siren`) | Implicit representation | 3-layer SIREN (`SinActivation(12)` + `SirenInitializer`, `MSELoss`, `EarlyStopping`) | **$R^2 = 0.9962$**, **RMSE = 0.0357** (<1 s) |

Reproduce with the installed benchmark binaries (`nix build`):

```bash
# Fashion-MNIST (IDX3/IDX1 directory)
./result/bin/nnet-mnist /path/to/fashion-mnist --arch resnet --epochs 15

# Tabular CSV regression (e.g. UCI NASA Airfoil Self-Noise)
./result/bin/nnet-tabular --task regression --csv airfoil_self_noise.csv --inputs 5 --targets 1 --header --epochs 150

# Tabular CSV binary classification (e.g. UCI Breast Cancer Wisconsin)
./result/bin/nnet-tabular --task binary --csv breast_cancer.csv --inputs 30 --targets 1 --header --epochs 100 --dropout 0.2

# Self-contained synthetic benchmarks (no external files required)
./result/bin/nnet-tabular --synthetic
./result/bin/nnet-siren /tmp/siren_best.safetensors
```

---

## Testing & Numerical Verification

The GoogleTest suite under [tests/gtest/](./tests/gtest) runs 77 tests via `ctest` and `nix flake check`:

- [test_activations.cpp](./tests/gtest/test_activations.cpp) — central finite-difference VJP checks for all 13 activations (including `SiLU` and `Sin`/SIREN), `PReLU` $\partial L / \partial \alpha$ gradient check, and extreme-value overflow stability.
- [test_autograd.cpp](./tests/gtest/test_autograd.cpp) — diamond DAGs, shared weights, `NoGradGuard`, deep 2,000-node topological sort, automated central finite-difference `gradCheck` over all ops/`einsum`/`im2col`/`col2im`, custom VJPs (fused `logSoftmaxCrossEntropy` + implicit `linearSolve` adjoint), 2-D PDE Laplacian, 2nd-order `gradGradCheck` (including 2nd-order implicit linear solve), and adversarial version-counter / copy-on-write / `NaN`-propagation / `pow(0, ...)` / singular-solve safety tests.
- [test_losses.cpp](./tests/gtest/test_losses.cpp) — finite-difference gradient checks and boundary-clamping safety for all 4 loss functions.
- [test_layers_and_init.cpp](./tests/gtest/test_layers_and_init.cpp) — `FullyConnectedLayer` and deep multi-layer end-to-end finite-difference checks over all parameters and inputs, plus Glorot, He, and SIREN initializer variance/bound verification.
- [test_norm_dropout_residual.cpp](./tests/gtest/test_norm_dropout_residual.cpp) — central finite-difference checks for `LayerNormLayer` (including `batchSize = 1`), `BatchNorm1dLayer` (plus EMA running stats and `predict()`), `DropoutLayer` expected-value/mask/identity checks, `ResidualBlock` (identity & projection shortcuts + nested buffers), Safetensors buffer round-trip & strong exception safety, and deep ResNet convergence.
- [test_optimizers.cpp](./tests/gtest/test_optimizers.cpp) — exact 2-step analytical checks for all 7 optimizers, AdamW bias exclusion, and Nesterov RAII exception rollback.
- [test_schedulers_and_clipping.cpp](./tests/gtest/test_schedulers_and_clipping.cpp) — exact LR trajectories for `StepLR`, `ExponentialLR`, `CosineAnnealingLR`, `WarmupScheduler` composition, and `ReduceLROnPlateau` (plus metadata resume parity), overflow-safe `clipGradNorm`, `clipGradValue`, and `NetworkTrainer` post-backward hook exception safety.
- [test_evaluation_and_early_stopping.cpp](./tests/gtest/test_evaluation_and_early_stopping.cpp) — multiclass & binary `accuracy` / `confusionMatrix`, `r2Score` / `mae` / `rmse`, deterministic `trainValidationSplit`, `EarlyStopping` trigger/restore/best-checkpoint behavior, and end-to-end SIREN 2D field convergence.
- [test_training_and_convergence.cpp](./tests/gtest/test_training_and_convergence.cpp) — deterministic linear regression, XOR, 3-class `ReLU` + `LogSoftMax`, trainable `PReLU` slope recovery, exact epoch averaging (including `dropLast`), online `trainSample`, and `ProgressBar` safety.
- [test_safetensors.cpp](./tests/gtest/test_safetensors.cpp) — raw Safetensors wire-format byte check, `F32`/`F64` round-trips (including `SiLU` and `Sin` $\omega_0$), bitwise-identical mid-training resume for AdamW, Nesterov, and LR schedulers, strong exception safety, and corrupt-file rejection.
- [test_data_handlers.cpp](./tests/gtest/test_data_handlers.cpp) — CSV regression (including header skipping and NaN rejection), `StandardScaler` fit/transform/inverse/JSON tests, end-to-end binary classification with `BinaryCrossEntropyLoss`, and synthetic MNIST IDX3/IDX1 binary parsing tests.
- [test_tensor.cpp](./tests/gtest/test_tensor.cpp) — 0-D through 6-D `Tensor<T>` factories, zero-copy view/permute/slice/negative-step/broadcast aliasing, `view` vs. `reshape` stride compatibility, Eigen interop, and native N-D Safetensors wire round-trips.
- [test_tensor_ops_and_einsum.cpp](./tests/gtest/test_tensor_ops_and_einsum.cpp) — broadcasted arithmetic and activations, arbitrary-axis reductions and `softmax`/`logSoftmax` shift stability, batched `matmul`, GEMM-backed `einsum` (attention, ellipsis, rank-3 Stresslet, rank-4 elasticity, rank-6 M2L, 4-operand trivariate B-spline), and `im2col`/`col2im` Conv2D + exact inner-product adjoint identity.

---

## Roadmap

- Completed in v2.0 + Phase 4 ergonomics:
  - ~~Modernize to C++20 concepts, batched Eigen operations, and `ParameterView`~~
  - ~~Reproducible Nix flake (`flake.nix` + `package.nix`) and target-based CMake~~
  - ~~Safetensors model, optimizer, and LR-scheduler checkpointing (resumable / online training)~~
  - ~~Adam / AdamW, bias-excluded weight regularization, composable LR schedulers, and gradient clipping~~
  - ~~Evaluation metrics (`accuracy`, `confusionMatrix`, `r2Score`, `mae`, `rmse`), train/val split, `EarlyStopping`, and scientific-ML activations (`SiLU`, SIREN `Sin` + `SirenInitializer`)~~
  - ~~Normalization, regularization, and residual blocks: `LayerNormLayer`, `BatchNorm1dLayer` (with non-trainable `buffers()` persisted in Safetensors), `DropoutLayer`, and `ResidualBlock`~~
  - ~~Arbitrary-rank N-D `Tensor<T>` engine with zero-copy views, broadcasting, batched `matmul`, GEMM-backed `einsum`, `im2col`/`col2im`, and native N-D Safetensors (Phase 5A)~~
  - ~~Dynamic computation graph (DAG), reverse-mode autograd (`nnet::autograd`), `NoGradGuard`, custom VJP/implicit adjoint API (`logSoftmaxCrossEntropy`, `linearSolve`), higher-order differentiation (`createGraph = true`), and automated `gradCheck`/`gradGradCheck` (Phase 5B-1)~~
  - ~~Comprehensive exception handling and numerical finite-difference test suite~~
- Planned (see [docs/roadmap.md](./docs/roadmap.md)):
  - Composable `Module` layers (`Linear`, `LayerNorm`, `Conv2D`, `MultiHeadAttention`, `ResidualBlock`) and autograd optimizers over `Variable<T>` with native N-D Safetensors checkpoints (Phase 5B-2)
