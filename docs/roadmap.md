# NNet Roadmap & Architectural Evolution

This document records planned feature additions (Phase 4) and longer-term architectural directions (Phase 5: arbitrary-rank tensors and reverse-mode automatic differentiation), including applications to Boundary Element Methods (BEM), CAD, and computer graphics.

---

## Completed Baseline (v2.0 — Phases 1–3)

- Reproducible Nix flake (`flake.nix`, `package.nix`, Clang 21, `treefmt-nix`, `ctest` in `doCheck`) and target-based CMake (`>= 3.20`, C++20, Eigen 3.4, `nlohmann/json`, GoogleTest, zero Boost dependency).
- C++20 concepts (`FloatingScalar`, `NumericTraitsLike`, `ActivationPolicy`, `LossPolicy`, `WeightInitializer`, `RandomEngineLike`).
- Column-batched `(features x batch_size)` `BaseLayer`, separate weight & bias `FullyConnectedLayer`, 11 activations (including trainable `PReLU` and exact `GELU`), 4 losses, deterministic Glorot/He/Gauss initializers, 7 optimizers (including Adam/AdamW and exception-safe RAII Nesterov), incremental online + epoch `NetworkTrainer`, and Safetensors model + stateful optimizer checkpoints.
- 38-test GoogleTest suite covering central finite-difference gradient checks across all activations, losses, and multi-layer networks, statistical initializer checks, exact optimizer steps, strong exception safety, convergence, and bitwise-identical checkpoint resumption.

---

## Phase 4: Layers, Schedulers, Regularization & Spatial Ops

These additions fit cleanly onto the current v2.0 architecture (`BaseLayer`, `ParameterView`, stateless `predict()` vs. stateful `forward()`, and Safetensors checkpoints). Sections 4.1 (normalization, regularization & residual layers), 4.2 (learning-rate schedulers & gradient utilities), and 4.4 (evaluation diagnostics & scientific-ML activations) are **implemented**; 4.3 remains planned.

### 4.1 Normalization, Regularization & Residual Layers *(implemented)*
- **`LayerNormLayer`:** Per-sample feature normalization $\hat{x}_{ib} = (x_{ib} - \mu_b)/\sqrt{\sigma_b^2 + \varepsilon}$, $y_{ib} = \gamma_i \hat{x}_{ib} + \beta_i$. Exposes learnable $\gamma, \beta$ tagged so AdamW/SGD skip weight decay on them. Works identically for `batchSize = 1` (online learning) and requires no running stats.
- **`DropoutLayer(p)`:** Inverted dropout scaling by $1/(1 - p)$ during `forward()`/`backward()`, and a clean identity pass during stateless `predict()` (no global train/eval mode toggle needed).
- **`BatchNorm1dLayer`:** Per-feature batch normalization with learnable $\gamma, \beta$ plus exponential moving average `running_mean` and `running_var`. Introduces a **non-trainable state buffer** interface (`buffers()` / `constBuffers()`) on `BaseLayer` persisted in Safetensors alongside weights.
- **`ResidualBlock`:** Composes an inner layer sequence $F(x)$ and outputs $x + F(x)$ (with optional linear projection shortcut when dimensions differ).

### 4.2 Learning-Rate Schedulers & Gradient Utilities *(implemented)*
- **Schedulers (`source/nnet/optimizers/lr-scheduler.hpp`):**
  - `StepLR` and `ExponentialLR`
  - `CosineAnnealingLR`: $\eta_t = \eta_{\min} + \frac{1}{2}(\eta_{\max} - \eta_{\min})(1 + \cos(\pi t / T))$
  - `WarmupScheduler` combinator: linear ramp $0 \to \eta_{\text{base}}$ over $W$ steps, then delegates to any base scheduler
  - `ReduceLROnPlateau`: decays learning rate when validation loss stalls for `patience` epochs
  - Serializable metadata (`metadata()` / `loadMetadata()`) so schedules resume cleanly from Safetensors checkpoints.
- **Gradient Clipping:** Free functions `clipGradNorm(network, maxNorm)` and `clipGradValue(network, maxAbs)` operating directly over `network.namedParameters()`.

### 4.3 Pragmatic 2D Convolutional & Pooling Layers (on current `BaseLayer`) *(planned)*
- **`Conv2DLayer`, `MaxPool2DLayer`, `AvgPool2DLayer`:**
  - Keep `BaseLayer`'s `(flatFeatures x batchSize)` matrix boundary while storing `(C, H, W)` shape in each spatial layer's config.
  - Implement `Conv2D` via **`im2col` / `col2im` + Eigen GEMM**, giving fast BLAS-backed convolutions without rewriting core interfaces.
  - Store weights in Safetensors using standard 4D `[C_out, C_in, kH, kW]` shape and `[C_out]` bias shape for PyTorch interoperability.

### 4.4 Diagnostics & Scientific-ML Extras *(implemented)*
- Evaluation utilities: `accuracy`, `confusionMatrix`, `r2Score`, train/validation split helper, and early stopping callback.
- Additional smooth activations useful for scientific ML / PINNs / surrogates: `SiLUActivation` (Swish: $x \cdot \sigma(x)$) and `SinActivation` (SIREN).

---

## Phase 5: Arbitrary-Rank Tensors & Reverse-Mode Autodiff DAG

### Motivation & Current Architectural Limits
The v2.0 design assumes:
1. **Fixed rank-2 tensors (`features x batch_size`)** passing between layers. This works well for MLPs and `im2col` Conv2D, but becomes awkward for 3D volumetric grids (`[B, C, D, H, W]`), multi-head attention (`[B, H, T, D]`), point clouds / surface meshes (`[B, N, C]`), or multi-index physical tensors.
2. **Strictly sequential topology** (`Layer 0 -> Layer 1 -> ... -> Layer K`). Non-sequential graphs—ResNets with multi-input merges, U-Net skip connections, multi-head attention, GANs, Siamese networks, physics-informed losses with spatial derivatives, or custom implicit-solver nodes—require explicit DAG routing rather than a linear `std::vector<BaseLayer>`.

### Proposed 3-Layer Architecture
1. **N-D `Tensor<T>` Core *(implemented — Phase 5A)*:**
   - Contiguous shared buffer (`std::shared_ptr<TensorStorage<T>>`) + `shape`, signed `strides`, and `offset` supporting zero-copy `view`/`reshape`/`permute`/`slice`/`select` and NumPy-style `broadcastTo` ([source/nnet/tensor/tensor.hpp](../source/nnet/tensor/tensor.hpp)).
   - Core primitives backed by Eigen/BLAS: broadcasted elementwise ops, arbitrary-axis & multi-axis reductions, batched `matmul` (zero-copy row- and column-major Eigen GEMM), general tensor contraction (`einsum` lowered to Eigen GEMM), `im2col`/`col2im`, axis-generalized `softmax`/`logSoftmax`, and native N-D Safetensors serialization (`packTensor`/`unpackTensor`).
2. **Reverse-Mode Autodiff Engine (Dynamic Tape / DAG) *(planned — Phase 5B)*:**
   - Each differentiable `Tensor` operation records a lightweight `GradFn` node referencing its input tensors, saved forward context, and a local vector–Jacobian product (VJP) function.
   - Calling `loss.backward()` performs a reverse topological sort over the recorded DAG and accumulates gradients into leaf parameter tensors.
   - Supports **custom fused VJP / adjoint nodes** (e.g., fused `LogSoftMax + NLL`, or an implicit linear-system adjoint $\partial L / \partial A$ for $A x = b$ without differentiating through GMRES iterations).
   - Optional higher-order differentiation (recording backward ops onto the tape) enables computing spatial derivatives $\nabla_x u$ and Laplacians $\nabla^2 u$ for PINNs and differential geometry.
3. **Composable `Module` Layer:**
   - `Linear`, `LayerNorm`, `Conv2D`, `MultiHeadAttention`, `ResidualBlock`, and custom domain operators become concise compositions of differentiable `Tensor` ops, while retaining `namedParameters()`, `buffers()`, and Safetensors checkpointing.

---

## Cross-Domain Applications of Arbitrary-Rank Tensors & Autodiff

### Boundary Element Methods (BEM) & Fast Multipole Methods (FMM)
- **Higher-order physical kernels:** While the Stokeslet $G_{ij}$ is rank 2, the Stresslet $T_{ijk}$ is rank 3, elasticity stiffness $C_{ijkl}$ and Stokesian Dynamics stresslet–strain-rate resistance tensors $R^{SE}_{ijkl}$ are rank 4, and batched element-pair quadrature kernels are naturally rank 4–6 contractions.
- **Tensor compression for 3D FMM:** In 3D kernel-independent/Chebyshev FMM, M2L operators map 3D source grids to 3D check grids (rank-6 tensors $K_{i_1 i_2 i_3, j_1 j_2 j_3}$). Tucker / HOSVD / Tensor-Train decompositions can compress high-order M2L operators (directly relevant to reducing order-8 M2L apply cost in `fast-bem`).
- **Differentiable BEM & inverse design:** Reverse-mode AD with an adjoint linear-solve node enables shape optimization and optimal control (e.g., differentiating swimming efficiency or drag with respect to surface mesh vertices $[N, 3]$, permeability parameters $(R_t, R_b, R_n)$, or squirmer slip modes $(B_1, B_2, \dots)$).
- **Neural operators & surrogates:** Mesh/point-cloud networks (`[B, N_verts, C]`) and 3D Fourier Neural Operators (`[B, C, X, Y, Z]`) for fast lubrication corrections, mobility surrogates, or learned Krylov preconditioners.

### Computer-Aided Design (CAD) & Isogeometric Analysis (IGA-BEM)
- **Tensor-product splines (NURBS / B-splines):** Surfaces are rank-3 control-point tensors $P_{ijc}$ contracted with 1D basis functions; trivariate NURBS volumes (used in IGA-BEM to run BEM directly on CAD geometry) are rank-4 contractions $P_{ijkc}$.
- **Differentiable CAD optimization:** Propagating PDE/BEM objective gradients backward through spline evaluation directly to CAD control points.
- **Implicit geometry (SDFs):** Autodiff over neural or grid-based signed distance fields yields exact surface normals ($\nabla f$) and curvature ($\nabla^2 f$).

### Computer Graphics
- **Differentiable rendering & inverse graphics:** Propagating image-space losses (`[B, C, H, W]`) backward to mesh vertices (`[V, 3]`), textures, BRDF parameters, and camera poses.
- **Neural fields & 3D Gaussian splatting:** Batched ray samples (`[B, N_rays, N_samples, 3]`) and per-Gaussian 3×3 covariance tensors (`[N, 3, 3]`).
- **Physics-based simulation:** Batched continuum elasticity deformation gradients (`[N_elem, 3, 3]`), stress/stiffness tensors, and differentiable cloth/fluid solvers.

---

## Practical Trade-offs

- **Stay on Phase 4 (`MatrixXType` + `BaseLayer`)** if the immediate goal is a compact, fast, zero-overhead C++20 MLP/CNN/surrogate library.
- **Move to Phase 5 (`Tensor<T>` + reverse-mode AD DAG)** when you need arbitrary graph topologies (ResNets/U-Nets/Attention/GANs), higher-rank spatial/volumetric data, or differentiable physics / adjoint-BEM experimentation. A clean Eigen-backed CPU `Tensor<T>` engine (with GEMM-backed `einsum` and `im2col`/`col2im`) plus dynamic tape stays compact at a few thousand lines (~3,000–4,000 lines of modern C++20) while remaining completely dependency-light and transparent.
