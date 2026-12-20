#include "autograd/autograd-ops.hpp"
#include "autograd/custom-op.hpp"
#include "autograd/grad-check.hpp"
#include "autograd/variable.hpp"
#include "tensor/tensor.hpp"

#include <cmath>
#include <cstddef>
#include <gtest/gtest.h>
#include <limits>
#include <numbers>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

namespace ag = nnet::autograd;

TEST(Autograd, DiamondBranchingDAGSharedWeightsAccumulationAndNoGrad) {
    // Diamond graph: y = sin(x) * exp(x) + sin(x)^2, with analytical derivative:
    // dy/dx = (cos(x) + sin(x)) * exp(x) + 2 * sin(x) * cos(x).
    const double xVal = 0.7;
    auto x = ag::Variable<double>::scalar(xVal, /*requiresGrad=*/true);
    auto a = ag::sin(x);
    auto b = ag::exp(x);
    auto y = a * b + ag::square(a);

    const double expectedDyDx =
        (std::cos(xVal) + std::sin(xVal)) * std::exp(xVal) + 2.0 * std::sin(xVal) * std::cos(xVal);
    y.backward();
    ASSERT_TRUE(x.hasGrad());
    EXPECT_NEAR(x.grad().item(), expectedDyDx, 1e-13);

    // Calling backward() again accumulates gradients; zeroGrad() clears them.
    auto y2 = ag::sin(x) * ag::exp(x) + ag::square(ag::sin(x));
    y2.backward();
    EXPECT_NEAR(x.grad().item(), 2.0 * expectedDyDx, 1e-13);
    x.zeroGrad();
    EXPECT_FALSE(x.hasGrad());

    // Functional autograd::grad does NOT mutate .grad() on leaf variables.
    auto z = ag::square(x) * 3.0;
    auto gz = ag::grad(z, x);
    EXPECT_FALSE(x.hasGrad());
    EXPECT_NEAR(gz.item(), 6.0 * xVal, 1e-13);

    // Unused input handling: throws by default, returns zeros when allowUnused = true.
    auto unused = ag::Variable<double>::ones({2, 2}, /*requiresGrad=*/true);
    EXPECT_THROW((void)ag::grad(z, unused), std::invalid_argument);
    const auto zeroUnused = ag::grad(z, unused, {}, /*createGraph=*/false, /*allowUnused=*/true);
    EXPECT_EQ(zeroUnused.data(), nnet::Tensor<double>::zeros({2, 2}));

    // detach() cuts graph history; NoGradGuard disables recording and allows mutableData().
    auto d = ag::sin(x).detach() * x;
    EXPECT_NEAR(ag::grad(d, x).item(), std::sin(xVal), 1e-13);
    EXPECT_THROW((void)x.mutableData(), std::logic_error);
    {
        ag::NoGradGuard guard;
        EXPECT_FALSE(ag::isGradEnabled());
        auto noGradOut = ag::sin(x) * 2.0;
        EXPECT_FALSE(noGradOut.requiresGrad());
        EXPECT_THROW(noGradOut.backward(), std::runtime_error);
        x.mutableData() = nnet::Tensor<double>::scalar(1.25);
    }
    EXPECT_TRUE(ag::isGradEnabled());
    EXPECT_DOUBLE_EQ(x.item(), 1.25);

    // Deep 2,000-node chain verifies iterative reverse topological sort (no stack overflow).
    auto chain = ag::Variable<double>::scalar(0.5, /*requiresGrad=*/true);
    auto cur = chain;
    for (int i = 0; i < 2000; ++i) {
        cur = cur + 0.001;
    }
    cur.backward();
    EXPECT_NEAR(chain.grad().item(), 1.0, 1e-12);
}

TEST(Autograd, ElementwiseBroadcastUnaryActivationsAndReductionsGradCheck) {
    std::mt19937 rng(42U);

    // 1. Broadcasted arithmetic + unary activations + reductions.
    auto a = ag::Variable<double>::param(nnet::Tensor<double>::randUniform({2, 3, 4}, 0.4, 1.8, rng));
    auto b = ag::Variable<double>::param(nnet::Tensor<double>::randUniform({1, 3, 1}, 0.5, 1.5, rng));
    auto c = ag::Variable<double>::param(nnet::Tensor<double>::randUniform({4}, -0.8, 0.8, rng));

    const auto res1 = ag::gradCheck(
        [](std::vector<ag::Variable<double>> const& in) {
            auto t = ag::silu(in[0] * in[1] + in[2]) + ag::gelu(in[0] - in[2]) + ag::tanh(in[0] / in[1]);
            auto u = ag::sin(in[0]) * ag::cos(in[1]) + ag::exp(in[2] * 0.5) + ag::log(in[0]) + ag::sqrt(in[0]);
            auto p = ag::pow(in[0], in[1]) + ag::pow(in[2], 3.0) + ag::sigmoid(in[0]) + ag::relu(in[2]) +
                     ag::abs(in[2]) + ag::clamp(in[0], 0.6, 1.5);
            return ag::mean(t) + ag::sum(ag::sum(u, {0, -1})) + ag::sum(u, {0, 1}) + ag::mean(p, 1);
        },
        {a, b, c});
    EXPECT_TRUE(res1.passed) << res1.message;

    // 2. maximum / minimum (distinct entries) and max / min / var / stdDev reductions.
    auto m1 = ag::Variable<double>::param(nnet::Tensor<double>::fromVector({1.2, -0.5, 2.3, 0.4, 1.8, -1.1}, {2, 3}));
    auto m2 = ag::Variable<double>::param(nnet::Tensor<double>::fromVector({0.3, 0.9, 1.1, 1.7, -0.2, 0.6}, {2, 3}));
    const auto res2 = ag::gradCheck(
        [](std::vector<ag::Variable<double>> const& in) {
            auto mx = ag::maximum(in[0], in[1]) - ag::minimum(in[0], in[1]);
            return ag::max(mx, 1) + ag::min(in[0], 1) + ag::var(in[0], 1, /*unbiased=*/true) +
                   ag::stdDev(in[1], 1, /*unbiased=*/false) + ag::var(in[0], /*unbiased=*/false);
        },
        {m1, m2});
    EXPECT_TRUE(res2.passed) << res2.message;

    // Tied maximum subgradient splits equally (matching PyTorch).
    auto tied = ag::Variable<double>::param(nnet::Tensor<double>::fromList({2.0, 5.0, 5.0, 1.0}));
    ag::max(tied).backward();
    EXPECT_EQ(tied.grad(), nnet::Tensor<double>::fromList({0.0, 0.5, 0.5, 0.0}));

    // 3. Axis-generalized softmax & logSoftmax along every axis of a 3-D tensor.
    auto logits = ag::Variable<double>::param(nnet::Tensor<double>::randNormal({2, 3, 4}, 0.0, 1.0, rng));
    for (std::ptrdiff_t ax : {0, 1, 2, -1}) {
        const auto resSm = ag::gradCheck(
            [ax](std::vector<ag::Variable<double>> const& in) { return ag::softmax(in[0], ax); }, {logits});
        EXPECT_TRUE(resSm.passed) << "softmax axis=" << ax << ": " << resSm.message;

        const auto resLsm = ag::gradCheck(
            [ax](std::vector<ag::Variable<double>> const& in) { return ag::logSoftmax(in[0], ax); }, {logits});
        EXPECT_TRUE(resLsm.passed) << "logSoftmax axis=" << ax << ": " << resLsm.message;
    }
}

TEST(Autograd, ViewsSlicingConcatStackMatmulEinsumAndIm2ColGradCheck) {
    std::mt19937 rng(123U);

    // 1. Views, negative-step slicing, select, concat, and stack.
    auto x = ag::Variable<double>::param(nnet::Tensor<double>::randNormal({2, 3, 4}, 0.0, 1.0, rng));
    auto y = ag::Variable<double>::param(nnet::Tensor<double>::randNormal({2, 3, 4}, 0.0, 1.0, rng));
    const auto resViews = ag::gradCheck(
        [](std::vector<ag::Variable<double>> const& in) {
            auto p = ag::permute(in[0], {0, 2, 1}); // [2, 4, 3]
            auto sl = ag::slice(p, {nnet::Slice{}, nnet::Slice{std::nullopt, std::nullopt, -1}, nnet::Slice{0, 2, 1}});
            auto sel = ag::select(in[1], 2, -1);      // [2, 3]
            auto cat = ag::concat({in[0], in[1]}, 1); // [2, 6, 4]
            auto stk = ag::stack({in[0], in[1]}, 0);  // [2, 2, 3, 4]
            return ag::sum(ag::square(sl)) + ag::sum(ag::sin(sel)) + ag::sum(ag::reshape(cat, {2, -1}) * 0.5) +
                   ag::sum(ag::flatten(stk, 1, 2));
        },
        {x, y});
    EXPECT_TRUE(resViews.passed) << resViews.message;

    // 2. Broadcasted 4D multi-head attention matmul and 1D/2D variants.
    auto q = ag::Variable<double>::param(nnet::Tensor<double>::randNormal({2, 1, 3, 4}, 0.0, 1.0, rng));
    auto k = ag::Variable<double>::param(nnet::Tensor<double>::randNormal({1, 3, 5, 4}, 0.0, 1.0, rng));
    auto v = ag::Variable<double>::param(nnet::Tensor<double>::randNormal({4}, 0.0, 1.0, rng));
    const auto resMatmul = ag::gradCheck(
        [](std::vector<ag::Variable<double>> const& in) {
            auto attn = ag::softmax(ag::matmul(in[0], ag::matrixTranspose(in[1])) * 0.5, -1);
            auto qv = ag::matmul(in[0], in[2]);
            auto dot = ag::matmul(in[2], in[2]);
            return ag::sum(attn * attn) + ag::sum(qv) + dot;
        },
        {q, k, v});
    EXPECT_TRUE(resMatmul.passed) << resMatmul.message;

    // 3. Differentiable einsum: attention, ellipsis broadcast, trace/diagonal, rank-3 tensor contraction, summed-out
    // axes.
    auto stresslet = ag::Variable<double>::param(nnet::Tensor<double>::randNormal({3, 3, 3}, 0.0, 1.0, rng));
    auto normal = ag::Variable<double>::param(nnet::Tensor<double>::randNormal({3}, 0.0, 1.0, rng));
    auto vel = ag::Variable<double>::param(nnet::Tensor<double>::randNormal({3}, 0.0, 1.0, rng));
    auto sqMat = ag::Variable<double>::param(nnet::Tensor<double>::randNormal({2, 3, 3}, 0.0, 1.0, rng));
    auto matA = ag::Variable<double>::param(nnet::Tensor<double>::randNormal({2, 3}, 0.0, 1.0, rng));
    auto matB = ag::Variable<double>::param(nnet::Tensor<double>::randNormal({4, 5}, 0.0, 1.0, rng));

    const auto resEinsum = ag::gradCheck(
        [](std::vector<ag::Variable<double>> const& in) {
            auto traction = ag::einsum("ijk,j,k->i", in[0], in[1], in[2]);
            auto bTrace = ag::einsum("...ii->...", in[3]);
            auto bDiag = ag::einsum("...ii->...i", in[3]);
            auto dropped = ag::einsum("ij,kl->ik", in[4], in[5]);
            auto ellMat = ag::einsum("...ij,...jk->...ik", in[3], ag::matrixTranspose(in[3]));
            return ag::sum(ag::square(traction)) + ag::sum(bTrace) + ag::sum(ag::sin(bDiag)) + ag::sum(dropped) +
                   ag::sum(ellMat * 0.25);
        },
        {stresslet, normal, vel, sqMat, matA, matB});
    EXPECT_TRUE(resEinsum.passed) << resEinsum.message;

    // 4. Differentiable Conv2D via im2col + matmul, and differentiable col2im.
    const nnet::Conv2DParams convCfg{
        .kernelH = 2, .kernelW = 3, .strideH = 2, .strideW = 1, .padH = 1, .padW = 1, .dilationH = 2, .dilationW = 1};
    auto img = ag::Variable<double>::param(nnet::Tensor<double>::randNormal({2, 2, 5, 5}, 0.0, 1.0, rng));
    auto kernel = ag::Variable<double>::param(nnet::Tensor<double>::randNormal({3, 2, 2, 3}, 0.0, 1.0, rng));
    const auto resConv = ag::gradCheck(
        [convCfg](std::vector<ag::Variable<double>> const& in) {
            auto cols = ag::im2col(in[0], convCfg);
            auto wFlat = ag::reshape(in[1], {3, -1});
            auto yConv = ag::matmul(wFlat, cols);
            auto folded = ag::col2im(cols * 0.5, 5, 5, convCfg);
            return ag::sum(ag::silu(yConv)) + ag::sum(ag::square(folded));
        },
        {img, kernel});
    EXPECT_TRUE(resConv.passed) << resConv.message;
}

TEST(Autograd, CustomVJPAndImplicitLinearSolveAdjoint) {
    std::mt19937 rng(77U);

    // 1. User-defined custom op via applyCustomOp: f(x) = x^3 + 2x.
    auto x = ag::Variable<double>::param(nnet::Tensor<double>::randNormal({2, 3}, 0.0, 1.0, rng));
    const auto resCustom = ag::gradCheck(
        [](std::vector<ag::Variable<double>> const& in) {
            auto const& v = in[0];
            nnet::Tensor<double> out =
                nnet::add(nnet::pow(v.data(), 3.0), nnet::mul(v.data(), nnet::Tensor<double>::scalar(2.0)));
            return ag::applyCustomOp<double>(
                "CubicCustom", {v}, std::move(out),
                [v](ag::Variable<double> const& gradOut) -> std::vector<ag::Variable<double>> {
                    return {gradOut * (3.0 * ag::square(v) + 2.0)};
                });
        },
        {x});
    EXPECT_TRUE(resCustom.passed) << resCustom.message;

    // 2. Fused logSoftmaxCrossEntropy matches unfused expression and passes gradCheck w.r.t. logits & soft targets.
    auto logits = ag::Variable<double>::param(nnet::Tensor<double>::randNormal({2, 4, 3}, 0.0, 1.0, rng));
    auto softTargets =
        ag::Variable<double>::param(nnet::softmax(nnet::Tensor<double>::randNormal({2, 4, 3}, 0.0, 1.0, rng), 1));
    const auto fusedLoss = ag::logSoftmaxCrossEntropy(logits, softTargets, /*axis=*/1);
    const auto unfusedLoss = -ag::sum(softTargets * ag::logSoftmax(logits, 1)) / 6.0;
    EXPECT_NEAR(fusedLoss.item(), unfusedLoss.item(), 1e-13);

    const auto resCe = ag::gradCheck(
        [](std::vector<ag::Variable<double>> const& in) {
            return ag::logSoftmaxCrossEntropy(in[0], in[1], /*axis=*/1);
        },
        {logits, softTargets});
    EXPECT_TRUE(resCe.passed) << resCe.message;

    // 3. Implicit adjoint of dense linear solve A(theta) x = b(theta) (1-D RHS, 2-D RHS, and batched broadcasted).
    // Construct well-conditioned diagonally dominant matrices A = M + 4*I.
    auto baseA = nnet::Tensor<double>::randUniform({4, 4}, -0.5, 0.5, rng) + nnet::Tensor<double>::eye(4) * 4.0;
    auto aVar = ag::Variable<double>::param(baseA);
    auto bVec = ag::Variable<double>::param(nnet::Tensor<double>::randNormal({4}, 0.0, 1.0, rng));
    auto bMat = ag::Variable<double>::param(nnet::Tensor<double>::randNormal({4, 2}, 0.0, 1.0, rng));

    // Verify forward residual ||A x - b|| ~ 0.
    const auto xSol = ag::linearSolve(aVar, bVec);
    EXPECT_TRUE(nnet::allClose(nnet::matmul(aVar.data(), xSol.data()), bVec.data(), 1e-11, 1e-11));

    const auto resSolve1D = ag::gradCheck(
        [](std::vector<ag::Variable<double>> const& in) { return ag::linearSolve(in[0], in[1]); }, {aVar, bVec});
    EXPECT_TRUE(resSolve1D.passed) << resSolve1D.message;

    const auto resSolve2D = ag::gradCheck(
        [](std::vector<ag::Variable<double>> const& in) { return ag::linearSolve(in[0], in[1]); }, {aVar, bMat});
    EXPECT_TRUE(resSolve2D.passed) << resSolve2D.message;

    // Batched broadcasted linearSolve: [2, 3, 3] with [1, 3, 2].
    auto eyeBatch = nnet::Tensor<double>::eye(3).unsqueeze(0).broadcastTo({2, 3, 3}).clone();
    auto aBatch =
        ag::Variable<double>::param(nnet::Tensor<double>::randUniform({2, 3, 3}, -0.4, 0.4, rng) + eyeBatch * 4.0);
    auto bBatch = ag::Variable<double>::param(nnet::Tensor<double>::randNormal({1, 3, 2}, 0.0, 1.0, rng));
    const auto resSolveBatch = ag::gradCheck(
        [](std::vector<ag::Variable<double>> const& in) { return ag::linearSolve(in[0], in[1]); }, {aBatch, bBatch});
    EXPECT_TRUE(resSolveBatch.passed) << resSolveBatch.message;

    // Singular matrix must throw cleanly.
    auto singular = ag::Variable<double>::param(nnet::Tensor<double>::zeros({3, 3}));
    auto rhs = ag::Variable<double>::ones({3}, true);
    EXPECT_THROW((void)ag::linearSolve(singular, rhs), std::runtime_error);
}

TEST(Autograd, HigherOrderDerivativesLaplacianHessianAndImplicitSecondOrder) {
    // 1. Exact analytical 2nd and 3rd derivatives of f(x) = sin(2x) + exp(0.5 x) + tanh(x).
    const double xv = 0.6;
    auto x = ag::Variable<double>::scalar(xv, /*requiresGrad=*/true);
    auto f = ag::sin(2.0 * x) + ag::exp(0.5 * x) + ag::tanh(x);
    auto df = ag::grad(f, x, {}, /*createGraph=*/true);
    auto d2f = ag::grad(df, x, {}, /*createGraph=*/true);
    auto d3f = ag::grad(d2f, x, {}, /*createGraph=*/false);

    const double th = std::tanh(xv);
    const double sech2 = 1.0 - th * th;
    const double exactD1 = 2.0 * std::cos(2.0 * xv) + 0.5 * std::exp(0.5 * xv) + sech2;
    const double exactD2 = -4.0 * std::sin(2.0 * xv) + 0.25 * std::exp(0.5 * xv) - 2.0 * th * sech2;
    const double exactD3 =
        -8.0 * std::cos(2.0 * xv) + 0.125 * std::exp(0.5 * xv) - 2.0 * sech2 * (sech2 - 2.0 * th * th);
    EXPECT_NEAR(df.item(), exactD1, 1e-12);
    EXPECT_NEAR(d2f.item(), exactD2, 1e-12);
    EXPECT_NEAR(d3f.item(), exactD3, 1e-12);

    // 2. 2-D PDE Laplacian (PINN-style): u(x, y) = sin(pi x) cos(pi y) + x^2 y^3.
    // Exact Laplacian: d2u/dx2 + d2u/dy2 = -2 pi^2 sin(pi x) cos(pi y) + 2 y^3 + 6 x^2 y.
    auto px = ag::Variable<double>::param(nnet::Tensor<double>::fromList({0.2, 0.5, 0.8}));
    auto py = ag::Variable<double>::param(nnet::Tensor<double>::fromList({0.3, -0.4, 0.7}));
    constexpr double pi = std::numbers::pi;
    auto u = ag::sin(pi * px) * ag::cos(pi * py) + ag::square(px) * ag::pow(py, 3.0);
    auto uSum = ag::sum(u);
    auto firstXY = ag::grad(uSum, {px, py}, {}, /*createGraph=*/true);
    auto uxx = ag::grad(ag::sum(firstXY[0]), px, {}, /*createGraph=*/false);
    auto uyy = ag::grad(ag::sum(firstXY[1]), py, {}, /*createGraph=*/false);
    auto laplacian = uxx + uyy;
    for (std::size_t i = 0; i < 3; ++i) {
        const double xi = px.data().at(i);
        const double yi = py.data().at(i);
        const double exactLap =
            -2.0 * pi * pi * std::sin(pi * xi) * std::cos(pi * yi) + 2.0 * yi * yi * yi + 6.0 * xi * xi * yi;
        EXPECT_NEAR(laplacian.data().at(i), exactLap, 1e-10);
    }

    // 3. Automated 2nd-order gradGradCheck across smooth ops, einsum, fused cross-entropy, and implicit linearSolve!
    std::mt19937 rng(2026U);
    auto z = ag::Variable<double>::param(nnet::Tensor<double>::randNormal({2, 3}, 0.0, 0.8, rng));
    auto t = ag::Variable<double>::constant(nnet::softmax(nnet::Tensor<double>::randNormal({2, 3}, 0.0, 1.0, rng), -1));
    const auto hvpOps = ag::gradGradCheck(
        [t](std::vector<ag::Variable<double>> const& in) {
            auto h = ag::gelu(in[0]) + ag::silu(in[0]) + ag::sigmoid(in[0]);
            return ag::logSoftmaxCrossEntropy(h, t, -1) + 0.1 * ag::sum(ag::einsum("ij,ij->ij", h, h));
        },
        {z});
    EXPECT_TRUE(hvpOps.passed) << hvpOps.message;

    // 2nd-order implicit differentiation through A x = b!
    auto aMat = ag::Variable<double>::param(nnet::Tensor<double>::randUniform({3, 3}, -0.4, 0.4, rng) +
                                            nnet::Tensor<double>::eye(3) * 4.0);
    auto bVec = ag::Variable<double>::param(nnet::Tensor<double>::randNormal({3}, 0.0, 1.0, rng));
    const auto hvpSolve = ag::gradGradCheck(
        [](std::vector<ag::Variable<double>> const& in) {
            auto sol = ag::linearSolve(in[0], in[1]);
            return ag::sum(ag::square(sol));
        },
        {aMat, bVec});
    EXPECT_TRUE(hvpSolve.passed) << hvpSolve.message;
}

TEST(Autograd, AdversarialVersionSafetyNanPropagationPowZeroAndSingularSolve) {
    // 1. In-place version counter catches mutating a leaf (or constant input) between forward and backward,
    //    while copy-on-write on detach() prevents aliasing corruption of saved forward snapshots.
    auto x = ag::Variable<double>::scalar(0.7, /*requiresGrad=*/true);
    auto y = ag::sin(x);
    {
        ag::NoGradGuard ng;
        // Mutating a non-leaf requiresGrad node is always forbidden even inside NoGradGuard.
        EXPECT_THROW((void)y.mutableData(), std::logic_error);
        // Mutating leaf x invalidates active graph `y`.
        x.mutableData() = nnet::Tensor<double>::scalar(1.9);
    }
    EXPECT_THROW(y.backward(), std::runtime_error);
    EXPECT_THROW((void)ag::grad(y, x), std::runtime_error);

    // Mutating a constant input between forward and backward is also detected.
    auto c = ag::Variable<double>::scalar(3.0, /*requiresGrad=*/false);
    auto xc = x * c;
    c.mutableData() = nnet::Tensor<double>::scalar(9.0);
    EXPECT_THROW(xc.backward(), std::runtime_error);

    // Mutating a detached copy of an output (e.g., exp) must NOT corrupt savedOut in the active graph.
    auto z = ag::Variable<double>::scalar(0.5, /*requiresGrad=*/true);
    auto ez = ag::exp(z);
    auto detachedEz = ez.detach();
    detachedEz.mutableData() = nnet::Tensor<double>::scalar(999.0);
    EXPECT_NEAR(ez.item(), std::exp(0.5), 1e-12);
    ez.backward();
    EXPECT_NEAR(z.grad().item(), std::exp(0.5), 1e-12);

    // After backward(), mutating leaf under NoGradGuard and building a fresh graph works cleanly.
    z.zeroGrad();
    {
        ag::NoGradGuard ng;
        z.mutableData() = nnet::Tensor<double>::scalar(1.1);
    }
    ag::exp(z).backward();
    EXPECT_NEAR(z.grad().item(), std::exp(1.1), 1e-12);

    // 2. autograd::grad validation & createGraph=false detach guarantee.
    ag::Variable<double> undef;
    EXPECT_THROW((void)ag::grad(undef, {z}, {}, false, /*allowUnused=*/true), std::invalid_argument);
    EXPECT_THROW((void)ag::grad(undef, std::vector<ag::Variable<double>>{}, {}, false, true), std::invalid_argument);
    auto constNonScalar = ag::Variable<double>::ones({2, 2}, /*requiresGrad=*/false);
    EXPECT_THROW((void)ag::grad(constNonScalar, {z}, {}, false, /*allowUnused=*/true), std::invalid_argument);
    auto liveGradOut = ag::Variable<double>::scalar(2.0, /*requiresGrad=*/true);
    auto shifted = z + 1.0;
    auto detachedGrad = ag::grad(shifted, z, liveGradOut, /*createGraph=*/false);
    EXPECT_FALSE(detachedGrad.requiresGrad());
    EXPECT_DOUBLE_EQ(detachedGrad.item(), 2.0);
    auto attachedGrad = ag::grad(shifted, z, liveGradOut, /*createGraph=*/true);
    EXPECT_TRUE(attachedGrad.requiresGrad());
    EXPECT_DOUBLE_EQ(ag::grad(attachedGrad, liveGradOut).item(), 1.0);

    // Strong exception safety in backward() when leaf shape changed without zeroGrad().
    auto leafA = ag::Variable<double>::param(nnet::Tensor<double>::ones({2}));
    auto leafB = ag::Variable<double>::param(nnet::Tensor<double>::ones({2}));
    ag::sum(leafA + leafB).backward();
    const nnet::Tensor<double> leafAGradBefore = leafA.grad().clone();
    {
        ag::NoGradGuard ng;
        leafB.mutableData() = nnet::Tensor<double>::ones({1, 2});
    }
    auto mismatchedOut = ag::sum(leafA + ag::reshape(leafB, {2}));
    EXPECT_THROW(mismatchedOut.backward(), std::runtime_error);
    EXPECT_EQ(leafA.grad(), leafAGradBefore);

    // Empty-axes sum/mean and reduceToShape respect NoGradGuard and reject undefined Variables.
    EXPECT_THROW((void)ag::sum(undef, std::span<std::ptrdiff_t const>{}), std::logic_error);
    EXPECT_THROW((void)ag::mean(undef, std::span<std::ptrdiff_t const>{}), std::logic_error);
    {
        ag::NoGradGuard ng;
        EXPECT_FALSE(ag::sum(z, std::span<std::ptrdiff_t const>{}).requiresGrad());
        EXPECT_FALSE(ag::mean(z, std::span<std::ptrdiff_t const>{}).requiresGrad());
        EXPECT_FALSE(ag::reduceToShape(z, z.shape()).requiresGrad());
    }

    // Empty std::function VJP must be rejected by applyCustomOp.
    ag::GradFn<double>::BackwardFn emptyVjp;
    EXPECT_THROW((void)ag::applyCustomOp<double>("Empty", {z}, nnet::Tensor<double>::scalar(1.0), emptyVjp),
                 std::invalid_argument);

    // 3. NaN propagation through elementwise and reduction backward masks (never silently 0 or 0.5).
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    auto nanVec = ag::Variable<double>::param(nnet::Tensor<double>::fromList({1.0, qnan, -2.0}));
    auto finVec = ag::Variable<double>::param(nnet::Tensor<double>::fromList({0.5, 0.5, 0.5}));

    auto gMaxPair = ag::grad(ag::sum(ag::maximum(nanVec, finVec)), {nanVec, finVec});
    EXPECT_TRUE(std::isnan(gMaxPair[0].data().at(1)));
    EXPECT_TRUE(std::isnan(gMaxPair[1].data().at(1)));
    EXPECT_DOUBLE_EQ(gMaxPair[0].data().at(0), 1.0);
    EXPECT_DOUBLE_EQ(gMaxPair[1].data().at(2), 1.0);

    auto gMinPair = ag::grad(ag::sum(ag::minimum(nanVec, finVec)), {nanVec, finVec});
    EXPECT_TRUE(std::isnan(gMinPair[0].data().at(1)));
    EXPECT_TRUE(std::isnan(gMinPair[1].data().at(1)));

    EXPECT_TRUE(std::isnan(ag::grad(ag::sum(ag::abs(nanVec)), nanVec).data().at(1)));
    EXPECT_TRUE(std::isnan(ag::grad(ag::sum(ag::relu(nanVec)), nanVec).data().at(1)));
    EXPECT_TRUE(std::isnan(ag::grad(ag::sum(ag::clamp(nanVec, -1.0, 1.0)), nanVec).data().at(1)));

    auto gMaxAll = ag::grad(ag::max(nanVec), nanVec);
    EXPECT_DOUBLE_EQ(gMaxAll.data().at(0), 0.0);
    EXPECT_TRUE(std::isnan(gMaxAll.data().at(1)));
    EXPECT_DOUBLE_EQ(gMaxAll.data().at(2), 0.0);

    auto gMinAll = ag::grad(ag::min(nanVec), nanVec);
    EXPECT_TRUE(std::isnan(gMinAll.data().at(1)));

    // Axis max/min: NaN slice propagates NaN to its NaN entry while clean slice splits ties accurately.
    auto mixed2D =
        ag::Variable<double>::param(nnet::Tensor<double>::fromVector({2.0, 5.0, 5.0, 1.0, qnan, 3.0}, {2, 3}));
    auto gMaxAx = ag::grad(ag::sum(ag::max(mixed2D, 1)), mixed2D);
    EXPECT_DOUBLE_EQ(gMaxAx.data().at(0, 0), 0.0);
    EXPECT_DOUBLE_EQ(gMaxAx.data().at(0, 1), 0.5);
    EXPECT_DOUBLE_EQ(gMaxAx.data().at(0, 2), 0.5);
    EXPECT_DOUBLE_EQ(gMaxAx.data().at(1, 0), 0.0);
    EXPECT_TRUE(std::isnan(gMaxAx.data().at(1, 1)));
    EXPECT_DOUBLE_EQ(gMaxAx.data().at(1, 2), 0.0);

    // 4. pow(a, b) boundary gradients at a == 0 (both 1st and 2nd order finite, no 0 * inf NaN).
    auto baseZero = ag::Variable<double>::param(nnet::Tensor<double>::fromList({0.0, 0.0, 2.0}));
    auto expVals = ag::Variable<double>::param(nnet::Tensor<double>::fromList({0.0, 2.0, 3.0}));
    auto powOut = ag::sum(ag::pow(baseZero, expVals));
    auto powGrads = ag::grad(powOut, {baseZero, expVals}, {}, /*createGraph=*/true);
    // d(a^b)/da at (0,0)=0, at (0,2)=0, at (2,3)=12.
    EXPECT_DOUBLE_EQ(powGrads[0].data().at(0), 0.0);
    EXPECT_DOUBLE_EQ(powGrads[0].data().at(1), 0.0);
    EXPECT_NEAR(powGrads[0].data().at(2), 12.0, 1e-12);
    // d(a^b)/db at (0,2)=0 (limit a^b ln a -> 0), at (2,3)=8 ln 2.
    EXPECT_DOUBLE_EQ(powGrads[1].data().at(1), 0.0);
    EXPECT_NEAR(powGrads[1].data().at(2), 8.0 * std::log(2.0), 1e-12);
    // 2nd derivative of d(a^b)/da wrt a stays finite (0 at (0,0), 2 at (0,2), 12 at (2,3)).
    auto powD2a = ag::grad(ag::sum(powGrads[0]), baseZero);
    EXPECT_DOUBLE_EQ(powD2a.data().at(0), 0.0);
    EXPECT_NEAR(powD2a.data().at(1), 2.0, 1e-12);
    EXPECT_NEAR(powD2a.data().at(2), 12.0, 1e-12);

    // 5. linearSolve rejects both zero-RHS exact singular and numerically rank-deficient matrices.
    auto rankDef1 = ag::Variable<double>::param(nnet::Tensor<double>::fromVector({1.0, 1.0, 1.0, 1.0}, {2, 2}));
    auto zeroRhs = ag::Variable<double>::zeros({2}, /*requiresGrad=*/true);
    EXPECT_THROW((void)ag::linearSolve(rankDef1, zeroRhs), std::runtime_error);

    auto rankDef3 = ag::Variable<double>::param(
        nnet::Tensor<double>::fromVector({1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0}, {3, 3}));
    auto rhs3 = ag::Variable<double>::param(nnet::Tensor<double>::fromList({1.0, 2.0, 3.0}));
    EXPECT_THROW((void)ag::linearSolve(rankDef3, rhs3), std::runtime_error);

    // 6. gradCheck & gradGradCheck succeed even inside NoGradGuard, and reject float eps underflow.
    {
        ag::NoGradGuard ng;
        auto q = ag::Variable<double>::scalar(0.8, /*requiresGrad=*/true);
        const auto gc = ag::gradCheck([](std::vector<ag::Variable<double>> const& in) { return ag::sin(in[0]); }, {q});
        EXPECT_TRUE(gc.passed) << gc.message;
        const auto ggc =
            ag::gradGradCheck([](std::vector<ag::Variable<double>> const& in) { return ag::sin(in[0]); }, {q});
        EXPECT_TRUE(ggc.passed) << ggc.message;
    }
    auto fVar = ag::Variable<float>::scalar(1.0F, /*requiresGrad=*/true);
    EXPECT_THROW((void)ag::gradCheck([](std::vector<ag::Variable<float>> const& in) { return ag::square(in[0]); },
                                     {fVar}, {.eps = 1e-50}),
                 std::invalid_argument);
}

} // namespace
