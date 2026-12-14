#include "tensor/einsum.hpp"
#include "tensor/im2col.hpp"
#include "tensor/tensor-ops.hpp"
#include "tensor/tensor.hpp"

#include <cmath>
#include <cstddef>
#include <gtest/gtest.h>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

TEST(TensorOps, BroadcastedArithmeticUnaryAndActivations) {
    const auto a = nnet::Tensor<double>::fromVector({1.0, 2.0, 3.0, 4.0, 5.0, 6.0}, {2, 3});
    const auto bias = nnet::Tensor<double>::fromList({10.0, 20.0, 30.0}); // broadcasts [3] -> [2, 3]
    const auto s = nnet::Tensor<double>::scalar(2.0);

    const auto sumRes = a + bias;
    ASSERT_EQ(sumRes.shape(), (nnet::Shape{2, 3}));
    EXPECT_DOUBLE_EQ(sumRes.at(0, 0), 11.0);
    EXPECT_DOUBLE_EQ(sumRes.at(0, 2), 33.0);
    EXPECT_DOUBLE_EQ(sumRes.at(1, 1), 25.0);

    // Non-contiguous transposed operand + 0-D scalar broadcast.
    const auto aT = a.matrixTranspose();
    EXPECT_EQ((aT * s).at(2, 1), 12.0);
    EXPECT_EQ((2.0 * aT).at(2, 1), 12.0);
    EXPECT_EQ((10.0 - a).at(1, 2), 4.0);
    EXPECT_EQ((12.0 / a).at(1, 2), 2.0);

    // Contiguous same-shape fast-path vs broadcast maximum/minimum/pow.
    const auto b = nnet::Tensor<double>::fromVector({6.0, 5.0, 4.0, 3.0, 2.0, 1.0}, {2, 3});
    EXPECT_EQ(nnet::maximum(a, b), nnet::Tensor<double>::fromVector({6.0, 5.0, 4.0, 4.0, 5.0, 6.0}, {2, 3}));
    EXPECT_EQ(nnet::minimum(a, b), nnet::Tensor<double>::fromVector({1.0, 2.0, 3.0, 3.0, 2.0, 1.0}, {2, 3}));
    EXPECT_TRUE(nnet::allClose(nnet::pow(a, 2.0), nnet::square(a), 1e-12, 1e-12));

    // Activations and numerical stability of sigmoid at extremes.
    const auto x = nnet::Tensor<double>::fromList({-1000.0, -1.0, 0.0, 1.0, 1000.0});
    const auto sig = nnet::sigmoid(x);
    EXPECT_DOUBLE_EQ(sig.at(0), 0.0);
    EXPECT_DOUBLE_EQ(sig.at(2), 0.5);
    EXPECT_DOUBLE_EQ(sig.at(4), 1.0);
    EXPECT_NEAR(sig.at(3), 1.0 / (1.0 + std::exp(-1.0)), 1e-14);

    const auto actIn = nnet::Tensor<double>::fromList({-2.0, 0.0, 1.5});
    EXPECT_EQ(nnet::relu(actIn), nnet::Tensor<double>::fromList({0.0, 0.0, 1.5}));
    EXPECT_NEAR(nnet::silu(actIn).at(2), 1.5 / (1.0 + std::exp(-1.5)), 1e-14);
    EXPECT_NEAR(nnet::gelu(actIn).at(2), 0.5 * 1.5 * (1.0 + std::erf(1.5 / std::sqrt(2.0))), 1e-14);
    EXPECT_EQ(nnet::clamp(actIn, -0.5, 1.0), nnet::Tensor<double>::fromList({-0.5, 0.0, 1.0}));
    EXPECT_THROW((void)nnet::clamp(actIn, 2.0, 1.0), std::invalid_argument);
}

TEST(TensorOps, ReductionsSoftmaxConcatAndStack) {
    // Shape [2, 2, 3]: values 1..12.
    std::vector<double> vals(12);
    std::iota(vals.begin(), vals.end(), 1.0);
    const auto t = nnet::Tensor<double>::fromVector(vals, {2, 2, 3});

    EXPECT_DOUBLE_EQ(nnet::sum(t).item(), 78.0);
    EXPECT_DOUBLE_EQ(nnet::mean(t).item(), 6.5);
    EXPECT_DOUBLE_EQ(nnet::max(t).item(), 12.0);
    EXPECT_DOUBLE_EQ(nnet::min(t).item(), 1.0);
    // Population var of 1..12 = (12^2 - 1) / 12 = 143 / 12; sample var = 143 / 11 = 13.
    EXPECT_NEAR(nnet::var(t, false).item(), 143.0 / 12.0, 1e-12);
    EXPECT_NEAR(nnet::var(t, true).item(), 13.0, 1e-12);
    EXPECT_NEAR(nnet::stdDev(t, true).item(), std::sqrt(13.0), 1e-12);

    // Axis reductions & keepdim.
    const auto sAx1 = nnet::sum(t, 1, /*keepdim=*/true);
    EXPECT_EQ(sAx1.shape(), (nnet::Shape{2, 1, 3}));
    EXPECT_DOUBLE_EQ(sAx1.at(0, 0, 0), 1.0 + 4.0);
    EXPECT_DOUBLE_EQ(sAx1.at(1, 0, 2), 9.0 + 12.0);

    // Multi-axis reduction (axes 0 and 2 -> leaves axis 1 of length 2).
    const auto sMulti = nnet::sum(t, {0, -1});
    ASSERT_EQ(sMulti.shape(), (nnet::Shape{2}));
    EXPECT_DOUBLE_EQ(sMulti.at(0), (1 + 2 + 3) + (7 + 8 + 9));
    EXPECT_DOUBLE_EQ(sMulti.at(1), (4 + 5 + 6) + (10 + 11 + 12));
    EXPECT_THROW((void)nnet::sum(t, {1, -2}), std::invalid_argument); // duplicate normalized axis

    // argmax along axis -1 on permuted tensor.
    const auto argm =
        nnet::argmax(t.slice({nnet::Slice{}, nnet::Slice{}, nnet::Slice{std::nullopt, std::nullopt, -1}}), -1);
    ASSERT_EQ(argm.shape, (nnet::Shape{2, 2}));
    EXPECT_EQ(argm.at(0, 0), 0U); // reversed [3, 2, 1] -> max at index 0

    // Axis-generalized softmax / logSoftmax stability under +1000 shift.
    std::mt19937 rng(42U);
    const auto logits = nnet::Tensor<double>::randNormal({2, 3, 4}, 0.0, 2.0, rng);
    for (std::ptrdiff_t ax : {0, 1, 2, -1}) {
        const auto ls1 = nnet::logSoftmax(logits, ax);
        const auto ls2 = nnet::logSoftmax(logits + 1000.0, ax);
        EXPECT_TRUE(nnet::allClose(ls1, ls2, 1e-11, 1e-11));
        const auto sm = nnet::softmax(logits, ax);
        EXPECT_TRUE(nnet::allClose(nnet::exp(ls1), sm, 1e-12, 1e-12));
        const auto sumProb = nnet::sum(sm, ax);
        EXPECT_TRUE(nnet::allClose(sumProb, nnet::Tensor<double>::ones(sumProb.shape()), 1e-12, 1e-12));
    }

    // concat and stack.
    const auto p0 = nnet::Tensor<double>::fromVector({1.0, 2.0, 3.0, 4.0}, {2, 2});
    const auto p1 = nnet::Tensor<double>::fromVector({5.0, 6.0, 7.0, 8.0}, {2, 2});
    const auto cat1 = nnet::concat({p0, p1.matrixTranspose()}, 1);
    ASSERT_EQ(cat1.shape(), (nnet::Shape{2, 4}));
    EXPECT_DOUBLE_EQ(cat1.at(0, 2), 5.0);
    EXPECT_DOUBLE_EQ(cat1.at(0, 3), 7.0);
    EXPECT_DOUBLE_EQ(cat1.at(1, 2), 6.0);

    const auto stk = nnet::stack({p0, p1}, 1);
    ASSERT_EQ(stk.shape(), (nnet::Shape{2, 2, 2}));
    EXPECT_DOUBLE_EQ(stk.at(1, 0, 1), 4.0);
    EXPECT_DOUBLE_EQ(stk.at(1, 1, 1), 8.0);

    // Stacking 0-D scalars -> 1-D vector.
    const auto sStack = nnet::stack({nnet::Tensor<double>::scalar(1.0), nnet::Tensor<double>::scalar(2.0)}, 0);
    EXPECT_EQ(sStack, nnet::Tensor<double>::fromList({1.0, 2.0}));
}

TEST(TensorOps, MatmulAllRankCombinationsTransposedAndBroadcasted) {
    std::mt19937 rng(7U);

    // 1D @ 1D -> 0-D scalar.
    const auto v1 = nnet::Tensor<double>::fromList({1.0, 2.0, 3.0});
    const auto v2 = nnet::Tensor<double>::fromList({4.0, -5.0, 6.0});
    const auto dot = nnet::matmul(v1, v2);
    EXPECT_EQ(dot.rank(), 0U);
    EXPECT_DOUBLE_EQ(dot.item(), 12.0);

    // 2D @ 2D (including zero-copy transposed right operand).
    const auto a2 = nnet::Tensor<double>::randNormal({5, 7}, 0.0, 1.0, rng);
    const auto b2 = nnet::Tensor<double>::randNormal({4, 7}, 0.0, 1.0, rng);
    const auto mm = nnet::matmul(a2, b2.matrixTranspose());
    const Eigen::MatrixXd ref2 = a2.toEigenMatrix() * b2.toEigenMatrix().transpose();
    EXPECT_TRUE(nnet::allClose(mm, nnet::Tensor<double>::fromEigen(ref2), 1e-12, 1e-12));

    // 2D @ 1D and 1D @ 2D.
    const auto xVec = nnet::Tensor<double>::randNormal({7}, 0.0, 1.0, rng);
    const auto mv = nnet::matmul(a2, xVec);
    EXPECT_EQ(mv.shape(), (nnet::Shape{5}));
    const Eigen::VectorXd refMv = a2.toEigenMatrix() * xVec.toEigenVector();
    EXPECT_TRUE(nnet::allClose(mv, nnet::Tensor<double>::fromEigen(refMv), 1e-12, 1e-12));

    const auto yVec = nnet::Tensor<double>::randNormal({5}, 0.0, 1.0, rng);
    const auto vm = nnet::matmul(yVec, a2);
    EXPECT_EQ(vm.shape(), (nnet::Shape{7}));
    const Eigen::VectorXd refVm = a2.toEigenMatrix().transpose() * yVec.toEigenVector();
    EXPECT_TRUE(nnet::allClose(vm, nnet::Tensor<double>::fromEigen(refVm), 1e-12, 1e-12));

    // 4D multi-head attention with broadcasted batch dims & transposed K: [2, 1, 3, 4] @ [1, 5, 6, 4]^T -> [2, 5, 3,
    // 6].
    const auto q = nnet::Tensor<double>::randNormal({2, 1, 3, 4}, 0.0, 1.0, rng);
    const auto k = nnet::Tensor<double>::randNormal({1, 5, 6, 4}, 0.0, 1.0, rng);
    const auto attn = nnet::matmul(q, k.matrixTranspose());
    ASSERT_EQ(attn.shape(), (nnet::Shape{2, 5, 3, 6}));
    for (std::size_t b = 0; b < 2; ++b) {
        for (std::size_t h = 0; h < 5; ++h) {
            const Eigen::MatrixXd qMat = q.select(0, static_cast<std::ptrdiff_t>(b)).select(0, 0).toEigenMatrix();
            const Eigen::MatrixXd kMat = k.select(0, 0).select(0, static_cast<std::ptrdiff_t>(h)).toEigenMatrix();
            const Eigen::MatrixXd ref = qMat * kMat.transpose();
            const auto actual =
                attn.select(0, static_cast<std::ptrdiff_t>(b)).select(0, static_cast<std::ptrdiff_t>(h));
            EXPECT_TRUE(nnet::allClose(actual, nnet::Tensor<double>::fromEigen(ref), 1e-12, 1e-12));
        }
    }

    // Empty contraction dimension K = 0 yields zeros; invalid dims throw.
    const auto zOut = nnet::matmul(nnet::Tensor<double>::zeros({2, 3, 0}), nnet::Tensor<double>::zeros({2, 0, 4}));
    EXPECT_EQ(zOut, nnet::Tensor<double>::zeros({2, 3, 4}));
    EXPECT_THROW((void)nnet::matmul(nnet::Tensor<double>::scalar(1.0), a2), std::invalid_argument);
    EXPECT_THROW((void)nnet::matmul(a2, a2), std::invalid_argument);
}

TEST(Einsum, CoreIdentitiesAttentionEllipsisAndHigherOrderPhysics) {
    std::mt19937 rng(2026U);

    // 1. Single-operand: transpose, diagonal, trace, batched trace, full sum.
    const auto m = nnet::Tensor<double>::randNormal({4, 4}, 0.0, 1.0, rng);
    EXPECT_TRUE(nnet::allClose(nnet::einsum("ij->ji", m), m.matrixTranspose(), 1e-14, 1e-14));
    const auto diag = nnet::einsum("ii->i", m);
    ASSERT_EQ(diag.shape(), (nnet::Shape{4}));
    double traceRef = 0.0;
    for (std::size_t i = 0; i < 4; ++i) {
        EXPECT_DOUBLE_EQ(diag.at(i), m.at(i, i));
        traceRef += m.at(i, i);
    }
    EXPECT_NEAR(nnet::einsum("ii->", m).item(), traceRef, 1e-13);
    EXPECT_NEAR(nnet::einsum("ij->", m).item(), nnet::sum(m).item(), 1e-13);

    // Batched trace via ellipsis: "...ii->..."
    const auto bm = nnet::Tensor<double>::randNormal({2, 3, 4, 4}, 0.0, 1.0, rng);
    const auto btr = nnet::einsum("...ii->...", bm);
    ASSERT_EQ(btr.shape(), (nnet::Shape{2, 3}));
    for (std::size_t b = 0; b < 2; ++b) {
        for (std::size_t c = 0; c < 3; ++c) {
            double ref = 0.0;
            for (std::size_t i = 0; i < 4; ++i) {
                ref += bm.at(b, c, i, i);
            }
            EXPECT_NEAR(btr.at(b, c), ref, 1e-12);
        }
    }

    // 2. Implicit & explicit matmul, outer, Hadamard, and 0-D scalar scaling.
    const auto a = nnet::Tensor<double>::randNormal({3, 5}, 0.0, 1.0, rng);
    const auto b = nnet::Tensor<double>::randNormal({5, 4}, 0.0, 1.0, rng);
    EXPECT_TRUE(nnet::allClose(nnet::einsum("ik,kj->ij", a, b), nnet::matmul(a, b), 1e-12, 1e-12));
    EXPECT_TRUE(nnet::allClose(nnet::einsum("ik,kj", a, b), nnet::matmul(a, b), 1e-12, 1e-12));
    EXPECT_TRUE(nnet::allClose(nnet::einsum("ij,ij->ij", a, a), a * a, 1e-13, 1e-13));
    EXPECT_TRUE(nnet::allClose(nnet::einsum(",ij->ij", nnet::Tensor<double>::scalar(2.5), a), a * 2.5, 1e-13, 1e-13));

    // 3. Multi-head attention & broadcasted ellipsis contraction.
    const auto q = nnet::Tensor<double>::randNormal({2, 3, 5, 4}, 0.0, 1.0, rng);
    const auto k = nnet::Tensor<double>::randNormal({2, 3, 6, 4}, 0.0, 1.0, rng);
    EXPECT_TRUE(
        nnet::allClose(nnet::einsum("bhqd,bhkd->bhqk", q, k), nnet::matmul(q, k.matrixTranspose()), 1e-12, 1e-12));
    const auto wShared = nnet::Tensor<double>::randNormal({4, 7}, 0.0, 1.0, rng);
    EXPECT_TRUE(nnet::allClose(nnet::einsum("...ij,jk->...ik", q, wShared), nnet::matmul(q, wShared), 1e-12, 1e-12));

    // 4. Rank-3 BEM Stresslet contraction: t_i = T_{ijk} n_j v_k (3-operand contraction vs direct loop oracle).
    const auto stresslet = nnet::Tensor<double>::randNormal({3, 3, 3}, 0.0, 1.0, rng);
    const auto normal = nnet::Tensor<double>::randNormal({3}, 0.0, 1.0, rng);
    const auto vel = nnet::Tensor<double>::randNormal({3}, 0.0, 1.0, rng);
    const auto traction = nnet::einsum("ijk,j,k->i", stresslet, normal, vel);
    ASSERT_EQ(traction.shape(), (nnet::Shape{3}));
    for (std::size_t i = 0; i < 3; ++i) {
        double ref = 0.0;
        for (std::size_t j = 0; j < 3; ++j) {
            for (std::size_t kk = 0; kk < 3; ++kk) {
                ref += stresslet.at(i, j, kk) * normal.at(j) * vel.at(kk);
            }
        }
        EXPECT_NEAR(traction.at(i), ref, 1e-12);
    }

    // 5. Rank-4 elasticity Hooke's law: sigma_{ij} = C_{ijkl} eps_{kl}.
    const auto stiff = nnet::Tensor<double>::randNormal({3, 3, 3, 3}, 0.0, 1.0, rng);
    const auto strain = nnet::Tensor<double>::randNormal({3, 3}, 0.0, 1.0, rng);
    const auto stress = nnet::einsum("ijkl,kl->ij", stiff, strain);
    ASSERT_EQ(stress.shape(), (nnet::Shape{3, 3}));
    for (std::size_t i = 0; i < 3; ++i) {
        for (std::size_t j = 0; j < 3; ++j) {
            double ref = 0.0;
            for (std::size_t kk = 0; kk < 3; ++kk) {
                for (std::size_t l = 0; l < 3; ++l) {
                    ref += stiff.at(i, j, kk, l) * strain.at(kk, l);
                }
            }
            EXPECT_NEAR(stress.at(i, j), ref, 1e-12);
        }
    }

    // 6. Rank-6 3D FMM M2L contraction: L_{abc} = K_{abcdef} M_{def}.
    const auto m2l = nnet::Tensor<double>::randNormal({2, 3, 2, 2, 2, 3}, 0.0, 1.0, rng);
    const auto multipole = nnet::Tensor<double>::randNormal({2, 2, 3}, 0.0, 1.0, rng);
    const auto local = nnet::einsum("abcdef,def->abc", m2l, multipole);
    ASSERT_EQ(local.shape(), (nnet::Shape{2, 3, 2}));
    for (std::size_t ia = 0; ia < 2; ++ia) {
        for (std::size_t ib = 0; ib < 3; ++ib) {
            for (std::size_t ic = 0; ic < 2; ++ic) {
                double ref = 0.0;
                for (std::size_t id = 0; id < 2; ++id) {
                    for (std::size_t ie = 0; ie < 2; ++ie) {
                        for (std::size_t imf = 0; imf < 3; ++imf) {
                            ref += m2l.at(ia, ib, ic, id, ie, imf) * multipole.at(id, ie, imf);
                        }
                    }
                }
                EXPECT_NEAR(local.at(ia, ib, ic), ref, 1e-12);
            }
        }
    }

    // 7. 4-operand trivariate CAD B-spline volume evaluation: p_c = P_{ijkc} N_i M_j L_k.
    const auto ctrlPts = nnet::Tensor<double>::randNormal({3, 2, 4, 3}, 0.0, 1.0, rng);
    const auto basisU = nnet::Tensor<double>::randNormal({3}, 0.0, 1.0, rng);
    const auto basisV = nnet::Tensor<double>::randNormal({2}, 0.0, 1.0, rng);
    const auto basisW = nnet::Tensor<double>::randNormal({4}, 0.0, 1.0, rng);
    const auto pt = nnet::einsum("ijkc,i,j,k->c", ctrlPts, basisU, basisV, basisW);
    ASSERT_EQ(pt.shape(), (nnet::Shape{3}));
    for (std::size_t c = 0; c < 3; ++c) {
        double ref = 0.0;
        for (std::size_t i = 0; i < 3; ++i) {
            for (std::size_t j = 0; j < 2; ++j) {
                for (std::size_t kk = 0; kk < 4; ++kk) {
                    ref += ctrlPts.at(i, j, kk, c) * basisU.at(i) * basisV.at(j) * basisW.at(kk);
                }
            }
        }
        EXPECT_NEAR(pt.at(c), ref, 1e-12);
    }

    // 8. Error validation (including whitespace-split multi-char tokens).
    EXPECT_THROW((void)nnet::einsum("ij,jk->ik", a, a), std::invalid_argument);         // dim mismatch 5 vs 3
    EXPECT_THROW((void)nnet::einsum("ij->ii", a), std::invalid_argument);               // duplicate output label
    EXPECT_THROW((void)nnet::einsum("ij->k", a), std::invalid_argument);                // unknown output label
    EXPECT_THROW((void)nnet::einsum("i..j->ij", a), std::invalid_argument);             // malformed ellipsis
    EXPECT_THROW((void)nnet::einsum("ijk->i", a), std::invalid_argument);               // rank mismatch
    EXPECT_THROW((void)nnet::einsum("ij - > ji", a), std::invalid_argument);            // whitespace inside '->'
    EXPECT_THROW((void)nnet::einsum(". . . ij -> . . . ji", a), std::invalid_argument); // whitespace inside '...'
}

TEST(TensorOps, ExtremeScaleVarianceStdDevNanPropagationAndIndexBounds) {
    // DoubleTraits: [-1e200, 1e200] has stdDev == 1e200 (fits in double), while naive sqSum overflows.
    const auto extremeDouble = nnet::Tensor<double>::fromVector({-1e200, 1e200, 1e200, 1e200}, {2, 2});
    const auto sdAxis = nnet::stdDev(extremeDouble, /*axis=*/1, /*unbiased=*/false);
    ASSERT_EQ(sdAxis.shape(), (nnet::Shape{2}));
    EXPECT_NEAR(sdAxis.at(0) / 1e200, 1.0, 1e-12);
    EXPECT_DOUBLE_EQ(sdAxis.at(1), 0.0); // constant row stays exact 0

    // FloatTraits: [1e25f..7e25f] has analytical mean=4e25f, stdDev=2e25f (naive float square overflows to Inf).
    const auto extremeFloat = nnet::Tensor<float>::fromList({1e25F, 2e25F, 3e25F, 4e25F, 5e25F, 6e25F, 7e25F});
    EXPECT_NEAR(nnet::stdDev(extremeFloat, /*unbiased=*/false).item() / 1e25F, 2.0F, 1e-5F);

    // Finite variance that fits in float: [1e15f, 3e15f] -> pop var = 1e30f, stdDev = 1e15f.
    const auto midFloat = nnet::Tensor<float>::fromList({1e15F, 3e15F});
    EXPECT_NEAR(nnet::var(midFloat, /*unbiased=*/false).item() / 1e30F, 1.0F, 1e-5F);

    // NaN propagation in full and axis max/min/var/stdDev.
    const auto withNan =
        nnet::Tensor<double>::fromVector({1.0, std::numeric_limits<double>::quiet_NaN(), 3.0, 4.0}, {2, 2});
    EXPECT_TRUE(std::isnan(nnet::max(withNan).item()));
    EXPECT_TRUE(std::isnan(nnet::min(withNan).item()));
    EXPECT_TRUE(std::isnan(nnet::max(withNan, 1).at(0)));
    EXPECT_DOUBLE_EQ(nnet::max(withNan, 1).at(1), 4.0);
    EXPECT_TRUE(std::isnan(nnet::min(withNan, 1).at(0)));
    EXPECT_DOUBLE_EQ(nnet::min(withNan, 1).at(1), 3.0);
    EXPECT_TRUE(std::isnan(nnet::var(withNan, 1).at(0)));
    EXPECT_TRUE(std::isnan(nnet::stdDev(withNan, 1).at(0)));

    // IndexTensor::at guards against mismatched manually constructed shape/values.
    const nnet::IndexTensor badIdx{.shape = {2, 3}, .values = {0, 1}};
    EXPECT_THROW((void)badIdx.at(1, 2), std::out_of_range);
}

TEST(SpatialOps, Im2ColCol2ImWorkedExampleConv2DAndExactAdjointIdentity) {
    // 1. Hand-worked 1x1x3x3 -> 2x2 kernel, stride 1, pad 0.
    std::vector<double> imgVals(9);
    std::iota(imgVals.begin(), imgVals.end(), 1.0); // [[1,2,3],[4,5,6],[7,8,9]]
    const auto img = nnet::Tensor<double>::fromVector(imgVals, {1, 1, 3, 3});
    const nnet::Conv2DParams p2x2{.kernelH = 2, .kernelW = 2, .strideH = 1, .strideW = 1, .padH = 0, .padW = 0};

    const auto cols = nnet::im2col(img, p2x2);
    ASSERT_EQ(cols.shape(), (nnet::Shape{1, 4, 4}));
    // Four 2x2 patches: [1,2,4,5], [2,3,5,6], [4,5,7,8], [5,6,8,9].
    EXPECT_DOUBLE_EQ(cols.at(0, 0, 0), 1.0);
    EXPECT_DOUBLE_EQ(cols.at(0, 1, 0), 2.0);
    EXPECT_DOUBLE_EQ(cols.at(0, 2, 0), 4.0);
    EXPECT_DOUBLE_EQ(cols.at(0, 3, 0), 5.0);
    EXPECT_DOUBLE_EQ(cols.at(0, 3, 3), 9.0);

    // 2. Direct 2D convolution oracle vs im2col + GEMM with padding, stride, and dilation.
    std::mt19937 rng(99U);
    const nnet::Conv2DParams convCfg{
        .kernelH = 2, .kernelW = 3, .strideH = 2, .strideW = 1, .padH = 1, .padW = 2, .dilationH = 2, .dilationW = 1};
    const auto x = nnet::Tensor<double>::randNormal({2, 3, 5, 6}, 0.0, 1.0, rng);
    const auto w = nnet::Tensor<double>::randNormal({4, 3, 2, 3}, 0.0, 1.0, rng);
    const auto [outH, outW] = nnet::conv2dOutputShape(5, 6, convCfg);

    const auto xCols = nnet::im2col(x, convCfg); // [2, 3*2*3, outH*outW]
    const auto wMat = w.reshape({4, 18});        // [4, 18]
    const auto yGemm = nnet::matmul(wMat, xCols).reshape({2, 4, outH, outW});

    // Independent 6-nested-loop direct Conv2D oracle.
    for (std::size_t n = 0; n < 2; ++n) {
        for (std::size_t oc = 0; oc < 4; ++oc) {
            for (std::size_t oh = 0; oh < outH; ++oh) {
                for (std::size_t ow = 0; ow < outW; ++ow) {
                    double acc = 0.0;
                    for (std::size_t ic = 0; ic < 3; ++ic) {
                        for (std::size_t kh = 0; kh < convCfg.kernelH; ++kh) {
                            const auto ih = static_cast<std::ptrdiff_t>(oh * convCfg.strideH + kh * convCfg.dilationH) -
                                            static_cast<std::ptrdiff_t>(convCfg.padH);
                            if (ih < 0 || ih >= 5) {
                                continue;
                            }
                            for (std::size_t kw = 0; kw < convCfg.kernelW; ++kw) {
                                const auto iw =
                                    static_cast<std::ptrdiff_t>(ow * convCfg.strideW + kw * convCfg.dilationW) -
                                    static_cast<std::ptrdiff_t>(convCfg.padW);
                                if (iw < 0 || iw >= 6) {
                                    continue;
                                }
                                acc += w.at(oc, ic, kh, kw) *
                                       x.at(n, ic, static_cast<std::size_t>(ih), static_cast<std::size_t>(iw));
                            }
                        }
                    }
                    EXPECT_NEAR(yGemm.at(n, oc, oh, ow), acc, 1e-12);
                }
            }
        }
    }

    // 3. Exact linear-operator adjoint identity: <im2col(X), Y> == <X, col2im(Y)> across geometries.
    const std::vector<nnet::Conv2DParams> geometries = {
        {.kernelH = 3, .kernelW = 3, .strideH = 1, .strideW = 1, .padH = 1, .padW = 1, .dilationH = 1, .dilationW = 1},
        {.kernelH = 2, .kernelW = 3, .strideH = 2, .strideW = 1, .padH = 1, .padW = 2, .dilationH = 1, .dilationW = 1},
        {.kernelH = 3, .kernelW = 2, .strideH = 1, .strideW = 2, .padH = 2, .padW = 1, .dilationH = 2, .dilationW = 2},
    };
    for (auto const& cfg : geometries) {
        const auto [oh, ow] = nnet::conv2dOutputShape(6, 7, cfg);
        const auto xRand = nnet::Tensor<double>::randNormal({2, 3, 6, 7}, 0.0, 1.0, rng);
        const auto yRand = nnet::Tensor<double>::randNormal({2, 3 * cfg.kernelH * cfg.kernelW, oh * ow}, 0.0, 1.0, rng);

        const auto imCols = nnet::im2col(xRand, cfg);
        const auto folded = nnet::col2im(yRand, 6, 7, cfg);
        ASSERT_EQ(folded.shape(), xRand.shape());

        const double lhs = nnet::sum(imCols * yRand).item();
        const double rhs = nnet::sum(xRand * folded).item();
        EXPECT_NEAR(lhs, rhs, 1e-11);
    }

    // 4. Invalid geometry & shape checks.
    EXPECT_THROW((void)nnet::im2col(nnet::Tensor<double>::zeros({3, 4}), p2x2), std::invalid_argument);
    EXPECT_THROW((void)nnet::conv2dOutputShape(2, 2, {.kernelH = 5, .kernelW = 5}), std::invalid_argument);
    EXPECT_THROW((void)nnet::conv2dOutputShape(4, 4, {.kernelH = 0, .kernelW = 3}), std::invalid_argument);
    EXPECT_THROW((void)nnet::col2im(nnet::Tensor<double>::zeros({1, 5, 4}), 3, 3, p2x2), std::invalid_argument);
}

} // namespace
