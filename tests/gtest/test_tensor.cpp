#include "serialization/safetensors.hpp"
#include "tensor/tensor.hpp"

#include <cmath>
#include <cstddef>
#include <Eigen/Core>
#include <gtest/gtest.h>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace {

TEST(TensorCore, FactoriesScalarsEmptyAndEigenInterop) {
    // Default tensor is empty 1-D.
    const nnet::Tensor<double> empty;
    EXPECT_EQ(empty.rank(), 1U);
    EXPECT_EQ(empty.numel(), 0U);
    EXPECT_TRUE(empty.empty());
    EXPECT_TRUE(empty.isContiguous());
    EXPECT_THROW((void)empty.item(), std::invalid_argument);

    // 0-D scalar tensor.
    auto s = nnet::Tensor<double>::scalar(3.25);
    EXPECT_EQ(s.rank(), 0U);
    EXPECT_EQ(s.numel(), 1U);
    EXPECT_FALSE(s.empty());
    EXPECT_TRUE(s.isContiguous());
    EXPECT_DOUBLE_EQ(s.item(), 3.25);
    EXPECT_THROW((void)s.size(0), std::out_of_range);

    // Zero-sized dimension tensor [2, 0, 3].
    const auto z = nnet::Tensor<double>::zeros({2, 0, 3});
    EXPECT_EQ(z.rank(), 3U);
    EXPECT_EQ(z.numel(), 0U);
    EXPECT_TRUE(z.empty());
    EXPECT_TRUE(z.isContiguous());
    EXPECT_EQ(z.clone().shape(), (nnet::Shape{2, 0, 3}));

    // arange, linspace, eye, full.
    const auto ar = nnet::Tensor<double>::arange(1.0, 5.0, 1.5);
    ASSERT_EQ(ar.shape(), (nnet::Shape{3}));
    EXPECT_DOUBLE_EQ(ar.at(0), 1.0);
    EXPECT_DOUBLE_EQ(ar.at(1), 2.5);
    EXPECT_DOUBLE_EQ(ar.at(2), 4.0);

    const auto lin = nnet::Tensor<double>::linspace(-1.0, 1.0, 5);
    ASSERT_EQ(lin.shape(), (nnet::Shape{5}));
    EXPECT_DOUBLE_EQ(lin.at(0), -1.0);
    EXPECT_DOUBLE_EQ(lin.at(2), 0.0);
    EXPECT_DOUBLE_EQ(lin.at(4), 1.0);

    // Extreme-span linspace and float arange must not overflow intermediate (end - start).
    const auto extremeLin = nnet::Tensor<double>::linspace(-1e308, 1e308, 3);
    EXPECT_DOUBLE_EQ(extremeLin.at(0), -1e308);
    EXPECT_DOUBLE_EQ(extremeLin.at(1), 0.0);
    EXPECT_DOUBLE_EQ(extremeLin.at(2), 1e308);
    const auto extremeFloatArange = nnet::Tensor<float>::arange(-2e38F, 2e38F, 1e38F);
    ASSERT_EQ(extremeFloatArange.shape(), (nnet::Shape{4}));
    EXPECT_FLOAT_EQ(extremeFloatArange.at(0), -2e38F);
    EXPECT_FLOAT_EQ(extremeFloatArange.at(2), 0.0F);

    // 0-D scalar flatten validates startAxis/endAxis rather than silently ignoring out-of-range axes.
    EXPECT_EQ(s.flatten(0, 0).shape(), (nnet::Shape{1}));
    EXPECT_THROW((void)s.flatten(2, 3), std::out_of_range);
    EXPECT_THROW((void)s.flatten(-2, 0), std::out_of_range);

    const auto id = nnet::Tensor<double>::eye(3, 4);
    EXPECT_EQ(id.shape(), (nnet::Shape{3, 4}));
    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t c = 0; c < 4; ++c) {
            EXPECT_DOUBLE_EQ(id.at(r, c), (r == c) ? 1.0 : 0.0);
        }
    }

    // Eigen matrix and vector interop preserves exact row-major / col-major entries.
    Eigen::MatrixXd mat(2, 3);
    mat << 1.0, 2.0, 3.0, 4.0, 5.0, 6.0;
    const auto tMat = nnet::Tensor<double>::fromEigen(mat);
    EXPECT_EQ(tMat.shape(), (nnet::Shape{2, 3}));
    EXPECT_DOUBLE_EQ(tMat.at(0, 2), 3.0);
    EXPECT_DOUBLE_EQ(tMat.at(1, 0), 4.0);
    EXPECT_EQ(tMat.toEigenMatrix(), mat);

    Eigen::VectorXf vec(4);
    vec << 1.5F, -2.5F, 3.0F, 0.25F;
    const auto tVec = nnet::Tensor<float>::fromEigen(vec);
    EXPECT_EQ(tVec.shape(), (nnet::Shape{4}));
    EXPECT_EQ(tVec.toEigenVector(), vec);

    // Deterministic RNG factories.
    std::mt19937 rng1(123U);
    std::mt19937 rng2(123U);
    EXPECT_EQ(nnet::Tensor<double>::randUniform({2, 3, 4}, -1.0, 1.0, rng1),
              nnet::Tensor<double>::randUniform({2, 3, 4}, -1.0, 1.0, rng2));
    EXPECT_EQ(nnet::Tensor<double>::randNormal({2, 3}, 0.0, 1.0, rng1),
              nnet::Tensor<double>::randNormal({2, 3}, 0.0, 1.0, rng2));
}

TEST(TensorCore, ZeroCopyViewsPermuteReshapeAndAliasing) {
    std::vector<double> vals(24);
    std::iota(vals.begin(), vals.end(), 0.0);
    auto base = nnet::Tensor<double>::fromVector(vals, {2, 3, 4});

    // Permute is zero-copy and shares storage.
    auto perm = base.permute({0, 2, 1});
    EXPECT_EQ(perm.shape(), (nnet::Shape{2, 4, 3}));
    EXPECT_EQ(perm.strides(), (nnet::Strides{12, 1, 4}));
    EXPECT_FALSE(perm.isContiguous());
    EXPECT_TRUE(perm.sharesStorageWith(base));
    EXPECT_DOUBLE_EQ(perm.at(1, 3, 2), base.at(1, 2, 3));

    // Mutating through view updates base storage in place.
    perm.at(1, 3, 2) = -99.0;
    EXPECT_DOUBLE_EQ(base.at(1, 2, 3), -99.0);

    // Clone breaks aliasing and materializes C-contiguous layout.
    auto cloned = perm.clone();
    EXPECT_TRUE(cloned.isContiguous());
    EXPECT_FALSE(cloned.sharesStorageWith(base));
    EXPECT_EQ(cloned, perm);
    cloned.at(1, 3, 2) = 555.0;
    EXPECT_DOUBLE_EQ(base.at(1, 2, 3), -99.0);

    // contiguous() is zero-copy when already contiguous.
    auto cBase = base.contiguous();
    EXPECT_TRUE(cBase.sharesStorageWith(base));
    auto cPerm = perm.contiguous();
    EXPECT_FALSE(cPerm.sharesStorageWith(perm));
    EXPECT_TRUE(cPerm.isContiguous());
    EXPECT_EQ(cPerm, perm);

    // view() rejects stride-incompatible reshapes, while reshape() falls back to copy.
    EXPECT_THROW((void)perm.view({8, 3}), std::runtime_error);
    auto reshaped = perm.reshape({8, 3});
    EXPECT_EQ(reshaped.shape(), (nnet::Shape{8, 3}));
    EXPECT_TRUE(reshaped.isContiguous());
    EXPECT_FALSE(reshaped.sharesStorageWith(perm));
    EXPECT_DOUBLE_EQ(reshaped.at(7, 2), -99.0);

    // view() supports -1 inference and zero-copy chunk splitting.
    auto flat = base.view({2, -1});
    EXPECT_EQ(flat.shape(), (nnet::Shape{2, 12}));
    EXPECT_TRUE(flat.sharesStorageWith(base));
    EXPECT_DOUBLE_EQ(flat.at(1, 11), -99.0);

    // squeeze / unsqueeze / flatten / transpose / matrixTranspose.
    auto unsq = base.unsqueeze(1);
    EXPECT_EQ(unsq.shape(), (nnet::Shape{2, 1, 3, 4}));
    EXPECT_TRUE(unsq.sharesStorageWith(base));
    EXPECT_EQ(unsq.squeeze(1), base);
    EXPECT_THROW((void)base.squeeze(0), std::invalid_argument);
    EXPECT_EQ(base.matrixTranspose(), perm);
    EXPECT_EQ(base.flatten(1, 2), flat);
}

TEST(TensorCore, SlicingNegativeStepsSelectAndBroadcasting) {
    std::vector<double> vals(20);
    std::iota(vals.begin(), vals.end(), 0.0);
    const auto mat = nnet::Tensor<double>::fromVector(vals, {4, 5});

    // Sub-matrix slice with step 2.
    const auto sub = mat.slice({nnet::Slice{1, 4, 2}, nnet::Slice{1, 5, 2}});
    EXPECT_EQ(sub.shape(), (nnet::Shape{2, 2}));
    EXPECT_TRUE(sub.sharesStorageWith(mat));
    EXPECT_DOUBLE_EQ(sub.at(0, 0), mat.at(1, 1));
    EXPECT_DOUBLE_EQ(sub.at(0, 1), mat.at(1, 3));
    EXPECT_DOUBLE_EQ(sub.at(1, 0), mat.at(3, 1));
    EXPECT_DOUBLE_EQ(sub.at(1, 1), mat.at(3, 3));

    // Negative step reverses axis zero-copy; double reversal recovers original.
    const auto rev =
        mat.slice({nnet::Slice{std::nullopt, std::nullopt, -1}, nnet::Slice{std::nullopt, std::nullopt, -1}});
    EXPECT_EQ(rev.shape(), mat.shape());
    EXPECT_TRUE(rev.sharesStorageWith(mat));
    for (std::size_t r = 0; r < 4; ++r) {
        for (std::size_t c = 0; c < 5; ++c) {
            EXPECT_DOUBLE_EQ(rev.at(r, c), mat.at(3 - r, 4 - c));
        }
    }
    const auto doubleRev =
        rev.slice({nnet::Slice{std::nullopt, std::nullopt, -1}, nnet::Slice{std::nullopt, std::nullopt, -1}});
    EXPECT_EQ(doubleRev, mat);

    // Empty slice and huge step with len <= 1 remain bounds-safe.
    const auto emptySlice = mat.slice({nnet::Slice{3, 1, 1}});
    EXPECT_EQ(emptySlice.shape(), (nnet::Shape{0, 5}));
    EXPECT_TRUE(emptySlice.empty());
    const auto hugeStep = mat.slice({nnet::Slice{0, 1, std::numeric_limits<std::ptrdiff_t>::max()}});
    EXPECT_EQ(hugeStep.shape(), (nnet::Shape{1, 5}));
    EXPECT_DOUBLE_EQ(hugeStep.at(0, 4), 4.0);
    const auto minNegStep =
        mat.slice({nnet::Slice{std::nullopt, std::nullopt, std::numeric_limits<std::ptrdiff_t>::min()}});
    EXPECT_EQ(minNegStep.shape(), (nnet::Shape{1, 5}));
    EXPECT_DOUBLE_EQ(minNegStep.at(0, 0), 15.0);
    EXPECT_THROW((void)mat.slice({nnet::Slice{0, 2, 0}}), std::invalid_argument);

    // allClose validates tolerances and handles non-contiguous broadcast views without copies.
    EXPECT_THROW((void)nnet::allClose(mat, mat, -1e-5, 1e-8), std::invalid_argument);
    EXPECT_THROW((void)nnet::allClose(mat, mat, 1e-5, std::numeric_limits<double>::quiet_NaN()), std::invalid_argument);
    EXPECT_TRUE(nnet::allClose(rev, rev.clone(), 1e-12, 1e-12));

    // select() with negative axis/index.
    const auto lastCol = mat.select(-1, -1);
    EXPECT_EQ(lastCol.shape(), (nnet::Shape{4}));
    EXPECT_TRUE(lastCol.sharesStorageWith(mat));
    EXPECT_DOUBLE_EQ(lastCol.at(0), 4.0);
    EXPECT_DOUBLE_EQ(lastCol.at(3), 19.0);

    // NumPy broadcasting rules including 0-sized dims and stride-0 zero-copy broadcastTo.
    EXPECT_EQ(nnet::broadcastShapes({2, 1, 4}, {3, 1}), (nnet::Shape{2, 3, 4}));
    EXPECT_EQ(nnet::broadcastShapes({0, 1}, {1, 5}), (nnet::Shape{0, 5}));
    EXPECT_THROW((void)nnet::broadcastShapes({0, 2}, {3, 2}), std::invalid_argument);

    const auto rowVec = nnet::Tensor<double>::fromList({10.0, 20.0, 30.0});
    const auto bcast = rowVec.broadcastTo({2, 4, 3});
    EXPECT_EQ(bcast.shape(), (nnet::Shape{2, 4, 3}));
    EXPECT_EQ(bcast.strides(), (nnet::Strides{0, 0, 1}));
    EXPECT_TRUE(bcast.sharesStorageWith(rowVec));
    EXPECT_FALSE(bcast.isContiguous());
    EXPECT_DOUBLE_EQ(bcast.at(1, 3, 2), 30.0);
    EXPECT_THROW((void)bcast.view({24}), std::runtime_error);
    EXPECT_EQ(bcast.reshape({8, 3}).at(7, 1), 20.0);
}

TEST(TensorCore, NativeNDSafetensorsRoundTripAndValidation) {
    std::mt19937 rng(2026U);
    const auto t0 = nnet::Tensor<double>::scalar(-7.125);
    const auto t1 = nnet::Tensor<float>::fromList({1.25F, -0.5F, 3.75F});
    const auto t4 = nnet::Tensor<double>::randUniform({2, 3, 4, 5}, -2.0, 2.0, rng);
    const auto t4Perm = t4.permute({0, 2, 3, 1}); // non-contiguous 4-D view
    const auto t6 = nnet::Tensor<double>::randUniform({2, 2, 2, 2, 2, 2}, -1.0, 1.0, rng);
    const auto tEmpty = nnet::Tensor<double>::zeros({2, 0, 3});

    nnet::safetensors::SafetensorsFile outFile;
    outFile.metadata["format"] = "nnet-nd-test";
    outFile.tensors["scalar0d"] = nnet::safetensors::packTensor(t0);
    outFile.tensors["vec1d_f32"] = nnet::safetensors::packTensor(t1);
    outFile.tensors["nchw4d"] = nnet::safetensors::packTensor(t4);
    outFile.tensors["nhwc4d_view"] = nnet::safetensors::packTensor(t4Perm);
    outFile.tensors["m2l6d"] = nnet::safetensors::packTensor(t6);
    outFile.tensors["empty3d"] = nnet::safetensors::packTensor(tEmpty);

    std::stringstream ss;
    nnet::safetensors::writeSafetensors(ss, outFile);
    const auto inFile = nnet::safetensors::readSafetensors(ss);

    EXPECT_EQ(inFile.metadata.at("format"), "nnet-nd-test");
    EXPECT_EQ(nnet::safetensors::unpackTensor<double>(inFile.tensors.at("scalar0d")), t0);
    EXPECT_EQ(nnet::safetensors::unpackTensor<float>(inFile.tensors.at("vec1d_f32")), t1);
    EXPECT_EQ(nnet::safetensors::unpackTensor<double>(inFile.tensors.at("nchw4d")), t4);
    EXPECT_EQ(nnet::safetensors::unpackTensor<double>(inFile.tensors.at("nhwc4d_view")), t4Perm);
    EXPECT_EQ(nnet::safetensors::unpackTensor<double>(inFile.tensors.at("m2l6d")), t6);
    EXPECT_EQ(nnet::safetensors::unpackTensor<double>(inFile.tensors.at("empty3d")), tEmpty);

    // Dtype mismatch must throw cleanly.
    EXPECT_THROW((void)nnet::safetensors::unpackTensor<float>(inFile.tensors.at("nchw4d")), std::invalid_argument);
    EXPECT_THROW((void)nnet::safetensors::unpackTensor<double>(inFile.tensors.at("vec1d_f32")), std::invalid_argument);
}

} // namespace
