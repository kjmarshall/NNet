#include "layers/activation-layer.hpp"
#include "loss/loss-function.hpp"
#include "utils/numeric-traits.hpp"

#include <gtest/gtest.h>
#include <stdexcept>

namespace {

using Traits = nnet::DoubleTraits;
using MatrixXd = Traits::MatrixXType;

template <typename LossType>
void expectLossFiniteDiffMatches(LossType const& lossFn, MatrixXd const& output, MatrixXd const& target,
                                 double tol = 1e-6) {
    const MatrixXd analyticGrad = lossFn.gradLoss(output, target);
    ASSERT_EQ(analyticGrad.rows(), output.rows());
    ASSERT_EQ(analyticGrad.cols(), output.cols());

    constexpr double eps = 1e-6;
    MatrixXd numericGrad = MatrixXd::Zero(output.rows(), output.cols());
    for (Eigen::Index r = 0; r < output.rows(); ++r) {
        for (Eigen::Index c = 0; c < output.cols(); ++c) {
            MatrixXd yPlus = output;
            MatrixXd yMinus = output;
            yPlus(r, c) += eps;
            yMinus(r, c) -= eps;
            numericGrad(r, c) = (lossFn.loss(yPlus, target) - lossFn.loss(yMinus, target)) / (2.0 * eps);
        }
    }

    const double maxDiff = (analyticGrad - numericGrad).cwiseAbs().maxCoeff();
    EXPECT_LT(maxDiff, tol) << "Analytic:\n" << analyticGrad << "\nNumeric:\n" << numericGrad;
}

TEST(Losses, MSEFiniteDiffAndValue) {
    nnet::MSELoss<Traits> mse;
    MatrixXd output(3, 2);
    output << 1.0, -2.0, //
        0.5, 3.0,        //
        -1.5, 0.25;
    MatrixXd target(3, 2);
    target << 0.0, -1.0, //
        1.5, 1.0,        //
        -0.5, 0.25;

    const double expected = 0.5 * (output - target).squaredNorm() / 2.0;
    EXPECT_NEAR(mse.loss(output, target), expected, 1e-12);
    expectLossFiniteDiffMatches(mse, output, target);
}

TEST(Losses, BinaryCrossEntropyFiniteDiffAndClamping) {
    nnet::BinaryCrossEntropyLoss<Traits> bce;
    MatrixXd output(3, 2);
    output << 0.2, 0.85, //
        0.7, 0.15,       //
        0.55, 0.9;
    MatrixXd target(3, 2);
    target << 0.0, 1.0, //
        1.0, 0.0,       //
        1.0, 1.0;

    // Spot-check single term against -t*log(p) - (1-t)*log(1-p).
    MatrixXd singleP(1, 1);
    singleP << 0.8;
    MatrixXd singleT(1, 1);
    singleT << 1.0;
    EXPECT_NEAR(bce.loss(singleP, singleT), -std::log(0.8), 1e-12);

    expectLossFiniteDiffMatches(bce, output, target);

    // Extreme 0 and 1 probabilities must not produce NaN or Inf.
    MatrixXd boundary(2, 1);
    boundary << 0.0, 1.0;
    MatrixXd boundaryTarget(2, 1);
    boundaryTarget << 1.0, 0.0;
    EXPECT_TRUE(std::isfinite(bce.loss(boundary, boundaryTarget)));
    EXPECT_TRUE(bce.gradLoss(boundary, boundaryTarget).allFinite());
}

TEST(Losses, CrossEntropyFiniteDiffAndClamping) {
    nnet::CrossEntropyLoss<Traits> ce;
    MatrixXd output(3, 2);
    output << 0.1, 0.7, //
        0.6, 0.2,       //
        0.3, 0.1;
    MatrixXd target(3, 2);
    target << 0.0, 1.0, //
        1.0, 0.0,       //
        0.0, 0.0;

    expectLossFiniteDiffMatches(ce, output, target);

    MatrixXd zeroProb(2, 1);
    zeroProb << 0.0, 1.0;
    MatrixXd oneHot(2, 1);
    oneHot << 1.0, 0.0;
    EXPECT_TRUE(std::isfinite(ce.loss(zeroProb, oneHot)));
    EXPECT_TRUE(ce.gradLoss(zeroProb, oneHot).allFinite());
}

TEST(Losses, LogCrossEntropyWithLogSoftMaxMatchesSoftMaxMinusTarget) {
    nnet::LogSoftMaxActivation<Traits> logSoftMax;
    nnet::SoftMaxActivation<Traits> softMax;
    nnet::LogCrossEntropyLoss<Traits> nll;

    MatrixXd logits(4, 3);
    logits << 1.2, -0.5, 0.3, //
        -0.4, 2.1, -1.1,      //
        0.7, 0.2, 1.8,        //
        -1.5, -0.3, 0.0;
    MatrixXd oneHot(4, 3);
    oneHot << 0.0, 1.0, 0.0, //
        1.0, 0.0, 0.0,       //
        0.0, 0.0, 1.0,       //
        0.0, 0.0, 0.0;

    const MatrixXd logProbs = logSoftMax.forward(logits);
    expectLossFiniteDiffMatches(nll, logProbs, oneHot);

    const MatrixXd gradLogProbs = nll.gradLoss(logProbs, oneHot);
    const MatrixXd gradLogits = logSoftMax.backward(logits, logProbs, gradLogProbs);
    const MatrixXd expectedGrad = (softMax.forward(logits) - oneHot) / 3.0;

    EXPECT_LT((gradLogits - expectedGrad).cwiseAbs().maxCoeff(), 1e-12);
}

TEST(Losses, RejectsInvalidShapes) {
    nnet::MSELoss<Traits> mse;
    EXPECT_THROW((void)mse.loss(MatrixXd::Ones(2, 3), MatrixXd::Ones(3, 2)), std::invalid_argument);
    EXPECT_THROW((void)mse.loss(MatrixXd{}, MatrixXd{}), std::invalid_argument);
}

} // namespace
