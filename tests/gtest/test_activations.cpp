#include "layers/activation-layer.hpp"
#include "utils/numeric-traits.hpp"

#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace {

using Traits = nnet::DoubleTraits;
using MatrixXd = Traits::MatrixXType;

template <typename ActType>
void expectFiniteDiffVjpMatches(ActType const& act, MatrixXd const& input, MatrixXd const& upstreamDelta,
                                double tol = 1e-6) {
    const MatrixXd output = act.forward(input);
    const MatrixXd analyticGrad = act.backward(input, output, upstreamDelta);
    ASSERT_EQ(analyticGrad.rows(), input.rows());
    ASSERT_EQ(analyticGrad.cols(), input.cols());

    constexpr double eps = 1e-6;
    MatrixXd numericGrad = MatrixXd::Zero(input.rows(), input.cols());
    for (Eigen::Index r = 0; r < input.rows(); ++r) {
        for (Eigen::Index c = 0; c < input.cols(); ++c) {
            MatrixXd xPlus = input;
            MatrixXd xMinus = input;
            xPlus(r, c) += eps;
            xMinus(r, c) -= eps;
            const MatrixXd yPlus = act.forward(xPlus);
            const MatrixXd yMinus = act.forward(xMinus);
            const double lossPlus = (yPlus.array() * upstreamDelta.array()).sum();
            const double lossMinus = (yMinus.array() * upstreamDelta.array()).sum();
            numericGrad(r, c) = (lossPlus - lossMinus) / (2.0 * eps);
        }
    }

    const double maxDiff = (analyticGrad - numericGrad).cwiseAbs().maxCoeff();
    EXPECT_LT(maxDiff, tol) << "Activation: " << ActType::typeName() << "\nAnalytic:\n"
                            << analyticGrad << "\nNumeric:\n"
                            << numericGrad;
}

MatrixXd makeTestInput() {
    MatrixXd x(5, 4);
    x << -1.7, 0.3, -0.4, 2.1, //
        0.8, -2.2, 1.1, -0.9,  //
        -0.5, 1.5, -1.3, 0.6,  //
        2.3, -0.7, 0.4, -1.8,  //
        -1.1, 0.9, 1.9, -0.25;
    return x;
}

MatrixXd makeNonUnitUpstream() {
    // Deliberately non-unit column sums so LogSoftMax VJP cannot accidentally pass.
    MatrixXd d(5, 4);
    d << 0.7, -1.2, 2.3, 0.4, //
        -0.5, 0.8, -0.3, 1.9, //
        1.4, -0.6, 0.9, -2.1, //
        -0.9, 1.7, -1.5, 0.2, //
        0.3, -0.4, 0.8, 1.1;
    return d;
}

TEST(Activations, FiniteDifferenceGradientsAllStateless) {
    const MatrixXd x = makeTestInput();
    const MatrixXd d = makeNonUnitUpstream();

    expectFiniteDiffVjpMatches(nnet::IdentityActivation<Traits>{}, x, d);
    expectFiniteDiffVjpMatches(nnet::LogisticActivation<Traits>{}, x, d);
    expectFiniteDiffVjpMatches(nnet::TanHActivation<Traits>{}, x, d);
    expectFiniteDiffVjpMatches(nnet::ArcTanActivation<Traits>{}, x, d);
    expectFiniteDiffVjpMatches(nnet::ReLUActivation<Traits>{}, x, d);
    expectFiniteDiffVjpMatches(nnet::LeakyReLUActivation<Traits>{0.0}, x, d);
    expectFiniteDiffVjpMatches(nnet::LeakyReLUActivation<Traits>{0.2}, x, d);
    expectFiniteDiffVjpMatches(nnet::ELUActivation<Traits>{0.0}, x, d);
    expectFiniteDiffVjpMatches(nnet::ELUActivation<Traits>{1.5}, x, d);
    expectFiniteDiffVjpMatches(nnet::GELUActivation<Traits>{}, x, d);
    expectFiniteDiffVjpMatches(nnet::SiLUActivation<Traits>{}, x, d);
    expectFiniteDiffVjpMatches(nnet::SinActivation<Traits>{1.0}, x, d);
    expectFiniteDiffVjpMatches(nnet::SinActivation<Traits>{3.5}, x, d);
    expectFiniteDiffVjpMatches(nnet::SinActivation<Traits>{30.0}, x, d, 1e-4);
    expectFiniteDiffVjpMatches(nnet::SoftMaxActivation<Traits>{}, x, d);
    expectFiniteDiffVjpMatches(nnet::LogSoftMaxActivation<Traits>{}, x, d);
}

TEST(Activations, ReLUZerosNegativeInputGradients) {
    nnet::ReLUActivation<Traits> relu;
    MatrixXd x(4, 1);
    x << -3.0, -0.001, 0.0, 2.5;
    MatrixXd d(4, 1);
    d << 5.0, 7.0, 9.0, 11.0;

    const MatrixXd y = relu.forward(x);
    const MatrixXd g = relu.backward(x, y, d);

    EXPECT_DOUBLE_EQ(y(0, 0), 0.0);
    EXPECT_DOUBLE_EQ(y(1, 0), 0.0);
    EXPECT_DOUBLE_EQ(y(2, 0), 0.0);
    EXPECT_DOUBLE_EQ(y(3, 0), 2.5);

    EXPECT_DOUBLE_EQ(g(0, 0), 0.0);
    EXPECT_DOUBLE_EQ(g(1, 0), 0.0);
    EXPECT_DOUBLE_EQ(g(2, 0), 0.0);
    EXPECT_DOUBLE_EQ(g(3, 0), 11.0);
}

TEST(Activations, PReLUInputAndAlphaGradients) {
    const MatrixXd x = makeTestInput();
    const MatrixXd d = makeNonUnitUpstream();

    nnet::ActivationLayer<Traits, nnet::PReLUActivation> layer(5, nnet::PReLUActivation<Traits>(0.3));
    const MatrixXd y = layer.forward(x);
    const MatrixXd analyticInputGrad = layer.backward(d);
    const double analyticAlphaGrad = layer.activation().alphaGrad();

    // Verify input gradient via finite differences.
    expectFiniteDiffVjpMatches(layer.activation(), x, d);
    EXPECT_LT((analyticInputGrad - layer.activation().backward(x, y, d)).cwiseAbs().maxCoeff(), 1e-12);

    // Verify dL/d(alpha) via central finite differences.
    constexpr double eps = 1e-6;
    nnet::PReLUActivation<Traits> plusAct(0.3 + eps);
    nnet::PReLUActivation<Traits> minusAct(0.3 - eps);
    const double lossPlus = (plusAct.forward(x).array() * d.array()).sum();
    const double lossMinus = (minusAct.forward(x).array() * d.array()).sum();
    const double numericAlphaGrad = (lossPlus - lossMinus) / (2.0 * eps);

    EXPECT_NEAR(analyticAlphaGrad, numericAlphaGrad, 1e-7);
}

TEST(Activations, ExtremeValuesStayFinite) {
    MatrixXd extreme(3, 2);
    extreme << 1000.0, -1000.0, //
        1001.0, -999.0,         //
        999.0, -1001.0;

    const MatrixXd sig = nnet::LogisticActivation<Traits>{}.forward(extreme);
    EXPECT_TRUE(sig.allFinite());
    EXPECT_DOUBLE_EQ(sig(0, 0), 1.0);
    EXPECT_DOUBLE_EQ(sig(0, 1), 0.0);

    const MatrixXd elu = nnet::ELUActivation<Traits>{1.0}.forward(extreme);
    EXPECT_TRUE(elu.allFinite());
    EXPECT_DOUBLE_EQ(elu(0, 0), 1000.0);
    EXPECT_NEAR(elu(0, 1), -1.0, 1e-12);

    const nnet::SiLUActivation<Traits> siluAct;
    const MatrixXd siluOut = siluAct.forward(extreme);
    const MatrixXd siluGrad = siluAct.backward(extreme, siluOut, MatrixXd::Ones(3, 2));
    EXPECT_TRUE(siluOut.allFinite());
    EXPECT_TRUE(siluGrad.allFinite());
    EXPECT_DOUBLE_EQ(siluOut(0, 0), 1000.0);
    EXPECT_DOUBLE_EQ(siluOut(0, 1), 0.0);
    EXPECT_DOUBLE_EQ(siluGrad(0, 0), 1.0);
    EXPECT_DOUBLE_EQ(siluGrad(0, 1), 0.0);

    const MatrixXd sm = nnet::SoftMaxActivation<Traits>{}.forward(extreme);
    EXPECT_TRUE(sm.allFinite());
    for (Eigen::Index c = 0; c < sm.cols(); ++c) {
        EXPECT_NEAR(sm.col(c).sum(), 1.0, 1e-12);
    }

    const MatrixXd lsm = nnet::LogSoftMaxActivation<Traits>{}.forward(extreme);
    EXPECT_TRUE(lsm.allFinite());
    for (Eigen::Index c = 0; c < lsm.cols(); ++c) {
        EXPECT_NEAR(lsm.col(c).array().exp().sum(), 1.0, 1e-12);
    }
}

TEST(Activations, ParameterValidationAndLayerContracts) {
    EXPECT_THROW((nnet::LeakyReLUActivation<Traits>(-0.1)), std::invalid_argument);
    EXPECT_THROW((nnet::ELUActivation<Traits>(-1.0)), std::invalid_argument);
    EXPECT_THROW((nnet::SinActivation<Traits>(0.0)), std::invalid_argument);
    EXPECT_THROW((nnet::SinActivation<Traits>(-5.0)), std::invalid_argument);
    EXPECT_THROW((nnet::SinActivation<Traits>(std::numeric_limits<double>::quiet_NaN())), std::invalid_argument);
    EXPECT_THROW((nnet::ActivationLayer<Traits, nnet::ReLUActivation>(0)), std::invalid_argument);

    const nnet::SinActivation<Traits> siren(30.0);
    EXPECT_DOUBLE_EQ(siren.omega0(), 30.0);
    EXPECT_DOUBLE_EQ(siren.toConfig().at("omega0").get<double>(), 30.0);
    EXPECT_EQ(siren, nnet::SinActivation<Traits>(30.0));
    EXPECT_NE(siren, nnet::SinActivation<Traits>(1.0));

    nnet::ActivationLayer<Traits, nnet::ReLUActivation> layer(4);
    const MatrixXd badShape = MatrixXd::Ones(3, 2);
    EXPECT_THROW((void)layer.predict(badShape), std::invalid_argument);
    EXPECT_THROW((void)layer.forward(badShape), std::invalid_argument);
    EXPECT_THROW((void)layer.backward(MatrixXd::Ones(4, 2)), std::logic_error);

    std::ostringstream oss;
    layer.printLayerInfo(oss);
    EXPECT_NE(oss.str().find("relu"), std::string::npos);
    EXPECT_NE(oss.str().find("4"), std::string::npos);
}

} // namespace
