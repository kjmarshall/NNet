#pragma once

#include "autograd/autograd-ops.hpp"
#include "autograd/variable.hpp"
#include "tensor/tensor.hpp"
#include "utils/concepts.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace nnet::autograd {

struct GradCheckConfig {
    double eps{1e-6};
    double rtol{1e-4};
    double atol{1e-5};
};

struct GradCheckResult {
    bool passed{false};
    double maxAbsError{0.0};
    double maxRelError{0.0};
    std::size_t failingInputIndex{0};
    std::size_t failingFlatIndex{0};
    std::string message;
};

namespace details {

/// Builds a deterministic non-uniform weight tensor so non-scalar outputs test full JVP/VJP structure.
template <FloatingScalar T> [[nodiscard]] Tensor<T> deterministicCheckWeights(Shape const& shape) {
    const std::size_t n = nnet::tensor::details::checkedProduct(shape);
    std::vector<T> vals(n);
    for (std::size_t i = 0; i < n; ++i) {
        vals[i] = static_cast<T>(std::sin(1.0 + 0.37 * static_cast<double>(i + 1)));
    }
    return Tensor<T>::fromVector(std::move(vals), shape);
}

} // namespace details

/**
 * Automated central finite-difference gradient-check harness for arbitrary branching/merging
 * autograd computation graphs and custom VJP/adjoint nodes.
 *
 * Evaluates `fn(inputs)` (returning a scalar or arbitrary-rank Variable<T>), reduces non-scalar
 * outputs with deterministic non-uniform weights to form a scalar objective J, and compares
 * reverse-mode autograd gradients against central differences (J(x + eps) - J(x - eps)) / (2 * eps)
 * for every element of every input with `requiresGrad() == true`.
 */
template <FloatingScalar T, typename Fn>
[[nodiscard]] GradCheckResult gradCheck(Fn&& fn, std::vector<Variable<T>> const& inputs,
                                        GradCheckConfig const& cfg = {}) {
    if (!std::isfinite(cfg.eps) || cfg.eps <= 0.0 || !std::isfinite(cfg.rtol) || cfg.rtol < 0.0 ||
        !std::isfinite(cfg.atol) || cfg.atol < 0.0) {
        throw std::invalid_argument("gradCheck requires positive finite eps and non-negative finite tolerances");
    }
    const auto epsT = static_cast<T>(cfg.eps);
    if (!std::isfinite(epsT) || epsT <= T{0}) {
        throw std::invalid_argument("gradCheck eps underflowed to zero or is non-finite for scalar type");
    }
    const double twoEps = 2.0 * static_cast<double>(epsT);

    // Clone leaves so gradCheck never mutates caller's Variables or existing .grad() buffers.
    std::vector<Variable<T>> leafInputs;
    leafInputs.reserve(inputs.size());
    for (auto const& inp : inputs) {
        leafInputs.push_back(inp.cloneLeaf(inp.requiresGrad()));
    }

    bool scalarOut = false;
    Tensor<T> weights;
    std::vector<Variable<T>> analyticGrads;
    {
        // Always enable grad for the analytic pass so gradCheck works even inside a NoGradGuard scope.
        EnableGradGuard enableAnalytic;
        const Variable<T> out = fn(leafInputs);
        if (!out.defined()) {
            throw std::invalid_argument("gradCheck objective returned an undefined Variable");
        }
        scalarOut = (out.numel() == 1);
        weights = scalarOut ? Tensor<T>::ones(out.shape()) : details::deterministicCheckWeights<T>(out.shape());
        const Variable<T> obj =
            scalarOut ? ((out.rank() == 0) ? out : sum(out)) : sum(mul(out, Variable<T>::constant(weights)));
        analyticGrads = grad(obj, leafInputs, {}, /*createGraph=*/false, /*allowUnused=*/true);
    }

    auto scalarObjective = [&](std::vector<Variable<T>> const& vars) -> Variable<T> {
        const Variable<T> y = fn(vars);
        if (!y.defined()) {
            throw std::invalid_argument("gradCheck objective returned an undefined Variable");
        }
        if (scalarOut) {
            return (y.rank() == 0) ? y : sum(y);
        }
        return sum(mul(y, Variable<T>::constant(weights)));
    };

    GradCheckResult result;
    result.passed = true;

    NoGradGuard noGrad;
    for (std::size_t inpIdx = 0; inpIdx < leafInputs.size(); ++inpIdx) {
        if (!leafInputs[inpIdx].requiresGrad()) {
            continue;
        }
        const Tensor<T> analytic = analyticGrads[inpIdx].data().contiguous();
        Tensor<T> workData = leafInputs[inpIdx].data().clone();
        const std::size_t n = workData.numel();
        T* workPtr = workData.data();
        T const* anaPtr = analytic.data();

        for (std::size_t flat = 0; flat < n; ++flat) {
            const T orig = workPtr[flat];

            workPtr[flat] = orig + epsT;
            std::vector<Variable<T>> plusInputs = leafInputs;
            plusInputs[inpIdx] = Variable<T>::constant(workData);
            const double valPlus = static_cast<double>(scalarObjective(plusInputs).item());

            workPtr[flat] = orig - epsT;
            std::vector<Variable<T>> minusInputs = leafInputs;
            minusInputs[inpIdx] = Variable<T>::constant(workData);
            const double valMinus = static_cast<double>(scalarObjective(minusInputs).item());

            workPtr[flat] = orig;

            const double numericGrad = (valPlus - valMinus) / twoEps;
            const double analyticGrad = static_cast<double>(anaPtr[flat]);
            const double absErr = std::abs(analyticGrad - numericGrad);
            const double scale = std::max(std::abs(analyticGrad), std::abs(numericGrad));
            const double relErr = (scale > 0.0) ? (absErr / scale) : absErr;

            result.maxAbsError = std::max(result.maxAbsError, absErr);
            result.maxRelError = std::max(result.maxRelError, relErr);

            if (!std::isfinite(analyticGrad) || !std::isfinite(numericGrad) || absErr > cfg.atol + cfg.rtol * scale) {
                if (result.passed) {
                    result.passed = false;
                    result.failingInputIndex = inpIdx;
                    result.failingFlatIndex = flat;
                    std::ostringstream oss;
                    oss << "gradCheck mismatch at input[" << inpIdx << "] flat[" << flat
                        << "]: analytic=" << analyticGrad << ", numeric=" << numericGrad << ", absErr=" << absErr
                        << ", relErr=" << relErr;
                    result.message = oss.str();
                }
            }
        }
    }

    return result;
}

template <FloatingScalar T, typename Fn>
[[nodiscard]] GradCheckResult gradCheck(Fn&& fn, std::initializer_list<Variable<T>> inputs,
                                        GradCheckConfig const& cfg = {}) {
    return gradCheck(std::forward<Fn>(fn), std::vector<Variable<T>>(inputs), cfg);
}

/**
 * Automated second-order finite-difference gradient-check harness verifying `createGraph = true`.
 * Forms a weighted scalar contraction H = sum_i <v_i, dJ/dx_i> over first-order differentiable
 * gradients and runs central finite-difference verification on dH/dx_i.
 */
template <FloatingScalar T, typename Fn>
[[nodiscard]] GradCheckResult gradGradCheck(Fn&& fn, std::vector<Variable<T>> const& inputs,
                                            GradCheckConfig const& cfg = {.eps = 1e-5, .rtol = 1e-3, .atol = 1e-4}) {
    std::vector<Tensor<T>> vWeights;
    vWeights.reserve(inputs.size());
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        const std::size_t n = inputs[i].numel();
        std::vector<T> w(n);
        for (std::size_t j = 0; j < n; ++j) {
            w[j] = static_cast<T>(std::cos(0.73 * static_cast<double>(i + 1) + 0.41 * static_cast<double>(j + 1)));
        }
        vWeights.push_back(Tensor<T>::fromVector(std::move(w), inputs[i].shape()));
    }

    auto hvpScalarFn = [&](std::vector<Variable<T>> const& vars) -> Variable<T> {
        // Need grad enabled to compute first-order gradients even when gradCheck's finite-diff loop runs under
        // NoGradGuard.
        const bool outerGradEnabled = isGradEnabled();
        EnableGradGuard enableFirstOrder;
        std::vector<Variable<T>> innerVars;
        innerVars.reserve(vars.size());
        for (std::size_t i = 0; i < vars.size(); ++i) {
            if (outerGradEnabled) {
                innerVars.push_back(vars[i]);
            } else {
                innerVars.push_back(vars[i].cloneLeaf(inputs[i].requiresGrad()));
            }
        }

        const Variable<T> y = fn(innerVars);
        if (!y.defined()) {
            throw std::invalid_argument("gradGradCheck objective returned an undefined Variable");
        }
        const Variable<T> obj =
            (y.numel() == 1) ? ((y.rank() == 0) ? y : sum(y))
                             : sum(mul(y, Variable<T>::constant(details::deterministicCheckWeights<T>(y.shape()))));
        const auto firstGrads = grad(obj, innerVars, {}, /*createGraph=*/outerGradEnabled, /*allowUnused=*/true);

        Variable<T> hvpScalar = Variable<T>::scalar(T{0});
        for (std::size_t i = 0; i < innerVars.size(); ++i) {
            if (inputs[i].requiresGrad()) {
                hvpScalar = add(hvpScalar, sum(mul(firstGrads[i], Variable<T>::constant(vWeights[i]))));
            }
        }
        return hvpScalar;
    };

    return gradCheck(hvpScalarFn, inputs, cfg);
}

template <FloatingScalar T, typename Fn>
[[nodiscard]] GradCheckResult gradGradCheck(Fn&& fn, std::initializer_list<Variable<T>> inputs,
                                            GradCheckConfig const& cfg = {.eps = 1e-5, .rtol = 1e-3, .atol = 1e-4}) {
    return gradGradCheck(std::forward<Fn>(fn), std::vector<Variable<T>>(inputs), cfg);
}

} // namespace nnet::autograd
