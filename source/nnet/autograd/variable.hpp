#pragma once

#include "tensor/tensor-ops.hpp"
#include "tensor/tensor.hpp"
#include "utils/concepts.hpp"

#include <array>
#include <cstddef>
#include <functional>
#include <initializer_list>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace nnet::autograd {

namespace details {

[[nodiscard]] inline bool& gradEnabledFlag() noexcept {
    thread_local bool enabled = true;
    return enabled;
}

} // namespace details

/// Returns true if the current thread is recording differentiable operations onto the computation graph.
[[nodiscard]] inline bool isGradEnabled() noexcept { return details::gradEnabledFlag(); }

/**
 * Thread-local RAII guard setting whether autograd records operations onto the computation DAG.
 */
class GradModeGuard {
  public:
    explicit GradModeGuard(bool enabled) noexcept : mPrev(details::gradEnabledFlag()) {
        details::gradEnabledFlag() = enabled;
    }
    GradModeGuard(GradModeGuard const&) = delete;
    GradModeGuard(GradModeGuard&&) = delete;
    GradModeGuard& operator=(GradModeGuard const&) = delete;
    GradModeGuard& operator=(GradModeGuard&&) = delete;
    ~GradModeGuard() noexcept { details::gradEnabledFlag() = mPrev; }

  private:
    bool mPrev;
};

/**
 * Disables autograd graph recording for the current scope (zero-overhead inference & optimizer updates).
 */
class NoGradGuard : public GradModeGuard {
  public:
    NoGradGuard() noexcept : GradModeGuard(false) {}
};

/**
 * Explicitly enables autograd graph recording inside a NoGradGuard scope (e.g., higher-order backward).
 */
class EnableGradGuard : public GradModeGuard {
  public:
    EnableGradGuard() noexcept : GradModeGuard(true) {}
};

template <FloatingScalar NumericType = double> class Variable;

/**
 * Backward node in the dynamic computation DAG.
 * Stores parent input handles (strictly child -> parent edges; never holds a reference to its own output)
 * and a local vector-Jacobian product (VJP) closure.
 */
template <FloatingScalar NumericType> struct GradFn {
    using BackwardFn = std::function<std::vector<Variable<NumericType>>(Variable<NumericType> const&)>;

    std::string name;
    std::vector<Variable<NumericType>> inputs;
    BackwardFn backwardFn;
};

template <FloatingScalar NumericType> struct VariableImpl {
    Tensor<NumericType> data;
    std::optional<Tensor<NumericType>> grad;
    bool requiresGrad{false};
    std::shared_ptr<GradFn<NumericType>> gradFn;
};

namespace details {

template <FloatingScalar T> [[nodiscard]] Variable<T> addVarsInternal(Variable<T> const& a, Variable<T> const& b);

} // namespace details

/**
 * Differentiable handle wrapping a row-major Tensor<T> and optional computation-graph node metadata.
 *
 * Copying a Variable<T> shares its underlying graph node (reference semantics), allowing diamond
 * branching/merging graphs and shared weights without duplicating tensors or losing gradient links.
 */
template <FloatingScalar NumericType> class Variable {
  public:
    using ScalarType = NumericType;
    using TensorType = Tensor<NumericType>;
    using ImplType = VariableImpl<NumericType>;
    using GradFnType = GradFn<NumericType>;

    /// Default constructor creates an undefined (empty/null) Variable handle.
    Variable() = default;

    /// Constructs a leaf Variable wrapping `data`.
    explicit Variable(TensorType data, bool requiresGrad = false)
        : mImpl(std::make_shared<ImplType>(ImplType{
              .data = std::move(data),
              .grad = std::nullopt,
              .requiresGrad = requiresGrad,
              .gradFn = nullptr,
          })) {}

    // --- Factories ---

    [[nodiscard]] static Variable constant(TensorType data) {
        return Variable(std::move(data), /*requiresGrad=*/false);
    }

    [[nodiscard]] static Variable param(TensorType data) { return Variable(std::move(data), /*requiresGrad=*/true); }

    [[nodiscard]] static Variable scalar(NumericType value, bool requiresGrad = false) {
        return Variable(TensorType::scalar(value), requiresGrad);
    }

    [[nodiscard]] static Variable zeros(Shape shape, bool requiresGrad = false) {
        return Variable(TensorType::zeros(std::move(shape)), requiresGrad);
    }

    [[nodiscard]] static Variable ones(Shape shape, bool requiresGrad = false) {
        return Variable(TensorType::ones(std::move(shape)), requiresGrad);
    }

    [[nodiscard]] static Variable full(Shape shape, NumericType value, bool requiresGrad = false) {
        return Variable(TensorType::full(std::move(shape), value), requiresGrad);
    }

    /// Internal/custom-op factory attaching a GradFn node to a forward output tensor.
    [[nodiscard]] static Variable makeNode(TensorType data, std::shared_ptr<GradFnType> gradFn) {
        const bool hasGradFn = (gradFn != nullptr);
        return Variable(std::make_shared<ImplType>(ImplType{
            .data = std::move(data),
            .grad = std::nullopt,
            .requiresGrad = hasGradFn,
            .gradFn = std::move(gradFn),
        }));
    }

    // --- State & Metadata ---

    [[nodiscard]] bool defined() const noexcept { return mImpl != nullptr; }
    explicit operator bool() const noexcept { return defined(); }

    [[nodiscard]] TensorType const& data() const {
        requireDefined();
        return mImpl->data;
    }

    /// Mutable access to underlying tensor data (only safe inside NoGradGuard / optimizer updates).
    [[nodiscard]] TensorType& mutableData() {
        requireDefined();
        if (mImpl->requiresGrad && isGradEnabled()) {
            throw std::logic_error("Cannot mutate a requiresGrad Variable in-place while grad is enabled; "
                                   "wrap optimizer updates in NoGradGuard");
        }
        return mImpl->data;
    }

    [[nodiscard]] Shape const& shape() const { return data().shape(); }
    [[nodiscard]] std::size_t rank() const { return data().rank(); }
    [[nodiscard]] std::size_t numel() const { return data().numel(); }
    [[nodiscard]] bool empty() const { return data().empty(); }
    [[nodiscard]] std::size_t size(std::ptrdiff_t axis) const { return data().size(axis); }
    [[nodiscard]] NumericType item() const { return data().item(); }

    [[nodiscard]] bool requiresGrad() const noexcept { return mImpl != nullptr && mImpl->requiresGrad; }
    [[nodiscard]] bool isLeaf() const noexcept { return mImpl != nullptr && mImpl->gradFn == nullptr; }
    [[nodiscard]] std::shared_ptr<GradFnType> const& gradFn() const {
        requireDefined();
        return mImpl->gradFn;
    }

    [[nodiscard]] bool hasGrad() const noexcept { return mImpl != nullptr && mImpl->grad.has_value(); }

    [[nodiscard]] TensorType const& grad() const {
        requireDefined();
        if (!mImpl->grad.has_value()) {
            throw std::logic_error("Variable has no accumulated gradient; call backward() first");
        }
        return *mImpl->grad;
    }

    [[nodiscard]] std::optional<TensorType> const& optionalGrad() const {
        requireDefined();
        return mImpl->grad;
    }

    void zeroGrad() {
        requireDefined();
        mImpl->grad.reset();
    }

    /// Returns a detached leaf Variable sharing data with requiresGrad = false and no graph history.
    [[nodiscard]] Variable detach() const {
        requireDefined();
        return Variable(mImpl->data, /*requiresGrad=*/false);
    }

    /// Returns a new leaf Variable with deep-copied data and requested requiresGrad flag.
    [[nodiscard]] Variable cloneLeaf(bool reqGrad) const {
        requireDefined();
        return Variable(mImpl->data.clone(), reqGrad);
    }

    [[nodiscard]] std::shared_ptr<ImplType> const& impl() const noexcept { return mImpl; }

    /// Runs reverse-mode autodiff from this Variable and accumulates gradients into all reachable leaf Variables.
    void backward(Variable const& gradOutput = {}, bool createGraph = false) const;

    /// Convenience overload accepting a raw Tensor<T> upstream sensitivity.
    void backward(TensorType const& gradOutput, bool createGraph = false) const {
        backward(Variable::constant(gradOutput), createGraph);
    }

  private:
    explicit Variable(std::shared_ptr<ImplType> impl) : mImpl(std::move(impl)) {}

    void requireDefined() const {
        if (!mImpl) {
            throw std::logic_error("Attempted to use an undefined (null) autograd::Variable");
        }
    }

    std::shared_ptr<ImplType> mImpl;
};

namespace details {

/// Iterative post-order topological sort (safe on arbitrarily deep DAGs without call-stack overflow).
template <FloatingScalar T> [[nodiscard]] std::vector<VariableImpl<T>*> buildTopologicalOrder(Variable<T> const& root) {
    std::vector<VariableImpl<T>*> topo;
    std::unordered_set<VariableImpl<T> const*> visited;
    std::vector<std::pair<VariableImpl<T>*, bool>> stack;
    stack.emplace_back(root.impl().get(), false);

    while (!stack.empty()) {
        auto [node, expanded] = stack.back();
        stack.pop_back();
        if (node == nullptr) {
            continue;
        }
        if (expanded) {
            topo.push_back(node);
            continue;
        }
        if (!visited.insert(node).second) {
            continue;
        }
        stack.emplace_back(node, true);
        if (node->gradFn) {
            for (auto const& parent : node->gradFn->inputs) {
                if (parent.defined() && parent.requiresGrad() && !visited.contains(parent.impl().get())) {
                    stack.emplace_back(parent.impl().get(), false);
                }
            }
        }
    }
    return topo;
}

template <FloatingScalar T>
[[nodiscard]] std::pair<std::vector<VariableImpl<T>*>, std::unordered_map<VariableImpl<T> const*, Variable<T>>>
runReversePass(Variable<T> const& output, Variable<T> const& gradOutput, bool createGraph) {
    if (!output.defined()) {
        throw std::invalid_argument("autograd reverse pass requires a defined output Variable");
    }

    Variable<T> seedGrad;
    if (!gradOutput.defined()) {
        if (output.numel() != 1) {
            throw std::invalid_argument("Implicit gradient creation requires a 0-D or single-element scalar output; "
                                        "pass an explicit gradOutput matching output shape");
        }
        seedGrad = Variable<T>::constant(Tensor<T>::ones(output.shape()));
    } else {
        if (gradOutput.shape() != output.shape()) {
            throw std::invalid_argument("gradOutput shape does not match output shape");
        }
        seedGrad = gradOutput;
    }

    auto topo = buildTopologicalOrder(output);
    std::unordered_map<VariableImpl<T> const*, Variable<T>> gradMap;
    gradMap.emplace(output.impl().get(), std::move(seedGrad));

    // Execute every VJP under NoGradGuard when createGraph == false (zero graph overhead),
    // or with grad enabled when createGraph == true (records backward graph for higher-order AD).
    GradModeGuard modeGuard(createGraph);
    for (std::size_t k = topo.size(); k > 0; --k) {
        VariableImpl<T>* node = topo[k - 1];
        const auto gradIt = gradMap.find(node);
        if (gradIt == gradMap.end() || !node->gradFn) {
            continue;
        }

        const Variable<T> upstream = gradIt->second;
        auto const& gradFn = *node->gradFn;
        std::vector<Variable<T>> inputGrads = gradFn.backwardFn(upstream);
        if (inputGrads.size() != gradFn.inputs.size()) {
            throw std::runtime_error("GradFn '" + gradFn.name + "' returned " + std::to_string(inputGrads.size()) +
                                     " gradients for " + std::to_string(gradFn.inputs.size()) + " inputs");
        }

        for (std::size_t i = 0; i < gradFn.inputs.size(); ++i) {
            auto const& parent = gradFn.inputs[i];
            auto const& g = inputGrads[i];
            if (!parent.defined() || !parent.requiresGrad() || !g.defined()) {
                continue;
            }
            if (g.shape() != parent.shape()) {
                throw std::runtime_error("GradFn '" + gradFn.name + "' gradient shape mismatch for input " +
                                         std::to_string(i));
            }
            auto parentIt = gradMap.find(parent.impl().get());
            if (parentIt == gradMap.end()) {
                gradMap.emplace(parent.impl().get(), g);
            } else {
                parentIt->second = addVarsInternal(parentIt->second, g);
            }
        }
    }

    return {std::move(topo), std::move(gradMap)};
}

} // namespace details

/**
 * Functional reverse-mode differentiation (matching torch.autograd.grad):
 * Computes d(output)/d(inputs[i]) given upstream sensitivity `gradOutput` without mutating `.grad()`
 * on any Variable. When `createGraph == true`, the returned gradient Variables are themselves
 * differentiable for higher-order derivatives (Hessians, PDE Laplacians, meta-gradients).
 */
template <FloatingScalar T>
[[nodiscard]] std::vector<Variable<T>> grad(Variable<T> const& output, std::span<Variable<T> const> inputs,
                                            Variable<T> const& gradOutput = {}, bool createGraph = false,
                                            bool allowUnused = false) {
    if (inputs.empty()) {
        return {};
    }
    for (auto const& inp : inputs) {
        if (!inp.defined()) {
            throw std::invalid_argument("autograd::grad received an undefined input Variable");
        }
    }
    if (!output.requiresGrad()) {
        if (!allowUnused) {
            throw std::invalid_argument("autograd::grad: output does not require gradients");
        }
        std::vector<Variable<T>> zeros;
        zeros.reserve(inputs.size());
        for (auto const& inp : inputs) {
            zeros.push_back(Variable<T>::zeros(inp.shape(), /*requiresGrad=*/false));
        }
        return zeros;
    }

    auto [topo, gradMap] = details::runReversePass(output, gradOutput, createGraph);
    (void)topo;

    std::vector<Variable<T>> results;
    results.reserve(inputs.size());
    for (auto const& inp : inputs) {
        const auto it = gradMap.find(inp.impl().get());
        if (it != gradMap.end()) {
            results.push_back(it->second);
        } else if (allowUnused) {
            results.push_back(Variable<T>::zeros(inp.shape(), /*requiresGrad=*/false));
        } else {
            throw std::invalid_argument("autograd::grad: an input Variable was not used to compute output "
                                        "(pass allowUnused = true to receive zeros)");
        }
    }
    return results;
}

template <FloatingScalar T>
[[nodiscard]] std::vector<Variable<T>> grad(Variable<T> const& output, std::vector<Variable<T>> const& inputs,
                                            Variable<T> const& gradOutput = {}, bool createGraph = false,
                                            bool allowUnused = false) {
    return grad(output, std::span<Variable<T> const>(inputs), gradOutput, createGraph, allowUnused);
}

template <FloatingScalar T>
[[nodiscard]] std::vector<Variable<T>> grad(Variable<T> const& output, std::initializer_list<Variable<T>> inputs,
                                            Variable<T> const& gradOutput = {}, bool createGraph = false,
                                            bool allowUnused = false) {
    const std::vector<Variable<T>> vec(inputs);
    return grad(output, std::span<Variable<T> const>(vec), gradOutput, createGraph, allowUnused);
}

/// Single-input convenience overload returning d(output)/d(input) directly.
template <FloatingScalar T>
[[nodiscard]] Variable<T> grad(Variable<T> const& output, Variable<T> const& input, Variable<T> const& gradOutput = {},
                               bool createGraph = false, bool allowUnused = false) {
    const std::array<Variable<T>, 1> arr{input};
    return grad(output, std::span<Variable<T> const>(arr), gradOutput, createGraph, allowUnused).front();
}

template <FloatingScalar NumericType>
void Variable<NumericType>::backward(Variable const& gradOutput, bool createGraph) const {
    requireDefined();
    if (!mImpl->requiresGrad) {
        throw std::runtime_error("Cannot call backward() on a Variable that does not require gradients");
    }
    auto [topo, gradMap] = details::runReversePass(*this, gradOutput, createGraph);
    for (auto* node : topo) {
        if (!node->requiresGrad || node->gradFn != nullptr) {
            continue;
        }
        const auto it = gradMap.find(node);
        if (it == gradMap.end()) {
            continue;
        }
        if (!node->grad.has_value()) {
            node->grad = it->second.data().clone();
        } else {
            node->grad = nnet::add(*node->grad, it->second.data());
        }
    }
}

namespace details {

/// Minimal differentiable addition declared for gradient accumulation inside runReversePass.
/// Defined in variable.hpp so variable.hpp remains completely standalone even without autograd-ops.hpp.
template <FloatingScalar T>
[[nodiscard]] inline Variable<T> addVarsInternal(Variable<T> const& a, Variable<T> const& b) {
    Tensor<T> outData = nnet::add(a.data(), b.data());
    if (!isGradEnabled() || (!a.requiresGrad() && !b.requiresGrad())) {
        return Variable<T>::constant(std::move(outData));
    }
    auto fn = std::make_shared<GradFn<T>>(GradFn<T>{
        .name = "AddAccumulate",
        .inputs = {a, b},
        .backwardFn = [](Variable<T> const& gradOut) -> std::vector<Variable<T>> { return {gradOut, gradOut}; },
    });
    return Variable<T>::makeNode(std::move(outData), std::move(fn));
}

} // namespace details

} // namespace nnet::autograd
