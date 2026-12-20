#pragma once

#include "tensor/tensor-ops.hpp"
#include "tensor/tensor.hpp"
#include "utils/concepts.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstddef>
#include <limits>
#include <map>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace nnet {

namespace tensor::details {

using EinsumLabel = int;
constexpr EinsumLabel ELLIPSIS_BASE = 256;

struct ParsedSubscript {
    std::vector<EinsumLabel> prefix;
    bool hasEllipsis{false};
    std::vector<EinsumLabel> suffix;
};

[[nodiscard]] inline ParsedSubscript parseSingleSubscript(std::string_view spec) {
    ParsedSubscript out;
    std::size_t i = 0;
    while (i < spec.size()) {
        const char ch = spec[i];
        if (ch == '.') {
            if (i + 2 >= spec.size() || spec[i + 1] != '.' || spec[i + 2] != '.') {
                throw std::invalid_argument("einsum: malformed ellipsis in subscript '" + std::string(spec) + "'");
            }
            if (out.hasEllipsis) {
                throw std::invalid_argument("einsum: at most one ellipsis '...' allowed per subscript");
            }
            out.hasEllipsis = true;
            i += 3;
        } else if (std::isalpha(static_cast<unsigned char>(ch)) != 0) {
            const auto label = static_cast<EinsumLabel>(static_cast<unsigned char>(ch));
            if (out.hasEllipsis) {
                out.suffix.push_back(label);
            } else {
                out.prefix.push_back(label);
            }
            ++i;
        } else {
            throw std::invalid_argument("einsum: invalid character '" + std::string(1, ch) + "' in equation");
        }
    }
    return out;
}

struct ParsedEinsum {
    std::vector<ParsedSubscript> inputs;
    std::optional<ParsedSubscript> explicitOutput;
};

[[nodiscard]] inline ParsedEinsum parseEinsumEquation(std::string_view equation) {
    // Strip whitespace while forbidding whitespace from splitting multi-char tokens ('->' and '...').
    std::string cleaned;
    cleaned.reserve(equation.size());
    std::size_t idx = 0;
    while (idx < equation.size()) {
        const char ch = equation[idx];
        if (ch == ' ' || ch == '\t') {
            ++idx;
            continue;
        }
        if (ch == '-') {
            if (idx + 1 >= equation.size() || equation[idx + 1] != '>') {
                throw std::invalid_argument("einsum: expected '->' arrow token without embedded whitespace");
            }
            cleaned.append("->");
            idx += 2;
        } else if (ch == '.') {
            if (idx + 2 >= equation.size() || equation[idx + 1] != '.' || equation[idx + 2] != '.') {
                throw std::invalid_argument("einsum: expected contiguous '...' ellipsis token");
            }
            cleaned.append("...");
            idx += 3;
        } else {
            cleaned.push_back(ch);
            ++idx;
        }
    }

    const std::size_t arrowPos = cleaned.find("->");
    std::string_view lhs;
    std::optional<std::string_view> rhs;
    if (arrowPos != std::string::npos) {
        if (cleaned.find("->", arrowPos + 2) != std::string::npos) {
            throw std::invalid_argument("einsum: equation may contain at most one '->'");
        }
        lhs = std::string_view(cleaned).substr(0, arrowPos);
        rhs = std::string_view(cleaned).substr(arrowPos + 2);
    } else {
        lhs = std::string_view(cleaned);
    }

    ParsedEinsum parsed;
    std::size_t start = 0;
    while (true) {
        const std::size_t comma = lhs.find(',', start);
        if (comma == std::string_view::npos) {
            parsed.inputs.push_back(parseSingleSubscript(lhs.substr(start)));
            break;
        }
        parsed.inputs.push_back(parseSingleSubscript(lhs.substr(start, comma - start)));
        start = comma + 1;
    }

    if (rhs.has_value()) {
        parsed.explicitOutput = parseSingleSubscript(*rhs);
    }
    return parsed;
}

/// Zero-copy diagonal extraction for duplicate labels inside a single operand (e.g., "ii->i", "iji->ij").
template <FloatingScalar T>
[[nodiscard]] std::pair<Tensor<T>, std::vector<EinsumLabel>>
collapseDuplicateLabels(Tensor<T> const& tensor, std::vector<EinsumLabel> const& labels) {
    std::vector<EinsumLabel> uniqueLabels;
    Shape newShape;
    Strides newStrides;
    std::map<EinsumLabel, std::size_t> labelToPos;

    for (std::size_t i = 0; i < labels.size(); ++i) {
        const EinsumLabel lbl = labels[i];
        const auto it = labelToPos.find(lbl);
        if (it == labelToPos.end()) {
            labelToPos.emplace(lbl, uniqueLabels.size());
            uniqueLabels.push_back(lbl);
            newShape.push_back(tensor.shape()[i]);
            newStrides.push_back(tensor.strides()[i]);
        } else {
            const std::size_t pos = it->second;
            if (newShape[pos] != tensor.shape()[i]) {
                throw std::invalid_argument("einsum: mismatched sizes on repeated label");
            }
            // Diagonal index k visits offset + k * (s_0 + s_1 + ...); skip stride math on empty tensors.
            if (!tensor.empty()) {
                newStrides[pos] += tensor.strides()[i];
            }
        }
    }

    if (uniqueLabels.size() == labels.size()) {
        return {tensor, uniqueLabels};
    }
    Tensor<T> diagView(tensor.storage(), std::move(newShape), std::move(newStrides), tensor.offset());
    return {std::move(diagView), std::move(uniqueLabels)};
}

/// Sums out any axes whose labels are not present in `keepLabels`.
template <FloatingScalar T>
[[nodiscard]] std::pair<Tensor<T>, std::vector<EinsumLabel>>
sumUnneededLabels(Tensor<T> const& tensor, std::vector<EinsumLabel> const& labels,
                  std::vector<EinsumLabel> const& keepLabels) {
    std::vector<std::ptrdiff_t> dropAxes;
    std::vector<EinsumLabel> remainingLabels;
    remainingLabels.reserve(labels.size());
    for (std::size_t i = 0; i < labels.size(); ++i) {
        if (std::ranges::find(keepLabels, labels[i]) == keepLabels.end()) {
            dropAxes.push_back(static_cast<std::ptrdiff_t>(i));
        } else {
            remainingLabels.push_back(labels[i]);
        }
    }
    if (dropAxes.empty()) {
        return {tensor, labels};
    }
    return {sum(tensor, std::span<std::ptrdiff_t const>(dropAxes), /*keepdim=*/false), std::move(remainingLabels)};
}

/// Permutes a unique-label tensor to match `targetOrder` (a permutation of `labels`).
template <FloatingScalar T>
[[nodiscard]] Tensor<T> alignToLabelOrder(Tensor<T> const& tensor, std::vector<EinsumLabel> const& labels,
                                          std::vector<EinsumLabel> const& targetOrder) {
    if (labels == targetOrder) {
        return tensor;
    }
    std::vector<std::size_t> perm;
    perm.reserve(targetOrder.size());
    for (EinsumLabel tgt : targetOrder) {
        const auto it = std::ranges::find(labels, tgt);
        if (it == labels.end()) {
            throw std::logic_error("einsum internal error: missing target label during alignment");
        }
        perm.push_back(static_cast<std::size_t>(it - labels.begin()));
    }
    return tensor.permute(std::span<std::size_t const>(perm));
}

/**
 * Contracts two unique-label tensors A and B into `outLabels` by lowering to:
 *   - elementwise vectorized mul (pure Hadamard / batch-only case), or
 *   - permute + reshape + batched Eigen GEMM (general contraction).
 */
template <FloatingScalar T>
[[nodiscard]] Tensor<T> contractBinaryEinsum(Tensor<T> const& aIn, std::vector<EinsumLabel> const& aLabelsIn,
                                             Tensor<T> const& bIn, std::vector<EinsumLabel> const& bLabelsIn,
                                             std::vector<EinsumLabel> const& outLabels) {
    // First sum out labels that belong exclusively to A or exclusively to B and are not in outLabels.
    std::vector<EinsumLabel> keepA = outLabels;
    keepA.insert(keepA.end(), bLabelsIn.begin(), bLabelsIn.end());
    auto [a, aLabels] = sumUnneededLabels(aIn, aLabelsIn, keepA);

    std::vector<EinsumLabel> keepB = outLabels;
    keepB.insert(keepB.end(), aLabels.begin(), aLabels.end());
    auto [b, bLabels] = sumUnneededLabels(bIn, bLabelsIn, keepB);

    // Partition labels into batch (in A, B, out), contract (in A, B, !out), freeA (A, !B, out), freeB (!A, B, out).
    std::vector<EinsumLabel> batchLabels;
    std::vector<EinsumLabel> contractLabels;
    std::vector<EinsumLabel> freeALabels;
    std::vector<EinsumLabel> freeBLabels;

    auto contains = [](std::vector<EinsumLabel> const& vec, EinsumLabel lbl) {
        return std::ranges::find(vec, lbl) != vec.end();
    };

    for (EinsumLabel lbl : aLabels) {
        const bool inB = contains(bLabels, lbl);
        const bool inOut = contains(outLabels, lbl);
        if (inB && inOut) {
            batchLabels.push_back(lbl);
        } else if (inB && !inOut) {
            contractLabels.push_back(lbl);
        } else if (!inB && inOut) {
            freeALabels.push_back(lbl);
        }
    }
    for (EinsumLabel lbl : bLabels) {
        if (!contains(aLabels, lbl) && contains(outLabels, lbl)) {
            freeBLabels.push_back(lbl);
        }
    }

    // Fast path: pure Hadamard product (all labels are shared batch dims, nothing contracted or free).
    if (freeALabels.empty() && freeBLabels.empty() && contractLabels.empty()) {
        const Tensor<T> aAligned = alignToLabelOrder(a, aLabels, outLabels);
        const Tensor<T> bAligned = alignToLabelOrder(b, bLabels, outLabels);
        return mul(aAligned, bAligned);
    }

    auto dimOf = [&](Tensor<T> const& t, std::vector<EinsumLabel> const& lbls, EinsumLabel lbl) -> std::size_t {
        const auto it = std::ranges::find(lbls, lbl);
        return t.shape()[static_cast<std::size_t>(it - lbls.begin())];
    };

    Shape batchShape;
    batchShape.reserve(batchLabels.size());
    for (EinsumLabel lbl : batchLabels) {
        batchShape.push_back(dimOf(a, aLabels, lbl));
    }
    const std::size_t batchSize = checkedProduct(batchShape);

    Shape freeAShape;
    freeAShape.reserve(freeALabels.size());
    for (EinsumLabel lbl : freeALabels) {
        freeAShape.push_back(dimOf(a, aLabels, lbl));
    }
    const std::size_t mSize = checkedProduct(freeAShape);

    Shape freeBShape;
    freeBShape.reserve(freeBLabels.size());
    for (EinsumLabel lbl : freeBLabels) {
        freeBShape.push_back(dimOf(b, bLabels, lbl));
    }
    const std::size_t nSize = checkedProduct(freeBShape);

    Shape contractShape;
    contractShape.reserve(contractLabels.size());
    for (EinsumLabel lbl : contractLabels) {
        contractShape.push_back(dimOf(a, aLabels, lbl));
    }
    const std::size_t kSize = checkedProduct(contractShape);

    std::vector<EinsumLabel> aOrder;
    aOrder.reserve(batchLabels.size() + freeALabels.size() + contractLabels.size());
    aOrder.insert(aOrder.end(), batchLabels.begin(), batchLabels.end());
    aOrder.insert(aOrder.end(), freeALabels.begin(), freeALabels.end());
    aOrder.insert(aOrder.end(), contractLabels.begin(), contractLabels.end());

    std::vector<EinsumLabel> bOrder;
    bOrder.reserve(batchLabels.size() + contractLabels.size() + freeBLabels.size());
    bOrder.insert(bOrder.end(), batchLabels.begin(), batchLabels.end());
    bOrder.insert(bOrder.end(), contractLabels.begin(), contractLabels.end());
    bOrder.insert(bOrder.end(), freeBLabels.begin(), freeBLabels.end());

    const Tensor<T> a3d = alignToLabelOrder(a, aLabels, aOrder).reshape(Shape{batchSize, mSize, kSize});
    const Tensor<T> b3d = alignToLabelOrder(b, bLabels, bOrder).reshape(Shape{batchSize, kSize, nSize});

    const Tensor<T> c3d = matmul(a3d, b3d);

    std::vector<EinsumLabel> cLabels;
    cLabels.reserve(batchLabels.size() + freeALabels.size() + freeBLabels.size());
    cLabels.insert(cLabels.end(), batchLabels.begin(), batchLabels.end());
    cLabels.insert(cLabels.end(), freeALabels.begin(), freeALabels.end());
    cLabels.insert(cLabels.end(), freeBLabels.begin(), freeBLabels.end());

    Shape cShape;
    cShape.reserve(cLabels.size());
    cShape.insert(cShape.end(), batchShape.begin(), batchShape.end());
    cShape.insert(cShape.end(), freeAShape.begin(), freeAShape.end());
    cShape.insert(cShape.end(), freeBShape.begin(), freeBShape.end());

    const Tensor<T> cReshaped = c3d.reshape(cShape);
    return alignToLabelOrder(cReshaped, cLabels, outLabels).contiguous();
}

/**
 * Contracts a list of already-unique-label tensors into `outLabels` (all of which must exist in
 * `labelDims` and in at least one input operand) using single-operand fast path or greedy pairwise GEMM.
 */
template <FloatingScalar T>
[[nodiscard]] Tensor<T>
contractLabeledTensors(std::vector<Tensor<T>> workTensors, std::vector<std::vector<EinsumLabel>> workLabels,
                       std::vector<EinsumLabel> const& outLabels, std::map<EinsumLabel, std::size_t> const& labelDims) {
    if (workTensors.empty()) {
        throw std::invalid_argument("contractLabeledTensors requires at least one operand");
    }
    if (workTensors.size() == 1) {
        auto [reduced, remLabels] = sumUnneededLabels(workTensors[0], workLabels[0], outLabels);
        return alignToLabelOrder(reduced, remLabels, outLabels).clone();
    }

    while (workTensors.size() > 1) {
        auto computeIntermediateLabels = [&](std::size_t p, std::size_t q) {
            std::vector<EinsumLabel> needed = outLabels;
            for (std::size_t k = 0; k < workLabels.size(); ++k) {
                if (k != p && k != q) {
                    needed.insert(needed.end(), workLabels[k].begin(), workLabels[k].end());
                }
            }
            std::vector<EinsumLabel> inter;
            auto maybeAdd = [&](EinsumLabel lbl) {
                if (std::ranges::find(needed, lbl) != needed.end() && std::ranges::find(inter, lbl) == inter.end()) {
                    inter.push_back(lbl);
                }
            };
            for (EinsumLabel lbl : workLabels[p]) {
                maybeAdd(lbl);
            }
            for (EinsumLabel lbl : workLabels[q]) {
                maybeAdd(lbl);
            }
            return inter;
        };

        std::size_t bestP = 0;
        std::size_t bestQ = 1;
        std::vector<EinsumLabel> bestInter;
        if (workTensors.size() == 2) {
            bestInter = outLabels;
        } else {
            bool hasBest = false;
            std::size_t bestCost = std::numeric_limits<std::size_t>::max();
            for (std::size_t p = 0; p < workTensors.size(); ++p) {
                for (std::size_t q = p + 1; q < workTensors.size(); ++q) {
                    auto inter = computeIntermediateLabels(p, q);
                    std::size_t cost = 1;
                    for (EinsumLabel lbl : inter) {
                        const std::size_t d = labelDims.at(lbl);
                        if (d > 0 && cost > std::numeric_limits<std::size_t>::max() / d) {
                            cost = std::numeric_limits<std::size_t>::max();
                            break;
                        }
                        cost *= d;
                    }
                    if (!hasBest || cost < bestCost) {
                        hasBest = true;
                        bestCost = cost;
                        bestP = p;
                        bestQ = q;
                        bestInter = std::move(inter);
                    }
                }
            }
        }

        Tensor<T> contracted = contractBinaryEinsum(workTensors[bestP], workLabels[bestP], workTensors[bestQ],
                                                    workLabels[bestQ], bestInter);
        // Erase higher index first so bestP remains valid.
        workTensors.erase(workTensors.begin() + static_cast<std::ptrdiff_t>(bestQ));
        workLabels.erase(workLabels.begin() + static_cast<std::ptrdiff_t>(bestQ));
        workTensors[bestP] = std::move(contracted);
        workLabels[bestP] = std::move(bestInter);
    }

    return alignToLabelOrder(workTensors[0], workLabels[0], outLabels).contiguous();
}

struct EinsumOperandPlan {
    std::vector<EinsumLabel> expandedLabels;
    Shape expandedShape;
    std::size_t preRank{0};
    std::size_t sufRank{0};
    std::size_t padEll{0};
    bool hasEllipsis{false};
};

struct EinsumPlan {
    Shape ellipsisShape;
    std::vector<EinsumOperandPlan> operands;
    std::vector<EinsumLabel> outLabels;
    std::map<EinsumLabel, std::size_t> labelDims;
};

[[nodiscard]] inline EinsumPlan buildEinsumPlan(std::string_view equation, std::span<Shape const> operandShapes) {
    if (operandShapes.empty()) {
        throw std::invalid_argument("einsum requires at least one operand");
    }

    const ParsedEinsum parsed = parseEinsumEquation(equation);
    if (parsed.inputs.size() != operandShapes.size()) {
        throw std::invalid_argument("einsum operand count (" + std::to_string(operandShapes.size()) +
                                    ") does not match equation (" + std::to_string(parsed.inputs.size()) + ")");
    }

    EinsumPlan plan;
    bool anyEllipsis = false;
    for (std::size_t idx = 0; idx < operandShapes.size(); ++idx) {
        auto const& sub = parsed.inputs[idx];
        const std::size_t explicitRank = sub.prefix.size() + sub.suffix.size();
        const std::size_t opRank = operandShapes[idx].size();
        if (!sub.hasEllipsis) {
            if (opRank != explicitRank) {
                throw std::invalid_argument("einsum operand " + std::to_string(idx) + " rank mismatch: expected " +
                                            std::to_string(explicitRank) + ", got " + std::to_string(opRank));
            }
        } else {
            if (opRank < explicitRank) {
                throw std::invalid_argument("einsum operand " + std::to_string(idx) +
                                            " has fewer dimensions than explicit subscript labels");
            }
            const std::size_t ellRank = opRank - explicitRank;
            Shape opEll(operandShapes[idx].begin() + static_cast<std::ptrdiff_t>(sub.prefix.size()),
                        operandShapes[idx].begin() + static_cast<std::ptrdiff_t>(sub.prefix.size() + ellRank));
            plan.ellipsisShape = anyEllipsis ? broadcastShapes(plan.ellipsisShape, opEll) : std::move(opEll);
            anyEllipsis = true;
        }
    }

    std::vector<EinsumLabel> ellipsisLabels;
    ellipsisLabels.reserve(plan.ellipsisShape.size());
    for (std::size_t i = 0; i < plan.ellipsisShape.size(); ++i) {
        ellipsisLabels.push_back(ELLIPSIS_BASE + static_cast<EinsumLabel>(i));
    }

    std::map<EinsumLabel, std::size_t> letterCounts;
    plan.operands.reserve(operandShapes.size());
    for (std::size_t idx = 0; idx < operandShapes.size(); ++idx) {
        auto const& sub = parsed.inputs[idx];
        auto const& shape = operandShapes[idx];
        EinsumOperandPlan opPlan;
        opPlan.preRank = sub.prefix.size();
        opPlan.sufRank = sub.suffix.size();
        opPlan.hasEllipsis = sub.hasEllipsis;

        if (sub.hasEllipsis) {
            const std::size_t opEllRank = shape.size() - opPlan.preRank - opPlan.sufRank;
            opPlan.padEll = plan.ellipsisShape.size() - opEllRank;
            opPlan.expandedShape.reserve(opPlan.preRank + plan.ellipsisShape.size() + opPlan.sufRank);
            for (std::size_t i = 0; i < opPlan.preRank; ++i) {
                opPlan.expandedShape.push_back(shape[i]);
            }
            opPlan.expandedShape.insert(opPlan.expandedShape.end(), plan.ellipsisShape.begin(),
                                        plan.ellipsisShape.end());
            for (std::size_t i = 0; i < opPlan.sufRank; ++i) {
                opPlan.expandedShape.push_back(shape[shape.size() - opPlan.sufRank + i]);
            }
            opPlan.expandedLabels.reserve(opPlan.expandedShape.size());
            opPlan.expandedLabels.insert(opPlan.expandedLabels.end(), sub.prefix.begin(), sub.prefix.end());
            opPlan.expandedLabels.insert(opPlan.expandedLabels.end(), ellipsisLabels.begin(), ellipsisLabels.end());
            opPlan.expandedLabels.insert(opPlan.expandedLabels.end(), sub.suffix.begin(), sub.suffix.end());
        } else {
            opPlan.expandedShape = shape;
            opPlan.expandedLabels = sub.prefix;
        }

        for (std::size_t ax = 0; ax < opPlan.expandedLabels.size(); ++ax) {
            const EinsumLabel lbl = opPlan.expandedLabels[ax];
            const std::size_t dim = opPlan.expandedShape[ax];
            const auto it = plan.labelDims.find(lbl);
            if (it == plan.labelDims.end()) {
                plan.labelDims.emplace(lbl, dim);
            } else if (it->second != dim) {
                throw std::invalid_argument("einsum: conflicting sizes (" + std::to_string(it->second) + " vs " +
                                            std::to_string(dim) + ") for shared subscript label");
            }
            if (lbl < ELLIPSIS_BASE) {
                ++letterCounts[lbl];
            }
        }
        plan.operands.push_back(std::move(opPlan));
    }

    if (parsed.explicitOutput.has_value()) {
        auto const& outSub = *parsed.explicitOutput;
        if (outSub.hasEllipsis && !anyEllipsis) {
            throw std::invalid_argument("einsum: output contains '...' without ellipsis in any input");
        }
        plan.outLabels.insert(plan.outLabels.end(), outSub.prefix.begin(), outSub.prefix.end());
        if (outSub.hasEllipsis) {
            plan.outLabels.insert(plan.outLabels.end(), ellipsisLabels.begin(), ellipsisLabels.end());
        }
        plan.outLabels.insert(plan.outLabels.end(), outSub.suffix.begin(), outSub.suffix.end());

        std::vector<EinsumLabel> seenOut;
        seenOut.reserve(plan.outLabels.size());
        for (EinsumLabel lbl : plan.outLabels) {
            if (!plan.labelDims.contains(lbl)) {
                throw std::invalid_argument("einsum: output subscript contains label absent from inputs");
            }
            if (std::ranges::find(seenOut, lbl) != seenOut.end()) {
                throw std::invalid_argument("einsum: output subscript contains duplicate label");
            }
            seenOut.push_back(lbl);
        }
    } else {
        if (anyEllipsis) {
            plan.outLabels.insert(plan.outLabels.end(), ellipsisLabels.begin(), ellipsisLabels.end());
        }
        for (auto const& [lbl, count] : letterCounts) {
            if (count == 1) {
                plan.outLabels.push_back(lbl);
            }
        }
    }

    return plan;
}

template <FloatingScalar T>
[[nodiscard]] Tensor<T> expandOperandEllipsis(Tensor<T> const& operand, EinsumOperandPlan const& opPlan,
                                              Shape const& ellipsisShape) {
    if (!opPlan.hasEllipsis) {
        return operand;
    }
    Tensor<T> cur = operand;
    for (std::size_t p = 0; p < opPlan.padEll; ++p) {
        cur = cur.unsqueeze(static_cast<std::ptrdiff_t>(opPlan.preRank));
    }
    if (cur.shape() != opPlan.expandedShape) {
        Strides newStrides(opPlan.expandedShape.size(), 0);
        for (std::size_t i = 0; i < opPlan.preRank; ++i) {
            newStrides[i] = cur.strides()[i];
        }
        for (std::size_t i = 0; i < ellipsisShape.size(); ++i) {
            const std::size_t ax = opPlan.preRank + i;
            newStrides[ax] = (cur.shape()[ax] == opPlan.expandedShape[ax]) ? cur.strides()[ax] : 0;
        }
        for (std::size_t i = 0; i < opPlan.sufRank; ++i) {
            const std::size_t ax = opPlan.preRank + ellipsisShape.size() + i;
            newStrides[ax] = cur.strides()[ax];
        }
        cur = Tensor<T>(cur.storage(), opPlan.expandedShape, std::move(newStrides), cur.offset());
    }
    return cur;
}

} // namespace tensor::details

/**
 * General Einstein summation over arbitrary-rank tensors.
 * Supports explicit ("bij,bjk->bik"), implicit ("ij,jk"), ellipsis broadcasting ("...ij,...jk->...ik"),
 * repeated indices (trace/diagonal), and multi-operand pairwise contractions lowered to Eigen GEMM.
 */
template <FloatingScalar T>
[[nodiscard]] Tensor<T> einsum(std::string_view equation, std::span<Tensor<T> const> operands) {
    using namespace tensor::details;

    std::vector<Shape> shapes;
    shapes.reserve(operands.size());
    for (auto const& op : operands) {
        shapes.push_back(op.shape());
    }
    const EinsumPlan plan = buildEinsumPlan(equation, shapes);

    std::vector<Tensor<T>> workTensors;
    std::vector<std::vector<EinsumLabel>> workLabels;
    workTensors.reserve(operands.size());
    workLabels.reserve(operands.size());

    for (std::size_t idx = 0; idx < operands.size(); ++idx) {
        Tensor<T> expanded = expandOperandEllipsis(operands[idx], plan.operands[idx], plan.ellipsisShape);
        auto [diagTensor, uniqueLbls] = collapseDuplicateLabels(expanded, plan.operands[idx].expandedLabels);
        workTensors.push_back(std::move(diagTensor));
        workLabels.push_back(std::move(uniqueLbls));
    }

    return contractLabeledTensors(std::move(workTensors), std::move(workLabels), plan.outLabels, plan.labelDims);
}

/// Variadic convenience overload: einsum("bij,bjk->bik", a, b).
template <FloatingScalar T, typename... Rest>
    requires(std::same_as<std::remove_cvref_t<Rest>, Tensor<T>> && ...)
[[nodiscard]] Tensor<T> einsum(std::string_view equation, Tensor<T> const& first, Rest const&... rest) {
    const std::array<Tensor<T>, 1 + sizeof...(Rest)> ops{first, rest...};
    return einsum(equation, std::span<Tensor<T> const>(ops));
}

} // namespace nnet
