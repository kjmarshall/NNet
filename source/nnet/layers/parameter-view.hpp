#pragma once

#include "utils/concepts.hpp"

#include <cstddef>
#include <Eigen/Core>
#include <string>
#include <vector>

namespace nnet {

enum class ParamKind : unsigned char { WEIGHT, BIAS, ACTIVATION_PARAM, NORM_PARAM };

/**
 * Non-owning mutable view over a layer parameter tensor and its accumulated gradient.
 * Enables optimizers, initializers, and checkpoints to operate uniformly over weights,
 * biases, and learnable activation parameters without downcasting layers.
 */
template <FloatingScalar NumericType> struct ParameterView {
    using MatrixType = Eigen::Matrix<NumericType, Eigen::Dynamic, Eigen::Dynamic>;
    using MapType = Eigen::Map<MatrixType>;

    std::string name;
    MapType value;
    MapType grad;
    std::vector<std::size_t> shape;
    ParamKind kind{ParamKind::WEIGHT};
    std::size_t fanIn{0};
    std::size_t fanOut{0};
};

template <FloatingScalar NumericType> struct ConstParameterView {
    using MatrixType = Eigen::Matrix<NumericType, Eigen::Dynamic, Eigen::Dynamic>;
    using ConstMapType = Eigen::Map<MatrixType const>;

    std::string name;
    ConstMapType value;
    std::vector<std::size_t> shape;
    ParamKind kind{ParamKind::WEIGHT};
};

/**
 * Non-owning mutable view over a non-trainable persistent state buffer
 * (e.g. BatchNorm1d running_mean / running_var) persisted in Safetensors checkpoints.
 */
template <FloatingScalar NumericType> struct BufferView {
    using MatrixType = Eigen::Matrix<NumericType, Eigen::Dynamic, Eigen::Dynamic>;
    using MapType = Eigen::Map<MatrixType>;

    std::string name;
    MapType value;
    std::vector<std::size_t> shape;
};

template <FloatingScalar NumericType> struct ConstBufferView {
    using MatrixType = Eigen::Matrix<NumericType, Eigen::Dynamic, Eigen::Dynamic>;
    using ConstMapType = Eigen::Map<MatrixType const>;

    std::string name;
    ConstMapType value;
    std::vector<std::size_t> shape;
};

} // namespace nnet
