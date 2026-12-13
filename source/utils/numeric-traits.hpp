#pragma once

#include "utils/concepts.hpp"

#include <Eigen/Core>

namespace nnet {

template <FloatingScalar DataType> struct NumericTraits {
    using NumericType = DataType;
    using MatrixXType = Eigen::Matrix<DataType, Eigen::Dynamic, Eigen::Dynamic>;
    using VectorXType = Eigen::Matrix<DataType, Eigen::Dynamic, 1>;
    using RowVectorXType = Eigen::Matrix<DataType, 1, Eigen::Dynamic>;

    using ArrayXXType = Eigen::Array<DataType, Eigen::Dynamic, Eigen::Dynamic>;
    using ArrayXType = Eigen::Array<DataType, Eigen::Dynamic, 1>;
    using RowArrayXType = Eigen::Array<DataType, 1, Eigen::Dynamic>;
};

using FloatTraits = NumericTraits<float>;
using DoubleTraits = NumericTraits<double>;

static_assert(NumericTraitsLike<FloatTraits>);
static_assert(NumericTraitsLike<DoubleTraits>);

} // namespace nnet
