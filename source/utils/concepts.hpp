#pragma once

#include <concepts>
#include <cstddef>
#include <random>
#include <string_view>

namespace nnet {

template <typename T>
concept FloatingScalar = std::floating_point<T>;

template <typename T>
concept NumericTraitsLike = requires {
    typename T::NumericType;
    typename T::MatrixXType;
    typename T::VectorXType;
    typename T::RowVectorXType;
    typename T::ArrayXXType;
    typename T::ArrayXType;
    typename T::RowArrayXType;
    requires FloatingScalar<typename T::NumericType>;
};

template <typename Act, typename Traits>
concept ActivationPolicy = NumericTraitsLike<Traits> && requires(Act const& act, typename Traits::MatrixXType const& x,
                                                                 typename Traits::MatrixXType const& y,
                                                                 typename Traits::MatrixXType const& upstreamDelta) {
    { Act::typeName() } -> std::convertible_to<std::string_view>;
    { act.forward(x) } -> std::same_as<typename Traits::MatrixXType>;
    { act.backward(x, y, upstreamDelta) } -> std::same_as<typename Traits::MatrixXType>;
};

template <typename Loss, typename Traits>
concept LossPolicy =
    NumericTraitsLike<Traits> && requires(Loss const& lossFn, typename Traits::MatrixXType const& output,
                                          typename Traits::MatrixXType const& target) {
        { lossFn.loss(output, target) } -> std::same_as<typename Traits::NumericType>;
        { lossFn.gradLoss(output, target) } -> std::same_as<typename Traits::MatrixXType>;
    };

template <typename Init, typename Traits>
concept WeightInitializer = NumericTraitsLike<Traits> && requires(Init& init, typename Traits::MatrixXType& weights,
                                                                  std::size_t fanIn, std::size_t fanOut) {
    { init.initWeightMat(weights, fanIn, fanOut) } -> std::same_as<void>;
};

template <typename Engine>
concept RandomEngineLike = std::uniform_random_bit_generator<std::remove_cvref_t<Engine>>;

} // namespace nnet
