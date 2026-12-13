#pragma once

#include "utils/concepts.hpp"
#include "utils/numeric-traits.hpp"

#include <cmath>
#include <concepts>
#include <cstddef>
#include <nlohmann/json.hpp>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace nnet {

/**
 * Per-feature z-score standardizer (zero mean, unit population standard deviation)
 * operating on column-batched Eigen matrices (features x batchSize) or sample vectors.
 *
 * Constant features (std <= eps) keep scale = 1.0 so they map cleanly to 0 without
 * division-by-zero blowup and invert back to their exact constant mean.
 * Always fit strictly on training data before transforming validation/test splits.
 */
template <NumericTraitsLike NumericTraitsType = DoubleTraits> class StandardScaler {
  public:
    using NumericType = typename NumericTraitsType::NumericType;
    using VectorXType = typename NumericTraitsType::VectorXType;
    using MatrixXType = typename NumericTraitsType::MatrixXType;
    using SamplePair = std::pair<VectorXType, VectorXType>;

    explicit StandardScaler(NumericType eps = NumericType{1e-12}) : mEps(eps) {
        if (!std::isfinite(mEps) || mEps <= NumericType{0}) {
            throw std::invalid_argument("StandardScaler requires finite positive eps");
        }
    }

    [[nodiscard]] bool isFitted() const noexcept { return mFitted; }
    [[nodiscard]] NumericType eps() const noexcept { return mEps; }
    [[nodiscard]] std::size_t numFeatures() const noexcept {
        return mFitted ? static_cast<std::size_t>(mMean.size()) : 0U;
    }
    [[nodiscard]] VectorXType const& mean() const {
        requireFitted();
        return mMean;
    }
    [[nodiscard]] VectorXType const& scale() const {
        requireFitted();
        return mScale;
    }

    /// Fits per-feature mean and standard deviation across columns of `data` (features x N).
    template <typename Derived>
        requires std::same_as<typename Derived::Scalar, NumericType>
    void fit(Eigen::MatrixBase<Derived> const& data) {
        if (data.rows() == 0 || data.cols() == 0) {
            throw std::invalid_argument("StandardScaler::fit requires a non-empty matrix");
        }
        if (!data.allFinite()) {
            throw std::invalid_argument("StandardScaler::fit requires finite values");
        }

        VectorXType newMean = data.rowwise().mean();
        const VectorXType newStd = (data.colwise() - newMean).array().square().rowwise().mean().sqrt().matrix();
        VectorXType newScale = (newStd.array() > mEps).select(newStd.array(), NumericType{1}).matrix();

        mMean = std::move(newMean);
        mScale = std::move(newScale);
        mFitted = true;
    }

    /// Fits scaler on the input vectors of a (input, target) dataset.
    void fitInputs(std::span<SamplePair const> dataset) { fit(packSide(dataset, /*takeInputs=*/true)); }
    void fitInputs(std::vector<SamplePair> const& dataset) { fitInputs(std::span<SamplePair const>(dataset)); }

    /// Fits scaler on the target vectors of a (input, target) dataset.
    void fitTargets(std::span<SamplePair const> dataset) { fit(packSide(dataset, /*takeInputs=*/false)); }
    void fitTargets(std::vector<SamplePair> const& dataset) { fitTargets(std::span<SamplePair const>(dataset)); }

    /// Standardizes a single column vector or a column-batched matrix (features x N).
    template <typename Derived>
        requires std::same_as<typename Derived::Scalar, NumericType>
    [[nodiscard]] auto transform(Eigen::MatrixBase<Derived> const& data) const {
        validateTransformInput(data, "transform");
        if constexpr (Derived::ColsAtCompileTime == 1) {
            VectorXType out = ((data - mMean).array() / mScale.array()).matrix();
            return out;
        } else {
            MatrixXType out = ((data.colwise() - mMean).array().colwise() / mScale.array()).matrix();
            return out;
        }
    }

    /// Maps standardized values back to original feature units.
    template <typename Derived>
        requires std::same_as<typename Derived::Scalar, NumericType>
    [[nodiscard]] auto inverseTransform(Eigen::MatrixBase<Derived> const& scaled) const {
        validateTransformInput(scaled, "inverseTransform");
        if constexpr (Derived::ColsAtCompileTime == 1) {
            VectorXType out = (scaled.array() * mScale.array()).matrix() + mMean;
            return out;
        } else {
            MatrixXType out = (scaled.array().colwise() * mScale.array()).matrix().colwise() + mMean;
            return out;
        }
    }

    template <typename Derived>
        requires std::same_as<typename Derived::Scalar, NumericType>
    [[nodiscard]] auto fitTransform(Eigen::MatrixBase<Derived> const& data) {
        fit(data);
        return transform(data);
    }

    /// Returns a copy of `dataset` with standardized inputs and untouched targets.
    [[nodiscard]] std::vector<SamplePair> transformInputs(std::span<SamplePair const> dataset) const {
        requireFitted();
        std::vector<SamplePair> result;
        result.reserve(dataset.size());
        for (auto const& [x, y] : dataset) {
            result.emplace_back(transform(x), y);
        }
        return result;
    }

    [[nodiscard]] std::vector<SamplePair> transformInputs(std::vector<SamplePair> const& dataset) const {
        return transformInputs(std::span<SamplePair const>(dataset));
    }

    /// Returns a copy of `dataset` with untouched inputs and standardized targets.
    [[nodiscard]] std::vector<SamplePair> transformTargets(std::span<SamplePair const> dataset) const {
        requireFitted();
        std::vector<SamplePair> result;
        result.reserve(dataset.size());
        for (auto const& [x, y] : dataset) {
            result.emplace_back(x, transform(y));
        }
        return result;
    }

    [[nodiscard]] std::vector<SamplePair> transformTargets(std::vector<SamplePair> const& dataset) const {
        return transformTargets(std::span<SamplePair const>(dataset));
    }

    [[nodiscard]] nlohmann::json toJson() const {
        requireFitted();
        nlohmann::json meanArr = nlohmann::json::array();
        nlohmann::json scaleArr = nlohmann::json::array();
        for (Eigen::Index i = 0; i < mMean.size(); ++i) {
            meanArr.push_back(mMean(i));
            scaleArr.push_back(mScale(i));
        }
        return nlohmann::json{
            {"type", "standard_scaler"},
            {"eps", mEps},
            {"mean", std::move(meanArr)},
            {"scale", std::move(scaleArr)},
        };
    }

    [[nodiscard]] static StandardScaler fromJson(nlohmann::json const& json) {
        if (!json.is_object() || !json.contains("type") || !json.at("type").is_string() ||
            json.at("type").get<std::string>() != "standard_scaler") {
            throw std::invalid_argument("StandardScaler JSON missing type 'standard_scaler'");
        }
        if (!json.contains("eps") || !json.at("eps").is_number()) {
            throw std::invalid_argument("StandardScaler JSON missing numeric 'eps'");
        }
        if (!json.contains("mean") || !json.at("mean").is_array() || !json.contains("scale") ||
            !json.at("scale").is_array()) {
            throw std::invalid_argument("StandardScaler JSON requires 'mean' and 'scale' arrays");
        }

        const auto epsVal = json.at("eps").get<NumericType>();
        StandardScaler scaler(epsVal);

        auto const& meanArr = json.at("mean");
        auto const& scaleArr = json.at("scale");
        if (meanArr.empty() || meanArr.size() != scaleArr.size()) {
            throw std::invalid_argument("StandardScaler JSON 'mean' and 'scale' must be non-empty and equal length");
        }

        const auto dim = static_cast<Eigen::Index>(meanArr.size());
        VectorXType loadedMean(dim);
        VectorXType loadedScale(dim);
        for (Eigen::Index i = 0; i < dim; ++i) {
            const auto idx = static_cast<std::size_t>(i);
            if (!meanArr[idx].is_number() || !scaleArr[idx].is_number()) {
                throw std::invalid_argument("StandardScaler JSON entries must be numeric");
            }
            const auto m = meanArr[idx].get<NumericType>();
            const auto s = scaleArr[idx].get<NumericType>();
            if (!std::isfinite(m) || !std::isfinite(s) || s <= NumericType{0}) {
                throw std::invalid_argument("StandardScaler JSON requires finite mean and positive finite scale");
            }
            loadedMean(i) = m;
            loadedScale(i) = s;
        }

        scaler.mMean = std::move(loadedMean);
        scaler.mScale = std::move(loadedScale);
        scaler.mFitted = true;
        return scaler;
    }

    [[nodiscard]] bool operator==(StandardScaler const& other) const noexcept {
        return mEps == other.mEps && mFitted == other.mFitted && mMean == other.mMean && mScale == other.mScale;
    }

  private:
    void requireFitted() const {
        if (!mFitted) {
            throw std::logic_error("StandardScaler has not been fitted");
        }
    }

    template <typename Derived>
    void validateTransformInput(Eigen::MatrixBase<Derived> const& data, char const* fn) const {
        requireFitted();
        if (data.rows() != mMean.size() || data.cols() == 0) {
            throw std::invalid_argument(std::string("StandardScaler::") + fn + " feature dimension mismatch");
        }
        if (!data.allFinite()) {
            throw std::invalid_argument(std::string("StandardScaler::") + fn + " requires finite values");
        }
    }

    [[nodiscard]] static MatrixXType packSide(std::span<SamplePair const> dataset, bool takeInputs) {
        if (dataset.empty()) {
            throw std::invalid_argument("StandardScaler requires a non-empty dataset");
        }
        const Eigen::Index dim = takeInputs ? dataset.front().first.size() : dataset.front().second.size();
        if (dim == 0) {
            throw std::invalid_argument("StandardScaler requires non-empty feature vectors");
        }
        const auto count = static_cast<Eigen::Index>(dataset.size());
        MatrixXType mat(dim, count);
        for (Eigen::Index col = 0; col < count; ++col) {
            VectorXType const& vec = takeInputs ? dataset[static_cast<std::size_t>(col)].first
                                                : dataset[static_cast<std::size_t>(col)].second;
            if (vec.size() != dim) {
                throw std::invalid_argument("StandardScaler encountered inconsistent vector dimensions");
            }
            mat.col(col) = vec;
        }
        return mat;
    }

    NumericType mEps;
    bool mFitted{false};
    VectorXType mMean;
    VectorXType mScale;
};

} // namespace nnet
