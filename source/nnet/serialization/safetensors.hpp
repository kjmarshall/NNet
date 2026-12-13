#pragma once

#include "utils/concepts.hpp"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <Eigen/Core>
#include <filesystem>
#include <iosfwd>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace nnet::safetensors {

enum class DType : unsigned char { F32, F64 };

[[nodiscard]] std::string_view dtypeToString(DType dtype) noexcept;
[[nodiscard]] DType dtypeFromString(std::string_view name);
[[nodiscard]] std::size_t dtypeSizeBytes(DType dtype) noexcept;

template <FloatingScalar T> [[nodiscard]] constexpr DType dtypeOf() noexcept {
    if constexpr (std::is_same_v<T, float>) {
        return DType::F32;
    } else if constexpr (std::is_same_v<T, double>) {
        return DType::F64;
    } else {
        static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>,
                      "Safetensors only supports float (F32) and double (F64)");
        return DType::F64;
    }
}

struct TensorRecord {
    DType dtype{DType::F64};
    std::vector<std::size_t> shape;
    std::vector<std::byte> bytes;

    [[nodiscard]] std::size_t numElements() const;
};

struct SafetensorsFile {
    std::map<std::string, std::string> metadata;
    std::map<std::string, TensorRecord> tensors;
};

void writeSafetensors(std::ostream& os, SafetensorsFile const& file);
void writeSafetensors(std::filesystem::path const& path, SafetensorsFile const& file);

[[nodiscard]] SafetensorsFile readSafetensors(std::istream& is);
[[nodiscard]] SafetensorsFile readSafetensors(std::filesystem::path const& path);

namespace details {

template <FloatingScalar T> void writeLittleEndianScalar(std::byte* dst, T value) noexcept {
    if constexpr (std::endian::native == std::endian::little) {
        std::memcpy(dst, &value, sizeof(T));
    } else {
        std::array<std::byte, sizeof(T)> raw{};
        std::memcpy(raw.data(), &value, sizeof(T));
        for (std::size_t i = 0; i < sizeof(T); ++i) {
            dst[i] = raw.at(sizeof(T) - 1 - i);
        }
    }
}

template <FloatingScalar T> [[nodiscard]] T readLittleEndianScalar(std::byte const* src) noexcept {
    T value{};
    if constexpr (std::endian::native == std::endian::little) {
        std::memcpy(&value, src, sizeof(T));
    } else {
        std::array<std::byte, sizeof(T)> raw{};
        for (std::size_t i = 0; i < sizeof(T); ++i) {
            raw.at(i) = src[sizeof(T) - 1 - i];
        }
        std::memcpy(&value, raw.data(), sizeof(T));
    }
    return value;
}

} // namespace details

/**
 * Packs a 2D (or 1D vector stored as rows x 1) Eigen matrix into a row-major
 * little-endian Safetensors TensorRecord (interoperable with NumPy/PyTorch).
 */
template <FloatingScalar NumericType, typename Derived>
[[nodiscard]] TensorRecord packMatrix(Eigen::MatrixBase<Derived> const& mat, std::vector<std::size_t> shape = {}) {
    static_assert(std::is_same_v<typename Derived::Scalar, NumericType>);
    const auto rows = static_cast<std::size_t>(mat.rows());
    const auto cols = static_cast<std::size_t>(mat.cols());
    if (shape.empty()) {
        shape = {rows, cols};
    }

    TensorRecord record;
    record.dtype = dtypeOf<NumericType>();
    record.shape = std::move(shape);
    if (record.numElements() != rows * cols) {
        throw std::invalid_argument("packMatrix shape element count does not match matrix dimensions");
    }

    record.bytes.resize(rows * cols * sizeof(NumericType));
    std::size_t offset = 0;
    for (Eigen::Index r = 0; r < mat.rows(); ++r) {
        for (Eigen::Index c = 0; c < mat.cols(); ++c) {
            details::writeLittleEndianScalar<NumericType>(record.bytes.data() + offset, mat(r, c));
            offset += sizeof(NumericType);
        }
    }
    return record;
}

/**
 * Unpacks a row-major little-endian Safetensors TensorRecord into an Eigen matrix
 * of shape (rows x cols).
 */
template <FloatingScalar NumericType>
[[nodiscard]] Eigen::Matrix<NumericType, Eigen::Dynamic, Eigen::Dynamic>
unpackMatrix(TensorRecord const& record, Eigen::Index rows, Eigen::Index cols) {
    if (record.dtype != dtypeOf<NumericType>()) {
        throw std::invalid_argument("Tensor dtype mismatch: expected " +
                                    std::string(dtypeToString(dtypeOf<NumericType>())) + ", got " +
                                    std::string(dtypeToString(record.dtype)));
    }
    if (rows < 0 || cols < 0) {
        throw std::invalid_argument("unpackMatrix dimensions must be non-negative");
    }
    const auto expectedElems = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
    if (record.numElements() != expectedElems || record.bytes.size() != expectedElems * sizeof(NumericType)) {
        throw std::invalid_argument("Tensor element count does not match target matrix dimensions");
    }

    Eigen::Matrix<NumericType, Eigen::Dynamic, Eigen::Dynamic> mat(rows, cols);
    std::size_t offset = 0;
    for (Eigen::Index r = 0; r < rows; ++r) {
        for (Eigen::Index c = 0; c < cols; ++c) {
            mat(r, c) = details::readLittleEndianScalar<NumericType>(record.bytes.data() + offset);
            offset += sizeof(NumericType);
        }
    }
    return mat;
}

/**
 * Unpacks a 1D or 2D Safetensors TensorRecord directly using its stored shape
 * (1D tensors of shape [N] unpack to N x 1 matrices).
 */
template <FloatingScalar NumericType>
[[nodiscard]] Eigen::Matrix<NumericType, Eigen::Dynamic, Eigen::Dynamic> unpackMatrix(TensorRecord const& record) {
    if (record.shape.size() == 1) {
        return unpackMatrix<NumericType>(record, static_cast<Eigen::Index>(record.shape[0]), 1);
    }
    if (record.shape.size() == 2) {
        return unpackMatrix<NumericType>(record, static_cast<Eigen::Index>(record.shape[0]),
                                         static_cast<Eigen::Index>(record.shape[1]));
    }
    throw std::invalid_argument("Expected 1D or 2D tensor when unpacking into Eigen matrix");
}

} // namespace nnet::safetensors
