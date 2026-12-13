#pragma once

#include "tensor/tensor.hpp"
#include "utils/concepts.hpp"

#include <array>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace nnet {

/**
 * Spatial convolution window geometry for 2-D im2col / col2im transforms.
 */
struct Conv2DParams {
    std::size_t kernelH{1};
    std::size_t kernelW{1};
    std::size_t strideH{1};
    std::size_t strideW{1};
    std::size_t padH{0};
    std::size_t padW{0};
    std::size_t dilationH{1};
    std::size_t dilationW{1};
};

namespace tensor::details {

[[nodiscard]] inline std::pair<std::size_t, std::size_t> validateConv2DGeometry(std::size_t inH, std::size_t inW,
                                                                                Conv2DParams const& params) {
    if (params.kernelH == 0 || params.kernelW == 0) {
        throw std::invalid_argument("Conv2DParams kernel dimensions must be >= 1");
    }
    if (params.strideH == 0 || params.strideW == 0) {
        throw std::invalid_argument("Conv2DParams stride dimensions must be >= 1");
    }
    if (params.dilationH == 0 || params.dilationW == 0) {
        throw std::invalid_argument("Conv2DParams dilation dimensions must be >= 1");
    }

    constexpr auto maxSigned = static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());
    if (inH > maxSigned || inW > maxSigned || params.padH > (maxSigned - inH) / 2 ||
        params.padW > (maxSigned - inW) / 2) {
        throw std::overflow_error("Conv2DParams padded input size overflow");
    }
    const std::size_t paddedH = inH + (2U * params.padH);
    const std::size_t paddedW = inW + (2U * params.padW);

    if (params.kernelH - 1 > (maxSigned - 1) / params.dilationH ||
        params.kernelW - 1 > (maxSigned - 1) / params.dilationW) {
        throw std::overflow_error("Conv2DParams effective kernel size overflow");
    }
    const std::size_t effKH = params.dilationH * (params.kernelH - 1) + 1;
    const std::size_t effKW = params.dilationW * (params.kernelW - 1) + 1;
    if (paddedH < effKH || paddedW < effKW) {
        throw std::invalid_argument("Conv2D effective kernel (" + std::to_string(effKH) + "x" + std::to_string(effKW) +
                                    ") exceeds padded input (" + std::to_string(paddedH) + "x" +
                                    std::to_string(paddedW) + ")");
    }
    const std::size_t outH = (paddedH - effKH) / params.strideH + 1;
    const std::size_t outW = (paddedW - effKW) / params.strideW + 1;
    return {outH, outW};
}

} // namespace tensor::details

/**
 * Computes output spatial height and width (outH, outW) for a 2-D convolution window.
 */
[[nodiscard]] inline std::pair<std::size_t, std::size_t> conv2dOutputShape(std::size_t inH, std::size_t inW,
                                                                           Conv2DParams const& params) {
    return tensor::details::validateConv2DGeometry(inH, inW, params);
}

/**
 * Unfolds a 4-D NCHW tensor [N, C, H, W] into sliding local patches of shape
 * [N, C * kernelH * kernelW, outH * outW] (matching PyTorch's unfold layout).
 * Zero-pads out-of-bounds pixels when padH > 0 or padW > 0.
 */
template <FloatingScalar T> [[nodiscard]] Tensor<T> im2col(Tensor<T> const& input, Conv2DParams const& params) {
    if (input.rank() != 4) {
        throw std::invalid_argument("im2col requires a 4-D NCHW tensor, got rank " + std::to_string(input.rank()));
    }
    const std::size_t batch = input.shape()[0];
    const std::size_t channels = input.shape()[1];
    const std::size_t inH = input.shape()[2];
    const std::size_t inW = input.shape()[3];
    const auto [outH, outW] = tensor::details::validateConv2DGeometry(inH, inW, params);

    const std::size_t patchSize =
        tensor::details::checkedProduct(std::array<std::size_t, 2>{params.kernelH, params.kernelW});
    const std::size_t colRows = tensor::details::checkedProduct(std::array<std::size_t, 2>{channels, patchSize});
    const std::size_t colCols = tensor::details::checkedProduct(std::array<std::size_t, 2>{outH, outW});

    Tensor<T> out(Shape{batch, colRows, colCols}, T{0});
    if (out.empty()) {
        return out;
    }

    const Tensor<T> src = input.contiguous();
    T const* srcData = src.data();
    T* dstData = out.data();
    const std::size_t srcBatchStride = channels * inH * inW;
    const std::size_t srcChannelStride = inH * inW;
    const std::size_t dstBatchStride = colRows * colCols;

    for (std::size_t n = 0; n < batch; ++n) {
        T const* batchIn = srcData + n * srcBatchStride;
        T* batchOut = dstData + n * dstBatchStride;

        for (std::size_t c = 0; c < channels; ++c) {
            T const* chanIn = batchIn + c * srcChannelStride;
            for (std::size_t kh = 0; kh < params.kernelH; ++kh) {
                for (std::size_t kw = 0; kw < params.kernelW; ++kw) {
                    const std::size_t colRow = (c * patchSize) + (kh * params.kernelW) + kw;
                    T* dstRow = batchOut + colRow * colCols;

                    for (std::size_t oh = 0; oh < outH; ++oh) {
                        const auto ih = static_cast<std::ptrdiff_t>(oh * params.strideH + kh * params.dilationH) -
                                        static_cast<std::ptrdiff_t>(params.padH);
                        if (ih < 0 || static_cast<std::size_t>(ih) >= inH) {
                            continue;
                        }
                        const std::size_t inRowOffset = static_cast<std::size_t>(ih) * inW;
                        const std::size_t outRowOffset = oh * outW;

                        for (std::size_t ow = 0; ow < outW; ++ow) {
                            const auto iw = static_cast<std::ptrdiff_t>(ow * params.strideW + kw * params.dilationW) -
                                            static_cast<std::ptrdiff_t>(params.padW);
                            if (iw < 0 || static_cast<std::size_t>(iw) >= inW) {
                                continue;
                            }
                            dstRow[outRowOffset + ow] = chanIn[inRowOffset + static_cast<std::size_t>(iw)];
                        }
                    }
                }
            }
        }
    }
    return out;
}

/**
 * Exact adjoint (transpose) of im2col: folds columns of shape
 * [N, C * kernelH * kernelW, outH * outW] back into [N, C, inH, inW] by summing overlapping
 * receptive-field contributions.
 */
template <FloatingScalar T>
[[nodiscard]] Tensor<T> col2im(Tensor<T> const& cols, std::size_t inH, std::size_t inW, Conv2DParams const& params) {
    if (cols.rank() != 3) {
        throw std::invalid_argument("col2im requires a 3-D tensor [N, C*kH*kW, outH*outW], got rank " +
                                    std::to_string(cols.rank()));
    }
    const auto [outH, outW] = tensor::details::validateConv2DGeometry(inH, inW, params);
    const std::size_t batch = cols.shape()[0];
    const std::size_t colRows = cols.shape()[1];
    const std::size_t colCols = cols.shape()[2];

    const std::size_t patchSize =
        tensor::details::checkedProduct(std::array<std::size_t, 2>{params.kernelH, params.kernelW});
    if (colRows % patchSize != 0) {
        throw std::invalid_argument("col2im dimension 1 (" + std::to_string(colRows) +
                                    ") is not divisible by kernelH * kernelW (" + std::to_string(patchSize) + ")");
    }
    const std::size_t expectedCols = tensor::details::checkedProduct(std::array<std::size_t, 2>{outH, outW});
    if (colCols != expectedCols) {
        throw std::invalid_argument("col2im dimension 2 (" + std::to_string(colCols) +
                                    ") does not match outH * outW (" + std::to_string(expectedCols) + ")");
    }
    const std::size_t channels = colRows / patchSize;

    Tensor<T> out(Shape{batch, channels, inH, inW}, T{0});
    if (out.empty()) {
        return out;
    }

    const Tensor<T> src = cols.contiguous();
    T const* srcData = src.data();
    T* dstData = out.data();
    const std::size_t srcBatchStride = colRows * colCols;
    const std::size_t dstBatchStride = channels * inH * inW;
    const std::size_t dstChannelStride = inH * inW;

    for (std::size_t n = 0; n < batch; ++n) {
        T const* batchIn = srcData + n * srcBatchStride;
        T* batchOut = dstData + n * dstBatchStride;

        for (std::size_t c = 0; c < channels; ++c) {
            T* chanOut = batchOut + c * dstChannelStride;
            for (std::size_t kh = 0; kh < params.kernelH; ++kh) {
                for (std::size_t kw = 0; kw < params.kernelW; ++kw) {
                    const std::size_t colRow = (c * patchSize) + (kh * params.kernelW) + kw;
                    T const* srcRow = batchIn + colRow * colCols;

                    for (std::size_t oh = 0; oh < outH; ++oh) {
                        const auto ih = static_cast<std::ptrdiff_t>(oh * params.strideH + kh * params.dilationH) -
                                        static_cast<std::ptrdiff_t>(params.padH);
                        if (ih < 0 || static_cast<std::size_t>(ih) >= inH) {
                            continue;
                        }
                        const std::size_t outRowOffset = static_cast<std::size_t>(ih) * inW;
                        const std::size_t inRowOffset = oh * outW;

                        for (std::size_t ow = 0; ow < outW; ++ow) {
                            const auto iw = static_cast<std::ptrdiff_t>(ow * params.strideW + kw * params.dilationW) -
                                            static_cast<std::ptrdiff_t>(params.padW);
                            if (iw < 0 || static_cast<std::size_t>(iw) >= inW) {
                                continue;
                            }
                            chanOut[outRowOffset + static_cast<std::size_t>(iw)] += srcRow[inRowOffset + ow];
                        }
                    }
                }
            }
        }
    }
    return out;
}

} // namespace nnet
