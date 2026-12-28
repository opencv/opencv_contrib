// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#ifndef OPENCV_CUDAFILTERS_ARBITRARY_KSIZE_HPP
#define OPENCV_CUDAFILTERS_ARBITRARY_KSIZE_HPP

#include <climits>

#include "opencv2/core/cuda/common.hpp"
#include "opencv2/core/cuda/saturate_cast.hpp"
#include "opencv2/core/cuda/vec_math.hpp"

using namespace cv::cuda;
using namespace cv::cuda::device;

namespace filter
{
    // Same index as cv::borderInterpolate(), for a position p outside a line of len pixels
    __device__ __forceinline__ int borderIndex(int p, int len, int brd_type)
    {
        if (len <= 1)
            return 0;
        if (brd_type == cv::BORDER_REPLICATE)
            return p < 0 ? 0 : len - 1;

        const unsigned int ulen = static_cast<unsigned int>(len);
        const unsigned int delta = brd_type == cv::BORDER_REFLECT101 ? 1u : 0u;
        const unsigned int m = brd_type == cv::BORDER_WRAP ? ulen : 2u * (ulen - delta);
        unsigned int r;
        if (p < 0)
        {
            const unsigned int rem = (0u - static_cast<unsigned int>(p)) % m;
            r = rem == 0u ? 0u : m - rem;
        }
        else
        {
            r = static_cast<unsigned int>(p) % m;
        }
        if (brd_type == cv::BORDER_WRAP)
            return static_cast<int>(r);
        return static_cast<int>(r < ulen ? r : m - 1u + delta - r);
    }

    // Row filter (ROW) or column filter for any ksize. The filters for ksize <= 32 are faster:
    // they keep the pixels around a block in shared memory.
    template <bool ROW, typename T, typename D>
    __global__ void linearFilterAnyKsize(const PtrStepSz<T> src, PtrStep<D> dst, const float* kernel, const int ksize, const int anchor, const int brd_type)
    {
        typedef typename TypeVec<float, VecTraits<T>::cn>::vec_type sum_t;

        const int x = blockIdx.x * blockDim.x + threadIdx.x;
        if (x >= src.cols)
            return;

        const int y_step = gridDim.y * blockDim.y;
        for (int y = blockIdx.y * blockDim.y + threadIdx.y; y < src.rows; y += y_step)
        {
            const int len = ROW ? src.cols : src.rows;
            const int p0 = (ROW ? x : y) - anchor;
            sum_t sum = VecTraits<sum_t>::all(0);

            if (p0 >= 0 && ksize <= len - p0)
            {
                for (int k = 0; k < ksize; ++k)
                    sum = sum + saturate_cast<sum_t>(ROW ? src(y, p0 + k) : src(p0 + k, x)) * kernel[k];
            }
            else
            {
                const int k_start = ::min(::max(0, -p0), ksize);
                const int k_end = (p0 < 0 && len > INT_MAX + p0) ? ksize : ::max(k_start, ::min(ksize, len - p0));

                if (brd_type != cv::BORDER_CONSTANT)
                {
                    for (int k = 0; k < k_start; ++k)
                    {
                        const int p = borderIndex(p0 + k, len, brd_type);
                        sum = sum + saturate_cast<sum_t>(ROW ? src(y, p) : src(p, x)) * kernel[k];
                    }
                }
                for (int k = k_start; k < k_end; ++k)
                    sum = sum + saturate_cast<sum_t>(ROW ? src(y, p0 + k) : src(p0 + k, x)) * kernel[k];
                if (brd_type != cv::BORDER_CONSTANT)
                {
                    for (int k = k_end; k < ksize; ++k)
                    {
                        const int p = borderIndex(p0 + k, len, brd_type);
                        sum = sum + saturate_cast<sum_t>(ROW ? src(y, p) : src(p, x)) * kernel[k];
                    }
                }
            }

            dst(y, x) = saturate_cast<D>(sum);
        }
    }

    template <bool ROW, typename T, typename D>
    void linearAnyKsize(PtrStepSz<T> src, PtrStepSz<D> dst, const float* kernel, int ksize, int anchor, int brd_type, cudaStream_t stream)
    {
        if (src.rows <= 0 || src.cols <= 0)
            return;

        const dim3 block(32, 8);
        const dim3 grid(divUp(src.cols, block.x), ::min(divUp(src.rows, block.y), 65535));

        linearFilterAnyKsize<ROW, T, D><<<grid, block, 0, stream>>>(src, dst, kernel, ksize, anchor, brd_type);
        cudaSafeCall( cudaGetLastError() );

        if (stream == 0)
            cudaSafeCall( cudaDeviceSynchronize() );
    }
}

#endif
