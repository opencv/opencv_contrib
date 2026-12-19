// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "test_precomp.hpp"

#include <climits>
#include <vector>

namespace opencv_test {
namespace extrapolation_detail {

template <class Brd>
__global__ void evalBorderIndicesKernel(const int* coords,
                                        int* out_idx,
                                        int* out_low,
                                        int* out_high,
                                        int* out_composed,
                                        int count,
                                        int len)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= count)
        return;

    const int i = coords[tid];
    out_idx[tid] = Brd::idx(i, len);
    out_low[tid] = Brd::idx_low(i, len);
    out_high[tid] = Brd::idx_high(i, len);
    out_composed[tid] = Brd::idx_low(Brd::idx_high(i, len), len);
}

} // namespace extrapolation_detail

namespace {

template <class Brd>
void verifyBorder(int borderType)
{
    std::vector<int> coords;
    coords.reserve(205);
    for (int i = -100; i <= 100; ++i)
        coords.push_back(i);
    coords.push_back(INT_MIN);
    coords.push_back(INT_MIN + 1);
    coords.push_back(INT_MAX - 1);
    coords.push_back(INT_MAX);

    const int count = static_cast<int>(coords.size());
    cv::Mat h_coords(1, count, CV_32SC1, coords.data());
    cv::cuda::GpuMat d_coords;
    d_coords.upload(h_coords);

    const int lens[] = { -1, 0, 1, 2, 3, 5, 7, INT_MAX };
    cv::cuda::GpuMat d_out(4, count, CV_32SC1);
    cv::Mat h_out;

    for (size_t li = 0; li < sizeof(lens) / sizeof(lens[0]); ++li)
    {
        const int len = lens[li];
        extrapolation_detail::evalBorderIndicesKernel<Brd><<<cv::cudev::divUp(count, 128), 128>>>(
            d_coords.ptr<int>(),
            d_out.ptr<int>(0),
            d_out.ptr<int>(1),
            d_out.ptr<int>(2),
            d_out.ptr<int>(3),
            count,
            len);
        CV_CUDEV_SAFE_CALL(cudaGetLastError());
        CV_CUDEV_SAFE_CALL(cudaDeviceSynchronize());

        d_out.download(h_out);

        for (int k = 0; k < count; ++k)
        {
            const int coord = coords[static_cast<size_t>(k)];
            const int expected = (len <= 0) ? 0 : cv::borderInterpolate(coord, len, borderType);
            EXPECT_EQ(expected, h_out.at<int>(0, k)) << "idx(" << coord << ", " << len << ")";
            EXPECT_EQ(expected, h_out.at<int>(1, k)) << "idx_low(" << coord << ", " << len << ")";
            EXPECT_EQ(expected, h_out.at<int>(2, k)) << "idx_high(" << coord << ", " << len << ")";
            EXPECT_EQ(expected, h_out.at<int>(3, k)) << "idx_low(idx_high(" << coord << ", " << len << "), " << len << ")";
        }
    }
}

} // namespace

// outside the anonymous namespace: nvcc warns there that gtest's test_info_ members are never referenced
TEST(Extrapolation, BrdReflect)
{
    verifyBorder<cv::cudev::BrdReflect>(cv::BORDER_REFLECT);
}

TEST(Extrapolation, BrdReflect101)
{
    verifyBorder<cv::cudev::BrdReflect101>(cv::BORDER_REFLECT_101);
}

TEST(Extrapolation, BrdWrap)
{
    verifyBorder<cv::cudev::BrdWrap>(cv::BORDER_WRAP);
}

} // namespace opencv_test
