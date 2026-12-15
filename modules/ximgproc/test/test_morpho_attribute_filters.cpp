// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "test_precomp.hpp"
#include "opencv2/ximgproc/morpho_attribute_filters.hpp"
#include "opencv2/ts/cuda_test.hpp"

#undef EXPECT_MAT_NEAR
#undef ASSERT_MAT_NEAR
#define EXPECT_MAT_NEAR(m1, m2, eps) EXPECT_PRED_FORMAT3(cvtest::assertMatNear, m1, m2, eps)
#define ASSERT_MAT_NEAR(m1, m2, eps) ASSERT_PRED_FORMAT3(cvtest::assertMatNear, m1, m2, eps)

namespace opencv_test { namespace {

typedef testing::TestWithParam<int> Imgproc_AreaOpeningAccuracy;

static std::string areaOpeningTypeName(const testing::TestParamInfo<int>& info)
{
    return typeToString(info.param);
}

static Mat makeImage(const Mat& pixels, int type)
{
    Mat plane;
    pixels.convertTo(plane, CV_MAT_DEPTH(type));
    return plane;
}

TEST_P(Imgproc_AreaOpeningAccuracy, accuracy)
{
    const Mat input_pixels = Mat_<uchar>({5, 10}, {
4 ,4 ,3 ,3 ,3 ,3 ,3 ,3 ,4 ,4,
4 ,3 ,3 ,3 ,3 ,3 ,3 ,3 ,4 ,3,
3 ,3 ,3 ,3 ,3 ,3 ,4 ,4 ,3 ,3,
3 ,3 ,3 ,3 ,3 ,3 ,3 ,4 ,3 ,3,
3 ,3 ,3 ,3 ,3 ,3 ,3 ,3 ,3 ,3});

    const Mat src = makeImage(input_pixels, GetParam());

    {
    const Mat expected_pixels_morphorect = Mat_<uchar>({5, 10}, {
3, 3, 3, 3, 3, 3, 3, 3, 4, 4,
3, 3, 3, 3, 3, 3, 3, 3, 4, 3,
3, 3, 3, 3, 3, 3, 4, 4, 3, 3,
3, 3, 3, 3, 3, 3, 3, 4, 3, 3,
3, 3, 3, 3, 3, 3, 3, 3, 3, 3});

    const Mat expected_dst_morphorect = makeImage(expected_pixels_morphorect, GetParam());

    Mat actual_dst = src.clone();

    ximgproc::morpho_attribute_filters::areaOpening(src, actual_dst, 4, cv::MORPH_RECT);
    EXPECT_MAT_NEAR(expected_dst_morphorect, actual_dst, 0);
    }

    {
    const Mat expected_pixels_morphocross = Mat_<uchar>({5, 10}, {
3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
3, 3, 3, 3, 3, 3, 3, 3, 3, 3});

    const Mat expected_dst_morphocross = makeImage(expected_pixels_morphocross, GetParam());

    Mat actual_dst = src.clone();

    ximgproc::morpho_attribute_filters::areaOpening(src, actual_dst, 4, cv::MORPH_CROSS);
    EXPECT_MAT_NEAR(expected_dst_morphocross, actual_dst, 0);
    }
}

INSTANTIATE_TEST_CASE_P(Types, Imgproc_AreaOpeningAccuracy,
    testing::Values(CV_8UC1, CV_8SC1, CV_16SC1, CV_16UC1, CV_32SC1, CV_32FC1),
    areaOpeningTypeName);


}} // namespace
/* End of file. */