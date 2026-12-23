// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
#include "perf_precomp.hpp"

namespace opencv_test { namespace {

typedef tuple<Size, MatType> srcSize_srcType_t;
typedef perf::TestBaseWithParam<srcSize_srcType_t>
        srcSize_srcType;

PERF_TEST_P(srcSize_srcType, areaOpening,
            testing::Combine(
                testing::Values(TYPICAL_MAT_SIZES),
                testing::Values(CV_8UC1, CV_8SC1, CV_16SC1, CV_16UC1, CV_32SC1, CV_32FC1)
                )
            )
{
    Size srcSize  = get<0>(GetParam());
    int  srcType  = get<1>(GetParam());

    Mat src(srcSize, srcType);
    Mat dst;

    declare.in(src, WARMUP_RNG);

    TEST_CYCLE_N(4)
    {
        morpho_attribute_filters::areaOpening(src, dst, 10, cv::MORPH_RECT);
    }

    SANITY_CHECK_NOTHING();
}

}} // namespace
