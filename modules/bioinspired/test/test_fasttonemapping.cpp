// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "test_precomp.hpp"

namespace opencv_test { namespace {

typedef testing::TestWithParam<int> Bioinspired_RetinaFastToneMapping;

TEST_P(Bioinspired_RetinaFastToneMapping, output_is_not_black)
{
    const int cn = GetParam();
    Mat input(48, 64, CV_8UC(cn));
    for (int y = 0; y < input.rows; y++)
        for (int x = 0; x < input.cols; x++)
            for (int c = 0; c < cn; c++)
                input.ptr<uchar>(y)[x * cn + c] = saturate_cast<uchar>(x * 4 + c * 20 + ((y / 8) % 2) * 60);

    Ptr<bioinspired::RetinaFastToneMapping> toneMapping = bioinspired::RetinaFastToneMapping::create(input.size());
    Mat output;
    toneMapping->applyFastToneMapping(input, output);

    ASSERT_EQ(input.type(), output.type());
    ASSERT_EQ(input.size(), output.size());
    double minVal = 0, maxVal = 0;
    minMaxLoc(output.reshape(1), &minVal, &maxVal);
    EXPECT_GT(maxVal - minVal, 100);
}

INSTANTIATE_TEST_CASE_P(/**/, Bioinspired_RetinaFastToneMapping, testing::Values(1, 3));

}} // namespace
