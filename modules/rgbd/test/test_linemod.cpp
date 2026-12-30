// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "test_precomp.hpp"

namespace opencv_test { namespace {

    TEST(RGBD_Linemod, MatchUnalignedPyramidLevel)
    {
        // 400 px wide: the second pyramid level is 200 px wide, so its rows are not 16-byte aligned.
        cv::Ptr<cv::linemod::Detector> detector = cv::linemod::getDefaultLINE();
        cv::Mat img(240, 400, CV_8UC3, cv::Scalar::all(0));
        cv::RNG rng(0);
        for (int i = 0; i < 40; ++i)  // a textured object: enough gradient features for a template
            cv::circle(img, cv::Point(rng.uniform(150, 250), rng.uniform(80, 160)), rng.uniform(5, 20),
                       cv::Scalar(rng.uniform(0, 256), rng.uniform(0, 256), rng.uniform(0, 256)), 2);
        cv::Mat mask = cv::Mat::zeros(img.size(), CV_8U);
        mask(cv::Rect(140, 70, 120, 100)).setTo(255);
        std::vector<cv::Mat> sources(1, img);
        ASSERT_GE(detector->addTemplate(sources, "rect", mask), 0);

        std::vector<cv::linemod::Match> matches;
        ASSERT_NO_THROW(detector->match(sources, 50.0f, matches));
        EXPECT_FALSE(matches.empty());
    }

}}
