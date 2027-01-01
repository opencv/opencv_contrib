// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "perf_precomp.hpp"

namespace opencv_test { namespace {

#ifdef HAVE_OPENCV_DNN

using namespace cv::aruco;
using namespace cv::aruco_nn;

static String perfModel(const char* name)
{
    String p = findDataFile(String("dnn/onnx/models/") + name, false);
    if (p.empty())
        throw SkipTestException(String(name) + " is not found in testdata");
    return p;
}

static void pastePerfMarker(Mat& canvas, const Dictionary& dict, int id,
                            Point topLeft, int side)
{
    Mat marker;
    generateImageMarker(dict, id, side, marker, 1);
    Mat roi = canvas(Rect(topLeft.x, topLeft.y, side, side));
    cvtColor(marker, roi, COLOR_GRAY2BGR);
}

static Mat makeCanvas(int width, int height, int side)
{
    Mat canvas(height, width, CV_8UC3, Scalar::all(255));
    const Dictionary dict = getPredefinedDictionary(DICT_4X4_50);
    const int step = std::max(side * 3, 320);
    for (int y = side; y + side < height; y += step)
        for (int x = side; x + side < width; x += step)
            pastePerfMarker(canvas, dict, (x + y) % 50, Point(x, y), side);
    return canvas;
}

typedef perf::TestBaseWithParam<bool> ArucoDetectorYN_SkipResolved;

static Ptr<ArucoDetectorYN> makePerfDetector(bool skipResolved, bool recoverSmall = false)
{
    ArucoNNParams params;
    params.skipResolvedProposals = skipResolved;
    params.recoverSmallMarkers = recoverSmall;
    return ArucoDetectorYN::create(perfModel("aruco_yunet_w32.onnx"),
                                   perfModel("aruco_corner_hm_int8.onnx"),
                                   perfModel("aruco_decoder_md64.onnx"),
                                   getPredefinedDictionary(DICT_4X4_50), params);
}

PERF_TEST_P(ArucoDetectorYN_SkipResolved, detect_1080p, testing::Bool())
{
    Ptr<ArucoDetectorYN> det = makePerfDetector(GetParam());
    Mat img = makeCanvas(1920, 1080, 80);
    std::vector<std::vector<Point2f>> corners;
    std::vector<int> ids;
    std::vector<std::vector<Point2f>> rejected;

    declare.in(img);
    TEST_CYCLE() det->detectMarkers(img, corners, ids, rejected);
    ASSERT_FALSE(ids.empty());
    SANITY_CHECK_NOTHING();
}

PERF_TEST_P(ArucoDetectorYN_SkipResolved, detect_4k, testing::Bool())
{
    Ptr<ArucoDetectorYN> det = makePerfDetector(GetParam());
    Mat img = makeCanvas(3840, 2160, 96);
    std::vector<std::vector<Point2f>> corners;
    std::vector<int> ids;
    std::vector<std::vector<Point2f>> rejected;

    declare.in(img);
    TEST_CYCLE() det->detectMarkers(img, corners, ids, rejected);
    ASSERT_FALSE(ids.empty());
    SANITY_CHECK_NOTHING();
}

typedef perf::TestBaseWithParam<bool> ArucoDetectorYN_RecoverSmall;

PERF_TEST_P(ArucoDetectorYN_RecoverSmall, detect_mixed_sizes_4k, testing::Bool())
{
    Ptr<ArucoDetectorYN> det = makePerfDetector(false, GetParam());
    const Dictionary dict = getPredefinedDictionary(DICT_4X4_50);
    Mat img(2160, 3840, CV_8UC3, Scalar::all(255));
    pastePerfMarker(img, dict, 7, Point(200, 200), 180);
    for (int i = 0; i < 12; ++i)
        pastePerfMarker(img, dict, 10 + i, Point(600 + 700 * (i % 4), 240 + 700 * (i / 4)), 24);

    std::vector<std::vector<Point2f>> corners;
    std::vector<int> ids;
    declare.in(img);
    TEST_CYCLE() det->detectMarkers(img, corners, ids);
    ASSERT_FALSE(ids.empty());
    SANITY_CHECK_NOTHING();
}

#endif  // HAVE_OPENCV_DNN

}}  // namespace
