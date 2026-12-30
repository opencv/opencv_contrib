// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "test_precomp.hpp"
#include "../src/stages.hpp"
#include "../src/decode_utils.hpp"

namespace opencv_test { namespace {

#ifdef HAVE_OPENCV_DNN

using namespace cv::aruco;
using namespace cv::aruco_nn;

namespace pipeline = cv::aruco_nn::detail;

TEST(ArucoDetectorYN, validate_model_outputs)
{
    Mat output(12, 4, CV_32F);
    EXPECT_NO_THROW(pipeline::checkOutput(output, 12, 4));
    EXPECT_THROW(pipeline::checkOutput(output, 13, 4), cv::Exception);
    EXPECT_THROW(pipeline::checkOutput(output, 4, 12), cv::Exception);
    EXPECT_THROW(pipeline::checkOutput(output.col(0), 12, 1), cv::Exception);
    EXPECT_THROW(pipeline::checkOutput(Mat(12, 4, CV_8U), 12, 4), cv::Exception);
}

TEST(ArucoDetectorYN, bit_images_preserve_warp)
{
    Mat warp(64, 64, CV_8U);
    RNG rng(4);
    rng.fill(warp, RNG::UNIFORM, 0, 256);
    const Mat original = warp.clone();
    Mat otsu, adaptive, repeated, other;
    ArucoNNParams params;
    pipeline::prepareBitImages(warp, params, otsu, adaptive);
    pipeline::prepareBitImages(warp, params, repeated, other);
    EXPECT_EQ(0, countNonZero(original != warp));
    EXPECT_EQ(0, countNonZero(otsu != repeated));
    EXPECT_EQ(0, countNonZero(adaptive != other));
}

TEST(ArucoDetectorYN, single_arm_border_gate)
{
    ArucoNNParams params;
    params.decodeDual = false;
    Mat warp(64, 64, CV_8U, Scalar(255));
    warp(Rect(16, 16, 32, 32)).setTo(0);
    Mat otsu, adaptive;
    pipeline::prepareBitImages(warp, params, otsu, adaptive);
    ASSERT_TRUE(adaptive.empty());
    EXPECT_FALSE(pipeline::passesBorder(otsu, adaptive, 4, 0.5f));
    EXPECT_TRUE(pipeline::passesBorder(otsu, adaptive, 4, 0.f));
    Mat dark(64, 64, CV_8U, Scalar(0));
    EXPECT_TRUE(pipeline::passesBorder(dark, adaptive, 4, 1.f));
    EXPECT_TRUE(pipeline::passesBorder(otsu, dark, 4, 1.f));
}

TEST(ArucoDetectorYN, small_marker_grid_requires_border_and_payload)
{
    Mat grid(48, 48, CV_8U, Scalar(0));
    grid(Rect(8, 8, 32, 8)).setTo(255);
    const uchar bits[] = {15, 0, 0, 0};
    EXPECT_TRUE(pipeline::verifyGrid4x4(grid, Mat(), bits));
    Mat broken = grid.clone();
    broken(Rect(8, 0, 24, 8)).setTo(255);
    EXPECT_FALSE(pipeline::verifyGrid4x4(broken, Mat(), bits));
    grid(Rect(8, 8, 32, 8)).setTo(0);
    EXPECT_FALSE(pipeline::verifyGrid4x4(grid, Mat(), bits));
}

TEST(ArucoDetectorYN, corner_roi_includes_last_pixel)
{
    pipeline::Box b;
    b.x1 = 579; b.x2 = 599;
    b.y1 = 379; b.y2 = 399;
    const Rect roi = pipeline::cornerRoi(b, Size(600, 400));
    EXPECT_EQ(Point(600, 400), roi.br());
    EXPECT_TRUE(roi.contains(Point(599, 399)));
}

static std::vector<Point2f> classicSquare(float x, float y, float halfSide)
{
    return {{x - halfSide, y - halfSide}, {x + halfSide, y - halfSide},
            {x + halfSide, y + halfSide}, {x - halfSide, y + halfSide}};
}

TEST(ArucoDetectorYN, skip_only_unambiguous_classic_proposals)
{
    pipeline::Box box;
    box.x1 = box.y1 = 100;
    box.x2 = box.y2 = 200;
    const pipeline::Quad match = {{{100, 100}, {200, 100}, {200, 200}, {100, 200}}};
    const pipeline::Quad half = {{{100, 100}, {150, 100}, {150, 200}, {100, 200}}};
    EXPECT_TRUE(pipeline::resolvesProposal(box, match, 1));
    EXPECT_FALSE(pipeline::resolvesProposal(box, match, 2));
    EXPECT_FALSE(pipeline::resolvesProposal(box, half, 1));
    const pipeline::Quad skew = {{{100, 100}, {210, 100}, {200, 195}, {100, 200}}};
    EXPECT_EQ(Rect2f(100, 100, 110, 100), pipeline::quadBounds(skew));
}

TEST(ArucoDetectorYN, classic_refine_proposal_bounds)
{
    cv::aruco_nn::detail::Box box;
    box.x1 = 100; box.x2 = 200;
    box.y1 = 10; box.y2 = 110;
    // Expansion by 25 pixels is clipped at the top. Image centers are
    // (85, 50), (190, 50), (150, 110) and (150, 115).
    const std::vector<std::vector<Point2f>> corners = {
        classicSquare(10, 50, 8), classicSquare(115, 50, 8),
        classicSquare(75, 110, 8), classicSquare(75, 115, 8)};
    const std::vector<size_t> selected = cv::aruco_nn::detail::selectClassicCandidates(
        box, Point2f(75, 0), corners, 0.35f);
    ASSERT_EQ(2u, selected.size());
    EXPECT_EQ(1u, selected[0]);
    EXPECT_EQ(2u, selected[1]);
}

TEST(ArucoDetectorYN, classic_refine_nearest_outside)
{
    cv::aruco_nn::detail::Box box;
    box.x1 = box.y1 = 100;
    box.x2 = box.y2 = 120;
    // Both image centers (121, 110) and (121, 105) are within 0.35 * 40.
    std::vector<std::vector<Point2f>> corners = {
        classicSquare(61, 50, 20), classicSquare(61, 45, 20)};
    for (size_t nearest = 0; nearest < 2; ++nearest) {
        const std::vector<size_t> selected = cv::aruco_nn::detail::selectClassicCandidates(
            box, Point2f(60, 60), corners, 0.35f);
        ASSERT_EQ(1u, selected.size());
        EXPECT_EQ(nearest, selected[0]);
        std::swap(corners[0], corners[1]);
    }
}

static String modelPath(const char* name)
{
    String p = findDataFile(String("dnn/onnx/models/") + name, false);
    if (p.empty())
        throw SkipTestException(String(name) + " is not found in testdata");
    return p;
}

static Ptr<ArucoDetectorYN> makeDetector(const std::vector<Dictionary>& dicts,
                                         const ArucoNNParams& params = ArucoNNParams())
{
    return ArucoDetectorYN::create(modelPath("aruco_yunet_w32.onnx"),
                                   modelPath("aruco_corner_hm_int8.onnx"),
                                   modelPath("aruco_decoder_md64.onnx"),
                                   dicts, params);
}

static void pasteMarker(Mat& canvas, const Dictionary& dict, int id,
                        Point topLeft, int side)
{
    Mat marker;
    generateImageMarker(dict, id, side, marker, 1);
    Mat roi = canvas(Rect(topLeft.x, topLeft.y, side, side));
    cvtColor(marker, roi, COLOR_GRAY2BGR);
}

static void expectCorner(const Point2f& got, Point2f want, float tol)
{
    EXPECT_LE(cv::norm(got - want), tol) << "got " << got << " want " << want;
}

TEST(ArucoDetectorYN, small_markers_are_opt_in)
{
    const Dictionary d4 = getPredefinedDictionary(DICT_4X4_50);
    const Dictionary d6 = getPredefinedDictionary(DICT_6X6_50);
    ArucoNNParams p;
    ASSERT_FALSE(p.recoverSmallMarkers);
    // Isolate the local pass. Cover the exact area boundary and an empty first pass.
    p.smallFullSize = p.fullImageSize = p.extraImageSize = 0;
    Ptr<ArucoDetectorYN> det = makeDetector({d4, d6}, p);
    Mat image(1024, 2048, CV_8UC3, Scalar::all(255));
    pasteMarker(image, d4, 7, Point(91, 203), 24);
    pasteMarker(image, d6, 13, Point(1917, 853), 32);
    std::vector<std::vector<Point2f>> corners, rejected;
    std::vector<int> ids, dicts;
    std::vector<float> confidence;
    det->detectMarkers(image, corners, ids);
    EXPECT_TRUE(ids.empty());
    p.recoverSmallMarkers = true;
    p.smallMaxArea = int(image.total());
    det->setParams(p);
    det->detectMarkers(image, corners, ids);
    EXPECT_TRUE(ids.empty());
    --p.smallMaxArea;
    det->setParams(p);
    det->detectMarkersMultiDict(image, corners, ids, rejected, dicts);
    ASSERT_EQ(2u, ids.size());
    ASSERT_EQ(ids.size(), dicts.size());
    ASSERT_EQ(ids.size(), corners.size());
    for (size_t i = 0; i < ids.size(); ++i) {
        const bool first = ids[i] == 7;
        EXPECT_EQ(first ? 0 : 1, dicts[i]);
        EXPECT_EQ(first ? 7 : 13, ids[i]);
        expectCorner(corners[i][0], first ? Point2f(91, 203) : Point2f(1917, 853), 2.f);
    }
    EXPECT_NE(ids[0], ids[1]);
    Mat gray;
    cvtColor(image, gray, COLOR_BGR2GRAY);
    det->detectMarkersWithConfidence(gray, corners, ids, confidence, rejected);
    ASSERT_EQ(1u, ids.size());
    EXPECT_EQ(7, ids[0]);
    ASSERT_EQ(1u, confidence.size());
    EXPECT_GE(confidence[0], 0.f);
    EXPECT_LE(confidence[0], 1.f);
    gray.setTo(Scalar::all(255));
    det->detectMarkers(gray, corners, ids, rejected);
    EXPECT_TRUE(ids.empty());
    EXPECT_TRUE(rejected.empty());
}

TEST(ArucoDetectorYN, small_marker_rotation_and_dictionary_ambiguity)
{
    ArucoNNParams p;
    p.smallFullSize = p.fullImageSize = p.extraImageSize = p.smallMaxArea = 0;
    p.recoverSmallMarkers = true;
    p.classicRefine = false;
    const Dictionary dict = getPredefinedDictionary(DICT_4X4_50);
    // DICT_4X4_100 starts with the same 50 codewords.
    Ptr<ArucoDetectorYN> det = makeDetector({dict, getPredefinedDictionary(DICT_4X4_100)}, p);
    Mat image(240, 320, CV_8UC3, Scalar::all(255));
    pasteMarker(image, dict, 7, Point(123, 111), 36);
    Mat marker = image(Rect(123, 111, 36, 36));
    const Point2f expected[] = {{123, 111}, {158, 111}, {158, 146}, {123, 146}};
    std::vector<std::vector<Point2f>> corners, rejected;
    std::vector<int> ids, dicts;
    for (int r = 0; r < 4; ++r) {
        det->detectMarkers(image, corners, ids);
        ASSERT_EQ(1u, ids.size());
        EXPECT_EQ(7, ids[0]);
        for (int k = 0; k < 4; ++k)
            expectCorner(corners[0][k], expected[(r + k) % 4], 3.f);
        rotate(marker, marker, ROTATE_90_CLOCKWISE);
    }
    det->detectMarkersMultiDict(image, corners, ids, rejected, dicts);
    EXPECT_TRUE(ids.empty());
    EXPECT_TRUE(dicts.empty());
    EXPECT_FALSE(rejected.empty());
}

TEST(ArucoDetectorYN, supplemental_detections_preserve_primary_order)
{
    const Dictionary dict = getPredefinedDictionary(DICT_4X4_50);
    Mat image(1024, 2048, CV_8UC3, Scalar::all(255));
    pasteMarker(image, dict, 7, Point(800, 300), 180);
    pasteMarker(image, dict, 4, Point(34, 50), 24);
    Ptr<ArucoDetectorYN> det = makeDetector({dict});
    std::vector<std::vector<Point2f>> corners, before;
    std::vector<int> ids, saved;
    det->detectMarkers(image, before, saved);
    ASSERT_FALSE(saved.empty());
    ArucoNNParams p = det->getParams();
    p.recoverSmallMarkers = true;
    det->setParams(p);
    det->detectMarkers(image, corners, ids);
    ASSERT_GE(ids.size(), saved.size());
    ASSERT_EQ(2u, ids.size());
    for (size_t i = 0; i < saved.size(); ++i) {
        EXPECT_EQ(saved[i], ids[i]);
        EXPECT_EQ(before[i], corners[i]);
    }
    EXPECT_EQ(1, std::count(ids.begin(), ids.end(), 7));
    EXPECT_EQ(1, std::count(ids.begin(), ids.end(), 4));
}

TEST(ArucoDetectorYN, decode_crop_only_controls_single_arm)
{
    Mat warp(64, 64, CV_8U, Scalar(255)), otsu, adaptive;
    ArucoNNParams params;
    for (int crop : {32, 64}) {
        params.decodeCrop = crop;
        params.decodeDual = true;
        pipeline::prepareBitImages(warp, params, otsu, adaptive);
        EXPECT_EQ(Size(64, 64), otsu.size());
        EXPECT_EQ(Size(32, 32), adaptive.size());
        params.decodeDual = false;
        pipeline::prepareBitImages(warp, params, otsu, adaptive);
        EXPECT_EQ(Size(crop, crop), otsu.size());
        EXPECT_TRUE(adaptive.empty());
    }
}

TEST(ArucoDetectorYN, classic_near_hit_uses_source_proposal)
{
    std::vector<pipeline::Box> boxes(2);
    boxes[0].x1 = 105; boxes[0].x2 = 125;
    boxes[1].x1 = 100; boxes[1].x2 = 120;
    boxes[0].y1 = boxes[1].y1 = 100;
    boxes[0].y2 = boxes[1].y2 = 120;
    boxes[0].score = 0.9f;
    boxes[1].score = 0.7f;
    std::vector<uchar> decoded(2, 0);
    std::vector<pipeline::NeuralHit> hits;
    pipeline::NeuralHit h;
    h.src = 1;
    const auto square = classicSquare(121, 110, 20);
    std::copy(square.begin(), square.end(), h.quad.begin());
    pipeline::recordHit(h, 1, boxes, decoded, hits);
    ASSERT_EQ(1u, hits.size());
    EXPECT_FLOAT_EQ(0.7f, hits[0].confidence);
    const auto rejected = pipeline::rejectedBoxes(boxes, decoded, Size(300, 300));
    ASSERT_EQ(1u, rejected.size());
    EXPECT_EQ(Point2f(105, 100), rejected[0][0]);
}

TEST(ArucoDetectorYN, rejected_before_deduplication)
{
    std::vector<pipeline::Box> boxes(3);
    for (auto& b : boxes) {
        b.x1 = b.y1 = 20;
        b.x2 = b.y2 = 80;
    }
    boxes[2].x1 = 0;
    std::vector<uchar> decoded(3, 0);
    std::vector<pipeline::NeuralHit> hits;
    pipeline::NeuralHit h;
    h.confidence = 0.875f;
    for (size_t i = 0; i < boxes.size(); ++i)
        pipeline::recordHit(h, i, boxes, decoded, hits);
    EXPECT_FLOAT_EQ(0.875f, hits[0].confidence);
    const auto rejected = pipeline::rejectedBoxes(boxes, decoded, Size(100, 100));
    ASSERT_EQ(1u, rejected.size());
    EXPECT_EQ(Point2f(0, 20), rejected[0][0]);
}

TEST(ArucoDetectorYN, independent_proposal_thresholds)
{
    const Dictionary dict = getPredefinedDictionary(DICT_4X4_50);
    Ptr<ArucoDetectorYN> det = makeDetector({dict});
    Mat canvas(400, 600, CV_8UC3, Scalar::all(255));
    pasteMarker(canvas, dict, 7, Point(100, 100), 144);
    std::vector<std::vector<Point2f>> corners, rejected;
    std::vector<int> ids;
    det->detectMarkers(canvas, corners, ids);
    ASSERT_EQ(1u, ids.size());
    ArucoNNParams params;
    params.scoreThreshold = 1.f;
    params.tileScoreThreshold = 0.f;
    det->setParams(params);
    det->detectMarkers(canvas, corners, ids, rejected);
    EXPECT_TRUE(ids.empty());
    EXPECT_TRUE(rejected.empty());
    params.smallFullSize = params.extraImageSize = 0;
    params.tileImageSize = 320;
    params.scoreThreshold = 0.f;
    params.tileScoreThreshold = 1.f;
    det->setParams(params);
    det->detectMarkers(canvas, corners, ids, rejected);
    EXPECT_TRUE(ids.empty());
    EXPECT_TRUE(rejected.empty());
}

TEST(ArucoDetectorYN, detect_two_markers_same_id)
{
    Ptr<ArucoDetectorYN> det = makeDetector({getPredefinedDictionary(DICT_4X4_50)});

    Mat canvas(600, 900, CV_8UC3, Scalar::all(255));
    const Dictionary dict = getPredefinedDictionary(DICT_4X4_50);
    pasteMarker(canvas, dict, 7, Point(80, 80), 140);
    pasteMarker(canvas, dict, 7, Point(620, 330), 140);

    std::vector<std::vector<Point2f>> corners;
    std::vector<int> ids;
    det->detectMarkers(canvas, corners, ids);

    ASSERT_EQ(2u, ids.size());
    EXPECT_EQ(7, ids[0]);
    EXPECT_EQ(7, ids[1]);

    int iA = -1, iB = -1;
    for (size_t i = 0; i < corners.size(); ++i) {
        if (cv::norm(corners[i][0] - Point2f(80, 80)) < 5.f) iA = (int)i;
        if (cv::norm(corners[i][0] - Point2f(620, 330)) < 5.f) iB = (int)i;
    }
    ASSERT_GE(iA, 0) << "first marker not found at (80,80)";
    ASSERT_GE(iB, 0) << "second marker not found at (620,330)";
    expectCorner(corners[iA][0], Point2f(80, 80), 4.f);
    expectCorner(corners[iA][1], Point2f(219, 80), 4.f);
    expectCorner(corners[iA][2], Point2f(219, 219), 4.f);
    expectCorner(corners[iA][3], Point2f(80, 219), 4.f);
    expectCorner(corners[iB][0], Point2f(620, 330), 4.f);
}

TEST(ArucoDetectorYN, gray_input_matches_color)
{
    Ptr<ArucoDetectorYN> det = makeDetector({getPredefinedDictionary(DICT_4X4_50)});

    Mat canvas(600, 900, CV_8UC3, Scalar::all(255));
    const Dictionary dict = getPredefinedDictionary(DICT_4X4_50);
    pasteMarker(canvas, dict, 7, Point(80, 80), 140);
    pasteMarker(canvas, dict, 7, Point(620, 330), 140);
    Mat gray;
    cvtColor(canvas, gray, COLOR_BGR2GRAY);

    std::vector<std::vector<Point2f>> cornersColor, cornersGray;
    std::vector<int> idsColor, idsGray;
    det->detectMarkers(canvas, cornersColor, idsColor);
    det->detectMarkers(gray, cornersGray, idsGray);

    EXPECT_EQ(idsColor, idsGray);
    Mat bgra;
    cvtColor(canvas, bgra, COLOR_BGR2BGRA);
    std::vector<Mat> bgraCorners;
    std::vector<int> bgraIds;
    det->detectMarkers(bgra, bgraCorners, bgraIds);
    EXPECT_EQ(idsColor, bgraIds);
    ASSERT_EQ(cornersColor.size(), bgraCorners.size());
    for (size_t i = 0; i < bgraCorners.size(); ++i) {
        EXPECT_EQ(Size(4, 1), bgraCorners[i].size());
        EXPECT_EQ(CV_32FC2, bgraCorners[i].type());
        EXPECT_EQ(0, cv::norm(Mat(cornersColor[i]).reshape(2, 1), bgraCorners[i], NORM_INF));
    }
    ASSERT_EQ(cornersColor.size(), cornersGray.size());
    for (size_t i = 0; i < cornersColor.size(); ++i)
        for (int k = 0; k < 4; ++k)
            expectCorner(cornersGray[i][k], cornersColor[i][k], 1e-3f);
}

TEST(ArucoDetectorYN, empty_and_degenerate_inputs)
{
    Ptr<ArucoDetectorYN> det = makeDetector({getPredefinedDictionary(DICT_4X4_50)});

    std::vector<std::vector<Point2f>> corners;
    std::vector<int> ids;
    det->detectMarkers(Mat(), corners, ids);
    EXPECT_TRUE(ids.empty());

    Mat blank(480, 640, CV_8UC3, Scalar::all(127));
    det->detectMarkers(blank, corners, ids);
    EXPECT_TRUE(ids.empty());

    Mat bad(100, 100, CV_16UC3, Scalar::all(0));
    EXPECT_THROW(det->detectMarkers(bad, corners, ids), cv::Exception);
}

TEST(ArucoDetectorYN, multi_dictionary_indices)
{
    Ptr<ArucoDetectorYN> det = makeDetector(
        {getPredefinedDictionary(DICT_4X4_50), getPredefinedDictionary(DICT_5X5_50)});

    Mat canvas(600, 900, CV_8UC3, Scalar::all(255));
    pasteMarker(canvas, getPredefinedDictionary(DICT_4X4_50), 7, Point(80, 80), 140);
    pasteMarker(canvas, getPredefinedDictionary(DICT_5X5_50), 3, Point(620, 330), 140);

    std::vector<std::vector<Point2f>> corners;
    std::vector<int> ids, dictIndices;
    det->detectMarkersMultiDict(canvas, corners, ids, noArray(), dictIndices);

    ASSERT_EQ(2u, ids.size());
    ASSERT_EQ(ids.size(), dictIndices.size());
    std::map<int, int> dictOf;
    for (size_t i = 0; i < ids.size(); ++i) dictOf[ids[i]] = dictIndices[i];
    EXPECT_EQ(0, dictOf[7]);
    EXPECT_EQ(1, dictOf[3]);
}

TEST(ArucoDetectorYN, neural_first_dictionary_isolation)
{
    const Dictionary small = getPredefinedDictionary(DICT_4X4_50);
    const Dictionary large = getPredefinedDictionary(DICT_4X4_100);
    ArucoNNParams params;
    params.classicRefine = false;
    Ptr<ArucoDetectorYN> det = makeDetector({small, large}, params);
    Mat canvas(400, 600, CV_8UC3, Scalar::all(255));
    pasteMarker(canvas, large, 73, Point(100, 100), 140);
    std::vector<std::vector<Point2f>> corners;
    std::vector<int> ids, indices;
    det->detectMarkersMultiDict(canvas, corners, ids, noArray(), indices);
    ASSERT_EQ(1u, ids.size());
    EXPECT_EQ(73, ids[0]);
    ASSERT_EQ(1u, indices.size());
    EXPECT_EQ(1, indices[0]);
    det->detectMarkers(canvas, corners, ids);
    EXPECT_TRUE(ids.empty());
    EXPECT_TRUE(corners.empty());
}

TEST(ArucoDetectorYN, classic_refine_corners)
{
    ArucoNNParams params;
    params.classicRefine = true;
    Ptr<ArucoDetectorYN> det = makeDetector({getPredefinedDictionary(DICT_4X4_50)}, params);

    Mat canvas(400, 600, CV_8UC3, Scalar::all(255));
    pasteMarker(canvas, getPredefinedDictionary(DICT_4X4_50), 7, Point(100, 100), 140);
    std::vector<std::vector<Point2f>> corners;
    std::vector<int> ids;
    det->detectMarkers(canvas, corners, ids);
    ASSERT_EQ(1u, ids.size());
    expectCorner(corners[0][0], Point2f(100, 100), 1.5f);
    expectCorner(corners[0][2], Point2f(239, 239), 1.5f);

    ASSERT_FALSE(det->getParams().skipResolvedProposals);
    params.skipResolvedProposals = true;
    det->setParams(params);
    std::vector<std::vector<Point2f>> fastCorners;
    std::vector<int> fastIds;
    det->detectMarkers(canvas, fastCorners, fastIds);
    EXPECT_EQ(ids, fastIds);
    EXPECT_EQ(corners, fastCorners);
}

TEST(ArucoDetectorYN, neural_only_detects)
{
    ArucoNNParams params;
    params.classicRefine = false;
    Ptr<ArucoDetectorYN> det = makeDetector({getPredefinedDictionary(DICT_4X4_50)}, params);

    Mat canvas(400, 600, CV_8UC3, Scalar::all(255));
    pasteMarker(canvas, getPredefinedDictionary(DICT_4X4_50), 7, Point(100, 100), 140);
    std::vector<std::vector<Point2f>> corners;
    std::vector<int> ids;
    det->detectMarkers(canvas, corners, ids);
    ASSERT_EQ(1u, ids.size());
    EXPECT_EQ(7, ids[0]);
    expectCorner(corners[0][0], Point2f(100, 100), 10.f);
}

TEST(ArucoDetectorYN, neural_rotation_and_corner_order)
{
    ArucoNNParams params;
    params.classicRefine = false;
    const Dictionary dict = getPredefinedDictionary(DICT_4X4_50);
    Ptr<ArucoDetectorYN> det = makeDetector({dict}, params);
    Mat canvas(400, 600, CV_8UC3, Scalar::all(255));
    pasteMarker(canvas, dict, 7, Point(100, 100), 140);
    Mat marker = canvas(Rect(100, 100, 140, 140));
    const Point2f expected[] = {{100, 100}, {239, 100}, {239, 239}, {100, 239}};
    for (int r = 0; r < 4; ++r) {
        std::vector<std::vector<Point2f>> corners;
        std::vector<int> ids;
        det->detectMarkers(canvas, corners, ids);
        ASSERT_EQ(1u, ids.size());
        EXPECT_EQ(7, ids[0]);
        for (int k = 0; k < 4; ++k)
            expectCorner(corners[0][k], expected[(r + k) % 4], 10.f);
        rotate(marker, marker, ROTATE_90_CLOCKWISE);
    }
}

TEST(ArucoDetectorYN, set_dictionaries_and_params)
{
    const Dictionary dict4 = getPredefinedDictionary(DICT_4X4_50);
    Ptr<ArucoDetectorYN> det = makeDetector({dict4});

    Mat canvas(400, 600, CV_8UC3, Scalar::all(255));
    pasteMarker(canvas, dict4, 7, Point(100, 100), 140);
    std::vector<std::vector<Point2f>> corners;
    std::vector<int> ids;
    det->detectMarkers(canvas, corners, ids);
    ASSERT_EQ(1u, ids.size());

    det->setDictionaries({getPredefinedDictionary(DICT_5X5_50)});
    ASSERT_EQ(1u, det->getDictionaries().size());
    EXPECT_EQ(5, det->getDictionaries()[0].markerSize);
    corners.clear(); ids.clear();
    det->detectMarkers(canvas, corners, ids);
    EXPECT_TRUE(ids.empty());

    det->setDictionaries({dict4});
    corners.clear(); ids.clear();
    det->detectMarkers(canvas, corners, ids);
    ASSERT_EQ(1u, ids.size());

    ArucoNNParams params = det->getParams();
    EXPECT_EQ(1280, params.fullImageSize);
    EXPECT_EQ(960, params.smallFullSize);
    EXPECT_EQ(400, params.extraImageSize);
    EXPECT_EQ(0, params.tileImageSize);
    params.decodeDual = false;
    det->setParams(params);
    EXPECT_FALSE(det->getParams().decodeDual);
    corners.clear(); ids.clear();
    det->detectMarkers(canvas, corners, ids);
    ASSERT_EQ(1u, ids.size());

    DetectorParameters dp = det->getDetectorParameters();
    dp.cornerRefinementMethod = CORNER_REFINE_SUBPIX;
    det->setDetectorParameters(dp);
    EXPECT_EQ(int(CORNER_REFINE_SUBPIX),
              int(det->getDetectorParameters().cornerRefinementMethod));

    EXPECT_THROW(det->setDictionaries(std::vector<Dictionary>()), cv::Exception);
}

TEST(ArucoDetectorYN, detect_with_confidence)
{
    Ptr<ArucoDetectorYN> det = makeDetector({getPredefinedDictionary(DICT_4X4_50)});
    Mat canvas(400, 600, CV_8UC3, Scalar::all(255));
    pasteMarker(canvas, getPredefinedDictionary(DICT_4X4_50), 7, Point(100, 100), 140);
    std::vector<std::vector<Point2f>> corners;
    std::vector<int> ids;
    std::vector<float> confidence;
    det->detectMarkersWithConfidence(canvas, corners, ids, confidence);
    ASSERT_EQ(1u, ids.size());
    ASSERT_EQ(ids.size(), confidence.size());
    EXPECT_GE(confidence[0], 0.f);
    EXPECT_LE(confidence[0], 1.f);
}

#endif  // HAVE_OPENCV_DNN

}}  // namespace
