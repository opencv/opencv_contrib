// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
#include "test_precomp.hpp"

namespace opencv_test { namespace {

const Size img_size(320, 240);
const int FLD_TEST_SEED = 0x134679;
const int EPOCHS = 5;

class FLDBase : public testing::Test
{
    public:
        FLDBase() { }

    protected:
        Mat test_image;
        vector<Vec4f> lines;
        RNG rng;
        int passedtests;

        void GenerateWhiteNoise(Mat& image);
        void GenerateConstColor(Mat& image);
        void GenerateLines(Mat& image, const unsigned int numLines);
        void GenerateEdgeLines(Mat& image, const unsigned int numLines);
        void GenerateBrokenLines(Mat& image, const unsigned int numLines);
        void GenerateRotatedRect(Mat& image);
        virtual void SetUp();
};

class ximgproc_FLD: public FLDBase
{
    public:
        ximgproc_FLD() { }
    protected:

};

class ximgproc_ED: public FLDBase
{
    public:
        ximgproc_ED()
        {
            detector = createEdgeDrawing();
        }
        string filename = cvtest::TS::ptr()->get_data_path() + "cv/imgproc/beads.jpg";
    protected:
        Ptr<EdgeDrawing> detector;

};

void FLDBase::GenerateWhiteNoise(Mat& image)
{
    image = Mat(img_size, CV_8UC1);
    rng.fill(image, RNG::UNIFORM, 0, 256);
}

void FLDBase::GenerateConstColor(Mat& image)
{
    image = Mat(img_size, CV_8UC1, Scalar::all(rng.uniform(0, 256)));
}


void FLDBase::GenerateLines(Mat& image, const unsigned int numLines)
{
    image = Mat(img_size, CV_8UC1, Scalar::all(rng.uniform(0, 128)));

    for(unsigned int i = 0; i < numLines; ++i)
    {
        int y = rng.uniform(10, img_size.width - 10);
        Point p1(y, 10);
        Point p2(y, img_size.height - 10);
        line(image, p1, p2, Scalar(255), 2);
    }
}

void FLDBase::GenerateEdgeLines(Mat& image, const unsigned int numLines)
{
    image = Mat(img_size, CV_8UC1, Scalar::all(0));

    for(unsigned int i = 0; i < numLines; ++i)
    {
        int y = rng.uniform(10, img_size.width - 10);
        Point p1(y, 10);
        Point p2(y, img_size.height - 10);
        line(image, p1, p2, Scalar(255), 1);
    }
}

void FLDBase::GenerateBrokenLines(Mat& image, const unsigned int numLines)
{
    image = Mat(img_size, CV_8UC1, Scalar::all(rng.uniform(0, 128)));

    for(unsigned int i = 0; i < numLines; ++i)
    {
        int y = rng.uniform(10, img_size.width - 10);
        Point p1(y, 10);
        Point p2(y, img_size.height/2);
        line(image, p1, p2, Scalar(255), 2);
        p1 = Point2i(y, img_size.height/2 + 3);
        p2 = Point2i(y, img_size.height - 10);
        line(image, p1, p2, Scalar(255), 2);
    }
}

void FLDBase::GenerateRotatedRect(Mat& image)
{
    image = Mat::zeros(img_size, CV_8UC1);

    Point center(rng.uniform(img_size.width/4, img_size.width*3/4),
            rng.uniform(img_size.height/4, img_size.height*3/4));
    Size rect_size(rng.uniform(img_size.width/8, img_size.width/6),
            rng.uniform(img_size.height/8, img_size.height/6));
    float angle = rng.uniform(0.f, 360.f);

    Point2f vertices[4];

    RotatedRect rRect = RotatedRect(center, rect_size, angle);

    rRect.points(vertices);
    for (int i = 0; i < 4; i++)
    {
        line(image, vertices[i], vertices[(i + 1) % 4], Scalar(255), 3);
    }
}

void FLDBase::SetUp()
{
    lines.clear();
    test_image = Mat();
    rng = RNG(FLD_TEST_SEED);
    passedtests = 0;
}


TEST_F(ximgproc_FLD, whiteNoise)
{
    for (int i = 0; i < EPOCHS; ++i)
    {
        GenerateWhiteNoise(test_image);
        Ptr<FastLineDetector> detector = createFastLineDetector(20);
        detector->detect(test_image, lines);

        if(40u >= lines.size()) ++passedtests;
    }
    ASSERT_EQ(EPOCHS, passedtests);
}

TEST_F(ximgproc_FLD, constColor)
{
    for (int i = 0; i < EPOCHS; ++i)
    {
        GenerateConstColor(test_image);
        Ptr<FastLineDetector> detector = createFastLineDetector();
        detector->detect(test_image, lines);

        if(0u == lines.size()) ++passedtests;
    }
    ASSERT_EQ(EPOCHS, passedtests);
}

TEST_F(ximgproc_FLD, lines)
{
    for (int i = 0; i < EPOCHS; ++i)
    {
        const unsigned int numOfLines = 1;
        GenerateLines(test_image, numOfLines);
        Ptr<FastLineDetector> detector = createFastLineDetector();
        detector->detect(test_image, lines);
        if(numOfLines * 2 == lines.size()) ++passedtests;  // * 2 because of Gibbs effect
    }
    ASSERT_EQ(EPOCHS, passedtests);
}

TEST_F(ximgproc_FLD, edgeLines)
{
    for (int i = 0; i < EPOCHS; ++i)
    {
        const unsigned int numOfLines = 1;
        GenerateEdgeLines(test_image, numOfLines);
        Ptr<FastLineDetector> detector = createFastLineDetector(10, 1.414213562f, 50, 50, 0);
        detector->detect(test_image, lines);
        if(numOfLines == lines.size()) ++passedtests;
    }
    ASSERT_EQ(EPOCHS, passedtests);
}

TEST_F(ximgproc_FLD, mergeLines)
{
    for (int i = 0; i < EPOCHS; ++i)
    {
        const unsigned int numOfLines = 1;
        GenerateBrokenLines(test_image, numOfLines);
        Ptr<FastLineDetector> detector = createFastLineDetector(10, 1.414213562f, true);
        detector->detect(test_image, lines);
        if(numOfLines * 2 == lines.size()) ++passedtests;  // * 2 because of Gibbs effect
    }
    ASSERT_EQ(EPOCHS, passedtests);
}

TEST_F(ximgproc_FLD, rotatedRect)
{
    for (int i = 0; i < EPOCHS; ++i)
    {
        GenerateRotatedRect(test_image);
        Ptr<FastLineDetector> detector = createFastLineDetector();
        detector->detect(test_image, lines);

        if(2u <= lines.size())  ++passedtests;
    }
    ASSERT_EQ(EPOCHS, passedtests);
}

//************** EDGE DRAWING *******************

TEST_F(ximgproc_ED, whiteNoise)
{
    for (int i = 0; i < EPOCHS; ++i)
    {
        GenerateWhiteNoise(test_image);
        detector->detectEdges(test_image);
        detector->detectLines(lines);
        if(2u >= lines.size()) ++passedtests;
    }
    ASSERT_EQ(EPOCHS, passedtests);
}

TEST_F(ximgproc_ED, constColor)
{
    for (int i = 0; i < EPOCHS; ++i)
    {
        GenerateConstColor(test_image);
        detector->detectEdges(test_image);
        if(0u == detector->getSegments().size()) ++passedtests;
    }
    ASSERT_EQ(EPOCHS, passedtests);
}

TEST_F(ximgproc_ED, lines)
{
    for (int i = 0; i < EPOCHS; ++i)
    {
        const unsigned int numOfLines = 1;
        GenerateLines(test_image, numOfLines);
        detector->detectEdges(test_image);
        detector->detectLines(lines);
        if(numOfLines * 2 == lines.size()) ++passedtests;  // * 2 because of Gibbs effect
    }
    ASSERT_EQ(EPOCHS, passedtests);
}

TEST_F(ximgproc_ED, mergeLines)
{
    for (int i = 0; i < EPOCHS; ++i)
    {
        const unsigned int numOfLines = 1;
        GenerateBrokenLines(test_image, numOfLines);
        detector->detectEdges(test_image);
        detector->detectLines(lines);
        if(numOfLines * 2 == lines.size()) ++passedtests;  // * 2 because of Gibbs effect
    }
    ASSERT_EQ(EPOCHS, passedtests);
}

TEST_F(ximgproc_ED, rotatedRect)
{
    for (int i = 0; i < EPOCHS; ++i)
    {
        GenerateRotatedRect(test_image);
        detector->detectEdges(test_image);
        detector->detectLines(lines);

        if(6u <= lines.size())  ++passedtests;
    }
    ASSERT_EQ(EPOCHS, passedtests);
}

// https://github.com/opencv/opencv_contrib/issues/4295
TEST_F(ximgproc_ED, reuseAfterSmallerImage)
{
    Mat image = imread(filename, IMREAD_GRAYSCALE);
    ASSERT_FALSE(image.empty());
    Mat smallImage = image(Rect(image.cols / 2, image.rows / 2, 64, 48)).clone();
    vector<Vec4f> expectedLines;
    vector<Vec6d> expectedEllipses, ellipses;

    Ptr<EdgeDrawing> newDetector = createEdgeDrawing();
    newDetector->detectEdges(image);
    newDetector->detectLines(expectedLines);
    newDetector->detectEllipses(expectedEllipses);

    detector->detectEdges(smallImage);
    detector->detectLines(lines);
    detector->detectEdges(image);
    detector->detectLines(lines);
    EXPECT_EQ(expectedLines, lines);

    detector->detectEdges(smallImage);
    detector->detectLines(lines);
    detector->detectEdges(image);
    detector->detectEllipses(ellipses);
    EXPECT_EQ(expectedEllipses, ellipses);
}

TEST_F(ximgproc_ED, reuseDifferentSizesAndTinyImages)
{
    auto makeSynthetic = [](int w, int h) {
        Mat img(h, w, CV_8UC1, Scalar(20));
        if (w >= 20 && h >= 20)
        {
            cv::line(img, Point(4, 4), Point(w - 5, h - 5), Scalar(230), 2);
            cv::line(img, Point(4, h - 5), Point(w - 5, 4), Scalar(210), 2);
            cv::rectangle(img, Rect(w / 6, h / 6, w / 2, h / 2), Scalar(240), 2);
            cv::ellipse(img, Point(w / 2, h / 2), Size(std::max(4, w / 3), std::max(2, h / 6)), 15, 0, 360, Scalar(200), 2);
        }
        return img;
    };

    const Size sizes[] = { Size(256, 256), Size(64, 48), Size(50, 20), Size(10, 100), Size(256, 256) };
    for (const Size& sz : sizes)
    {
        SCOPED_TRACE(sz);
        Mat img = makeSynthetic(sz.width, sz.height);
        vector<Vec4f> expectedLines, reusedLines;
        vector<Vec6d> expectedEllipses, reusedEllipses;

        Ptr<EdgeDrawing> fresh = createEdgeDrawing();
        fresh->detectEdges(img);
        fresh->detectLines(expectedLines);
        fresh->detectEllipses(expectedEllipses);

        detector->detectEdges(img);
        detector->detectLines(reusedLines);
        detector->detectEllipses(reusedEllipses);
        EXPECT_EQ(expectedLines, reusedLines);
        EXPECT_EQ(expectedEllipses, reusedEllipses);
    }

    // Tiny images (width + height < 8) must never trigger NFALUT(0) heap OOB on fresh or reused detectors.
    for (const Size& tiny : { Size(1, 1), Size(3, 3), Size(4, 3), Size(5, 5) })
    {
        Mat img(tiny, CV_8UC1, Scalar(128));
        vector<Vec4f> outLines;
        vector<Vec6d> outEllipses;

        Ptr<EdgeDrawing> fresh = createEdgeDrawing();
        fresh->detectEdges(img);
        fresh->detectLines(outLines);
        fresh->detectEllipses(outEllipses);

        detector->detectEdges(img);
        detector->detectLines(outLines);
        detector->detectEllipses(outEllipses);
    }
}

TEST_F(ximgproc_ED, detectLinesAndEllipses)
{
    Mat gray_image;
    vector<Vec6d> ellipses;

    test_image = imread(filename);
    EXPECT_FALSE(test_image.empty()) << "Invalid test image: " << filename;

    cvtColor(test_image, test_image, COLOR_BGR2BGRA);
    cvtColor(test_image, gray_image, COLOR_BGR2GRAY);

    detector->detectEdges(gray_image);
    detector->detectEllipses(ellipses);
    detector->detectLines(lines);

    size_t segments_size = 6458;
    size_t lines_size = 6264;
    size_t ellipses_size = 2449;
    EXPECT_EQ(detector->getSegments().size(), segments_size);
    EXPECT_GE(lines.size(), lines_size);
    EXPECT_LE(lines.size(), lines_size + 2);
    EXPECT_EQ(ellipses.size(), ellipses_size);

    detector->params.PFmode = true;

    detector->detectEdges(gray_image);
    detector->detectEllipses(ellipses);
    detector->detectLines(lines);

    segments_size = 2717;
    lines_size = 6197;
    ellipses_size = 2446;
    EXPECT_EQ(detector->getSegments().size(), segments_size);
    EXPECT_GE(lines.size(), lines_size);
    EXPECT_LE(lines.size(), lines_size + 2);
    EXPECT_EQ(ellipses.size(), ellipses_size);

    detector->params.MinLineLength = 10;

    detector->detectEdges(test_image);
    detector->detectEllipses(ellipses);
    detector->detectLines(lines);
    detector->detectEllipses(ellipses);
    segments_size = 6230;
    lines_size = 11133;
    ellipses_size = 2431;
    EXPECT_EQ(detector->getSegments().size(), segments_size);
    EXPECT_GE(lines.size(), lines_size);
    EXPECT_LE(lines.size(), lines_size + 2);
    EXPECT_GE(ellipses.size(), ellipses_size);
    EXPECT_LE(ellipses.size(), ellipses_size + 2);
}

// With Sigma < 1.0, detectEdges() used to let smoothImage share the caller's buffer
// (edge_drawing.cpp:411), so every later GaussianBlur() into smoothImage blurred the
// caller's image in place: in detectEllipses() (:2718), in the PFmode branch of
// detectEdges() (:430), and in the next detectEdges() with Sigma >= 1.0 (:413/:415),
// which wrote into the previous input. Each phase below uses its own detector.
TEST_F(ximgproc_ED, inputNotModifiedWithSigmaBelowOne)
{
    Mat circ(200, 200, CV_8UC1, Scalar(255));
    circle(circ, Point(100, 100), 60, Scalar(0), 2, LINE_8);
    Mat rect(200, 200, CV_8UC1, Scalar(255));
    rectangle(rect, Point(50, 50), Point(150, 150), Scalar(0), 2, LINE_8);
    vector<Vec6d> ellipses;
    Mat img, other;
    Ptr<EdgeDrawing> ed;

    // 1. detectEllipses()
    img = circ.clone();
    ed = createEdgeDrawing();
    ed->params.Sigma = 0.0;
    ed->detectEdges(img);
    ed->detectEllipses(ellipses);
    EXPECT_EQ(0, countNonZero(img != circ))
        << "detectEllipses() modified the caller's input image in place";

    // 2. detectEdges() with PFmode, without detectEllipses()
    img = circ.clone();
    ed = createEdgeDrawing();
    ed->params.Sigma = 0.0;
    ed->params.PFmode = true;
    ed->detectEdges(img);
    EXPECT_EQ(0, countNonZero(img != circ))
        << "detectEdges() with PFmode modified the caller's input image in place";

    // 3. the next detectEdges() with Sigma >= 1.0 on an image of the same size
    img = circ.clone();
    other = rect.clone();
    ed = createEdgeDrawing();
    ed->params.Sigma = 0.0;
    ed->detectEdges(img);
    ed->params.Sigma = 1.0;   // the default value
    ed->detectEdges(other);
    EXPECT_EQ(0, countNonZero(img != circ))
        << "a later detectEdges() call overwrote an earlier input image";
    EXPECT_EQ(0, countNonZero(other != rect))
        << "detectEdges() modified the caller's input image in place";

    // 4. as 1, but Sigma is raised before detectEllipses(): whether the input is
    //    written must not depend on the parameter value at that moment
    img = circ.clone();
    ed = createEdgeDrawing();
    ed->params.Sigma = 0.0;
    ed->detectEdges(img);
    ed->params.Sigma = 1.0;
    ed->detectEllipses(ellipses);
    EXPECT_EQ(0, countNonZero(img != circ))
        << "detectEllipses() modified the caller's input image after Sigma was raised";
}
}} // namespace
