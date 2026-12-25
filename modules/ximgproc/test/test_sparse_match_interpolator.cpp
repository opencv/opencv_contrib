// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
#include "test_precomp.hpp"
#include "opencv2/ximgproc/sparse_match_interpolator.hpp"

namespace opencv_test { namespace {

static string getDataDir()
{
    return cvtest::TS::ptr()->get_data_path();
}

const float FLOW_TAG_FLOAT = 202021.25f;
Mat readOpticalFlow( const String& path )
{
//    CV_Assert(sizeof(float) == 4);
    //FIXME: ensure right sizes of int and float - here and in writeOpticalFlow()

    Mat flow;
    std::ifstream file(path.c_str(), std::ios_base::binary);
    if ( !file.good() )
        return flow; // no file - return empty matrix

    float tag;
    file.read((char*) &tag, sizeof(float));
    if ( tag != FLOW_TAG_FLOAT )
        return flow;

    int width, height;

    file.read((char*) &width, 4);
    file.read((char*) &height, 4);

    flow.create(height, width, CV_32FC2);

    for ( int i = 0; i < flow.rows; ++i )
    {
        for ( int j = 0; j < flow.cols; ++j )
        {
            Point2f u;
            file.read((char*) &u.x, sizeof(float));
            file.read((char*) &u.y, sizeof(float));
            if ( !file.good() )
            {
                flow.release();
                return flow;
            }

            flow.at<Point2f>(i, j) = u;
        }
    }
    file.close();
    return flow;
}

CV_ENUM(GuideTypes, CV_8UC1, CV_8UC3)
typedef tuple<Size, GuideTypes> InterpolatorParams;
typedef TestWithParam<InterpolatorParams> InterpolatorTest;

TEST(InterpolatorTest, ReferenceAccuracy)
{
    double MAX_DIF = 1.0;
    double MAX_MEAN_DIF = 1.0 / 256.0;
    string dir = getDataDir() + "cv/sparse_match_interpolator";

    Mat src = imread(getDataDir() + "cv/optflow/RubberWhale1.png",IMREAD_COLOR);
    ASSERT_FALSE(src.empty());

    Mat ref_flow = readOpticalFlow(dir + "/RubberWhale_reference_result.flo");
    ASSERT_FALSE(ref_flow.empty());

    std::ifstream file((dir + "/RubberWhale_sparse_matches.txt").c_str());
    float from_x,from_y,to_x,to_y;
    vector<Point2f> from_points;
    vector<Point2f> to_points;

    while(file >> from_x >> from_y >> to_x >> to_y)
    {
        from_points.push_back(Point2f(from_x,from_y));
        to_points.push_back(Point2f(to_x,to_y));
    }

    Mat res_flow;

    Ptr<EdgeAwareInterpolator> interpolator = createEdgeAwareInterpolator();
    interpolator->setK(128);
    interpolator->setSigma(0.05f);
    interpolator->setUsePostProcessing(true);
    interpolator->setFGSLambda(500.0f);
    interpolator->setFGSSigma(1.5f);
    interpolator->interpolate(src,from_points,Mat(),to_points,res_flow);

    EXPECT_LE(cv::norm(res_flow, ref_flow, NORM_INF), MAX_DIF);
    EXPECT_LE(cv::norm(res_flow, ref_flow, NORM_L1) , MAX_MEAN_DIF*res_flow.total());

    Mat from_point_mat(from_points);
    Mat to_points_mat(to_points);
    interpolator->interpolate(src,from_point_mat,Mat(),to_points_mat,res_flow);

    EXPECT_LE(cv::norm(res_flow, ref_flow, NORM_INF), MAX_DIF);
    EXPECT_LE(cv::norm(res_flow, ref_flow, NORM_L1) , MAX_MEAN_DIF*res_flow.total());

}

// https://github.com/opencv/opencv_contrib/issues/4260
TEST(InterpolatorTest, RICSameResultOnAnyNumberOfThreads)
{
    if (cv::getNumberOfCPUs() == 1)
        return;

    string dir = getDataDir() + "cv/sparse_match_interpolator";
    Mat src = imread(getDataDir() + "cv/optflow/RubberWhale1.png", IMREAD_COLOR);
    Mat src1 = imread(getDataDir() + "cv/optflow/RubberWhale2.png", IMREAD_COLOR);
    ASSERT_FALSE(src.empty());
    ASSERT_FALSE(src1.empty());

    std::ifstream file((dir + "/RubberWhale_sparse_matches.txt").c_str());
    float from_x, from_y, to_x, to_y;
    vector<Point2f> from_points;
    vector<Point2f> to_points;
    while (file >> from_x >> from_y >> to_x >> to_y)
    {
        from_points.push_back(Point2f(from_x, from_y));
        to_points.push_back(Point2f(to_x, to_y));
    }
    ASSERT_FALSE(from_points.empty());

    const int origThreads = cv::getNumThreads();
    Mat flowOneThread;
    cv::setNumThreads(1);
    createRICInterpolator()->interpolate(src, from_points, src1, to_points, flowOneThread);

    cv::setNumThreads(4);
    for (int run = 0; run < 3; ++run)
    {
        Mat flow;
        createRICInterpolator()->interpolate(src, from_points, src1, to_points, flow);
        // the flows still differ by about 5e-6 pixel: allow that, but not a different model
        EXPECT_LE(cv::norm(flow, flowOneThread, NORM_INF), 0.01) << "run " << run;
    }
    cv::setNumThreads(origThreads);
}

TEST(InterpolatorTest, RICReferenceAccuracy)
{
    double MAX_DIF = 6.0;
    double MAX_MEAN_DIF = 60.0 / 256.0;
    string dir = getDataDir() + "cv/sparse_match_interpolator";

    Mat src = imread(getDataDir() + "cv/optflow/RubberWhale1.png", IMREAD_COLOR);
    ASSERT_FALSE(src.empty());

    Mat ref_flow = readOpticalFlow(dir + "/RubberWhale_reference_result.flo");
    ASSERT_FALSE(ref_flow.empty());

    Mat src1 = imread(getDataDir() + "cv/optflow/RubberWhale2.png", IMREAD_COLOR);
    ASSERT_FALSE(src.empty());

    std::ifstream file((dir + "/RubberWhale_sparse_matches.txt").c_str());
    float from_x, from_y, to_x, to_y;
    vector<Point2f> from_points;
    vector<Point2f> to_points;

    while (file >> from_x >> from_y >> to_x >> to_y)
    {
        from_points.push_back(Point2f(from_x, from_y));
        to_points.push_back(Point2f(to_x, to_y));
    }

    Mat res_flow;

    Ptr<RICInterpolator> interpolator = createRICInterpolator();
    interpolator->setK(32);
    interpolator->setSuperpixelSize(15);
    interpolator->setSuperpixelNNCnt(150);
    interpolator->setSuperpixelRuler(15.f);
    interpolator->setSuperpixelMode(ximgproc::SLIC);
    interpolator->setAlpha(0.7f);
    interpolator->setModelIter(4);
    interpolator->setRefineModels(true);
    interpolator->setMaxFlow(250.f);
    interpolator->setUseVariationalRefinement(true);
    interpolator->setUseGlobalSmootherFilter(true);
    interpolator->setFGSLambda(500.f);
    interpolator->setFGSSigma(1.5f);
    interpolator->interpolate(src, from_points, src1, to_points, res_flow);

    EXPECT_LE(cv::norm(res_flow, ref_flow, NORM_INF), MAX_DIF);
    EXPECT_LE(cv::norm(res_flow, ref_flow, NORM_L1), MAX_MEAN_DIF*res_flow.total());

    Mat from_point_mat(from_points);
    Mat to_points_mat(to_points);
    interpolator->interpolate(src, from_point_mat, src1, to_points_mat, res_flow);

    EXPECT_LE(cv::norm(res_flow, ref_flow, NORM_INF), MAX_DIF);
    EXPECT_LE(cv::norm(res_flow, ref_flow, NORM_L1) , MAX_MEAN_DIF*res_flow.total());
}

TEST_P(InterpolatorTest, MultiThreadReproducibility)
{
    if (cv::getNumberOfCPUs() == 1)
        return;

    double MAX_DIF = 1.0;
    double MAX_MEAN_DIF = 1.0 / 256.0;
    int loopsCount = 2;
    RNG rng(0);

    InterpolatorParams params = GetParam();
    Size size       = get<0>(params);
    int guideType   = get<1>(params);

    Mat from(size, guideType);
    randu(from, 0, 255);

    int num_matches = rng.uniform(5,SHRT_MAX-1);
    vector<Point2f> from_points;
    vector<Point2f> to_points;

    for(int i=0;i<num_matches;i++)
    {
        from_points.push_back(Point2f(rng.uniform(0.01f,(float)size.width-1.01f),rng.uniform(0.01f,(float)size.height-1.01f)));
        to_points.push_back(Point2f(rng.uniform(0.01f,(float)size.width-1.01f),rng.uniform(0.01f,(float)size.height-1.01f)));
    }

    int nThreads = cv::getNumThreads();
    if (nThreads == 1)
        throw SkipTestException("Single thread environment");
    for (int iter = 0; iter <= loopsCount; iter++)
    {
        int K = rng.uniform(4,512);
        float sigma = rng.uniform(0.01f,0.5f);
        float FGSlambda = rng.uniform(100.0f, 10000.0f);
        float FGSsigma  = rng.uniform(0.5f, 100.0f);

        Ptr<EdgeAwareInterpolator> interpolator = createEdgeAwareInterpolator();
        interpolator->setK(K);
        interpolator->setSigma(sigma);
        interpolator->setUsePostProcessing(true);
        interpolator->setFGSLambda(FGSlambda);
        interpolator->setFGSSigma(FGSsigma);

        cv::setNumThreads(nThreads);
        Mat resMultiThread;
        interpolator->interpolate(from,from_points,Mat(),to_points,resMultiThread);

        cv::setNumThreads(1);
        Mat resSingleThread;
        interpolator->interpolate(from,from_points,Mat(),to_points,resSingleThread);

        EXPECT_LE(cv::norm(resSingleThread, resMultiThread, NORM_INF), MAX_DIF);
        EXPECT_LE(cv::norm(resSingleThread, resMultiThread, NORM_L1) , MAX_MEAN_DIF*resMultiThread.total());
    }
}
INSTANTIATE_TEST_CASE_P(FullSet,InterpolatorTest, Combine(Values(szODD,szVGA), GuideTypes::all()));

// Random images and matches. One thread, so that the flows of two objects can be compared bit-exactly.
struct RICRandomMatches
{
    Mat from, to;
    vector<Point2f> fromPoints, toPoints;

    RICRandomMatches(Size size, int count) : from(size, CV_8UC3), to(size, CV_8UC3)
    {
        RNG& rng = theRNG();
        rng.fill(from, RNG::UNIFORM, 0, 256);
        rng.fill(to, RNG::UNIFORM, 0, 256);
        for (int i = 0; i < count; ++i)
        {
            fromPoints.push_back(Point2f(rng.uniform(0.f, size.width - 1.f), rng.uniform(0.f, size.height - 1.f)));
            toPoints.push_back(fromPoints[i] + Point2f(rng.uniform(-4.f, 4.f), rng.uniform(-4.f, 4.f)));
        }
    }

    Mat interpolate(const Ptr<RICInterpolator>& ric) const
    {
        struct ThreadsGuard // restores the count also if interpolate() throws
        {
            const int origThreads;
            ThreadsGuard() : origThreads(cv::getNumThreads()) { cv::setNumThreads(1); }
            ~ThreadsGuard() { cv::setNumThreads(origThreads); }
        } threadsGuard;
        Mat flow;
        ric->interpolate(from, fromPoints, to, toPoints, flow);
        return flow;
    }

    Mat interpolateWithNewObject(const Mat& costMap = Mat()) const
    {
        Ptr<RICInterpolator> ric = createRICInterpolator();
        ric->setCostMap(costMap);
        return interpolate(ric);
    }
};

// https://github.com/opencv/opencv_contrib/issues/3097
TEST(InterpolatorTest, RICReuseInstance)
{
    Ptr<RICInterpolator> ric = createRICInterpolator();
    const int matchCounts[] = { 600, 200, 400 }; // the second call has fewer matches than the first
    for (int count : matchCounts)
    {
        RICRandomMatches data(Size(160, 120), count);
        EXPECT_EQ(0.0, cvtest::norm(data.interpolateWithNewObject(), data.interpolate(ric), NORM_INF)) << count << " matches";
    }
}

// a cost map belongs to one image, so the second call must not use it
TEST(InterpolatorTest, RICCostMapIsForOneCall)
{
    const Size size(160, 120);
    Mat costMap(size, CV_32FC1);
    theRNG().fill(costMap, RNG::UNIFORM, 0.f, 1.f);
    const Mat costMapOrig = costMap.clone();
    Ptr<RICInterpolator> ric = createRICInterpolator();
    ric->setCostMap(costMap);

    RICRandomMatches first(size, 200), second(size, 200);
    const Mat withMap = first.interpolateWithNewObject(costMap);
    EXPECT_GT(cvtest::norm(withMap, first.interpolateWithNewObject(), NORM_INF), 0.1);
    EXPECT_EQ(0.0, cvtest::norm(withMap, first.interpolate(ric), NORM_INF));
    EXPECT_EQ(0.0, cvtest::norm(second.interpolateWithNewObject(), second.interpolate(ric), NORM_INF));
    EXPECT_EQ(0.0, cvtest::norm(costMapOrig, costMap, NORM_INF));
}

// a call that fails must not leave its cost map behind
TEST(InterpolatorTest, RICReuseInstanceAfterError)
{
    const Size size(160, 120);
    RICRandomMatches data(size, 200);
    const Mat expected = data.interpolateWithNewObject();
    Ptr<RICInterpolator> ric = createRICInterpolator();

    ric->setCostMap(Mat::zeros(60, 80, CV_32FC1)); // the wrong size
    EXPECT_THROW(data.interpolate(ric), cv::Exception);
    EXPECT_EQ(0.0, cvtest::norm(expected, data.interpolate(ric), NORM_INF));

    ric->setCostMap(Mat::zeros(size, CV_32FC1));
    Mat flow;
    EXPECT_THROW(ric->interpolate(Mat(), noArray(), Mat(), noArray(), flow), cv::Exception);
    EXPECT_EQ(0.0, cvtest::norm(expected, data.interpolate(ric), NORM_INF));
}

}} // namespace
