// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html

#include "test_precomp.hpp"
#include <thread>

namespace opencv_test { namespace {

TEST(Features2d_AKAZE, detect_and_compute_split)
{
    Mat testImg(100, 100, CV_8U);
    RNG rng(101);
    rng.fill(testImg, RNG::UNIFORM, Scalar(0), Scalar(255), true);

    Ptr<Feature2D> ext = AKAZE::create(AKAZE::DESCRIPTOR_MLDB, 0, 3, 0.001f, 1, 1, KAZE::DIFF_PM_G2);
    vector<KeyPoint> detAndCompKps;
    Mat desc;
    ext->detectAndCompute(testImg, noArray(), detAndCompKps, desc);

    vector<KeyPoint> detKps;
    ext->detect(testImg, detKps);

    ASSERT_EQ(detKps.size(), detAndCompKps.size());

    for(size_t i = 0; i < detKps.size(); i++)
        ASSERT_EQ(detKps[i].hash(), detAndCompKps[i].hash());
}

/**
 * This test is here to guard propagation of NaNs that happens on this image. NaNs are guarded
 * by debug asserts in AKAZE, which should fire for you if you are lucky.
 *
 * This test also reveals problems with uninitialized memory that happens only on this image.
 * This is very hard to hit and depends a lot on particular allocator. Run this test in valgrind and check
 * for uninitialized values if you think you are hitting this problem again.
 */
TEST(Features2d_AKAZE, uninitialized_and_nans)
{
    Mat b1 = imread(cvtest::TS::ptr()->get_data_path() + "../stitching/b1.png");
    ASSERT_FALSE(b1.empty());

    vector<KeyPoint> keypoints;
    Mat desc;
    Ptr<Feature2D> akaze = AKAZE::create();
    akaze->detectAndCompute(b1, noArray(), keypoints, desc);
}

static void checkSameFeatures(const vector<KeyPoint>& kps1, const Mat& desc1,
                              const vector<KeyPoint>& kps2, const Mat& desc2)
{
    ASSERT_EQ(kps1.size(), kps2.size());
    for (size_t i = 0; i < kps1.size(); i++)
    {
        ASSERT_EQ(kps1[i].hash(), kps2[i].hash()) << i;
        ASSERT_EQ(kps1[i].class_id, kps2[i].class_id) << i;
    }
    ASSERT_EQ(desc1.size(), desc2.size());
    ASSERT_EQ(desc1.type(), desc2.type());
    if (!desc1.empty())
    {
        ASSERT_EQ(0, cvtest::norm(desc1, desc2, NORM_INF));
    }
}

static vector<Mat> reuseBuffersImages()
{
    vector<Mat> images;
    Mat img = imread(cvtest::TS::ptr()->get_data_path() + "../stitching/b1.png");
    if (img.empty())
        return images;
    Mat gray, flipped, small, f32, u16;
    cvtColor(img, gray, COLOR_BGR2GRAY);
    flip(img, flipped, 1);
    resize(gray, small, Size(300, 200), 0, 0, INTER_AREA);
    gray.convertTo(f32, CV_32F, 1. / 255);
    gray.convertTo(u16, CV_16U, 257);
    images.push_back(img);
    images.push_back(flipped);          // same size
    images.push_back(gray);
    images.push_back(small);            // smaller, with fewer octaves
    images.push_back(f32);              // used by AKAZE without copying it
    images.push_back(255 - gray);       // it must not overwrite the previous image
    images.push_back(u16);
    images.push_back(Mat::zeros(gray.size(), CV_8U));
    images.push_back(gray(Rect(0, 0, 60, 50))); // a single octave
    images.push_back(img);
    return images;
}

typedef testing::TestWithParam<int> Features2d_AKAZE_ReuseBuffers;

TEST_P(Features2d_AKAZE_ReuseBuffers, same_results)
{
    const vector<Mat> images = reuseBuffersImages();
    ASSERT_FALSE(images.empty());
    vector<Mat> originals;
    for (size_t i = 0; i < images.size(); i++)
        originals.push_back(images[i].clone());

    Ptr<AKAZE> reused = AKAZE::create(GetParam());
    ASSERT_FALSE(reused->getReuseBuffers());
    reused->setReuseBuffers(true);
    ASSERT_TRUE(reused->getReuseBuffers());

    for (int pass = 0; pass < 2; pass++)
    {
        // the parameters can change while the memory is kept
        const int octaves = pass == 0 ? 4 : 3, layers = pass == 0 ? 4 : 5;
        reused->setNOctaves(octaves);
        reused->setNOctaveLayers(layers);
        for (size_t i = 0; i < images.size(); i++)
        {
            SCOPED_TRACE(cv::format("pass %d image %d", pass, (int)i));
            vector<KeyPoint> kps1, kps2;
            Mat desc1, desc2;
            Ptr<AKAZE> fresh = AKAZE::create(GetParam(), 0, 3, 0.001f, octaves, layers);
            fresh->detectAndCompute(images[i], noArray(), kps1, desc1);
            reused->detectAndCompute(images[i], noArray(), kps2, desc2);
            checkSameFeatures(kps1, desc1, kps2, desc2);
        }
    }
    for (size_t i = 0; i < images.size(); i++)
        EXPECT_EQ(0, cvtest::norm(images[i], originals[i], NORM_INF)) << "input image modified: " << i;

    reused->setReuseBuffers(false);
    ASSERT_FALSE(reused->getReuseBuffers());
}

INSTANTIATE_TEST_CASE_P(/**/, Features2d_AKAZE_ReuseBuffers,
                        testing::Values((int)AKAZE::DESCRIPTOR_MLDB, (int)AKAZE::DESCRIPTOR_KAZE));

TEST(Features2d_AKAZE, reuse_buffers_simultaneous_calls)
{
    vector<Mat> images = reuseBuffersImages();
    ASSERT_FALSE(images.empty());
    images.resize(3);

    vector<vector<KeyPoint> > kps(images.size());
    vector<Mat> descs(images.size());
    for (size_t i = 0; i < images.size(); i++)
        AKAZE::create()->detectAndCompute(images[i], noArray(), kps[i], descs[i]);

    Ptr<AKAZE> shared = AKAZE::create();
    shared->setReuseBuffers(true);
    const int ncalls = 4;
    vector<vector<KeyPoint> > kps2(images.size() * ncalls);
    vector<Mat> descs2(images.size() * ncalls);
    vector<std::thread> threads;
    for (size_t i = 0; i < images.size(); i++)
        threads.push_back(std::thread([&, i]() {
            for (int k = 0; k < ncalls; k++)
                shared->detectAndCompute(images[i], noArray(), kps2[i * ncalls + k], descs2[i * ncalls + k]);
        }));
    for (size_t i = 0; i < threads.size(); i++)
        threads[i].join();

    for (size_t i = 0; i < kps2.size(); i++)
    {
        SCOPED_TRACE(i);
        checkSameFeatures(kps[i / ncalls], descs[i / ncalls], kps2[i], descs2[i]);
    }
}

}} // namespace
