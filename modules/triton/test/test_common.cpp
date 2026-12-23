// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright 2026, The FlagOS Contributors.
// Shared accuracy through the public backend entries, without SDK-specific headers.
// Device fixtures exercise pitched/ROI images; scalar references check fixed sampling and rounding.
// Guard tests detect writes outside the destination view, including 16U byte damage.
#include "warp_reference.hpp"
#include "../validation/device.hpp"
#include "../validation/guards.hpp"
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include "../validation/reference.hpp"
#include "../validation/resize_cases.hpp"
#include "../validation/cvtcolor_cases.hpp"
#include "../src/runtime/provider.hpp"
#include "../src/runtime/runtime.hpp"
namespace opencv_test
{
namespace
{
namespace device = triton_validation;
using namespace triton_test;

static void requireDevice()
{
    if (!device::available())
        throw SkipTestException("no usable validation backend");
}

// Opt-in stress, kept outside routine accuracy and its cold-cache timing.
TEST(DISABLED_Triton_Stress, TwoStreamTemporaryTables)
{
    requireDevice();
    namespace detail = cv::triton::detail;
    const Mat host = randomImage(Size(128, 96), CV_8UC3, 613);
    device::Image src, resizeA(Size(96, 64), CV_8UC3), resizeB(Size(96, 64), CV_8UC3);
    device::Image hsvA(host.size(), CV_8UC3), hsvB(host.size(), CV_8UC3);
    src.upload(host);
    device::Stream a, b;
    const auto hsvReference = cpuCvt(host, COLOR_BGR2HSV);
    const auto before = detail::runtimeStats();
    constexpr int batches = 32, iterations = 64;
    for (int batch = 0; batch < batches; ++batch)
    {
        Size sizeA, sizeB;
        for (int i = 0; i < iterations; ++i)
        {
            sizeA = Size(48 + i % 16, 24 + (batch * iterations + i) % 27);
            sizeB = Size(sizeA.width + 1, sizeA.height + 1);
            device::Image dstA(resizeA, Rect(Point(), sizeA)), dstB(resizeB, Rect(Point(), sizeB));
            device::resize(src, dstA, sizeA, 0, 0, INTER_NEAREST, a);
            device::resize(src, dstB, sizeB, 0, 0, INTER_NEAREST, b);
            if (i % 8 == 0)
            {
                device::cvtColor(src, hsvA, COLOR_BGR2HSV, a);
                device::cvtColor(src, hsvB, COLOR_BGR2HSV, b);
            }
        }
        const auto queued = detail::runtimeStats();
        a.wait();
        b.wait();
        detail::reapCompleted();
        const auto drained = detail::runtimeStats();
        std::cout << "table-batch " << batch + 1 << " pending_bytes=" << queued.live_table_bytes
                  << " drained_bytes=" << drained.live_table_bytes << std::endl;
        EXPECT_EQ(0u, drained.live_table_bytes);
        const device::Image dstA(resizeA, Rect(Point(), sizeA)), dstB(resizeB, Rect(Point(), sizeB));
        EXPECT_TRUE(meetsContract(dstA.download(), oracle(host, sizeA, 0, 0, INTER_NEAREST), INTER_NEAREST));
        EXPECT_TRUE(meetsContract(dstB.download(), oracle(host, sizeB, 0, 0, INTER_NEAREST), INTER_NEAREST));
        EXPECT_EQ(0.0, cvtest::norm(hsvA.download(), hsvReference, NORM_INF));
        EXPECT_EQ(0.0, cvtest::norm(hsvB.download(), hsvReference, NORM_INF));
    }
    const auto after = detail::runtimeStats();
    const long long uploads = 2 * batches * (iterations + iterations / 8);
    EXPECT_EQ(uploads, after.table_uploads - before.table_uploads);
    EXPECT_EQ(uploads, after.table_frees - before.table_frees);
}

TEST(DISABLED_Triton_Stress, TableAtOrAbovePrivatePoolLimit)
{
    requireDevice();
    namespace detail = cv::triton::detail;
    const Mat host(1, 8, CV_8UC1, Scalar(73));
    device::Image src;
    src.upload(host);
    device::Stream stream;
    const auto before = detail::runtimeStats();
    const Size sizes[] = {{16, 1}, {1677665, 16}, {8 * 1024 * 1024 + 256, 1}};
    // The cubic table is exactly 32 MiB with 256-byte segment alignment.
    // The last nearest table exceeds it by 1,028 bytes.
    for (const Size &size : sizes)
    {
        SCOPED_TRACE(size);
        device::Image dst(size, CV_8UC1);
        const int interpolation = size.height == 16 ? INTER_CUBIC : INTER_NEAREST;
        device::resize(src, dst, size, 0, 0, interpolation, stream);
        stream.wait();
        EXPECT_EQ(0., cvtest::norm(dst.download(), Mat(size, CV_8UC1, Scalar(73)), NORM_INF));
        detail::reapCompleted();
        EXPECT_EQ(0u, detail::runtimeStats().live_table_bytes);
    }
    const auto after = detail::runtimeStats();
    EXPECT_EQ(3, after.table_uploads - before.table_uploads);
    EXPECT_EQ(3, after.table_frees - before.table_frees);
}

// CPU-only control: supported depths/channels, separate row pitches, and byte corruption.
TEST(Triton_Validation, GuardBandsBytewise)
{
    for (int depth : {CV_8U, CV_16U, CV_32F})
        for (int channels : {1, 3, 4})
        {
            const int type = CV_MAKETYPE(depth, channels);
            SCOPED_TRACE(cv::format("depth=%d channels=%d", depth, channels));
            Mat beforeStorage(7, 12, type, Scalar::all(77));
            Mat afterStorage(7, 15, type, Scalar::all(77));
            const Mat before = beforeStorage(Rect(1, 1, 9, 5));
            Mat after = afterStorage(Rect(2, 1, 9, 5));
            const Rect changed(2, 1, 4, 3);
            EXPECT_TRUE(guardsEqual(before, after, changed));
            after(changed).setTo(Scalar::all(13));
            EXPECT_TRUE(guardsEqual(before, after, changed));
            after.ptr(0)[after.elemSize() - 1] ^= 1;
            EXPECT_FALSE(guardsEqual(before, after, changed));
            EXPECT_FALSE(guardsEqual(before, after(Rect(0, 0, 8, 5)), changed));
            const Mat otherType(after.size(), CV_MAKETYPE(depth, channels == 1 ? 3 : 1));
            EXPECT_FALSE(guardsEqual(before, otherType, changed));
        }
}

TEST(Triton_Common, OutputIndexAdmissionNeedsNoAllocation)
{
    using namespace cv_triton_runtime;
    const int limit = std::numeric_limits<int>::max();
    EXPECT_TRUE(validate_output_shape(1, limit, 1).ok());
    EXPECT_TRUE(validate_output_shape(1, limit / 4, 4).ok());
    EXPECT_EQ(Reason::IndexRange, validate_output_shape(2, limit / 4, 4).reason);
    EXPECT_EQ(Reason::IndexRange, validate_output_shape(limit, limit, 4).reason);
    EXPECT_EQ(Reason::EmptyOrSize, validate_output_shape(0, 1, 1).reason);
    ResizeRequest request;
    request.src.rows = request.src.cols = 1;
    request.src.channels = 3;
    request.dsize_h = 2;
    request.dsize_w = limit / 3;
    cv_triton_resize::Size2 resolved;
    EXPECT_EQ(Reason::IndexRange, resolve_output(request, resolved).reason);
}

TEST(Triton_Common, RowOverlapExcludesPadding)
{
    using namespace cv_triton_runtime;
    DeviceView first;
    first.ptr = 4096;
    first.rows = 5;
    first.cols = 8;
    first.channels = 3;
    first.step = 128;
    DeviceView second = first;
    second.ptr += first.row_bytes();
    ASSERT_TRUE(validate_view(first, "first").ok());
    ASSERT_TRUE(validate_view(second, "second").ok());
    EXPECT_FALSE(views_overlap(first, second));
    EXPECT_FALSE(views_overlap(second, first));
    --second.ptr;
    EXPECT_TRUE(views_overlap(first, second));
    EXPECT_TRUE(views_overlap(second, first));
    EXPECT_TRUE(views_overlap(first, first));
    second = first;
    second.ptr += first.step * first.rows;
    EXPECT_FALSE(views_overlap(first, second));
}

TEST(Triton_Common, DisjointHorizontalRoisShareAllocation)
{
    requireDevice();
    device::Stream stream;
    const Size size(17, 13);
    const Rect sourceRect(1, 2, size.width, size.height);
    const Rect destinationRect(23, 2, size.width, size.height);
    const Mat matrix = Mat::eye(2, 3, CV_64F);
    for (int operation = 0; operation < 3; ++operation)
    {
        SCOPED_TRACE(operation);
        Mat parent(19, 47, CV_8UC3, Scalar::all(37));
        const Mat source = randomImage(size, CV_8UC3, 78001 + operation);
        source.copyTo(parent(sourceRect));
        device::Image storage;
        storage.upload(parent);
        device::Image src(storage, sourceRect), dst(storage, destinationRect);
        const auto address = dst.address();
        Mat reference;
        if (operation == 0)
        {
            reference = oracle(source, size, 0, 0, INTER_NEAREST);
            device::resize(src, dst, size, 0, 0, INTER_NEAREST, stream);
        }
        else if (operation == 1)
        {
            reference = cpuCvt(source, COLOR_BGR2RGB);
            device::cvtColor(src, dst, COLOR_BGR2RGB, stream);
        }
        else
        {
            reference =
                warpReference(source, matrix, size, INTER_NEAREST, BORDER_REPLICATE, Scalar());
            device::warpAffine(src, dst, matrix, size, INTER_NEAREST, BORDER_REPLICATE, Scalar(),
                               stream);
        }
        stream.wait();
        EXPECT_EQ(address, dst.address());
        EXPECT_EQ(0, cv::norm(reference, dst.download(), NORM_INF));
        EXPECT_TRUE(guardsEqual(parent, storage.download(), destinationRect));
    }
}

TEST(Triton_Common, ResizeRoutesLayoutsAndStreams)
{
    applyTestTag(CV_TEST_TAG_VERYLONG);
    requireDevice();
    uint64 seed = 73001;
    for (bool useDefault : {false, true})
    {
        device::Stream stream(useDefault);
        for (const auto &c : resize_cases::kCases)
            for (int type : resize_cases::kTypes)
            {
                SCOPED_TRACE(cv::format("backend=%s mode=%d type=%d default=%d", device::backend(),
                                        c.interp, type, useDefault));
                const Mat host = randomImage(c.src, type, seed++);
                const Mat reference = oracle(host, c.dst, c.fx, c.fy, c.interp);
                Mat sourceParent(c.src + Size(13, 7), type, Scalar::all(23));
                host.copyTo(sourceParent(Rect(Point(1, 2), c.src)));
                device::Image sourceStorage;
                sourceStorage.upload(sourceParent);
                device::Image src(sourceStorage, Rect(Point(1, 2), c.src));
                const Mat initial(reference.size() + Size(17, 9), type, Scalar::all(37));
                device::Image targetStorage;
                targetStorage.upload(initial);
                const Rect targetRect(Point(3, 4), reference.size());
                device::Image dst(targetStorage, targetRect);
                const auto address = dst.address();
                device::resize(src, dst, c.dst, c.fx, c.fy, c.interp, stream);
                stream.wait();
                EXPECT_EQ(address, dst.address());
                EXPECT_TRUE(meetsContract(dst.download(), reference, c.interp));
                EXPECT_TRUE(guardsEqual(initial, targetStorage.download(), targetRect));
            }
    }
}

static void checkCvt(const cvt_cases::CvtCase &c, uint64 seed, device::Stream &stream)
{
    const Size size(34, c.yuv420 ? 24 : 17);
    const int type = CV_MAKETYPE(c.depth, c.scn);
    Mat host = randomImage(size, type, seed);
    if (c.depth == CV_32F)
        for (int y = 0; y < host.rows; ++y)
            for (int x = 0; x < host.cols; ++x)
                if ((x + y) % 3 == 0)
                    for (int channel = 0; channel < c.scn; ++channel)
                        host.ptr<float>(y)[x * c.scn + channel] *= 32767.5f;
    const Mat reference = cpuCvt(host, c.code);
    Mat parent(size + Size(12, 7), type, Scalar::all(17));
    host.copyTo(parent(Rect(Point(2, 1), size)));
    device::Image storage;
    storage.upload(parent);
    device::Image src(storage, Rect(Point(2, 1), size));
    const Mat initial(reference.size() + Size(13, 8), reference.type(), Scalar::all(43));
    device::Image target;
    target.upload(initial);
    const Rect outputRect(Point(1, 3), reference.size());
    device::Image dst(target, outputRect);
    const auto address = dst.address();
    device::cvtColor(src, dst, c.code, stream);
    stream.wait();
    ASSERT_EQ(address, dst.address());
    const Mat got = dst.download();
    ASSERT_EQ(reference.size(), got.size());
    ASSERT_EQ(reference.type(), got.type());
    EXPECT_TRUE(meetsCvtContract(got, reference, host, cvt_cases::floatArithmetic(c.code)));
    EXPECT_TRUE(guardsEqual(initial, target.download(), outputRect));
}

// One useful geometry per route. Keep the representative cases small so
// routine CI spends time compiling distinct paths, rather than a shape grid.
TEST(Triton_Common, RepresentativeDispatch)
{
    requireDevice();
    const Mat host = randomImage(Size(64, 48), CV_8UC3, 460);
    device::Image src;
    src.upload(host);
    device::Stream stream;
    struct ResizeCase { Size size; int mode; };
    const ResizeCase resizeCases[] = {
        {host.size(), INTER_NEAREST}, {{33, 27}, INTER_NEAREST},
        {{37, 29}, INTER_LINEAR}, {{79, 53}, INTER_CUBIC},
        {{32, 24}, INTER_AREA}, {{33, 27}, INTER_AREA}
    };
    for (const auto &item : resizeCases)
    {
        SCOPED_TRACE(cv::format("resize %dx%d mode=%d", item.size.width, item.size.height, item.mode));
        device::Image out(item.size, host.type());
        device::resize(src, out, item.size, 0, 0, item.mode, stream);
        stream.wait();
        EXPECT_TRUE(meetsContract(out.download(), oracle(host, item.size, 0, 0, item.mode), item.mode));
    }
    const Mat resizeFloat = randomImage(host.size(), CV_32FC1, 469);
    device::Image resizeFloatSrc, resizeFloatDst(Size(37, 29), resizeFloat.type());
    resizeFloatSrc.upload(resizeFloat);
    device::resize(resizeFloatSrc, resizeFloatDst, resizeFloatDst.size(), 0, 0, INTER_LINEAR, stream);
    stream.wait();
    EXPECT_TRUE(meetsContract(resizeFloatDst.download(),
                              oracle(resizeFloat, resizeFloatDst.size(), 0, 0, INTER_LINEAR), INTER_LINEAR));

    uint64 seed = 461;
    const std::vector<int> codes{COLOR_BGR2GRAY, COLOR_BGR2YUV, COLOR_BGR2HSV, COLOR_BGR2Lab,
                                 COLOR_BGR2Luv, COLOR_BGR5652BGR, COLOR_BayerBG2BGR,
                                 COLOR_YUV2BGR_YUY2, COLOR_YUV2BGR_NV12};
    for (int code : codes)
    {
        const auto *entry = std::find_if(std::begin(cvt_cases::kCases), std::end(cvt_cases::kCases),
                                         [code](const cvt_cases::CvtCase &c) { return c.code == code; });
        ASSERT_TRUE(entry != std::end(cvt_cases::kCases)) << "color code " << code;
        checkCvt(*entry, seed++, stream);
    }
    for (const auto &entry : cvt_cases::kCases32F)
        if (entry.code == COLOR_BGR2GRAY || entry.code == COLOR_YCrCb2RGB)
            checkCvt(entry, seed++, stream);
    for (const auto &entry : cvt_cases::kCases16U)
        if (entry.code == COLOR_BGR2GRAY)
            checkCvt(entry, seed++, stream);

    const Mat translation(Matx23d(1.0, 0.0, 2.25, 0.0, 1.0, -1.5));
    for (int mode : {INTER_NEAREST, INTER_LINEAR, INTER_CUBIC})
    {
        device::Image out(host.size(), host.type());
        device::warpAffine(src, out, translation, host.size(), mode | WARP_INVERSE_MAP,
                           BORDER_REPLICATE, Scalar(), stream);
        stream.wait();
        const Mat expected = warpReference(host, translation, host.size(), mode | WARP_INVERSE_MAP,
                                           BORDER_REPLICATE);
        EXPECT_EQ(0.0, cvtest::norm(out.download(), expected, NORM_INF));
    }
    for (int type : {CV_16UC1, CV_32FC1})
    {
        const Mat typed = randomImage(host.size(), type, seed++);
        device::Image typedSrc, out(typed.size(), typed.type());
        typedSrc.upload(typed);
        const int flags = INTER_NEAREST | WARP_INVERSE_MAP;
        device::warpAffine(typedSrc, out, translation, typed.size(), flags, BORDER_REPLICATE, Scalar(), stream);
        stream.wait();
        EXPECT_EQ(0.0, cvtest::norm(out.download(), warpReference(typed, translation, typed.size(), flags,
                                                                BORDER_REPLICATE), NORM_INF));
    }
}

TEST(Triton_Common, CvtColorCriterionUsesLocalPixelScale)
{
    Mat input(1, 2, CV_32FC3, Scalar::all(0));
    input.at<Vec3f>(0, 1) = Vec3f(65535.f, 1.f, -65535.f);
    Mat reference(1, 2, CV_32FC1, Scalar::all(0));
    Mat got = reference.clone();
    got.at<float>(0, 1) = 0.02f;
    EXPECT_TRUE(meetsCvtContract(got, reference, input, true));
    // The neighbouring large pixel must not lend its tolerance to this one.
    got.at<float>(0, 0) = 0.001f;
    EXPECT_FALSE(meetsCvtContract(got, reference, input, true));
    EXPECT_FALSE(meetsCvtContract(got, reference, input, false));
    got = reference.clone();
    got.at<float>(0, 0) = std::numeric_limits<float>::quiet_NaN();
    EXPECT_FALSE(meetsCvtContract(got, reference, input, true));
    Mat exact(1, 2, CV_16UC1, Scalar::all(65535));
    Mat changed = exact.clone();
    changed.at<ushort>(0, 0) = 65534;
    EXPECT_FALSE(meetsCvtContract(changed, exact, exact, false));
}

TEST(Triton_Common, CvtColorMixedScale)
{
    applyTestTag(CV_TEST_TAG_VERYLONG);
    requireDevice();
    struct Restore
    {
        bool value = cv::useOptimized();
        ~Restore()
        {
            cv::setUseOptimized(value);
        }
    } restore;
    struct InputDomain
    {
        const char *name;
        float scale;
        bool mixed;
    };
    const InputDomain domains[] = {{"unit_interval", 1.f, false}, {"mixed_1", 1.f, true},
                                   {"mixed_255", 255.f, true}, {"mixed_65535", 65535.f, true}};
    struct DomainStats
    {
        CvtErrorStats error;
        long long elements = 0;
    };
    DomainStats results[sizeof(cvt_cases::kCases32F) / sizeof(*cvt_cases::kCases32F)]
                       [sizeof(domains) / sizeof(*domains)]{};
    for (bool optimized : {false, true})
    {
        cv::setUseOptimized(optimized);
        device::Stream stream;
        for (const auto &c : cvt_cases::kCases32F)
            for (int width : {1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 19, 31, 32, 33, 63, 65})
                for (bool roi : {false, true})
                    for (const auto &domain : domains)
                    {
                        SCOPED_TRACE(cv::format("%s width=%d roi=%d optimized=%d domain=%s", c.name,
                                                width, roi, optimized, domain.name));
                        Mat parent(7, width + 7, CV_MAKETYPE(CV_32F, c.scn));
                        RNG rng(12345 + width);
                        rng.fill(parent, RNG::UNIFORM, domain.mixed ? -2. : 0., domain.mixed ? 2. : 1.);
                        Mat host = parent(Rect(2, 1, width, 5));
                        if (!roi)
                            host = host.clone();
                        for (int y = 0; y < host.rows; ++y)
                            for (int x = 0; x < width; ++x)
                                for (int k = 0; k < c.scn; ++k)
                                    host.ptr<float>(y)[x * c.scn + k] *= (x + y) % 3 ? domain.scale : 1.f;
                        device::Image sourceParent;
                        sourceParent.upload(roi ? parent : host);
                        device::Image source =
                            roi ? device::Image(sourceParent, Rect(2, 1, width, 5)) : sourceParent;
                        const Mat initial(9, width + 9, CV_MAKETYPE(CV_32F, c.dcn),
                                          Scalar::all(17));
                        device::Image target;
                        target.upload(initial);
                        const Rect region(2, 2, width, 5);
                        device::Image output = roi ? device::Image(target, region)
                                                   : device::Image(Size(width, 5), initial.type());
                        const auto address = output.address();
                        device::cvtColor(source, output, c.code, stream);
                        stream.wait();
                        const Mat got = output.download(), ref = cpuCvt(host, c.code);
                        ASSERT_EQ(address, output.address());
                        auto &result = results[&c - cvt_cases::kCases32F][&domain - domains];
                        ASSERT_TRUE(meetsCvtContract(got, ref, host,
                                                     cvt_cases::floatArithmetic(c.code), &result.error));
                        result.elements += got.total() * got.channels();
                        if (roi)
                        {
                            EXPECT_TRUE(guardsEqual(initial, target.download(), region));
                        }
                    }
    }
    for (const auto &c : cvt_cases::kCases32F)
        for (const auto &domain : domains)
        {
            const auto &result = results[&c - cvt_cases::kCases32F][&domain - domains];
            const auto &error = result.error;
            std::cout << cv::format("cvtColor domain=%s code=%s elements=%lld maxabs=%.9g "
                                    "maxabs_input_scale=%.9g maxabs_ref=%.9g maxratio=%.9g",
                                    domain.name, c.name, result.elements, error.maxAbsolute,
                                    error.inputScaleAtMaxAbsolute, error.referenceAtMaxAbsolute,
                                    error.maxRatio) << std::endl;
        }
}

TEST(Triton_Common, CvtColorF32PermutationPreservesBits)
{
    requireDevice();
    const std::uint32_t words[] = {0x80000000u, 0x3f800000u, 0x7fc12345u, 0x00000001u,
                                   0x40000000u, 0x7f800000u, 0xffc00001u, 0x00000000u};
    constexpr int width = 8;
    struct Permutation
    {
        int code, sourceChannels, destinationChannels;
        int from[4]; // -1 inserts an opaque alpha.
    };
    const Permutation cases[] = {
        {COLOR_BGR2BGRA, 3, 4, {0, 1, 2, -1}},
        {COLOR_BGRA2BGR, 4, 3, {0, 1, 2}},
        {COLOR_BGR2RGBA, 3, 4, {2, 1, 0, -1}},
        {COLOR_RGBA2BGR, 4, 3, {2, 1, 0}},
        {COLOR_BGR2RGB, 3, 3, {2, 1, 0}},
        {COLOR_BGRA2RGBA, 4, 4, {2, 1, 0, 3}},
        {COLOR_GRAY2BGR, 1, 3, {0, 0, 0}},
        {COLOR_GRAY2BGRA, 1, 4, {0, 0, 0, -1}},
    };
    device::Stream stream;
    for (const auto &c : cases)
    {
        SCOPED_TRACE(c.code);
        std::uint32_t inputWords[width * 4], expected[width * 4];
        for (int x = 0; x < width; ++x)
        {
            for (int channel = 0; channel < c.sourceChannels; ++channel)
                inputWords[x * c.sourceChannels + channel] = words[(x + channel) % width];
            for (int channel = 0; channel < c.destinationChannels; ++channel)
            {
                const int source = c.from[channel];
                expected[x * c.destinationChannels + channel] =
                    source == -1 ? 0x3f800000u : inputWords[x * c.sourceChannels + source];
            }
        }
        const Mat input(1, width, CV_MAKETYPE(CV_32F, c.sourceChannels), inputWords);
        device::Image src, dst(input.size(), CV_MAKETYPE(CV_32F, c.destinationChannels));
        src.upload(input);
        device::cvtColor(src, dst, c.code, stream);
        stream.wait();
        const Mat got = dst.download();
        ASSERT_EQ(input.size(), got.size());
        ASSERT_EQ(CV_MAKETYPE(CV_32F, c.destinationChannels), got.type());
        EXPECT_EQ(0, std::memcmp(got.ptr(), expected, width * c.destinationChannels * sizeof(expected[0])));
    }
}

TEST(Triton_Common, CvtColorAllDeclaredCodesAndDepths)
{
    applyTestTag(CV_TEST_TAG_VERYLONG);
    requireDevice();
    uint64 seed = 74001;
    for (bool useDefault : {false, true})
    {
        device::Stream stream(useDefault);
        for (const auto &c : cvt_cases::kCases)
        {
            SCOPED_TRACE(c.name);
            checkCvt(c, seed++, stream);
        }
        for (const auto &c : cvt_cases::kCases16U)
        {
            SCOPED_TRACE(c.name);
            checkCvt(c, seed++, stream);
        }
        for (const auto &c : cvt_cases::kCases32F)
        {
            SCOPED_TRACE(c.name);
            checkCvt(c, seed++, stream);
        }
    }
}

TEST(Triton_Common, WarpFixedSamplingBoundaries)
{
    requireDevice();
    device::Stream stream;
    auto run = [&](const Mat &input, const Matx23d &matrix, Size size, int interpolation,
                   int border = BORDER_REPLICATE, Scalar borderValue = Scalar())
    {
        device::Image src, dst(size, input.type());
        src.upload(input);
        device::warpAffine(src, dst, Mat(matrix), size, interpolation | WARP_INVERSE_MAP,
                           border, borderValue, stream);
        stream.wait();
        return dst.download();
    };

    uchar sourceValues[] = {0, 1, 2, 31, 201, 5, 6, 7};
    const Mat source(1, 8, CV_8UC1, sourceValues);
    const Mat fused = run(source, Matx23d(1.02, 0, -22, 0, 1, 0), Size(33, 1), INTER_NEAREST);
    // float32(25 * float32(1.02) - 22) is exactly 3.5 with separate rounding.
    // Fusing the column term puts it below 3.5, so the source column is 3.
    EXPECT_EQ(31, int(fused.at<uchar>(0, 25)));
    ushort tieValues[] = {0, 1, 2, 60000, 1000, 5, 6, 7};
    const Mat tieSource(1, 8, CV_16UC1, tieValues);
    const Mat fused16 = run(tieSource, Matx23d(1.02, 0, -22, 0, 1, 0), Size(33, 1),
                            INTER_NEAREST);
    EXPECT_EQ(60000, int(fused16.at<ushort>(0, 25)));
    for (float offset : {std::nextafter(0.5f, 0.f), 0.5f, std::nextafter(0.5f, 1.f)})
    {
        const Mat nearest = run(source, Matx23d(1, 0, offset, 0, 1, 0), Size(1, 1), INTER_NEAREST);
        EXPECT_EQ(offset > 0.5f ? 1 : 0, int(nearest.at<uchar>(0, 0)));
    }
    const Mat oddNearest = run(source, Matx23d(1, 0, 1.5, 0, 1, 0), Size(1, 1), INTER_NEAREST);
    EXPECT_EQ(2, int(oddNearest.at<uchar>(0, 0)));
    for (float offset : {std::nextafter(-0.5f, -1.f), -0.5f, std::nextafter(-0.5f, 0.f)})
    {
        const Mat border = run(source, Matx23d(1, 0, offset, 0, 1, 0), Size(1, 1),
                               INTER_NEAREST, BORDER_CONSTANT, Scalar(99));
        EXPECT_EQ(offset < -0.5f ? 99 : 0, int(border.at<uchar>(0, 0)));
    }

    uchar rampValues[] = {0, 1, 2, 3}, roundedValues[] = {0, 2, 2};
    const Mat ramp(1, 4, CV_8UC1, rampValues), rounded(1, 3, CV_8UC1, roundedValues);
    for (int interpolation : {INTER_LINEAR, INTER_AREA})
    {
        const Mat got = run(ramp, Matx23d(1, 0, 0.5, 0, 1, 0), rounded.size(), interpolation);
        EXPECT_EQ(0., cv::norm(got, rounded, NORM_INF));
    }

    // At 1.5 the A=-0.75 cubic weights are {-3, 19, 19, -3}/32.
    // The three rows produce a half tie, positive overshoot and negative overshoot.
    uchar cubicValues[] = {255, 0, 255, 0, 0, 255, 255, 0, 255, 0, 0, 255};
    uchar saturatedValues[] = {128, 255, 0};
    const Mat cubic(3, 4, CV_8UC1, cubicValues), cubicExpected(3, 1, CV_8UC1, saturatedValues);
    const Mat got = run(cubic, Matx23d(1, 0, 1.5, 0, 1, 0), cubicExpected.size(), INTER_CUBIC);
    EXPECT_EQ(0., cv::norm(got, cubicExpected, NORM_INF));
    ushort cubic16Values[] = {65535, 0, 65535, 0, 0, 65535, 65535, 0, 65535, 0, 0, 65535};
    ushort saturated16Values[] = {32768, 65535, 0};
    const Mat cubic16(3, 4, CV_16UC1, cubic16Values), cubic16Expected(3, 1, CV_16UC1, saturated16Values);
    const Mat got16 = run(cubic16, Matx23d(1, 0, 1.5, 0, 1, 0), cubic16Expected.size(), INTER_CUBIC);
    EXPECT_EQ(0., cv::norm(got16, cubic16Expected, NORM_INF));
}

TEST(Triton_Common, WarpWideReflection)
{
    applyTestTag(CV_TEST_TAG_VERYLONG);
    requireDevice();
    // FlagCV's wide-index regression. A positive remainder plus the REFLECT
    // period can exceed INT_MAX even though the source view is admissible.
    const device::Image src(Size(600000000, 1), CV_8UC1);
    device::Image dst(Size(1, 1), CV_8UC1);
    device::Stream stream;
    const Mat matrix(Matx23d(1, 0, 1100000000, 0, 1, 0));
    struct Sample
    {
        int border;
        int column;
        int value;
    };
    for (const Sample &sample : {Sample{BORDER_REFLECT, 99999999, 173},
                                 Sample{BORDER_REFLECT_101, 99999998, 211}})
    {
        SCOPED_TRACE(sample.border);
        device::Image pixel(src, Rect(sample.column, 0, 1, 1));
        pixel.upload(Mat(1, 1, CV_8UC1, Scalar(sample.value)));
        device::warpAffine(src, dst, matrix, dst.size(), INTER_NEAREST | WARP_INVERSE_MAP,
                           sample.border, Scalar(), stream);
        stream.wait();
        EXPECT_EQ(sample.value, int(dst.download().at<uchar>(0, 0)));
    }
}

TEST(Triton_Common, WarpModesDepthsBordersAndLayouts)
{
    applyTestTag(CV_TEST_TAG_VERYLONG);
    requireDevice();
    struct CpuDifference
    {
        size_t elements = 0;
        size_t different = 0;
        double maxAbs = 0.;
    };
    std::map<std::pair<int, int>, CpuDifference> cpuDifferences;
    uint64 seed = 75001;
    Mat matrix = Mat::eye(2, 3, CV_64F);
    matrix.at<double>(0, 1) = 0.2;
    matrix.at<double>(0, 2) = 0.5;
    matrix.at<double>(1, 2) = -0.5;
    for (bool useDefault : {false, true})
    {
        device::Stream stream(useDefault);
        for (int depth : {CV_8U, CV_16U, CV_32F})
            for (int channels : {1, 3, 4})
                for (int mode : {INTER_NEAREST, INTER_LINEAR, INTER_CUBIC, INTER_AREA})
                    for (int border : {BORDER_CONSTANT, BORDER_REPLICATE, BORDER_REFLECT,
                                       BORDER_WRAP, BORDER_REFLECT_101})
                        for (int inverse : {0, int(WARP_INVERSE_MAP)})
                        {
                            SCOPED_TRACE(
                                cv::format("depth=%d cn=%d mode=%d border=%d inverse=%d default=%d",
                                           depth, channels, mode, border, inverse, useDefault));
                            const Mat host =
                                randomImage(Size(17, 13), CV_MAKETYPE(depth, channels), seed++);
                            const Scalar value(0.5, 11, 23, 47);
                            const Size outputSize(19, 11);
                            const Mat ref = fixedWarpReference(host, matrix, outputSize,
                                                               mode | inverse, border, value);
                            Mat parent(host.size() + Size(9, 5), host.type(), Scalar::all(17));
                            host.copyTo(parent(Rect(Point(1, 2), host.size())));
                            device::Image sourceStorage;
                            sourceStorage.upload(parent);
                            device::Image src(sourceStorage, Rect(Point(1, 2), host.size()));
                            const Mat initial(ref.size() + Size(9, 7), host.type(),
                                              Scalar::all(37));
                            device::Image target;
                            target.upload(initial);
                            const Rect rect(Point(2, 3), ref.size());
                            device::Image dst(target, rect);
                            const auto address = dst.address();
                            device::warpAffine(src, dst, matrix, ref.size(), mode | inverse, border,
                                               value, stream);
                            stream.wait();
                            ASSERT_EQ(address, dst.address());
                            const Mat got = dst.download();
                            ASSERT_EQ(ref.size(), got.size());
                            ASSERT_EQ(ref.type(), got.type());
                            if (mode == INTER_NEAREST)
                            {
                                EXPECT_EQ(0., cv::norm(got, ref, NORM_INF));
                            }
                            else
                            {
                                for (int y = 0; y < got.rows; ++y)
                                    for (int x = 0; x < got.cols * channels; ++x)
                                    {
                                        if (depth == CV_8U)
                                            EXPECT_EQ(ref.ptr<uchar>(y)[x], got.ptr<uchar>(y)[x]);
                                        else if (depth == CV_16U)
                                            EXPECT_LE(std::abs(int(ref.ptr<ushort>(y)[x]) -
                                                               got.ptr<ushort>(y)[x]),
                                                      1);
                                        else
                                            EXPECT_LE(std::abs(double(ref.ptr<float>(y)[x]) -
                                                               got.ptr<float>(y)[x]),
                                                      warpF32Tolerance(ref.ptr<float>(y)[x]));
                                    }
                            }
                            EXPECT_TRUE(guardsEqual(initial, target.download(), rect));

                            const Mat linkedCpu = warpReference(host, matrix, outputSize,
                                                                mode | inverse, border, value);
                            Mat different;
                            cv::compare(got, linkedCpu, different, CMP_NE);
                            auto &stats = cpuDifferences[{depth, mode}];
                            stats.elements += got.total() * channels;
                            stats.different += cv::countNonZero(different.reshape(1));
                            stats.maxAbs = std::max(stats.maxAbs, cv::norm(got, linkedCpu, NORM_INF));
                        }
    }
    for (const auto &entry : cpuDifferences)
    {
        const auto &stats = entry.second;
        const String key = cv::format("linked_cpu_depth_%d_mode_%d", entry.first.first,
                                      entry.first.second);
        const String result = cv::format("different_elements=%zu total_elements=%zu max_abs_diff=%.9g",
                                         stats.different, stats.elements, stats.maxAbs);
        RecordProperty(key.c_str(), result.c_str());
        printf("warpAffine %s %s\n", key.c_str(), result.c_str());
    }
}

TEST(Triton_Common, RejectionsPreserveExistingOutput)
{
    requireDevice();
    device::Stream stream;
    const Mat host(24, 32, CV_8UC3, Scalar(11, 23, 47));
    device::Image src;
    src.upload(host);
    const Mat old(7, 9, CV_8UC1, Scalar(63));
    device::Image dst;
    dst.upload(old);
    const auto address = dst.address();
    EXPECT_THROW(device::resize(src, dst, Size(16, 12), 0, 0, INTER_LANCZOS4, stream),
                 cv::Exception);
    EXPECT_THROW(device::resize(src, dst, Size(), std::numeric_limits<double>::infinity(), 1.0,
                                INTER_LINEAR, stream),
                 cv::Exception);
    EXPECT_THROW(device::resize(src, dst, Size(), 1e100, 1e100, INTER_LINEAR, stream),
                 cv::Exception);
    EXPECT_THROW(device::cvtColor(src, dst, COLOR_HSV2BGR, stream), cv::Exception);
    const Mat identity = Mat::eye(2, 3, CV_64F);
    EXPECT_THROW(device::warpAffine(src, dst, identity, Size(16, 12), INTER_CUBIC,
                                    BORDER_TRANSPARENT, Scalar(), stream),
                 cv::Exception);
    EXPECT_THROW(device::warpAffine(src, dst, identity, Size(16, 12), INTER_LINEAR | (1 << 12),
                                    BORDER_CONSTANT, Scalar(), stream),
                 cv::Exception);
    Mat invalid = identity.clone();
    invalid.at<double>(0, 0) = std::numeric_limits<double>::infinity();
    EXPECT_THROW(device::warpAffine(src, dst, invalid, Size(16, 12), INTER_LINEAR, BORDER_CONSTANT,
                                    Scalar(), stream),
                 cv::Exception);
    invalid.at<double>(0, 0) = 1e100;
    EXPECT_THROW(device::warpAffine(src, dst, invalid, Size(16, 12),
                                    INTER_LINEAR | WARP_INVERSE_MAP, BORDER_CONSTANT, Scalar(),
                                    stream),
                 cv::Exception);
    EXPECT_THROW(device::warpAffine(src, dst, identity, Size(16, 12), INTER_LINEAR, BORDER_CONSTANT,
                                    Scalar(std::numeric_limits<double>::quiet_NaN()), stream),
                 cv::Exception);
    EXPECT_EQ(address, dst.address());
    EXPECT_EQ(0, cv::norm(old, dst.download(), NORM_INF));
    EXPECT_THROW(device::resize(src, src, Size(16, 12), 0, 0, INTER_LINEAR, stream), cv::Exception);
    EXPECT_THROW(device::cvtColor(src, src, COLOR_BGR2GRAY, stream), cv::Exception);
    EXPECT_THROW(device::warpAffine(src, src, identity, Size(16, 12), INTER_LINEAR, BORDER_CONSTANT,
                                    Scalar(), stream),
                 cv::Exception);
    EXPECT_EQ(0, cv::norm(host, src.download(), NORM_INF));
    // Explicit dsize wins: ignored fx/fy must not influence either validation or numerics.
    device::resize(src, dst, Size(16, 12), std::numeric_limits<double>::quiet_NaN(),
                   std::numeric_limits<double>::infinity(), INTER_LINEAR, stream);
    stream.wait();
    EXPECT_TRUE(meetsContract(dst.download(), oracle(host, Size(16, 12), 0, 0, INTER_LINEAR),
                              INTER_LINEAR));
}

TEST(Triton_Common, InvalidDepthAndOffsetOverlapPreserveOutput)
{
    requireDevice();
    device::Stream stream;
    const Mat identity = Mat::eye(2, 3, CV_64F);
    const Mat initial(7, 9, CV_8UC1, Scalar(63));
    device::Image output;
    output.upload(initial);
    const auto address = output.address();
    for (int depth : {CV_16S, CV_64F})
    {
        device::Image source;
        source.upload(Mat(24, 32, CV_MAKETYPE(depth, 3), Scalar::all(11)));
        EXPECT_THROW(device::resize(source, output, Size(16, 12), 0, 0, INTER_LINEAR, stream),
                     cv::Exception);
        EXPECT_THROW(device::cvtColor(source, output, COLOR_BGR2GRAY, stream), cv::Exception);
        EXPECT_THROW(device::warpAffine(source, output, identity, Size(16, 12), INTER_LINEAR,
                                        BORDER_REPLICATE, Scalar(), stream),
                     cv::Exception);
        EXPECT_EQ(address, output.address());
        EXPECT_EQ(0, cv::norm(initial, output.download(), NORM_INF));
    }
    const Mat parent(32, 48, CV_8UC3, Scalar(11, 23, 47));
    device::Image storage;
    storage.upload(parent);
    device::Image source(storage, Rect(1, 1, 32, 24)), overlapping(storage, Rect(2, 2, 16, 12));
    const auto overlapAddress = overlapping.address();
    const Mat overlapInitial = overlapping.download();
    EXPECT_THROW(device::resize(source, overlapping, Size(15, 11), 0, 0, INTER_LINEAR, stream),
                 cv::Exception);
    EXPECT_THROW(device::cvtColor(source, overlapping, COLOR_BGR2GRAY, stream), cv::Exception);
    EXPECT_THROW(device::warpAffine(source, overlapping, identity, Size(15, 11), INTER_LINEAR,
                                    BORDER_REPLICATE, Scalar(), stream),
                 cv::Exception);
    EXPECT_EQ(overlapAddress, overlapping.address());
    EXPECT_EQ(0, cv::norm(overlapInitial, overlapping.download(), NORM_INF));
    EXPECT_EQ(0, cv::norm(parent, storage.download(), NORM_INF));
}

TEST(Triton_Common, ThreeOperatorPipelineOnCallerStream)
{
    requireDevice();
    device::Stream stream;
    const Mat host = randomImage(Size(64, 48), CV_8UC3, 76001);
    const Mat identity = Mat::eye(2, 3, CV_64F);
    device::Image src;
    src.upload(host);
    device::Image resized, gray, warped;
    device::resize(src, resized, Size(32, 24), 0, 0, INTER_LINEAR, stream);
    device::cvtColor(resized, gray, COLOR_BGR2GRAY, stream);
    device::warpAffine(gray, warped, identity, Size(32, 24), INTER_NEAREST, BORDER_REPLICATE,
                       Scalar(), stream);
    stream.wait();
    EXPECT_EQ(0, cv::norm(warped.download(),
                          cpuCvt(oracle(host, Size(32, 24), 0, 0, INTER_LINEAR), COLOR_BGR2GRAY),
                          NORM_INF));
}
TEST(Triton_Common, CrossStreamProducerConsumer)
{
    requireDevice();
    device::Stream producer, consumer;
    const Mat host = randomImage(Size(96, 64), CV_8UC3, 77001);
    const Mat identity = Mat::eye(2, 3, CV_64F);
    device::Image src;
    src.upload(host);
    device::Image small, gray, output;
    // Preallocate and warm all keys outside the ordering-sensitive interval: module loading
    // may synchronize a context, which would hide a missing producer/consumer dependency.
    device::resize(src, small, Size(63, 47), 0, 0, INTER_AREA, producer);
    producer.wait();
    device::cvtColor(small, gray, COLOR_BGR2GRAY, consumer);
    consumer.wait();
    device::warpAffine(gray, output, identity, Size(63, 47), INTER_NEAREST, BORDER_REPLICATE,
                       Scalar(), consumer);
    consumer.wait();
    const Mat changed = randomImage(host.size(), host.type(), 77002);
    src.upload(changed);
    device::resize(src, small, Size(63, 47), 0, 0, INTER_AREA, producer);
    consumer.waitFor(producer);
    device::cvtColor(small, gray, COLOR_BGR2GRAY, consumer);
    device::warpAffine(gray, output, identity, Size(63, 47), INTER_NEAREST, BORDER_REPLICATE,
                       Scalar(), consumer);
    consumer.wait();
    EXPECT_EQ(0, cv::norm(output.download(),
                          cpuCvt(oracle(changed, Size(63, 47), 0, 0, INTER_AREA), COLOR_BGR2GRAY),
                          NORM_INF));
}

}
}
