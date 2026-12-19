/*M///////////////////////////////////////////////////////////////////////////////////////
//
//  IMPORTANT: READ BEFORE DOWNLOADING, COPYING, INSTALLING OR USING.
//
//  By downloading, copying, installing or using the software you agree to this license.
//  If you do not agree to this license, do not download, install,
//  copy or use the software.
//
//
//                           License Agreement
//                For Open Source Computer Vision Library
//
// Copyright (C) 2000-2008, Intel Corporation, all rights reserved.
// Copyright (C) 2009, Willow Garage Inc., all rights reserved.
// Third party copyrights are property of their respective owners.
//
// Redistribution and use in source and binary forms, with or without modification,
// are permitted provided that the following conditions are met:
//
//   * Redistribution's of source code must retain the above copyright notice,
//     this list of conditions and the following disclaimer.
//
//   * Redistribution's in binary form must reproduce the above copyright notice,
//     this list of conditions and the following disclaimer in the documentation
//     and/or other materials provided with the distribution.
//
//   * The name of the copyright holders may not be used to endorse or promote products
//     derived from this software without specific prior written permission.
//
// This software is provided by the copyright holders and contributors "as is" and
// any express or implied warranties, including, but not limited to, the implied
// warranties of merchantability and fitness for a particular purpose are disclaimed.
// In no event shall the Intel Corporation or contributors be liable for any direct,
// indirect, incidental, special, exemplary, or consequential damages
// (including, but not limited to, procurement of substitute goods or services;
// loss of use, data, or profits; or business interruption) however caused
// and on any theory of liability, whether in contract, strict liability,
// or tort (including negligence or otherwise) arising in any way out of
// the use of this software, even if advised of the possibility of such damage.
//
//M*/

#include "test_precomp.hpp"

#ifdef HAVE_CUDA

#ifdef HAVE_CUBLAS
#  include <cuda_runtime.h>
#  if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
#    include <cuda.h>
#  endif
#  include <atomic>
#  include <chrono>
#  include <cstring>
#  include <memory>
#  include <string>
#  include <thread>
#  include <vector>
#  include "opencv2/core/cuda_stream_accessor.hpp"
#endif

namespace opencv_test { namespace {

//////////////////////////////////////////////////////////////////////////////
// GEMM

#ifdef HAVE_CUBLAS

CV_FLAGS(GemmFlags, 0, cv::GEMM_1_T, cv::GEMM_2_T, cv::GEMM_3_T);
#define ALL_GEMM_FLAGS testing::Values(GemmFlags(0), GemmFlags(cv::GEMM_1_T), GemmFlags(cv::GEMM_2_T), GemmFlags(cv::GEMM_3_T), GemmFlags(cv::GEMM_1_T | cv::GEMM_2_T), GemmFlags(cv::GEMM_1_T | cv::GEMM_3_T), GemmFlags(cv::GEMM_1_T | cv::GEMM_2_T | cv::GEMM_3_T))

PARAM_TEST_CASE(GEMM, cv::cuda::DeviceInfo, cv::Size, MatType, GemmFlags, UseRoi)
{
    cv::cuda::DeviceInfo devInfo;
    cv::Size size;
    int type;
    int flags;
    bool useRoi;

    virtual void SetUp()
    {
        devInfo = GET_PARAM(0);
        size = GET_PARAM(1);
        type = GET_PARAM(2);
        flags = GET_PARAM(3);
        useRoi = GET_PARAM(4);

        cv::cuda::setDevice(devInfo.deviceID());
    }
};

CUDA_TEST_P(GEMM, Accuracy)
{
    cv::Mat src1 = randomMat(size, type, -10.0, 10.0);
    cv::Mat src2 = randomMat(size, type, -10.0, 10.0);
    cv::Mat src3 = randomMat(size, type, -10.0, 10.0);
    double alpha = randomDouble(-10.0, 10.0);
    double beta = randomDouble(-10.0, 10.0);

    if (CV_MAT_DEPTH(type) == CV_64F && !supportFeature(devInfo, cv::cuda::NATIVE_DOUBLE))
    {
        try
        {
            cv::cuda::GpuMat dst;
            cv::cuda::gemm(loadMat(src1), loadMat(src2), alpha, loadMat(src3), beta, dst, flags);
        }
        catch (const cv::Exception& e)
        {
            ASSERT_EQ(cv::Error::StsUnsupportedFormat, e.code);
        }
    }
    else if (type == CV_64FC2 && flags != 0)
    {
        try
        {
            cv::cuda::GpuMat dst;
            cv::cuda::gemm(loadMat(src1), loadMat(src2), alpha, loadMat(src3), beta, dst, flags);
        }
        catch (const cv::Exception& e)
        {
            ASSERT_EQ(cv::Error::StsNotImplemented, e.code);
        }
    }
    else
    {
        cv::cuda::GpuMat dst = createMat(size, type, useRoi);
        cv::cuda::gemm(loadMat(src1, useRoi), loadMat(src2, useRoi), alpha, loadMat(src3, useRoi), beta, dst, flags);

        cv::Mat dst_gold;
        cv::gemm(src1, src2, alpha, src3, beta, dst_gold, flags);

        EXPECT_MAT_NEAR(dst_gold, dst, CV_MAT_DEPTH(type) == CV_32F ? 1e-1 : 1e-10);
    }
}

INSTANTIATE_TEST_CASE_P(CUDA_Arithm, GEMM, testing::Combine(
    ALL_DEVICES,
    DIFFERENT_SIZES,
    testing::Values(MatType(CV_32FC1), MatType(CV_32FC2), MatType(CV_64FC1), MatType(CV_64FC2)),
    ALL_GEMM_FLAGS,
    WHOLE_SUBMAT));

struct GEMMPool : testing::TestWithParam<cv::cuda::DeviceInfo>
{
    cv::cuda::DeviceInfo devInfo;

    virtual void SetUp()
    {
        devInfo = GetParam();
        cv::cuda::setDevice(devInfo.deviceID());
    }
};

CUDA_TEST_P(GEMMPool, RepeatedCalls)
{
    const cv::Size sizes[] = { cv::Size(16, 16), cv::Size(64, 64), cv::Size(48, 32) };
    cv::cuda::Stream stream(static_cast<size_t>(cudaStreamNonBlocking));

    for (size_t s = 0; s < sizeof(sizes) / sizeof(sizes[0]); ++s)
    {
        const cv::Size sz = sizes[s];
        for (int iter = 0; iter < 8; ++iter)
        {
            SCOPED_TRACE(cv::format("size=%dx%d iter=%d", sz.width, sz.height, iter));
            cv::Mat src1 = randomMat(sz, CV_32FC1, -5.0, 5.0);
            cv::Mat src2 = randomMat(cv::Size(sz.height, sz.width), CV_32FC1, -5.0, 5.0);
            cv::Mat src3 = randomMat(cv::Size(sz.height, sz.height), CV_32FC1, -5.0, 5.0);
            const double alpha = 1.25;
            const double beta = -0.5;

            cv::Mat dst_gold;
            cv::gemm(src1, src2, alpha, src3, beta, dst_gold, 0);

            cv::cuda::GpuMat d_src1(src1), d_src2(src2), d_src3(src3), d_dst;
            if ((iter & 1) == 0)
            {
                cv::cuda::gemm(d_src1, d_src2, alpha, d_src3, beta, d_dst, 0);
            }
            else
            {
                cv::cuda::Stream::Null().waitForCompletion();
                cv::cuda::gemm(d_src1, d_src2, alpha, d_src3, beta, d_dst, 0, stream);
                stream.waitForCompletion();
            }

            EXPECT_MAT_NEAR(dst_gold, d_dst, 1e-1);
        }
    }
}

// cudaDeviceReset() leaves NPP unable to launch the kernels it loaded before the reset
// (NPP_CUDA_KERNEL_EXECUTION_ERROR), so this test would break NPP-based tests that run after it in the same
// process. Run it on its own: --gtest_also_run_disabled_tests --gtest_filter=*GEMMPool.DISABLED_ResetDeviceRecovery*
CUDA_TEST_P(GEMMPool, DISABLED_ResetDeviceRecovery)
{
    const cv::Size size(64, 64);
    cv::Mat src1 = randomMat(size, CV_32FC1, -5.0, 5.0);
    cv::Mat src2 = randomMat(size, CV_32FC1, -5.0, 5.0);
    cv::Mat src3 = randomMat(size, CV_32FC1, -5.0, 5.0);
    cv::Mat dst_gold;
    cv::gemm(src1, src2, 1.5, src3, 0.5, dst_gold, 0);

    // Populate the cuBLAS handle pool in the initial context, then release all GPU resources before reset.
    {
        cv::cuda::GpuMat d_src1(src1), d_src2(src2), d_src3(src3), d_dst;
        cv::cuda::gemm(d_src1, d_src2, 1.5, d_src3, 0.5, d_dst, 0);
        EXPECT_MAT_NEAR(dst_gold, d_dst, 1e-1);
    }

    for (int round = 0; round < 2; ++round)
    {
        cv::cuda::resetDevice();
        cv::cuda::setDevice(devInfo.deviceID());

        // Allocate intervening GpuMats right after reset to exercise virtual-address reuse (zero-ABA).
        cv::cuda::GpuMat d_va_probe1(1, 1, CV_8UC1, cv::Scalar::all(1));
        cv::cuda::GpuMat d_va_probe2(1, 256, CV_8UC1, cv::Scalar::all(2));
        CV_UNUSED(d_va_probe1);
        CV_UNUSED(d_va_probe2);

        cv::cuda::GpuMat d_src1(src1), d_src2(src2), d_src3(src3), d_dst;
        if (round == 0)
        {
            cv::cuda::gemm(d_src1, d_src2, 1.5, d_src3, 0.5, d_dst, 0);
        }
        else
        {
            cv::cuda::Stream::Null().waitForCompletion();
            cv::cuda::Stream stream(static_cast<size_t>(cudaStreamNonBlocking));
            cv::cuda::gemm(d_src1, d_src2, 1.5, d_src3, 0.5, d_dst, 0, stream);
            stream.waitForCompletion();
        }
        EXPECT_MAT_NEAR(dst_gold, d_dst, 1e-1);
    }
}

CUDA_TEST_P(GEMMPool, ConcurrentStreams)
{
    const int devId = devInfo.deviceID();
    const cv::Size size(128, 128);
    const int kThreads = 2;
    const int kStreamsPerThread = 2;
    const int kIters = 8;

    // Pre-generate all host matrices and CPU gold outputs on the main thread (test RNG is not thread-safe).
    std::vector<cv::Mat> srcs1(kThreads * kStreamsPerThread);
    std::vector<cv::Mat> srcs2(kThreads * kStreamsPerThread);
    std::vector<cv::Mat> srcs3(kThreads * kStreamsPerThread);
    std::vector<cv::Mat> golds(kThreads * kStreamsPerThread);
    for (int idx = 0; idx < kThreads * kStreamsPerThread; ++idx)
    {
        srcs1[idx] = randomMat(size, CV_32FC1, -4.0, 4.0);
        srcs2[idx] = randomMat(size, CV_32FC1, -4.0, 4.0);
        srcs3[idx] = randomMat(size, CV_32FC1, -4.0, 4.0);
        cv::gemm(srcs1[idx], srcs2[idx], 1.0, srcs3[idx], 0.5, golds[idx], 0);
    }

    // Stream-ordering check on a non-blocking stream: verifies cuBLAS binds to the passed stream.
    {
        const cv::Size orderSize(256, 256);
        cv::Mat a = randomMat(orderSize, CV_32FC1, -4.0, 4.0);
        cv::Mat b = randomMat(orderSize, CV_32FC1, -4.0, 4.0);
        cv::Mat c = randomMat(orderSize, CV_32FC1, -4.0, 4.0);
        cv::Mat gold;
        cv::gemm(a, b, 1.0, c, 0.5, gold, 0);

        cv::cuda::GpuMat d_a(a), d_b(b), d_c(c), d_out(orderSize, CV_32FC1);
        cv::cuda::Stream::Null().waitForCompletion();
        cv::cuda::HostMem h_out(orderSize, CV_32FC1, cv::cuda::HostMem::PAGE_LOCKED);
        cv::cuda::Stream stream(static_cast<size_t>(cudaStreamNonBlocking));
        d_out.setTo(cv::Scalar::all(-1.0), stream);
        cv::cuda::gemm(d_a, d_b, 1.0, d_c, 0.5, d_out, 0, stream);
        d_out.download(h_out, stream);
        d_a.setTo(cv::Scalar::all(0.0), stream);
        stream.waitForCompletion();
        EXPECT_MAT_NEAR(gold, h_out.createMatHeader(), 1e-1);
    }

    std::vector<cv::Mat> outputs(kThreads * kStreamsPerThread * kIters);
    std::vector<std::string> errors(kThreads);
    std::vector<std::thread> workers;
    workers.reserve(kThreads);

    for (int t = 0; t < kThreads; ++t)
    {
        workers.push_back(std::thread([&, t]() {
            try
            {
                cv::cuda::setDevice(devId);
                cv::cuda::Stream streams[kStreamsPerThread] = {
                    cv::cuda::Stream(static_cast<size_t>(cudaStreamNonBlocking)),
                    cv::cuda::Stream(static_cast<size_t>(cudaStreamNonBlocking))
                };

                std::vector<cv::cuda::GpuMat> d_s1(kStreamsPerThread), d_s2(kStreamsPerThread), d_s3(kStreamsPerThread);
                std::vector<cv::cuda::GpuMat> d_out(kStreamsPerThread * kIters);
                for (int s = 0; s < kStreamsPerThread; ++s)
                {
                    const int base = t * kStreamsPerThread + s;
                    d_s1[s].upload(srcs1[base], streams[s]);
                    d_s2[s].upload(srcs2[base], streams[s]);
                    d_s3[s].upload(srcs3[base], streams[s]);
                    for (int iter = 0; iter < kIters; ++iter)
                        d_out[s * kIters + iter].create(size, CV_32FC1);
                }

                for (int iter = 0; iter < kIters; ++iter)
                {
                    for (int s = 0; s < kStreamsPerThread; ++s)
                    {
                        cv::cuda::gemm(d_s1[s], d_s2[s], 1.0, d_s3[s], 0.5,
                                       d_out[s * kIters + iter], 0, streams[s]);
                    }
                }

                for (int s = 0; s < kStreamsPerThread; ++s)
                {
                    streams[s].waitForCompletion();
                    for (int iter = 0; iter < kIters; ++iter)
                    {
                        const int outIdx = (t * kStreamsPerThread + s) * kIters + iter;
                        d_out[s * kIters + iter].download(outputs[outIdx]);
                    }
                }
            }
            catch (const std::exception& e)
            {
                errors[t] = e.what();
            }
        }));
    }

    for (size_t t = 0; t < workers.size(); ++t)
        workers[t].join();

    for (int t = 0; t < kThreads; ++t)
        ASSERT_TRUE(errors[t].empty()) << "Worker " << t << " failed: " << errors[t];

    for (int idx = 0; idx < kThreads * kStreamsPerThread; ++idx)
    {
        for (int iter = 0; iter < kIters; ++iter)
            EXPECT_MAT_NEAR(golds[idx], outputs[idx * kIters + iter], 1e-1);
    }
}

CUDA_TEST_P(GEMMPool, PoolCapOverflow)
{
    const int kStreams = 24; // > kMaxHandlesPerCtx (16) to exercise retiring list and async reaping
    const cv::Size size(256, 256);

    cv::Mat src1 = randomMat(size, CV_32FC1, -3.0, 3.0);
    cv::Mat src2 = randomMat(size, CV_32FC1, -3.0, 3.0);
    cv::Mat src3 = randomMat(size, CV_32FC1, -3.0, 3.0);
    cv::Mat dst_gold;
    cv::gemm(src1, src2, 1.0, src3, 1.0, dst_gold, 0);

    cv::cuda::GpuMat d_src1(src1), d_src2(src2), d_src3(src3);
    cv::cuda::Stream::Null().waitForCompletion();
    std::vector<cv::cuda::Stream> streams;
    streams.reserve(kStreams);
    std::vector<cv::cuda::GpuMat> d_dsts(kStreams);
    for (int i = 0; i < kStreams; ++i)
    {
        streams.push_back(cv::cuda::Stream(static_cast<size_t>(cudaStreamNonBlocking)));
        d_dsts[i].create(size, CV_32FC1);
    }

    // Launch >16 concurrent GEMMs back-to-back with zero intervening cudaMalloc syncs.
    for (int i = 0; i < kStreams; ++i)
        cv::cuda::gemm(d_src1, d_src2, 1.0, d_src3, 1.0, d_dsts[i], 0, streams[i]);

    for (int i = 0; i < kStreams; ++i)
    {
        streams[i].waitForCompletion();
        EXPECT_MAT_NEAR(dst_gold, d_dsts[i], 1e-1);
    }

    // Trigger follow-up calls so completed retired handles are reaped asynchronously without blocking.
    for (int i = 0; i < 4; ++i)
    {
        cv::cuda::GpuMat d_after(size, CV_32FC1);
        cv::cuda::gemm(d_src1, d_src2, 1.0, d_src3, 1.0, d_after, 0, streams[i]);
        streams[i].waitForCompletion();
        EXPECT_MAT_NEAR(dst_gold, d_after, 1e-1);
    }
}

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
struct StreamHold
{
    std::atomic<bool> release;
    std::chrono::steady_clock::time_point deadline;
    StreamHold() : release(false) {}
};

static void CUDART_CB holdStream(void* arg)
{
    // the deadline turns a GEMM that waits for the held stream into a test failure instead of a hang
    const StreamHold* hold = static_cast<const StreamHold*>(arg);
    while (!hold->release.load() && std::chrono::steady_clock::now() < hold->deadline)
        std::this_thread::yield();
}

// A pooled handle must run on the caller's stream: while a host function holds that stream, the GEMM must
// not have written anything, even once all work on the legacy default stream is done.
CUDA_TEST_P(GEMMPool, RunsOnCallerStream)
{
    int driverVer = 0;
    if (cudaDriverGetVersion(&driverVer) != cudaSuccess || driverVer < 12000)
        throw SkipTestException("cuBLAS handle pooling requires CUDA driver >= 12.0");

    const cv::Size size(64, 64);
    cv::Mat src1 = randomMat(size, CV_32FC1, -5.0, 5.0);
    cv::Mat src2 = randomMat(size, CV_32FC1, -5.0, 5.0);
    cv::Mat src3 = randomMat(size, CV_32FC1, -5.0, 5.0);
    cv::Mat dst_gold;
    cv::gemm(src1, src2, 1.0, src3, 0.5, dst_gold, 0);

    cv::cuda::GpuMat d_src1(src1), d_src2(src2), d_src3(src3);
    cv::cuda::GpuMat d_dst(size, CV_32FC1, cv::Scalar::all(0));
    {
        // leaves a pooled handle last used on the default stream
        cv::cuda::GpuMat d_warm;
        cv::cuda::gemm(d_src1, d_src2, 1.0, d_src3, 0.5, d_warm, 0);
    }

    cv::cuda::Stream stream(static_cast<size_t>(cudaStreamNonBlocking));
    std::shared_ptr<StreamHold> hold = std::make_shared<StreamHold>();
    hold->deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    struct HoldGuard
    {
        std::shared_ptr<StreamHold> hold;
        cv::cuda::Stream& stream;
        bool launched;
        ~HoldGuard()
        {
            hold->release.store(true);
            if (launched)
                stream.waitForCompletion();
        }
    } guard{ hold, stream, false };

    ASSERT_EQ(cudaSuccess, cudaLaunchHostFunc(cv::cuda::StreamAccessor::getStream(stream), holdStream, hold.get()));
    guard.launched = true;
    cv::cuda::gemm(d_src1, d_src2, 1.0, d_src3, 0.5, d_dst, 0, stream);

    EXPECT_EQ(cudaSuccess, cudaStreamSynchronize(cudaStreamLegacy));
    cv::cuda::Stream probe(static_cast<size_t>(cudaStreamNonBlocking));
    cv::Mat early;
    d_dst.download(early, probe);
    probe.waitForCompletion();

    hold->release.store(true);
    stream.waitForCompletion();
    guard.launched = false;
    EXPECT_EQ(0, cv::countNonZero(early)) << "the GEMM wrote its output before its stream was released";
    EXPECT_MAT_NEAR(dst_gold, d_dst, 1e-1);
}
#endif // CUDART_VERSION >= 12000

// Without a stream the call must return with the result ready, as before the pool (cublasDestroy_v2 synchronized)
// and as the other CUDA functions do on the default stream.
CUDA_TEST_P(GEMMPool, DefaultStreamWaits)
{
    const int matType = supportFeature(devInfo, cv::cuda::NATIVE_DOUBLE) ? CV_64FC1 : CV_32FC1;
    const cv::Size size(2048, 2048);
    const cv::cuda::GpuMat d_src1(size, matType, cv::Scalar::all(1.0));
    const cv::cuda::GpuMat d_src2(size, matType, cv::Scalar::all(2.0));
    const cv::cuda::GpuMat d_src3(size, matType, cv::Scalar::all(3.0));
    cv::cuda::GpuMat d_dst;

    cv::cuda::gemm(d_src1, d_src2, 1.0, d_src3, 1.0, d_dst, 0);
    EXPECT_EQ(cudaSuccess, cudaStreamQuery(cv::cuda::StreamAccessor::getStream(cv::cuda::Stream::Null())));
}

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
// Exercises multi-context isolation and destroyed-context recovery in CI without calling cudaDeviceReset()
// (which would poison NPP for subsequent tests in the same process).
CUDA_TEST_P(GEMMPool, SecondaryContextIsolation)
{
    auto loadDriverFn = [](const char* name, unsigned int minVer) -> void* {
        void* fn = nullptr;
        cudaDriverEntryPointQueryResult st = cudaDriverEntryPointSymbolNotFound;
#if CUDART_VERSION >= 12050
        if (cudaGetDriverEntryPointByVersion(name, &fn, minVer, cudaEnableDefault, &st) != cudaSuccess ||
            st != cudaDriverEntryPointSuccess)
#else
        CV_UNUSED(minVer);
        if (cudaGetDriverEntryPoint(name, &fn, cudaEnableDefault, &st) != cudaSuccess ||
            st != cudaDriverEntryPointSuccess)
#endif
        {
            (void)cudaGetLastError();
            return nullptr;
        }
        return fn;
    };

    typedef CUresult (CUDAAPI *CuCtxCreateFn)(CUcontext*, unsigned int, CUdevice);
    typedef CUresult (CUDAAPI *CuCtxDestroyFn)(CUcontext);
    typedef CUresult (CUDAAPI *CuCtxGetCurrentFn)(CUcontext*);
    typedef CUresult (CUDAAPI *CuCtxSetCurrentFn)(CUcontext);

    CuCtxCreateFn pCreate = nullptr;
    CuCtxDestroyFn pDestroy = nullptr;
    CuCtxGetCurrentFn pGetCur = nullptr;
    CuCtxSetCurrentFn pSetCur = nullptr;
    if (void* fn = loadDriverFn("cuCtxCreate", 3020u)) std::memcpy(&pCreate, &fn, sizeof(pCreate));
    if (void* fn = loadDriverFn("cuCtxDestroy", 4000u)) std::memcpy(&pDestroy, &fn, sizeof(pDestroy));
    if (void* fn = loadDriverFn("cuCtxGetCurrent", 4000u)) std::memcpy(&pGetCur, &fn, sizeof(pGetCur));
    if (void* fn = loadDriverFn("cuCtxSetCurrent", 4000u)) std::memcpy(&pSetCur, &fn, sizeof(pSetCur));
    if (!pCreate || !pDestroy || !pGetCur || !pSetCur)
        throw SkipTestException("CUDA driver context APIs unavailable");

    const cv::Size size(64, 64);
    cv::Mat src1 = randomMat(size, CV_32FC1, -4.0, 4.0);
    cv::Mat src2 = randomMat(size, CV_32FC1, -4.0, 4.0);
    cv::Mat src3 = randomMat(size, CV_32FC1, -4.0, 4.0);
    cv::Mat dst_gold;
    cv::gemm(src1, src2, 1.25, src3, -0.5, dst_gold, 0);

    // Capture primary context before creating secondary contexts (ensure runtime has bound primaryCtx)
    CUcontext primaryCtx = nullptr;
    ASSERT_EQ(cudaSuccess, cudaFree(nullptr));
    ASSERT_EQ(CUDA_SUCCESS, pGetCur(&primaryCtx));
    ASSERT_NE(nullptr, primaryCtx);

    // Create, use (default + non-blocking streams), and destroy two distinct secondary contexts
    // BEFORE warming primaryCtx so a handle created in a destroyed secondary context would poison
    // primaryCtx if the pool failed to key by context ID.
    for (int round = 0; round < 2; ++round)
    {
        CUcontext secCtx = nullptr;
        ASSERT_EQ(CUDA_SUCCESS, pCreate(&secCtx, 0u, static_cast<CUdevice>(devInfo.deviceID())));
        struct CtxGuard
        {
            CuCtxSetCurrentFn setCur;
            CuCtxDestroyFn destroy;
            CUcontext primary;
            CUcontext sec;
            ~CtxGuard()
            {
                if (setCur && primary) (void)setCur(primary);
                if (destroy && sec) (void)destroy(sec);
            }
        } ctxGuard{ pSetCur, pDestroy, primaryCtx, secCtx };

        {
            cv::cuda::Stream secStream(static_cast<size_t>(cudaStreamNonBlocking));
            cv::cuda::GpuMat d1(src1), d2(src2), d3(src3), dd1, dd2;
            cv::cuda::gemm(d1, d2, 1.25, d3, -0.5, dd1, 0);
            cv::cuda::gemm(d1, d2, 1.25, d3, -0.5, dd2, 0, secStream);
            secStream.waitForCompletion();
            EXPECT_MAT_NEAR(dst_gold, dd1, 1e-1);
            EXPECT_MAT_NEAR(dst_gold, dd2, 1e-1);
        }
    }

    // Primary context pool must work cleanly after secondary contexts were destroyed
    {
        cv::cuda::Stream primaryStream(static_cast<size_t>(cudaStreamNonBlocking));
        cv::cuda::GpuMat d1(src1), d2(src2), d3(src3), dd1, dd2;
        cv::cuda::gemm(d1, d2, 1.25, d3, -0.5, dd1, 0);
        cv::cuda::gemm(d1, d2, 1.25, d3, -0.5, dd2, 0, primaryStream);
        primaryStream.waitForCompletion();
        EXPECT_MAT_NEAR(dst_gold, dd1, 1e-1);
        EXPECT_MAT_NEAR(dst_gold, dd2, 1e-1);
    }
}
#endif // CUDART_VERSION >= 12000

INSTANTIATE_TEST_CASE_P(CUDA_Arithm, GEMMPool, ALL_DEVICES);

////////////////////////////////////////////////////////////////////////////
// MulSpectrums

CV_FLAGS(DftFlags, 0, cv::DFT_INVERSE, cv::DFT_SCALE, cv::DFT_ROWS, cv::DFT_COMPLEX_OUTPUT, cv::DFT_REAL_OUTPUT)

PARAM_TEST_CASE(MulSpectrums, cv::cuda::DeviceInfo, cv::Size, DftFlags)
{
    cv::cuda::DeviceInfo devInfo;
    cv::Size size;
    int flag;

    cv::Mat a, b;

    virtual void SetUp()
    {
        devInfo = GET_PARAM(0);
        size = GET_PARAM(1);
        flag = GET_PARAM(2);

        cv::cuda::setDevice(devInfo.deviceID());

        a = randomMat(size, CV_32FC2);
        b = randomMat(size, CV_32FC2);
    }
};

CUDA_TEST_P(MulSpectrums, Simple)
{
    cv::cuda::GpuMat c;
    cv::cuda::mulSpectrums(loadMat(a), loadMat(b), c, flag, false);

    cv::Mat c_gold;
    cv::mulSpectrums(a, b, c_gold, flag, false);

    EXPECT_MAT_NEAR(c_gold, c, 1e-2);
}

CUDA_TEST_P(MulSpectrums, Scaled)
{
    float scale = 1.f / size.area();

    cv::cuda::GpuMat c;
    cv::cuda::mulAndScaleSpectrums(loadMat(a), loadMat(b), c, flag, scale, false);

    cv::Mat c_gold;
    cv::mulSpectrums(a, b, c_gold, flag, false);
    c_gold.convertTo(c_gold, c_gold.type(), scale);

    EXPECT_MAT_NEAR(c_gold, c, 1e-2);
}

INSTANTIATE_TEST_CASE_P(CUDA_Arithm, MulSpectrums, testing::Combine(
    ALL_DEVICES,
    DIFFERENT_SIZES,
    testing::Values(DftFlags(0), DftFlags(cv::DFT_ROWS))));

////////////////////////////////////////////////////////////////////////////
// Dft

struct Dft : testing::TestWithParam<cv::cuda::DeviceInfo>
{
    cv::cuda::DeviceInfo devInfo;

    virtual void SetUp()
    {
        devInfo = GetParam();

        cv::cuda::setDevice(devInfo.deviceID());
    }
};

namespace
{
    void testC2C(const std::string& hint, int cols, int rows, int flags, bool inplace)
    {
        SCOPED_TRACE(hint);

        cv::Mat a = randomMat(cv::Size(cols, rows), CV_32FC2, 0.0, 10.0);

        cv::Mat b_gold;
        cv::dft(a, b_gold, flags);

        cv::cuda::GpuMat d_b;
        cv::cuda::GpuMat d_b_data;
        if (inplace)
        {
            d_b_data.create(1, a.size().area(), CV_32FC2);
            d_b = cv::cuda::GpuMat(a.rows, a.cols, CV_32FC2, d_b_data.ptr(), a.cols * d_b_data.elemSize());
        }
        cv::cuda::dft(loadMat(a), d_b, cv::Size(cols, rows), flags);

        EXPECT_TRUE(!inplace || d_b.ptr() == d_b_data.ptr());
        ASSERT_EQ(CV_32F, d_b.depth());
        ASSERT_EQ(2, d_b.channels());
        EXPECT_MAT_NEAR(b_gold, cv::Mat(d_b), rows * cols * 1e-4);
    }
}

CUDA_TEST_P(Dft, C2C)
{
    int cols = randomInt(2, 100);
    int rows = randomInt(2, 100);

    for (int i = 0; i < 2; ++i)
    {
        bool inplace = i != 0;

        testC2C("no flags", cols, rows, 0, inplace);
        testC2C("no flags 0 1", cols, rows + 1, 0, inplace);
        testC2C("no flags 1 0", cols, rows + 1, 0, inplace);
        testC2C("no flags 1 1", cols + 1, rows, 0, inplace);
        testC2C("DFT_INVERSE", cols, rows, cv::DFT_INVERSE, inplace);
        testC2C("DFT_ROWS", cols, rows, cv::DFT_ROWS, inplace);
        testC2C("single col", 1, rows, 0, inplace);
        testC2C("single row", cols, 1, 0, inplace);
        testC2C("single col inversed", 1, rows, cv::DFT_INVERSE, inplace);
        testC2C("single row inversed", cols, 1, cv::DFT_INVERSE, inplace);
        testC2C("single row DFT_ROWS", cols, 1, cv::DFT_ROWS, inplace);
        testC2C("size 1 2", 1, 2, 0, inplace);
        testC2C("size 2 1", 2, 1, 0, inplace);
    }
}

CUDA_TEST_P(Dft, Algorithm)
{
    int cols = randomInt(2, 100);
    int rows = randomInt(2, 100);

    int flags = 0 | DFT_COMPLEX_INPUT;
    cv::Ptr<cv::cuda::DFT> dft = cv::cuda::createDFT(cv::Size(cols, rows), flags);

    for (int i = 0; i < 5; ++i)
    {
        SCOPED_TRACE("dft algorithm");

        cv::Mat a = randomMat(cv::Size(cols, rows), CV_32FC2, 0.0, 10.0);

        cv::cuda::GpuMat d_b;
        cv::cuda::GpuMat d_b_data;
        dft->compute(loadMat(a), d_b);

        cv::Mat b_gold;
        cv::dft(a, b_gold, flags);

        ASSERT_EQ(CV_32F, d_b.depth());
        ASSERT_EQ(2, d_b.channels());
        EXPECT_MAT_NEAR(b_gold, cv::Mat(d_b), rows * cols * 1e-4);
    }
}

namespace
{
    void testR2CThenC2R(const std::string& hint, int cols, int rows, bool inplace)
    {
        SCOPED_TRACE(hint);

        cv::Mat a = randomMat(cv::Size(cols, rows), CV_32FC1, 0.0, 10.0);

        cv::cuda::GpuMat d_b, d_c;
        cv::cuda::GpuMat d_b_data, d_c_data;
        if (inplace)
        {
            if (a.cols == 1)
            {
                d_b_data.create(1, (a.rows / 2 + 1) * a.cols, CV_32FC2);
                d_b = cv::cuda::GpuMat(a.rows / 2 + 1, a.cols, CV_32FC2, d_b_data.ptr(), a.cols * d_b_data.elemSize());
            }
            else
            {
                d_b_data.create(1, a.rows * (a.cols / 2 + 1), CV_32FC2);
                d_b = cv::cuda::GpuMat(a.rows, a.cols / 2 + 1, CV_32FC2, d_b_data.ptr(), (a.cols / 2 + 1) * d_b_data.elemSize());
            }
            d_c_data.create(1, a.size().area(), CV_32F);
            d_c = cv::cuda::GpuMat(a.rows, a.cols, CV_32F, d_c_data.ptr(), a.cols * d_c_data.elemSize());
        }

        cv::cuda::dft(loadMat(a), d_b, cv::Size(cols, rows), 0);
        cv::cuda::dft(d_b, d_c, cv::Size(cols, rows), cv::DFT_REAL_OUTPUT | cv::DFT_SCALE);

        EXPECT_TRUE(!inplace || d_b.ptr() == d_b_data.ptr());
        EXPECT_TRUE(!inplace || d_c.ptr() == d_c_data.ptr());
        ASSERT_EQ(CV_32F, d_c.depth());
        ASSERT_EQ(1, d_c.channels());

        cv::Mat c(d_c);
        EXPECT_MAT_NEAR(a, c, rows * cols * 1e-5);
    }
}

CUDA_TEST_P(Dft, R2CThenC2R)
{
    int cols = randomInt(2, 100);
    int rows = randomInt(2, 100);

    testR2CThenC2R("sanity", cols, rows, false);
    testR2CThenC2R("sanity 0 1", cols, rows + 1, false);
    testR2CThenC2R("sanity 1 0", cols + 1, rows, false);
    testR2CThenC2R("sanity 1 1", cols + 1, rows + 1, false);
    testR2CThenC2R("single col", 1, rows, false);
    testR2CThenC2R("single col 1", 1, rows + 1, false);
    testR2CThenC2R("single row", cols, 1, false);
    testR2CThenC2R("single row 1", cols + 1, 1, false);

    testR2CThenC2R("sanity", cols, rows, true);
    testR2CThenC2R("sanity 0 1", cols, rows + 1, true);
    testR2CThenC2R("sanity 1 0", cols + 1, rows, true);
    testR2CThenC2R("sanity 1 1", cols + 1, rows + 1, true);
    testR2CThenC2R("single row", cols, 1, true);
    testR2CThenC2R("single row 1", cols + 1, 1, true);
}

INSTANTIATE_TEST_CASE_P(CUDA_Arithm, Dft, ALL_DEVICES);

////////////////////////////////////////////////////////
// Convolve

namespace
{
    void convolveDFT(const cv::Mat& A, const cv::Mat& B, cv::Mat& C, bool ccorr = false)
    {
        // reallocate the output array if needed
        C.create(std::abs(A.rows - B.rows) + 1, std::abs(A.cols - B.cols) + 1, A.type());
        cv::Size dftSize;

        // compute the size of DFT transform
        dftSize.width = cv::getOptimalDFTSize(A.cols + B.cols - 1);
        dftSize.height = cv::getOptimalDFTSize(A.rows + B.rows - 1);

        // allocate temporary buffers and initialize them with 0s
        cv::Mat tempA(dftSize, A.type(), cv::Scalar::all(0));
        cv::Mat tempB(dftSize, B.type(), cv::Scalar::all(0));

        // copy A and B to the top-left corners of tempA and tempB, respectively
        cv::Mat roiA(tempA, cv::Rect(0, 0, A.cols, A.rows));
        A.copyTo(roiA);
        cv::Mat roiB(tempB, cv::Rect(0, 0, B.cols, B.rows));
        B.copyTo(roiB);

        // now transform the padded A & B in-place;
        // use "nonzeroRows" hint for faster processing
        cv::dft(tempA, tempA, 0, A.rows);
        cv::dft(tempB, tempB, 0, B.rows);

        // multiply the spectrums;
        // the function handles packed spectrum representations well
        cv::mulSpectrums(tempA, tempB, tempA, 0, ccorr);

        // transform the product back from the frequency domain.
        // Even though all the result rows will be non-zero,
        // you need only the first C.rows of them, and thus you
        // pass nonzeroRows == C.rows
        cv::dft(tempA, tempA, cv::DFT_INVERSE + cv::DFT_SCALE, C.rows);

        // now copy the result back to C.
        tempA(cv::Rect(0, 0, C.cols, C.rows)).copyTo(C);
    }

    IMPLEMENT_PARAM_CLASS(KSize, int)
    IMPLEMENT_PARAM_CLASS(Ccorr, bool)
}

PARAM_TEST_CASE(Convolve, cv::cuda::DeviceInfo, cv::Size, KSize, Ccorr)
{
    cv::cuda::DeviceInfo devInfo;
    cv::Size size;
    int ksize;
    bool ccorr;

    virtual void SetUp()
    {
        devInfo = GET_PARAM(0);
        size = GET_PARAM(1);
        ksize = GET_PARAM(2);
        ccorr = GET_PARAM(3);

        cv::cuda::setDevice(devInfo.deviceID());
    }
};

CUDA_TEST_P(Convolve, Accuracy)
{
    cv::Mat src = randomMat(size, CV_32FC1, 0.0, 100.0);
    cv::Mat kernel = randomMat(cv::Size(ksize, ksize), CV_32FC1, 0.0, 1.0);

    cv::Ptr<cv::cuda::Convolution> conv = cv::cuda::createConvolution();

    cv::cuda::GpuMat dst;
    conv->convolve(loadMat(src), loadMat(kernel), dst, ccorr);

    cv::Mat dst_gold;
    convolveDFT(src, kernel, dst_gold, ccorr);

    EXPECT_MAT_NEAR(dst, dst_gold, 1e-1);
}

INSTANTIATE_TEST_CASE_P(CUDA_Arithm, Convolve, testing::Combine(
    ALL_DEVICES,
    DIFFERENT_SIZES,
    testing::Values(KSize(3), KSize(7), KSize(11), KSize(17), KSize(19), KSize(23), KSize(45)),
    testing::Values(Ccorr(false), Ccorr(true))));

#endif // HAVE_CUBLAS

}} // namespace

#endif // HAVE_CUDA
