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

#include <chrono>
#include <exception>
#include <thread>
#include <vector>

#include <cuda_runtime.h>

#include "opencv2/core/cuda.hpp"
#include "opencv2/core/cuda_stream_accessor.hpp"
#include "opencv2/ts/cuda_test.hpp"

namespace opencv_test { namespace {

struct Async : testing::TestWithParam<cv::cuda::DeviceInfo>
{
    cv::cuda::HostMem src;
    cv::cuda::GpuMat d_src;

    cv::cuda::HostMem dst;
    cv::cuda::GpuMat d_dst;

    virtual void SetUp()
    {
        cv::cuda::DeviceInfo devInfo = GetParam();
        cv::cuda::setDevice(devInfo.deviceID());

        src = cv::cuda::HostMem(cv::cuda::HostMem::PAGE_LOCKED);

        cv::Mat m = randomMat(cv::Size(128, 128), CV_8UC1);
        m.copyTo(src);
    }
};

void checkMemSet(int status, void* userData)
{
    ASSERT_EQ(cudaSuccess, status);

    Async* test = reinterpret_cast<Async*>(userData);

    cv::cuda::HostMem src = test->src;
    cv::cuda::HostMem dst = test->dst;

    cv::Mat dst_gold = cv::Mat::zeros(src.size(), src.type());

    ASSERT_MAT_NEAR(dst_gold, dst, 0);
}

CUDA_TEST_P(Async, MemSet)
{
    cv::cuda::Stream stream;

    d_dst.upload(src);

    d_dst.setTo(cv::Scalar::all(0), stream);
    d_dst.download(dst, stream);

    Async* test = this;
    stream.enqueueHostCallback(checkMemSet, test);

    stream.waitForCompletion();
}

void checkConvert(int status, void* userData)
{
    ASSERT_EQ(cudaSuccess, status);

    Async* test = reinterpret_cast<Async*>(userData);

    cv::cuda::HostMem src = test->src;
    cv::cuda::HostMem dst = test->dst;

    cv::Mat dst_gold;
    src.createMatHeader().convertTo(dst_gold, CV_32S);

    ASSERT_MAT_NEAR(dst_gold, dst, 0);
}

CUDA_TEST_P(Async, Convert)
{
    cv::cuda::Stream stream;

    d_src.upload(src, stream);
    d_src.convertTo(d_dst, CV_32S, stream);
    d_dst.download(dst, stream);

    Async* test = this;
    stream.enqueueHostCallback(checkConvert, test);

    stream.waitForCompletion();
}

CUDA_TEST_P(Async, WrapStream)
{
    cudaStream_t cuda_stream = NULL;
    ASSERT_EQ(cudaSuccess, cudaStreamCreate(&cuda_stream));

    {
        cv::cuda::Stream stream = cv::cuda::StreamAccessor::wrapStream(cuda_stream);

        d_src.upload(src, stream);
        d_src.convertTo(d_dst, CV_32S, stream);
        d_dst.download(dst, stream);

        Async* test = this;
        stream.enqueueHostCallback(checkConvert, test);

        stream.waitForCompletion();
    }

    ASSERT_EQ(cudaSuccess, cudaStreamDestroy(cuda_stream));
}

CUDA_TEST_P(Async, HostMemAllocator)
{
    cv::cuda::Stream stream;

    cv::Mat h_dst;
    h_dst.allocator = cv::cuda::HostMem::getAllocator();

    d_src.upload(src, stream);
    d_src.convertTo(d_dst, CV_32S, stream);
    d_dst.download(h_dst, stream);

    stream.waitForCompletion();

    cv::Mat dst_gold;
    src.createMatHeader().convertTo(dst_gold, CV_32S);

    ASSERT_MAT_NEAR(dst_gold, h_dst, 0);
}

#if defined(HAVE_CUBLAS) && CUDART_VERSION >= 12000
void sleepHalfSecond(int, void*)
{
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
}

CUDA_TEST_P(Async, Gemm)
{
    const cv::Mat m = randomMat(cv::Size(64, 64), CV_32FC1, -10.0, 10.0);
    const cv::cuda::GpuMat d_m(m);
    cv::cuda::gemm(d_m, d_m, 1.0, cv::noArray(), 0.0, d_dst); // allocates d_dst and the cuBLAS handle

    cv::cuda::Stream stream;
    stream.enqueueHostCallback(sleepHalfSecond, 0);
    cv::cuda::gemm(d_m, d_m, 2.0, cv::noArray(), 0.0, d_dst, 0, stream);
    EXPECT_FALSE(stream.queryIfComplete()) << "gemm waited for the stream";
    stream.waitForCompletion();

    cv::Mat dst_gold;
    cv::gemm(m, m, 2.0, cv::noArray(), 0.0, dst_gold);
    EXPECT_MAT_NEAR(dst_gold, d_dst, 1e-1);
}

CUDA_TEST_P(Async, GemmMultiStream)
{
    const int nStreams = 4;
    cv::cuda::Stream streams[nStreams];
    cv::Mat srcs[nStreams], golds[nStreams];
    cv::cuda::GpuMat d_srcs[nStreams], d_dsts[nStreams];
    for (int i = 0; i < nStreams; ++i)
    {
        srcs[i] = randomMat(cv::Size(64, 64), CV_32FC1, -5.0, 5.0);
        d_srcs[i].upload(srcs[i]);
        cv::cuda::gemm(d_srcs[i], d_srcs[i], 1.0 + i, cv::noArray(), 0.0, d_dsts[i], 0, streams[i]);
    }
    for (int i = 0; i < nStreams; ++i)
    {
        streams[i].waitForCompletion();
        cv::gemm(srcs[i], srcs[i], 1.0 + i, cv::noArray(), 0.0, golds[i]);
        EXPECT_MAT_NEAR(golds[i], d_dsts[i], 1e-1);
    }
}

CUDA_TEST_P(Async, GemmMultiThread)
{
    const int nThreads = 4;
    const int nIters = 4;
    const int deviceId = GetParam().deviceID();
    std::vector<cv::Mat> srcs(nThreads), outs(nThreads), golds(nThreads);
    std::vector<std::exception_ptr> errors(nThreads);
    for (int t = 0; t < nThreads; ++t)
    {
        srcs[t] = randomMat(cv::Size(64, 64), CV_32FC1, -5.0, 5.0);
        cv::gemm(srcs[t], srcs[t], 1.0 + t + (nIters - 1) * 0.25, cv::noArray(), 0.0, golds[t]);
    }

    std::vector<std::thread> workers;
    workers.reserve(nThreads);
    for (int t = 0; t < nThreads; ++t)
    {
        workers.emplace_back([&, t]() {
            try
            {
                cv::cuda::setDevice(deviceId);
                cv::cuda::Stream stream;
                cv::cuda::GpuMat d_src, d_dst_local;
                d_src.upload(srcs[t], stream);
                for (int k = 0; k < nIters; ++k)
                    cv::cuda::gemm(d_src, d_src, 1.0 + t + k * 0.25, cv::noArray(), 0.0, d_dst_local, 0, stream);
                d_dst_local.download(outs[t], stream);
                stream.waitForCompletion();
            }
            catch (...)
            {
                errors[t] = std::current_exception();
            }
        });
    }
    for (std::thread& w : workers)
        w.join();

    for (int t = 0; t < nThreads; ++t)
    {
        if (errors[t])
            std::rethrow_exception(errors[t]);
        EXPECT_MAT_NEAR(golds[t], outs[t], 1e-1);
    }
}

struct GemmContextReset : testing::TestWithParam<cv::cuda::DeviceInfo>
{
    cv::cuda::DeviceInfo devInfo;
    virtual void SetUp() CV_OVERRIDE
    {
        devInfo = GetParam();
        cv::cuda::setDevice(devInfo.deviceID());
    }
};

CUDA_TEST_P(GemmContextReset, AfterResetDevice)
{
    const cv::Mat m = randomMat(cv::Size(64, 64), CV_32FC1, -5.0, 5.0);
    cv::Mat gold, out1, out2;
    cv::gemm(m, m, 2.0, cv::noArray(), 0.0, gold);

    {
        cv::cuda::GpuMat d_m(m), d_out;
        cv::cuda::gemm(d_m, d_m, 2.0, cv::noArray(), 0.0, d_out);
        d_out.download(out1);
    }
    EXPECT_MAT_NEAR(gold, out1, 1e-1);

    cv::cuda::resetDevice();
    cv::cuda::setDevice(devInfo.deviceID());

    {
        cv::cuda::GpuMat d_m(m), d_out;
        cv::cuda::gemm(d_m, d_m, 2.0, cv::noArray(), 0.0, d_out);
        d_out.download(out2);
    }
    EXPECT_MAT_NEAR(gold, out2, 1e-1);
}

INSTANTIATE_TEST_CASE_P(CUDA_Stream, GemmContextReset, ALL_DEVICES);
#endif

INSTANTIATE_TEST_CASE_P(CUDA_Stream, Async, ALL_DEVICES);

}} // namespace
#endif // HAVE_CUDA
