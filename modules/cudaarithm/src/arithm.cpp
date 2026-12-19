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

#include "precomp.hpp"

#if defined(HAVE_CUDA) && !defined(CUDA_DISABLER) && defined(HAVE_CUBLAS) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
#  include <cstddef>
#  include <cstdint>
#  include <cstring>
#  include <mutex>
#  include <unordered_map>
#  include <vector>
#endif

using namespace cv;
using namespace cv::cuda;

#if !defined (HAVE_CUDA) || defined (CUDA_DISABLER)

void cv::cuda::gemm(InputArray, InputArray, double, InputArray, double, OutputArray, int, Stream&) { throw_no_cuda(); }

void cv::cuda::mulSpectrums(InputArray, InputArray, OutputArray, int, bool, Stream&) { throw_no_cuda(); }
void cv::cuda::mulAndScaleSpectrums(InputArray, InputArray, OutputArray, int, float, bool, Stream&) { throw_no_cuda(); }

void cv::cuda::dft(InputArray, OutputArray, Size, int, Stream&) { throw_no_cuda(); }

Ptr<DFT> cv::cuda::createDFT(Size, int) { throw_no_cuda(); return Ptr<DFT>(); }

Ptr<Convolution> cv::cuda::createConvolution(Size) { throw_no_cuda(); return Ptr<Convolution>(); }

#else /* !defined (HAVE_CUDA) */

namespace
{
    #define error_entry(entry)  { entry, #entry }

    struct ErrorEntry
    {
        int code;
        const char* str;
    };

    struct ErrorEntryComparer
    {
        int code;
        ErrorEntryComparer(int code_) : code(code_) {}
        bool operator()(const ErrorEntry& e) const { return e.code == code; }
    };

    String getErrorString(int code, const ErrorEntry* errors, size_t n)
    {
        size_t idx = std::find_if(errors, errors + n, ErrorEntryComparer(code)) - errors;

        const char* msg = (idx != n) ? errors[idx].str : "Unknown error code";
        String str = cv::format("%s [Code = %d]", msg, code);

        return str;
    }
}

#ifdef HAVE_CUBLAS
    namespace
    {
        const ErrorEntry cublas_errors[] =
        {
            error_entry( CUBLAS_STATUS_SUCCESS ),
            error_entry( CUBLAS_STATUS_NOT_INITIALIZED ),
            error_entry( CUBLAS_STATUS_ALLOC_FAILED ),
            error_entry( CUBLAS_STATUS_INVALID_VALUE ),
            error_entry( CUBLAS_STATUS_ARCH_MISMATCH ),
            error_entry( CUBLAS_STATUS_MAPPING_ERROR ),
            error_entry( CUBLAS_STATUS_EXECUTION_FAILED ),
            error_entry( CUBLAS_STATUS_INTERNAL_ERROR )
        };

        const size_t cublas_error_num = sizeof(cublas_errors) / sizeof(cublas_errors[0]);

        static inline void ___cublasSafeCall(cublasStatus_t err, const char* file, const int line, const char* func)
        {
            if (CUBLAS_STATUS_SUCCESS != err)
            {
                String msg = getErrorString(err, cublas_errors, cublas_error_num);
                cv::error(cv::Error::GpuApiCallError, msg, func, file, line);
            }
        }
    }

    #define cublasSafeCall(expr)  ___cublasSafeCall(expr, __FILE__, __LINE__, CV_Func)

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
    namespace
    {
        // Dynamic driver entry-point lookup (matches core/src/accel/gpu/backend.impl.hpp; libcuda is not linked).
        static void* resolveCudaDriverEntryPoint(const char* symbol, unsigned int minVersion)
        {
            void* fn = nullptr;
            cudaDriverEntryPointQueryResult status = cudaDriverEntryPointSymbolNotFound;
#if CUDART_VERSION >= 12050
            const cudaError_t err = cudaGetDriverEntryPointByVersion(symbol, &fn, minVersion, cudaEnableDefault, &status);
#else
            CV_UNUSED(minVersion);
            const cudaError_t err = cudaGetDriverEntryPoint(symbol, &fn, cudaEnableDefault, &status);
#endif
            if (err != cudaSuccess || status != cudaDriverEntryPointSuccess)
            {
                (void)cudaGetLastError();
                return nullptr;
            }
            return fn;
        }

        typedef CUresult (CUDAAPI *CuCtxGetDeviceFn)(CUdevice*);
        typedef CUresult (CUDAAPI *CuCtxGetIdFn)(CUcontext, unsigned long long*);

        static bool tryGetCurrentContextId(int dev, unsigned long long& outCtxId)
        {
            static const struct Procs {
                CuCtxGetDeviceFn getDevice;
                CuCtxGetIdFn getId;
                Procs() : getDevice(nullptr), getId(nullptr)
                {
                    if (void* fn = resolveCudaDriverEntryPoint("cuCtxGetDevice", 2000u))
                        std::memcpy(&getDevice, &fn, sizeof(getDevice));
                    if (void* fn = resolveCudaDriverEntryPoint("cuCtxGetId", 12000u))
                        std::memcpy(&getId, &fn, sizeof(getId));
                }
            }* procs = new Procs();

            if (!procs->getDevice || !procs->getId)
                return false;

            CUdevice ctxDev = -1;
            if (procs->getDevice(&ctxDev) != CUDA_SUCCESS || static_cast<int>(ctxDev) != dev)
            {
                // Ensure the runtime binds the current device's primary context and re-check.
                if (cudaFree(nullptr) != cudaSuccess)
                    (void)cudaGetLastError();
                if (procs->getDevice(&ctxDev) != CUDA_SUCCESS || static_cast<int>(ctxDev) != dev)
                    return false;
            }
            return procs->getId(nullptr, &outCtxId) == CUDA_SUCCESS;
        }

        static cublasHandle_t createCublasHandle()
        {
            cublasHandle_t handle = nullptr;
            cublasSafeCall(cublasCreate_v2(&handle));
            cublasStatus_t st = cublasSetPointerMode_v2(handle, CUBLAS_POINTER_MODE_HOST);
            if (st != CUBLAS_STATUS_SUCCESS)
            {
                (void)cublasDestroy_v2(handle);
                cublasSafeCall(st);
            }
            return handle;
        }

        class CublasHandlePool
        {
        public:
            static const size_t kMaxHandlesPerCtx = 16;
            static const size_t kMaxContexts = 16;

            struct Lease
            {
                unsigned long long ctxId;
                size_t slotIdx;
                cublasHandle_t handle;
                cudaEvent_t doneEvent;
                bool pooled;

                Lease() : ctxId(0), slotIdx(static_cast<size_t>(-1)), handle(nullptr), doneEvent(nullptr), pooled(false) {}
            };

            static CublasHandlePool& instance()
            {
                // Intentionally heap-allocated with process lifetime to avoid Windows DllMain
                // loader-lock deadlocks and Linux atexit/libcublas teardown crashes.
                static CublasHandlePool* pool = new CublasHandlePool();
                return *pool;
            }

            Lease acquire(unsigned long long ctxId, unsigned long long streamId)
            {
                Lease lease;
                bool hasLease = false;
                std::vector<size_t> candidateIndices;
                std::vector<OverflowEntry> retiringToReap;

                {
                    std::lock_guard<std::mutex> lock(mtx_);
                    ContextPool& ctx = getOrCreateContextLocked(ctxId);
                    if (!ctx.retiring.empty())
                        retiringToReap.swap(ctx.retiring);

                    // Fast path: reuse an idle handle or one last used on the same unique stream ID.
                    for (size_t i = 0; i < ctx.slots.size(); ++i)
                    {
                        Slot& s = ctx.slots[i];
                        if (!s.inUse && !s.retired && (!s.hasPendingWork || s.lastStreamId == streamId))
                        {
                            lease = takeSlotLocked(ctx, ctxId, i);
                            hasLease = true;
                            break;
                        }
                    }

                    if (!hasLease)
                    {
                        candidateIndices.reserve(ctx.slots.size());
                        for (size_t i = 0; i < ctx.slots.size(); ++i)
                        {
                            if (!ctx.slots[i].inUse && !ctx.slots[i].retired && ctx.slots[i].hasPendingWork)
                                candidateIndices.push_back(i);
                        }
                    }
                }

                // Always reap swapped-out overflow entries outside mtx_, even on the fast path.
                if (!retiringToReap.empty())
                    reapRetiring(ctxId, retiringToReap);

                if (hasLease)
                    return lease;

                // Probe other-stream slots one at a time while pinned (inUse = true) so no concurrent
                // thread can lease the slot, re-record its doneEvent, or evict its ContextPool mid-query.
                for (size_t p = 0; p < candidateIndices.size(); ++p)
                {
                    const size_t idx = candidateIndices[p];
                    cudaEvent_t ev = nullptr;
                    {
                        std::lock_guard<std::mutex> lock(mtx_);
                        std::unordered_map<unsigned long long, ContextPool>::iterator it = contexts_.find(ctxId);
                        if (it == contexts_.end())
                            break;
                        if (idx >= it->second.slots.size())
                            continue;
                        Slot& s = it->second.slots[idx];
                        if (s.inUse || s.retired)
                            continue;
                        if (!s.hasPendingWork || s.lastStreamId == streamId)
                            return takeSlotLocked(it->second, ctxId, idx);
                        s.inUse = true;
                        ev = s.doneEvent;
                    }

                    const cudaError_t q = cudaEventQuery(ev);
                    if (q != cudaSuccess)
                        (void)cudaGetLastError();

                    {
                        std::lock_guard<std::mutex> lock(mtx_);
                        std::unordered_map<unsigned long long, ContextPool>::iterator it = contexts_.find(ctxId);
                        if (it == contexts_.end() || idx >= it->second.slots.size())
                            break;
                        Slot& s = it->second.slots[idx];
                        if (q == cudaSuccess)
                        {
                            s.hasPendingWork = false;
                            return takeSlotLocked(it->second, ctxId, idx);
                        }
                        s.inUse = false;
                    }
                }

                // No ready cached handle: create one outside mtx_.
                cublasHandle_t handle = createCublasHandle();
                cudaEvent_t doneEvent = nullptr;
                const cudaError_t evErr = cudaEventCreateWithFlags(&doneEvent, cudaEventDisableTiming);
                if (evErr != cudaSuccess)
                {
                    (void)cublasDestroy_v2(handle);
                    cudaSafeCall(evErr);
                }

                lease.ctxId = ctxId;
                lease.handle = handle;
                lease.doneEvent = doneEvent;

                std::lock_guard<std::mutex> lock(mtx_);
                ContextPool& ctx = getOrCreateContextLocked(ctxId);
                ++ctx.activeLeases;
                if (ctx.slots.size() < kMaxHandlesPerCtx)
                {
                    Slot s;
                    s.handle = handle;
                    s.doneEvent = doneEvent;
                    s.lastStreamId = 0;
                    s.hasPendingWork = false;
                    s.inUse = true;
                    s.retired = false;
                    lease.slotIdx = ctx.slots.size();
                    lease.pooled = true;
                    ctx.slots.push_back(s);
                }
                return lease;
            }

            void release(const Lease& lease, cudaStream_t stream, unsigned long long streamId,
                         bool launched, bool synced) CV_NOEXCEPT
            {
                if (!lease.handle)
                    return;
                try
                {
                    if (!launched || synced)
                    {
                        {
                            std::lock_guard<std::mutex> lock(mtx_);
                            std::unordered_map<unsigned long long, ContextPool>::iterator it = contexts_.find(lease.ctxId);
                            if (it != contexts_.end())
                            {
                                if (lease.pooled && lease.slotIdx < it->second.slots.size())
                                {
                                    Slot& s = it->second.slots[lease.slotIdx];
                                    if (synced)
                                    {
                                        s.hasPendingWork = false;
                                        s.lastStreamId = streamId;
                                    }
                                    s.inUse = false;
                                }
                                if (it->second.activeLeases > 0)
                                    --it->second.activeLeases;
                            }
                        }
                        if (!lease.pooled)
                        {
                            if (cudaEventDestroy(lease.doneEvent) != cudaSuccess)
                                (void)cudaGetLastError();
                            (void)cublasDestroy_v2(lease.handle);
                        }
                        return;
                    }

                    const cudaError_t recErr = cudaEventRecord(lease.doneEvent, stream);
                    if (recErr != cudaSuccess)
                    {
                        (void)cudaGetLastError();
                        const bool streamDrained = (cudaStreamSynchronize(stream) == cudaSuccess);
                        if (!streamDrained)
                            (void)cudaGetLastError();
                        {
                            std::lock_guard<std::mutex> lock(mtx_);
                            std::unordered_map<unsigned long long, ContextPool>::iterator it = contexts_.find(lease.ctxId);
                            if (it != contexts_.end())
                            {
                                if (lease.pooled && lease.slotIdx < it->second.slots.size())
                                {
                                    Slot& s = it->second.slots[lease.slotIdx];
                                    if (streamDrained)
                                    {
                                        s.hasPendingWork = false;
                                        s.lastStreamId = streamId;
                                    }
                                    else
                                    {
                                        s.retired = true;
                                    }
                                    s.inUse = false;
                                }
                                if (it->second.activeLeases > 0)
                                    --it->second.activeLeases;
                            }
                        }
                        if (!lease.pooled && streamDrained)
                        {
                            if (cudaEventDestroy(lease.doneEvent) != cudaSuccess)
                                (void)cudaGetLastError();
                            (void)cublasDestroy_v2(lease.handle);
                        }
                        return;
                    }

                    bool destroyOverflow = false;
                    {
                        std::lock_guard<std::mutex> lock(mtx_);
                        std::unordered_map<unsigned long long, ContextPool>::iterator it = contexts_.find(lease.ctxId);
                        if (it == contexts_.end())
                        {
                            destroyOverflow = !lease.pooled;
                        }
                        else
                        {
                            if (lease.pooled)
                            {
                                if (lease.slotIdx < it->second.slots.size())
                                {
                                    Slot& s = it->second.slots[lease.slotIdx];
                                    s.lastStreamId = streamId;
                                    s.hasPendingWork = true;
                                    s.inUse = false;
                                }
                            }
                            else
                            {
                                OverflowEntry ov;
                                ov.handle = lease.handle;
                                ov.doneEvent = lease.doneEvent;
                                it->second.retiring.push_back(ov);
                            }
                            if (it->second.activeLeases > 0)
                                --it->second.activeLeases;
                        }
                    }
                    if (destroyOverflow)
                    {
                        if (cudaStreamSynchronize(stream) == cudaSuccess)
                        {
                            if (cudaEventDestroy(lease.doneEvent) != cudaSuccess)
                                (void)cudaGetLastError();
                            (void)cublasDestroy_v2(lease.handle);
                        }
                        else
                        {
                            (void)cudaGetLastError();
                        }
                    }
                }
                catch (...)
                {
                }
            }

        private:
            struct Slot
            {
                cublasHandle_t handle;
                cudaEvent_t doneEvent;
                unsigned long long lastStreamId;
                bool hasPendingWork;
                bool inUse;
                bool retired;
            };

            struct OverflowEntry
            {
                cublasHandle_t handle;
                cudaEvent_t doneEvent;
            };

            struct ContextPool
            {
                uint64_t lastUseSeq;
                size_t activeLeases;
                std::vector<Slot> slots;
                std::vector<OverflowEntry> retiring;
                ContextPool() : lastUseSeq(0), activeLeases(0) {}
            };

            static Lease takeSlotLocked(ContextPool& ctx, unsigned long long ctxId, size_t idx)
            {
                Slot& s = ctx.slots[idx];
                s.inUse = true;
                ++ctx.activeLeases;
                Lease lease;
                lease.ctxId = ctxId;
                lease.slotIdx = idx;
                lease.handle = s.handle;
                lease.doneEvent = s.doneEvent;
                lease.pooled = true;
                return lease;
            }

            CublasHandlePool() : useSeq_(0) {}

            ContextPool& getOrCreateContextLocked(unsigned long long ctxId)
            {
                ContextPool& ctx = contexts_[ctxId];
                ctx.lastUseSeq = ++useSeq_;
                if (contexts_.size() > kMaxContexts)
                {
                    unsigned long long evictId = 0;
                    uint64_t oldestSeq = static_cast<uint64_t>(-1);
                    bool found = false;
                    for (std::unordered_map<unsigned long long, ContextPool>::iterator it = contexts_.begin();
                         it != contexts_.end(); ++it)
                    {
                        if (it->first == ctxId || it->second.activeLeases > 0)
                            continue;
                        bool anyInUse = false;
                        for (size_t i = 0; i < it->second.slots.size(); ++i)
                            if (it->second.slots[i].inUse) { anyInUse = true; break; }
                        if (!anyInUse && it->second.lastUseSeq < oldestSeq)
                        {
                            oldestSeq = it->second.lastUseSeq;
                            evictId = it->first;
                            found = true;
                        }
                    }
                    if (found)
                        contexts_.erase(evictId);
                }
                return ctx;
            }

            void reapRetiring(unsigned long long ctxId, std::vector<OverflowEntry>& toProbe) CV_NOEXCEPT
            {
                try
                {
                    std::vector<OverflowEntry> stillBusy;
                    for (size_t i = 0; i < toProbe.size(); ++i)
                    {
                        const cudaError_t q = cudaEventQuery(toProbe[i].doneEvent);
                        if (q == cudaSuccess)
                        {
                            (void)cublasDestroy_v2(toProbe[i].handle);
                            if (cudaEventDestroy(toProbe[i].doneEvent) != cudaSuccess)
                                (void)cudaGetLastError();
                        }
                        else if (q == cudaErrorNotReady)
                        {
                            (void)cudaGetLastError();
                            stillBusy.push_back(toProbe[i]);
                        }
                        else
                        {
                            (void)cudaGetLastError();
                        }
                    }
                    if (!stillBusy.empty())
                    {
                        std::lock_guard<std::mutex> lock(mtx_);
                        std::unordered_map<unsigned long long, ContextPool>::iterator it = contexts_.find(ctxId);
                        if (it != contexts_.end())
                            it->second.retiring.insert(it->second.retiring.end(), stillBusy.begin(), stillBusy.end());
                    }
                }
                catch (...)
                {
                }
            }

            std::mutex mtx_;
            uint64_t useSeq_;
            std::unordered_map<unsigned long long, ContextPool> contexts_;
        };

        class CublasHandleLease
        {
        public:
            CublasHandleLease(int dev, cudaStream_t stream)
                : stream_(stream), streamId_(0), usePool_(false), launched_(false), synced_(false), directHandle_(nullptr)
            {
                unsigned long long ctxId = 0;
                cudaStreamCaptureStatus capStatus = cudaStreamCaptureStatusNone;
                bool canPool = tryGetCurrentContextId(dev, ctxId);
                if (canPool)
                {
                    if (cudaStreamIsCapturing(stream_, &capStatus) != cudaSuccess)
                    {
                        (void)cudaGetLastError();
                        canPool = false;
                    }
                    else if (capStatus != cudaStreamCaptureStatusNone)
                    {
                        canPool = false;
                    }
                }
                if (canPool && cudaStreamGetId(stream_, &streamId_) != cudaSuccess)
                {
                    (void)cudaGetLastError();
                    canPool = false;
                }

                if (canPool)
                {
                    usePool_ = true;
                    lease_ = CublasHandlePool::instance().acquire(ctxId, streamId_);
                    const cublasStatus_t st = cublasSetStream_v2(lease_.handle, stream_);
                    if (st != CUBLAS_STATUS_SUCCESS)
                    {
                        CublasHandlePool::instance().release(lease_, stream_, streamId_, false, false);
                        lease_ = CublasHandlePool::Lease();
                        cublasSafeCall(st);
                    }
                }
                else
                {
                    directHandle_ = createCublasHandle();
                    const cublasStatus_t st = cublasSetStream_v2(directHandle_, stream_);
                    if (st != CUBLAS_STATUS_SUCCESS)
                    {
                        (void)cublasDestroy_v2(directHandle_);
                        directHandle_ = nullptr;
                        cublasSafeCall(st);
                    }
                }
            }

            ~CublasHandleLease() CV_NOEXCEPT
            {
                if (usePool_)
                    CublasHandlePool::instance().release(lease_, stream_, streamId_, launched_, synced_);
                else if (directHandle_)
                    (void)cublasDestroy_v2(directHandle_);
            }

            cublasHandle_t get() const { return usePool_ ? lease_.handle : directHandle_; }
            void markLaunched() { launched_ = true; }
            void markSynced() { launched_ = true; synced_ = true; }

        private:
            CublasHandleLease(const CublasHandleLease&);
            CublasHandleLease& operator=(const CublasHandleLease&);

            cudaStream_t stream_;
            unsigned long long streamId_;
            bool usePool_;
            bool launched_;
            bool synced_;
            CublasHandlePool::Lease lease_;
            cublasHandle_t directHandle_;
        };
    }
#endif // CUDART_VERSION >= 12000
#endif // HAVE_CUBLAS

#ifdef HAVE_CUFFT
    namespace
    {
        //////////////////////////////////////////////////////////////////////////
        // CUFFT errors

        const ErrorEntry cufft_errors[] =
        {
            error_entry( CUFFT_INVALID_PLAN ),
            error_entry( CUFFT_ALLOC_FAILED ),
            error_entry( CUFFT_INVALID_TYPE ),
            error_entry( CUFFT_INVALID_VALUE ),
            error_entry( CUFFT_INTERNAL_ERROR ),
            error_entry( CUFFT_EXEC_FAILED ),
            error_entry( CUFFT_SETUP_FAILED ),
            error_entry( CUFFT_INVALID_SIZE ),
            error_entry( CUFFT_UNALIGNED_DATA )
        };

        const int cufft_error_num = sizeof(cufft_errors) / sizeof(cufft_errors[0]);

        void ___cufftSafeCall(int err, const char* file, const int line, const char* func)
        {
            if (CUFFT_SUCCESS != err)
            {
                String msg = getErrorString(err, cufft_errors, cufft_error_num);
                cv::error(cv::Error::GpuApiCallError, msg, func, file, line);
            }
        }
    }

    #define cufftSafeCall(expr)  ___cufftSafeCall(expr, __FILE__, __LINE__, CV_Func)

#endif

////////////////////////////////////////////////////////////////////////
// gemm

void cv::cuda::gemm(InputArray _src1, InputArray _src2, double alpha, InputArray _src3, double beta, OutputArray _dst, int flags, Stream& stream)
{
#ifndef HAVE_CUBLAS
    CV_UNUSED(_src1);
    CV_UNUSED(_src2);
    CV_UNUSED(alpha);
    CV_UNUSED(_src3);
    CV_UNUSED(beta);
    CV_UNUSED(_dst);
    CV_UNUSED(flags);
    CV_UNUSED(stream);
    CV_Error(Error::StsNotImplemented, "The library was build without CUBLAS");
#else
    // CUBLAS works with column-major matrices

    GpuMat src1 = getInputMat(_src1, stream);
    GpuMat src2 = getInputMat(_src2, stream);
    GpuMat src3 = getInputMat(_src3, stream);

    CV_Assert( src1.type() == CV_32FC1 || src1.type() == CV_32FC2 || src1.type() == CV_64FC1 || src1.type() == CV_64FC2 );
    CV_Assert( src2.type() == src1.type() && (src3.empty() || src3.type() == src1.type()) );

    if (src1.depth() == CV_64F)
    {
        if (!deviceSupports(NATIVE_DOUBLE))
            CV_Error(cv::Error::StsUnsupportedFormat, "The device doesn't support double");
    }

    bool tr1 = (flags & GEMM_1_T) != 0;
    bool tr2 = (flags & GEMM_2_T) != 0;
    bool tr3 = (flags & GEMM_3_T) != 0;

    if (src1.type() == CV_64FC2)
    {
        if (tr1 || tr2 || tr3)
            CV_Error(cv::Error::StsNotImplemented, "transpose operation doesn't implemented for CV_64FC2 type");
    }

    Size src1Size = tr1 ? Size(src1.rows, src1.cols) : src1.size();
    Size src2Size = tr2 ? Size(src2.rows, src2.cols) : src2.size();
    Size src3Size = tr3 ? Size(src3.rows, src3.cols) : src3.size();
    Size dstSize(src2Size.width, src1Size.height);

    CV_Assert( src1Size.width == src2Size.height );
    CV_Assert( src3.empty() || src3Size == dstSize );

    GpuMat dst = getOutputMat(_dst, dstSize, src1.type(), stream);

    if (beta != 0)
    {
        if (src3.empty())
        {
            dst.setTo(Scalar::all(0), stream);
        }
        else
        {
            if (tr3)
            {
                cuda::transpose(src3, dst, stream);
            }
            else
            {
                src3.copyTo(dst, stream);
            }
        }
    }

    const float alphaf = static_cast<float>(alpha);
    const float betaf = static_cast<float>(beta);

    const cuComplex alphacf = make_cuComplex(alphaf, 0);
    const cuComplex betacf = make_cuComplex(betaf, 0);

    const cuDoubleComplex alphac = make_cuDoubleComplex(alpha, 0);
    const cuDoubleComplex betac = make_cuDoubleComplex(beta, 0);

    cublasOperation_t transa = tr2 ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t transb = tr1 ? CUBLAS_OP_T : CUBLAS_OP_N;

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
    int curDev = -1;
    cudaSafeCall( cudaGetDevice(&curDev) );
    {
        CublasHandleLease lease(curDev, StreamAccessor::getStream(stream));
        cublasHandle_t handle = lease.get();
#else
    cublasHandle_t handle;
    cublasSafeCall( cublasCreate_v2(&handle) );
    cublasSafeCall( cublasSetStream_v2(handle, StreamAccessor::getStream(stream)) );
    cublasSafeCall( cublasSetPointerMode_v2(handle, CUBLAS_POINTER_MODE_HOST) );
#endif

        switch (src1.type())
        {
        case CV_32FC1:
            cublasSafeCall( cublasSgemm_v2(handle, transa, transb, tr2 ? src2.rows : src2.cols, tr1 ? src1.cols : src1.rows, tr2 ? src2.cols : src2.rows,
                &alphaf,
                src2.ptr<float>(), static_cast<int>(src2.step / sizeof(float)),
                src1.ptr<float>(), static_cast<int>(src1.step / sizeof(float)),
                &betaf,
                dst.ptr<float>(), static_cast<int>(dst.step / sizeof(float))) );
            break;

        case CV_64FC1:
            cublasSafeCall( cublasDgemm_v2(handle, transa, transb, tr2 ? src2.rows : src2.cols, tr1 ? src1.cols : src1.rows, tr2 ? src2.cols : src2.rows,
                &alpha,
                src2.ptr<double>(), static_cast<int>(src2.step / sizeof(double)),
                src1.ptr<double>(), static_cast<int>(src1.step / sizeof(double)),
                &beta,
                dst.ptr<double>(), static_cast<int>(dst.step / sizeof(double))) );
            break;

        case CV_32FC2:
            cublasSafeCall( cublasCgemm_v2(handle, transa, transb, tr2 ? src2.rows : src2.cols, tr1 ? src1.cols : src1.rows, tr2 ? src2.cols : src2.rows,
                &alphacf,
                src2.ptr<cuComplex>(), static_cast<int>(src2.step / sizeof(cuComplex)),
                src1.ptr<cuComplex>(), static_cast<int>(src1.step / sizeof(cuComplex)),
                &betacf,
                dst.ptr<cuComplex>(), static_cast<int>(dst.step / sizeof(cuComplex))) );
            break;

        case CV_64FC2:
            cublasSafeCall( cublasZgemm_v2(handle, transa, transb, tr2 ? src2.rows : src2.cols, tr1 ? src1.cols : src1.rows, tr2 ? src2.cols : src2.rows,
                &alphac,
                src2.ptr<cuDoubleComplex>(), static_cast<int>(src2.step / sizeof(cuDoubleComplex)),
                src1.ptr<cuDoubleComplex>(), static_cast<int>(src1.step / sizeof(cuDoubleComplex)),
                &betac,
                dst.ptr<cuDoubleComplex>(), static_cast<int>(dst.step / sizeof(cuDoubleComplex))) );
            break;
        }

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
        // like the other functions, finish before returning when there is no stream; with a handle per call
        // this came from cublasDestroy_v2, which synchronizes the device
        if (!stream)
        {
            stream.waitForCompletion();
            lease.markSynced();
        }
        else
        {
            lease.markLaunched();
        }
    }
#else
    cublasSafeCall( cublasDestroy_v2(handle) );
#endif

    syncOutput(dst, _dst, stream);
#endif
}

//////////////////////////////////////////////////////////////////////////////
// DFT function

void cv::cuda::dft(InputArray _src, OutputArray _dst, Size dft_size, int flags, Stream& stream)
{
    if (getInputMat(_src, stream).channels() == 2)
        flags |= DFT_COMPLEX_INPUT;

    Ptr<DFT> dft = createDFT(dft_size, flags);
    dft->compute(_src, _dst, stream);
}

//////////////////////////////////////////////////////////////////////////////
// DFT algorithm

#ifdef HAVE_CUFFT

namespace
{

    class DFTImpl : public DFT
    {
        Size dft_size, dft_size_opt;
        bool is_1d_input, is_row_dft, is_scaled_dft, is_inverse, is_complex_input, is_complex_output;

        cufftType dft_type;
        cufftHandle plan;

    public:
        DFTImpl(Size dft_size, int flags)
            : dft_size(dft_size),
              dft_size_opt(dft_size),
              is_1d_input((dft_size.height == 1) || (dft_size.width == 1)),
              is_row_dft((flags & DFT_ROWS) != 0),
              is_scaled_dft((flags & DFT_SCALE) != 0),
              is_inverse((flags & DFT_INVERSE) != 0),
              is_complex_input((flags & DFT_COMPLEX_INPUT) != 0),
              is_complex_output(!(flags & DFT_REAL_OUTPUT)),
              dft_type(!is_complex_input ? CUFFT_R2C : (is_complex_output ? CUFFT_C2C : CUFFT_C2R))
        {
            // We don't support unpacked output (in the case of real input)
            CV_Assert( !(flags & DFT_COMPLEX_OUTPUT) );

            // We don't support real-to-real transform
            CV_Assert( is_complex_input || is_complex_output );

            if (is_1d_input && !is_row_dft)
            {
                // If the source matrix is single column handle it as single row
                dft_size_opt.width = std::max(dft_size.width, dft_size.height);
                dft_size_opt.height = std::min(dft_size.width, dft_size.height);
            }

            CV_Assert( dft_size_opt.width > 1 );

            if (is_1d_input || is_row_dft)
                cufftSafeCall( cufftPlan1d(&plan, dft_size_opt.width, dft_type, dft_size_opt.height) );
            else
                cufftSafeCall( cufftPlan2d(&plan, dft_size_opt.height, dft_size_opt.width, dft_type) );
        }

        ~DFTImpl()
        {
            cufftSafeCall( cufftDestroy(plan) );
        }

        void compute(InputArray _src, OutputArray _dst, Stream& stream)
        {
            GpuMat src = getInputMat(_src, stream);

            CV_Assert( src.type() == CV_32FC1 || src.type() == CV_32FC2 );
            CV_Assert( is_complex_input == (src.channels() == 2) );

            // Make sure here we work with the continuous input,
            // as CUFFT can't handle gaps
            GpuMat src_cont;
            if (src.isContinuous())
            {
                src_cont = src;
            }
            else
            {
                BufferPool pool(stream);
                src_cont.allocator = pool.getAllocator();
                createContinuous(src.rows, src.cols, src.type(), src_cont);
                src.copyTo(src_cont, stream);
            }

            cufftSafeCall( cufftSetStream(plan, StreamAccessor::getStream(stream)) );

            if (is_complex_input)
            {
                if (is_complex_output)
                {
                    createContinuous(dft_size, CV_32FC2, _dst);
                    GpuMat dst = _dst.getGpuMat();

                    cufftSafeCall(cufftExecC2C(
                            plan, src_cont.ptr<cufftComplex>(), dst.ptr<cufftComplex>(),
                            is_inverse ? CUFFT_INVERSE : CUFFT_FORWARD));
                }
                else
                {
                    createContinuous(dft_size, CV_32F, _dst);
                    GpuMat dst = _dst.getGpuMat();

                    cufftSafeCall(cufftExecC2R(
                            plan, src_cont.ptr<cufftComplex>(), dst.ptr<cufftReal>()));
                }
            }
            else
            {
                // We could swap dft_size for efficiency. Here we must reflect it
                if (dft_size == dft_size_opt)
                    createContinuous(Size(dft_size.width / 2 + 1, dft_size.height), CV_32FC2, _dst);
                else
                    createContinuous(Size(dft_size.width, dft_size.height / 2 + 1), CV_32FC2, _dst);

                GpuMat dst = _dst.getGpuMat();

                cufftSafeCall(cufftExecR2C(
                                  plan, src_cont.ptr<cufftReal>(), dst.ptr<cufftComplex>()));
            }

            if (is_scaled_dft)
                cuda::multiply(_dst, Scalar::all(1. / dft_size.area()), _dst, 1, -1, stream);
        }
    };
}

#endif

Ptr<DFT> cv::cuda::createDFT(Size dft_size, int flags)
{
#ifndef HAVE_CUFFT
    CV_UNUSED(dft_size);
    CV_UNUSED(flags);
    CV_Error(Error::StsNotImplemented, "The library was build without CUFFT");
    return Ptr<DFT>();
#else
    return makePtr<DFTImpl>(dft_size, flags);
#endif
}

//////////////////////////////////////////////////////////////////////////////
// Convolution

#ifdef HAVE_CUFFT

namespace
{
    class ConvolutionImpl : public Convolution
    {
    public:
        explicit ConvolutionImpl(Size user_block_size_) : user_block_size(user_block_size_), planR2C(0), planC2R(0) {}
        ~ConvolutionImpl();

        void convolve(InputArray image, InputArray templ, OutputArray result, bool ccorr = false, Stream& stream = Stream::Null());

    private:
        void create(Size image_size, Size templ_size);
        static Size estimateBlockSize(Size result_size);

        Size result_size;
        Size block_size;
        Size user_block_size;
        Size dft_size;

        cufftHandle planR2C, planC2R;
        Size plan_size;

        GpuMat image_spect, templ_spect, result_spect;
        GpuMat image_block, templ_block, result_data;
    };

    void ConvolutionImpl::create(Size image_size, Size templ_size)
    {
        result_size = Size(image_size.width - templ_size.width + 1,
                           image_size.height - templ_size.height + 1);

        block_size = user_block_size;
        if (user_block_size.width == 0 || user_block_size.height == 0)
            block_size = estimateBlockSize(result_size);

        dft_size.width = 1 << int(ceil(std::log(block_size.width + templ_size.width - 1.) / std::log(2.)));
        dft_size.height = 1 << int(ceil(std::log(block_size.height + templ_size.height - 1.) / std::log(2.)));

        // CUFFT has hard-coded kernels for power-of-2 sizes (up to 8192),
        // see CUDA Toolkit 4.1 CUFFT Library Programming Guide
        if (dft_size.width > 8192)
            dft_size.width = getOptimalDFTSize(block_size.width + templ_size.width - 1);
        if (dft_size.height > 8192)
            dft_size.height = getOptimalDFTSize(block_size.height + templ_size.height - 1);

        // To avoid wasting time doing small DFTs
        dft_size.width = std::max(dft_size.width, 512);
        dft_size.height = std::max(dft_size.height, 512);

        createContinuous(dft_size, CV_32F, image_block);
        createContinuous(dft_size, CV_32F, templ_block);
        createContinuous(dft_size, CV_32F, result_data);

        int spect_len = dft_size.height * (dft_size.width / 2 + 1);
        createContinuous(1, spect_len, CV_32FC2, image_spect);
        createContinuous(1, spect_len, CV_32FC2, templ_spect);
        createContinuous(1, spect_len, CV_32FC2, result_spect);

        // Use maximum result matrix block size for the estimated DFT block size
        block_size.width = std::min(dft_size.width - templ_size.width + 1, result_size.width);
        block_size.height = std::min(dft_size.height - templ_size.height + 1, result_size.height);

        if (dft_size != plan_size)
        {
            if (planR2C != 0)
                cufftSafeCall( cufftDestroy(planR2C) );
            if (planC2R != 0)
                cufftSafeCall( cufftDestroy(planC2R) );

            cufftSafeCall( cufftPlan2d(&planC2R, dft_size.height, dft_size.width, CUFFT_C2R) );
            cufftSafeCall( cufftPlan2d(&planR2C, dft_size.height, dft_size.width, CUFFT_R2C) );

            plan_size = dft_size;
        }
    }

    ConvolutionImpl::~ConvolutionImpl()
    {
        if (planR2C != 0)
            cufftSafeCall( cufftDestroy(planR2C) );
        if (planC2R != 0)
            cufftSafeCall( cufftDestroy(planC2R) );
    }

    Size ConvolutionImpl::estimateBlockSize(Size result_size)
    {
        int width = (result_size.width + 2) / 3;
        int height = (result_size.height + 2) / 3;
        width = std::min(width, result_size.width);
        height = std::min(height, result_size.height);
        return Size(width, height);
    }

    void ConvolutionImpl::convolve(InputArray _image, InputArray _templ, OutputArray _result, bool ccorr, Stream& _stream)
    {
        GpuMat image = getInputMat(_image, _stream);
        GpuMat templ = getInputMat(_templ, _stream);

        CV_Assert( image.type() == CV_32FC1 );
        CV_Assert( templ.type() == CV_32FC1 );

        create(image.size(), templ.size());

        GpuMat result = getOutputMat(_result, result_size, CV_32FC1, _stream);

        cudaStream_t stream = StreamAccessor::getStream(_stream);

        cufftSafeCall( cufftSetStream(planR2C, stream) );
        cufftSafeCall( cufftSetStream(planC2R, stream) );

        GpuMat templ_roi(templ.size(), CV_32FC1, templ.data, templ.step);
        cuda::copyMakeBorder(templ_roi, templ_block, 0, templ_block.rows - templ_roi.rows, 0,
                            templ_block.cols - templ_roi.cols, 0, Scalar(), _stream);

        cufftSafeCall( cufftExecR2C(planR2C, templ_block.ptr<cufftReal>(), templ_spect.ptr<cufftComplex>()) );

        // Process all blocks of the result matrix
        for (int y = 0; y < result.rows; y += block_size.height)
        {
            for (int x = 0; x < result.cols; x += block_size.width)
            {
                Size image_roi_size(std::min(x + dft_size.width, image.cols) - x,
                                    std::min(y + dft_size.height, image.rows) - y);
                GpuMat image_roi(image_roi_size, CV_32F, (void*)(image.ptr<float>(y) + x),
                                 image.step);
                cuda::copyMakeBorder(image_roi, image_block, 0, image_block.rows - image_roi.rows,
                                    0, image_block.cols - image_roi.cols, 0, Scalar(), _stream);

                cufftSafeCall(cufftExecR2C(planR2C, image_block.ptr<cufftReal>(),
                                           image_spect.ptr<cufftComplex>()));
                cuda::mulAndScaleSpectrums(image_spect, templ_spect, result_spect, 0,
                                          1.f / dft_size.area(), ccorr, _stream);
                cufftSafeCall(cufftExecC2R(planC2R, result_spect.ptr<cufftComplex>(),
                                           result_data.ptr<cufftReal>()));

                Size result_roi_size(std::min(x + block_size.width, result.cols) - x,
                                     std::min(y + block_size.height, result.rows) - y);
                GpuMat result_roi(result_roi_size, result.type(),
                                  (void*)(result.ptr<float>(y) + x), result.step);
                GpuMat result_block(result_roi_size, result_data.type(),
                                    result_data.ptr(), result_data.step);

                result_block.copyTo(result_roi, _stream);
            }
        }

        syncOutput(result, _result, _stream);
    }
}

#endif

Ptr<Convolution> cv::cuda::createConvolution(Size user_block_size)
{
#ifndef HAVE_CUFFT
    CV_UNUSED(user_block_size);
    CV_Error(Error::StsNotImplemented, "The library was build without CUFFT");
    return Ptr<Convolution>();
#else
    return makePtr<ConvolutionImpl>(user_block_size);
#endif
}

#endif /* !defined (HAVE_CUDA) */
