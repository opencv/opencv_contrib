// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright 2026, The FlagOS Contributors.
// Runtime JIT for the CUDA driver API. See runtime.hpp for execution and ownership rules.
#include "../precomp.hpp"
#include "runtime.hpp"
#include "compile_protocol.hpp"
#include "cvtcolor.hpp"
#include "resize_plan.hpp"
#include "lifetime.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>
#include <cuda.h>
#include <dlfcn.h>
#include <sys/stat.h>
#include <unistd.h>
namespace cv
{
namespace triton
{

namespace
{

using namespace cv_triton_runtime;
namespace ref = cv_triton_resize;

// ----------------------------------------------------------------- configuration

struct Config
{
    std::string resources, kernels, helper, cache, python, pythonpath, compiler, source_sha256, error;
    std::string helper_sha256;
    // A second kernels source: one file per operator, because a compile key names the file it
    // is compiled from and its sha256, and putting both operators in one file would make
    // every resize edit invalidate every cached cvtColor artifact and vice versa.
    std::string cvt_kernels, cvt_source_sha256, cvt_error;
    // Likewise one file per operator: a warpAffine edit must not invalidate a cached resize
    // or cvtColor artifact.
    std::string wa_kernels, wa_source_sha256, wa_error;
    double timeout_s = 300;
};

std::string envStr(const char *k)
{
    const char *v = std::getenv(k);
    return v ? std::string(v) : std::string();
}
bool isFile(const std::string &p)
{
    struct stat s;
    return ::stat(p.c_str(), &s) == 0 && S_ISREG(s.st_mode);
}
bool isDir(const std::string &p)
{
    struct stat s;
    return ::stat(p.c_str(), &s) == 0 && S_ISDIR(s.st_mode);
}
void mkdirs(const std::string &p)
{
    for (std::size_t i = 1; i <= p.size(); ++i)
        if (i == p.size() || p[i] == '/')
            ::mkdir(p.substr(0, i).c_str(), 0755);
}
bool hasResources(const std::string &d)
{
    return isFile(d + "/kernels/resize_cpu.py") && isFile(d + "/tools/compile_helper.py");
}

std::string libraryDir()
{
    Dl_info info;
    if (::dladdr(reinterpret_cast<void *>(&runtime::name), &info) && info.dli_fname)
    {
        const std::string p = info.dli_fname;
        const std::size_t s = p.find_last_of('/');
        return s == std::string::npos ? std::string(".") : p.substr(0, s);
    }
    return std::string();
}

const Config &config()
{
    static const Config c = []()
    {
        Config k;
        // Prefer an explicit resource directory, then the relocatable library layout.
        // Static consumers use the configured install prefix; builds can use the source tree.
        std::string r = envStr("OPENCV_TRITON_RESOURCES");
        if (r.empty() || !hasResources(r))
        {
            const std::string rel = libraryDir() + "/" + OPENCV_TRITON_REL_RESOURCES;
            if (hasResources(rel))
                r = rel;
#ifdef OPENCV_TRITON_STATIC_BUILD
            else if (hasResources(OPENCV_TRITON_INSTALL_RESOURCES))
                r = OPENCV_TRITON_INSTALL_RESOURCES;
#endif
            else
                r = OPENCV_TRITON_SOURCE_RESOURCES;
        }
        k.resources = r;
        k.kernels = r + "/kernels/resize_cpu.py";
        k.helper = r + "/tools/compile_helper.py";
        if (!hasResources(r))
            k.error = "kernels/resize_cpu.py and tools/compile_helper.py not found under " + r;
        // Resolve per-operation resources independently; a missing file is reported
        // when that operation is requested.
        k.cvt_kernels = r + "/kernels/cvtcolor_cpu.py";
        if (!isFile(k.cvt_kernels))
            k.cvt_error = k.cvt_kernels + " not found";
        k.wa_kernels = r + "/kernels/warpaffine_cpu.py";
        if (!isFile(k.wa_kernels))
            k.wa_error = k.wa_kernels + " not found";
        k.python = envStr("OPENCV_TRITON_PYTHON");
        if (k.python.empty())
            k.python = OPENCV_TRITON_PYTHON_DEFAULT;
        k.pythonpath = envStr("OPENCV_TRITON_PYTHONPATH");
        if (k.pythonpath.empty())
            k.pythonpath = OPENCV_TRITON_PYTHONPATH_DEFAULT;
        k.compiler = envStr("OPENCV_TRITON_COMPILER");
        if (k.compiler.empty())
            k.compiler = OPENCV_TRITON_COMPILER_DEFAULT;
        k.cache = envStr("OPENCV_TRITON_CACHE_DIR");
        if (k.cache.empty())
        {
            const std::string xdg = envStr("XDG_CACHE_HOME"), home = envStr("HOME");
            k.cache =
                (!xdg.empty() ? xdg : (home.empty() ? std::string("/tmp") : home + "/.cache")) +
                "/opencv/triton";
        }
        mkdirs(k.cache);
        const std::string t = envStr("OPENCV_TRITON_COMPILE_TIMEOUT");
        if (!t.empty())
            k.timeout_s = std::atof(t.c_str());
        if (k.error.empty() && !sha256_file(k.helper, k.helper_sha256))
            k.error = "cannot read " + k.helper;
        if (k.error.empty() && !sha256_file(k.kernels, k.source_sha256))
            k.error = "cannot read " + k.kernels;
        if (k.cvt_error.empty() && !sha256_file(k.cvt_kernels, k.cvt_source_sha256))
            k.cvt_error = "cannot read " + k.cvt_kernels;
        if (k.wa_error.empty() && !sha256_file(k.wa_kernels, k.wa_source_sha256))
            k.wa_error = "cannot read " + k.wa_kernels;
        return k;
    }();
    return c;
}

HelperCommand helperCommand(const Config &c)
{
    HelperCommand h;
    h.python = c.python;
    h.helper = c.helper;
    h.timeout_s = c.timeout_s;
    const std::string path = envStr("PATH"), home = envStr("HOME");
    h.env = {"PATH=" + (path.empty() ? std::string("/usr/bin:/bin") : path),
             "HOME=" + (home.empty() ? std::string("/tmp") : home),
             "PYTHONPATH=" + c.pythonpath, "CUDA_VISIBLE_DEVICES=", "LC_ALL=C"};   // the helper needs no device
    for (const char *name : {"TRITON_PTXAS_PATH", "TRITON_PTXAS_BLACKWELL_PATH"})
    {
        const std::string value = envStr(name);
        if (!value.empty())
            h.env.push_back(std::string(name) + "=" + value);
    }
    const std::string budget = envStr("OPENCV_TRITON_CACHE_MAX_BYTES");
    if (!budget.empty())
        h.env.push_back("OPENCV_TRITON_CACHE_MAX_BYTES=" + budget);
    return h;
}
// --------------------------------------------------------------------- CUDA

std::string cuErr(CUresult r)
{
    const char* s = nullptr;
    cuGetErrorName(r, &s);
    return s ? std::string(s) : ("CUresult " + std::to_string(static_cast<int>(r)));
}
Status error(Reason r, const std::string &msg)
{
    Status s;
    s.code = Code::Error;
    s.reason = r;
    s.message = msg;
    return s;
}

struct CtxGuard
{
    bool pushed = false, valid = false;
    explicit CtxGuard(CUcontext c)
    {
        CUcontext cur = nullptr;
        if (cuCtxGetCurrent(&cur) != CUDA_SUCCESS)
            return;
        if (c && cur == c)
            valid = true;
        else if (c)
            valid = pushed = cuCtxPushCurrent(c) == CUDA_SUCCESS;
    }
    ~CtxGuard()
    {
        if (pushed)
        {
            CUcontext p;
            cuCtxPopCurrent(&p);
        }
    }
};
ContextLife contextLife(CUcontext c, std::uint64_t gen)
{
    if (!c)
        return ContextLife::Gone;
    unsigned long long id = 0;
    const CUresult result = cuCtxGetId(c, &id);
    if (result == CUDA_SUCCESS)
        return id == gen ? ContextLife::Alive : ContextLife::Gone;
    if (result == CUDA_ERROR_INVALID_CONTEXT || result == CUDA_ERROR_CONTEXT_IS_DESTROYED ||
        result == CUDA_ERROR_DEINITIALIZED)
        return ContextLife::Gone;
    return ContextLife::Unknown;
}

PrimaryOwners<CUcontext> &primaryOwners()
{
    static auto *owners = new PrimaryOwners<CUcontext>();
    return *owners;
}

CUresult primaryContext(int device, CUcontext &context)
{
    return static_cast<CUresult>(
        primaryOwners().get(device, context,
                            [](CUcontext &out, int ordinal)
                            {
                                CUdevice dev;
                                CUresult result = cuDeviceGet(&dev, ordinal);
                                if (result == CUDA_SUCCESS)
                                    result = cuDevicePrimaryCtxRetain(&out, dev);
                                return static_cast<int>(result);
                            }));
}

struct CleanupDiagnostics
{
    std::atomic<long long> errors{0};
    std::mutex mutex;
    std::string last;
};
CleanupDiagnostics &cleanupDiagnostics()
{
    static auto *diagnostics = new CleanupDiagnostics();
    return *diagnostics;
}
void cleanupError(const std::string &message)
{
    auto &d = cleanupDiagnostics();
    ++d.errors;
    std::lock_guard<std::mutex> lock(d.mutex);
    d.last = message;
    std::fprintf(stderr, "OpenCV Triton resource retained: %s\n", message.c_str());
}
Completion eventCompletion(CUevent event)
{
    const CUresult result = cuEventQuery(event);
    if (result == CUDA_SUCCESS)
        return Completion::Complete;
    if (result == CUDA_ERROR_NOT_READY)
        return Completion::NotReady;
    cleanupError("cuEventQuery: " + cuErr(result));
    return Completion::Error;
}

bool driverReady()
{
    static const bool ok = cuInit(0) == CUDA_SUCCESS;
    return ok;
}

// --------------------------------------------------------------- resources

std::atomic<long long> g_module_frees{0}, g_table_frees{0};
std::atomic<std::size_t> g_live_table_bytes{0}, g_graph_table_bytes{0};

struct ModuleRes
{
    CUcontext ctx = nullptr;
    std::uint64_t gen = 0;
    CUmodule mod = nullptr;
    CUfunction fn = nullptr;
    Manifest man;
    std::string dir;
    bool cleanup_failed = false;
    bool had_error = false;
    bool failed() const
    {
        return had_error;
    }
    void noteError(const std::string &message)
    {
        if (!had_error)
            cleanupError(message);
        had_error = true;
    }
    bool release()
    {
        const ContextLife life = contextLife(ctx, gen);
        if (life == ContextLife::Gone)
        {
            ++g_module_frees;
            return true;
        }
        if (life == ContextLife::Unknown)
        {
            noteError("module context completion unknown");
            return false;
        }
        if (cleanup_failed)
            return false;
        CtxGuard guard(ctx);
        if (!guard.valid)
        {
            noteError("cannot enter module context");
            return false;
        }
        if (mod)
        {
            const CUresult result = cuModuleUnload(mod);
            if (result != CUDA_SUCCESS)
            {
                cleanup_failed = true;
                noteError("cuModuleUnload outcome unknown; held until context destruction: " +
                          cuErr(result));
                return false;
            }
            mod = nullptr;
        }
        ++g_module_frees;
        return true;
    }
};

struct TableRes
{
    CUcontext ctx = nullptr;
    std::uint64_t gen = 0;
    CUdeviceptr base = 0;
    std::vector<unsigned char> host;
    CUevent completed = nullptr;
    bool recorded = false, allocated = false, captured = false, cleanup_failed = false;
    bool had_error = false;
    std::map<std::string, std::size_t> offset;
    int xmax = 0, kx = 0, ky = 0;

    bool failed() const
    {
        return had_error;
    }
    void noteError(const std::string &message)
    {
        if (!had_error)
            cleanupError(message);
        had_error = true;
    }
    void markAllocated(bool inGraph)
    {
        allocated = true;
        captured = inGraph;
        (captured ? g_graph_table_bytes : g_live_table_bytes).fetch_add(host.size());
    }
    bool forget()
    {
        (captured ? g_graph_table_bytes : g_live_table_bytes).fetch_sub(host.size());
        ++g_table_frees;
        return true;
    }
    bool release()
    {
        if (!allocated)
            return true;
        // The driver owns captured alloc/free nodes. The graph user object
        // keeps the upload source alive through its last executable and replay.
        if (captured)
            return forget();

        const ContextLife life = contextLife(ctx, gen);
        if (life == ContextLife::Gone)
            return forget();
        if (life == ContextLife::Unknown)
        {
            noteError("table context completion unknown");
            return false;
        }
        if (cleanup_failed)
            return false;
        CtxGuard guard(ctx);
        if (!guard.valid || !recorded)
        {
            noteError("cannot verify table completion");
            return false;
        }
        const Completion done = eventCompletion(completed);
        if (done != Completion::Complete)
        {
            if (done == Completion::Error)
                had_error = true;
            return false;
        }
        const CUresult r = cuEventDestroy(completed);
        if (r != CUDA_SUCCESS)
        {
            cleanup_failed = true;
            noteError("table completion event destruction failed: " + cuErr(r));
            return false;
        }
        return forget();
    }

    void finish(CUstream stream)
    {
        if (!base)
            return;
        CUresult r = cuMemFreeAsync(base, stream);
        base = 0; // do not retry an uncertain free
        if (r == CUDA_SUCCESS && !captured)
        {
            r = cuEventCreate(&completed, CU_EVENT_DISABLE_TIMING);
            if (r == CUDA_SUCCESS)
                r = cuEventRecord(completed, stream);
            recorded = r == CUDA_SUCCESS;
        }
        if (r != CUDA_SUCCESS)
        {
            cleanup_failed = true;
            noteError("cannot retire table on its submission stream: " + cuErr(r));
        }
    }
    CUdeviceptr at(const char *name) const
    {
        const auto found = offset.find(name);
        return found == offset.end() ? 0 : base + found->second;
    }
};

thread_local bool recordingCapture = false;
struct CaptureScope
{
    bool previous;
    explicit CaptureScope(bool capture) : previous(recordingCapture)
    {
        recordingCapture = capture;
    }
    ~CaptureScope()
    {
        recordingCapture = previous;
    }
};

template <class T> Retirement<T> &retired()
{
    static auto *queue = new Retirement<T>();
    return *queue;
}
template <class T> std::shared_ptr<T> resource()
{
    return std::shared_ptr<T>(new T(),
                              [](T *value)
                              {
                                  if (recordingCapture)
                                      retired<T>().hold(value);
                                  else
                                      retired<T>().dispose(value);
                              });
}
// The native graph and every executable made from it share this owner.
struct CaptureResources
{
    std::shared_ptr<ModuleRes> module;
    std::shared_ptr<TableRes> table;
    CaptureResources *next = nullptr;
};

std::atomic<CaptureResources *> completedCaptures{nullptr};
std::atomic<long long> liveCaptures{0};

void captureDestroyed(void *userData)
{
    // A driver destructor cannot call driver APIs. Publish without blocking;
    // a normal host call will release the module reference.
    auto *owner = static_cast<CaptureResources *>(userData);
    owner->next = completedCaptures.load();
    while (!completedCaptures.compare_exchange_weak(owner->next, owner))
    {
    }
    --liveCaptures;
}

void collectCaptures()
{
    CaptureResources *owner = completedCaptures.exchange(nullptr);
    while (owner)
    {
        CaptureResources *next = owner->next;
        delete owner;
        owner = next;
    }
}

Status retainCapture(CUstream stream, const std::shared_ptr<ModuleRes> &module,
                     const std::shared_ptr<TableRes> &table)
{
    CUgraph graph = nullptr;
    CUstreamCaptureStatus captureStatus;
    CUresult r = cuStreamGetCaptureInfo_v2(stream, &captureStatus, nullptr, &graph, nullptr, nullptr);
    if (r != CUDA_SUCCESS || !graph)
        return error(Reason::LaunchFailed, "cannot identify the graph recording this launch");
    auto owner = std::make_unique<CaptureResources>(CaptureResources{module, table});
    CUuserObject object = nullptr;
    r = cuUserObjectCreate(&object, owner.get(), captureDestroyed, 1, CU_USER_OBJECT_NO_DESTRUCTOR_SYNC);
    if (r != CUDA_SUCCESS)
        return error(Reason::LaunchFailed, "cuUserObjectCreate: " + cuErr(r));
    ++liveCaptures;
    owner.release();
    r = cuGraphRetainUserObject(graph, object, 1, CU_GRAPH_USER_OBJECT_MOVE);
    if (r != CUDA_SUCCESS)
    {
        const CUresult release = cuUserObjectRelease(object, 1);
        if (release != CUDA_SUCCESS)
            cleanupError("cuUserObjectRelease: " + cuErr(release));
        return error(Reason::LaunchFailed, "cuGraphRetainUserObject: " + cuErr(r));
    }
    Status ok;
    ok.code = Code::Prepared;
    return ok;
}

void retryRetired(bool skip)
{
    if (!skip)
        collectCaptures();
    retired<TableRes>().retry(skip);
    retired<ModuleRes>().retry(skip);
}

struct Pending
{
    CUcontext ctx;
    std::uint64_t gen;
    CUevent done;
    bool query_error_reported = false;
    std::vector<std::shared_ptr<void>> keep; // what this launch reads: freed only after `done`
};

template <class V> struct Lru
{
    std::size_t cap;
    std::list<std::pair<std::string, std::shared_ptr<V>>> items;
    std::unordered_map<std::string,
                       typename std::list<std::pair<std::string, std::shared_ptr<V>>>::iterator>
        index;
    explicit Lru(std::size_t c) : cap(c)
    {
    }
    std::shared_ptr<V> get(const std::string &k)
    {
        auto it = index.find(k);
        if (it == index.end())
            return nullptr;
        items.splice(items.begin(), items, it->second);
        return it->second->second;
    }
    void put(const std::string &k, std::shared_ptr<V> v, std::vector<std::shared_ptr<V>> &evicted)
    {
        items.emplace_front(k, std::move(v));
        index[k] = items.begin();
        shrink(evicted);
    }
    void shrink(std::vector<std::shared_ptr<V>> &evicted)
    {
        while (items.size() > cap)
        {
            evicted.push_back(std::move(items.back().second));
            index.erase(items.back().first);
            items.pop_back();
        }
    }
};

struct State
{
    std::mutex mu;
    Lru<ModuleRes> modules{64};
    std::map<CUdevice, CUmemoryPool> tablePools;
    std::list<Pending> pending;
    std::list<Pending> failed_events;     // completion proven; never retry an uncertain destroy
    detail::RuntimeStats st;
    std::map<std::string, std::shared_ptr<std::mutex>> compile_mu;
    bool poison = false;
};

State &S()
{
    static State *s = new State(); // never destroyed: process exit may follow CUDA teardown
    return *s;
}

constexpr std::size_t tablePoolCapacity = 32 * 1024 * 1024;

std::size_t tablePoolRetention()
{
    static const std::size_t budget = []
    {
        const std::string value = envStr("OPENCV_TRITON_TABLE_POOL_RETAIN_BYTES");
        if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos)
            return tablePoolCapacity;
        const auto requested = std::strtoull(value.c_str(), nullptr, 10);
        return requested > tablePoolCapacity ? tablePoolCapacity : static_cast<std::size_t>(requested);
    }();
    return budget;
}

template <class Props>
auto limitTablePool(Props &props, int) -> decltype(props.maxSize = tablePoolCapacity, bool())
{
    props.maxSize = tablePoolCapacity;
    return true;
}

template <class Props>
bool limitTablePool(Props &, long)
{
    return false; // This SDK cannot specify a hard pool limit.
}

CUmemoryPool tablePool(std::uint64_t retain)
{
    CUdevice device;
    if (cuCtxGetDevice(&device) != CUDA_SUCCESS)
        return nullptr;

    State &s = S();
    std::lock_guard<std::mutex> lock(s.mu);
    const auto slot = s.tablePools.emplace(device, nullptr);
    CUmemoryPool &pool = slot.first->second;
    if (slot.second)
    {
        // A device-scoped pool lives with the runtime. It holds storage only.
        CUmemPoolProps props{};
        props.allocType = CU_MEM_ALLOCATION_TYPE_PINNED;
        props.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        props.location.id = device;
        if (limitTablePool(props, 0))
        {
            CUmemoryPool created = nullptr;
            if (cuMemPoolCreate(&created, &props) == CUDA_SUCCESS)
            {
                if (cuMemPoolSetAttribute(created, CU_MEMPOOL_ATTR_RELEASE_THRESHOLD, &retain) == CUDA_SUCCESS)
                    pool = created;
                else
                    (void)cuMemPoolDestroy(created);
            }
        }
    }
    return pool;
}

CUresult allocateTableMemory(CUdeviceptr *base, std::size_t bytes, CUstream stream)
{
    const std::size_t retain = recordingCapture ? 0 : tablePoolRetention();
    // A request exactly at the pool limit can round up to a second backing
    // block on HIP. Leave such requests to the stream's current allocator.
    if (retain != 0 && bytes < tablePoolCapacity)
    {
        if (CUmemoryPool pool = tablePool(retain))
        {
            const CUresult result = cuMemAllocFromPoolAsync(base, bytes, pool, stream);
            if (result != CUDA_ERROR_OUT_OF_MEMORY && result != CUDA_ERROR_NOT_SUPPORTED)
                return result;
        }
    }
    // Overflow and graph-owned allocations follow the original stream path.
    return cuMemAllocAsync(base, bytes, stream);
}

// Counts only. The caller's vector is destroyed AFTER it releases the state mutex: unloading a
// module blocks until the context's in-flight work has drained (measured), and must not hold
// up every other thread using the runtime.
template <class V>
void countEvicted(const std::vector<std::shared_ptr<V>> &ev, long long &counter,
                  long long &deferred)
{
    for (const auto &r : ev)
    {
        ++counter;
        if (r.use_count() > 1)
            ++deferred; // an in-flight launch still holds it
    }
}

// True when `stream` is inside a capture region. cuStreamIsCapturing is legal there, unlike
// cuEventQuery: querying any event while capturing invalidates the whole capture
// (CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED).
bool capturing(CUstream stream)
{
    if (!stream)
        return false;
    CUstreamCaptureStatus st = CU_STREAM_CAPTURE_STATUS_NONE;
    return cuStreamIsCapturing(stream, &st) == CUDA_SUCCESS && st != CU_STREAM_CAPTURE_STATUS_NONE;
}

// Non-captured work is tracked by a completion event. Captured work
// already has a native graph owner before its kernel is recorded.
Status finishLaunch(State &s, CUcontext ctx, std::uint64_t gen, CUstream stream,
                    const std::shared_ptr<ModuleRes> &mod,
                    const std::string &route, const std::string &key, const std::string &artifact)
{
    std::lock_guard<std::mutex> lk(s.mu);
    ++s.st.launches;
    s.st.last_route = route;
    s.st.last_key = mod->man.key_text.empty() ? key : mod->man.key_text;
    s.st.last_artifact = artifact;

    if (recordingCapture)
    {
        ++s.st.capture_launches;
        Status ok;
        ok.code = Code::Submitted;
        ok.submitted = true;
        return ok;
    }

    CUevent done = nullptr;
    CUresult r = cuEventCreate(&done, CU_EVENT_DISABLE_TIMING);
    if (r == CUDA_SUCCESS)
        r = cuEventRecord(done, stream);
    if (r != CUDA_SUCCESS)
    {
        // Cannot observe completion: keep the resources for the life of the process rather than
        // risk freeing what the launch may still read.
        if (done)
            cuEventDestroy(done);
        Pending hold;
        hold.ctx = ctx;
        hold.gen = gen;
        hold.done = nullptr;
        hold.keep.push_back(mod);
        s.pending.push_back(std::move(hold));
        s.st.pending = static_cast<long long>(s.pending.size());
        cleanupError("completion marker failed; resources held until context destruction: " +
                     cuErr(r));
        Status e = error(Reason::LaunchFailed, "completion event: " + cuErr(r));
        e.submitted = true;
        return e;
    }
    Pending p;
    p.ctx = ctx;
    p.gen = gen;
    p.done = done;
    p.keep.push_back(mod);
    s.pending.push_back(std::move(p));
    s.st.pending = static_cast<long long>(s.pending.size());
    Status ok;
    ok.code = Code::Submitted;
    return ok;
}

// Same rule: what a completed launch held is moved to `released`, destroyed after the unlock.
//
// `skipQuery` is set when the caller is capturing: reaping is a bookkeeping optimisation, and
// doing it must never be allowed to break a capture. Pending entries simply stay pending until
// a later, non-capturing call.
Status reapLocked(State &s, std::vector<std::shared_ptr<void>> &released, bool skipQuery = false)
{
    Status result;
    result.code = Code::Prepared;
    if (skipQuery)
        return result; // No query of any event/context while capturing.
    for (auto event = s.failed_events.begin(); event != s.failed_events.end();)
    {
        if (contextLife(event->ctx, event->gen) == ContextLife::Gone)
            event =
                s.failed_events.erase(event); // context owns the native event; no stale API call
        else
            ++event;
    }
    for (auto it = s.pending.begin(); it != s.pending.end();)
    {
        const ContextLife life = contextLife(it->ctx, it->gen);
        const Reclaim decision = completionDecision(false, life,
                                                    [&]()
                                                    {
                                                        if (!it->done)
                                                            return Completion::Error;
                                                        CtxGuard guard(it->ctx);
                                                        return guard.valid
                                                                   ? eventCompletion(it->done)
                                                                   : Completion::Error;
                                                    });
        if (decision != Reclaim::Release)
        {
            if (decision == Reclaim::Error)
            {
                result =
                    error(Reason::LaunchFailed,
                          "completion unknown; pending resources retained (retry reapCompleted)");
                if (!it->query_error_reported)
                {
                    cleanupError(result.message);
                    it->query_error_reported = true;
                }
            }
            ++it;
            continue;
        }
        if (life == ContextLife::Alive && it->done)
        {
            CtxGuard guard(it->ctx);
            if (!guard.valid)
            {
                result = error(Reason::ContextMismatch, "cannot enter completed event context");
                ++it;
                continue;
            }
            const CUresult destroyed = cuEventDestroy(it->done);
            if (destroyed != CUDA_SUCCESS)
            {
                Pending failed;
                failed.ctx = it->ctx;
                failed.gen = it->gen;
                failed.done = it->done;
                s.failed_events.push_back(std::move(failed));
                result =
                    error(Reason::LaunchFailed,
                          "completed event destruction failed; handle retained without retry: " +
                              cuErr(destroyed));
                cleanupError(result.message);
                // GPU completion is proven: module/table leases can be released safely.
                // Only the uncertain native event handle stays until context destruction.
            }
        }
        released.insert(released.end(), it->keep.begin(), it->keep.end());
        it = s.pending.erase(it);
    }
    s.st.pending = static_cast<long long>(s.pending.size());
    return result;
}

Status currentContext(int device, CUcontext &ctx, std::uint64_t &gen)
{
    if (!driverReady())
        return error(Reason::ToolchainUnavailable, "cuInit failed");
    ctx = nullptr;
    CUresult current = cuCtxGetCurrent(&ctx);
    if (current != CUDA_SUCCESS)
        return error(Reason::ContextMismatch, "cuCtxGetCurrent: " + cuErr(current));
    if (!ctx)
    {
        CUresult r = primaryContext(device, ctx);
        if (r == CUDA_SUCCESS)
            r = cuCtxSetCurrent(ctx);
        // The registry owns the single process-lifetime retain, including when SetCurrent
        // fails. Repeated/short-lived threads borrow it, never retain a thread-local copy.
        if (r != CUDA_SUCCESS)
            return error(Reason::ContextMismatch,
                         "no context for device " + std::to_string(device) + ": " + cuErr(r));
    }
    CUdevice cd;
    if (cuCtxGetDevice(&cd) != CUDA_SUCCESS || static_cast<int>(cd) != device)
        return error(Reason::ContextMismatch,
                     "the current context is not on device " + std::to_string(device));
    unsigned long long id = 0;
    if (cuCtxGetId(ctx, &id) != CUDA_SUCCESS) return error(Reason::ContextMismatch, "cuCtxGetId failed");
    gen = id; // unique for the context's lifetime and never reused, unlike the handle value
    Status ok;
    ok.code = Code::Prepared;
    return ok;
}

// ---------------------------------------------------------------- modules

std::shared_ptr<ModuleRes> moduleFor(KernelKey key, CUcontext ctx, std::uint64_t gen,
                                     Status &st, const std::string &kernels_source)
{
    const Config &c = config();
    static const CompileOutcome identity = [&]()
    {
        if (::access(c.python.c_str(), X_OK) == 0)
            return identify_toolchain(helperCommand(c), c.cache, key.target.backend);

        // An installed cache can be deployed without Python. Select only its
        // explicitly pinned toolchain, or the one recorded at configure time.
        CompileOutcome installed;
        installed.toolchain_id = envStr("OPENCV_TRITON_TOOLCHAIN_ID");
        if (installed.toolchain_id.empty() && c.pythonpath == OPENCV_TRITON_PYTHONPATH_DEFAULT)
            installed.toolchain_id = OPENCV_TRITON_TOOLCHAIN_ID_DEFAULT;
        installed.status = is_sha256(installed.toolchain_id)
                               ? Status{Code::Prepared, Reason::None, {}}
                               : error(Reason::ToolchainUnavailable, "no installed compiler identity");
        return installed;
    }();
    if (!identity.status.ok())
    {
        st = identity.status;
        return nullptr;
    }
    static const std::size_t budget = cache_budget_bytes(envStr("OPENCV_TRITON_CACHE_MAX_BYTES"));
    static const Status maintenance = maintain_cache(helperCommand(c), c.cache, budget);
    if (!maintenance.ok())
    {
        st = maintenance;
        return nullptr;
    }
    static const int driverVersion = []()
    {
        int version = 0;
        (void)cuDriverGetVersion(&version);
        return version;
    }();
    key.toolchain.toolchain_id = identity.toolchain_id;
    key.toolchain.helper_sha256 = c.helper_sha256;
    key.toolchain.driver_version = driverVersion;
    State &s = S();
    const std::string text = key.text();
    const std::string mk = std::to_string(gen) + "|" + text;
    std::shared_ptr<std::mutex> kmu;
    {
        std::lock_guard<std::mutex> lk(s.mu);
        if (auto m = s.modules.get(mk))
        {
            ++s.st.module_hits;
            return m;
        }
        auto &slot = s.compile_mu[text];
        if (!slot)
            slot = std::make_shared<std::mutex>();
        kmu = slot;
    }
    std::lock_guard<std::mutex> klk(*kmu); // one lookup / compile per key in this process
    {
        std::lock_guard<std::mutex> lk(s.mu);
        if (auto m = s.modules.get(mk))
        {
            ++s.st.module_hits;
            return m;
        }
    }
    const std::string dir = c.cache + "/" + key_digest(key);
    Manifest man;
    std::string why;
    CacheLock cacheLock;
    if (!cacheLock.acquire(c.cache, false))
    {
        st = error(Reason::CompileFailed, "cannot lock the artifact cache");
        return nullptr;
    }
    bool from_disk = verify_artifact(dir, text, man, why, budget);
    if (!from_disk)
    {
        // Recheck after upgrading. Another process may have published this
        // key while we waited for exclusive ownership of the cache.
        if (!cacheLock.acquire(c.cache, true))
        {
            st = error(Reason::CompileFailed, "cannot lock the artifact cache for publication");
            return nullptr;
        }
        from_disk = verify_artifact(dir, text, man, why, budget);
        if (!from_disk)
        {
            if (isDir(dir))
            {
                std::lock_guard<std::mutex> lk(s.mu);
                ++s.st.disk_rejected;
            }
            HelperCommand command = helperCommand(c);
            command.cache_lock_fd = cacheLock.fd();
            CompileOutcome o = compile_key(command, key, kernels_source, c.cache, budget);
            if (!o.status.ok())
            {
                st = o.status;
                return nullptr;
            }
            {
                std::lock_guard<std::mutex> lk(s.mu);
                if (o.kind == "compiled")
                    ++s.st.helper_compiles;
                else
                    ++s.st.helper_cached;
            }
            if (!verify_artifact(o.artifact_dir, text, man, why, budget))
            {
                st = error(Reason::ManifestInvalid, why);
                return nullptr;
            }
        }
    }
    if (!launch_abi_ok(man, why))
    {
        st = error(Reason::ManifestInvalid, why);
        return nullptr;
    } // before any launch
    std::string bin;
    if (!read_file(dir + "/" + man.binary_file, bin) || sha256_hex(bin) != man.binary_sha256)
    {
        st = error(Reason::ManifestInvalid, "binary changed after verification");
        return nullptr;
    }
    if (from_disk)
        touch_cached_artifact(dir);
    cacheLock.release();
    auto m = resource<ModuleRes>();
    m->ctx = ctx;
    m->gen = gen;
    m->man = man;
    m->dir = dir;
    CUresult r = cuModuleLoadData(&m->mod, bin.data());
    if (r == CUDA_SUCCESS) r = cuModuleGetFunction(&m->fn, m->mod, man.function.c_str());
    if (r == CUDA_SUCCESS && man.shared_bytes > 48 * 1024)
        r = cuFuncSetAttribute(m->fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, man.shared_bytes);
    if (r != CUDA_SUCCESS)
    {
        st = error(Reason::LoadFailed, "loading " + dir + ": " + cuErr(r));
        return nullptr;
    }
    std::vector<std::shared_ptr<ModuleRes>> ev;
    {
        std::lock_guard<std::mutex> lk(s.mu);
        ++s.st.module_loads;
        if (from_disk)
            ++s.st.disk_hits;
        s.modules.put(mk, m, ev);
        countEvicted(ev, s.st.module_evictions, s.st.deferred);
    }
    return m;
}

// ----------------------------------------------------------------- tables

void pack(std::vector<unsigned char> &host, std::map<std::string, std::size_t> &off,
          const char *name, const void *data, std::size_t bytes)
{
    const std::size_t at = (host.size() + 255) / 256 * 256;
    host.resize(at + bytes);
    if (bytes)
        std::memcpy(host.data() + at, data, bytes);
    off[name] = at;
}

// Coordinate and coefficient tables shared by the runtime and test reference, matching
// the formulas used by the generic OpenCV resize implementation.
void buildTables(const Normalized &n, TableRes &t)
{
    const ref::Route k = n.route.kind;
    if (k == ref::ROUTE_NEAREST)
    {
        const double ifx = 1.0 / n.inv_x, ify = 1.0 / n.inv_y; // resizeNN: 1./fx
        std::vector<int> xo(n.dst_w), yo(n.dst_h);
        for (int x = 0; x < n.dst_w; ++x)
            xo[x] = std::min(static_cast<int>(std::floor(x * ifx)), n.src_w - 1);
        for (int y = 0; y < n.dst_h; ++y)
            yo[y] = std::min(static_cast<int>(std::floor(y * ify)), n.src_h - 1);
        pack(t.host, t.offset, "xofs", xo.data(), xo.size() * 4);
        pack(t.host, t.offset, "yofs", yo.data(), yo.size() * 4);
    }
    else if (k == ref::ROUTE_LINEAR || k == ref::ROUTE_CUBIC)
    {
        const int ks = k == ref::ROUTE_CUBIC ? 4 : 2;
        const ref::Axis ax =
            ref::generic_axis(n.dst_w, n.src_w, n.inv_x, ks, n.route.area_mode, true);
        const ref::Axis ay =
            ref::generic_axis(n.dst_h, n.src_h, n.inv_y, ks, n.route.area_mode, false);
        t.xmax = ax.xmax;
        pack(t.host, t.offset, "xofs", ax.ofs.data(), ax.ofs.size() * 4);
        pack(t.host, t.offset, "yofs", ay.ofs.data(), ay.ofs.size() * 4);
        if (n.type == ElemType::F32)
        {
            pack(t.host, t.offset, "ax", ax.coeffs.data(), ax.coeffs.size() * 4);
            pack(t.host, t.offset, "by", ay.coeffs.data(), ay.coeffs.size() * 4);
            pack(t.host, t.offset, "byf", ay.coeffs.data(), ay.coeffs.size() * 4);
        }
        else
        {
            const std::vector<int> axi = ref::fixed_coeffs(ax.coeffs),
                                   byi = ref::fixed_coeffs(ay.coeffs);
            std::vector<float> byf(byi.size());
            const float sc = 1.0f / static_cast<float>(2048 * 2048); // exact power of two
            for (std::size_t i = 0; i < byi.size(); ++i)
                byf[i] = static_cast<float>(byi[i]) * sc;
            pack(t.host, t.offset, "ax", axi.data(), axi.size() * 4);
            pack(t.host, t.offset, "by", byi.data(), byi.size() * 4);
            pack(t.host, t.offset, "byf", byf.data(), byf.size() * 4);
        }
    }
    else if (k == ref::ROUTE_AREA)
    {
        const ref::AreaTab tx = ref::area_tab(n.src_w, n.dst_w, 1.0 / n.inv_x);
        const ref::AreaTab ty = ref::area_tab(n.src_h, n.dst_h, 1.0 / n.inv_y);
        t.kx = tx.taps;
        t.ky = ty.taps;
        pack(t.host, t.offset, "xs", tx.src_index.data(), tx.src_index.size() * sizeof(int));
        pack(t.host, t.offset, "xa", tx.alpha.data(), tx.alpha.size() * sizeof(float));
        pack(t.host, t.offset, "xc", tx.count.data(), tx.count.size() * sizeof(int));
        pack(t.host, t.offset, "ys", ty.src_index.data(), ty.src_index.size() * sizeof(int));
        pack(t.host, t.offset, "ya", ty.alpha.data(), ty.alpha.size() * sizeof(float));
        pack(t.host, t.offset, "yc", ty.count.data(), ty.count.size() * sizeof(int));
    }
    if (t.host.empty())
        t.host.resize(16);
}

struct TableUse
{
    CUstream stream;
    std::shared_ptr<TableRes> table;

    explicit TableUse(CUstream stream_) : stream(stream_) {}
    ~TableUse()
    {
        if (table)
            table->finish(stream);
    }

    Status upload(CUcontext ctx, std::uint64_t gen)
    {
        TableRes &t = *table;
        t.ctx = ctx;
        t.gen = gen;
        if (recordingCapture)
        {
            // Attach before recording the upload so partial/failed captures
            // cannot leave a copy node referring to freed host bytes.
            Status status = retainCapture(stream, {}, table);
            if (!status.ok())
                return status;
        }

        CUdeviceptr base = 0;
        CUresult r = allocateTableMemory(&base, t.host.size(), stream);
        if (r != CUDA_SUCCESS)
            return error(Reason::DeviceAlloc, "stream-ordered table allocation: " + cuErr(r));
        t.base = base;
        t.markAllocated(recordingCapture);

        bool poison;
        {
            State &s = S();
            std::lock_guard<std::mutex> lk(s.mu);
            poison = s.poison;
        }
        if (poison)
            r = cuMemsetD8Async(base, 0xFF, t.host.size(), stream);
        if (r == CUDA_SUCCESS)
            r = cuMemcpyHtoDAsync(base, t.host.data(), t.host.size(), stream);
        if (r != CUDA_SUCCESS)
            return error(Reason::DeviceAlloc, "table upload: " + cuErr(r));
        State &s = S();
        std::lock_guard<std::mutex> lk(s.mu);
        ++s.st.table_uploads;
        Status ok;
        ok.code = Code::Prepared;
        return ok;
    }

    CUdeviceptr at(const char *name) const
    {
        return table ? table->at(name) : 0;
    }
};

Status finishTableUse(Status status, TableUse &use)
{
    if (use.table)
    {
        use.table->finish(use.stream);
        if (status.ok() && use.table->failed())
        {
            Status cleanup = error(Reason::LaunchFailed, "stream-ordered table release failed");
            cleanup.submitted = status.submitted;
            return cleanup;
        }
    }
    return status;
}

// ----------------------------------------------------------------- launch

struct Arg
{
    char kind = 'p'; // p pointer, i int32, f float32
    CUdeviceptr p = 0;
    int i = 0;
    float f = 0;
};

Status launch(const std::shared_ptr<ModuleRes> &module, const std::map<std::string, Arg> &args,
              const unsigned grid[3], CUstream stream)
{
    if (recordingCapture)
    {
        const Status status = retainCapture(stream, module, {});
        if (!status.ok())
            return status;
    }
    const ModuleRes &m = *module;
    std::vector<Arg> values(m.man.abi.size());
    std::vector<void *> params(m.man.abi.size());
    for (std::size_t i = 0; i < m.man.abi.size(); ++i)
    {
        const ManifestParam &p = m.man.abi[i];
        Arg &v = values[i];
        if (p.null_pointer)
        {
            v.kind = 'p';
            v.p = 0;
        } // allowed by launch_abi_ok() at load
        else
        {
            auto it = args.find(p.name);
            if (it == args.end())
                return error(Reason::ManifestInvalid, "no value for kernel parameter " + p.name);
            v = it->second;
            const char want =
                p.type[0] == '*' ? 'p' : (p.type == "i32" ? 'i' : (p.type == "fp32" ? 'f' : '?'));
            if (want != v.kind)
                return error(Reason::ManifestInvalid,
                             "parameter " + p.name + " has type " + p.type);
        }
        params[i] = v.kind == 'p'
                        ? static_cast<void *>(&v.p)
                        : (v.kind == 'i' ? static_cast<void *>(&v.i) : static_cast<void *>(&v.f));
    }
    const CUresult r = cuLaunchKernel(m.fn, grid[0], grid[1], grid[2], static_cast<unsigned>(m.man.threads_per_block), 1, 1,
                                      static_cast<unsigned>(m.man.shared_bytes), stream, params.data(), nullptr);
    if (r != CUDA_SUCCESS) return error(Reason::LaunchFailed, "cuLaunchKernel: " + cuErr(r));
    Status ok;
    ok.code = Code::Submitted;
    ok.submitted = true;
    return ok;
}

// Build only the lookup tables actually referenced by this specialization.
void packHsvTables(TableRes &t, const cv_triton_color::CodeSpec &spec)
{
    const cv_triton_color::HsvTables hsv = spec.hrange == 256 ? cv_triton_color::hsv_tables_full()
                                                            : cv_triton_color::hsv_tables();
    pack(t.host, t.offset, "sdiv", hsv.sdiv.data(), hsv.sdiv.size() * sizeof(int));
    pack(t.host, t.offset, "hdiv", hsv.hdiv.data(), hsv.hdiv.size() * sizeof(int));
}

bool supportedResizeRoute(ref::Route r)
{
    return r == ref::ROUTE_COPY || r == ref::ROUTE_NEAREST || r == ref::ROUTE_LINEAR ||
           r == ref::ROUTE_CUBIC || r == ref::ROUTE_AREA_FAST || r == ref::ROUTE_AREA;
}

// The layout matches the constants used in the Lab/Luv kernels.
void packLabLuvTables(TableRes &t, const cv_triton_color::CodeSpec &spec)
{
    const bool isLuvFwd = spec.op == cv_triton_color::Op::Luv && !spec.inverse;
    const cv_triton_color::LabLuvTables &tab = cv_triton_color::labluv_tables();
    // t32: fixed-layout concat, in the order the kernel's offsets name. `pack` aligns each blob
    // to 256 bytes, which happens to match these offsets (they are all multiples of 256 entries
    // x 4 bytes) -- if an offset is ever added that is not, this needs a manual layout instead.
    {
        std::vector<int> t32(static_cast<std::size_t>(cv_triton_color::LabLuvLayout::t32_entries),
                             0);
        using L = cv_triton_color::LabLuvLayout;
        std::copy(tab.gamma.begin(), tab.gamma.end(), t32.begin() + L::gamma);
        std::copy(tab.cbrt.begin(), tab.cbrt.end(), t32.begin() + L::cbrt);
        std::copy(tab.yf.begin(), tab.yf.end(), t32.begin() + L::yf);
        std::copy(tab.abxz.begin(), tab.abxz.end(), t32.begin() + L::abxz);
        std::copy(tab.invgamma.begin(), tab.invgamma.end(), t32.begin() + L::invgamma);
        std::copy(tab.lu.begin(), tab.lu.end(), t32.begin() + L::lu);
        std::copy(tab.lv.begin(), tab.lv.end(), t32.begin() + L::lv);
        pack(t.host, t.offset, "t32", t32.data(), t32.size() * sizeof(int));
    }
    if (isLuvFwd)
        pack(t.host, t.offset, "t16", tab.luvLut.data(), tab.luvLut.size() * sizeof(short));
    else if (spec.op == cv_triton_color::Op::Luv && spec.inverse)
        pack(t.host, t.offset, "t64", tab.lvpl.data(), tab.lvpl.size() * sizeof(long long));
}

} // namespace

namespace runtime
{

Status contextIdentity(int device, std::uintptr_t &native, std::uint64_t &generation)
{
    CUcontext context = nullptr;
    const Status status = currentContext(device, context, generation);
    native = status.ok() ? reinterpret_cast<std::uintptr_t>(context) : 0;
    return status;
}

const char *name()
{
    return "cuda-jit";
}

bool deviceAvailable(int device)
{
    if (!driverReady())
        return false;
    int n = 0;
    return cuDeviceGetCount(&n) == CUDA_SUCCESS && device >= 0 && device < n;
}

Status resize(const ResizeRequest &req, const ExecContext &ex, std::string *routeName)
{
    Normalized n;
    Status st = normalize(req, n);
    if (!st.ok())
        return st;
    if (routeName)
        *routeName = ref::route_name(n.route.kind);
    if (!supportedResizeRoute(n.route.kind))
    {
        Status u;
        u.code = Code::Unsupported;
        u.reason = Reason::RouteNotEnabled;
        u.message =
            std::string("route ") + ref::route_name(n.route.kind) + " is not served by this build";
        return u;
    }
    const Config &c = config();
    if (!c.error.empty())
        return error(Reason::ToolchainUnavailable, c.error);
    CUcontext ctx;
    std::uint64_t gen = 0;
    st = currentContext(ex.ctx.device, ctx, gen);
    if (!st.ok())
        return st;
    const CUstream stream = reinterpret_cast<CUstream>(ex.stream);
    State &s = S();
    std::vector<std::shared_ptr<void>> released; // destroyed at return, outside the lock
    const bool isCapturing = capturing(stream);
    CaptureScope captureScope(isCapturing);
    retryRetired(isCapturing);
    if (cleanupDiagnostics().errors.load() != 0 &&
        (retired<TableRes>().hasFailure() || retired<ModuleRes>().hasFailure()))
        return error(
            Reason::LaunchFailed,
            "prior cleanup failed; resources retained (retry reapCompleted or restart after persistent driver errors)");
    {
        std::lock_guard<std::mutex> lk(s.mu);
        st = reapLocked(s, released, isCapturing);
    }
    if (!st.ok())
        return st;
    if (n.route.kind ==
        ref::ROUTE_COPY) // cv::resize: src.copyTo(dst). A copy, not a Triton launch.
    {
        CUDA_MEMCPY2D cp;
        std::memset(&cp, 0, sizeof cp);
        cp.srcMemoryType = CU_MEMORYTYPE_DEVICE; cp.srcDevice = req.src.ptr; cp.srcPitch = req.src.step;
        cp.dstMemoryType = CU_MEMORYTYPE_DEVICE; cp.dstDevice = req.dst.ptr; cp.dstPitch = req.dst.step;
        cp.WidthInBytes = req.src.row_bytes(); cp.Height = static_cast<std::size_t>(req.src.rows);
        const CUresult r = cuMemcpy2DAsync(&cp, stream);
        if (r != CUDA_SUCCESS)
            return error(Reason::LaunchFailed, "cuMemcpy2DAsync: " + cuErr(r));
        std::lock_guard<std::mutex> lk(s.mu);
        ++s.st.copies;
        s.st.last_route = "copy";
        Status ok;
        ok.code = Code::Submitted;
        ok.submitted = true;
        return ok;
    }
    CUdevice dev;
    cuCtxGetDevice(&dev);
    int major = 0, minor = 0, warp = 32;
    cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
    cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);
    cuDeviceGetAttribute(&warp, CU_DEVICE_ATTRIBUTE_WARP_SIZE, dev);
    Target target;
    target.backend = "cuda";
    target.arch = std::to_string(major * 10 + minor);
    target.warp_size = warp;
    Toolchain tc;
    tc.compiler = c.compiler;
    tc.source_sha256 = c.source_sha256;
    const LaunchShape shape = launch_shape(n, LaunchConfig{}, target, tc, 1, &req.src, &req.dst);

    std::shared_ptr<ModuleRes> mod = moduleFor(shape.key, ctx, gen, st, c.kernels);
    if (!mod)
        return st;
    TableUse tables(stream);
    if (n.route.kind != ref::ROUTE_AREA_FAST)
    {
        tables.table = resource<TableRes>();
        buildTables(n, *tables.table);
        st = tables.upload(ctx, gen);
        if (!st.ok())
            return finishTableUse(st, tables);
    }

    const std::size_t es = elem_size(n.type);
    std::map<std::string, Arg> a;
    auto ptr = [&](const char *k, CUdeviceptr v)
    {
        Arg x;
        x.kind = 'p';
        x.p = v;
        a[k] = x;
    };
    auto i32 = [&](const char *k, long long v)
    {
        Arg x;
        x.kind = 'i';
        x.i = static_cast<int>(v);
        a[k] = x;
    };
    auto f32 = [&](const char *k, float v)
    {
        Arg x;
        x.kind = 'f';
        x.f = v;
        a[k] = x;
    };
    ptr("src", req.src.ptr);
    ptr("dst", req.dst.ptr);
    i32("src_h", n.src_h);
    i32("src_w", n.src_w);
    i32("dst_h", n.dst_h);
    i32("W", static_cast<long long>(n.dst_w) * n.channels);
    i32("dst_w", n.dst_w);
    i32("src_rs", static_cast<long long>(req.src.step / es));
    i32("dst_rs", static_cast<long long>(req.dst.step / es));
    i32("src_bs", 0);
    i32("dst_bs", 0);
    if (shape.key.kernel == "_resize_cpu_nearest_kernel")
    {
        ptr("xofs", tables.at("xofs"));
        ptr("yofs", tables.at("yofs"));
    }
    else if (n.route.kind == ref::ROUTE_LINEAR || n.route.kind == ref::ROUTE_CUBIC)
    {
        ptr("xofs", tables.at("xofs"));
        ptr("ax", tables.at("ax"));
        ptr("yofs", tables.at("yofs"));
        ptr("by", tables.at("by"));
        ptr("byf", tables.at("byf"));
        i32("xmax", tables.table->xmax);
    }
    else if (n.route.kind == ref::ROUTE_AREA)
    {
        ptr("xs", tables.at("xs"));
        ptr("xa", tables.at("xa"));
        ptr("xc", tables.at("xc"));
        ptr("ys", tables.at("ys"));
        ptr("ya", tables.at("ya"));
        ptr("yc", tables.at("yc"));
        i32("KX", tables.table->kx);
        i32("KY", tables.table->ky);
    }
    else // area_fast
    {
        const int ix = n.route.ix, iy = n.route.iy;
        i32("dwidth1", static_cast<long long>(n.src_w / ix) * n.channels);
        f32("scale", 1.0f / static_cast<float>(ix * iy));
        i32("IX", ix);
        i32("IY", iy);
    }

    st = launch(mod, a, shape.grid, stream);
    if (st.ok())
        st = finishLaunch(s, ctx, gen, stream, mod, ref::route_name(n.route.kind),
                          shape.key.text(), mod->dir);
    return finishTableUse(st, tables);
}

// ------------------------------------------------------------------- cvtColor

// Row-pitched colour conversion. cvtcolor.cpp owns code/depth admission and compile keys;
// this runtime resolves the required lookup tables and submits the selected kernel.
Status cvtColor(const cv_triton_color::Request &req, const ExecContext &ex, std::string *opName)
{
    cv_triton_color::Normalized n;
    Status st = cv_triton_color::normalize(req, n);
    if (!st.ok())
        return st;
    const cv_triton_color::CodeSpec &spec = *n.spec;
    if (opName)
        *opName = spec.name;

    const Config &c = config();
    if (!c.error.empty())
        return error(Reason::ToolchainUnavailable, c.error);
    if (!c.cvt_error.empty())
        return error(Reason::ToolchainUnavailable, c.cvt_error);
    CUcontext ctx;
    std::uint64_t gen = 0;
    st = currentContext(ex.ctx.device, ctx, gen);
    if (!st.ok())
        return st;
    const CUstream stream = reinterpret_cast<CUstream>(ex.stream);
    State &s = S();
    std::vector<std::shared_ptr<void>> released;
    const bool isCapturing = capturing(stream);
    CaptureScope captureScope(isCapturing);
    retryRetired(isCapturing);
    if (cleanupDiagnostics().errors.load() != 0 &&
        (retired<TableRes>().hasFailure() || retired<ModuleRes>().hasFailure()))
        return error(
            Reason::LaunchFailed,
            "prior cleanup failed; resources retained (retry reapCompleted or restart after persistent driver errors)");
    {
        std::lock_guard<std::mutex> lk(s.mu);
        st = reapLocked(s, released, isCapturing);
    }
    if (!st.ok())
        return st;
    CUdevice dev;
    cuCtxGetDevice(&dev);
    int major = 0, minor = 0, warp = 32;
    cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
    cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);
    cuDeviceGetAttribute(&warp, CU_DEVICE_ATTRIBUTE_WARP_SIZE, dev);
    // The key, built exactly as cvtcolor.cpp describes it. The kernel's constexpr list is
    // spelled out here because KernelKey stores it as name/value pairs.
    KernelKey key;
    key.kernel = "_cvtcolor_cpu_kernel";
    key.signature = cv_triton_color::signature(n);
    key.cfg.block_h = 1;
    key.cfg.block_w = cv_triton_color::block_size(n);
    key.cfg.num_warps = cv_triton_color::num_warps(n);
    key.cfg.num_stages = 3;
    key.cfg.ry = 1;
    key.target.backend = "cuda";
    key.target.arch = std::to_string(major * 10 + minor);
    key.target.warp_size = warp;
    key.toolchain.compiler = c.compiler;
    key.toolchain.source_sha256 = c.cvt_source_sha256;
    key.constexprs = {
        {"BLOCK", key.cfg.block_w},
        {"BLUE", spec.blue},
        {"DCN", spec.dcn},
        {"GB", spec.gb},
        {"ORD", spec.ord},
        // Bayer row phase (Start_with_green); 0 for every other op, which ignores it.
        {"SWG", spec.swg},
        // Every conversion key carries the admitted element depth. normalize()
        // checks each code/depth pair; the helper verifies the kernel's constexpr set.
        {"U16", n.u16 ? 1 : 0},
        {"F32", n.f32 ? 1 : 0},
        {"I0", spec.perm[0]},
        {"I1", spec.perm[1]},
        {"I2", spec.perm[2]},
        {"HR", spec.hrange},
        {"I3", spec.perm[3]},
        {"INV", spec.inverse ? 1 : 0},
        {"OP", static_cast<int>(spec.op)},
        {"SCN", spec.scn},
        // The Xyz/Lab/Luv coefficient matrix and the sRGB flag. Passed for EVERY
        // code, zeros included, so the compile key always names the same constexpr
        // set -- which is exactly what the helper enforces. They come from the
        // CODE (coeffs_for), so they are constexprs and not launch arguments.
        {"SRGB", spec.srgb ? 1 : 0},
        {"E0", spec.k[0]},
        {"E1", spec.k[1]},
        {"E2", spec.k[2]},
        {"E3", spec.k[3]},
        {"E4", spec.k[4]},
        {"E5", spec.k[5]},
        {"E6", spec.k[6]},
        {"E7", spec.k[7]},
        {"E8", spec.k[8]}};
    std::sort(key.constexprs.begin(), key.constexprs.end());

    std::shared_ptr<ModuleRes> mod = moduleFor(key, ctx, gen, st, c.cvt_kernels);
    if (!mod)
        return st;

    using cv_triton_color::Op;
    TableUse tables(stream);
    if (spec.op == Op::Hsv || spec.op == Op::Lab || spec.op == Op::Luv)
    {
        tables.table = resource<TableRes>();
        if (spec.op == Op::Hsv)
            packHsvTables(*tables.table, spec);
        else
            packLabLuvTables(*tables.table, spec);
        st = tables.upload(ctx, gen);
        if (!st.ok())
            return finishTableUse(st, tables);
    }

    std::map<std::string, Arg> a;
    auto ptr = [&](const char *k, CUdeviceptr v)
    {
        Arg x;
        x.kind = 'p';
        x.p = v;
        a[k] = x;
    };
    auto i32 = [&](const char *k, long long v)
    {
        Arg x;
        x.kind = 'i';
        x.i = static_cast<int>(v);
        a[k] = x;
    };
    ptr("src", req.src.ptr);
    ptr("dst", req.dst.ptr);
    // The ABI includes all table arguments. Specialized kernels never
    // dereference the unused arguments, which receive null.
    for (const char *name : {"sdiv", "hdiv", "t32", "t16", "t64"})
        ptr(name, tables.at(name));
    // DeviceView::step is the row pitch in BYTES. The kernel indexes a TYPED pointer, so the
    // strides it receives are in ELEMENTS. normalize() checks that the byte step
    // is divisible by the element size.
    i32("cols", n.cols);
    i32("rows", n.rows);
    i32("src_rs",
        static_cast<long long>(req.src.step / cv_triton_runtime::elem_size(req.src.type)));
    i32("dst_rs",
        static_cast<long long>(req.dst.step / cv_triton_runtime::elem_size(req.dst.type)));
    // Where the chroma plane starts, in elements from `src`: the Y plane is `n.rows` tall. For a
    // code with no chroma plane the value is unused. It uses the DESTINATION height, which for a
    // 4:2:0 decode is the source height * 2/3 -- using src.rows would read 1.5x too far into the
    // buffer, and that is a silent wrong image rather than a crash.
    i32("uv_rs",
        static_cast<long long>(n.rows) *
            static_cast<long long>(req.src.step / cv_triton_runtime::elem_size(req.src.type)));

    unsigned grid[3];
    cv_triton_color::grid(n, key.cfg.block_w, grid);
    st = launch(mod, a, grid, stream);
    if (st.ok())
        st = finishLaunch(s, ctx, gen, stream, mod, spec.name, key.text(), mod->dir);
    return finishTableUse(st, tables);
}

// ----------------------------------------------------------------- warpAffine

// Same shape as cvtColor: the plan half (validation, the sampling matrix, the key) lives in
// warpaffine.cpp and this publishes the key and launches.
Status warpAffine(const cv_triton_warp::Request &req, const ExecContext &ex)
{
    cv_triton_warp::Normalized n;
    Status st = cv_triton_warp::normalize(req, n);
    if (!st.ok())
        return st;

    const Config &c = config();
    if (!c.error.empty())
        return error(Reason::ToolchainUnavailable, c.error);
    if (!c.wa_error.empty())
        return error(Reason::ToolchainUnavailable, c.wa_error);
    CUcontext ctx;
    std::uint64_t gen = 0;
    st = currentContext(ex.ctx.device, ctx, gen);
    if (!st.ok())
        return st;
    const CUstream stream = reinterpret_cast<CUstream>(ex.stream);
    State &s = S();
    std::vector<std::shared_ptr<void>> released;
    const bool isCapturing = capturing(stream);
    CaptureScope captureScope(isCapturing);
    retryRetired(isCapturing);
    if (cleanupDiagnostics().errors.load() != 0 &&
        (retired<TableRes>().hasFailure() || retired<ModuleRes>().hasFailure()))
        return error(
            Reason::LaunchFailed,
            "prior cleanup failed; resources retained (retry reapCompleted or restart after persistent driver errors)");
    {
        std::lock_guard<std::mutex> lk(s.mu);
        st = reapLocked(s, released, isCapturing);
    }
    if (!st.ok())
        return st;
    CUdevice dev;
    cuCtxGetDevice(&dev);
    int major = 0, minor = 0, warp = 32;
    cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
    cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);
    cuDeviceGetAttribute(&warp, CU_DEVICE_ATTRIBUTE_WARP_SIZE, dev);
    // CUDA uses per-mode tiles: interpolation benefits from a
    // shorter source-row span, while single-tap nearest keeps contiguous rows.
    if (std::string(name()) == "cuda-jit")
    {
        n.block_h = n.mode == cv_triton_warp::Mode::Nearest ? 1 : 2;
        n.block_w = n.mode == cv_triton_warp::Mode::Nearest ? 256 : 64;
    }
    // HIP uses backend-specific launch defaults.
    if (std::string(name()) == "hip-jit" && n.dst_h >= 64 && n.dst_w >= 256 &&
        static_cast<long long>(n.dst_h) * n.dst_w >= 65536 &&
        !(n.channels == 3 && n.mode == cv_triton_warp::Mode::Nearest &&
          static_cast<long long>(n.dst_h) * n.dst_w < (1 << 22)))
    {
        n.block_h = n.channels == 1 && n.mode != cv_triton_warp::Mode::Cubic ? 2 : 1;
        n.block_w = n.block_h == 2 ? 128 : 256;
        n.num_warps = 4;
    }
    const cv_triton_warp::Mode wmode = n.mode;
    const char *wkernel =
        wmode == cv_triton_warp::Mode::Nearest
            ? "_warp_nearest"
            : (wmode == cv_triton_warp::Mode::Linear ? "_warp_linear" : "_warp_cubic");
    const char *wroute = wmode == cv_triton_warp::Mode::Nearest
                             ? "nearest"
                             : (wmode == cv_triton_warp::Mode::Linear ? "linear" : "cubic");

    KernelKey key;
    key.kernel = wkernel;
    key.signature = cv_triton_warp::signature(n);
    key.cfg.block_h = n.block_h;
    key.cfg.block_w = n.block_w;
    key.cfg.num_warps = n.num_warps;
    key.cfg.num_stages = 3;
    key.cfg.ry = 1;
    key.target.backend = "cuda";
    key.target.arch = std::to_string(major * 10 + minor);
    key.target.warp_size = warp;
    key.toolchain.compiler = c.compiler;
    key.toolchain.source_sha256 = c.wa_source_sha256;
    // U8/U16 only exist on the kernels that convert their loads (LINEAR and CUBIC);
    // `_warp_nearest` copies the source element unchanged, so its dtype is carried by the
    // pointer type alone. The key must list exactly the constexprs each kernel actually
    // declares -- the compile helper rejects a mismatch.
    key.constexprs = {{"BLOCK_H", n.block_h},
                      {"BLOCK_W", n.block_w},
                      {"BORDER", n.border_mode_code},
                      {"BORDER_X", n.border_x},
                      {"BORDER_Y", n.border_y},
                      {"TRANSPARENT", n.border_mode_code == 5 ? 1 : 0},
                      {"cn", n.channels}};
    if (n.mode != cv_triton_warp::Mode::Nearest)
    {
        key.constexprs.push_back({"U8", n.u8 ? 1 : 0});
        key.constexprs.push_back({"U16", n.u16 ? 1 : 0});
    }
    std::sort(key.constexprs.begin(), key.constexprs.end());

    std::shared_ptr<ModuleRes> mod = moduleFor(key, ctx, gen, st, c.wa_kernels);
    if (!mod)
        return st;

    std::map<std::string, Arg> a;
    auto ptr = [&](const char *k, CUdeviceptr v)
    {
        Arg x;
        x.kind = 'p';
        x.p = v;
        a[k] = x;
    };
    auto i32 = [&](const char *k, long long v)
    {
        Arg x;
        x.kind = 'i';
        x.i = static_cast<int>(v);
        a[k] = x;
    };
    auto f32 = [&](const char *k, double v)
    {
        Arg x;
        x.kind = 'f';
        x.f = static_cast<float>(v);
        a[k] = x;
    };
    ptr("src", req.src.ptr);
    ptr("dst", req.dst.ptr);
    f32("M00", n.A[0]);
    f32("M01", n.A[1]);
    f32("M02", n.A[2]);
    f32("M10", n.A[3]);
    f32("M11", n.A[4]);
    f32("M12", n.A[5]);
    i32("src_h", n.src_h);
    i32("src_w", n.src_w);
    i32("dst_h", n.dst_h);
    i32("dst_w", n.dst_w);
    // Row pitch in ELEMENTS. A GpuMat's step is padded for alignment, so the kernel cannot
    // recompute the pitch from the width: doing that reads the wrong row on every row but the
    // first, which is the kind of bug that looks like a wrong matrix.
    i32("src_rs",
        static_cast<long long>(req.src.step / cv_triton_runtime::elem_size(req.src.type)));
    i32("dst_rs",
        static_cast<long long>(req.dst.step / cv_triton_runtime::elem_size(req.dst.type)));
    // The Scalar, in the source dtype. A runtime argument rather than a constexpr: a CV_32F
    // border of 0.5 must survive exactly, and as a constexpr it would be truncated. For CV_8U
    // the value is what saturate_cast<uchar> makes of it, which is what the CPU fills.
    for (int i = 0; i < 4; ++i)
    {
        Arg x;
        x.kind = 'f';
        x.f = static_cast<float>(n.border[i]);
        a[std::string("bv") + std::to_string(i)] = x;
    }

    unsigned g[3];
    cv_triton_warp::grid(n, g);
    st = launch(mod, a, g, stream);
    if (!st.ok())
        return st;

    return finishLaunch(s, ctx, gen, stream, mod, wroute, key.text(), mod->dir);
}

} // namespace runtime

namespace detail
{

RuntimeStats runtimeStats()
{
    State &s = S();
    std::lock_guard<std::mutex> lk(s.mu);
    RuntimeStats r = s.st;
    r.cleanup_errors = cleanupDiagnostics().errors.load();
    r.retired_resources = static_cast<long long>(
        retired<TableRes>().size() + retired<ModuleRes>().size() + s.failed_events.size());
    {
        std::lock_guard<std::mutex> diagnosticsLock(cleanupDiagnostics().mutex);
        r.last_cleanup_error = cleanupDiagnostics().last;
    }
    r.module_frees = g_module_frees.load();
    r.table_frees = g_table_frees.load();
    r.live_table_bytes = g_live_table_bytes.load();
    r.graph_table_bytes = g_graph_table_bytes.load();
    r.capture_pin_holds = liveCaptures.load();
    return r;
}

void collectGraphResources()
{
    collectCaptures();
}

void resetRuntimeStats()
{
    State &s = S();
    std::lock_guard<std::mutex> lk(s.mu);
    s.st = RuntimeStats();
    s.st.pending = static_cast<long long>(s.pending.size());
    g_module_frees = 0;
    g_table_frees = 0;
}

void setModuleCacheLimit(int modules)
{
    State &s = S();
    std::vector<std::shared_ptr<ModuleRes>> em;
    std::lock_guard<std::mutex> lk(s.mu);
    s.modules.cap = static_cast<std::size_t>(std::max(1, modules));
    s.modules.shrink(em);
    countEvicted(em, s.st.module_evictions, s.st.deferred);
}

void reapCompleted()
{
    State &s = S();
    std::vector<std::shared_ptr<void>> released;
    retryRetired(false);
    Status status;
    {
        std::lock_guard<std::mutex> lk(s.mu);
        status = reapLocked(s, released);
    }
    if (!status.ok())
        CV_Error(Error::GpuApiCallError, status.message);
    if (cleanupDiagnostics().errors.load() != 0 &&
        (retired<TableRes>().hasFailure() || retired<ModuleRes>().hasFailure()))
        CV_Error(
            Error::GpuApiCallError,
            "cleanup outcome remains unknown; resources retained until proven safe or process exit");
}

void setPoisonNewTables(bool on)
{
    State &s = S();
    std::lock_guard<std::mutex> lk(s.mu);
    s.poison = on;
}

std::string runtimeConfig()
{
    const Config &c = config();
    return "resources=" + c.resources + ";kernels=" + c.kernels + ";helper=" + c.helper +
           ";cache=" + c.cache + ";python=" + c.python + ";pythonpath=" + c.pythonpath +
           ";compiler=" + c.compiler + ";source_sha256=" + c.source_sha256 +
           (c.error.empty() ? std::string() : ";error=" + c.error);
}

} // namespace detail

}
} // namespace cv::triton
