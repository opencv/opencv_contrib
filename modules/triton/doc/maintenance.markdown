Maintaining the Triton module {#tutorial_triton_maintenance}
=============================

Navigate to [source and call flow][source-layout], [terms][terms],
[errors][error-messages], [resource lifetime][resource-cleanup],
[compiler/cache][runtime-toolchain], [generated sources][generated-hip-sources],
[adding an operation][adding-an-operation].

<a id="source-layout"></a>
Source layout {#triton_source_layout}
-------------

All sources and generation tools needed to build the module are in this
module directory. `kernels/` contains GPU implementations; `cpu` in a kernel
filename denotes CPU-compatible arithmetic. These kernels execute on the GPU.
`src/` contains
entry validation, adapters and runtime code. Runtime resize planning is separate
from the CPU output evaluator under `test/`; tests also compare against the
linked OpenCV CPU implementations where documented. Keep algorithmic source
attribution and license notices with the relevant implementation.

Describe current behavior in guides and explain invariants in code comments.
Keep development logs, run reports and build artifacts outside the source tree.
Generated-source notices and integrity hashes remain with their generated files.

<a id="architecture"></a>
Architecture and ownership {#triton_architecture}
--------------------------

The module provides explicit `cv::triton::*` calls. It does not intercept ordinary
`cv::*`, UMat or `cv::cuda::*` calls. Any future integration into main-library
accelerator dispatch is a separate design decision.

For a first source read, follow one call through these layers:

| Layer | Start here | Responsibility |
|---|---|---|
| Public API | `include/opencv2/triton.hpp`, `include/opencv2/triton/device.hpp` | Input/output types, supported options and asynchronous ownership |
| Entry validation | `src/cuda_adapter.cpp`, `src/device_entries.cpp`, `src/entry.cpp` | Output metadata, actual device views, overlap and stream admission |
| Operation plan | `src/runtime/provider.cpp`, `cvtcolor.cpp`, `warpaffine.cpp` | Sampling rules, kernel choice, compile key and launch shape |
| Shared submission | `src/core.cpp` | Convert adapter views and map runtime results to OpenCV errors |
| Backend runtime | `src/runtime/cuda_runtime.cpp` and its generated HIP counterpart | Compile/load, stream submission, caches and resource retention |
| Device computation | `kernels/` | The arithmetic and memory accesses executed on the GPU |
| Validation | `validation/`, `test/`, `perf/` | Shared cases, numerical references, lifecycle checks and timing |

The call flow is the same for the three operations:

```text
cv::triton::<operation>
  → adapter checks shapes, device views and caller stream
  → C++ plan selects sampling rules, tables and launch arguments
  → runtime reuses a compiled binary, or invokes the compile helper on a miss
  → GPU work is submitted to the caller stream
  → caller waits before reading/releasing images; runtime retains its own resources
```

`validation/` contains private shared accuracy/performance support. CMake
selects `device_cuda.cpp` or `device_hip.cpp`; each calls its backend's public
module entry points. These test helpers are not installed. Backend lifecycle
tests stay in their backend-specific source lists. Update common cases and
numerical criteria when adding support, and retain tests for unsupported inputs.

Resize geometry and color lookup tables are built on the host when
a submission needs them. Allocation, upload, and release are ordered on the
submission stream. Table-backed paths require the driver's stream-ordered
allocator. Ordinary calls use a runtime-owned pool per device where the SDK
and driver expose a native allocation limit. Each private pool requests a
32 MiB allocation limit and has a
configurable release threshold that defaults to 32 MiB. The pool can retain
backing storage for the life of the process. Each call builds and uploads its own tables. An
unavailable or exhausted pool uses the original stream-ordered allocator,
as do requests at or above 32 MiB. The driver's backing allocations are
granular and its reported Reserved high-water mark can exceed the allocation
limit transiently. Applications warm the executable
modules before capture. Capture uses the original stream allocator and
records a table allocation, copy, and free as graph nodes and retains the
host upload bytes with the recording graph.

<a id="cleanup"></a>
Asynchronous cleanup and context ownership {#triton_cleanup}
-----------------------------------------

An in-flight call retains its modules, device tables and upload host bytes until
completion is proven. The decisions in `src/runtime/lifetime.hpp` distinguish
unfinished work from failed cleanup:

| Condition | Cleanup behavior |
|---|---|
| Stream capture is active | Skip completion queries and reclamation, including failed-event metadata reaping. |
| Context is known destroyed | Release host ownership without querying old events or switching to that context. |
| Context state is unknown | Retain ownership and report an error; do not infer destruction. |
| Completion query succeeds | Release references for the completed operation and attempt event cleanup. |
| Completion query is not-ready | Retain resources for a later noncapturing check. A device-side wait alone does not prove upload host bytes can be released. |
| Completion query fails | Retain resources and report the error through submission/reap status, diagnostics and private counters. |
| Table completion marker unavailable | Retain the associated host staging until context destruction is established. |

If last-owner cleanup fails, a private process-lifetime retirement queue holds
the entire module/table owner, including upload host bytes. Noncapturing
submissions and explicit reaps retry eligible completion checks without adding
normal-path synchronization. An unknown result from free, unload or event
destruction is not retried as the same irreversible call; that owner remains
held until its context is known destroyed.

While failed resource cleanup remains unresolved, later submissions and explicit
cleanup calls report an error rather than silently accumulating resources.
Recovery requires proven completion/context destruction, or a process restart
for persistent driver failure. Inspect diagnostics and counters; retention until
process exit is not successful cleanup.

There is a distinct completed-event case: if event destruction fails after
completion was proven, module/table references may be released. The failure is
still reported, and the event handle/context identity remain as failed metadata
until context destruction is known or the process exits. That irreversible
destroy is not retried. No unfinished work is implied, so this metadata does not
block unrelated calls. `RuntimeStats::retired_resources` includes these handles.

Primary-context ownership follows these rules:

- The runtime retains one primary context per device for its process-lifetime caches.
- Host threads borrow it, including after `SetCurrent` failure; calls and short-lived
  threads do not add retains.
- HIP's `hipCtxGetId` path and its fallback share that owner. The fallback registry
  adds identity metadata, not another retain.
- HIP cleanup on a different device restores both the caller thread's runtime
  device and its driver context.
- Static teardown does not release the owner after the driver may be gone.
  Arbitrary primary-context resets and private contexts are unsupported by this fallback.

<a id="graph-release"></a>
Graph resources {#triton_graph_release}
--------------------------------------

Each native graph owns the module and staging references for the calls it
captures. Its executable keeps those references through in-flight replays.
Destroying one graph leaves independently captured graphs usable.

On CUDA, a capture that records table allocation and free nodes must be
replayed as a top-level graph. CUDA 12.8 prohibits cloning or embedding such
a graph, and allows one live executable per source graph at a time. Capture
separately when multiple independent executables are needed. See the
[CUDA 12.8 Driver API graph restrictions](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-driver-api/group__CUDA__GRAPH.html).

Normal submissions collect retired owners. Applications can also call
@ref cv::triton::releaseGraphResources outside capture to collect owners
that have already retired. It does not force retirement or fence asynchronous
work. The caller retains input and output images throughout every later replay
that uses them and until all such executions finish.

See the [CUDA user object documentation](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html)
and [HIP graph management API](https://rocm.docs.amd.com/projects/HIP/en/docs-7.2.0/reference/hip_runtime_api/modules/graph_management.html).

<a id="runtime-toolchain"></a>
Runtime compiler, ABI and cache {#triton_runtime_toolchain}
-------------------------------

The module is disabled by default and requires no PyTorch dependency when
enabled. Nothing is compiled by Triton during the OpenCV build. On first use,
`tools/compile_helper.py` runs in a separate Python process using the configured
Triton 3.6.0 compiler. The C++ execution path does not embed an interpreter.
Build commands and toolkit examples are maintained in
[CUDA setup][cuda-setup] and
[HIP setup][hip-setup].

The compile key identifies the source, signature, compile-time parameters,
launch options, target, compiler distribution and backend toolchain, helper
content, and driver version. The manifest records the driver used at compilation. The runtime checks
manifest and binary hashes before loading disk artifacts. An unsupported
compiler launch ABI is rejected. See [architecture and ownership][architecture] for table uploads,
stream dependencies and in-flight ownership.

<a id="runtime-settings"></a>
@anchor triton_runtime_settings

### Runtime settings

Set these variables before starting the process. Values read on first use stay
fixed for that process. Empty values select the defaults below.

| Variable | Default | Read when | Purpose |
|---|---|---|---|
| `OPENCV_TRITON_PYTHON` | Configured `TRITON_PYTHON_EXECUTABLE` | First runtime configuration | Interpreter for the compile helper |
| `OPENCV_TRITON_PYTHONPATH` | Configured `TRITON_PYTHONPATH` | First runtime configuration | Compiler import path |
| `OPENCV_TRITON_COMPILER` | Configured `triton-<version>`, or `unknown` | First runtime configuration | Compiler version label in keys and launcher ABI checks |
| `OPENCV_TRITON_TOOLCHAIN_ID` | Configuration-time fingerprint when using the configured import path | First compiled-module lookup without an executable interpreter | SHA256 compiler/toolchain identity for prepopulated-cache deployment |
| `OPENCV_TRITON_CACHE_DIR` | `$XDG_CACHE_HOME/opencv/triton`, otherwise `$HOME/.cache/opencv/triton`, otherwise `/tmp/opencv/triton` | First runtime configuration | Artifact cache root and private compiler cache |
| `OPENCV_TRITON_CACHE_MAX_BYTES` | 1073741824 (1 GiB) | First compiled-module lookup and each helper invocation | Disk cache budget in decimal bytes |
| `OPENCV_TRITON_TABLE_POOL_RETAIN_BYTES` | 33554432 (32 MiB), capped at that value | First ordinary table allocation | Per-device private pool release threshold in decimal bytes. Zero selects the stream device's current pool. |
| `OPENCV_TRITON_COMPILE_TIMEOUT` | 300 seconds | First runtime configuration | Compile-helper deadline |
| `OPENCV_TRITON_RESOURCES` | Library-relative installed resources, configured static install path, then source tree | First runtime configuration | Directory containing `kernels/` and `tools/compile_helper.py`. Invalid overrides fall back to resource discovery. |
| `ROCM_PATH` | Configured `TRITON_ROCM_PATH` | First HIP runtime configuration | Toolkit root passed to the HIP compiler helper |

The helper sets `TRITON_CACHE_DIR` to the private `.triton` directory inside the
artifact cache. `OPENCV_TRITON_CACHE_LOCK_FD` is the helper's inherited lock descriptor.
`OPENCV_TRITON_HELPER_TEST_FAULT` is a test-only fault injection hook described in
`tools/compile_helper.py`.

Installation places resources under `share/opencv5/triton`, resolved relative
to the module library. With an available interpreter, the first use in a
process identifies its effective compiler. Runtime-only deployments can
prepopulate the disk cache using the configuration-time compiler, or provide
the matching fingerprint as `OPENCV_TRITON_TOOLCHAIN_ID`. The latter is
printed by `compile_helper.py --identify cuda` or `--identify hip` with the
compiler's build environment. A missing artifact in a runtime-only deployment
reports a toolchain error.

If CMake failed to identify the compiler version, the built-in version label
is `unknown`. When supplying a compatible compiler after installation, set
`OPENCV_TRITON_PYTHON` to its executable and `OPENCV_TRITON_COMPILER=triton-3.6.0`
to its version label, or reconfigure and rebuild with that compiler. To load a
prepopulated cache without Python, use the compiler version label and toolchain
fingerprint recorded for those artifacts.

Compiler identity is fixed on first use in a process. Restart the application
after correcting an interpreter or toolchain identification failure.

Readers share a cache lock while checking and copying an artifact. Compilation,
publication and eviction take the exclusive lock. Disk reads refresh entry
recency at most once a minute. In-process module hits use only memory.
The budget covers artifacts, staging, quarantine, the nested compiler cache
and compiler identity receipts. A writable cache with a usable compiler helper
applies a new or reduced budget on first use in a process. The helper also
checks the budget when it publishes artifacts or receipts. Under pressure it
discards quarantine and compiler intermediates, then the oldest artifacts,
targeting 80% of the limit while retaining the artifact just published.
Compilation can temporarily use more space. Disk loading enforces the limit
on each artifact including its manifest, even in runtime-only deployments.
Processes sharing a writable cache should use the same budget.

Compiler requests use unnamed temporary files. Helper maintenance removes
abandoned artifact staging. Older runtimes may leave named `.req-*` files.
Those legacy files can be cleared after processes using the older runtime exit.

The helper stores its private Triton compiler cache under
`<OPENCV_TRITON_CACHE_DIR>/.triton`, alongside the verified module artifacts.
Selecting a new empty module cache therefore starts with an empty compiler cache
as well. Removing only a module artifact subdirectory can reuse `.triton` output.
The helper overrides the parent process's `TRITON_CACHE_DIR`; record the module
cache and its private compiler-cache path when measuring compilation.

Static installations use the configured resource install prefix when the
library-relative path is unavailable. Set `OPENCV_TRITON_RESOURCES` when relocating
a static SDK. Do not infer loaded-library identity from environment variables:
inspect the native extension and actual mapped OpenCV/CUDA/HIP libraries.

`TRITON_PYTHON_EXECUTABLE` and `TRITON_PYTHONPATH` configure the compiler helper;
`PYTHON3_EXECUTABLE` selects the OpenCV binding interpreter. They may differ.
`TRITON_BACKEND` selects CUDA or HIP; `TRITON_ROCM_PATH` configures the HIP toolkit
and the helper's default `ROCM_PATH`. Disabled-module builds do not probe the
module compiler. No toolchain or compiler package is installed by the module.

The supported launcher ABI is Triton 3.6.0, validated separately for CUDA cubin
and HIP hsaco metadata. Runtime argument types, ordered parameters, warp/block
geometry and zero scratch requirements are checked before launch. A matching
version string alone does not validate an incompatible backend or entry ABI.

<a id="generated-hip-sources"></a>
Generated HIP sources {#triton_generated_hip_sources}
---------------------

Run the local generators from the module directory after changing their inputs:

```sh
python3 tools/make_kernels_cpu_hip.py
python3 tools/port_hip_runtime.py
python3 tools/make_kernels_cpu_hip.py --check
python3 tools/port_hip_runtime.py --check
```

The first generator derives HIP kernel sources, including the fast paths in
`kernels/resize_hip_fast.py` and `kernels/cvtcolor_hip_fast.py`. The second derives
the HIP runtime from `src/runtime/cuda_runtime.cpp` and the HIP-specific substitutions
in `tools/port_hip_runtime.py`. Edit these sources rather than generated files.
Preserve layout and alignment guards in the planners and runtime.
Configure checks reject stale generated files.

<a id="adding-an-operation"></a>
Adding a new operation {#triton_adding_an_operation}
----------------------

1. Define supported depths, channels, layouts, modes, output metadata and
   deterministic numerical rules. Document the CPU correctness reference and
   tolerances in the operation guide.
2. Add shared metadata validation in `src/entry.hpp` and `src/entry.cpp`, then
   request validation and a launch plan under `src/runtime/`. Follow the existing
   resize, colour or affine plan. Validate output metadata before allocating it
   and actual device layout, ownership and overlap before submission.
3. Implement the Triton kernel under `kernels/`. Specify runtime arguments,
   constexpr specialization and launch options in the plan and compile key.
   Register resources in `CMakeLists.txt` and runtime resource discovery. Extend
   `tools/make_kernels_cpu_hip.py` and `tools/port_hip_runtime.py` for HIP support,
   then regenerate their outputs. Preserve the verified launch ABI and existing
   stream, temporary allocation and graph ownership handling.
4. Declare C++ GpuMat/InputArray and DeviceImage entries in the installed headers.
   Use the shared validation and plan from `src/cuda_adapter.cpp` and
   `src/device_entries.cpp`, mapping runtime results through `src/core.cpp`.
   Provide HIP GpuMat refusal symbols in `src/gpumat_adapter_unavailable.cpp`.
   If Python exposure is needed, add a wrapper in `src/python_entries.cpp` and
   the installed header, following the existing `*ForPython` entries.
5. Add shared cases and numerical comparisons in `validation/`, accuracy coverage
   under `test/`, and public-call timing in `perf/`. Keep native context, stream
   and graph checks in backend-specific tests. Check rejected inputs, pitched
   ROIs, output guards, asynchronous ordering and capture ownership for new paths.
6. Update the README support table and operation guide. Run the source checker,
   enabled backend tests and affected Python/performance cases using the
   [validation guide][validation]. Record the tested commit and device/toolchain.

Test integration
----------------

`validation/device_cuda.cpp` exercises public GpuMat operations and
`validation/device_hip.cpp` exercises public DeviceImage operations. Common cases
cover cross-platform numerical behavior, layouts and types. Backend-specific tests
cover native APIs, context and stream ownership, graph lifetimes and driver behavior.
Python tests cover wrappers, argument forwarding and error behavior. CPU controls
cover compilation/cache protocols, resource lifetimes and generation consistency.

List private reference and protocol sources once per executable in CMake and
compile them as separate translation units. Preserve source-local no-contraction
options when testing ordinary and world shared/static builds. Numerical references
are documented in each operation guide.

Performance tests share workload definitions in `perf/perf_cases.hpp`. Each timed
iteration includes the warmed public call, per-submission temporary allocations,
table preparation and upload, and stream completion. Compilation and output
allocation occur before timing. Optional native CUDA baselines and the HIP graph
benchmark have their own selection controls. The [validation guide][validation]
maintains build checks, test commands, performance selection and installed-consumer
checks.

<a id="terms"></a>
Terms used in this module {#triton_terms}
------------------------

| Term | Meaning here |
|---|---|
| CPU-compatible GPU kernel | GPU code reproducing the selected CPU algorithm/rounding. The `*_cpu.py` files still execute on the GPU. See the operator numerical guides. |
| Route | A chosen algorithm branch, such as resize copy, nearest, separable interpolation, integer-area or fractional-area sampling. |
| Plan | C++ output metadata, coordinate/coefficient tables and launch choices prepared for a request. It is separate from GPU execution; see `src/runtime/provider.hpp`. |
| Owner | The object keeping a resource alive. Caller image/stream owners and runtime module/table owners have separate [lifetimes][resource-cleanup]. |
| Step / pitch | Bytes from one image row to the next in public views. Kernel `rs` arguments count typed elements, after division by the element size. |
| DTK / ROCm | HIP toolchains and runtimes from Hygon / AMD respectively. A common HIP API does not imply identical optional queries or targets. |
| `sm_90` / `gfx936` / `gfx1100` | Compiler architecture targets; `gfx*` does not identify the host machine or establish test coverage. |
| cubin / hsaco | CUDA device binary / HIP code object loaded by the backend. A filename or matching compiler version is not sufficient to validate its launch ABI. |
| JIT cache | Persisted binary plus manifest keyed by source, target, types and compile options. This is distinct from a loaded-context module cache and the compiler's own cache. |
| `constexpr` | A Triton compile-time argument. Its value selects a binary specialization; ordinary runtime arguments keep their values at launch time. |
| `do_not_specialize` | Suppresses Triton's implicit value/alignment specialization for the listed runtime arguments. The explicit compile key still identifies types, constexprs and options. |
| Guard band | Test-only bytes outside a destination ROI, checked for unintended writes. It is not padding the operation is allowed to overwrite. |
| FMA / SIMD | Fused multiply-add rounds once; separate multiply/add round twice. SIMD processes lanes together; scalar tails can follow different expression grouping. |

<a id="error-messages"></a>
Reading an error {#triton_error_messages}
----------------

Most private runtime statuses reach the public entry as:
`cv::triton::<operation>: <message> (<reason>)`. In Python this is a `cv.error`;
in C++ it is a `cv::Exception`. The message contains the failing condition;
the final lowercase token is the private `Reason` name, not the exception code.

`requireStatus` in `src/entry.cpp` maps an **Unsupported** status to
`StsUnsupportedFormat` for type/mode/route mismatches and `StsBadArg` for other
request errors. An **Error** status becomes `StsError`. Some adapter checks
raise directly, for example HIP GpuMat calls with `StsNotImplemented`, so not
every exception has a reason suffix. The following names come from
`reason_name` in `src/runtime/provider.cpp`:

| Private Reason → suffix | Likely cause | Action |
|---|---|---|
| `DepthOrChannels` → `depth_or_channels` | Unsupported depth or channel count for the operation/code | Use the supported type/code combination in the operator guide. |
| `Interpolation` → `interpolation` | Unsupported interpolation, colour code, flags or border option | Check the operation's supported options; this name also covers colour-code rejection. |
| `EmptyOrSize` → `empty_or_size` | Empty view, invalid output size/scale or packed-video geometry | Check positive dimensions, `dsize`/scale rules and conversion-specific shape. |
| `TypeMismatch` → `type_mismatch` | Source and destination types disagree | Allocate the code-specific output type/channel count. |
| `StepLayout` → `step_layout` | Misaligned pointer/step, too short a row or view outside allocation | Supply byte pitch for the full row and a valid ROI inside its parent allocation. |
| `IndexRange` → `index_range` | Dimensions/strides, coordinates or offsets exceed supported finite/index ranges | Reduce the view or transform; do not truncate large values. |
| `InPlaceOrOverlap` → `in_place_or_overlap` | Source and destination pixel storage overlaps | Use disjoint image views. |
| `ContextMismatch` → `context_mismatch` | Buffer/stream/context identity is incompatible or cannot be established | Use allocations and streams from the selected device/context; inspect the detailed message. |
| `RouteNotEnabled` → `route_not_enabled` | This build does not serve the selected route | Check the installed module's supported routes/resources. |
| `ToolchainUnavailable` → `toolchain_unavailable` | Cache miss without a usable interpreter/compiler, or compiler mismatch | Select a Python with Triton 3.6.0 via `OPENCV_TRITON_PYTHON` and, if needed, `OPENCV_TRITON_PYTHONPATH`. |
| `CompileFailed` → `compile_failed` | Helper/compiler rejected the request | Read the compiler diagnostic and check selected package/target compatibility. |
| `CompileTimeout` → `compile_timeout` | Helper exceeded its deadline | Check compiler progress, process/resource availability and the detailed timeout. |
| `ManifestInvalid` → `manifest_invalid` | Artifact identity/hash/metadata is inconsistent | Check cache permissions and integrity; allow recompilation with a valid toolchain. |
| `LoadFailed` → `load_failed` | Driver cannot load the device binary | Check actual driver, architecture and compiler ABI compatibility. |
| `DeviceAlloc` → `device_alloc` | Device allocation or table setup failed | Check available memory and the underlying driver diagnostic. |
| `LaunchFailed` → `launch_failed` | Submission, event or cleanup operation failed | Check the driver message and [resource-lifetime rules][resource-cleanup]; the suffix alone does not prove a kernel execution fault. |

`None` (`none`) is the no-error reason. If the exception says work had already
been submitted, the output is undefined: preserve the storage until safe
completion/teardown, and do not silently rerun the request elsewhere.

<!-- Doxygen reads the first definition. GitHub skips definitions inside this comment.
[source-layout]: @ref triton_source_layout
[terms]: @ref triton_terms
[error-messages]: @ref triton_error_messages
[resource-cleanup]: @ref triton_cleanup
[runtime-toolchain]: @ref triton_runtime_toolchain
[generated-hip-sources]: @ref triton_generated_hip_sources
[adding-an-operation]: @ref triton_adding_an_operation
[architecture]: @ref triton_architecture
-->
[source-layout]: #source-layout
[terms]: #terms
[error-messages]: #error-messages
[resource-cleanup]: #cleanup
[runtime-toolchain]: #runtime-toolchain
[generated-hip-sources]: #generated-hip-sources
[adding-an-operation]: #adding-an-operation
[architecture]: #architecture

<!-- Link targets: GitHub source paths; Doxygen page labels in the hidden block. -->
<!--
@cond
-->
[validation]: validation.markdown
[cuda-setup]: ../tutorials/cuda_setup.markdown
[hip-setup]: ../tutorials/hip_setup.markdown
[colour-numerics]: cvtcolor.markdown#numerical-behavior
[warp-numerics]: warpaffine.markdown#cpu-reference-and-accuracy
<!--
@endcond
[validation]: @ref tutorial_triton_validation
[cuda-setup]: @ref tutorial_triton_cuda_first_use
[hip-setup]: @ref tutorial_triton_hip_first_use
[colour-numerics]: @ref colour-numerics
[warp-numerics]: @ref warp-numerics
@cond
-->
<!-- @endcond -->
