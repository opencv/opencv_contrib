#!/usr/bin/env python3
# This file is part of OpenCV project.
# It is subject to the license terms in the LICENSE file found in the top-level directory
# of this distribution and at http://opencv.org/license.html.

# Copyright 2026, The FlagOS Contributors.
"""Compile helper for the Triton module runtime JIT (protocol opencv-triton-compile/2).

The module never embeds Python. On a cache miss its C++ runtime (compile_protocol.cpp) runs
this file as a separate process:

    python compile_helper.py --request <request.json>

It prints exactly one JSON response line on stdout. Exit 0 = compiled or cached, 2 = error
response; any other exit, or no response line, is a crash, which the caller handles.

Torch-free and device-free by construction. `torch` is blocked before anything is imported;
the target comes from the request, never from a device query. Line info is disabled so the
binary does not depend on where the kernels source is installed, and no bytecode is written
next to it: the install tree is read-only to this process.

Publication is crash-safe:
  * an exclusive flock on <cache>/.cache.lock covers compilation, publication and eviction;
    C++ readers share the lock while checking and copying artifacts;
  * the artifact is built in <cache>/.tmp-<digest>-<pid>-*, manifest last, every file and
    the directory fsynced, then renamed to <cache>/<digest> in one step;
  * an existing entry is reused only if it verifies (manifest, key, binary hash); otherwise
    it is moved to .bad-<digest>-<ms> and rebuilt. Abandoned staging is removed under the lock.
So a reader that only trusts <cache>/<digest> with a verifying manifest never sees a half
artifact.

OPENCV_TRITON_HELPER_TEST_FAULT is a test-only fault-injection hook:
  hang, slow (sleep after taking the lock), crash_mid_publish (exit 3 after the binary,
  before the manifest), kill_before_rename (SIGKILL after the manifest, before the rename).
"""
import os
import sys

sys.modules["torch"] = None            # any `import torch` now raises: Torch-free by construction
sys.dont_write_bytecode = True         # never write __pycache__ next to the (installed) kernels source
os.environ["TRITON_DISABLE_LINE_INFO"] = "1"

import fcntl          # noqa: E402
import hashlib        # noqa: E402
import importlib.util  # noqa: E402
import json           # noqa: E402
import re             # noqa: E402
import shutil         # noqa: E402
import signal         # noqa: E402
import tempfile       # noqa: E402
from contextlib import contextmanager  # noqa: E402
from pathlib import Path  # noqa: E402
import time           # noqa: E402

PROTOCOL = "opencv-triton-compile/2"
BINARY = "kernel.cubin"
HIP_BINARY = "kernel.hsaco"
T0 = time.time()


class HelperError(Exception):
    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def toolchain_identity(backend, stamps=None):
    # Start with Triton's own compiler, language and native library content
    # key, then cover the backend's external executables and bitcode.
    import triton
    from triton.runtime.cache import triton_key
    from triton.backends.compiler import GPUTarget

    target = GPUTarget(backend, 90 if backend == "cuda" else "gfx90a", 32 if backend == "cuda" else 64)
    compiler = triton.compiler.make_backend(target)
    module = sys.modules[type(compiler).__module__]
    package = Path(module.__file__).parent
    bits = {
        "version": triton.__version__,
        "triton_key": triton_key(),
        "backend": type(compiler).__module__,
        "files": {},
    }
    files = set((package / "bin").glob("*")) | set((package / "lib").glob("*.bc"))
    tool_dirs = {package / "bin", package / "lib"}
    if backend == "cuda":
        for name in ("TRITON_PTXAS_PATH", "TRITON_PTXAS_BLACKWELL_PATH"):
            path = os.environ.get(name)
            if path:
                files.add(Path(path))
    else:
        rocm_path = os.environ.get("ROCM_PATH")
        if rocm_path:
            sdk = Path(rocm_path)
            files |= {sdk / name for name in ("llvm/bin/clang", "llvm/bin/ld.lld", "bin/hipcc")}
            tool_dirs.update(sdk / name for name in ("llvm/bin", "bin", "amdgcn/bitcode", "lib/bitcode"))
            for directory in ("amdgcn/bitcode", "lib/bitcode"):
                files.update((sdk / directory).glob("*.bc"))
    seen = {}
    for path in sorted(files):
        if path.is_file():
            real = path.resolve()
            if real not in seen:
                digest = hashlib.sha256()
                with real.open("rb") as data:
                    for chunk in iter(lambda: data.read(1 << 20), b""):
                        digest.update(chunk)
                seen[real] = digest.hexdigest()
            bits["files"][str(path)] = seen[real]
    if stamps is not None:
        paths = {Path(sys.executable), Path(triton.__file__), *files, *tool_dirs}
        # Package/search directory state detects added or replaced modules as
        # well as edits to the files which supplied Triton's content key.
        triton_dir = Path(triton.__file__).parent
        for base, dirs, names in os.walk(triton_dir):
            dirs[:] = [name for name in dirs if name != "__pycache__"]
            paths.add(Path(base))
            paths.update(Path(base) / name for name in names if Path(name).suffix in (".py", ".so"))
        paths.update(Path(path or os.getcwd()) for path in sys.path)
        for path in sorted(paths):
            while not path.exists() and path.parent != path:
                path = path.parent
            info = path.stat()
            stamps[str(path.absolute())] = ":".join(str(value) for value in
                (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns))
    return sha(json.dumps(bits, sort_keys=True, separators=(",", ":")).encode())


def checked_toolchain_identity(backend, stamps=None):
    if backend not in ("cuda", "hip"):
        raise HelperError("invalid_request", "toolchain identity needs a CUDA or HIP backend")
    try:
        return toolchain_identity(backend, stamps)
    except Exception as exc:
        raise HelperError("toolchain_unavailable", f"cannot identify {backend} compiler: {exc}") from exc


def fault(point: str) -> None:
    f = os.environ.get("OPENCV_TRITON_HELPER_TEST_FAULT", "")
    if not f:
        return
    if point == "after_lock" and f == "hang":
        while True:
            time.sleep(60)
    if point == "after_lock" and f == "slow":
        time.sleep(2.0)
    if point == "mid_publish" and f == "crash_mid_publish":
        os._exit(3)
    if point == "before_rename" and f == "kill_before_rename":
        os.kill(os.getpid(), signal.SIGKILL)


def key_text(key: dict) -> str:
    """KernelKey::text() (provider.cpp), from the protocol's structured key."""
    sig = ", ".join(f"{n}:{t}" for n, t in key["signature"])
    cx = ",".join(f"{n}={int(v)}" for n, v in sorted((n, v) for n, v in key["constexprs"]))
    t = key["target"]
    return (f"kernel={key['kernel']};sig={sig};cx={cx};nw={key['num_warps']};ns={key['num_stages']};"
            f"target={t['backend']}:{t['arch']}:{t['warp_size']};compiler={key['compiler']};source={key['source_sha256']};"
            f"toolchain={key['toolchain_id']};helper={key['helper_sha256']};driver={key['driver_version']}")


def compiler_arch(target: dict) -> int | str:
    arch = target["arch"]
    if isinstance(arch, str):
        if target["backend"] == "cuda" and re.fullmatch(r"[0-9]{2,3}", arch):
            return int(arch)
        if target["backend"] == "hip" and re.fullmatch(r"gfx[0-9][0-9a-z]*(:[a-z][a-z0-9_]*[+-])*", arch):
            # Triton's HIP driver selects the processor here. Keep the entire target
            # ID, including xnack/sramecc modes, in the key and artifact manifest.
            return arch.partition(":")[0]
    raise HelperError("invalid_request", "invalid target backend or architecture")


def check_request(req: dict) -> tuple[dict, str, str]:
    if not isinstance(req, dict) or req.get("protocol") != PROTOCOL:
        raise HelperError("protocol_mismatch", f"request protocol is not {PROTOCOL}")
    try:
        key, text = req["key"], req["key_text"]
        src_path, cache = req["source_path"], req["cache_dir"]
        compiler_arch(key["target"])
        # Check signature/constexpr element types, launch/target integer fields
        # and compiler/source/path strings before serialization or compilation.
        # Canonical key equality and absolute paths are checked separately below.
        ok = (isinstance(key["kernel"], str) and all(isinstance(n, str) and isinstance(t, str) for n, t in key["signature"])
              and all(isinstance(n, str) and isinstance(v, int) and not isinstance(v, bool) for n, v in key["constexprs"])
              and all(isinstance(key[f], int) for f in ("num_warps", "num_stages"))
              and isinstance(key["target"]["backend"], str)
              and isinstance(key["target"]["warp_size"], int) and isinstance(key["compiler"], str)
              and all(isinstance(key[field], str) and re.fullmatch(r"[a-f0-9]{64}", key[field])
                      for field in ("source_sha256", "toolchain_id", "helper_sha256"))
              and type(key["driver_version"]) is int and key["driver_version"] >= 0
              and isinstance(src_path, str) and isinstance(cache, str))
    except (KeyError, TypeError, ValueError) as exc:
        raise HelperError("invalid_request", f"malformed request: {exc!r}")
    if not ok:
        raise HelperError("invalid_request", "malformed request: a field has the wrong type")
    if key_text(key) != text:
        raise HelperError("key_mismatch", "key_text is not the serialisation of key")
    if not os.path.isabs(cache) or not os.path.isabs(src_path):
        raise HelperError("invalid_request", "source_path and cache_dir must be absolute")
    return key, text, sha(text.encode())


def entry_valid(d: str, text: str, digest: str) -> tuple[bool, str]:
    """The helper's own check before it hands out an existing entry."""
    try:
        man_bytes = open(os.path.join(d, "manifest.json"), "rb").read()
        m = json.loads(man_bytes)
        b = open(os.path.join(d, m["binary"]["file"]), "rb").read()
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return False, f"unreadable: {exc!r}"
    if m.get("protocol") != PROTOCOL or m.get("key_text") != text or m.get("key_digest") != digest:
        return False, "manifest names another protocol or key"
    if sha(b) != m["binary"].get("sha256") or len(b) != m["binary"].get("bytes"):
        return False, "binary does not match its manifest"
    return True, sha(man_bytes)


def ptx_params(ptx: str) -> tuple[str, list[str]]:
    # Inspect compiled ABI order, including compiler-added parameters; do not infer it
    # from the source signature. The C++ loader independently checks this manifest.
    m = re.search(r"\.entry\s+(\w+)\s*\((.*?)\)", ptx, re.S)
    if not m:
        raise HelperError("abi_mismatch", "no .entry in the PTX")
    types = []
    for p in m.group(2).split(","):
        t = re.match(r"\s*\.param\s+\.(\w+)", p)
        if not t:
            raise HelperError("abi_mismatch", f"unparsed PTX parameter {p.strip()!r}")
        types.append(t.group(1))
    return m.group(1), types


def compatible(ty: str, ptx: str) -> bool:
    if ty.startswith("*"):
        return ptx == "u64"
    return {"i32": ptx in ("u32", "s32"), "fp32": ptx == "f32"}.get(ty, False)


def amdhsa_params(amdgcn: str) -> tuple[str, list[dict]]:
    """The hip counterpart of ptx_params(): (kernel name, explicit kernel arguments) read from
    the AMDHSA metadata the compiler embeds in the code object. Only `.args` is read:
    `.unfolded_args` repeats it further down. Exactly one kernel entry is expected."""
    i = amdgcn.find("amdhsa.kernels:")
    if i < 0:
        raise HelperError("abi_mismatch", "no amdhsa.kernels metadata in the AMDGCN")
    name, args, kernels, section = None, [], 0, None
    for line in amdgcn[i:].splitlines()[1:]:
        if line and not line.startswith(" "):
            break                                        # the next top-level key (amdhsa.target, ...)
        if not line.strip():
            continue
        m = re.match(r"^  - (\.\w+):\s*(.*)$", line)     # a kernel entry opens with its first key
        if m:
            kernels += 1
        else:
            m = re.match(r"^    (\.\w+):\s*(.*)$", line)   # a further key of the same kernel
        if m:
            section = m.group(1)
            if section == ".name":
                name = m.group(2).strip()
        elif kernels == 1 and section == ".args":         # a line inside the .args list
            body = line.strip()
            if body.startswith("- "):
                args.append({})
                body = body[2:]
            kv = re.match(r"^(\.\w+):\s*(.*)$", body)
            if kv and args:
                args[-1][kv.group(1)] = kv.group(2).strip()
    if kernels != 1 or not name:
        raise HelperError("abi_mismatch", f"expected one amdhsa kernel entry with a name, found {kernels}")
    return name, args


def hip_scalar_class(ty: str, kind: str, size: int):
    """The scalar class stored in the manifest's `ptx` field for a HIP argument,
    or None if the compiler passes it some other way.
    The AMDHSA metadata separates pointers from scalars and gives the size, but not
    signed-vs-float, so i32 and fp32 are told apart by the key's own type string."""
    if ty.startswith("*"):
        return "u64" if kind == "global_buffer" and size == 8 else None
    if kind == "by_value" and size == 4:
        return {"i32": "s32", "fp32": "f32"}.get(ty)
    return None


def hip_abi(key: dict, sig_names: list[str], ck):
    """(entry, abi) for a hip kernel. Every kernel argument must be an explicit one
    (global_buffer / by_value): a hidden_* argument would need the launcher to supply it, and
    launching without it would be silent corruption, so it is refused here instead."""
    entry, args = amdhsa_params(ck.asm["amdgcn"])
    if entry != ck.name:
        raise HelperError("abi_mismatch", f"metadata names kernel {entry!r}, the compiler produced {ck.name!r}")
    parsed = []
    for i, a in enumerate(args):
        try:
            kind, size = a[".value_kind"], int(a[".size"])
        except (KeyError, ValueError):
            raise HelperError("abi_mismatch", f"kernel argument {i} has no .value_kind/.size: {a}")
        if kind not in ("global_buffer", "by_value"):
            raise HelperError("abi_mismatch", f"kernel argument {i} is {kind!r}; the launcher passes explicit arguments only")
        parsed.append((kind, size))
    if len(parsed) < len(sig_names):
        raise HelperError("abi_mismatch", f"AMDHSA entry has {len(parsed)} arguments for {len(sig_names)} runtime arguments")
    extra_names = ["global_scratch", "profile_scratch"]
    abi = []
    for i, (kind, size) in enumerate(parsed):
        if i < len(sig_names):
            n, t = key["signature"][i]
            cls = hip_scalar_class(t, kind, size)
            if cls is None:
                raise HelperError("abi_mismatch", f"argument {n}:{t} is passed as {kind}/{size}")
            abi.append({"name": n, "type": t, "ptx": cls, "null_pointer": False, "abi_source": "amdhsa"})
        else:
            if kind != "global_buffer" or size != 8:
                raise HelperError("abi_mismatch", f"trailing argument {i} is {kind}/{size}, not a pointer")
            j = i - len(sig_names)
            abi.append({"name": extra_names[j] if j < len(extra_names) else f"extra_{j}", "type": "*i8", "ptx": "u64",
                        "null_pointer": True, "abi_source": "amdhsa"})
    return entry, abi


def build(key: dict, src_path: str):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    if f"triton-{triton.__version__}" != key["compiler"]:
        raise HelperError("compiler_mismatch", f"this helper runs triton-{triton.__version__}, the key names {key['compiler']}")
    backend_name = key["target"]["backend"]
    if checked_toolchain_identity(backend_name) != key["toolchain_id"]:
        raise HelperError("compiler_mismatch", "the effective toolchain differs from the compile key")
    if backend_name not in ("cuda", "hip"):
        raise HelperError("invalid_request", f"backend {backend_name!r}: this helper builds cuda and hip only")
    spec = importlib.util.spec_from_file_location(f"opencv_triton_kernels_{key['source_sha256'][:12]}", src_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    fn = getattr(mod, key["kernel"], None)
    if fn is None or not hasattr(fn, "arg_names"):
        raise HelperError("invalid_request", f"{key['kernel']} is not a jit function of the source")
    cx_names = {p.name for p in fn.params if p.is_constexpr}
    runtime = [a for a in fn.arg_names if a not in cx_names]
    sig_names = [n for n, _ in key["signature"]]
    if runtime != sig_names:
        raise HelperError("invalid_request", f"signature {sig_names} is not the kernel's runtime arguments {runtime}")
    if {n for n, _ in key["constexprs"]} != cx_names:
        raise HelperError("invalid_request", f"constexprs {sorted(n for n, _ in key['constexprs'])} != the kernel's {sorted(cx_names)}")
    full = {a: "constexpr" for a in fn.arg_names}
    full.update({n: t for n, t in key["signature"]})
    src = ASTSource(fn, full, {n: v for n, v in key["constexprs"]}, {})   # no implicit specialisation
    target = GPUTarget(backend_name, compiler_arch(key["target"]), key["target"]["warp_size"])
    backend = triton.compiler.make_backend(target)
    opts = backend.parse_options({"num_warps": key["num_warps"], "num_stages": key["num_stages"]})
    try:
        ck = triton.compile(src, target=target, options=opts.__dict__)
    except Exception as exc:  # noqa: BLE001 -- any compiler failure is a structured error
        raise HelperError("compile_failed", compile_error_text(exc))
    md = ck.metadata
    if getattr(md, "global_scratch_size", 0) or getattr(md, "profile_scratch_size", 0):
        raise HelperError("unsupported_scratch", "the kernel needs global/profile scratch memory; the launcher passes null")
    launch = {"threads_per_block": md.num_warps * md.warp_size, "num_warps": md.num_warps, "warp_size": md.warp_size,
              "num_ctas": getattr(md, "num_ctas", 1), "shared_bytes": md.shared,
              "global_scratch_bytes": int(getattr(md, "global_scratch_size", 0) or 0),
              "profile_scratch_bytes": int(getattr(md, "profile_scratch_size", 0) or 0)}
    if backend_name == "hip":
        entry, abi = hip_abi(key, sig_names, ck)
        return entry, HIP_BINARY, "hsaco", ck.asm["hsaco"], abi, launch, triton.__version__
    entry, types = ptx_params(ck.asm["ptx"])
    if len(types) < len(sig_names):
        raise HelperError("abi_mismatch", f"PTX entry has {len(types)} parameters for {len(sig_names)} arguments")
    extra_names = ["global_scratch", "profile_scratch"]
    abi = []
    for i, ptx in enumerate(types):
        if i < len(sig_names):
            n, t = key["signature"][i]
            if not compatible(t, ptx):
                raise HelperError("abi_mismatch", f"argument {n}:{t} is passed as .{ptx}")
            abi.append({"name": n, "type": t, "ptx": ptx, "null_pointer": False})
        else:
            if ptx != "u64":
                raise HelperError("abi_mismatch", f"trailing PTX parameter {i} is .{ptx}, not a pointer")
            j = i - len(sig_names)
            abi.append({"name": extra_names[j] if j < len(extra_names) else f"extra_{j}", "type": "*i8", "ptx": ptx,
                        "null_pointer": True})
    return entry, BINARY, "cubin", ck.asm["cubin"], abi, launch, triton.__version__


def compile_error_text(exc: BaseException) -> str:
    """The cause, not the call site. Triton wraps a failure once per jit-function frame;
    the deepest CompilationError.error_message is what went wrong, the outermost frame is
    where in the kernel. Both are reported, capped."""
    chain, e = [], exc
    while e is not None and len(chain) < 32:
        chain.append(e)
        e = e.__cause__ or e.__context__
    cause = next((str(getattr(x, "error_message", "") or "").strip() for x in reversed(chain)
                  if str(getattr(x, "error_message", "") or "").strip()), "")
    if not cause:
        lines = [l for l in str(chain[-1]).splitlines() if l.strip() and l.strip() != "^"]
        cause = lines[-1].strip() if lines else ""
    where = str(exc).splitlines()[0] if str(exc) else ""
    return f"{type(chain[-1]).__name__}: {cause} ({where})"[:2000]


def write_synced(path: str, data: bytes) -> None:
    with open(path, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def fsync_dir(path: str) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@contextmanager
def cache_writer(cache):
    path = os.path.join(cache, ".cache.lock")
    inherited = os.environ.pop("OPENCV_TRITON_CACHE_LOCK_FD", None)
    if inherited is not None:
        try:
            fd = int(inherited)
            if not os.path.samestat(os.fstat(fd), os.stat(path)):
                raise ValueError("lock descriptor names another file")
        except (OSError, ValueError) as exc:
            raise HelperError("cache_lock_invalid", str(exc)) from exc
        os.set_inheritable(fd, False)
        yield
        return
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def identify_request(req):
    cache, key = req.get("cache_dir"), req.get("receipt_key")
    if not isinstance(cache, str) or not os.path.isabs(cache) or not isinstance(key, str) or not re.fullmatch(r"[a-f0-9]{64}", key):
        raise HelperError("invalid_request", "invalid compiler identity receipt path")
    stamps = {}
    identity = checked_toolchain_identity(req.get("backend"), stamps)
    limit = cache_limit()
    receipt = json.dumps({"toolchain_id": identity, "files": list(stamps.items())},
                         separators=(",", ":")).encode()
    # The enclosing cache directory may also be used by an offline reader.
    # Publishing the receipt is optional, so a read-only cache can still run.
    try:
        with cache_writer(cache):
            if len(receipt) <= limit:
                directory = Path(cache) / ".toolchain"
                directory.mkdir(exist_ok=True)
                temporary = directory / ".receipt.tmp"
                write_synced(temporary, receipt)
                os.replace(temporary, directory / (key + ".json"))
            apply_cache_budget(cache, limit)
    except OSError:
        pass
    return {"status": "identified", "toolchain_id": identity}


def cache_limit():
    configured = os.environ.get("OPENCV_TRITON_CACHE_MAX_BYTES") or str(1 << 30)
    digits = configured.lstrip("0")
    if (not re.fullmatch(r"[0-9]{1,20}", digits) or
            int(digits) > sys.maxsize * 2 + 1):
        raise HelperError("invalid_cache_budget", "cache budget must be a positive byte count")
    return int(digits)


def cache_entries(cache):
    for entry in os.scandir(cache):
        name = entry.name
        if entry.is_dir(follow_symlinks=False) and (
            name in (".triton", ".toolchain") or
            re.fullmatch(r"(?:[a-f0-9]{64}|\.bad-[a-f0-9]{64}-\d+|\.tmp-[a-f0-9]{64}-[\w-]+)", name)
        ):
            yield entry


def tree_bytes(path):
    total = 0
    for base, _, names in os.walk(path, followlinks=False):
        for name in names:
            entry = os.path.join(base, name)
            if not os.path.islink(entry):
                total += os.stat(entry).st_size
    return total


def prune_cache(cache, limit, protected=None):
    entries = [(entry, tree_bytes(entry.path)) for entry in cache_entries(cache)]
    total = sum(size for _, size in entries)
    protected_size = next((size for entry, size in entries if entry.path == protected), 0)
    if protected_size > limit:
        raise HelperError("cache_budget_exceeded", "artifact exceeds the cache budget")
    if total <= limit:
        return
    low = max(limit * 4 // 5, protected_size)
    # Discard quarantine first, then compiler intermediates, then the least
    # recently read completed artifacts.
    def priority(item):
        entry = item[0]
        kind = 0 if entry.name.startswith(".bad-") else 1 if entry.name in (".triton", ".toolchain") else 2
        return kind, entry.stat().st_mtime_ns, entry.name
    for entry, size in sorted(entries, key=priority):
        if total <= low:
            break
        if entry.path != protected:
            shutil.rmtree(entry.path)
            total -= size


def remove_abandoned_staging(cache):
    # Only call while holding the exclusive cache writer lock.
    for entry in cache_entries(cache):
        if entry.name.startswith(".tmp-"):
            shutil.rmtree(entry.path)


def apply_cache_budget(cache, limit, protected=None):
    remove_abandoned_staging(cache)
    prune_cache(cache, limit, protected)
    marker = Path(cache) / ".cache-budget"
    current = str(limit).encode()
    if not marker.exists() or marker.read_bytes() != current:
        pending = marker.with_suffix(".tmp")
        write_synced(pending, current)
        os.replace(pending, marker)


def serve(raw: bytes) -> dict:
    try:
        req = json.loads(raw)
    except ValueError as exc:
        raise HelperError("invalid_request", f"request is not JSON: {exc}")
    if isinstance(req, dict) and req.get("protocol") == PROTOCOL and req.get("operation") == "identify":
        return identify_request(req)
    if isinstance(req, dict) and req.get("protocol") == PROTOCOL and req.get("operation") == "maintain_cache":
        cache = req.get("cache_dir")
        if not isinstance(cache, str) or not os.path.isabs(cache):
            raise HelperError("invalid_request", "invalid cache maintenance path")
        with cache_writer(cache):
            apply_cache_budget(cache, cache_limit())
        return {"status": "cache_maintained"}
    key, text, digest = check_request(req)
    if sha(Path(__file__).read_bytes()) != key["helper_sha256"]:
        raise HelperError("compiler_mismatch", "compile helper content differs from the compile key")
    out = {"key_digest": digest}
    src_path, cache = req["source_path"], req["cache_dir"]
    try:
        src_bytes = open(src_path, "rb").read()
    except OSError as exc:
        raise HelperError("source_mismatch", f"cannot read the kernels source: {exc}")
    if sha(src_bytes) != key["source_sha256"]:
        raise HelperError("source_mismatch", "the kernels source does not have the key's sha256")
    os.makedirs(cache, exist_ok=True)
    os.environ["TRITON_CACHE_DIR"] = os.path.join(cache, ".triton")   # private, never the user's
    final = os.path.join(cache, digest)
    limit = cache_limit()
    with cache_writer(cache):
        remove_abandoned_staging(cache)
        fault("after_lock")
        if os.path.isdir(final):
            if tree_bytes(final) > limit:
                apply_cache_budget(cache, limit)
                raise HelperError("cache_budget_exceeded", "existing artifact exceeds the cache budget")
            ok, info = entry_valid(final, text, digest)
            if ok:
                if time.time() - os.stat(final).st_mtime >= 60:
                    os.utime(final, None)
                apply_cache_budget(cache, limit, final)
                return dict(out, status="cached", artifact_dir=final, manifest_sha256=info)
            os.rename(final, os.path.join(cache, f".bad-{digest}-{int(time.time() * 1000)}"))
            out["replaced_invalid_entry"] = info
        try:
            entry, binfile, binfmt, binary, abi, launch, tver = build(key, src_path)
        except Exception:
            apply_cache_budget(cache, limit)
            raise
        tmp = tempfile.mkdtemp(prefix=f".tmp-{digest}-{os.getpid()}-", dir=cache)
        write_synced(os.path.join(tmp, binfile), binary)
        fault("mid_publish")
        manifest = {"protocol": PROTOCOL, "key": key, "key_text": text, "key_digest": digest, "function": entry,
                    "binary": {"file": binfile, "format": binfmt, "sha256": sha(binary), "bytes": len(binary)},
                    "abi": abi, "launch": launch,
                    "build": {"triton_version": tver, "driver_version": key["driver_version"],
                              "line_info": False, "python": sys.version.split()[0],
                              "torch_loaded": False, "created_unix": round(time.time(), 3)}}
        man_bytes = (json.dumps(manifest, indent=1, sort_keys=False) + "\n").encode()
        write_synced(os.path.join(tmp, "manifest.json"), man_bytes)
        fsync_dir(tmp)
        fault("before_rename")
        if len(binary) + len(man_bytes) > limit:
            shutil.rmtree(tmp)
            apply_cache_budget(cache, limit)
            raise HelperError("cache_budget_exceeded", "compiled artifact exceeds the cache budget")
        os.rename(tmp, final)                       # the one step that publishes
        apply_cache_budget(cache, limit, final)
        fsync_dir(cache)
        return dict(out, status="compiled", artifact_dir=final, manifest_sha256=sha(man_bytes))


def main() -> int:
    if len(sys.argv) == 3 and sys.argv[1] == "--identify":
        try:
            print(checked_toolchain_identity(sys.argv[2]))
            return 0
        except HelperError as exc:
            print(exc, file=sys.stderr)
            return 2
    if len(sys.argv) != 3 or sys.argv[1] != "--request":
        print("usage: compile_helper.py --request <request.json>", file=sys.stderr)
        return 64
    raw = open(sys.argv[2], "rb").read()
    resp = {"protocol": PROTOCOL, "request_sha256": sha(raw), "key_digest": None, "status": "error", "error": None,
            "artifact_dir": None, "manifest_sha256": None}
    code = 0
    try:
        resp.update(serve(raw))
    except HelperError as exc:
        resp.update(status="error", error={"kind": exc.kind, "message": str(exc)})
        try:
            resp["key_digest"] = sha(json.loads(raw)["key_text"].encode())
        except Exception:  # noqa: BLE001
            pass
        code = 2
    resp["elapsed_s"] = round(time.time() - T0, 3)
    resp["helper"] = {"torch_blocked": sys.modules.get("torch", 0) is None,
                      "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
    sys.stdout.write(json.dumps(resp, separators=(",", ":")) + "\n")
    sys.stdout.flush()
    return code


if __name__ == "__main__":
    sys.exit(main())
