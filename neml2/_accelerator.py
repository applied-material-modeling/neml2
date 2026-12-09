# Copyright 2024, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: NEML2 -- the New Engineering material Model Library, version 2
# By: Argonne National Laboratory
# OPEN SOURCE LICENSE (MIT)
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

"""Accelerator (device-family) abstraction shared by the AOTI CLI, the Python
shim, and the C++ folder-name helper.

The on-disk artifact layout is ``<root>/<device>/<dtype>/<segment>.pt2``. The
``<device>`` segment is the lowercase ``torch.device(...).type`` string, which
must agree byte-for-byte with what the C++ loader (``device_folder_name`` in
``neml2/csrc/aoti/DeviceLayout.h``) produces. This module is the single Python
source of truth for that spelling.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path

import torch

from .settings import DEFAULT_BATCH_MAX

# Every device family NEML2 knows how to route through the compile / dispatch
# pipeline. Adding a new family (e.g. ``"mtia"``) is a one-line append plus one
# entry in ``TOOLCHAIN_CHECKS`` and, on the C++ side, one enum in
# ``neml2/csrc/aoti/DeviceLayout.h::is_accelerator``.
KNOWN_FAMILIES: tuple[str, ...] = ("cpu", "cuda", "xpu", "hip", "mps")

# torch device families that need no per-family compile-time toolchain preflight
# and that the C++ runtime treats as "no-op" from the accelerator dispatch's
# point of view. ``cpu`` runs on whatever host compiler torch was built against;
# ``meta`` is torch's shape-only device (no data, no kernels) used by test /
# tracing scaffolding, so it never needs a real toolchain either. Every other
# family reachable through ``target_accelerator_family`` must have a
# ``TOOLCHAIN_CHECKS`` entry; an unrecognised family fails loudly instead of
# sneaking through to a compile the C++ runtime can't route.
_NON_ACCELERATOR_FAMILIES: tuple[str, ...] = ("cpu", "meta")


def parse_device_spec(s: str) -> torch.device:
    """Parse a device spec (``"cpu"``, ``"cuda"``, ``"xpu:0"``, ...) into
    a :class:`torch.device`, validating the family is one NEML2 supports.

    Cross-compilation is intentional: this accepts ``"xpu"`` on a machine
    with no XPU runtime, because the compile CLI may be producing an
    artifact for a different host. The runtime toolchain preflight
    (:func:`check_toolchain`) is the actual gate on "can this machine
    compile the requested family here."
    """
    try:
        dev = torch.device(s)
    except (RuntimeError, TypeError) as exc:
        raise ValueError(
            f"neml2: unknown device family in spec '{s}'. "
            f"Known families: {', '.join(KNOWN_FAMILIES)}."
        ) from exc
    if dev.type not in KNOWN_FAMILIES:
        raise ValueError(
            f"neml2: unknown device family '{dev.type}' in spec '{s}'. "
            f"Known families: {', '.join(KNOWN_FAMILIES)}."
        )
    return dev


def folder_name(dev: torch.device | str) -> str:
    """Return the lowercase family name used in the ``<device>/<dtype>/``
    artifact leaf. Matches ``torch.device.type`` verbatim; kept as a named
    helper so a future rename lands in one place.
    """
    if isinstance(dev, str):
        dev = parse_device_spec(dev)
    return dev.type


def target_accelerator_family(tensors: Iterable[torch.Tensor]) -> str | None:
    """Return the first *accelerator* family seen across *tensors*, or ``None``
    if every tensor's device family is one that needs no toolchain preflight
    (``cpu``, ``meta``).

    Rules, matching the C++ dispatcher's device routing:

    - A family in :data:`_NON_ACCELERATOR_FAMILIES` (``cpu``, ``meta``) is
      transparently skipped -- it needs no per-family codegen compiler, and the
      C++ runtime doesn't route it as an accelerator.
    - A family in :data:`KNOWN_FAMILIES` and not in the non-accelerator set
      (i.e. ``cuda`` / ``xpu`` / ``hip`` / ``mps``) is returned so the AOTI
      compile preflight can run :func:`check_toolchain` for it.
    - Anything else is a bug: the C++ folder-name mapping and the dispatcher
      can't route it, so silently letting a compile continue would produce an
      artifact NEML2's runtime cannot load. Raise :class:`ValueError` at the
      front instead.
    """
    for t in tensors:
        fam = t.device.type
        if fam in _NON_ACCELERATOR_FAMILIES:
            continue
        if fam in KNOWN_FAMILIES:
            return fam
        raise ValueError(
            f"neml2: example input on device family '{fam}' is not one NEML2 "
            f"knows how to route. Known accelerator families: "
            f"{', '.join(f for f in KNOWN_FAMILIES if f not in _NON_ACCELERATOR_FAMILIES)} "
            f"(plus {', '.join(_NON_ACCELERATOR_FAMILIES)} which need no toolchain)."
        )
    return None


# ---- Per-family toolchain preflights ---------------------------------------
#
# Each entry raises ``RuntimeError`` (with a recipe) when the machine is not
# set up to compile artifacts for that family. ``check_toolchain(family)`` is
# the single dispatch point.
#
# CUDA (NVIDIA) and the ROCm build's ``cuda`` family (AMD) have been validated
# end-to-end. XPU / native-HIP checks start as minimal runtime-presence probes;
# if a user hits a cryptic "compiler not found" during Inductor codegen, tighten
# these based on the actual error.


def _check_cpu_toolchain() -> None:
    """CPU AOTI uses whatever host C++ compiler torch itself was built to
    call. No preflight required."""
    return


def _is_rocm() -> bool:
    """Whether torch is a ROCm build, which exposes AMD GPUs as the ``cuda`` family."""
    return getattr(torch.version, "hip", None) is not None


def _check_cuda_family_toolchain() -> None:
    """Preflight for the ``cuda`` family: an NVIDIA GPU on a CUDA build of torch,
    an AMD GPU on a ROCm build. Runs the check for the toolchain this build
    compiles with."""
    if _is_rocm():
        _check_rocm_toolchain()
    else:
        _check_cuda_toolchain()


def _check_cuda_toolchain() -> None:
    """Raise a recipe-bearing ``RuntimeError`` when ``nvcc`` is missing.

    Inductor's CUDA backend needs ``nvcc`` to compile the generated
    kernels. The default ``torch`` wheel bundles the CUDA *runtime* but
    not the compiler -- without ``nvcc`` you hit a cryptic
    ``OSError: CUDA_HOME environment variable is not set`` deep inside
    ``torch._inductor`` partway through the AOT compile. Surface the
    install recipe early instead.
    """
    import shutil

    from torch.utils.cpp_extension import CUDA_HOME

    nvcc = shutil.which("nvcc")
    if not nvcc and CUDA_HOME:
        candidate = Path(CUDA_HOME) / "bin" / "nvcc"
        if candidate.exists():
            nvcc = str(candidate)
    if nvcc:
        return
    raise RuntimeError(
        "compile_model: CUDA AOTI export requires `nvcc` but none was found "
        "(neither on PATH nor under CUDA_HOME).\n"
        "\n"
        "The default torch wheel bundles the CUDA *runtime* (libcudart etc.) "
        "but not the compiler. The lightest-weight fix:\n"
        "\n"
        "    pip install nvidia-cuda-nvcc\n"
        "    export CUDA_HOME=\"$(python -c '\\\n"
        "        import pathlib, site\\n"
        "        print(next(p for sp in site.getsitepackages()\\n"
        '                   for p in pathlib.Path(sp, "nvidia").glob("cu*")\\n'
        '                   if (p / "bin/nvcc").exists()))\')"\n'
        '    export PATH="$CUDA_HOME/bin:$PATH"\n'
        "\n"
        "Or use a system install (`apt install nvidia-cuda-toolkit`, conda's "
        "`cudatoolkit-dev`, NVIDIA's network installer) and point CUDA_HOME at "
        "its root. See doc/content/installation/deps.md for details. "
        "CPU AOTI export needs none of this -- only inputs on a CUDA device "
        "trigger this check."
    )


def _check_rocm_toolchain() -> None:
    """Raise a recipe-bearing ``RuntimeError`` when no ROCm installation is found.

    ROCm builds of torch expose AMD GPUs as the ``cuda`` family, so
    ``--device cuda`` targets them. Inductor then builds the AOTI wrapper
    against the HIP headers of a ROCm installation, links it to that
    installation's HIP runtime, and bundles multi-architecture kernels with its
    ``clang``. It finds the installation through torch's ``ROCM_HOME``:
    ``ROCM_HOME`` or ``ROCM_PATH`` if set, else the root above the ``hipcc`` on
    ``PATH``. The torch ROCm wheel bundles the HIP *runtime* but not the
    headers, so without an installation the compile fails partway through with
    ``OSError: ROCM_HOME environment variable is not set`` from deep inside
    ``torch._inductor``. Surface the fix early instead.
    """
    from torch.utils.cpp_extension import ROCM_HOME

    if ROCM_HOME and (Path(ROCM_HOME) / "include" / "hip" / "hip_runtime.h").exists():
        return
    found = f"ROCM_HOME resolved to '{ROCM_HOME}', which has no include/hip/hip_runtime.h"
    raise RuntimeError(
        "compile_model: AOTI export for an AMD GPU (device 'cuda' on a ROCm build "
        "of torch) needs a ROCm installation, but none was found ("
        + (found if ROCM_HOME else "ROCM_HOME, ROCM_PATH and `hipcc` on PATH are all unset")
        + ").\n"
        "\n"
        "Make the ROCm installation torch was built against visible: load its "
        "environment module, or set ROCM_PATH to its root "
        f"(this torch was built against HIP {torch.version.hip}). CPU AOTI export "
        "needs none of this -- only inputs on a GPU trigger this check."
    )


def _check_xpu_toolchain() -> None:
    """Preflight for Intel XPU AOTI export.

    Minimal today: verify torch was built with XPU support and reports an
    available device. Intel's Inductor backend may need a DPC++/oneAPI
    compiler on PATH analogous to ``nvcc`` for CUDA -- if a user hits a
    cryptic compiler error at AOT time, tighten this check with the
    specific binary the backend shells out to.
    """
    # TODO(xpu-toolchain): once validated on Intel GPU hardware, add a
    # dpcpp/icx-equivalent PATH check with an install recipe.
    xpu = getattr(torch, "xpu", None)
    if xpu is None or not xpu.is_available():
        raise RuntimeError(
            "compile_model: XPU AOTI export requires a torch build with XPU "
            "support and an available Intel GPU. The default torch wheel does "
            "not include XPU; install the XPU-enabled build:\n"
            "\n"
            "    pip install torch --index-url https://download.pytorch.org/whl/xpu\n"
            "\n"
            "Verify with `python -c 'import torch; print(torch.xpu.is_available())'`."
        )


def _check_hip_toolchain() -> None:
    """Preflight for AMD ROCm/HIP AOTI export via native ``torch.hip``.

    Note: ROCm-built PyTorch historically aliases ``torch.cuda`` to HIP, so
    ROCm users typically spell devices as ``"cuda"`` and take the CUDA path.
    This check is for the newer, distinct ``at::kHIP`` / ``torch.hip``
    surface.
    """
    # TODO(hip-toolchain): once validated on ROCm hardware, tighten with the
    # actual codegen-compiler check (hipcc/clang) and an install recipe.
    hip = getattr(torch, "hip", None)
    if hip is None or not hip.is_available():
        raise RuntimeError(
            "compile_model: HIP AOTI export requires a torch build with native "
            "HIP support (`torch.hip`) and an available AMD GPU. Note that "
            "ROCm-built PyTorch typically exposes AMD GPUs via `torch.cuda` "
            "instead -- if that is your setup, use `--device cuda` and the "
            "existing CUDA path."
        )


def _check_mps_toolchain() -> None:
    """Preflight for Apple Silicon MPS AOTI export.

    MPS has no separate codegen-compiler analogous to nvcc, so runtime
    availability is the whole check.
    """
    if not (getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()):
        raise RuntimeError(
            "compile_model: MPS AOTI export requires a torch build with MPS "
            "support and an available Apple Silicon GPU. Verify with "
            "`python -c 'import torch; print(torch.backends.mps.is_available())'`."
        )


TOOLCHAIN_CHECKS: dict[str, Callable[[], None]] = {
    "cpu": _check_cpu_toolchain,
    "cuda": _check_cuda_family_toolchain,
    "xpu": _check_xpu_toolchain,
    "hip": _check_hip_toolchain,
    "mps": _check_mps_toolchain,
}


#: Default ``batch_max`` for devices whose kernel-launch limit counts threads
#: per grid dimension (AMD GPUs, Apple GPUs); see :func:`default_batch_max`.
THREAD_GRID_BATCH_MAX: int = 1 << 18


def _launch_limit_counts_threads(family: str) -> bool:
    """Whether *family*'s kernel-launch limit counts threads per grid dimension.

    - HIP (``cuda`` on a ROCm build, and native ``hip``): ``gridDim.x *
      blockDim.x`` must be below $2^{32}$ (``hipModuleLaunchKernel`` in
      ``hip_runtime_api.h``).
    - MPS: at most $2^{32} - 1$ threads per grid axis, because Metal's
      ``thread_position_in_grid`` is 32-bit. Newer PyTorch rejects a larger
      grid in ``MetalKernelFunction::dispatch``
      (``aten/src/ATen/native/mps/OperationUtils.mm``); older releases let
      Metal truncate it silently.

    The other families count blocks, or have no launch grid:

    - NVIDIA CUDA: $2^{31} - 1$ blocks in x.
    - XPU (Level Zero): $2^{32} - 1$ work-groups per dimension
      (``maxGroupCountX``, ``level_zero/core/source/device/device.cpp`` in
      intel/compute-runtime).
    - CPU: no launch grid at all.

    A block count stays out of reach for any batch that fits in memory.
    """
    if family == "cuda":
        return _is_rocm()
    return family in ("hip", "mps")


def default_batch_max(devices: Iterable[str]) -> int:
    """Default ``batch_max`` -- the largest dynamic batch an AOTI artifact is
    compiled for -- when it targets *devices* (bare or indexed device strings).

    :data:`THREAD_GRID_BATCH_MAX` when a device's launch limit counts threads
    per grid dimension (AMD GPUs, Apple GPUs; see
    :func:`_launch_limit_counts_threads`), else
    :data:`neml2.settings.DEFAULT_BATCH_MAX`. One artifact shares one metadata
    file across its devices, so a multi-device compile takes the smallest
    default.

    Inductor sizes the grid from the dynamic batch at each call but picks block
    sizes for its compile-time size hint (8192 rows for neml2's unbacked batch
    dim). It does not check a thread limit against the actual batch, so a large
    enough batch launches more threads than the device accepts. On HIP this
    fails with "CUDA driver error: invalid configuration argument". The threads
    per batch entry come from autotuning, not from neml2. For example, a
    persistent reduction that runs one row per 64-thread block launches
    $64 \\times$ its per-entry element count.

    Measured on an MI250X (torch 2.10.0a0+git449b176, HIP 6.4.43484, Triton
    3.6.0): the Jacobian graph of a crystal plasticity model has such a kernel,
    at 5184 threads per entry, which caps it at about 828k entries. Its Jacobian
    ran at 524,288 entries and failed at 1,048,576, with Inductor's 1D and
    default 2D tiling alike. $2^{18}$ leaves that model a factor of three. MPS
    and XPU have not been measured; MPS takes the same default because its
    limit counts threads too (Inductor's Metal backend launches one thread per
    element, so it is no tighter than HIP's). A batch above ``batch_max`` is
    rejected at run time and split by ``DispatchedModel``. Raise it with
    ``neml2-compile --batch-max`` only after checking the largest batch the
    artifact runs.
    """
    families = {str(d).split(":", 1)[0] for d in devices}
    if any(_launch_limit_counts_threads(f) for f in families):
        return THREAD_GRID_BATCH_MAX
    return DEFAULT_BATCH_MAX


def check_toolchain(family: str) -> None:
    """Raise ``RuntimeError`` if this host cannot compile AOTI artifacts for
    *family*. ``family`` must be one of :data:`KNOWN_FAMILIES`.
    """
    if family not in TOOLCHAIN_CHECKS:
        raise ValueError(
            f"neml2: no toolchain preflight registered for device family '{family}'. "
            f"Known families: {', '.join(KNOWN_FAMILIES)}."
        )
    TOOLCHAIN_CHECKS[family]()


# ---- Device x dtype compatibility ------------------------------------------
#
# Not every device family supports every floating-point dtype torch itself
# knows about. Today only one hard restriction matters for NEML2:
#
#   MPS (Apple Silicon) has no float64 kernel path. Even the ATen fallback
#   throws at runtime; there is no software emulation.
#
# The table is a small allow-list keyed by family. Add rows as more restricted
# accelerators enter ``KNOWN_FAMILIES``. Families absent from the table are
# assumed to accept every dtype ``neml2-compile`` supports (float64 + float32).
_UNSUPPORTED_DTYPES: dict[str, frozenset[str]] = {
    "mps": frozenset({"float64"}),
}


def is_compatible(family: str, dtype: str) -> bool:
    """Return whether (device *family*, *dtype*) is a supported combination.

    Only rejects known-bad pairs (from :data:`_UNSUPPORTED_DTYPES`); an unknown
    family is treated as permissive so this predicate never fabricates a new
    restriction. The CLI callers filter their user-supplied combinations
    through this and warn / error accordingly.
    """
    return dtype not in _UNSUPPORTED_DTYPES.get(family, frozenset())


def partition_compatible_devices(devices: Iterable[str], dtype: str) -> tuple[list[str], list[str]]:
    """Split *devices* into (compatible, incompatible) with the given *dtype*.

    Preserves input order in both output lists. The CLI uses this to warn on
    every dropped ``(device, dtype)`` combination and to error out when nothing
    valid remains.
    """
    ok: list[str] = []
    bad: list[str] = []
    for d in devices:
        fam = parse_device_spec(d).type
        (ok if is_compatible(fam, dtype) else bad).append(d)
    return ok, bad
