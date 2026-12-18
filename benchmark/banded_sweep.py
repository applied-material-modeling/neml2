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

"""Dense against ``block_tridiagonal`` on a 1D finite-volume system: build and solve.

One implicit advection-diffusion-reaction step on ``N`` cells (a site unknown
``c``) plus a global unknown ``f`` that sums it, at a batch of ``B`` independent
points. For each ``(layout, N, B)`` the sweep times one Newton iteration split
into its two parts, and records the peak device memory of each:

* **build** -- the residual and its Jacobian (the ``*_jacobian`` graph),
* **solve** -- the linear solve of the Newton step (the ``*_solve`` graph).

Layouts: ``dense`` (site group ``dense``, ``SchurComplement`` with ``DenseLU``) and
``banded`` (site group ``block_tridiagonal``, ``SchurComplement`` with
``BlockTridiagonal``). Routes: ``py-eager`` (the native system), ``py-aoti`` (the
compiled graphs loaded in Python) and ``cpp-aoti`` (the whole compiled model,
Newton included, through ``neml2.aoti.Model``; reported as one total).

An out-of-memory point is recorded as such and the sweep goes on.

Usage::

    python -m benchmark.banded_sweep --device cuda --sites 60 120 240 480 960 2000 \\
        --batch 1000 10000 --routes py-eager py-aoti cpp-aoti --output results.json
    python -m benchmark.banded_sweep --plot results.json --figure banded.png

``--output`` writes CSV when the name ends in ``.csv`` (the committed form, under
``benchmark/results/``), JSON otherwise.
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import tempfile
import time
from pathlib import Path

import torch

LAYOUTS = ("dense", "banded")
ROUTES = ("py-eager", "py-aoti", "cpp-aoti")


_RESIDUAL_MODELS = (
    "advective_flux diffusive_flux total_flux lbc rbc divergence rate integrate total f_residual"
)


def model_text(n_site: int, layout: str) -> str:
    """HIT input of the benchmark system on ``n_site`` cells."""
    banded = layout == "banded"
    structure = "block_tridiagonal dense" if banded else "dense dense"
    primary = "bt" if banded else "lu"
    return f"""
[Settings]
  [example_batch_shape]
    c = '(2; {n_site})'
    c~1 = '(2; {n_site})'
    v_edge = '(2; {n_site - 1})'
  []
[]
[Tensors]
  [edges]
    type = Python
    expr = 'linspace(Scalar(0.0).sub_batch, Scalar(1.0).sub_batch, {n_site + 1})'
  []
  [centers]
    type = Python
    expr = 'Scalar(0.5 * (edges.data[..., 1:] + edges.data[..., :-1]), sub_batch_ndim=1)'
  []
  [dx]
    type = Python
    expr = 'Scalar(edges.data[..., 1:] - edges.data[..., :-1], sub_batch_ndim=1)'
  []
  [dxc]
    type = Python
    expr = 'Scalar(centers.data[..., 1:] - centers.data[..., :-1], sub_batch_ndim=1)'
  []
  [D]
    type = Python
    expr = 'Scalar(torch.full(({n_site - 1},), 1e-3, dtype=torch.float64), sub_batch_ndim=1)'
  []
[]
[Models]
  [advective_flux]
    type = FiniteVolumeUpwindedAdvectiveFlux
    u = 'c'
    v_edge = 'v_edge'
  []
  [diffusive_flux]
    type = FiniteVolumeGradient
    u = 'c'
    prefactor = 'D'
    dx = 'dxc'
  []
  [total_flux]
    type = ScalarLinearCombination
    from = 'grad_u flux'
    to = 'J'
    weights = '1 1'
  []
  [lbc]
    type = FiniteVolumeAppendBoundaryCondition
    input = 'J'
    bc_value = 0.0
    side = 'left'
  []
  [rbc]
    type = FiniteVolumeAppendBoundaryCondition
    input = 'J_with_bc_left'
    bc_value = 0.0
    side = 'right'
  []
  [divergence]
    type = FiniteVolumeGradient
    u = 'J_with_bc_left_with_bc_right'
    dx = 'dx'
    grad_u = 'flux_div'
  []
  [rate]
    type = ScalarLinearCombination
    from = 'flux_div c f'
    to = 'c_rate'
    weights = '1 -0.1 0.01'
  []
  [integrate]
    type = ScalarBackwardEulerTimeIntegration
    variable = 'c'
  []
  [total]
    type = ScalarIntermediateSum
    from = 'c'
    to = 'c_total'
  []
  [f_residual]
    type = ScalarLinearCombination
    from = 'f c_total'
    to = 'f_residual'
    weights = '1 -{1.0 / n_site}'
  []
  [residual]
    type = ComposedModel
    models = '{_RESIDUAL_MODELS}'
  []
  [model]
    type = ImplicitUpdate
    equation_system = 'eq_sys'
    solver = 'newton'
  []
[]
[EquationSystems]
  [eq_sys]
    type = NonlinearSystem
    model = 'residual'
    unknowns = 'c ; f'
    residuals = 'c_residual ; f_residual'
    structure = '{structure}'
  []
[]
[Solvers]
  [lu]
    type = DenseLU
  []
  [bt]
    type = BlockTridiagonal
  []
  [schur]
    type = SchurComplement
    primary_solver = '{primary}'
    schur_solver = 'lu'
  []
  [newton]
    type = Newton
    linear_solver = 'schur'
    abs_tol = 1e-10
    rel_tol = 1e-10
    max_its = 4
  []
[]
"""


def _inputs(n_site: int, n_batch: int, device: str) -> dict[str, torch.Tensor]:
    """Raw inputs ``(B, *sub)``: a Gaussian pulse, edge velocities of both signs."""
    x = (torch.arange(n_site, dtype=torch.float64) + 0.5) / n_site
    pulse = torch.exp(-0.5 * ((x - 0.3) / 0.05) ** 2)
    scale = torch.linspace(0.5, 1.5, n_batch, dtype=torch.float64)[:, None]
    v = 0.5 * torch.sin(torch.linspace(0.0, 3.0, n_site - 1, dtype=torch.float64))
    raw = {
        "c": scale * pulse,
        "c~1": scale * pulse,
        "v_edge": v.expand(n_batch, -1).clone(),
        "f": torch.zeros(n_batch, dtype=torch.float64),
        "t": torch.full((n_batch,), 0.01, dtype=torch.float64),
        "t~1": torch.zeros(n_batch, dtype=torch.float64),
    }
    return {k: t.to(device) for k, t in raw.items()}


_SUB = {"c": 1, "c~1": 1, "v_edge": 1, "f": 0, "t": 0, "t~1": 0}


def _sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()


def _measure(fn, device: str, repeat: int) -> tuple[float, float | None]:
    """Median wall time (s) of ``fn()`` and its peak device memory above the start (GB)."""
    fn()  # warm-up
    _sync(device)
    times = []
    peak = None
    for _ in range(repeat):
        base = 0
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
        t0 = time.perf_counter()
        fn()
        _sync(device)
        times.append(time.perf_counter() - t0)
        if device == "cuda":
            peak = max(peak or 0.0, (torch.cuda.max_memory_allocated() - base) / 1e9)
    times.sort()
    return times[len(times) // 2], peak


def _eager_system(n_site: int, layout: str, n_batch: int, device: str):
    from neml2 import load_string
    from neml2.types import Scalar

    inp = load_string(model_text(n_site, layout))
    system = inp.get_equation_system("eq_sys")
    system.to(device=device)
    solver = inp.get_solver("schur")
    raw = _inputs(n_site, n_batch, device)
    typed = {k: Scalar(v, _SUB[k]).with_sub_batch_ndim(_SUB[k]) for k, v in raw.items()}
    u = {k: typed[k] for k in system.unknown_names}
    g = {k: typed[k] for k in system.given_names}
    u_sv, g_sv = system.to_sparse(u, g, sub_batch_ndim=_SUB)
    system.initialize(u=u_sv, g=g_sv, dyn_shape=(n_batch,))
    return system, solver


def run_point(
    n_site: int,
    n_batch: int,
    layout: str,
    route: str,
    device: str,
    repeat: int,
    workdir: Path,
) -> dict:
    """Measure one ``(N, B, layout, route)`` point."""
    rec: dict = {"sites": n_site, "batch": n_batch, "layout": layout, "route": route}
    # Newton runs detached (the IFT carries the derivatives), so measure detached too:
    # otherwise autograd keeps every intermediate of the eager solve alive.
    with torch.no_grad():
        return _run_point(rec, n_site, n_batch, layout, route, device, repeat, workdir)


def _run_point(rec, n_site, n_batch, layout, route, device, repeat, workdir) -> dict:
    try:
        if route == "py-eager":
            system, solver = _eager_system(n_site, layout, n_batch, device)
            holder: dict = {}

            def build():
                holder["A"], holder["b"] = system.A(), system.b()

            rec["build_s"], rec["build_gb"] = _measure(build, device, repeat)
            build()
            rec["solve_s"], rec["solve_gb"] = _measure(
                lambda: solver.solve(holder["A"], holder["b"]), device, repeat
            )
        else:
            art = _compile(n_site, layout, device, workdir)
            raw = _inputs(n_site, n_batch, device)
            if route == "py-aoti":
                rec.update(_measure_graphs(art, raw, n_site, layout, n_batch, device, repeat))
            else:
                from neml2.aoti import Model

                m = Model(str(art), device, "float64")
                rec["total_s"], rec["total_gb"] = _measure(lambda: m.forward(raw), device, repeat)
        rec["status"] = "ok"
    except torch.OutOfMemoryError:
        rec["status"] = "out of memory"
    except subprocess.CalledProcessError:
        rec["status"] = "compile failed"
    except RuntimeError as err:
        msg = str(err)
        if "out of memory" in msg.lower():
            rec["status"] = "out of memory"
        elif "API call failed" in msg:
            # A compiled graph's failed allocation reaches Python only as a generic
            # AOTI "API call failed"; the shim logs the cause (e.g. CUDA out of
            # memory) to stderr. Record the point and go on.
            rec["status"] = "failed (AOTI runtime error, see log)"
        else:
            raise
    finally:
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
    return rec


def _compile(n_site: int, layout: str, device: str, workdir: Path) -> Path:
    """``neml2-compile`` the system once per ``(N, layout, device)``; returns the artifact dir."""
    out = workdir / f"{layout}_{n_site}_{device}"
    if not (out / "model" / "metadata.json").exists():
        hit = workdir / f"{layout}_{n_site}.i"
        hit.write_text(model_text(n_site, layout))
        subprocess.run(
            [
                "neml2-compile",
                str(hit),
                "--model",
                "model",
                "--device",
                device,
                "--output-dir",
                str(out),
                "-q",
            ],
            check=True,
        )
    return out / "model"


def _measure_graphs(art: Path, raw, n_site, layout, n_batch, device, repeat) -> dict:
    """Time the compiled Jacobian (build) and solve graphs separately."""
    meta = json.loads((art / "metadata.json").read_text())
    seg = meta["segments"][0]
    pkg = art / device / "float64"
    jac = torch._inductor.aoti_load_package(str(pkg / Path(seg["jacobian_package"]).name))
    solve = torch._inductor.aoti_load_package(str(pkg / Path(seg["solve_package"]).name))
    site = (n_batch, n_site, 1) if layout == "banded" else (n_batch, n_site)
    u = [raw["c"].reshape(site).contiguous(), raw["f"].reshape(n_batch, 1)]
    g = [
        torch.cat(
            [raw["v_edge"], raw["c~1"], raw["t"][:, None], raw["t~1"][:, None]], dim=-1
        ).contiguous()
    ]
    names = [v for grp in seg["given_group_infos"] for v in grp["var_names"]]
    if names != ["v_edge", "c~1", "t", "t~1"]:
        raise RuntimeError(f"unexpected given packing {names}")
    out: dict = {}
    jac_out: dict = {}

    def build():
        jac_out["v"] = [t.contiguous() for t in jac(*u, *g)]

    out["build_s"], out["build_gb"] = _measure(build, device, repeat)
    build()
    out["solve_s"], out["solve_gb"] = _measure(lambda: solve(*jac_out["v"]), device, repeat)
    return out


_CSV_FIELDS = (
    "route",
    "layout",
    "sites",
    "batch",
    "status",
    "build_s",
    "build_gb",
    "solve_s",
    "solve_gb",
    "total_s",
    "total_gb",
)


def write_results(results: list[dict], path: Path) -> None:
    """Write results as JSON, or as CSV when ``path`` ends in ``.csv``."""
    if path.suffix != ".csv":
        path.write_text(json.dumps(results, indent=1))
        return
    import csv

    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=_CSV_FIELDS)
        w.writeheader()
        for r in results:
            w.writerow({k: r.get(k, "") if r.get(k) is not None else "" for k in _CSV_FIELDS})


def read_results(path: Path) -> list[dict]:
    """Inverse of :func:`write_results`."""
    if path.suffix != ".csv":
        return json.loads(path.read_text())
    import csv

    out = []
    with path.open() as f:
        for row in csv.DictReader(f):
            rec: dict = {"route": row["route"], "layout": row["layout"], "status": row["status"]}
            rec["sites"], rec["batch"] = int(row["sites"]), int(row["batch"])
            for k in _CSV_FIELDS[5:]:
                if row[k] != "":
                    rec[k] = float(row[k])
            out.append(rec)
    return out


def plot(results: list[dict], figure: Path) -> None:
    """Time and memory against the number of sites: colour = layout, line style = batch."""
    import matplotlib.pyplot as plt

    routes = [r for r in ROUTES if any(x["route"] == r for x in results)]
    batches = sorted({r["batch"] for r in results})
    colors = {"dense": "tab:gray", "banded": "tab:blue"}
    styles = ["-", "--", ":", "-."]
    ylabel = {
        "py-eager": "build + solve, one Newton iteration (s)",
        "py-aoti": "build + solve, one Newton iteration (s)",
        "cpp-aoti": "one step, Newton included (s)",
    }
    fig, axes = plt.subplots(2, len(routes), figsize=(4.6 * len(routes), 7.4), squeeze=False)
    for col, route in enumerate(routes):
        for layout in LAYOUTS:
            for k, n_batch in enumerate(batches):
                pts = sorted(
                    (
                        r
                        for r in results
                        if r["route"] == route
                        and r["layout"] == layout
                        and r["batch"] == n_batch
                        and r["status"] == "ok"
                    ),
                    key=lambda r: r["sites"],
                )
                if not pts:
                    continue
                n = [r["sites"] for r in pts]
                t = [r.get("total_s", r.get("build_s", 0) + r.get("solve_s", 0)) for r in pts]
                gb = [
                    r.get("total_gb") or max(r.get("build_gb") or 0, r.get("solve_gb") or 0)
                    for r in pts
                ]
                kw = dict(color=colors[layout], linestyle=styles[k % len(styles)], marker="o")
                label = f"{'block_tridiagonal' if layout == 'banded' else 'dense'}, B = {n_batch}"
                axes[0][col].loglog(n, t, label=label, **kw)
                if any(gb):
                    axes[1][col].loglog(n, gb, label=label, **kw)
        axes[0][col].set_title(route)
        axes[0][col].set_ylabel(ylabel[route])
        axes[1][col].set_ylabel("peak device memory (GB)")
        axes[1][col].set_xlabel("sites N")
        axes[0][col].legend(fontsize=7)
    if any(r["status"] != "ok" for r in results):
        fig.text(
            0.5,
            0.005,
            "Where a dense line stops, the next size ran out of device memory.",
            ha="center",
            fontsize=8,
        )
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(figure, dpi=150)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="banded_sweep", description="Dense against block_tridiagonal: build and solve."
    )
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--sites", type=int, nargs="+", default=[60, 120, 240])
    parser.add_argument("--batch", type=int, nargs="+", default=[100])
    parser.add_argument("--layouts", nargs="+", default=list(LAYOUTS), choices=LAYOUTS)
    parser.add_argument("--routes", nargs="+", default=["py-eager"], choices=ROUTES)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--memory-fraction", type=float, default=None)
    parser.add_argument("--workdir", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--plot", type=Path, nargs="*", default=None, help="plot existing results files"
    )
    parser.add_argument("--figure", type=Path, default=Path("banded_sweep.png"))
    args = parser.parse_args(argv)

    if args.plot:
        plot([r for path in args.plot for r in read_results(path)], args.figure)
        return 0
    if args.device == "cuda":
        if not torch.cuda.is_available():
            return 77
        if args.memory_fraction is not None:
            torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    workdir = args.workdir or Path(tempfile.mkdtemp(prefix="banded_sweep_"))
    workdir.mkdir(parents=True, exist_ok=True)
    results = []
    for route in args.routes:
        for n_site in args.sites:
            for n_batch in args.batch:
                for layout in args.layouts:
                    rec = run_point(
                        n_site, n_batch, layout, route, args.device, args.repeat, workdir
                    )
                    results.append(rec)
                    print(json.dumps(rec), flush=True)
                    if args.output is not None:
                        write_results(results, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
