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

"""Existing finite-volume and KWN inputs rerun with a ``block_tridiagonal`` site group.

Each scenario's input file is run as checked in (dense site group, ``DenseLU``) and
again with the site group declared ``block_tridiagonal``, solved by
``BlockTridiagonal`` and checked by ``check_structure``. The two runs must agree
over the whole history. No gold is read or written: the dense run of the same
input is the reference.

The KWN inputs compute the volume fraction, a sum over the size bins, inside the
bin residuals. For the banded run it becomes a border unknown with its own
residual (``vf - sum_i w_i n_i = 0``) in a dense second group, solved with
``SchurComplement``; the bin residuals are otherwise unchanged. Without that
change ``check_structure`` must refuse the input, as it must refuse the grinding
(fragmentation) model, whose bins couple to every larger bin.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import torch

from neml2 import load_string

_TESTS = Path(__file__).resolve().parents[1]

_SOLVER_BLOCKS = """  [bt]
    type = BlockTridiagonal
  []
"""


def _run(text: str) -> list[dict[str, torch.Tensor]]:
    """Run ``[Drivers]/driver`` and return the per-step outputs as raw tensors."""
    driver = load_string(text).get_driver("driver")
    driver.run()
    return [
        {k: v.data.detach() for k, v in step.items()}  # data-ok test harness
        for step in driver.result_out
    ]


def _single_group_banded(text: str, unknown: str, check: bool = True) -> str:
    """Declare the (only) site group block_tridiagonal and solve it with BlockTridiagonal."""
    line = f"    unknowns = '{unknown}'\n"
    assert text.count(line) == 1, "expected one unknowns line"
    extra = "    structure = 'block_tridiagonal'\n"
    if check:
        extra += "    check_structure = true\n"
    text = text.replace(line, line + extra)
    assert text.count("    linear_solver = 'lu'\n") == 1
    text = text.replace("    linear_solver = 'lu'\n", "    linear_solver = 'bt'\n")
    return text.replace("[Solvers]\n", "[Solvers]\n" + _SOLVER_BLOCKS, 1)


def _kwn_banded(text: str) -> str:
    """KWN input with the volume fraction as a border unknown (dense group)."""
    text = text.replace(
        "    unknowns = 'number_density'\n",
        "    unknowns = 'number_density ; vf'\n"
        "    residuals = 'number_density_residual ; vf_residual'\n"
        "    structure = 'block_tridiagonal dense'\n"
        "    check_structure = true\n",
    )
    text = text.replace("    linear_solver = 'lu'\n", "    linear_solver = 'schur'\n")
    text = text.replace(
        "[Solvers]\n",
        "[Solvers]\n"
        + _SOLVER_BLOCKS
        + "  [schur]\n    type = SchurComplement\n    primary_solver = 'bt'\n"
        "    schur_solver = 'lu'\n  []\n",
        1,
    )
    # vf from the bins becomes vf_calc; vf itself is solved for
    text = text.replace(
        "[Models]\n",
        "[Models]\n"
        "  [vf_from_bins]\n"
        "    type = PrecipitateVolumeFraction\n"
        "    radius = 'true_centers'\n"
        "    cell_width = 'dx'\n"
        "    number_density = 'number_density'\n"
        "    volume_fraction = 'vf_calc'\n"
        "  []\n"
        "  [vf_residual]\n"
        "    type = ScalarLinearCombination\n"
        "    from = 'vf vf_calc'\n"
        "    to = 'vf_residual'\n"
        "    weights = '1 -1'\n"
        "  []\n",
        1,
    )
    models = re.search(r"\[implicit_rate\]\n    type = ComposedModel\n    models = '([^']*)'", text)
    assert models is not None
    inner = models.group(1).replace("volume_fraction", "vf_from_bins vf_residual")
    text = text.replace(models.group(1), inner, 1)
    text = text.replace(
        "    unknowns_Scalar = 'number_density'\n", "    unknowns_Scalar = 'number_density vf'\n"
    )
    # the outer model reads vf from the solve instead of recomputing it
    text = text.replace(
        "models = 'model_scaled unscale volume_fraction x_Cu'",
        "models = 'model_scaled unscale x_Cu'",
    )
    text = text.replace(
        "    ic_Scalar_names = 'number_density'\n    ic_Scalar_values = 'ic'\n",
        "    ic_Scalar_names = 'number_density vf'\n    ic_Scalar_values = 'ic vf0'\n",
    )
    return text.replace(
        "[Tensors]\n",
        "[Tensors]\n  [vf0]\n    type = Python\n"
        "    expr = 'Scalar(torch.tensor(0.0, dtype=torch.float64))'\n  []\n",
        1,
    )


def _assert_same_history(dense, banded, names, rtol):
    """At every step, max |banded - dense| <= rtol * max |dense| for each named output.

    Relative to the largest entry of the step, not entry by entry: the outputs are
    distributions whose smallest bins sit many decades below the largest.
    """
    assert len(dense) == len(banded)
    compared = 0
    for step, (d, b) in enumerate(zip(dense, banded, strict=True)):
        for name in names:
            if name not in d:
                continue
            compared += 1
            scale = float(d[name].abs().max())
            err = float((b[name] - d[name]).abs().max())
            assert err <= rtol * scale, (
                f"{name} at step {step}: max difference {err:.3e} > {rtol:.0e} x {scale:.3e}"
            )
    assert compared >= len(dense) - 1


_FV = [
    ("verification/finite_volume/advection/advection.i", "concentration"),
    ("verification/finite_volume/diffusion/diffusion.i", "concentration"),
    ("verification/finite_volume/diffusion_nonuniform/diffusion.i", "concentration"),
    ("verification/finite_volume/advection-outflow/advection-outflow.i", "concentration"),
    (
        "verification/finite_volume/advection-diffusion-reaction/advection-diffusion-reaction.i",
        "concentration",
    ),
]


@pytest.mark.parametrize(("path", "unknown"), _FV, ids=[p.split("/")[-2] for p, _ in _FV])
def test_finite_volume_banded_matches_dense(path, unknown):
    text = (_TESTS / path).read_text()
    dense = _run(text)
    banded = _run(_single_group_banded(text, unknown))
    _assert_same_history(dense, banded, [unknown], rtol=1e-10)


_KWN = [
    "regression/kwn/growth-only-scaled/model.i",
    "regression/kwn/growth-nucleation-scaled/model.i",
]


def _tight_newton(text: str) -> str:
    """Tighter Newton tolerances, for both runs.

    With vf an unknown the Newton norm includes ``vf - sum_i w_i n_i`` (vf ~ 1e-8),
    which the default absolute tolerance (1e-10) resolves only to ~0.2 %. Both runs
    get the same tighter tolerances so the comparison measures the layout, not the
    stopping test.
    """
    line = "    linear_solver = 'lu'\n"
    assert text.count(line) == 1
    return text.replace(line, line + "    abs_tol = 1e-16\n    rel_tol = 1e-10\n    max_its = 30\n")


# (input, rtol): growth only agrees to ~1e-12; with nucleation the remaining
# difference is vf's solve tolerance (~3e-9 relative) amplified by the
# exponential nucleation rate.
_KWN_CASES = [(_KWN[0], 1e-10), (_KWN[1], 1e-6)]


@pytest.mark.parametrize(
    ("path", "rtol"), _KWN_CASES, ids=[p.split("/")[-2] for p, _ in _KWN_CASES]
)
def test_kwn_banded_with_volume_fraction_unknown_matches_dense(path, rtol):
    text = _tight_newton((_TESTS / path).read_text())
    dense = _run(text)
    banded = _run(_kwn_banded(text))
    _assert_same_history(
        dense, banded, ["number_density", "true_number_density", "vf", "x_Cu"], rtol
    )


def test_kwn_without_volume_fraction_unknown_is_refused():
    """The bin residuals read the volume fraction (a sum over bins) directly."""
    text = (_TESTS / _KWN[0]).read_text()
    with pytest.raises(ValueError, match="sum over"):
        _run(_single_group_banded(text, "number_density"))


_FRAGMENTATION = [
    "regression/finite_volume/pbm/grinding/model.i",
    "regression/finite_volume/pbm/conservation/model.i",
]


@pytest.mark.parametrize("path", _FRAGMENTATION, ids=[p.split("/")[-2] for p in _FRAGMENTATION])
def test_fragmentation_is_refused(path):
    """Fragmentation couples every bin to all larger bins: not banded."""
    text = (_TESTS / path).read_text()
    with pytest.raises(ValueError, match="check_structure"):
        _run(_single_group_banded(text, "u"))


def test_316h_example_banded_matches_dense():
    """The 316H worked example and its block_tridiagonal input, first 20 steps of its grid.

    Over the whole 500 hr history the two can halve steps at different points, which
    shows at the time-discretization level; over these steps they agree to round-off.
    """
    import math

    from neml2 import load_model
    from neml2.aoti import ConvergenceError
    from neml2.types import Scalar

    kwn = _TESTS.parent / "doc" / "content" / "modules" / "kwn"
    dense = load_model(kwn / "precipitation_316h.i", "model")
    banded = load_model(kwn / "precipitation_316h_block_tridiagonal.i", "model")
    edges = torch.logspace(-4, 0, 201, dtype=torch.float64)
    ic = Scalar(1e-15 / (edges[1:] - edges[:-1]), sub_batch_ndim=1)
    temps = Scalar(torch.tensor([773.15, 923.15], dtype=torch.float64))
    times = torch.logspace(-1, math.log10(500.0), 100, dtype=torch.float64)[:21]

    def step(model, s, t0, t1, halvings=8):
        inputs = {
            "T": temps,
            "t": Scalar(t1.expand(2).clone()),
            "t~1": Scalar(t0.expand(2).clone()),
            "number_density_C~1": s["number_density_C"],
            "number_density_L~1": s["number_density_L"],
            "vf_C~1": s["vf_C"],
            "vf_L~1": s["vf_L"],
        }
        try:
            return model.call_by_name({k: inputs[k] for k in model.input_spec})
        except ConvergenceError:
            if halvings == 0:
                raise
        tm = 0.5 * (t0 + t1)
        return step(model, step(model, s, t0, tm, halvings - 1), tm, t1, halvings - 1)

    zero = Scalar(torch.zeros(2, dtype=torch.float64))
    sd = sb = {"number_density_C": ic, "number_density_L": ic, "vf_C": zero, "vf_L": zero}
    hd, hb = [], []
    for i in range(1, len(times)):
        sd, sb = step(dense, sd, times[i - 1], times[i]), step(banded, sb, times[i - 1], times[i])
        hd.append({k: v.data.detach() for k, v in sd.items()})  # data-ok test harness
        hb.append({k: v.data.detach() for k, v in sb.items()})  # data-ok test harness
    names = ["number_density_C", "number_density_L", "vf_C", "vf_L", "x_Cr", "x_C", "x_Mo"]
    _assert_same_history(hd, hb, names, rtol=1e-12)
