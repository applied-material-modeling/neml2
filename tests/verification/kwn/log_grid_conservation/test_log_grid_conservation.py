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

"""Particle conservation of the KWN size distribution on a logarithmic grid.

The number density is a density per unit radius, so N = sum n dR and
f = sum 4/3 pi R^3 n dR. Backward Euler with the conservative finite-volume
advection preserves N exactly for any step size; nucleation adds exactly J dt
per step. The volume fraction carries the first-order upwind error and must
converge to the analytical value as the grid is refined.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch

from neml2 import load_input

_INPUT = Path(__file__).parent / "log_grid_conservation.i"


def _run(**overrides):
    """Run the driver with HIT variable overrides; return R, dR, t, n(t), f(t)."""
    factory = load_input(_INPUT, additional_args=[f"{k}:={v}" for k, v in overrides.items()])
    driver = factory.get_driver("driver")
    driver.run()
    result = driver.result()
    steps = sorted(
        int(k.split(".")[1]) for k in result if k.startswith("output.") and k.endswith(".n")
    )
    n = torch.stack([result[f"output.{s}.n"].detach().reshape(-1) for s in steps])
    f = torch.stack([result[f"output.{s}.f"].detach().reshape(()) for s in steps[1:]])
    nb = n.shape[-1]
    edges = torch.logspace(-3.0, 0.0, nb + 1, dtype=torch.float64)
    R = 0.5 * (edges[:-1] + edges[1:])
    dR = edges[1:] - edges[:-1]
    t = torch.linspace(0.0, float(overrides.get("T", 2.0)), len(steps), dtype=torch.float64)
    return R, dR, t, n, f


def _check_volume_fraction(R, dR, n, f):
    f_ref = (4.0 / 3.0 * math.pi * R**3 * n[1:] * dR).sum(-1)
    torch.testing.assert_close(f, f_ref, rtol=1e-12, atol=0.0)


def _lognormal_count(R):
    c = torch.exp(-0.5 * ((torch.log(R) - math.log(0.02)) / 0.15) ** 2)
    return c / c.sum()


def test_pure_growth():
    """v = 0.2: N stays 1 and f converges to the translated lognormal."""
    errors = []
    for nb in (60, 120, 240):
        R, dR, _, n, f = _run(nb=nb, T=1.0, nt=201, J=0.0, a=0.2, ic_amplitude=1.0)
        N = (n * dR).sum(-1)
        torch.testing.assert_close(N, torch.ones_like(N), rtol=1e-12, atol=0.0)
        _check_volume_fraction(R, dR, n, f)
        f_exact = (4.0 / 3.0 * math.pi * (R + 0.2) ** 3 * _lognormal_count(R)).sum()
        errors.append(abs(float(f[-1] / f_exact) - 1.0))
    # First-order upwind: the error roughly halves per refinement.
    assert errors[-1] < 0.15, errors
    for coarse, fine in zip(errors, errors[1:], strict=False):
        assert 1.6 < coarse / fine < 2.6, errors


def test_nucleation_only():
    """v = 0, J = 3: N = J t at every step."""
    R, dR, t, n, f = _run()
    N = (n * dR).sum(-1)
    torch.testing.assert_close(N, 3.0 * t, rtol=1e-12, atol=1e-12)
    _check_volume_fraction(R, dR, n, f)


def test_nucleation_and_growth():
    """v = 0.01 / R, J = 3: N = J t and f converges to the analytical value.

    A particle nucleated at R_0 at time s has R^2 = R_0^2 + 0.02 (t - s), so
    f(T) = J 4/3 pi [(R_0^2 + 0.02 T)^(5/2) - R_0^5] / (0.02 * 5/2).
    """
    errors = []
    for nb in (60, 120, 240):
        R, dR, t, n, f = _run(nb=nb, T=1.0, nt=201, b=0.01)
        N = (n * dR).sum(-1)
        torch.testing.assert_close(N, 3.0 * t, rtol=1e-12, atol=1e-12)
        _check_volume_fraction(R, dR, n, f)
        R0 = float(R[0])
        f_exact = 3.0 * 4.0 / 3.0 * math.pi * ((R0**2 + 0.02) ** 2.5 - R0**5) / 0.05
        errors.append(abs(float(f[-1]) / f_exact - 1.0))
    assert errors[-1] < 0.05, errors
    for coarse, fine in zip(errors, errors[1:], strict=False):
        assert 1.6 < coarse / fine < 2.6, errors
