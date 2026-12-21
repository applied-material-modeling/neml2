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


"""The C++ runtime's per-group structure handling (shared by every route)."""

from __future__ import annotations

import pytest
import torch

from neml2.aoti._aoti import newton_solve_eager


def _solve(structure: str, u0: list[torch.Tensor], sub: list[int]):
    """r(u) = u - 1 per group, with an exact step du = -(u - 1)."""

    def residual_fn(u):
        return [-(x - 1.0) for x in u]

    def step_fn(u):
        b = [-(x - 1.0) for x in u]
        return list(b), b

    layout = [(structure, sub), ("dense", [])]
    return newton_solve_eager(
        residual_fn=residual_fn,
        step_fn=step_fn,
        unknown_layout=layout,
        residual_layout=layout,
        u0=u0,
        atol=1e-12,
        rtol=1e-12,
        miters=3,
        ls_type="none",
        ls_max_iters=0,
        ls_cutback=0.5,
        ls_c=1e-4,
    )


@pytest.mark.parametrize("structure", ["block", "block_tridiagonal"])
def test_site_structures_keep_the_site_axis(structure):
    """A (B, N, 1) site group next to a (B, 1) dense group reduces per batch entry."""
    u0 = [torch.zeros(2, 5, 1, dtype=torch.float64), torch.zeros(2, 1, dtype=torch.float64)]
    u, converged, iterations, _ = _solve(structure, u0, [5])
    assert bool(converged)
    torch.testing.assert_close(u[0], torch.ones_like(u0[0]))
    assert iterations == 1


def test_unknown_structure_is_rejected():
    u0 = [torch.zeros(2, 5, 1, dtype=torch.float64), torch.zeros(2, 1, dtype=torch.float64)]
    with pytest.raises(RuntimeError, match="unknown group structure 'sparse'"):
        _solve("sparse", u0, [5])
