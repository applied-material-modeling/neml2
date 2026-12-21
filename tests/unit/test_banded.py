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

"""Banded primitives in :mod:`neml2.types.banded`: seed, read-back, product, solve."""

from __future__ import annotations

import pytest
import torch

from neml2.types import Scalar, Tensor, Vec
from neml2.types.banded import (
    band_width,
    banded_from_shared_tangent,
    banded_matmul,
    banded_shared_seed,
    banded_solve,
    banded_to_dense,
)

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _random_banded(batch, n, p, m, *, dtype=torch.float64, device="cpu", dominant=True):
    """Random banded block, diagonally dominant so the unpivoted solves are stable."""
    g = torch.Generator(device="cpu").manual_seed(n * 100 + p * 10 + m)
    D = torch.randn(*batch, n, 2 * p + 1, m, m, generator=g, dtype=torch.float64)
    i = torch.arange(n)
    for o in range(-p, p + 1):
        outside = (i + o < 0) | (i + o >= n)
        D[..., outside, p + o, :, :] = 0.0
    if dominant:
        D[..., :, p, :, :] += (2 * p + 1) * m * 3.0 * torch.eye(m, dtype=torch.float64)
    return Tensor(D.to(dtype=dtype, device=device), len(batch), 2)


def _dense_of_stencil(x, p, weights):
    """A banded nonlinear-free map r_i = sum_o w_o * x_{i+o} (linear stencil), dense."""
    n = x.shape[-1]
    J = torch.zeros(n, n, dtype=x.dtype)
    for i in range(n):
        for o in range(-p, p + 1):
            if 0 <= i + o < n:
                J[i, i + o] = weights[o + p] * (1.0 + 0.1 * i)
    return J


@pytest.mark.parametrize("p", [1, 2, 3])
@pytest.mark.parametrize("n", [1, 2, 5, 11])
def test_seed_read_back_scalar(p, n):
    """Pushing the shared seed through a linear p-stencil and reading back gives the dense J."""
    weights = torch.linspace(0.5, 2.0, 2 * p + 1, dtype=torch.float64)
    x = Scalar(torch.rand(4, n, dtype=torch.float64), sub_batch_ndim=1)
    seed = banded_shared_seed(x, p)
    q = band_width(p)
    assert seed.data.shape == (q, 4, n)
    J = _dense_of_stencil(x.data[0], p, weights)
    # tangent of r = J x along each direction: (K, 4, n)
    tan = torch.einsum("ij,kbj->kbi", J, seed.data)
    trailing = Tensor(tan.movedim(0, -1).unsqueeze(-2), 1, 1)  # (4, n, 1, K)
    D = banded_from_shared_tangent(trailing, p, 1)
    assert D.data.shape == (4, n, q, 1, 1)
    dense = banded_to_dense(D).data
    torch.testing.assert_close(dense, J.expand(4, n, n))


@pytest.mark.parametrize("p", [1, 2])
@pytest.mark.parametrize("m", [1, 2, 3])
def test_seed_read_back_vector_sites(p, m):
    """Read-back with m components per site (Vec, m = 3) or a sliced Scalar coupling."""
    n = 7
    x = Vec(torch.rand(2, n, 3, dtype=torch.float64), sub_batch_ndim=1)
    seed = banded_shared_seed(x, p)
    q = band_width(p)
    assert seed.data.shape == (q * 3, 2, n, 3)
    g = torch.Generator().manual_seed(3)
    Jfull = torch.zeros(n * m, n * 3, dtype=torch.float64)
    for i in range(n):
        for o in range(-p, p + 1):
            if 0 <= i + o < n:
                Jfull[i * m : (i + 1) * m, (i + o) * 3 : (i + o + 1) * 3] = torch.randn(
                    m, 3, generator=g, dtype=torch.float64
                )
    s = seed.data.reshape(q * 3, 2, n * 3)
    tan = torch.einsum("ij,kbj->kbi", Jfull, s).reshape(q * 3, 2, n, m)
    trailing = Tensor(tan.movedim(0, -1), 1, 1)  # (2, n, m, K)
    D = banded_from_shared_tangent(trailing, p, 3)
    assert D.data.shape == (2, n, q, m, 3)
    torch.testing.assert_close(banded_to_dense(D).data, Jfull.expand(2, n * m, n * 3))


def test_read_back_rejects_wrong_k():
    trailing = Tensor(torch.zeros(2, 5, 1, 4, dtype=torch.float64), 1, 1)
    with pytest.raises(ValueError, match="K=4"):
        banded_from_shared_tangent(trailing, 1, 1)


def test_seed_requires_one_site_axis():
    x = Scalar(torch.rand(2, dtype=torch.float64))
    with pytest.raises(ValueError, match="exactly one sub-batch axis"):
        banded_shared_seed(x, 1)


@pytest.mark.parametrize("p", [1, 2, 3])
@pytest.mark.parametrize("m", [1, 2, 3])
def test_matmul_against_dense(p, m):
    D = _random_banded((3,), 9, p, m)
    x = torch.randn(3, 9, m, dtype=torch.float64)
    y = banded_matmul(D, Tensor(x, 1, 1))
    ref = banded_to_dense(D).data @ x.reshape(3, 9 * m, 1)
    torch.testing.assert_close(y.data.reshape(3, 9 * m), ref.squeeze(-1))
    X = torch.randn(3, 9, m, 4, dtype=torch.float64)
    Y = banded_matmul(D, Tensor(X, 1, 1))
    torch.testing.assert_close(
        Y.data.reshape(3, 9 * m, 4), banded_to_dense(D).data @ X.reshape(3, 9 * m, 4)
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("method", ["pcr", "thomas"])
@pytest.mark.parametrize("p", [1, 2, 3])
@pytest.mark.parametrize("m", [1, 2, 3])
@pytest.mark.parametrize("n", [1, 2, 7, 16])
def test_solve_against_dense(device, dtype, method, p, m, n):
    """Banded solve agrees with torch.linalg.solve, including N not a multiple of p."""
    D = _random_banded((2, 3), n, p, m, dtype=dtype, device=device)
    b = torch.randn(2, 3, n, m, dtype=dtype, device=device)
    x = banded_solve(D, Tensor(b, 2, 1), method)
    assert x.batch_ndim == 2 and x.sub_batch_ndim == 1
    ref = torch.linalg.solve(banded_to_dense(D).data, b.reshape(2, 3, n * m))
    tol = 1e-10 if dtype == torch.float64 else 1e-4
    torch.testing.assert_close(x.data.reshape(2, 3, n * m), ref, atol=tol, rtol=tol)
    # matrix right-hand side
    B = torch.randn(2, 3, n, m, 2, dtype=dtype, device=device)
    X = banded_solve(D, Tensor(B, 2, 1), method)
    refX = torch.linalg.solve(banded_to_dense(D).data, B.reshape(2, 3, n * m, 2))
    torch.testing.assert_close(X.data.reshape(2, 3, n * m, 2), refX, atol=tol, rtol=tol)


def test_solve_broadcasts_batch():
    """An unbatched matrix against a batched right-hand side."""
    D = _random_banded((), 6, 1, 2)
    b = torch.randn(5, 6, 2, dtype=torch.float64)
    x = banded_solve(D, Tensor(b, 1, 1))
    ref = torch.linalg.solve(banded_to_dense(D).data, b.reshape(5, 12, 1)).squeeze(-1)
    torch.testing.assert_close(x.data.reshape(5, 12), ref)


def test_solve_rejects_bad_method():
    D = _random_banded((), 4, 1, 1)
    with pytest.raises(ValueError, match="method"):
        banded_solve(D, Tensor(torch.zeros(4, 1, dtype=torch.float64), 0, 1), "lu")  # type: ignore[arg-type]
