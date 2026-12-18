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

from __future__ import annotations

import pytest
import torch

from neml2.types import (
    R2,
    SR2,
    WR2,
    Scalar,
    acos,
    asin,
    atan,
    cos,
    cumsum,
    sin,
    tan,
    triu,
)
from neml2.types.functions import (
    matmul_3x3,
    matvec_3x3,
    r2_from_sr2,
    r2_from_wr2,
    skew,
    sym,
)
from tests.unit._cuda import cpu_and_cuda_coverage

# ---------------------------------------------------------------------------
# Trigonometric Functions
# ---------------------------------------------------------------------------


def test_sin() -> None:
    s = sin(Scalar(torch.tensor([-2.0, 0.0, 1.0])))
    assert torch.allclose(s.data, torch.sin(torch.tensor([-2.0, 0.0, 1.0])))


def test_cos() -> None:
    s = cos(Scalar(torch.tensor([-2.0, 0.0, 1.0])))
    assert torch.allclose(s.data, torch.cos(torch.tensor([-2.0, 0.0, 1.0])))


def test_tan() -> None:
    s = tan(Scalar(torch.tensor([-2.0, 0.0, 1.0])))
    assert torch.allclose(s.data, torch.tan(torch.tensor([-2.0, 0.0, 1.0])))


def test_asin() -> None:
    s = asin(Scalar(torch.tensor([0.5, 0.0, -0.25])))
    assert torch.allclose(s.data, torch.asin(torch.tensor([0.5, 0.0, -0.25])))


def test_acos() -> None:
    s = acos(Scalar(torch.tensor([0.5, 0.0, -0.25])))
    assert torch.allclose(s.data, torch.acos(torch.tensor([0.5, 0.0, -0.25])))


def test_atan() -> None:
    s = atan(Scalar(torch.tensor([-2.0, 0.0, 1.0])))
    assert torch.allclose(s.data, torch.atan(torch.tensor([-2.0, 0.0, 1.0])))


@cpu_and_cuda_coverage
def test_matmul_3x3_broadcast_values_and_gradients(device: str) -> None:
    generator = torch.Generator(device=device).manual_seed(3)
    opts = {"dtype": torch.float64, "device": device, "generator": generator}
    a = torch.randn(3, 1, 3, 3, **opts).transpose(-2, -1).requires_grad_()
    b = torch.randn(1, 5, 3, 3, **opts).requires_grad_()

    reference = a @ b
    expected = torch.autograd.grad(reference.square().sum(), (a, b))
    implementations = [matmul_3x3, torch.compile(matmul_3x3, backend="eager", fullgraph=True)]
    if device == "cuda":

        class Matmul(torch.nn.Module):
            def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
                return matmul_3x3(a, b)

        # Non-strict export executes the compiler branch in Python under coverage.
        implementations.append(torch.export.export(Matmul(), (a, b), strict=False).module())

    for multiply in implementations:
        result = multiply(a, b)
        gradients = torch.autograd.grad(result.square().sum(), (a, b))
        torch.testing.assert_close(result, reference, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(gradients, expected, rtol=1e-12, atol=1e-12)


@cpu_and_cuda_coverage
def test_matvec_3x3_broadcast_values_and_gradients(device: str) -> None:
    generator = torch.Generator(device=device).manual_seed(4)
    opts = {"dtype": torch.float64, "device": device, "generator": generator}
    m = torch.randn(1, 5, 3, 3, **opts).transpose(-2, -1).requires_grad_()
    v = torch.randn(4, 1, 3, **opts).requires_grad_()

    reference = (m @ v.unsqueeze(-1)).squeeze(-1)
    expected = torch.autograd.grad(reference.square().sum(), (m, v))
    implementations = [matvec_3x3, torch.compile(matvec_3x3, backend="eager", fullgraph=True)]
    if device == "cuda":

        class Matvec(torch.nn.Module):
            def forward(self, m: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
                return matvec_3x3(m, v)

        # Non-strict export executes the compiler branch in Python under coverage.
        implementations.append(torch.export.export(Matvec(), (m, v), strict=False).module())

    for multiply in implementations:
        result = multiply(m, v)
        gradients = torch.autograd.grad(result.square().sum(), (m, v))
        torch.testing.assert_close(result, reference, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(gradients, expected, rtol=1e-12, atol=1e-12)


@cpu_and_cuda_coverage
@pytest.mark.parametrize(
    ("pack", "wrapper", "base"),
    [(sym, R2, (3, 3)), (skew, R2, (3, 3)), (r2_from_sr2, SR2, (6,)), (r2_from_wr2, WR2, (3,))],
    ids=["sym", "skew", "r2_from_sr2", "r2_from_wr2"],
)
def test_packing_eager_branch_matches_compiled_branch(device, pack, wrapper, base) -> None:
    generator = torch.Generator(device=device).manual_seed(5)
    x = torch.randn(4, 2, *base, dtype=torch.float64, device=device, generator=generator)

    class Pack(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return pack(wrapper(x)).data

    # Non-strict export runs the compiled branch in Python; eager must agree bit for bit.
    eager = Pack()(x)
    compiled = torch.export.export(Pack(), (x,), strict=False).module()(x)
    torch.testing.assert_close(eager, compiled, rtol=0.0, atol=0.0)


# ---------------------------------------------------------------------------
# Intermediate-dim helpers: cumsum, triu
# ---------------------------------------------------------------------------


def test_cumsum_sub_batch() -> None:
    x = Scalar(torch.tensor([1.0, 2.0, 3.0, 4.0]), sub_batch_ndim=1)
    c = cumsum(x.sub_batch, dim=0)
    assert c.sub_batch_ndim == 1
    assert torch.allclose(c.data, torch.tensor([1.0, 3.0, 6.0, 10.0]))


def test_cumsum_selects_axis() -> None:
    # (2, 3) sub-batch grid; cumulative sum down each axis independently.
    m = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    x = Scalar(m, sub_batch_ndim=2)
    assert torch.allclose(cumsum(x.sub_batch, dim=0).data, torch.cumsum(m, dim=0))
    assert torch.allclose(cumsum(x.sub_batch, dim=1).data, torch.cumsum(m, dim=1))


def test_cumsum_broadcast_sub_batch() -> None:
    # Storage [2] broadcast to logical extent 3: the scan runs over the logical axis.
    x = Scalar(
        torch.tensor([2.0]),
        sub_batch_ndim=1,
        sub_batch_state=("broadcast",),
        sub_batch_meta=(3,),
    )
    c = cumsum(x.sub_batch, dim=0)
    assert c.sub_batch_state == ("full",)
    assert torch.allclose(c.data, torch.tensor([2.0, 4.0, 6.0]))


@pytest.mark.parametrize("sub_broadcast", [False, True])
def test_cumsum_k_paired_tangent(sub_broadcast: bool) -> None:
    # Compact identity tangent d u_i / d x_k = delta_ik (K paired with the sub axis).
    # The running total mixes sites: d c_i / d x_k = 1 for k <= i, so K must be
    # enumerated and lose its diagonal pairing.
    x = Scalar(
        torch.ones(1, 1 if sub_broadcast else 3),
        sub_batch_ndim=1,
        sub_batch_state=("broadcast",) if sub_broadcast else ("full",),
        sub_batch_meta=(3,),
        k_ndim=1,
        k_state=("broadcast",),
        k_pairing=(0,),
    )
    c = cumsum(x.sub_batch, dim=0)
    assert c.k_state == ("full",)
    assert c.k_pairing == (None,)
    # data layout is (K, sub): entry [k, i] = 1 iff k <= i.
    assert torch.allclose(c.data, torch.triu(torch.ones(3, 3)))


def test_triu_default_and_diagonal() -> None:
    m = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
    x = Scalar(m, sub_batch_ndim=2)
    assert torch.allclose(triu(x.sub_batch).data, torch.triu(m))
    assert torch.allclose(triu(x.sub_batch, diagonal=1).data, torch.triu(m, diagonal=1))


def test_triu_batched() -> None:
    # A leading batch axis is preserved; triu acts on the trailing (row, col) grid.
    m = torch.arange(2.0 * 3.0 * 3.0).reshape(2, 3, 3)
    x = Scalar(m, sub_batch_ndim=2)
    out = triu(x.sub_batch, diagonal=1)
    assert out.sub_batch_ndim == 2
    assert torch.allclose(out.data, torch.triu(m, diagonal=1))


def test_triu_broadcast_row_and_col() -> None:
    # Storage [[1]] broadcast to a logical (3, 3) grid: the strict upper triangle survives.
    x = Scalar(
        torch.tensor([[1.0]]),
        sub_batch_ndim=2,
        sub_batch_state=("broadcast", "broadcast"),
        sub_batch_meta=(3, 3),
    )
    out = triu(x.sub_batch, diagonal=1)
    assert out.sub_batch_state == ("full", "full")
    assert torch.allclose(out.data, torch.triu(torch.ones(3, 3), diagonal=1))


def test_triu_broadcast_col() -> None:
    # Rows stored in full, columns broadcast: each row is constant before masking.
    x = Scalar(
        torch.tensor([[1.0], [2.0], [3.0]]),
        sub_batch_ndim=2,
        sub_batch_state=("full", "broadcast"),
        sub_batch_meta=(3, 3),
    )
    expected = torch.triu(torch.tensor([1.0, 2.0, 3.0]).unsqueeze(-1).expand(3, 3))
    assert torch.allclose(triu(x.sub_batch).data, expected)


def test_triu_requires_two_sub_batch_axes() -> None:
    x = Scalar(torch.tensor([1.0, 2.0, 3.0]), sub_batch_ndim=1)
    with pytest.raises(ValueError, match="sub_batch_ndim >= 2"):
        triu(x.sub_batch)


def test_triu_rejects_non_sub_batch_view() -> None:
    x = Scalar(torch.tensor([[1.0, 2.0], [3.0, 4.0]]), sub_batch_ndim=2)
    with pytest.raises(TypeError, match="t.sub_batch view"):
        triu(x.dynamic_batch)  # type: ignore[arg-type]
