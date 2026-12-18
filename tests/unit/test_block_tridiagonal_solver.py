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

"""The :class:`~neml2.solvers.BlockTridiagonal` linear solver."""

from __future__ import annotations

import pytest
import torch

from neml2 import load_string
from neml2.es import AssembledMatrix, AssembledVector
from neml2.es.axis_layout import AxisLayout, SubBatchStructure
from neml2.solvers import BlockTridiagonal, ConvergenceError, DenseLU, SchurComplement
from neml2.types import Scalar, Tensor
from neml2.types.banded import banded_to_dense

N = 8
B = 2


def _layout(structure: SubBatchStructure, n_site: int = N) -> AxisLayout:
    return AxisLayout([["c"]], {"c": Scalar}, {"c": torch.Size([n_site])}, structure=[structure])


def _banded(p: int, seed: int = 0, n_site: int = N) -> Tensor:
    g = torch.Generator().manual_seed(seed)
    D = torch.randn(B, n_site, 2 * p + 1, 1, 1, generator=g, dtype=torch.float64)
    i = torch.arange(n_site)
    for o in range(-p, p + 1):
        D[:, (i + o < 0) | (i + o >= n_site), p + o] = 0.0
    D[:, :, p] += 4.0 * (2 * p + 1)
    return Tensor(D, 1, 2)


@pytest.mark.parametrize("method", ["pcr", "thomas"])
@pytest.mark.parametrize("p", [1, 2])
def test_vector_and_matrix_rhs(method, p):
    lay = _layout("block_tridiagonal")
    A00 = _banded(p)
    A = AssembledMatrix(lay, lay, [[A00]])
    b = AssembledVector(lay, [Tensor(torch.randn(B, N, 1, dtype=torch.float64), 1, 1)])
    x = BlockTridiagonal(method=method).solve(A, b)
    ref = torch.linalg.solve(banded_to_dense(A00).data, b.tensors[0].data.reshape(B, N))
    torch.testing.assert_close(x.tensors[0].data.reshape(B, N), ref)
    # matrix RHS: site rows against a dense column group of width 3
    dlay = AxisLayout([["y"]], {"y": Scalar}, {"y": torch.Size([3])}, structure=["dense"])
    rhs = Tensor(torch.randn(B, N, 1, 3, dtype=torch.float64), 1, 1)
    X = BlockTridiagonal(method=method).solve(A, AssembledMatrix(lay, dlay, [[rhs]]))
    refX = torch.linalg.solve(banded_to_dense(A00).data, rhs.data.reshape(B, N, 3))
    torch.testing.assert_close(X.tensors[0][0].data.reshape(B, N, 3), refX)


def test_rejects_non_banded_group():
    lay = _layout("block")
    A = AssembledMatrix(lay, lay, [[Tensor(torch.eye(1).expand(B, N, 1, 1).clone(), 1, 1)]])
    b = AssembledVector(lay, [Tensor(torch.ones(B, N, 1), 1, 1)])
    with pytest.raises(ValueError, match="needs a block_tridiagonal group"):
        BlockTridiagonal().solve(A, b)


def test_rejects_bad_method():
    with pytest.raises(ValueError, match="'pcr' or 'thomas'"):
        BlockTridiagonal(method="lu")


@pytest.mark.parametrize("method", ["pcr", "thomas"])
def test_singular_block_raises_convergence_error(method):
    lay = _layout("block_tridiagonal")
    A00 = Tensor(torch.zeros(B, N, 3, 1, 1, dtype=torch.float64), 1, 2)
    A = AssembledMatrix(lay, lay, [[A00]])
    b = AssembledVector(lay, [Tensor(torch.ones(B, N, 1, dtype=torch.float64), 1, 1)])
    with pytest.raises((ConvergenceError, torch.linalg.LinAlgError)):
        BlockTridiagonal(method=method).solve(A, b)


def test_non_finite_result_raises_convergence_error():
    lay = _layout("block_tridiagonal")
    A00 = _banded(1)
    A = AssembledMatrix(lay, lay, [[A00]])
    rhs = torch.ones(B, N, 1, dtype=torch.float64)
    rhs[0, 3, 0] = float("nan")
    with pytest.raises(ConvergenceError, match="non-finite"):
        BlockTridiagonal().solve(A, AssembledVector(lay, [Tensor(rhs, 1, 1)]))


def _system(structure: str, solvers: str, linear_solver: str):
    return f"""
[Settings]
  [example_batch_shape]
    c = '({B}; {N})'
    c~1 = '({B}; {N})'
    v_edge = '({B}; {N - 1})'
  []
[]
[Tensors]
  [edges]
    type = Python
    expr = 'linspace(Scalar(0.0).sub_batch, Scalar(1.0).sub_batch, {N + 1})'
  []
  [dx]
    type = Python
    expr = 'Scalar(edges.data[..., 1:] - edges.data[..., :-1], sub_batch_ndim=1)'
  []
[]
[Models]
  [advective_flux]
    type = FiniteVolumeUpwindedAdvectiveFlux
    u = 'c'
    v_edge = 'v_edge'
  []
  [lbc]
    type = FiniteVolumeAppendBoundaryCondition
    input = 'flux'
    bc_value = 0.0
    side = 'left'
  []
  [rbc]
    type = FiniteVolumeAppendBoundaryCondition
    input = 'flux_with_bc_left'
    bc_value = 0.0
    side = 'right'
  []
  [divergence]
    type = FiniteVolumeGradient
    u = 'flux_with_bc_left_with_bc_right'
    dx = 'dx'
    grad_u = 'flux_div'
  []
  [rate]
    type = ScalarLinearCombination
    from = 'flux_div f'
    to = 'c_rate'
    weights = '-1 1'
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
    weights = '1 -0.1'
  []
  [residual]
    type = ComposedModel
    models = 'advective_flux lbc rbc divergence rate integrate total f_residual'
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
{solvers}
  [newton]
    type = Newton
    linear_solver = '{linear_solver}'
    abs_tol = 1e-12
    rel_tol = 1e-12
    max_its = 4
  []
[]
"""


_SCHUR_DENSE = """
  [lu]
    type = DenseLU
  []
  [schur]
    type = SchurComplement
    primary_solver = 'lu'
    schur_solver = 'lu'
  []
"""

_SCHUR_BANDED = """
  [lu]
    type = DenseLU
  []
  [bt]
    type = BlockTridiagonal
    method = '{method}'
  []
  [schur]
    type = SchurComplement
    primary_solver = 'bt'
    schur_solver = 'lu'
  []
"""


@pytest.mark.parametrize("method", ["pcr", "thomas"])
def test_newton_schur_banded_matches_dense(method):
    """The implicit update with the banded primary block reaches the dense solution."""
    dense = load_string(_system("dense dense", _SCHUR_DENSE, "schur")).get_model("model")
    banded = load_string(
        _system("block_tridiagonal dense", _SCHUR_BANDED.format(method=method), "schur")
    ).get_model("model")
    gen = torch.Generator().manual_seed(4)
    inputs = {
        "c~1": Scalar(torch.rand(B, N, generator=gen, dtype=torch.float64), 1).with_sub_batch_ndim(
            1
        ),
        "v_edge": Scalar(
            torch.linspace(-0.5, 0.5, N - 1, dtype=torch.float64).expand(B, -1).clone(), 1
        ).with_sub_batch_ndim(1),
        "t": Scalar(torch.full((B,), 0.2, dtype=torch.float64)),
        "t~1": Scalar(torch.zeros(B, dtype=torch.float64)),
    }
    # initial guesses of the unknowns
    inputs["c"] = inputs["c~1"]
    inputs["f"] = Scalar(torch.zeros(B, dtype=torch.float64))
    out_d = dense.call_by_name({k: inputs[k] for k in dense.input_spec})
    out_b = banded.call_by_name({k: inputs[k] for k in banded.input_spec})
    for name in out_d:
        torch.testing.assert_close(out_b[name].data, out_d[name].data, rtol=1e-12, atol=1e-14)


def test_schur_with_dense_primary_on_banded_group_is_refused():
    lay = _layout("block_tridiagonal")
    A = AssembledMatrix(lay, lay, [[_banded(1)]])
    b = AssembledVector(lay, [Tensor(torch.ones(B, N, 1, dtype=torch.float64), 1, 1)])
    with pytest.raises(ValueError, match="BlockTridiagonal"):
        DenseLU().solve(A, b)
    assert isinstance(SchurComplement(primary_solver=BlockTridiagonal()), SchurComplement)


def test_py_jit_matches_eager():
    """``neml2.compile`` (py-jit) on the banded implicit update agrees with eager."""
    from neml2 import compile as neml2_compile

    text = _system("block_tridiagonal dense", _SCHUR_BANDED.format(method="pcr"), "schur")
    eager = load_string(text).get_model("model")
    jitted = load_string(text).get_model("model")
    neml2_compile(jitted)
    gen = torch.Generator().manual_seed(5)
    c_old = torch.rand(B, N, generator=gen, dtype=torch.float64)
    inputs = {
        "c": Scalar(c_old.clone(), 1).with_sub_batch_ndim(1),
        "c~1": Scalar(c_old, 1).with_sub_batch_ndim(1),
        "v_edge": Scalar(
            torch.linspace(-0.5, 0.5, N - 1, dtype=torch.float64).expand(B, -1).clone(), 1
        ).with_sub_batch_ndim(1),
        "f": Scalar(torch.zeros(B, dtype=torch.float64)),
        "t": Scalar(torch.full((B,), 0.2, dtype=torch.float64)),
        "t~1": Scalar(torch.zeros(B, dtype=torch.float64)),
    }
    out_e = eager.call_by_name({k: inputs[k] for k in eager.input_spec})
    out_j = jitted.call_by_name({k: inputs[k] for k in jitted.input_spec})
    for name in out_e:
        torch.testing.assert_close(out_j[name].data, out_e[name].data, rtol=1e-12, atol=1e-14)


def _route_inputs(seed: int = 5):
    gen = torch.Generator().manual_seed(seed)
    c_old = torch.rand(B, N, generator=gen, dtype=torch.float64)
    return {
        "c": Scalar(c_old.clone(), 1).with_sub_batch_ndim(1),
        "c~1": Scalar(c_old, 1).with_sub_batch_ndim(1),
        "v_edge": Scalar(
            torch.linspace(-0.5, 0.5, N - 1, dtype=torch.float64).expand(B, -1).clone(), 1
        ).with_sub_batch_ndim(1),
        "f": Scalar(torch.zeros(B, dtype=torch.float64)),
        "t": Scalar(torch.full((B,), 0.2, dtype=torch.float64)),
        "t~1": Scalar(torch.zeros(B, dtype=torch.float64)),
    }


def _route_tangents(seed: int = 6):
    gen = torch.Generator().manual_seed(seed)
    return {
        "c~1": Scalar(torch.rand(B, N, generator=gen, dtype=torch.float64), 1).with_sub_batch_ndim(
            1
        ),
        "t": Scalar(torch.rand(B, generator=gen, dtype=torch.float64)),
    }


def test_jvp_banded_matches_dense_and_jit():
    """py-eager jvp through the banded solve equals the dense one; py-jit equals eager."""
    from neml2 import compile as neml2_compile

    banded_text = _system("block_tridiagonal dense", _SCHUR_BANDED.format(method="pcr"), "schur")
    dense = load_string(_system("dense dense", _SCHUR_DENSE, "schur")).get_model("model")
    banded = load_string(banded_text).get_model("model")
    jitted = load_string(banded_text).get_model("model")
    neml2_compile(jitted)
    inputs, tangents = _route_inputs(), _route_tangents()
    _, jd = dense.jvp(inputs, tangents)
    _, jb = banded.jvp(inputs, tangents)
    _, jj = jitted.jvp(inputs, tangents)
    for name in jd:
        torch.testing.assert_close(jb[name].data, jd[name].data, rtol=1e-12, atol=1e-14)
        torch.testing.assert_close(jj[name].data, jb[name].data, rtol=1e-12, atol=1e-14)
