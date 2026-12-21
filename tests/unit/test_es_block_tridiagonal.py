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

"""The ``block_tridiagonal`` layout: assembly with shared directions against ``dense``.

A finite-volume advection-diffusion residual on one site axis is assembled twice,
once with the site group ``dense`` (one direction per site, an ``N x N`` block) and
once ``block_tridiagonal`` (``2p+1`` shared directions, a banded block). Both must
give the same Jacobian: the banded block expanded to dense, and every other block
through the matrix-vector product.
"""

from __future__ import annotations

import pytest
import torch

from neml2 import load_string
from neml2.es import AssembledVector
from neml2.es.axis_layout import AxisLayout
from neml2.types import Scalar
from neml2.types.banded import banded_to_dense

N_SITE = 9
_WIDE_MODELS = "gradient2 dlbc2 drbc2 diffusion2_div"
N_BATCH = 3


def _system_string(
    structure: str,
    half_bandwidth: str,
    two_groups: bool,
    direct_sum: bool = False,
    wide: bool = False,
) -> str:
    unknowns = "c ; f" if two_groups else "c"
    residuals = "c_residual ; f_residual" if two_groups else "c_residual"
    if two_groups:
        rate_from, rate_weights, extra_models = (
            "flux_div diffusion f",
            "-1 1 0.7",
            "total f_residual",
        )
    elif direct_sum:
        # the site residual reads the sum over all sites directly: breaks the rule on sums
        rate_from, rate_weights, extra_models = "flux_div diffusion c_total", "-1 1 0.5", "total"
    elif wide:
        # diffusion applied twice: a p = 2 stencil
        rate_from, rate_weights, extra_models = "flux_div diffusion2", "-1 -0.1", _WIDE_MODELS
    else:
        rate_from, rate_weights, extra_models = "flux_div diffusion", "-1 1", ""
    fv_models = "advective_flux lbc rbc divergence gradient dlbc drbc diffusion_div"
    hb = f"    half_bandwidth = '{half_bandwidth}'\n" if half_bandwidth else ""
    return f"""
[Settings]
  [example_batch_shape]
    c = '({N_BATCH}; {N_SITE})'
    c~1 = '({N_BATCH}; {N_SITE})'
    v_edge = '({N_BATCH}; {N_SITE - 1})'
  []
[]
[Tensors]
  [edges]
    type = Python
    expr = 'linspace(Scalar(0.0).sub_batch, Scalar(1.0).sub_batch, {N_SITE + 1})'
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
  [D_edge]
    type = Python
    expr = 'Scalar(torch.linspace(0.1, 0.3, {N_SITE - 1}, dtype=torch.float64), sub_batch_ndim=1)'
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
  [gradient]
    type = FiniteVolumeGradient
    u = 'c'
    prefactor = 'D_edge'
    dx = 'dxc'
    grad_u = 'grad_c'
  []
  [dlbc]
    type = FiniteVolumeAppendBoundaryCondition
    input = 'grad_c'
    bc_value = 0.0
    side = 'left'
  []
  [drbc]
    type = FiniteVolumeAppendBoundaryCondition
    input = 'grad_c_with_bc_left'
    bc_value = 0.0
    side = 'right'
  []
  [diffusion_div]
    type = FiniteVolumeGradient
    u = 'grad_c_with_bc_left_with_bc_right'
    dx = 'dx'
    grad_u = 'diffusion'
  []
  [rate]
    type = ScalarLinearCombination
    from = '{rate_from}'
    to = 'c_rate'
    weights = '{rate_weights}'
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
    weights = '1 -1'
  []
  [gradient2]
    type = FiniteVolumeGradient
    u = 'diffusion'
    dx = 'dxc'
    grad_u = 'grad_d'
  []
  [dlbc2]
    type = FiniteVolumeAppendBoundaryCondition
    input = 'grad_d'
    bc_value = 0.0
    side = 'left'
  []
  [drbc2]
    type = FiniteVolumeAppendBoundaryCondition
    input = 'grad_d_with_bc_left'
    bc_value = 0.0
    side = 'right'
  []
  [diffusion2_div]
    type = FiniteVolumeGradient
    u = 'grad_d_with_bc_left_with_bc_right'
    dx = 'dx'
    grad_u = 'diffusion2'
  []
  [residual]
    type = ComposedModel
    models = '{fv_models} rate integrate {extra_models}'
  []
[]
[EquationSystems]
  [eq_sys]
    type = NonlinearSystem
    model = 'residual'
    unknowns = '{unknowns}'
    residuals = '{residuals}'
    structure = '{structure}'
{hb}  []
[]
"""


def _initialized_system(
    structure: str,
    half_bandwidth: str,
    two_groups: bool,
    direct_sum: bool = False,
    wide: bool = False,
):
    system = load_string(
        _system_string(structure, half_bandwidth, two_groups, direct_sum, wide)
    ).get_equation_system("eq_sys")
    gen = torch.Generator().manual_seed(7)
    u = {"c": Scalar(torch.rand(N_BATCH, N_SITE, generator=gen, dtype=torch.float64), 1)}
    sbn = {"c": 1, "c~1": 1, "v_edge": 1, "t": 0, "t~1": 0}
    if two_groups:
        u["f"] = Scalar(torch.rand(N_BATCH, generator=gen, dtype=torch.float64))
        sbn["f"] = 0
    g = {
        "c~1": Scalar(torch.rand(N_BATCH, N_SITE, generator=gen, dtype=torch.float64), 1),
        # edge velocities of both signs, so the upwinding picks both neighbours
        "v_edge": Scalar(
            torch.linspace(-0.4, 0.6, N_SITE - 1, dtype=torch.float64).expand(N_BATCH, -1), 1
        ),
        "t": Scalar(torch.full((N_BATCH,), 0.3, dtype=torch.float64)),
        "t~1": Scalar(torch.zeros(N_BATCH, dtype=torch.float64)),
    }
    u = {k: v.with_sub_batch_ndim(sbn[k]) for k, v in u.items()}
    g = {k: v.with_sub_batch_ndim(sbn[k]) for k, v in g.items()}
    u_sv, g_sv = system.to_sparse(u, g, sub_batch_ndim=sbn)
    system.initialize(u=u_sv, g=g_sv, dyn_shape=(N_BATCH,))
    return system


def _matvec_flat(system, x_flat: torch.Tensor) -> torch.Tensor:
    A = system.A()
    x = AssembledVector.from_flat(A.col_layout, x_flat)
    return A.per_instance_matvec(x).to_flat()


@pytest.mark.parametrize("p", [1, 2])
def test_single_group_banded_equals_dense(p):
    dense = _initialized_system("dense", "", two_groups=False)
    banded = _initialized_system("block_tridiagonal", str(p), two_groups=False)
    Ad = dense.A().tensors[0][0].data
    Ab = banded.A().tensors[0][0]
    assert tuple(Ab.data.shape) == (N_BATCH, N_SITE, 2 * p + 1, 1, 1)
    torch.testing.assert_close(banded_to_dense(Ab).data, Ad, rtol=1e-13, atol=1e-13)
    torch.testing.assert_close(banded.b().to_flat(), dense.b().to_flat())


def test_two_groups_banded_equals_dense():
    dense = _initialized_system("dense dense", "", two_groups=True)
    banded = _initialized_system("block_tridiagonal dense", "1 0", two_groups=True)
    A = banded.A()
    assert tuple(A.tensors[0][0].data.shape) == (N_BATCH, N_SITE, 3, 1, 1)
    torch.testing.assert_close(
        banded_to_dense(A.tensors[0][0]).data, dense.A().tensors[0][0].data, rtol=0, atol=1e-13
    )
    gen = torch.Generator().manual_seed(1)
    x = torch.randn(N_BATCH, N_SITE + 1, generator=gen, dtype=torch.float64)
    torch.testing.assert_close(_matvec_flat(banded, x), _matvec_flat(dense, x), rtol=0, atol=1e-13)
    torch.testing.assert_close(banded.b().to_flat(), dense.b().to_flat())


def test_layout_rejects_two_site_axes():
    layout = AxisLayout(
        [["u"]], {"u": Scalar}, {"u": torch.Size([3, 2])}, structure=["block_tridiagonal"]
    )
    with pytest.raises(ValueError, match="exactly one sub-batch"):
        layout.group_common_sub_batch(0)


def test_layout_half_bandwidth_defaults():
    layout = AxisLayout(
        [["u"], ["v"]],
        {"u": Scalar, "v": Scalar},
        {"u": torch.Size([4])},
        structure=["block_tridiagonal", "dense"],
    )
    assert layout.half_bandwidth == (1, 0)
    assert layout.sub_layout(0).half_bandwidth == (1,)
    assert layout.is_site_group(0) and not layout.is_site_group(1)


def test_system_rejects_mixed_block_and_banded():
    with pytest.raises(ValueError, match="cannot mix"):
        load_string(
            _system_string("block_tridiagonal block", "", two_groups=True)
        ).get_equation_system("eq_sys")


def test_system_rejects_bad_half_bandwidth():
    with pytest.raises(ValueError, match=">= 1"):
        load_string(_system_string("block_tridiagonal", "0", two_groups=False)).get_equation_system(
            "eq_sys"
        )


def test_dense_lu_refuses_banded_group():
    from neml2.solvers import DenseLU

    banded = _initialized_system("block_tridiagonal", "", two_groups=False)
    with pytest.raises(ValueError, match="BlockTridiagonal"):
        DenseLU().solve(banded.A(), banded.b())


def test_restrict_leaves_keeps_read_tangents_and_drops_the_rest():
    """A leaf restricted to the global residual does not reach the site residual."""
    system = _initialized_system("block_tridiagonal dense", "1 0", two_groups=True)
    model = system.model
    seed = system._identity_seed(system.unknown_names)
    full = system._call_model(v=seed)[-1]
    targets = {
        f"{n}:rgroup{k}": frozenset(g)
        for n in system.unknown_names
        for k, g in enumerate(system.residual_groups)
    }
    with model.restrict_leaves(targets):
        pruned = system._call_model(v=seed)[-1]
    # unread leaves are gone ...
    assert "c:rgroup1" not in pruned.get("c_residual", {})
    assert "c:rgroup0" not in pruned.get("f_residual", {})
    # ... and the read ones are unchanged
    for res, leaf in (("c_residual", "c:rgroup0"), ("f_residual", "c:rgroup1")):
        torch.testing.assert_close(pruned[res][leaf].data, full[res][leaf].data)


@pytest.mark.parametrize("two_groups", [False, True])
def test_verify_structure_accepts_a_banded_system(two_groups):
    structure = "block_tridiagonal dense" if two_groups else "block_tridiagonal"
    system = _initialized_system(structure, "", two_groups=two_groups)
    assert system.verify_structure() < 1e-12


def test_verify_structure_rejects_a_direct_sum_over_sites():
    system = _initialized_system("block_tridiagonal", "", two_groups=False, direct_sum=True)
    with pytest.raises(ValueError, match="sum over the sites"):
        system.verify_structure()


def test_verify_structure_is_a_no_op_without_banded_groups():
    system = _initialized_system("dense", "", two_groups=False)
    assert system.verify_structure() == 0.0


def test_compiled_group_metadata_records_the_band():
    from neml2.cli.aoti_export import _enumerate_group_infos

    system = _initialized_system("block_tridiagonal dense", "2 0", two_groups=True)
    infos = _enumerate_group_infos(system)["unknown_group_infos"]
    assert infos[0]["structure"] == "block_tridiagonal"
    assert infos[0]["half_bandwidth"] == 2 and infos[0]["site_storage"] == 1
    assert "half_bandwidth" not in infos[1]


def test_wider_stencil_declared_as_such_matches_dense():
    dense = _initialized_system("dense", "", two_groups=False, wide=True)
    banded = _initialized_system("block_tridiagonal", "2", two_groups=False, wide=True)
    torch.testing.assert_close(
        banded_to_dense(banded.A().tensors[0][0]).data, dense.A().tensors[0][0].data
    )
    assert banded.verify_structure() < 1e-12


def test_verify_structure_rejects_a_stencil_wider_than_declared():
    system = _initialized_system("block_tridiagonal", "1", two_groups=False, wide=True)
    with pytest.raises(ValueError, match="half_bandwidth = 1"):
        system.verify_structure()
