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


"""Compiled block_tridiagonal systems in float32 and on CUDA, against eager float64."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

_SCN = Path(__file__).parent / "implicit_block_tridiagonal" / "model.i"

# The model's Newton tolerances (1e-12) are below float32 round-off; a float32
# artifact is exported with tolerances it can reach.
_F32_TOL = ("Solvers/newton/abs_tol:=1e-6", "Solvers/newton/rel_tol:=1e-5")
_CASES = [pytest.param("cpu", "float32", 1e-5, id="cpu-float32")]
if torch.cuda.is_available():
    _CASES += [
        pytest.param("cuda", "float64", 1e-10, id="cuda-float64"),
        pytest.param("cuda", "float32", 1e-5, id="cuda-float32"),
    ]


def _inputs(dtype: torch.dtype, device: str) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(3)
    c_old = torch.rand(4, 6, generator=gen, dtype=torch.float64)
    raw = {
        "c": c_old.clone(),
        "c~1": c_old,
        "v_edge": torch.linspace(-0.4, 0.6, 5, dtype=torch.float64).expand(4, 5).clone(),
        "f": torch.zeros(4, dtype=torch.float64),
        "t": torch.full((4,), 0.2, dtype=torch.float64),
        "t~1": torch.zeros(4, dtype=torch.float64),
    }
    return {k: v.to(dtype=dtype, device=device) for k, v in raw.items()}


@pytest.mark.parametrize(("device", "dtype", "rtol"), _CASES)
def test_compiled_matches_eager_float64(tmp_path, device, dtype, rtol):
    from neml2.aoti import Model as AOTIModel
    from neml2.cli.aoti_export import export_model_for_aoti
    from neml2.eager import _EagerModel

    tol = _F32_TOL if dtype == "float32" else ()
    export_model_for_aoti(
        _SCN, "model", tmp_path / "art", device=device, dtype=dtype, additional_args=tol
    )
    compiled = AOTIModel(str(tmp_path / "art"), device, dtype)
    ref = _EagerModel(str(_SCN), "model").forward(_inputs(torch.float64, "cpu"))
    out = compiled.forward(_inputs(getattr(torch, dtype), device))
    for name, value in ref.items():
        torch.testing.assert_close(out[name].double().cpu(), value, rtol=rtol, atol=rtol)
