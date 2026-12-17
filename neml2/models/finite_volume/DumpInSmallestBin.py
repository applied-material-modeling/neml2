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

"""Python-native mirror of C++ ``finite_volume/DumpInSmallestBin.h``."""

from __future__ import annotations

from ...factory import register_neml2_object
from ...schema import HitSchema, input, output, parameter
from ...types import Scalar
from ...types.functions import cat, fullify
from ..chain_rule import ChainRuleAction, ChainRuleDict
from ..model import Model


@register_neml2_object("DumpInSmallestBin")
class DumpInSmallestBin(Model):
    r"""Dump a point source into the smallest cell as its cell average.

    A source $m \, \delta(x - x_0)$ located in the first cell, of width
    $\Delta x_0$, has cell average $m / \Delta x_0$ there and zero elsewhere,
    so the cell-averaged field gains $m$ per unit time when integrated over
    $x$ ($\sum_i s_i \Delta x_i = m$).

    ``magnitude`` is a global Scalar (no sub-batch); ``cell_centers`` and the
    output ``dumped_source`` carry the per-cell sub-batch axis
    (``sub_batch_ndim=1``, size $N$). ``cell_width`` is either per-cell or,
    on a uniform grid, a single width without a sub-batch axis.
    ``magnitude`` therefore couples densely with the per-cell output.
    """

    hit = HitSchema(
        input("magnitude", Scalar, "Source magnitude."),
        output(
            "dumped_source",
            Scalar,
            "Source dumped into the smallest bin.",
            default="state/dumped_source",
        ),
        parameter("cell_centers", Scalar, "Cell center locations.", allow_promotion=True),
        parameter(
            "cell_width",
            Scalar,
            "Cell widths, per cell or a single width for a uniform grid. Per-cell widths need "
            "a sub-batch axis; without one, the values are read as a batch of uniform widths.",
            allow_promotion=True,
        ),
    )

    # magnitude is a global Scalar (sub_batch=0); the output carries the
    # per-cell sub-batch axis from cell_centers -- so the edge INTRODUCES
    # the ``"cell"`` label on the output.

    cell_centers: Scalar
    cell_width: Scalar

    def forward(self, *inputs, v: ChainRuleDict | None = None):  # type: ignore[override]
        mag = inputs[0]
        promoted_params = inputs[1:]
        centers = self._get_param("cell_centers", promoted_params, Scalar)
        dx = self._get_param("cell_width", promoted_params, Scalar)
        # The sub-batch tag tells a per-cell width from a uniform one, which may
        # carry a dynamic batch (a different grid per batch entry).
        if centers.sub_batch_ndim != 1:
            raise ValueError(
                "DumpInSmallestBin: cell_centers must have one sub-batch (cell) axis, "
                f"got sub_batch_ndim={centers.sub_batch_ndim}."
            )
        N = int(centers.sub_batch_shape[-1])
        per_cell = dx.sub_batch_ndim > 0
        if per_cell and tuple(dx.sub_batch_shape) != (N,):
            raise ValueError(
                f"DumpInSmallestBin: cell_width must be uniform or have {N} cells to match "
                f"cell_centers, got sub-batch shape {tuple(dx.sub_batch_shape)}."
            )
        # Width of the first cell as a global Scalar (sub_batch=0).
        inv_dx0 = 1.0 / (dx.sub_batch[0] if per_cell else dx)

        # Lift mag / dx_0 (sub_batch=0) to a per-cell Scalar of size 1 and
        # append a zero tail occupying cells [1, N). The tail is built from
        # ``s_cell`` so it inherits any dynamic batch (e.g. a per-temperature
        # sweep) carried by ``magnitude``; sourcing it from ``centers`` would
        # make the ``cat`` below fail on a rank mismatch.
        def lift(s: Scalar) -> Scalar:
            s_cell = s.sub_batch.unsqueeze(0)  # Scalar(sub_batch=1, size=1)
            tail = Scalar.zeros_like(s_cell, sub_batch_shape=(N - 1,))
            return cat([s_cell.sub_batch, tail.sub_batch], dim=0)  # (sub_batch=1, size=N)

        src = lift(mag * inv_dx0)

        if v is None:
            return src

        # The forward is linear in ``mag`` and in 1/dx_0, so each action applies
        # the forward structure to the tangent ``V`` (leading-K dynamic axis;
        # ``sub_batch.unsqueeze`` and ``cat`` broadcast over it).
        def mag_action(V: Scalar) -> Scalar:
            return lift(V * inv_dx0)

        actions: dict[str, ChainRuleAction] = {"magnitude": mag_action}

        dx_nlp = self._promoted_params.get("cell_width")
        if dx_nlp is not None:
            # d src_0 / d dx_0 = -mag / dx_0^2; other cells and widths do not
            # contribute. Fullify so the per-cell tangent can be sliced.
            coef = -mag * inv_dx0 * inv_dx0

            def dx_action(V: Scalar) -> Scalar:
                return lift(coef * (fullify(V).sub_batch[0] if per_cell else V))

            actions[dx_nlp.input_name] = dx_action

        # Only the number of cells is read from ``cell_centers``.
        centers_nlp = self._promoted_params.get("cell_centers")
        return src, self.apply_chain_rule(
            v,
            "dumped_source",
            actions,
            output=src,
            structural_zeros=() if centers_nlp is None else (centers_nlp.input_name,),
        )


__all__ = ["DumpInSmallestBin"]
