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
"""Assemble a Vec from three Scalar components (the inverse of ``VecComponents``)."""

from __future__ import annotations

from ...factory import register_neml2_object
from ...schema import HitSchema, output, var_inputs
from ...types import Scalar, Vec, vec_from_scalars
from ..chain_rule import ChainRuleDict
from ..model import Model


@register_neml2_object("VecFromComponents")
class VecFromComponents(Model):
    """Assemble a Vec from its three Scalar components.

    The inverse of :class:`~.VecComponents.VecComponents`: ``from = 'a b c'``
    names the components 0, 1 and 2 of the output ``Vec``. It lets a model
    that works component by component (for example a traction law evaluated
    in the local normal / tangential frame of an interface) hand back the
    single ``Vec`` a host code expects.

    Linear leaf: the pushforward of an incoming Scalar tangent $V$ on
    component $i$ is $V e_i$.
    """

    hit = HitSchema(
        var_inputs(
            "from", Scalar, "The three Scalar components, in order 0, 1, 2", attr="_from_vars"
        ),
        output("to", Vec, "The assembled Vec", attr="_to"),
    )

    _from_vars: list[str]
    _to: str

    def __post_init__(self) -> None:
        if len(self._from_vars) != 3:
            raise ValueError(
                f"VecFromComponents requires exactly 3 components; got {len(self._from_vars)}."
            )

    def forward(  # type: ignore[override]
        self,
        s0: Scalar,
        s1: Scalar,
        s2: Scalar,
        v: ChainRuleDict | None = None,
    ):
        out = vec_from_scalars(s0, s1, s2)
        if v is None:
            return out

        zero = Scalar.from_value(0.0, like=s0)

        def make_action(i: int):
            def action(V: Scalar) -> Vec:
                parts = [zero * V, zero * V, zero * V]
                parts[i] = V
                return vec_from_scalars(*parts)

            return action

        actions = {name: make_action(i) for i, name in enumerate(self._from_vars)}
        return out, self.apply_chain_rule(v, self._to, actions, output=out)


__all__ = ["VecFromComponents"]
