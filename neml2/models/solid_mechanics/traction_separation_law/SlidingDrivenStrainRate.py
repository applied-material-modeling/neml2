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

"""Local surrogate for the bulk strain rate that drives cavity nucleation."""

from __future__ import annotations

from ....factory import register_neml2_object
from ....schema import HitSchema, output, parameter, var_inputs
from ....types import Scalar, gt, sign, sqrt, where
from ....types import abs as tensor_abs
from ...chain_rule import ChainRuleAction, ChainRuleDict
from ...model import Model


@register_neml2_object("SlidingDrivenStrainRate")
class SlidingDrivenStrainRate(Model):
    r"""Local stand-in for the bulk strain rate that drives nucleation,

    $$
    \dot{\varepsilon} = \frac{\left| \dot{[\![u]\!]}_t^v \right|}{d},
    $$

    with $d$ a characteristic grain or grain boundary length scale.

    On a 3D interface the sliding has two tangential components; list both
    (``viscous_sliding_rate = 'rate_1 rate_2'``) and the magnitude is their
    Euclidean norm, $\left| \dot{[\![u]\!]}_t^v \right| = \sqrt{\sum_i
    (\dot{[\![u]\!]}_{t,i}^v)^2}$. The norm is exact (no regularization), so it
    stays meaningful for the very slow sliding of long creep tests; its
    gradient at zero sliding is taken as zero, the symmetric subgradient, as
    for the single component.

    The bulk strain rate is the only non-local quantity in the original
    Sham-Needleman model. Assuming nucleation is driven by sliding stress
    concentrations replaces it with this purely local expression, which is
    what makes the simplified model usable as an interface law without a
    coupling back to the surrounding continuum.

    This leaf is optional by construction: the nucleation law consumes
    ``strain_rate`` as an ordinary input, so an input file may instead supply
    the true bulk rate (for example through a `ScalarInputParameter`) and
    leave this model out of the composition entirely.
    """

    hit = HitSchema(
        var_inputs(
            "viscous_sliding_rate",
            Scalar,
            "Rate(s) of the viscous part of the sliding jump: one name for a 2D interface, "
            "or the two tangential components on a 3D interface",
            default=["viscous_sliding_rate"],
            attr="_rate_vars",
        ),
        output("strain_rate", Scalar, "Effective strain rate driving cavity nucleation"),
        parameter(
            "length_scale",
            Scalar,
            "Characteristic grain or grain boundary length scale",
            attr="d",
            allow_promotion=True,
        ),
    )

    d: Scalar
    _rate_vars: list[str]

    def __post_init__(self) -> None:
        # One sliding component on a 2D interface, two tangential components on a 3D one.
        if len(self._rate_vars) not in (1, 2):
            raise ValueError(
                f"{type(self).__name__}: viscous_sliding_rate must list one (2D interface) or "
                f"two (3D interface) tangential components, got {len(self._rate_vars)}: "
                f"{self._rate_vars!r}"
            )

    def forward(  # type: ignore[override]
        self,
        *args: Scalar,
        v: ChainRuleDict | None = None,
    ) -> Scalar | tuple[Scalar, ChainRuleDict]:
        n = len(self._rate_vars)
        rates, promoted_params = args[:n], args[n:]
        d = self._get_param("d", promoted_params, Scalar)

        if n == 1:
            magnitude = tensor_abs(rates[0])
            # d|x|/dx = sign(x); sign(0) = 0 picks the subgradient at the kink,
            # which is the symmetric choice and keeps the pushforward bounded.
            slopes = [sign(rates[0])]
        else:
            squares = rates[0] * rates[0]
            for r in rates[1:]:
                squares = squares + r * r
            moving = gt(squares, 0.0)
            one = Scalar.from_value(1.0, like=squares)
            # sqrt of a safe base, so neither the value nor autograd sees sqrt(0)
            safe = sqrt(where(moving, squares, one))
            magnitude = where(moving, safe, squares)
            zero = Scalar.from_value(0.0, like=squares)
            slopes = [where(moving, r / safe, zero) for r in rates]

        rate = magnitude / d

        if v is None:
            return rate

        actions: dict[str, ChainRuleAction] = {
            name: (lambda V, c=slope / d: c * V)
            for name, slope in zip(self._rate_vars, slopes, strict=True)
        }
        if "d" in self._promoted_params:
            dr_dd = -rate / d
            actions[self._promoted_params["d"].input_name] = lambda V, c=dr_dd: c * V
        return rate, self.apply_chain_rule(v, "strain_rate", actions, output=rate)


__all__ = ["SlidingDrivenStrainRate"]
