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

"""Shape check of ``PrecipitateVolumeFraction``; its values are covered by ``tests/models``."""

from __future__ import annotations

import pytest
import torch

from neml2.models.kwn.PrecipitateVolumeFraction import PrecipitateVolumeFraction
from neml2.types import Scalar


@pytest.mark.parametrize("promoted", [False, True])
def test_radius_must_have_a_bin_axis(promoted):
    n = Scalar(torch.tensor([10.0, 20.0, 30.0]), sub_batch_ndim=1)
    R = Scalar(torch.tensor([1.0, 2.0, 3.0]))
    model = PrecipitateVolumeFraction(
        number_density="n", radius="R" if promoted else R, cell_width=Scalar(1.0)
    )
    with pytest.raises(ValueError, match="radius must have a sub-batch"):
        model(n, R) if promoted else model(n)
