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

"""Shape checks of ``DumpInSmallestBin``; its values are covered by ``tests/models``."""

from __future__ import annotations

import pytest
import torch

from neml2.models.finite_volume.DumpInSmallestBin import DumpInSmallestBin
from neml2.types import Scalar


def _dump(centers: Scalar, width: Scalar):
    model = DumpInSmallestBin(magnitude="m", cell_centers=centers, cell_width=width)
    return model(Scalar(1.0))


def test_per_cell_width_must_match_cell_centers():
    centers = Scalar(torch.ones(4), sub_batch_ndim=1)
    with pytest.raises(ValueError, match="cell_width must be uniform or have 4 cells"):
        _dump(centers, Scalar(torch.ones(2), sub_batch_ndim=1))


def test_cell_centers_must_have_a_cell_axis():
    with pytest.raises(ValueError, match="cell_centers must have one sub-batch"):
        _dump(Scalar(torch.ones(4)), Scalar(1.0))
