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

"""Unit tests for the ``VecFromComponents`` model's construction-time validation.

The assembled values and the chain rule are covered by
``tests/models/common/VecFromComponents.i``; this pins the error for a ``from``
list that does not name exactly three components.
"""

from __future__ import annotations

import pytest

from neml2 import load_string


def _load(names: str):
    f = load_string(f"[Models]\n[m]\ntype=VecFromComponents\nfrom='{names}'\nto='v'\n[]\n[]")
    return f.get_model("m")


@pytest.mark.parametrize("names", ["a b", "a b c d"])
def test_wrong_component_count_raises(names: str):
    n = len(names.split())
    with pytest.raises(ValueError, match=f"exactly 3 components; got {n}"):
        _load(names)


def test_three_components_loads():
    assert _load("a b c") is not None
