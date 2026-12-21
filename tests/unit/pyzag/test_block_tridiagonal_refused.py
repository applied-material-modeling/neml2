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


"""The pyzag adapter refuses a ``block_tridiagonal`` system instead of misreading it."""

from __future__ import annotations

import pytest

from neml2 import load_string
from neml2.pyzag import NEML2PyzagModel

_INPUT = """
[Settings]
  [example_batch_shape]
    c = '(2; 4)'
    c~1 = '(2; 4)'
  []
[]
[Models]
  [rate]
    type = ScalarLinearCombination
    from = 'c'
    to = 'c_rate'
    weights = '-1'
  []
  [integrate]
    type = ScalarBackwardEulerTimeIntegration
    variable = 'c'
  []
  [residual]
    type = ComposedModel
    models = 'rate integrate'
  []
[]
[EquationSystems]
  [eq_sys]
    type = NonlinearSystem
    model = 'residual'
    unknowns = 'c'
    structure = '{structure}'
  []
[]
"""


def test_block_tridiagonal_system_is_refused():
    system = load_string(_INPUT.format(structure="block_tridiagonal")).get_equation_system("eq_sys")
    with pytest.raises(NotImplementedError, match="block_tridiagonal"):
        NEML2PyzagModel(system)


def test_dense_system_is_accepted():
    system = load_string(_INPUT.format(structure="dense")).get_equation_system("eq_sys")
    assert NEML2PyzagModel(system).sys is system
