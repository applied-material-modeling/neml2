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

"""Python-native linear and nonlinear solvers.

- :mod:`._result` -- :class:`RetCode`, :class:`NonlinearResult`.
- :mod:`._exceptions` -- :class:`ConvergenceError` (recoverable solve failure).
- :mod:`.dense_lu` -- :class:`DenseLU`.
- :mod:`.schur_complement` -- :class:`SchurComplement`.
- :mod:`.block_tridiagonal` -- :class:`BlockTridiagonal` (banded site groups).
- :mod:`.gmres` -- :class:`GMRES` (matrix-free iterative).
- :mod:`.bicgstab` -- :class:`BiCGStab` (matrix-free iterative).
- :mod:`.newton` -- :class:`Newton`.
- :mod:`.newton_linesearch` -- :class:`NewtonWithLineSearch`.
- :mod:`._helpers` -- private reduction / scaling helpers.
"""

from ._exceptions import ConvergenceError
from ._lu_cache import LUCache
from ._result import NonlinearResult, RetCode
from .bicgstab import BiCGStab
from .block_tridiagonal import BlockTridiagonal
from .dense_lu import DenseLU
from .gmres import GMRES
from .newton import Newton
from .newton_linesearch import NewtonWithLineSearch
from .preconditioners import (
    BlockJacobiPreconditioner,
    FullPreconditioner,
    JacobiPreconditioner,
    NoPreconditioner,
    Preconditioner,
)
from .schur_complement import SchurComplement

__all__ = [
    "RetCode",
    "NonlinearResult",
    "ConvergenceError",
    "DenseLU",
    "LUCache",
    "SchurComplement",
    "BlockTridiagonal",
    "Preconditioner",
    "NoPreconditioner",
    "JacobiPreconditioner",
    "BlockJacobiPreconditioner",
    "FullPreconditioner",
    "GMRES",
    "BiCGStab",
    "Newton",
    "NewtonWithLineSearch",
]
