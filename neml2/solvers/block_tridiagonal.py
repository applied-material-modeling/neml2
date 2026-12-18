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

"""Block tridiagonal linear solver for ``block_tridiagonal`` (banded) groups."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast, overload

import torch

from neml2.es import AssembledMatrix, AssembledVector
from neml2.es.axis_layout import is_banded_pair
from neml2.factory import register_neml2_object
from neml2.schema import HitSchema, option
from neml2.types.banded import BandedSolveMethod, banded_solve

from ._exceptions import ConvergenceError

if TYPE_CHECKING:
    import nmhit

    from neml2.factory import _NativeInputFile
    from neml2.types import Tensor


@register_neml2_object("BlockTridiagonal")
class BlockTridiagonal:
    r"""Direct solver for a ``block_tridiagonal`` group.

    The group's Jacobian is banded over its site axis, with half bandwidth
    $p$ (see :mod:`neml2.types.banded`). Grouping $p$ consecutive sites into
    one block makes it block tridiagonal, which is solved by

    * ``method = 'pcr'`` (default): block parallel cyclic reduction,
      $\lceil \log_2 n \rceil$ steps, each over all blocks at once;
    * ``method = 'thomas'``: block Thomas, a sequential sweep over the blocks.

    Both cost $O(N)$ block solves per batch entry instead of one dense LU of
    size $N m$. Neither pivots across blocks, so the diagonal blocks must stay
    invertible during the elimination (true for diagonally dominant
    Jacobians). A non-finite result raises
    :class:`~neml2.solvers.ConvergenceError`, which Newton's callers treat as
    a recoverable failure.

    Use it on a single-group system, or as the ``primary_solver`` of a
    :class:`~neml2.solvers.SchurComplement` whose primary group is the
    ``block_tridiagonal`` one.
    """

    SECTION = "Solvers"

    hit = HitSchema(
        option(
            "method",
            str,
            "Block tridiagonal algorithm: 'pcr' (parallel cyclic reduction) or 'thomas'.",
            default="pcr",
        ),
    )

    @classmethod
    def from_hit(cls, node: nmhit.Node, factory: _NativeInputFile) -> BlockTridiagonal:
        del factory
        return cls(method=node.param_optional_str("method", "pcr"))

    def __init__(self, *, method: str = "pcr") -> None:
        method = method.lower()
        if method not in ("pcr", "thomas"):
            raise ValueError(f"BlockTridiagonal: method must be 'pcr' or 'thomas', got {method!r}")
        self._method: BandedSolveMethod = cast(BandedSolveMethod, method)

    @property
    def method(self) -> BandedSolveMethod:
        return self._method

    @overload
    def solve(self, A: AssembledMatrix, b: AssembledVector) -> AssembledVector: ...
    @overload
    def solve(self, A: AssembledMatrix, b: AssembledMatrix) -> AssembledMatrix: ...
    def solve(self, A, b):
        if A.row_layout.ngroup != 1 or A.col_layout.ngroup != 1:
            raise ValueError(
                "BlockTridiagonal solves one block_tridiagonal group; use it as the "
                "primary_solver of SchurComplement for a system with more groups"
            )
        if not is_banded_pair(A.row_layout.structure[0], A.col_layout.structure[0]):
            raise ValueError(
                "BlockTridiagonal needs a block_tridiagonal group, got row structure "
                f"{A.row_layout.structure[0]!r} and column structure "
                f"{A.col_layout.structure[0]!r}"
            )
        A00 = A.tensors[0][0]
        if isinstance(b, AssembledVector):
            if b.layout.ngroup != 1:
                raise ValueError("BlockTridiagonal only supports a single-group vector RHS")
            return AssembledVector(A.col_layout, [self._solve_block(A00, b.tensors[0])])
        if b.row_layout.ngroup != 1 or b.col_layout.ngroup != 1:
            raise ValueError("BlockTridiagonal only supports a single-group matrix RHS")
        return AssembledMatrix(
            A.col_layout, b.col_layout, [[self._solve_block(A00, b.tensors[0][0])]]
        )

    def _solve_block(self, A00: Tensor, rhs: Tensor) -> Tensor:
        x = banded_solve(A00, rhs, self._method)
        # The non-finite check is a data-dependent branch; it runs eagerly only. A
        # compiled step's non-finite update is caught by the Newton residual test.
        if not torch.compiler.is_compiling() and not bool(torch.isfinite(x.data).all()):
            raise ConvergenceError(
                "BlockTridiagonal: the block_tridiagonal solve produced non-finite values "
                f"(method={self._method!r}, no pivoting across blocks); a diagonal block "
                "became singular during the elimination"
            )
        return x


__all__ = ["BlockTridiagonal"]
