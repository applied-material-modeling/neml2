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

"""Variable-group layout for the equation-system blocks.

:class:`AxisLayout` ties a tuple of variable groups to their tensor
types and per-variable sub-batch shapes. :class:`~AssembledVector` and
:class:`~AssembledMatrix` carry one of these to know how to disassemble
their flat per-group tensors back into named variables.

Per-group ``SubBatchStructure`` (v2-parity, mirrors v2's ``IStructure``)
-------------------------------------------------------------------

Each variable group declares ``structure: SubBatchStructure`` -- ``"block"``,
``"block_tridiagonal"`` or ``"dense"``:

* ``"block"`` -- the group's sub_batch axes are PRESERVED as
  intermediate dims on the per-group assembled tensor. Storage shape
  is ``(*dyn, *sub_batch, group_storage_size)`` for a vector or
  ``(*dyn, *intmd_row, *intmd_col, row_storage, col_storage)`` for a
  matrix block. Used when sub_batch axes carry per-site independence
  the solver should preserve (per-grain in polycrystal, per-cell in
  finite-volume, per-bin in KWN). The implicit block matmul reduces
  via ``inner / sum_sub_batch`` along the intmd axes for an inner
  group whose ``structure == "block"``.
* ``"block_tridiagonal"`` -- a ``"block"`` group on ONE ordered site axis
  whose residuals couple each site to its neighbours within a half bandwidth
  ``p`` (:attr:`AxisLayout.half_bandwidth`). Vectors and blocks against other
  groups are stored exactly as for ``"block"``; the block of the group with
  itself (or with another ``"block_tridiagonal"`` group) is banded,
  ``(*dyn, N, 2p+1, row_storage, col_storage)`` (see
  :mod:`neml2.types.banded`).
* ``"dense"`` -- the group's sub_batch axes are FOLDED into the base
  storage. Shape is ``(*dyn, group_storage_size_with_sub_folded)``
  for a vector. Used for groups whose sub_batch axes don't represent
  per-site independence (typically global unknowns / forces).

The user specifies ``structure`` in the HIT ``[EquationSystems]`` block
(``structure = 'block dense'`` -- space-separated, one token per group, in
group order). Defaults to all ``"dense"`` when omitted.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from math import prod
from typing import Literal, TypeAlias

import torch

from neml2.types import TensorWrapper

from ._helpers import _storage_size

#: Per-group structural flag for sub_batch axes. Mirrors v2's
#: ``AxisLayout::IStructure``, plus ``"block_tridiagonal"`` (banded over one site axis).
SubBatchStructure: TypeAlias = Literal["block", "dense", "block_tridiagonal"]

#: Every accepted :data:`SubBatchStructure` value.
SUB_BATCH_STRUCTURES: tuple[SubBatchStructure, ...] = ("block", "dense", "block_tridiagonal")


def is_site_structure(structure: str) -> bool:
    """True for structures that keep the sub-batch (site) axes as intermediate dims."""
    return structure in ("block", "block_tridiagonal")


def is_banded_pair(row_structure: str, col_structure: str) -> bool:
    """True when the (row group, col group) block is stored banded."""
    return row_structure == "block_tridiagonal" and col_structure == "block_tridiagonal"


@dataclass(frozen=True)
class AxisLayout:
    """Ordered variable groups, their tensor types, per-variable
    sub-batch shapes, and per-group :data:`SubBatchStructure`.
    """

    groups: tuple[tuple[str, ...], ...]
    specs: dict[str, type[TensorWrapper]]
    sub_batch_shapes: dict[str, torch.Size]
    structure: tuple[SubBatchStructure, ...]
    #: Optional per-group explicit common sub-batch prefix (one entry per group;
    #: ``None`` = infer from members). Used by generated layouts that must retain a
    #: matched prefix rather than re-infer a longer one from a lone member.
    group_common: tuple[torch.Size | None, ...]
    #: Per-group half bandwidth ``p`` of a ``"block_tridiagonal"`` group (0 for
    #: the other structures).
    half_bandwidth: tuple[int, ...]

    def __init__(
        self,
        groups: list[list[str]] | tuple[tuple[str, ...], ...],
        specs: dict[str, type[TensorWrapper]],
        sub_batch_shapes: dict[str, torch.Size] | None = None,
        structure: tuple[SubBatchStructure, ...] | list[SubBatchStructure] | None = None,
        group_common: list[torch.Size | None] | tuple[torch.Size | None, ...] | None = None,
        half_bandwidth: list[int] | tuple[int, ...] | None = None,
    ) -> None:
        normalized = tuple(tuple(group) for group in groups)
        missing = [name for group in normalized for name in group if name not in specs]
        if missing:
            raise KeyError(f"AxisLayout variables missing from specs: {missing}")
        sub = {
            name: torch.Size(sub_batch_shapes.get(name, ()))
            if sub_batch_shapes is not None
            else torch.Size(())
            for group in normalized
            for name in group
        }
        if structure is None:
            structure_tuple: tuple[SubBatchStructure, ...] = ("dense",) * len(normalized)
        else:
            structure_tuple = tuple(structure)
            if len(structure_tuple) != len(normalized):
                raise ValueError(
                    f"AxisLayout: structure has {len(structure_tuple)} entries, expected "
                    f"{len(normalized)} (one per group)."
                )
            for k in structure_tuple:
                if k not in SUB_BATCH_STRUCTURES:
                    raise ValueError(
                        "AxisLayout: structure entries must be 'block', 'block_tridiagonal' "
                        f"or 'dense', got {k!r}."
                    )
        if group_common is None:
            common_tuple: tuple[torch.Size | None, ...] = (None,) * len(normalized)
        else:
            common_tuple = tuple(None if c is None else torch.Size(c) for c in group_common)
            if len(common_tuple) != len(normalized):
                raise ValueError(
                    f"AxisLayout: group_common has {len(common_tuple)} entries, expected "
                    f"{len(normalized)} (one per group)."
                )
        if half_bandwidth is None:
            hb_tuple = tuple(1 if k == "block_tridiagonal" else 0 for k in structure_tuple)
        else:
            hb_tuple = tuple(int(h) for h in half_bandwidth)
            if len(hb_tuple) != len(normalized):
                raise ValueError(
                    f"AxisLayout: half_bandwidth has {len(hb_tuple)} entries, expected "
                    f"{len(normalized)} (one per group)."
                )
            hb_tuple = tuple(
                (h if h > 0 else 1) if k == "block_tridiagonal" else 0
                for h, k in zip(hb_tuple, structure_tuple, strict=True)
            )
        object.__setattr__(self, "groups", normalized)
        object.__setattr__(self, "specs", dict(specs))
        object.__setattr__(self, "sub_batch_shapes", sub)
        object.__setattr__(self, "structure", structure_tuple)
        object.__setattr__(self, "group_common", common_tuple)
        object.__setattr__(self, "half_bandwidth", hb_tuple)

    def with_sub_batch_shapes(
        self,
        sub_batch_shapes: dict[str, torch.Size],
    ) -> AxisLayout:
        """Return a new layout with updated sub-batch shapes (frozen replacement)."""
        return AxisLayout(
            self.groups,
            self.specs,
            sub_batch_shapes,
            self.structure,
            self.group_common,
            self.half_bandwidth,
        )

    def restricted(self, names: Collection[str]) -> AxisLayout:
        """Layout over *names* only, in this layout's order; emptied groups drop out."""
        keep = set(names)
        kept = [
            (tuple(n for n in group if n in keep), k)
            for k, group in enumerate(self.groups)
            if any(n in keep for n in group)
        ]
        return AxisLayout(
            [list(group) for group, _ in kept],
            {n: self.specs[n] for group, _ in kept for n in group},
            {n: self.sub_batch_shapes[n] for group, _ in kept for n in group},
            [self.structure[k] for _, k in kept],
            [self.group_common[k] for _, k in kept],
            [self.half_bandwidth[k] for _, k in kept],
        )

    def sub_layout(self, index: int) -> AxisLayout:
        """Single-group sub-layout containing only ``self.groups[index]``."""
        group = self.groups[index]
        specs = {name: self.specs[name] for name in group}
        sub_batch = {name: self.sub_batch_shapes[name] for name in group}
        return AxisLayout(
            [list(group)],
            specs,
            sub_batch,
            (self.structure[index],),
            (self.group_common[index],),
            (self.half_bandwidth[index],),
        )

    @property
    def ngroup(self) -> int:
        return len(self.groups)

    @property
    def nvar(self) -> int:
        return sum(len(group) for group in self.groups)

    def vars(self) -> tuple[str, ...]:
        return tuple(name for group in self.groups for name in group)

    def group_size(self, index: int) -> int:
        return sum(self.var_size(name) for name in self.groups[index])

    def storage_size(self) -> int:
        return sum(self.group_size(i) for i in range(self.ngroup))

    def var_size(self, name: str) -> int:
        return _storage_size(self.specs[name])

    def sub_batch_shape(self, name: str) -> torch.Size:
        """Per-variable sub-batch shape (empty when the var is sub-batch-trivial)."""
        return self.sub_batch_shapes.get(name, torch.Size(()))

    def group_common_sub_batch(self, index: int) -> torch.Size:
        """The sub-batch axes PRESERVED as intermediate for BLOCK group ``index``.

        BLOCK-group variables must share a common LEADING sub-batch prefix. That
        shared prefix is preserved as the block's intermediate axis; any EXTRA
        trailing sub-batch axes a variable carries are folded into that variable's
        per-site base on assembly. The common prefix is :attr:`group_common` when set
        explicitly, else the shortest variable sub-batch shape in the group; every
        other variable must begin with it (else the block can't share one
        intermediate axis). Returns the empty shape for a DENSE group.
        """
        group = self.groups[index]
        if not group or not is_site_structure(self.structure[index]):
            return torch.Size(())
        shapes = [self.sub_batch_shapes.get(n, torch.Size(())) for n in group]
        override = self.group_common[index]
        if override is not None:
            nc = len(override)
            for name, sh in zip(group, shapes, strict=True):
                if tuple(sh[:nc]) != tuple(override):
                    raise ValueError(
                        f"AxisLayout: BLOCK group {index} variables must begin with the "
                        f"explicit common prefix {tuple(override)}; {name!r}={tuple(sh)} does not."
                    )
            return torch.Size(override)
        common = min(shapes, key=len)
        nc = len(common)
        for name, sh in zip(group, shapes, strict=True):
            if tuple(sh[:nc]) != tuple(common):
                raise ValueError(
                    f"AxisLayout: BLOCK group {index} variables must share a common "
                    f"leading sub_batch prefix; {name!r}={tuple(sh)} does not begin "
                    f"with {tuple(common)}."
                )
        if self.structure[index] == "block_tridiagonal" and (
            nc != 1 or any(len(sh) != 1 for sh in shapes)
        ):
            raise ValueError(
                f"AxisLayout: block_tridiagonal group {index} needs exactly one sub-batch "
                f"(site) axis on every variable, got shapes {[tuple(s) for s in shapes]}."
            )
        if nc == 0 and any(len(sh) > 0 for sh in shapes):
            # Trivial () mixed with sub-batched vars -> no shared intermediate to block over.
            raise ValueError(
                f"AxisLayout: BLOCK group {index} mixes a sub-batch-trivial variable with "
                f"sub-batched ones (shapes {[tuple(s) for s in shapes]}); a block group needs "
                f"a shared non-empty leading sub_batch prefix. Declare the trivial variable "
                f"in a DENSE group."
            )
        return torch.Size(common)

    def var_extra_sub_batch(self, index: int, name: str) -> torch.Size:
        """A BLOCK-group variable's trailing sub-batch axes beyond the group's
        common prefix (the axes that get folded into base). Empty for the
        common-only variables and for DENSE groups."""
        if not is_site_structure(self.structure[index]):
            return torch.Size(())
        nc = len(self.group_common_sub_batch(index))
        return torch.Size(self.sub_batch_shape(name)[nc:])

    def group_sub_batch_shape(self, index: int) -> torch.Size:
        """Intermediate sub-batch shape of the assembled tensor for group ``index``.

        For a BLOCK group this is the common leading prefix preserved as the
        block's intermediate axis (:meth:`group_common_sub_batch`); any extra
        trailing per-variable axes are folded into base. For a DENSE group the
        per-variable shapes may differ — all folded into base — and this returns
        the FIRST variable's shape for shape inference only.
        """
        group = self.groups[index]
        if not group:
            return torch.Size(())
        if is_site_structure(self.structure[index]):
            return self.group_common_sub_batch(index)
        return self.sub_batch_shapes.get(group[0], torch.Size(()))

    def block_size(self) -> int:
        """Per-(dynamic-batch, sub-batch-site) storage size."""
        return self.storage_size()

    def group_intmd_ndim(self, index: int) -> int:
        """Number of intermediate (sub-batch) axes the assembled tensor carries for
        group ``index`` -- ``len(group_sub_batch_shape)`` for a BLOCK group, 0 for
        a DENSE group (sub-batch folded into base). Counts axes, not DOFs (see
        :meth:`group_flat_size`).
        """
        if not is_site_structure(self.structure[index]):
            return 0
        return len(self.group_sub_batch_shape(index))

    def group_flat_size(self, index: int) -> int:
        """Flattened DOF count of group ``index`` -- base storage times sub-batch
        extent (BLOCK: the shared per-group site count; DENSE: per-variable,
        folded into base). Contrast :meth:`group_size`, which is base-only.
        """
        sited = is_site_structure(self.structure[index])
        total = 0
        for name in self.groups[index]:
            base = self.var_size(name)
            if sited:
                # per-site base includes any extra (folded) sub-batch axes
                extra = prod(int(s) for s in self.var_extra_sub_batch(index, name)) or 1
                total += base * extra
            else:
                sub = prod(int(s) for s in self.sub_batch_shape(name)) or 1
                total += base * sub
        if sited:
            sub_g = prod(int(s) for s in self.group_sub_batch_shape(index)) or 1
            total *= sub_g
        return total

    def flat_size(self) -> int:
        """Total flattened DOF count summed across all groups (base times sub-batch).

        The size of the single flat tensor an :class:`~neml2.es.AssembledVector`
        over this layout packs to (see :meth:`AssembledVector.to_flat`); contrast
        :meth:`storage_size`, which folds nothing and counts base storage only.
        """
        return sum(self.group_flat_size(g) for g in range(self.ngroup))

    def type_of(self, name: str) -> type[TensorWrapper]:
        return self.specs[name]

    def is_site_group(self, index: int) -> bool:
        """True when group ``index`` keeps its site axes (``block`` or ``block_tridiagonal``)."""
        return is_site_structure(self.structure[index])


__all__ = [
    "SUB_BATCH_STRUCTURES",
    "AxisLayout",
    "SubBatchStructure",
    "is_banded_pair",
    "is_site_structure",
]
