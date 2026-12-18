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

"""Raw-tensor helpers shared across the equation-system layer."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
from math import prod

import torch

from neml2.types import Tensor, TensorWrapper
from neml2.types._base import KStateFlag, SubBatchStateFlag

# ---------------------------------------------------------------------------
# Lagged-variable naming + substep role classification
# ---------------------------------------------------------------------------
# The ``base~k`` convention marks a variable's value k steps in the past
# (``x~1`` = one-step-old). These helpers split / re-tag that suffix and, at
# the implicit-update boundary, classify each input by the role substepping
# must play for it. They live here (not in the pyzag adapter, where the split
# helpers used to live) because the equation-system layer + ImplicitUpdate are
# the primary consumers; pyzag re-imports them.


def lag_order(var: str) -> tuple[str, int]:
    """Split a variable name into ``(base_name, lag)``.

    ``var`` is either ``"name"`` (lag 0) or ``"name~n"`` (lag ``n``).
    """
    tokens = var.split("~")
    if len(tokens) == 1:
        return tokens[0], 0
    if len(tokens) == 2:
        return tokens[0], int(tokens[1])
    raise ValueError(
        f"Variable {var!r} has invalid format; expected 'name' or 'name~n' where n is an integer"
    )


def change_lag_order(var: str, new_order: int) -> str:
    """Re-tag a variable name to a different lag order. Inverse of :func:`lag_order`."""
    base, _ = lag_order(var)
    return f"{base}~{new_order}" if new_order != 0 else base


class SubstepRole(str, Enum):
    """The role substepping plays for one ImplicitUpdate input.

    ``str``-valued so it serializes straight into the artifact metadata
    (the C++ host reads the same classification).
    """

    #: lag-0 current slot of an unknown (initial guess; the solver overwrites it).
    UNKNOWN = "unknown"
    #: ``u~1`` of an unknown -> chain (fed the previous span's solved value).
    OLD_STATE = "old_state"
    #: ``f~1`` whose current ``f`` is also an input -> interpolate across the span.
    OLD_FORCE = "old_force"
    #: ``f`` whose lagged ``f~1`` is also an input -> interpolate across the span.
    CUR_FORCE = "cur_force"
    #: everything else -> hold constant across spans.
    STATIC = "static"


@dataclass(frozen=True)
class SubstepRoleInfo:
    """A variable's substep :class:`SubstepRole` plus its paired variable.

    ``pair`` is the counterpart name: for ``OLD_STATE`` the base unknown, for
    ``OLD_FORCE`` the current force, for ``CUR_FORCE`` the lagged force;
    ``None`` for ``UNKNOWN`` / ``STATIC``.
    """

    role: SubstepRole
    pair: str | None = None


def classify_substep_roles(
    input_names: Iterable[str],
    unknown_names: Iterable[str],
) -> dict[str, SubstepRoleInfo]:
    """Classify each ImplicitUpdate input by its substep role.

    The single source of truth for how substepping treats every input. Called
    by the AOTI exporter to build the substep metadata serialized into the
    artifact. See :class:`SubstepRole` for the meaning of each role.

    A force to sub-increment is ramped (CUR_FORCE) purely by the presence of its
    ``~1`` counterpart in ``input_names``. ``ImplicitUpdate.incremental_variables``
    auto-adds that counterpart, so no separate list is threaded here.
    """
    names = list(input_names)
    name_set = set(names)
    unknown_set = set(unknown_names)

    def _lagged_counterpart(base: str) -> str | None:
        """First lagged ``base~k`` (k>0) appearing as an input, if any."""
        for other in names:
            b, lag = lag_order(other)
            if b == base and lag > 0:
                return other
        return None

    roles: dict[str, SubstepRoleInfo] = {}
    for name in names:
        base, lag = lag_order(name)
        if lag == 0 and base in unknown_set:
            roles[name] = SubstepRoleInfo(SubstepRole.UNKNOWN)
        elif lag > 0 and base in unknown_set:
            roles[name] = SubstepRoleInfo(SubstepRole.OLD_STATE, pair=base)
        elif lag > 0 and base in name_set:
            roles[name] = SubstepRoleInfo(SubstepRole.OLD_FORCE, pair=base)
        elif lag == 0 and (cp := _lagged_counterpart(base)) is not None:
            roles[name] = SubstepRoleInfo(SubstepRole.CUR_FORCE, pair=cp)
        else:
            roles[name] = SubstepRoleInfo(SubstepRole.STATIC)
    return roles


def _storage_size(type_cls: type[TensorWrapper]) -> int:
    return prod(type_cls.BASE_SHAPE) if type_cls.BASE_SHAPE else 1


def _batch_shape(
    tensor: torch.Tensor | TensorWrapper,
    type_cls: type[TensorWrapper],
) -> torch.Size:
    """Strip the type's base-shape suffix to recover ``(*dyn, *sub_batch)``."""
    shape = tensor.shape
    if type_cls.BASE_NDIM == 0:
        return shape
    return shape[: -type_cls.BASE_NDIM]


def _flatten_base(
    tensor: torch.Tensor | TensorWrapper,
    type_cls: type[TensorWrapper],
) -> Tensor:
    """Collapse all base axes into one trailing axis."""
    if isinstance(tensor, TensorWrapper):
        return Tensor.from_typed(tensor).flatten_base()
    if type_cls.BASE_NDIM == 0:
        raw = tensor.unsqueeze(-1)
        return Tensor(raw, batch_ndim=raw.ndim - 1, sub_batch_ndim=0)
    raw = tensor.reshape(*tensor.shape[: -type_cls.BASE_NDIM], _storage_size(type_cls))
    return Tensor(raw, batch_ndim=raw.ndim - 1, sub_batch_ndim=0)


def _expanded_identity_seed(primal: TensorWrapper) -> TensorWrapper:
    """Canonical no-classification seed for the v2-parity chain rule.

    For each sub_batch axis of the primal, emit a broadcast K-paired axis
    (size 1, paired with that sub axis) -- the "diagonal" of the per-site
    Jacobian, stored compactly. For the base region, emit a single full K
    axis of size ``prod(base_shape)`` enumerating the base-direction
    components. No classification, no labels, no compact/perturb dial.

    Layout::

        data.shape = (1*N_sub, K_base, *dyn_shape, *sub_data_shape, *BASE_SHAPE)
                     ^^^^^^^^^^^^^^^^
                     k_ndim axes total

    where ``sub_data_shape[i] = 1`` for every sub axis (paired-broadcast
    storage). ``k_state[i] = "broadcast"`` for paired-sub K axes and
    ``"full"`` for the single K_base axis. ``k_pairing[i] = i`` for paired-sub
    K axes and ``None`` for K_base.

    For a primal with no sub_batch axes, the seed is just K_base. For a
    primal with no base axes (Scalar with base_size=()), K_base is omitted
    so the seed is just the paired K axes.
    """
    type_cls = type(primal)
    base_size = _storage_size(type_cls)
    has_base = type_cls.BASE_NDIM > 0 or base_size > 1
    n_sub = primal.sub_batch_ndim
    sub_shape = tuple(int(s) for s in primal.sub_batch_shape)
    # NB: do NOT cast dyn_shape entries to int(); during AOTI / torch.export
    # tracing the dyn batch dim is a ``SymInt`` and ``int(s)`` collapses it
    # to its example value (e.g. 2), triggering the "marked batch as dynamic
    # but specialized to a constant" error. The downstream torch.zeros /
    # torch.ones / eye.expand happily accept SymInts.
    dyn_shape = tuple(primal.dynamic_batch_shape)
    dtype = primal.dtype
    device = primal.device
    # Special case: Scalar with no sub_batch (e.g. equivalent_plastic_strain
    # in isoharden). k_paired_count=0 and would-be k_base_count=0 → k_ndim=0,
    # which makes the seed indistinguishable from a primal in the chain rule.
    # Force a single K axis of size 1 so the chain rule can track this seed.
    force_k_base = not has_base and n_sub == 0

    # K_paired axes (one per sub axis, broadcast size 1).
    k_paired_count = n_sub
    # K_base axis (size = base_size if base region is non-trivial OR
    # forced for the Scalar-no-sub seed case).
    k_base_count = 1 if (has_base or force_k_base) else 0
    k_ndim = k_paired_count + k_base_count

    # Build storage shape:
    #   leading K_paired axes (each size 1)
    #   K_base axis (size base_size or omitted)
    #   dyn axes (full size)
    #   sub axes (storage size 1 for paired-broadcast)
    #   base axes (BASE_SHAPE)
    # K_paired axes store size 1 (broadcast). Sub axes are at their full
    # extent in storage; the broadcast is on the K side (the size-1 K_paired
    # axis pairs with the full sub axis to form an eye diagonal).
    k_paired_storage = (1,) * k_paired_count
    # K_base storage axis: size base_size for real-base types; size 1 for the
    # force_k_base case (Scalar with no sub_batch, so base_size=1). Always
    # include the axis when k_base_count > 0 so storage and metadata agree.
    k_base_storage = (base_size,) if (has_base or force_k_base) else ()
    sub_data_shape = sub_shape
    full_shape = (
        *k_paired_storage,
        *k_base_storage,
        *dyn_shape,
        *sub_data_shape,
        *type_cls.BASE_SHAPE,
    )

    if has_base:
        # Build K_base eye on the base axis as the identity over base components.
        # When BASE_NDIM > 1 (e.g. R2 = (3,3)), unflatten K_base into the base
        # shape via reshape.
        eye = torch.eye(base_size, dtype=dtype, device=device)
        # Reshape eye to (base_size, *BASE_SHAPE) where the second axis-group
        # tiles base directions.
        eye = eye.reshape((base_size, *type_cls.BASE_SHAPE))
        # Insert K_paired leading singleton axes + dyn singletons + sub singletons
        # to align with full_shape.
        # Currently eye has shape (base_size, *BASE_SHAPE). We need to insert
        # k_paired_count leading 1s + dyn_ndim 1s + n_sub 1s after K_base
        # before BASE_SHAPE.
        reshape_target = (
            *((1,) * k_paired_count),
            base_size,
            *((1,) * len(dyn_shape)),
            *((1,) * n_sub),
            *type_cls.BASE_SHAPE,
        )
        eye = eye.reshape(reshape_target)
        # Sub axes stored size 1 in eye (since K_base axis enumerates base
        # directions). Expand to sub_shape (full sub extent) so storage matches
        # the paired-broadcast convention (size-1 K_paired against size-N sub).
        data = eye.expand(full_shape).contiguous()
    else:
        # No real base region. Either (a) Scalar primal with no sub
        # (force_k_base path → full_shape has a leading K_base=1 axis) or
        # (b) wrapper with only sub_batch → full_shape is purely
        # K_paired (size-1 each). In both cases the seed is uniformly 1
        # along the K axes (a degenerate-but-consistent identity).
        data = torch.ones(full_shape, dtype=dtype, device=device)

    # Build K state and pairing.
    state_paired: tuple[KStateFlag, ...] = ("broadcast",) * k_paired_count
    state_base: tuple[KStateFlag, ...] = ("full",) * k_base_count
    k_state: tuple[KStateFlag, ...] = state_paired + state_base
    pairing_paired: tuple[int | None, ...] = tuple(range(k_paired_count))
    pairing_base: tuple[int | None, ...] = (None,) * k_base_count
    k_pairing = pairing_paired + pairing_base

    # Sub_batch state: paired-broadcast since K_paired matches storage.
    sb_state: tuple[SubBatchStateFlag, ...]
    sb_meta: tuple[int, ...]
    if n_sub > 0:
        sb_state = ("broadcast",) * n_sub
        sb_meta = sub_shape
    else:
        sb_state = ()
        sb_meta = ()

    return type_cls(
        data,
        sub_batch_ndim=n_sub,
        sub_batch_state=sb_state,
        sub_batch_meta=sb_meta,
        k_ndim=k_ndim,
        k_state=k_state,
        k_pairing=k_pairing,
    )


def banded_seed_plan(
    unknown_groups: Sequence[Sequence[str]],
    structures: Sequence[str],
    half_bandwidth: Sequence[int],
) -> dict[str, tuple[int, tuple[int, ...]]]:
    """Which ``(unknown, residual group)`` seeds use the shared banded directions.

    Returns ``{unknown: (p, residual_group_indices)}`` for every unknown of a
    ``"block_tridiagonal"`` group: its seed for each ``"block_tridiagonal"``
    residual group is :func:`~neml2.types.banded.banded_shared_seed` with half
    bandwidth ``p``. Residual groups share the unknown groups' structure (the
    residual layout mirrors the unknown layout), so ``structures`` indexes both.
    """
    banded_rgroups = tuple(i for i, k in enumerate(structures) if k == "block_tridiagonal")
    plan: dict[str, tuple[int, tuple[int, ...]]] = {}
    for group, structure, p in zip(unknown_groups, structures, half_bandwidth, strict=True):
        if structure != "block_tridiagonal":
            continue
        for name in group:
            plan[name] = (int(p), banded_rgroups)
    return plan


@contextmanager
def seed_leaves_per_residual_group(
    model: object,
    seed_names: Sequence[str],
    residual_groups: Sequence[Sequence[str]],
    structures: Sequence[str],
) -> Iterator[None]:
    """Keep each ``name:rgroup<k>`` seed leaf on the path to group ``k``'s residuals.

    The tangent along ``name:rgroup<k>`` is read only for the residuals of group
    ``k`` (see :func:`build_identity_seed`). For a system with a
    ``block_tridiagonal`` group this restricts the model call
    (:meth:`~neml2.models.common.ComposedModel.restrict_leaves`) so the border
    rows' one-direction-per-site seed is not pushed through the stencil models of
    the site residuals, which would undo the shared-direction saving. Other
    systems, and models that are not composed, are called unchanged.
    """
    restrict = getattr(model, "restrict_leaves", None)
    if restrict is None or len(residual_groups) < 2 or "block_tridiagonal" not in structures:
        yield
        return
    targets = {
        f"{name}:rgroup{k}": frozenset(group)
        for name in seed_names
        for k, group in enumerate(residual_groups)
    }
    with restrict(targets):
        yield


def build_identity_seed(
    state: Mapping[str, TensorWrapper],
    seed_names: Sequence[str],
    n_residual_groups: int,
    input_spec: Mapping[str, type[TensorWrapper]],
    sub_batch_shapes: Mapping[str, torch.Size],
    banded: Mapping[str, tuple[int, tuple[int, ...]]] | None = None,
) -> dict[str, dict[str, TensorWrapper]]:
    """Per-(input, residual_group) expanded identity seeds for the chain rule.

    Single source of truth shared by the native eager assembly
    (``ModelNonlinearSystem._identity_seed``) and the AOTI export wrappers
    (``neml2.es.implicit._SystemModule``) -- previously these had divergent
    copies, and the wrapper copy was missing the dynamic-batch padding below
    (it only worked under the uniform-batch shapes used at trace time).

    For each ``(name, residual_group)`` the seed leaf is
    :func:`_expanded_identity_seed` of the primal. Seeds for variables whose
    state value has fewer dynamic-batch axes than the system-wide maximum are
    LEFT-padded with size-1 placeholders so the leading-K tangent contract
    ``(K, *dyn, *sub, *base)`` lines up position-wise across all variables --
    without the pad, a base-only unknown's ``(K, base)`` tangent collides
    positionally with a batched given primal's ``(dyn, base)`` and torch's
    right-aligned broadcast misaligns K with dyn.

    Leaf keys use the ``"{name}:rgroup{gi}"`` format that
    ``_build_block_matrix`` reads.

    ``banded`` (from :func:`banded_seed_plan`) names the unknowns of
    ``"block_tridiagonal"`` groups: for their banded residual groups the leaf is
    the shared-direction seed (:func:`~neml2.types.banded.banded_shared_seed`,
    ``(2p+1)`` directions per site component instead of one per site).
    """
    from neml2.types.banded import banded_shared_seed  # noqa: PLC0415

    banded = banded or {}
    max_dyn_ndim = 0
    for name, value in state.items():
        type_cls = input_spec[name]
        declared_sbn = len(sub_batch_shapes.get(name, ()))
        v_dyn_ndim = max(value.data.ndim - type_cls.BASE_NDIM - declared_sbn, 0)
        max_dyn_ndim = max(max_dyn_ndim, v_dyn_ndim)

    seed: dict[str, dict[str, TensorWrapper]] = {}
    for name in seed_names:
        value = state[name]
        type_cls = input_spec[name]
        declared_sbn = len(sub_batch_shapes.get(name, ()))
        v_dyn_ndim = max(value.data.ndim - type_cls.BASE_NDIM - declared_sbn, 0)
        # Left-pad the dyn region with size-1 axes (the sub_batch axes are
        # re-attached via the kwarg, so the pad slots in front of the existing
        # dyn axes).
        new_data = value.data
        for _ in range(max_dyn_ndim - v_dyn_ndim):
            new_data = new_data.unsqueeze(0)
        seed_value = type_cls(new_data, sub_batch_ndim=declared_sbn)
        p, banded_rgroups = banded.get(name, (0, ()))
        seed[name] = {
            f"{name}:rgroup{gi}": (
                banded_shared_seed(seed_value, p)
                if gi in banded_rgroups
                else _expanded_identity_seed(seed_value)
            )
            for gi in range(n_residual_groups)
        }
    return seed


def _tangent_block_to_trailing_k(block: TensorWrapper) -> Tensor:
    """Convert a leading-K typed tangent block to trailing-K ``Tensor``.

    The wrapper has K as the leftmost batch dim(s). Assembly consumes
    trailing-K blocks; we move K to the end, flatten base into a single
    row dim, and return a Tensor with the region split set from the
    wrapper's metadata.

    K materialisation: assembly needs the FULL ``K = prod(sub_extents) *
    base_size`` (one direction per (sub_site, base_component) pair); the
    chain-rule tangent carries compact-K (paired-broadcast K_paired axes
    of storage size 1). We :func:`~neml2.types.functions.fullify` the
    tangent here so paired-broadcast K_paired axes expand to per-site
    enumeration before the trailing-K move.
    """
    if not isinstance(block, TensorWrapper):
        raise TypeError(
            f"_tangent_block_to_trailing_k expects a TensorWrapper, got {type(block).__name__}"
        )
    # Fullify: expand every K-paired broadcast axis to its enumerated form.
    from neml2.types.functions import fullify  # noqa: PLC0415

    block = fullify(block)
    # Materialise any still-broadcast sub axes (typically none after fullify
    # demoted the paired-broadcast sub axes, but defensively materialise the
    # rest so trailing-K assembly sees fully-expanded sub_batch storage).
    if block.sub_batch_state and any(s == "broadcast" for s in block.sub_batch_state):
        block = block.materialize()
    base_ndim = type(block).BASE_NDIM
    sub_ndim = block.sub_batch_ndim
    k_ndim = block.k_ndim
    if k_ndim == 0:
        # No K -- treat the leading axis as K of size 1 for trailing form.
        dyn_ndim = block.data.ndim - sub_ndim - base_ndim
        moved = block.data.unsqueeze(-1)  # (*dyn, *sub, *base, 1)
    elif k_ndim == 1:
        dyn_ndim = block.data.ndim - 1 - sub_ndim - base_ndim
        moved = block.data.movedim(0, -1)  # (*dyn, *sub, *base, K)
    else:
        # Permute leading K axes to trailing as a contiguous group, THEN
        # reshape them into one. The two-step (permute + reshape on adjacent
        # trailing dims) is symbolically equivalent to the prior
        # ``reshape(K_flat, *rest).movedim(0, -1)`` but avoids torch.export's
        # collapse-view stride check on a leading-K layout: the check fires
        # the Min(K_base*B, K_base^2*B) == K_base*B guard (trivially true
        # for B>0 but not symbolically provable) when the reshape sees a
        # non-trivial leading stride pattern.
        k_shape = block.data.shape[:k_ndim]
        K_flat = prod(k_shape)
        # Move K group from leading to trailing: (K_1..K_n, *rest) -> (*rest, K_1..K_n)
        perm = (*range(k_ndim, block.data.ndim), *range(k_ndim))
        permuted = block.data.permute(perm).contiguous()
        # Now trailing k_ndim axes are contiguous; collapse them to one.
        moved = permuted.reshape(*permuted.shape[:-k_ndim], K_flat)
        dyn_ndim = moved.ndim - 1 - sub_ndim - base_ndim
    if base_ndim == 0:
        raw = moved.unsqueeze(-2)
    elif base_ndim == 1:
        raw = moved
    else:
        K = moved.shape[-1]
        raw = moved.reshape(*moved.shape[: moved.ndim - 1 - base_ndim], -1, K)
    return Tensor(raw, batch_ndim=dyn_ndim, sub_batch_ndim=sub_ndim)


__all__ = [
    "lag_order",
    "change_lag_order",
    "SubstepRole",
    "SubstepRoleInfo",
    "classify_substep_roles",
    "_storage_size",
    "_batch_shape",
    "_flatten_base",
    "_expanded_identity_seed",
    "build_identity_seed",
    "_tangent_block_to_trailing_k",
]
